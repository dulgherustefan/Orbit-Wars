"""Train the (source->target) imitation policy: launch classifier + ship regressor.

Game-split train/val. Exports a TorchScript-free state_dict + feature norm stats to
sol/bc_policy.pt for the serving bot. Reports held-out launch-head AUC (the signal
gate) and precision/recall at a serve threshold.
"""
import numpy as np, torch, torch.nn as nn, sys

PC = int(sys.argv[1]) if len(sys.argv) > 1 else 0
IN = f"data/bc_pairs_{PC}.npz" if PC else "data/bc_pairs.npz"
OUT = f"sol/bc_policy_{PC}.pt" if PC else "sol/bc_policy.pt"
d = np.load(IN)
X, Yl, Ys, G = d["X"], d["Yl"], d["Ys"], d["G"]
games = np.unique(G); ntr = int(0.8*len(games)); trg = set(games[:ntr].tolist())
tr = np.array([g in trg for g in G]); va = ~tr

mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6
Xn = (X - mu)/sd
# ship target as fraction of source ships (feature 0 = S.ships), log-ish, clamp
src_ships = np.clip(X[:, 0], 1, None)
frac = np.clip(Ys/src_ships, 0, 1.5).astype(np.float32)

dev = "cpu"
Xt = torch.tensor(Xn, dtype=torch.float32)
ylt = torch.tensor(Yl, dtype=torch.float32)
yst = torch.tensor(frac, dtype=torch.float32)
trt = torch.tensor(tr); vat = torch.tensor(va)

class Policy(nn.Module):
    def __init__(s, n=16):
        super().__init__()
        s.trunk = nn.Sequential(nn.Linear(n,96), nn.ReLU(), nn.Linear(96,96), nn.ReLU())
        s.launch = nn.Linear(96,1)
        s.ships = nn.Linear(96,1)
    def forward(s, x):
        h = s.trunk(x); return s.launch(h).squeeze(-1), s.ships(h).squeeze(-1)

m = Policy(X.shape[1]).to(dev)
opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
pos_w = torch.tensor(float((Yl[tr]==0).sum()/max((Yl[tr]==1).sum(),1)))
bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
mse = nn.MSELoss()
idx_tr = torch.where(trt)[0]
for ep in range(40):
    m.train(); perm = idx_tr[torch.randperm(len(idx_tr))]
    for i in range(0, len(perm), 8192):
        b = perm[i:i+8192]
        lo, sh = m(Xt[b])
        loss = bce(lo, ylt[b])
        posb = b[ylt[b] == 1]
        if len(posb) > 0:
            lo2, sh2 = m(Xt[posb]); loss = loss + 0.3*mse(sh2.clamp(0,1.5), yst[posb])
        opt.zero_grad(); loss.backward(); opt.step()
m.eval()
with torch.no_grad():
    lo, sh = m(Xt[vat])
    p = torch.sigmoid(lo).numpy()
yv = Yl[va]
from sklearn.metrics import roc_auc_score
auc = roc_auc_score(yv, p)
# precision/recall at threshold tuned for ~serve (top-target per source); report a few
print(f"held-out games={len(games)-ntr}  val rows={va.sum()}  launch AUC={auc:.3f}")
for thr in (0.3, 0.5, 0.7):
    pred = (p >= thr)
    tp = (pred & (yv==1)).sum(); fp = (pred & (yv==0)).sum(); fn = (~pred & (yv==1)).sum()
    prec = tp/max(tp+fp,1); rec = tp/max(tp+fn,1)
    print(f"  thr={thr}: precision={prec:.2f} recall={rec:.2f} (predicted-launch rate={pred.mean():.3f})")
import os
os.makedirs("sol", exist_ok=True)
torch.save({"state": m.state_dict(), "mu": mu.astype(np.float32), "sd": sd.astype(np.float32)},
           OUT)
print("saved", OUT)
