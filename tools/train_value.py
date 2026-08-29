"""MOONSHOT step 2: train a small MLP value function V(state)->P(win) on the self-play
data. Reports validation AUC (does the state contain win-signal?) and saves weights as
JSON for the agent to load. CPU-only, small net.

  python3 tools/train_value.py --data data/value_data.npz --out work/value_net.json
"""
from __future__ import annotations
import sys, os, argparse, json
import numpy as np


def main():
    import torch, torch.nn as nn
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/value_data.npz")
    ap.add_argument("--out", default="work/value_net.json")
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    d = np.load(a.data); X = d["X"].astype(np.float32); y = d["y"].astype(np.float32)
    n = len(X); idx = np.random.default_rng(0).permutation(n)
    X, y = X[idx], y[idx]
    ntr = int(n * 0.85)
    Xtr, ytr, Xva, yva = X[:ntr], y[:ntr], X[ntr:], y[ntr:]
    Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr).view(-1, 1)
    Xva_t = torch.tensor(Xva); yva_t = torch.tensor(yva).view(-1, 1)
    F = X.shape[1]
    net = nn.Sequential(nn.Linear(F, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    bs = 4096
    for ep in range(a.epochs):
        net.train(); perm = torch.randperm(ntr)
        for i in range(0, ntr, bs):
            b = perm[i:i + bs]
            opt.zero_grad(); out = net(Xtr_t[b]); loss = lossf(out, ytr_t[b]); loss.backward(); opt.step()
        if (ep + 1) % 15 == 0:
            net.eval()
            with torch.no_grad():
                pv = torch.sigmoid(net(Xva_t)).numpy().ravel()
            # AUC
            order = np.argsort(pv); ranks = np.empty_like(order); ranks[order] = np.arange(len(pv))
            pos = yva == 1; npos = pos.sum(); nneg = (~pos).sum()
            auc = (ranks[pos].sum() - npos * (npos - 1) / 2) / (npos * nneg) if npos and nneg else 0.5
            acc = ((pv > 0.5) == (yva > 0.5)).mean()
            print(f"  epoch {ep+1}: val AUC={auc:.3f} acc={acc:.3f}", flush=True)
    # export weights as JSON (list of layers)
    layers = []
    for m in net:
        if isinstance(m, nn.Linear):
            layers.append({"W": m.weight.detach().numpy().tolist(), "b": m.bias.detach().numpy().tolist()})
    json.dump({"layers": layers, "features": F}, open(a.out, "w"))
    print(f"DONE: saved {a.out} (val AUC={auc:.3f}) — AUC>>0.5 means state has strong win-signal", flush=True)


if __name__ == "__main__":
    main()
