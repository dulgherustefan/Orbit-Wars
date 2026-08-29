"""Build a (source planet -> candidate target) imitation dataset from top-20 replays.

For each top-bot turn, for each OWNED planet S, consider the K nearest other planets
as candidate targets T. Emit a pairwise feature row labelled launch?(1/0) and the
ship count sent. This is directly executable as a policy: at serve time, score every
(S,T) for owned S, launch S->argmax_T above a threshold, size by the amount head.

Target attribution mirrors bc_probe: follow each launched fleet to its disappearance,
take the nearest planet there, read that planet's owner at launch time.
"""
import json, os, math, glob, sys
import numpy as np

D = "data/replays_top20_fresh"
man = json.load(open(f"{D}/manifest.json"))
K = 10          # candidate targets per source (nearest)
NEG_PER_POS = 8 # subsample negatives
PC_FILTER = int(sys.argv[1]) if len(sys.argv) > 1 else 0   # 0 = all, 2 = 1v1, 4 = 4p
OUT = f"data/bc_pairs_{PC_FILTER}.npz" if PC_FILTER else "data/bc_pairs.npz"

def feats(S, T, ctx):
    sx, sy = S[2], S[3]; tx, ty = T[2], T[3]
    dist = math.hypot(tx-sx, ty-sy)
    t_neut = 1.0 if T[1] == -1 else 0.0
    t_enemy = 1.0 if (T[1] >= 0 and T[1] != ctx["seat"]) else 0.0
    t_own = 1.0 if T[1] == ctx["seat"] else 0.0
    return [
        S[5], S[6],                       # S ships, prod
        T[5], T[6],                       # T ships, prod
        t_neut, t_enemy, t_own,           # target type
        dist,
        S[5] - T[5],                      # capture margin
        ctx["enemy_near"].get(T[0], 0.0), # enemy ships near T
        ctx["enemy_near"].get(S[0], 0.0), # enemy ships near S
        ctx["tf"], ctx["pc"],
        ctx["nmy"], ctx["myships"],
        ctx["lead"],                      # my ships - best opponent ships
    ]
FEATN = 16

rng = np.random.default_rng(0)
X, Yl, Ys, G = [], [], [], []
ng = 0
for gi, (eid, info) in enumerate(man.items()):
    fp = f"{D}/episode-{eid}-replay.json"
    if not os.path.exists(fp):
        continue
    try:
        d = json.load(open(fp)); steps = d.get("steps")
    except Exception:
        continue
    if not steps or len(steps) < 30:
        continue
    if PC_FILTER and info["pc"] != PC_FILTER:
        continue
    seat = info["seat"]; pc = info["pc"]; ng += 1
    first, last = {}, {}
    for t, s in enumerate(steps):
        for f in s[0]["observation"]["fleets"]:
            fid = f[0]
            if fid not in first: first[fid] = (t, f)
            last[fid] = (t, f)
    def owner_at(t, planet_id):
        for p in steps[min(t, len(steps)-1)][0]["observation"]["planets"]:
            if p[0] == planet_id: return p[1]
        return -99
    def nearest(planets, x, y):
        b, bd = None, 1e18
        for p in planets:
            dd = (p[2]-x)**2 + (p[3]-y)**2
            if dd < bd: bd, b = dd, p
        return b
    # launches: turn -> {from_id: (target_id, ships)}
    launches = {}
    for fid, (t0, f0) in first.items():
        if f0[1] != seat: continue
        tl, fl = last[fid]
        tgt = nearest(steps[min(tl+1, len(steps)-1)][0]["observation"]["planets"], fl[2], fl[3])
        if tgt is None: continue
        launches.setdefault(t0, {})[f0[5]] = (tgt[0], f0[6])
    for t in range(0, len(steps)-1, 2):
        obs = steps[t][0]["observation"]
        planets = obs["planets"]
        my = [p for p in planets if p[1] == seat]
        if not my: continue
        owners_ships = {}
        for p in planets:
            if p[1] >= 0: owners_ships[p[1]] = owners_ships.get(p[1], 0) + p[5]
        myships = owners_ships.get(seat, 0)
        opp_best = max([v for k, v in owners_ships.items() if k != seat], default=0)
        enemy_near = {}
        for p in planets:
            es = sum(q[5] for q in planets if q[1] >= 0 and q[1] != seat
                     and math.hypot(q[2]-p[2], q[3]-p[3]) < 30)
            enemy_near[p[0]] = es
        ctx = dict(seat=seat, tf=t/len(steps), pc=pc, nmy=len(my),
                   myships=myships, lead=myships-opp_best, enemy_near=enemy_near)
        lmap = launches.get(t, {})
        for S in my:
            others = [p for p in planets if p[0] != S[0]]
            others.sort(key=lambda q: (q[2]-S[2])**2 + (q[3]-S[3])**2)
            cands = others[:K]
            launched_tid = lmap.get(S[0], (None, 0))
            for T in cands:
                lab = 1 if T[0] == launched_tid[0] else 0
                if lab == 0 and rng.random() > (1.0/NEG_PER_POS):
                    continue
                X.append(feats(S, T, ctx)); Yl.append(lab)
                Ys.append(launched_tid[1] if lab == 1 else 0.0); G.append(gi)

X = np.array(X, np.float32); Yl = np.array(Yl, np.int64)
Ys = np.array(Ys, np.float32); G = np.array(G, np.int64)
os.makedirs("data", exist_ok=True)
np.savez(OUT, X=X, Yl=Yl, Ys=Ys, G=G)
print(f"[pc={PC_FILTER or 'all'}] -> {OUT}  games={ng}  rows={len(X)}  positives={int(Yl.sum())} ({100*Yl.mean():.1f}%)")
print("ship amount (positives): mean=%.0f median=%.0f" % (Ys[Yl==1].mean(), np.median(Ys[Yl==1])))
