"""Feasibility probe for behavioral cloning of top-20 bots.

For each top-bot turn, for each of its owned planets, extract board features and
the action TYPE it took (0=hold, 1=expand-neutral, 2=attack-enemy, 3=reinforce-own).
Target attribution: follow each launched fleet to its disappearance, take the
nearest planet there, read that planet's owner at launch time. Train on a subset of
GAMES, test on held-out GAMES. If the model beats the majority baseline by a wide
margin, the top bots' per-planet decisions are learnable (BC has signal).
"""
import json, glob, os, math, sys
import numpy as np

D = "data/replays_top20_fresh"
man = json.load(open(f"{D}/manifest.json"))

def nearest_planet(planets, x, y):
    best, bd = None, 1e18
    for p in planets:
        d = (p[2]-x)**2 + (p[3]-y)**2
        if d < bd:
            bd, best = d, p
    return best

X, Y, G = [], [], []
games_used = 0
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
    seat = info["seat"]; pc = info["pc"]; games_used += 1
    # track each fleet's first (launch) and last (pre-arrival) sighting
    first, last = {}, {}
    for t, s in enumerate(steps):
        for f in s[0]["observation"]["fleets"]:
            fid = f[0]
            if fid not in first:
                first[fid] = (t, f)
            last[fid] = (t, f)
    def owner_at(t, planet_id):
        for p in steps[min(t, len(steps)-1)][0]["observation"]["planets"]:
            if p[0] == planet_id:
                return p[1]
        return -99
    launches = {}   # turn -> {from_id: action_type}
    for fid, (t0, f0) in first.items():
        if f0[1] != seat:
            continue
        tl, fl = last[fid]
        pl_after = steps[min(tl+1, len(steps)-1)][0]["observation"]["planets"]
        tgt = nearest_planet(pl_after, fl[2], fl[3])
        if tgt is None:
            continue
        ow = owner_at(t0, tgt[0])
        at = 1 if ow == -1 else (3 if ow == seat else 2)
        launches.setdefault(t0, {})[f0[5]] = at   # from_id -> action type
    for t in range(0, len(steps)-1, 3):
        obs = steps[t][0]["observation"]
        planets = obs["planets"]
        my = [p for p in planets if p[1] == seat]
        if not my:
            continue
        myships = sum(p[5] for p in my)
        nmy = len(my); nneut = sum(1 for p in planets if p[1] == -1)
        tf = t/len(steps)
        for p in my:
            pid, owner, x, y, r, ships, prod = p[:7]
            neut_d = [math.hypot(q[2]-x, q[3]-y) for q in planets if q[1] == -1]
            enemy = [(math.hypot(q[2]-x, q[3]-y), q[5]) for q in planets if q[1] >= 0 and q[1] != seat]
            dn = min(neut_d) if neut_d else 999.0
            de = min([d for d, _ in enemy]) if enemy else 999.0
            enear = sum(sh for d, sh in enemy if d < 30)
            X.append([ships, prod, tf, pc, dn, de, enear, nmy, nneut, myships])
            Y.append(launches.get(t, {}).get(pid, 0))
            G.append(gi)

X = np.array(X, float); Y = np.array(Y); G = np.array(G)
names = {0: "hold", 1: "expand", 2: "attack", 3: "reinforce"}
print(f"games={games_used}  examples={len(X)}")
print("action distribution (top bots):",
      {names[k]: f"{(Y==k).mean()*100:.1f}%" for k in sorted(set(Y))})

games = sorted(set(G.tolist()))
ntr = int(0.7*len(games)); trg = set(games[:ntr])
tr = np.array([g in trg for g in G]); te = ~tr
from sklearn.ensemble import RandomForestClassifier
from collections import Counter
clf = RandomForestClassifier(n_estimators=120, max_depth=10, min_samples_leaf=15, n_jobs=-1)
clf.fit(X[tr], Y[tr])
acc = clf.score(X[te], Y[te])
maj = Counter(Y[tr].tolist()).most_common(1)[0][0]
base = (Y[te] == maj).mean()
print(f"\nHELD-OUT (game-split): model acc = {acc:.3f}  |  majority baseline = {base:.3f}  (lift +{acc-base:.3f})")
from sklearn.metrics import classification_report
print(classification_report(Y[te], clf.predict(X[te]),
      target_names=[names[k] for k in sorted(set(Y.tolist()))], digits=2, zero_division=0))
imp = sorted(zip(["ships","prod","turn","pc","neut_d","enemy_d","enemy_near","n_my","n_neut","my_ships"],
                 clf.feature_importances_), key=lambda x:-x[1])
print("top features:", [(n, round(v,2)) for n,v in imp[:5]])
