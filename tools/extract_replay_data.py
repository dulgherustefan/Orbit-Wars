"""MOONSHOT step 1b (user's idea): extract value-function training data from REAL
Kaggle replays — high-level ladder games teach what winning positions look like at
1400+/top-10 level, far better than self-play among our weak archetypes. Same feature
format as gen_value_data.feats(). Outputs npz; merged with self-play data for training.

  python3 tools/extract_replay_data.py --dirs data/replays_top10_fresh data/replays_top10 ... --out data/value_replay.npz
"""
from __future__ import annotations
import sys, os, argparse, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_value_data import feats


def extract(fp):
    try:
        d = json.load(open(fp))
    except Exception:
        return []
    steps = d.get("steps")
    if not steps:
        return []
    nseats = len(steps[0])
    rew = d.get("rewards") or [steps[-1][i].get("reward") for i in range(nseats)]
    rew = [r if r is not None else 0 for r in rew]
    best = max(rew)
    rows = []
    for t in range(0, len(steps), 5):
        for seat in range(nseats):
            o = steps[t][seat].get("observation") or {}
            if not o.get("planets"):
                continue
            win = 1.0 if rew[seat] == best else 0.0
            rows.append(feats(o, seat, nseats) + [win])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", default="data/value_replay.npz")
    a = ap.parse_args()
    all_rows = []
    nfiles = 0
    for d in a.dirs:
        for fp in glob.glob(os.path.join(d, "*.json")):
            r = extract(fp)
            if r:
                all_rows.extend(r); nfiles += 1
    arr = np.array(all_rows, dtype=np.float32)
    np.savez_compressed(a.out, X=arr[:, :-1], y=arr[:, -1])
    print(f"DONE: {nfiles} replays -> {arr.shape[0]} rows, {arr.shape[1]-1} feats -> {a.out}")
    print(f"  win-rate in data: {arr[:,-1].mean():.3f}")


if __name__ == "__main__":
    main()
