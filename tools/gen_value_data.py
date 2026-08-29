"""MOONSHOT step 1: generate (board-state features -> eventual win) data for a learned
value function. Play games across DIVERSE matchups (varied configs => diverse states),
record per-turn per-seat global features + the game's final winner. Output npz.

The value net trained on this evaluates board states; the agent then picks the turn-plan
leading to the best-valued projected state (learned value + 1-ply search) — the technique
top-10/1400+ agents use, which per-candidate linear scoring (no signal) could not capture.

  python3 tools/gen_value_data.py --games 1500 --out data/value_data.npz
"""
from __future__ import annotations
import sys, os, argparse, dataclasses, warnings, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
warnings.filterwarnings("ignore")
import main as M
import harness as H
from kaggle_environments import make
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
MID25 = M.CONFIG_2P
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
POOL = [MID25, HOLD, EXPAND, CONC, BASE]


def feats(obs, seat, nseats):
    """~22 global board features from `seat`'s perspective (absolute owner ids)."""
    pl = obs.get("planets") or []
    fl = obs.get("fleets") or []
    step = float(obs.get("step", 0))
    myp = [p for p in pl if int(p[1]) == seat]
    opp_ids = [i for i in range(nseats) if i != seat]
    def ships_of(o):
        return sum(float(p[5]) for p in pl if int(p[1]) == o) + sum(float(f[6]) for f in fl if int(f[1]) == o)
    def planets_of(o):
        return sum(1 for p in pl if int(p[1]) == o)
    def prod_of(o):
        return sum(float(p[6]) for p in pl if int(p[1]) == o)
    my_pl = len(myp); my_sh = ships_of(seat); my_pr = prod_of(seat)
    opp_pl = max((planets_of(o) for o in opp_ids), default=0)
    opp_sh = max((ships_of(o) for o in opp_ids), default=0.0)
    opp_pr = max((prod_of(o) for o in opp_ids), default=0.0)
    tot_pl = sum(planets_of(o) for o in range(nseats))
    neu = sum(1 for p in pl if int(p[1]) == -1)
    my_idle = sum(float(p[5]) for p in myp)
    my_max = max((float(p[5]) for p in myp), default=0.0)
    my_inflight = sum(float(f[6]) for f in fl if int(f[1]) == seat)
    return [
        step / 500.0, (500.0 - step) / 500.0, float(nseats) / 4.0,
        my_pl / 20.0, opp_pl / 20.0, neu / 20.0, (my_pl - opp_pl) / 20.0,
        my_pl / max(tot_pl, 1), my_sh / 500.0, opp_sh / 500.0,
        my_sh / max(my_sh + opp_sh, 1.0), (my_sh - opp_sh) / 500.0,
        my_pr / 50.0, opp_pr / 50.0, (my_pr - opp_pr) / 50.0,
        my_pr / max(my_pr + opp_pr, 1.0), my_idle / 500.0, my_max / 300.0,
        my_inflight / 500.0, my_inflight / max(my_sh, 1.0),
        float(my_pl > opp_pl), float(my_pr > opp_pr),
    ]


def play_and_record(task):
    seed, ia, ib, nseats = task
    cfgs = [POOL[ia], POOL[ib]] if nseats == 2 else [POOL[ia], POOL[ib], POOL[ia], POOL[ib]]
    env = make("orbit_wars", configuration={"seed": int(seed)})
    env.run([H.make_agent(cfg_1v1=c, cfg_4p=c) for c in cfgs])
    rew = [env.steps[-1][i].get("reward") for i in range(nseats)]
    rows = []
    # subsample turns (every 5) to limit rows; record both seats' perspectives
    for t in range(0, len(env.steps), 5):
        for seat in range(nseats):
            o = env.steps[t][seat].get("observation") or {}
            if not o.get("planets"):
                continue
            r = rew[seat]
            win = 1.0 if (r is not None and r == max(x for x in rew if x is not None)) else 0.0
            rows.append(feats(o, seat, nseats) + [win])
    return rows


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser(); ap.add_argument("--games", type=int, default=1500)
    ap.add_argument("--out", default="data/value_data.npz"); a = ap.parse_args()
    rng = np.random.default_rng(0)
    tasks = []
    for g in range(a.games):
        nseats = 2 if g % 3 != 0 else 4   # ~2/3 1v1, 1/3 4p
        ia, ib = int(rng.integers(0, len(POOL))), int(rng.integers(0, len(POOL)))
        tasks.append((40000 + g, ia, ib, nseats))
    t0 = time.time(); all_rows = []
    with mp.Pool(14) as pool:
        for i, rows in enumerate(pool.imap_unordered(play_and_record, tasks, chunksize=4)):
            all_rows.extend(rows)
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{a.games} games, {len(all_rows)} rows, {time.time()-t0:.0f}s", flush=True)
    arr = np.array(all_rows, dtype=np.float32)
    np.savez_compressed(a.out, X=arr[:, :-1], y=arr[:, -1])
    print(f"DONE: {arr.shape[0]} rows, {arr.shape[1]-1} features -> {a.out}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
