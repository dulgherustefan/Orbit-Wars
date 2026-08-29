"""Seat-swapped, deterministic candidate evaluation on the PROVEN bots/mid25 planner.

The game has a strong structural P0 seat advantage (mid25 vs mid25 -> P0 wins ~80%), so
single-seat win-rates are noise. This ALWAYS plays each pair on BOTH seats and aggregates.

Candidates are config overrides baked into a copy of bots/mid25 via make_candidate (no env,
no trailing def). Self-play win-rate can't distinguish 1248 from 1400 (memory
orbit-wars-no-local-validator), so treat H2H-vs-mid25 >55% as only a weak positive signal;
ship-margin is a richer continuous proxy. Real validation = the ladder.

  python3 tools/cand_eval.py           # default 6 seeds
  NSEEDS=10 python3 tools/cand_eval.py
"""
from __future__ import annotations
import os, sys, warnings, statistics as st
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from kaggle_environments import make
from tools.make_candidate import make_candidate

MID25 = "bots/mid25/main.py"
POOL = {
    "holdcombo": "bots/holdcombo/main.py",
    "spray": "bots/spray/main.py",
    "intruder": "bots/intruder_1205/main.py",
}
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777]

# name -> (ov2p, ov4p)
CANDIDATES = {
    "mid25(base)":   ({}, {}),
    "hold_gate.5":   ({"hold_gate_weight": 0.5}, {}),
    "hold_gate1":    ({"hold_gate_weight": 1.0}, {}),
    "early_exp25":   ({"early_expansion_turns": 25}, {}),
    "rightsize":     ({"enable_right_size": True, "capture_margin": 3.0}, {}),
    "hg+earlyexp":   ({"hold_gate_weight": 0.5, "early_expansion_turns": 25}, {}),
}


def _final_ships(obs, seat):
    pl = sum(float(p[5]) for p in (obs.get("planets") or []) if int(p[1]) == seat)
    fl = sum(float(f[6]) for f in (obs.get("fleets") or []) if int(f[1]) == seat)
    return pl + fl


def _behavior(steps, seat):
    nT = len(steps); traj = []; prev = set(); late_lpt = []
    for ti, stp in enumerate(steps):
        obs = stp[0]["observation"]; pls = obs.get("planets") or []; fl = obs.get("fleets") or []
        traj.append(sum(1 for p in pls if int(p[1]) == seat))
        cur = {int(f[0]) for f in fl if int(f[1]) == seat}
        new = len(cur - prev); prev = cur
        if ti > 0.66 * nT:
            late_lpt.append(new)
    return (max(traj) if traj else 0), (st.mean(late_lpt) if late_lpt else 0)


def play(a, b, sd):
    env = make("orbit_wars", configuration={"seed": sd})
    env.run([a, b])
    f = env.steps[-1]
    return f[0]["reward"], f[1]["reward"], env.steps, env.steps[-1][0]["observation"]


def eval_pair(cand_path, opp_path, seeds):
    w = l = t = 0; margins = []; peaks = []; lpts = []
    for sd in seeds:
        r0, r1, steps, obs = play(cand_path, opp_path, sd)      # cand seat 0
        if r0 > r1: w += 1
        elif r0 < r1: l += 1
        else: t += 1
        margins.append(_final_ships(obs, 0) - _final_ships(obs, 1))
        pk, lp = _behavior(steps, 0); peaks.append(pk); lpts.append(lp)
        r0, r1, steps, obs = play(opp_path, cand_path, sd)      # cand seat 1
        if r1 > r0: w += 1
        elif r1 < r0: l += 1
        else: t += 1
        margins.append(_final_ships(obs, 1) - _final_ships(obs, 0))
        pk, lp = _behavior(steps, 1); peaks.append(pk); lpts.append(lp)
    n = w + l + t
    return dict(win=100 * w / n, w=w, l=l, t=t, margin=st.mean(margins),
                peak=st.mean(peaks), late_lpt=st.mean(lpts))


def main():
    seeds = SEEDS[: int(os.environ.get("NSEEDS", 6))]
    paths = {}
    for name, (ov2p, ov4p) in CANDIDATES.items():
        paths[name] = make_candidate("c_" + name.replace("(", "").replace(")", "").replace(".", "").replace("+", "_"), ov2p, ov4p) + "/main.py"
    print(f"seat-swapped, {len(seeds)} seeds x2 = {2*len(seeds)} games/pair\n")
    print(f"{'candidate':<14}{'vsMID25%':>10}{'margin':>9}{'peak':>6}{'lLpt':>6}  W/L/T")
    for name in CANDIDATES:
        r = eval_pair(paths[name], MID25, seeds)
        print(f"{name:<14}{r['win']:>9.0f}%{r['margin']:>9.0f}{r['peak']:>6.1f}{r['late_lpt']:>6.1f}  {r['w']}/{r['l']}/{r['t']}")
    print()
    for opp_name, opp in POOL.items():
        print(f"--- vs {opp_name} ---")
        print(f"{'candidate':<14}{'win%':>7}{'margin':>9}{'peak':>6}{'lLpt':>6}")
        for name in CANDIDATES:
            r = eval_pair(paths[name], opp, seeds)
            print(f"{name:<14}{r['win']:>6.0f}%{r['margin']:>9.0f}{r['peak']:>6.1f}{r['late_lpt']:>6.1f}")
        print()


if __name__ == "__main__":
    main()
