"""Evaluate candidate configs against a DIVERSE opponent pool.

Symmetric self-play is biased (both sides fight for the same neutrals, capping
expansion). A diverse pool gives a more robust, less-overfit signal: a config that
wins on AVERAGE across many playstyles is more likely genuinely better than one
that only wins mirror-matches.

Pool:
  1200_base   - our shipped base (mirror reference)
  1224        - strongest public bot, different architecture (refs/public/clean_1224.py)
  sniper      - nearest-planet starter (refbots.py)
  randomish   - random half-garrison launches (refbots.py)
  concentrate - our engine, concentration style (few targets, big fleets)
  expand      - our engine, spray/expand style (many waves, right-size)
  aggressive  - our engine, low ROI + many waves
  turtle      - our engine, heavy defense/reinforcement

Usage: python3 tools/pool_eval.py [--seeds 8]
"""
from __future__ import annotations
import sys, os, argparse, dataclasses, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))

import main as M
import harness as H
import refbots
from kaggle_environments import make

R = dataclasses.replace
BASE = M.ProducerLiteConfig()
BOT_1224 = "refs/public/clean_1224.py"


def cfg_builder(cfg):
    return lambda: H.make_agent(cfg_1v1=cfg)

# Opponent pool — each entry is a zero-arg builder returning an env.run agent
# (callable or file-path string).
OPPONENTS = {
    "1200_base":   cfg_builder(BASE),
    "1224":        (lambda: BOT_1224),
    "sniper":      (lambda: refbots.sniper),
    "randomish":   (lambda: refbots.randomish),
    "concentrate": cfg_builder(R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0,
                                 max_waves_per_turn=4)),
    "expand":      cfg_builder(R(BASE, enable_right_size=True, capture_margin=3.0,
                                 max_waves_per_turn=10, max_offensive_targets=16)),
    "aggressive":  cfg_builder(R(BASE, roi_threshold=1.05, max_waves_per_turn=12)),
    "turtle":      cfg_builder(R(BASE, max_defensive_targets=8, reinforce_size_beta=4.0)),
}

CANDIDATES = {
    "base":      BASE,
    "tvw8":      R(BASE, target_value_weight=8.0),
    "HOLDcombo": R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0),
}


def duel(build_a, build_b, seeds):
    aw = bw = dr = 0
    for s in seeds:
        for swap in (False, True):
            agents = [build_b(), build_a()] if swap else [build_a(), build_b()]
            ai, bi = (1, 0) if swap else (0, 1)
            env = make("orbit_wars", configuration={"seed": int(s)})
            env.run(agents)
            r = [c["reward"] for c in env.steps[-1]]
            if r[ai] > r[bi]: aw += 1
            elif r[bi] > r[ai]: bw += 1
            else: dr += 1
    return aw, bw, dr


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--start", type=int, default=7000)
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.seeds))
    opp_names = list(OPPONENTS)
    n = args.seeds * 2

    hdr = "cand \\ opp".ljust(11) + "".join(f"{o[:9]:>10}" for o in opp_names) + f"{'AVG':>8}"
    print(f"=== POOL EVAL ({n} games/cell, {args.seeds} seeds swapped) ===", flush=True)
    print(hdr, flush=True)
    for cname, cfg in CANDIDATES.items():
        ba = cfg_builder(cfg)
        rates = []
        cells = []
        for oname in opp_names:
            t0 = time.time()
            aw, bw, dr = duel(ba, OPPONENTS[oname], seeds)
            wr = 100 * aw / max(aw + bw + dr, 1)
            rates.append(wr)
            cells.append(f"{wr:>9.0f}%")
            print(f"  ... {cname} vs {oname}: {wr:.0f}% ({time.time()-t0:.0f}s)", flush=True)
        avg = sum(rates) / len(rates)
        print(cname.ljust(11) + "".join(cells) + f"{avg:>7.1f}%", flush=True)
    print("DONE", flush=True)
