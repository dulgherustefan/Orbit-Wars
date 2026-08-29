"""Board-saturation gauge: how many neutral planets does a config leave at game end?

The primary success metric for the "stop abandoning free/valuable planets" work.
Top-10 replays leave avg ~4.8 neutrals (mostly prod-1); our intruder base leaves
~10.9, including prod-3/4/5. This runs self-play (or A-vs-B) games via the harness
and reports neutrals-left + the production distribution of what's abandoned.

Unlike win-rate, this metric is NOT biased by the symmetric-self-play expansion cap:
it directly measures the behaviour the user flagged.

Usage:
    python3 tools/saturation.py                      # base self-play, 10 seeds
    python3 tools/saturation.py --seeds 20 --tag base
"""
from __future__ import annotations
import sys, os, argparse, dataclasses
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import harness as H
import main as M  # via harness sys.path insert of work/
from kaggle_environments import make


def _final_planets(env):
    """Return the planet rows from the last observation that still has planets."""
    for step in reversed(env.steps):
        obs = step[0].get("observation") or {}
        pl = obs.get("planets") or []
        if pl:
            return pl
    return []


def run_config(cfg_1v1, seeds, cfg_b=None, label="cfg"):
    """Play cfg_1v1 (seat 0) vs cfg_b-or-self (seat 1) on each seed. Report the
    neutral planets remaining at game end (board-wide, owner==-1)."""
    neutrals = []
    prod_left = Counter()
    high_prod_games = 0  # games leaving a prod>=3 neutral
    a_wins = b_wins = draws = 0
    for s in seeds:
        env = make("orbit_wars", configuration={"seed": int(s)})
        a = H.make_agent(cfg_1v1=cfg_1v1)
        b = H.make_agent(cfg_1v1=(cfg_b if cfg_b is not None else cfg_1v1))
        env.run([a, b])
        pl = _final_planets(env)
        neut = [p for p in pl if int(p[1]) == -1]
        neutrals.append(len(neut))
        prods = [int(p[6]) for p in neut]
        prod_left.update(prods)
        if any(p >= 3 for p in prods):
            high_prod_games += 1
        # winner by final reward
        r = [c["reward"] for c in env.steps[-1]]
        if r[0] > r[1]: a_wins += 1
        elif r[1] > r[0]: b_wins += 1
        else: draws += 1
    n = len(seeds)
    avg = sum(neutrals) / max(n, 1)
    print(f"\n[{label}] {n} games")
    print(f"  avg neutrals left at end : {avg:.2f}")
    print(f"  per-game neutrals        : {neutrals}")
    print(f"  games leaving a prod>=3  : {high_prod_games}/{n}")
    print(f"  remaining-prod histogram : {dict(sorted(prod_left.items()))}")
    if cfg_b is not None:
        print(f"  seat0 wins {a_wins} / seat1 wins {b_wins} / draws {draws}")
    return avg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--start", type=int, default=6000)
    ap.add_argument("--tag", default="base")
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.seeds))
    run_config(M.ProducerLiteConfig(), seeds, label=f"{args.tag} (self-play)")
