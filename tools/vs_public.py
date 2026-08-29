"""Duel our config against the strongest PUBLIC bot (romantamrazov LB-max 1224).

The 1224 bot is self-contained (stdlib only) and a genuinely different architecture
than our Producer-family base — so it's a real external benchmark, unlike the other
public bots (producer-v2 / i-m-stronger / alycemiki) which import our same orbit_lite
and are ~equivalent to the 1200 base.

env.run accepts a .py file path as an agent, so we pass the 1224 file directly and
our config as a callable. Each seed played twice (swapped seats).

Usage:
    python3 tools/vs_public.py --seeds 20 [--tvw 8]
"""
from __future__ import annotations
import sys, os, argparse, dataclasses, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))

import main as M
import harness as H
from kaggle_environments import make

# Sanitized 1224 bot: the original .py (notebook export) begins with a
# `%%writefile` Jupyter magic that is a SyntaxError — kaggle fails to compile it
# and the bot loses by disqualification (fake 100%). clean_1224.py is line-1 stripped.
BOT_1224 = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "refs/public/clean_1224.py",
)


def duel_vs_path(build_ours, opp_path, seeds, label):
    ours = opp = draw = 0
    t0 = time.time()
    for s in seeds:
        for swap in (False, True):
            if swap:
                agents = [opp_path, build_ours()]; mi, oi = 1, 0
            else:
                agents = [build_ours(), opp_path]; mi, oi = 0, 1
            env = make("orbit_wars", configuration={"seed": int(s)})
            env.run(agents)
            r = [c["reward"] for c in env.steps[-1]]
            if r[mi] > r[oi]: ours += 1
            elif r[oi] > r[mi]: opp += 1
            else: draw += 1
    n = ours + opp + draw
    dt = time.time() - t0
    print(f"[{label}] ours={ours} opp={opp} draw={draw}  "
          f"(ours {100*ours/max(n,1):.0f}% over {n} games, {dt:.0f}s)", flush=True)
    return ours, opp, draw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--start", type=int, default=7000)
    ap.add_argument("--tvw", type=float, default=0.0)
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.seeds))
    base = M.ProducerLiteConfig()

    print(f"=== vs PUBLIC 1224 bot ({args.seeds*2} games each) ===", flush=True)
    duel_vs_path(lambda: H.make_agent(cfg_1v1=base), BOT_1224, seeds, "base(1200)")
    if args.tvw:
        cand = dataclasses.replace(base, target_value_weight=args.tvw)
        duel_vs_path(lambda: H.make_agent(cfg_1v1=cand), BOT_1224, seeds, f"tvw={args.tvw}")
    print("DONE", flush=True)
