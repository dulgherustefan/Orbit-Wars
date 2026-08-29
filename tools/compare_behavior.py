"""Compare OUR bot's decision-level behaviour against the top-10.

Runs a config in self-play via the harness, then computes the SAME engagement
metrics as tools/analyze_engagements.py (launches/turn, send%, reinforce%, fleet
size, target production, neutrals-left). Prints our numbers next to the top-10
reference so we can see the biggest behavioural divergence to close.

Usage:
    python3 tools/compare_behavior.py --seeds 6 [--tvw 8] [--mopup] [--nroi 0.5]
"""
from __future__ import annotations
import sys, os, math, argparse, dataclasses, statistics as st
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))

import harness as H
import main as M
from kaggle_environments import make

# Top-10 reference (from tools/analyze_engagements.py on data/replays_top10).
TOP10_REF = {
    "lpt": "0.5-4.0", "send%": "71-98", "reinforce%": "39-83",
    "fleet": "20-63", "tgtProd": "2.0-3.0", "neutrals_left": "4.8",
}


def classify_and_measure(steps, ai):
    """Per-player engagement metrics for agent index ``ai`` over a game's steps."""
    P = {"launches": 0, "turns": 0, "send": [], "retain": [], "fleet": [],
         "reinforce": 0, "attack_n": 0, "attack_e": 0, "tgt_prod": []}
    for step in steps:
        if ai >= len(step):
            continue
        cell = step[ai]
        obs = cell.get("observation") or {}
        planets = obs.get("planets") or []
        if not planets:
            continue
        P["turns"] += 1
        pby = {int(p[0]): p for p in planets}
        action = cell.get("action") or []
        for launch in action:
            frm, ang, n = int(launch[0]), float(launch[1]), float(launch[2])
            P["launches"] += 1
            P["fleet"].append(n)
            src = pby.get(frm)
            if src is None:
                continue
            g = float(src[5])
            if g > 0:
                P["send"].append(min(1.0, n / g))
                P["retain"].append(max(0.0, (g - n) / g))
            sx, sy = float(src[2]), float(src[3])
            best, bestd = None, 1e9
            for p in planets:
                if int(p[0]) == frm:
                    continue
                pa = math.atan2(float(p[3]) - sy, float(p[2]) - sx)
                da = abs((pa - ang + math.pi) % (2 * math.pi) - math.pi)
                if da < 0.4:
                    dd = math.hypot(float(p[2]) - sx, float(p[3]) - sy)
                    if dd < bestd:
                        bestd, best = dd, p
            if best is not None:
                owner = int(best[1])
                if owner == ai:
                    P["reinforce"] += 1
                elif owner < 0:
                    P["attack_n"] += 1; P["tgt_prod"].append(float(best[6]))
                else:
                    P["attack_e"] += 1; P["tgt_prod"].append(float(best[6]))
    return P


def run(cfg, seeds):
    agg = defaultdict(list)
    neut_left = []
    for s in seeds:
        env = make("orbit_wars", configuration={"seed": int(s)})
        env.run([H.make_agent(cfg_1v1=cfg), H.make_agent(cfg_1v1=cfg)])
        steps = env.steps
        for ai in (0, 1):
            P = classify_and_measure(steps, ai)
            tot = P["reinforce"] + P["attack_n"] + P["attack_e"]
            if P["turns"]:
                agg["lpt"].append(P["launches"] / P["turns"])
            if tot:
                agg["reinforce%"].append(100 * P["reinforce"] / tot)
            if P["send"]:
                agg["send%"].append(100 * st.mean(P["send"]))
            if P["fleet"]:
                agg["fleet"].append(st.mean(P["fleet"]))
            if P["tgt_prod"]:
                agg["tgtProd"].append(st.mean(P["tgt_prod"]))
        last = next((st_[0]["observation"]["planets"] for st_ in reversed(steps)
                     if st_[0].get("observation", {}).get("planets")), [])
        neut_left.append(sum(1 for p in last if int(p[1]) == -1))
    return agg, neut_left


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--start", type=int, default=6000)
    ap.add_argument("--tvw", type=float, default=0.0)
    ap.add_argument("--mopup", action="store_true")
    ap.add_argument("--nroi", type=float, default=None)
    args = ap.parse_args()
    cfg = dataclasses.replace(
        M.ProducerLiteConfig(), target_value_weight=args.tvw,
        enable_neutral_mopup=args.mopup, neutral_roi_threshold=args.nroi,
    )
    seeds = list(range(args.start, args.start + args.seeds))
    agg, neut = run(cfg, seeds)
    print(f"\nOUR BOT (tvw={args.tvw} mopup={args.mopup} nroi={args.nroi}) "
          f"self-play, {args.seeds} seeds:")
    for k in ("lpt", "send%", "reinforce%", "fleet", "tgtProd"):
        v = agg.get(k, [])
        m = f"{st.mean(v):.1f}" if v else "--"
        print(f"  {k:<12} ours={m:>8}   top10={TOP10_REF.get(k,''):>10}")
    print(f"  {'neutrals_left':<12} ours={st.mean(neut):>8.1f}   top10={TOP10_REF['neutrals_left']:>10}")
