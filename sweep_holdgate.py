"""Sweep hold_gate_weight, measure drop% (hold) and margin vs the base.

drop% is the trustworthy structural signal (correlates with ladder wins).
We want LOWER drop% without lowering peak or tanking the head-to-head margin.
"""
from __future__ import annotations
import argparse, dataclasses, statistics as st
from harness import M, make_agent
from holding_metrics import play_with_trajectory, holding_stats


def eval_cfg(cand, base, seeds):
    peaks, finals, drops, margins, wins = [], [], [], [], 0
    for s in seeds:
        for swap in (False, True):
            if swap:
                agents = [make_agent(base), make_agent(cand)]; cs = 1
            else:
                agents = [make_agent(cand), make_agent(base)]; cs = 0
            rewards, traj, scores = play_with_trajectory(agents, s)
            pk, fn, dr = holding_stats(traj, cs)
            peaks.append(pk); finals.append(fn); drops.append(dr)
            os_ = 1 - cs
            margins.append((scores[cs] - scores[os_]) / (scores[cs] + scores[os_] + 1.0))
            if scores[cs] > scores[os_]:
                wins += 1
    n = len(seeds) * 2
    return dict(peak=st.mean(peaks), final=st.mean(finals), drop=st.mean(drops) * 100,
                margin=st.mean(margins), wr=wins / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--seed-start", type=int, default=5000)
    ap.add_argument("--weights", default="0.1,0.25,0.5,1.0")
    ap.add_argument("--hold-window", type=float, default=6.0)
    args = ap.parse_args()
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    base = M.ProducerLiteConfig()

    print(f"{'hgw':>6} {'peak':>6} {'final':>6} {'drop%':>6} {'margin':>7} {'wr':>5}")
    print("-" * 42)
    for w in [0.0] + [float(x) for x in args.weights.split(",")]:
        cand = dataclasses.replace(base, hold_gate_weight=w, hold_window=args.hold_window)
        r = eval_cfg(cand, base, seeds)
        tag = "BASE" if w == 0.0 else f"{w:.2f}"
        print(f"{tag:>6} {r['peak']:>6.1f} {r['final']:>6.1f} {r['drop']:>6.1f} "
              f"{r['margin']:>+7.3f} {r['wr']*100:>4.0f}%")


if __name__ == "__main__":
    main()
