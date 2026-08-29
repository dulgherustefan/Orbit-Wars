"""Test right-sizing: does sending smaller, just-enough waves raise PEAK planet
count (the win correlate) without worsening drop%? Checked on TWO fresh seed
blocks — keep only if the effect is STABLE across both (negative-screen rule)."""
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
            _, traj, scores = play_with_trajectory(agents, s)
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
    ap.add_argument("--seeds", type=int, default=14)
    ap.add_argument("--margins", default="2,4,8")
    args = ap.parse_args()
    base = M.ProducerLiteConfig()
    blocks = [("A", list(range(5000, 5000 + args.seeds))),
              ("B", list(range(7000, 7000 + args.seeds)))]
    for bname, seeds in blocks:
        print(f"\n=== seed block {bname} ({len(seeds)} seeds x2) ===")
        print(f"{'cfg':>10} {'peak':>6} {'final':>6} {'drop%':>6} {'margin':>7} {'wr':>5}")
        print("-" * 46)
        r = eval_cfg(base, base, seeds)
        print(f"{'BASE':>10} {r['peak']:>6.1f} {r['final']:>6.1f} {r['drop']:>6.1f} {r['margin']:>+7.3f} {r['wr']*100:>4.0f}%")
        for m in [float(x) for x in args.margins.split(",")]:
            cand = dataclasses.replace(base, enable_right_size=True, capture_margin=m)
            r = eval_cfg(cand, base, seeds)
            print(f"{'rs m='+str(m):>10} {r['peak']:>6.1f} {r['final']:>6.1f} {r['drop']:>6.1f} {r['margin']:>+7.3f} {r['wr']*100:>4.0f}%")


if __name__ == "__main__":
    main()
