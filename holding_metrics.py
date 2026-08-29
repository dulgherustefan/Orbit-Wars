"""Offline HOLDING metric — the trustworthy design loop for bet A.

Win-rate in self-play does NOT predict ladder ELO (v48 lesson). But the
replay analysis showed that drop% = (peak_planets - final_planets)/peak is a
STRUCTURAL property that tracks ladder wins tightly (winners 8-18%, our bot
33%, losers 42-100%). It measures "do you hold what you take" rather than
"do you beat this one opponent", so it should generalize.

We run a candidate config vs a fixed sparring opponent over N seeds and report,
for the CANDIDATE seat: mean peak planets, mean final planets, drop%, plus
ship-score margin. A good bet-A change LOWERS drop% without lowering peak.

  python3 holding_metrics.py --seeds 16
  python3 holding_metrics.py --seeds 16 --opp v47
"""
from __future__ import annotations
import argparse, statistics as st
import torch
from harness import M, make_agent


def play_with_trajectory(agents, seed):
    """Run a game; return (rewards, planet_counts[turn][player], ship_scores)."""
    from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": int(seed)})
    env.run(agents)
    n = len(agents)
    traj = []  # per turn: list of planet counts per player
    for step in env.steps:
        obs = step[0]["observation"]
        counts = [0] * n
        for p in obs.get("planets", []):
            o = int(p[1])
            if 0 <= o < n:
                counts[o] += 1
        traj.append(counts)
    final = env.steps[-1]
    rewards = [s["reward"] for s in final]
    # ship score from final obs
    obs = env.steps[-1][0]["observation"]
    scores = [0.0] * n
    for p in obs.get("planets", []):
        if int(p[1]) >= 0:
            scores[int(p[1])] += float(p[5])
    for f in obs.get("fleets", []):
        scores[int(f[1])] += float(f[6])
    return rewards, traj, scores


def holding_stats(traj, seat):
    """peak, final, drop% for one seat over a trajectory."""
    series = [t[seat] for t in traj if seat < len(t)]
    if not series:
        return 0, 0, 0.0
    peak = max(series)
    final = series[-1]
    drop = (peak - final) / max(peak, 1)
    return peak, final, drop


def evaluate(cand_cfg, opp_cfg, seeds, cfg4p=None):
    peaks, finals, drops, margins, wins = [], [], [], [], 0
    cfg4p = cfg4p if cfg4p is not None else M.CONFIG_4P
    for s in seeds:
        for swap in (False, True):
            if swap:
                agents = [make_agent(opp_cfg, cfg4p), make_agent(cand_cfg, cfg4p)]
                cand_seat = 1
            else:
                agents = [make_agent(cand_cfg, cfg4p), make_agent(opp_cfg, cfg4p)]
                cand_seat = 0
            rewards, traj, scores = play_with_trajectory(agents, s)
            peak, final, drop = holding_stats(traj, cand_seat)
            peaks.append(peak); finals.append(final); drops.append(drop)
            opp_seat = 1 - cand_seat
            sc, so = scores[cand_seat], scores[opp_seat]
            margins.append((sc - so) / (sc + so + 1.0))
            ra, ro = rewards[cand_seat], rewards[opp_seat]
            if ra is None or ro is None:
                won = sc > so  # fall back to ship score
            else:
                won = ra > ro
            if won:
                wins += 1
    n = len(seeds) * 2
    return {
        "peak": st.mean(peaks), "final": st.mean(finals),
        "drop%": st.mean(drops) * 100, "margin": st.mean(margins),
        "winrate": wins / n, "n": n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--seed-start", type=int, default=5000)
    ap.add_argument("--opp", default="self", choices=["self", "v47"])
    args = ap.parse_args()
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))

    cand = M.ProducerLiteConfig()  # current base (intruder 1205)
    opp = M.ProducerLiteConfig()
    r = evaluate(cand, opp, seeds)
    print(f"BASE (intruder) vs self over {r['n']} games:")
    print(f"  peak={r['peak']:.1f}  final={r['final']:.1f}  drop={r['drop%']:.1f}%  "
          f"margin={r['margin']:+.3f}  winrate={r['winrate']*100:.0f}%")


if __name__ == "__main__":
    main()
