"""Test the self-play-overfit hypothesis: is HOLDcombo too DEFENSIVE for the ladder?

Every 1v1 ladder loss = out-banked at parity because we hold fewer planets and hoard
ships (Pershin: 646 ships on 4 planets vs opp's 8). Top-10 reach 24 planets vs our
13-18. Self-play is symmetric so it can't reveal this (both hoard equally → neutral).
A strong SPREADER opponent (mimics ladder winners: many planets, minimal garrisons)
is non-symmetric, so it CAN. If a LESS-defensive config beats the spreader better than
HOLDcombo, that's evidence HOLDcombo is self-play-overfit and the ladder wants spread.

Step 1: verify SPREADER actually reaches a high planet peak.
Step 2: HOLDcombo vs less-defensive variants, all vs SPREADER + base + expand (paired).
"""
from __future__ import annotations
import sys, os, dataclasses, time, datetime, statistics as st
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import main as M
import harness as H
from fast_duel import pduel
from kaggle_environments import make
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
# Aggressive spreader: minimal capture fleets, grab everything, don't hoard.
SPREADER = R(BASE, target_value_weight=8.0, enable_right_size=True, capture_margin=2.0,
             max_offensive_targets=20, max_waves_per_turn=12, roi_threshold=1.05,
             max_defensive_targets=2, reinforce_size_beta=1.0, min_ships_to_launch=3.0)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
# Less-defensive variants of HOLD (toward spreading): lower beta, fewer def targets, lower roi
LESSDEF = R(HOLD, reinforce_size_beta=1.5, max_defensive_targets=3, roi_threshold=1.15)
SPREADY = R(HOLD, reinforce_size_beta=1.0, max_defensive_targets=2, roi_threshold=1.10,
            enable_right_size=True, capture_margin=3.0, max_offensive_targets=16, max_waves_per_turn=8)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "spreader_run.log")


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def peak_planets(cfg, seeds):
    """Self-play a cfg; return avg peak planets reached (sanity that SPREADER spreads)."""
    peaks = []
    for s in seeds:
        env = make("orbit_wars", configuration={"seed": int(s)})
        env.run([H.make_agent(cfg_1v1=cfg), H.make_agent(cfg_1v1=cfg)])
        for seat in (0, 1):
            mx = 0
            for stp in env.steps:
                o = stp[seat].get("observation") or {}
                mx = max(mx, sum(1 for p in (o.get("planets") or []) if int(p[1]) == seat))
            peaks.append(mx)
    return st.mean(peaks)


def rate(a, b, seeds):
    aw, bw, dr = pduel(a, b, seeds, mode="1v1", workers=14)
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


if __name__ == "__main__":
    log("=== SPREADER test: is HOLDcombo too defensive for the ladder? ===")
    sp = peak_planets(SPREADER, range(80000, 80006))
    hp = peak_planets(HOLD, range(80000, 80006))
    log(f"  peak planets self-play: SPREADER={sp:.1f}  HOLD={hp:.1f}  (top-10 reach ~24)")
    seeds = list(range(81000, 81080))  # 160 games/cell, paired
    for cname, cfg in {"HOLD": HOLD, "LESSDEF": LESSDEF, "SPREADY": SPREADY}.items():
        row = []
        for oname, o in {"SPREADER": SPREADER, "base": BASE, "expand": EXPAND}.items():
            w, a, b, d = rate(cfg, o, seeds)
            row.append(f"{oname}={w:.0f}%")
        log(f"  {cname:<8}: " + "  ".join(row))
    log("  (if LESSDEF/SPREADY beat SPREADER more than HOLD does -> HOLD is self-play-overfit)")
    log("=== SPREADER test DONE ===")
    print("DONE", flush=True)
