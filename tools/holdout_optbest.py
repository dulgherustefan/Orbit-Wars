"""Held-out paired validation of the overnight Optuna best vs MID25 / HOLD, on fresh
blocks (same seeds, cached). Optuna ran on rotating blocks so its 0.634 isn't directly
comparable to MID25's trial-0 0.537 — confirm head-to-head here.
"""
from __future__ import annotations
import sys, os, dataclasses, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import warnings; warnings.filterwarnings("ignore")
import main as M
from fast_duel import pduel
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
MID25 = M.CONFIG_2P
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
OPTBEST = R(BASE, target_value_weight=9.802, max_defensive_targets=7, reinforce_size_beta=3.434,
            roi_threshold=1.211, max_offensive_targets=14, max_waves_per_turn=8,
            min_ships_to_launch=2.077, max_sources_per_lane=8)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "holdout_opt.log")
OPP = {"base": BASE, "expand": EXPAND, "concentrate": CONC}
CANDS = {"MID25(ref)": MID25, "HOLD": HOLD, "OPTBEST": OPTBEST}


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def rate(a, b, seeds):
    aw, bw, dr = pduel(a, b, seeds, mode="1v1", workers=14)
    return 100.0 * aw / max(aw + bw + dr, 1)


if __name__ == "__main__":
    seeds = list(range(24000, 24120)) + list(range(25000, 25120))  # 480 games/cell, FRESH 24/25k
    log("=== Optuna-best held-out vs MID25/HOLD (FRESH blk-24/25k, paired) ===")
    for cn, cfg in CANDS.items():
        row = "  ".join(f"{on}={rate(cfg,o,seeds):.0f}%" for on, o in OPP.items())
        log(f"  {cn:<11}: {row}")
    log(f"  OPTBEST vs MID25 (h2h): {rate(OPTBEST, MID25, seeds):.1f}%")
    log(f"  OPTBEST vs HOLD  (h2h): {rate(OPTBEST, HOLD, seeds):.1f}%")
    log("=== DONE ==="); print("DONE", flush=True)
