"""Definitive test of the user's question: does adding each strategy to MID25 IMPROVE it?
Head-to-head vs MID25 (the fair test — a better decider beats a worse one h2h, NOT
subject to the symmetric-expansion self-play bias). Any candidate >52% h2h is a real
improvement to adopt. 1v1 vs MID25 and 4p vs COMBO.
"""
from __future__ import annotations
import sys, os, dataclasses, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import warnings; warnings.filterwarnings("ignore")
import main as M
from fast_duel import pduel
R = dataclasses.replace
MID25 = M.CONFIG_2P
COMBO = M.CONFIG_4P
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "h2h_strat.log")

# strategy additions on MID25 (1v1)
C2 = {
    "right_size_m2":  R(MID25, enable_right_size=True, capture_margin=2.0, max_offensive_targets=16),
    "right_size_m3":  R(MID25, enable_right_size=True, capture_margin=3.0),
    "cheap_tvw3":     R(MID25, target_value_weight=3.0, max_offensive_targets=16, max_waves_per_turn=8),
    "rs+cheap":       R(MID25, enable_right_size=True, capture_margin=2.0, target_value_weight=4.0,
                        max_offensive_targets=18, max_waves_per_turn=8, min_ships_to_launch=3.0),
    "more_targets":   R(MID25, max_offensive_targets=18, max_waves_per_turn=8),
    "mopup_on":       R(MID25, enable_neutral_mopup=True),
}
# on COMBO (4p)
C4 = {
    "right_size_m2": R(COMBO, enable_right_size=True, capture_margin=2.0, max_offensive_targets=14),
    "rs+cheap":      R(COMBO, enable_right_size=True, capture_margin=2.0, target_value_weight=4.0,
                       max_offensive_targets=16, max_waves_per_turn=7, min_ships_to_launch=3.0),
    "more_targets":  R(COMBO, max_offensive_targets=16, max_waves_per_turn=7),
}


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def h2h(cand, base, seeds, mode, c4=None, b4=None):
    aw, bw, dr = pduel(cand, base, seeds, mode=mode, workers=14, cfg_a4=c4, cfg_b4=b4)
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


if __name__ == "__main__":
    s1 = list(range(31000, 31120)) + list(range(32000, 32120))  # 480 games
    s4 = list(range(31000, 31080)) + list(range(32000, 32080))  # 320 4p games
    log("=== Strategy additions HEAD-TO-HEAD vs champion (>52% = real improvement) ===")
    log("  -- 1v1 vs MID25 --")
    for nm, cfg in C2.items():
        wr, a, b, d = h2h(cfg, MID25, s1, "1v1")
        log(f"    {nm:<15}: {wr:5.1f}%  ({a}-{b}-{d})")
    log("  -- 4p vs COMBO --")
    for nm, cfg in C4.items():
        wr, a, b, d = h2h(cfg, COMBO, s4, "4p", c4=cfg, b4=COMBO)
        log(f"    {nm:<15}: {wr:5.1f}%  ({a}-{b}-{d})")
    log("=== DONE ===")
    print("DONE", flush=True)
