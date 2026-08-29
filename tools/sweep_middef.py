"""Confirm MID (moderate defense reduction) vs HOLDcombo on FRESH blocks.

400-game aggregate (blk-82/83k): MID (b2,deft4,roi1.2) beat HOLD vs base+3/expand+3/
SPREADER+8, lost concentrate-4. Margins ~1.2sigma -> need fresh-block confirm before
trusting. Test HOLD vs MID + nearby variants vs base/expand/concentrate on blk-84/85k,
paired, fast_duel. Champion must beat HOLD vs base AND expand on these FRESH blocks
without giving up too much vs concentrate.
"""
from __future__ import annotations
import sys, os, dataclasses, time, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import main as M
from fast_duel import pduel
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
MID = R(HOLD, reinforce_size_beta=2.0, max_defensive_targets=4, roi_threshold=1.20)
MID6 = R(HOLD, reinforce_size_beta=2.0, max_defensive_targets=6, roi_threshold=1.20)  # keep def targets
MID25 = R(HOLD, reinforce_size_beta=2.5, max_defensive_targets=6, roi_threshold=1.20)  # gentler
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "middef_run.log")
OPP = {"base": BASE, "expand": EXPAND, "concentrate": CONC}
CANDS = {"HOLD(ctrl)": HOLD, "MID(b2,d4)": MID, "MID6(b2,d6)": MID6, "MID25(b2.5,d6)": MID25}


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def rate(a, b, seeds):
    aw, bw, dr = pduel(a, b, seeds, mode="1v1", workers=14)
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1)


if __name__ == "__main__":
    seeds = list(range(84000, 84100)) + list(range(85000, 85100))  # 400 games/cell, FRESH blocks
    log("=== MID confirm (FRESH blk-84/85k, 400-game aggregate, paired) ===")
    for cname, cfg in CANDS.items():
        row = [f"{on}={rate(cfg, o, seeds):.0f}%" for on, o in OPP.items()]
        log(f"  {cname:<14}: " + "  ".join(row))
    # head-to-head: does MID actually beat HOLD directly?
    log(f"  MID vs HOLD (h2h): {rate(MID, HOLD, seeds):.1f}%")
    log("=== MID confirm DONE ===")
    print("DONE", flush=True)
