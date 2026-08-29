"""Validate the self-play-overfit hypothesis: does a LESS-defensive config beat
HOLDcombo across MANY blocks vs a diverse pool? (Could overturn CONFIG_2P.)

block-81k (paired): LESSDEF beat HOLD +10 vs SPREADER, +10 vs expand, +4 vs base. But
one block lies (HOLD-in-4p lesson). Aggregate across 2 wide blocks, paired same-seeds,
via fast_duel, vs base/expand/concentrate/SPREADER. Accept a new champ only if it beats
HOLD on the AGGREGATE vs MOST of the pool (esp. expand, our ladder nemesis).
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
LESSDEF = R(HOLD, reinforce_size_beta=1.5, max_defensive_targets=3, roi_threshold=1.15)
SPREADY = R(HOLD, reinforce_size_beta=1.0, max_defensive_targets=2, roi_threshold=1.10,
            enable_right_size=True, capture_margin=3.0, max_offensive_targets=16, max_waves_per_turn=8)
MID = R(HOLD, reinforce_size_beta=2.0, max_defensive_targets=4, roi_threshold=1.20)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
SPREADER = R(BASE, target_value_weight=8.0, enable_right_size=True, capture_margin=2.0,
             max_offensive_targets=20, max_waves_per_turn=12, roi_threshold=1.05,
             max_defensive_targets=2, reinforce_size_beta=1.0, min_ships_to_launch=3.0)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "lessdef_run.log")
OPP = {"base": BASE, "expand": EXPAND, "concentrate": CONC, "SPREADER": SPREADER}
CANDS = {"HOLD(ctrl)": HOLD, "LESSDEF": LESSDEF, "SPREADY": SPREADY, "MID": MID}


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def rate(a, b, seeds):
    aw, bw, dr = pduel(a, b, seeds, mode="1v1", workers=14)
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1)


if __name__ == "__main__":
    # two wide fresh blocks, aggregated (paired: every candidate sees the same seeds)
    seeds = list(range(82000, 82100)) + list(range(83000, 83100))  # 200 seeds x2 = 400 games/cell
    log("=== LESSDEF validation (400-game aggregate, 2 blocks, paired, vs diverse pool) ===")
    for cname, cfg in CANDS.items():
        row = []
        for oname, o in OPP.items():
            t0 = time.time(); w = rate(cfg, o, seeds)
            row.append(f"{oname}={w:.0f}%")
        log(f"  {cname:<11}: " + "  ".join(row))
    log("  (champion = beats HOLD(ctrl) on aggregate vs most of pool, esp. expand)")
    log("=== LESSDEF validation DONE ===")
    print("DONE", flush=True)
