"""Generalization test for consolidation: 1v1 AND 4p, multiple map-blocks, no overfit.

User requirement: any logic change must hold across 1v1, 1v1v1v1 (4p), and different
maps (= different seeds; some maps move/resize). All consolidation testing so far was
1v1-only. This runs cons.70 vs HOLD-ref (controlled, identical seeds) in BOTH modes
across TWO fresh map-blocks, plus vs base/expand. Accept only if it does not regress
in 4p and holds the 1v1 vs-expand edge across both blocks.

In 4p, duel() seats 2 of A + 2 of B; cons is carried in cfg_4p so it actually engages.
"""
from __future__ import annotations
import sys, os, dataclasses, time, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import main as M
import harness as H
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
HOLD4 = M.CONFIG_4P
# cons variants carried in BOTH cfg slots so they engage in 1v1 and 4p
CONS = R(HOLD, enable_consolidate=True, consolidate_ratio=0.70)
CONS4 = R(HOLD4, enable_consolidate=True, consolidate_ratio=0.70)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "overnight.log")


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def wr(a1, a4, b1, b4, seeds, mode):
    aw, bw, dr = H.duel(lambda: H.make_agent(cfg_1v1=a1, cfg_4p=a4),
                        lambda: H.make_agent(cfg_1v1=b1, cfg_4p=b4), seeds, mode=mode)
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


if __name__ == "__main__":
    blocks = {"blk-25k": range(25000, 25040), "blk-26k": range(26000, 26040)}  # 2 fresh map sets
    log("=== GENERALIZATION: cons.70 across 1v1 + 4p, 2 map-blocks (80 games/cell 1v1, 80 4p) ===")
    for bname, rng in blocks.items():
        seeds = list(rng)
        # --- 1v1: controlled vs HOLD-ref, plus vs base/expand ---
        for label, (b1, b4) in {
            "HOLDref": (HOLD, HOLD4), "base": (BASE, BASE), "expand": (EXPAND, EXPAND),
        }.items():
            w, a, b, d = wr(CONS, CONS4, b1, b4, seeds, "1v1")
            log(f"  [{bname}] 1v1 cons.70 vs {label:<8}: {w:.1f}%  ({a}-{b}-{d})")
        # --- 4p: 2 cons + 2 opponent ---
        for label, (b1, b4) in {
            "HOLDref": (HOLD, HOLD4), "base": (BASE, BASE), "expand": (EXPAND, EXPAND),
        }.items():
            w, a, b, d = wr(CONS, CONS4, b1, b4, seeds, "4p")
            log(f"  [{bname}] 4p  cons.70 vs {label:<8}: {w:.1f}%  ({a}-{b}-{d})")
    log("=== GENERALIZATION test DONE ===")
    print("DONE", flush=True)
