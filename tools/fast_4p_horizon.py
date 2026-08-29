"""Settle h13 vs h15 for the 4p COMBO, paired same-seeds, via fast_duel.

COMBO vs pool = 55-58% (good). Driver is β=3.0 (deft6-alone failed; deft6+β3 wins).
Horizon 13 vs 15 unclear from different-block checks. Compare both vs base+expand on
the SAME fresh block (paired). h13 keeps 4p compute lower → prefer it if ~equal.
"""
from __future__ import annotations
import sys, os, dataclasses, time, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import main as M
from fast_duel import pduel
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
CFG4 = M.CONFIG_4P
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
H15 = R(CFG4, max_defensive_targets=6, horizon=15, reinforce_size_beta=3.0)
H13 = R(CFG4, max_defensive_targets=6, horizon=13, reinforce_size_beta=3.0)
# also test the simplest variant: deft6+b3 at default config (sanity that b3 is the driver)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "4p_horizon.log")


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True)
    open(LOG, "a").write(line + "\n")


def show(cfg, opp, seeds, label):
    t0 = time.time(); aw, bw, dr = pduel(cfg, opp, seeds, mode="4p", workers=14)
    n = aw + bw + dr
    log(f"  {label:<24}: {100*aw/max(n,1):.1f}%  ({aw}-{bw}-{dr})  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    seeds = list(range(52000, 52100))  # 200 games/cell, same seeds for both horizons (paired)
    log("=== 4p horizon settle: h13 vs h15 (paired, vs base+expand+concentrate) ===")
    for opp, on in [(BASE, "base"), (EXPAND, "expand"), (CONC, "concentrate")]:
        show(H15, opp, seeds, f"COMBO_h15 vs {on}")
        show(H13, opp, seeds, f"COMBO_h13 vs {on}")
    log("=== 4p horizon settle DONE ===")
    print("DONE", flush=True)
