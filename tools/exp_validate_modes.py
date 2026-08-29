"""Definitive cross-mode validation of the SHIPPING config: 1v1 + 4p, many maps.

User requirement: confirm the model we'd ship actually generalizes to 1v1 AND
1v1v1v1 AND different maps. HOLDcombo (CONFIG_2P) is validated to death in 1v1, but
CONFIG_4P has NEVER been validated at high power in 4p. This is the gap. We test:
  - 4p: CONFIG_4P (2 of ours) vs 2 of {base, expand, aggressive, concentrate}
  - 1v1: HOLDcombo vs {base, expand} (sanity)
across 2 fresh map-blocks. 'base' = raw ProducerLiteConfig (the untuned 1200 engine).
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
CFG4 = M.CONFIG_4P
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
AGGR = R(BASE, roi_threshold=1.05, max_waves_per_turn=12)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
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
    blocks = {"blk-27k": range(27000, 27040), "blk-28k": range(28000, 28040)}  # 80 games/cell
    log("=== CROSS-MODE VALIDATION of shipping config (1v1 HOLDcombo + 4p CONFIG_4P) ===")
    OPP = {"base": (BASE, BASE), "expand": (EXPAND, EXPAND),
           "aggressive": (AGGR, AGGR), "concentrate": (CONC, CONC)}
    for bname, rng in blocks.items():
        seeds = list(rng)
        log(f"  --- {bname} (4p: 2x CONFIG_4P vs 2x opponent) ---")
        for label, (b1, b4) in OPP.items():
            w, a, b, d = wr(HOLD, CFG4, b1, b4, seeds, "4p")
            verdict = "OK" if w >= 50 else "REGRESSION"
            log(f"  [{bname}] 4p  CONFIG_4P vs {label:<11}: {w:.1f}%  ({a}-{b}-{d})  [{verdict}]")
    # 1v1 sanity on a fresh block
    seeds = list(range(29000, 29050))  # 100 games
    log("  --- 1v1 sanity (HOLDcombo) ---")
    for label, b1 in {"base": BASE, "expand": EXPAND}.items():
        w, a, b, d = wr(HOLD, CFG4, b1, b1, seeds, "1v1")
        log(f"  [blk-29k] 1v1 HOLDcombo vs {label:<11}: {w:.1f}%  ({a}-{b}-{d})")
    log("=== CROSS-MODE VALIDATION DONE ===")
    print("DONE", flush=True)
