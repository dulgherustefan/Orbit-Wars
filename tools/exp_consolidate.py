"""Test the consolidation / deathball pass (cascade-to-zero fix).

Hypothesis: when matched/losing, rallying spare ships onto our strongest planet
(dropping _plan_regroup's self-defeating still_mine gate) survives a concentrator's
bank instead of cascading to 0. Must help vs concentrate/expand WITHOUT regressing
vs base. 100 games/cell to clear the ±15% 40-game noise floor.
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
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "overnight.log")

OPP = {
    "base":        BASE,
    "expand":      R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16),
    "aggressive":  R(BASE, roi_threshold=1.05, max_waves_per_turn=12),
    "concentrate": R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4),
}

# Candidates: HOLDcombo ref, and HOLDcombo + consolidation at a few trigger ratios.
CANDS = {
    "HOLD ref":      HOLD,
    "HOLD+cons.85":  R(HOLD, enable_consolidate=True, consolidate_ratio=0.85),
    "HOLD+cons1.0":  R(HOLD, enable_consolidate=True, consolidate_ratio=1.0),
    "HOLD+cons.70":  R(HOLD, enable_consolidate=True, consolidate_ratio=0.70),
}


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def wr(a, b, seeds):
    aw, bw, dr = H.duel(lambda: H.make_agent(cfg_1v1=a),
                        lambda: H.make_agent(cfg_1v1=b), seeds, mode="1v1")
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


if __name__ == "__main__":
    seeds = list(range(21000, 21050))  # 50 fresh seeds x2 = 100 games/cell
    log("=== CONSOLIDATION (deathball) test: 100 games/cell vs archetype pool ===")
    for cname, cfg in CANDS.items():
        row = []
        for oname, ocfg in OPP.items():
            t0 = time.time()
            w, a, b, d = wr(cfg, ocfg, seeds)
            row.append(f"{oname}={w:.0f}%({a}-{b})")
            log(f"  {cname:<14} vs {oname:<11}: {w:.1f}%  ({a}-{b}-{d})  [{time.time()-t0:.0f}s]")
        log(f"  --> {cname:<14}: " + "  ".join(row))
    log("=== CONSOLIDATION test DONE ===")
    print("DONE", flush=True)
