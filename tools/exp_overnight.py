"""Autonomous overnight experiment runner — large-sample, anti-overfit.

Validates candidate ideas against the 1200 base + diverse pool with LARGE samples
(100 games/cell) on FRESH seeds, since 40-game cells proved too noisy (±15%).
Appends results to logs/overnight.log so progress survives across runs.

Idea under test (round 1): phase-specific AGGRESSIVE OPENING (early_expansion_turns).
Research-backed: "production advantage wins; every ship not heading to a planet is
wasted"; top-10 out-open us (5.0 vs 4.2 planets@t30). Grab the production base fast,
then consolidate (HOLDcombo).
"""
from __future__ import annotations
import sys, os, dataclasses, time, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))

import main as M
import harness as H
import tools.pool_eval as PE
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "overnight.log")


def log(msg):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def vs(cfg, opp_builder, seeds):
    aw, bw, dr = PE.duel(PE.cfg_builder(cfg), opp_builder, seeds)
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


if __name__ == "__main__":
    t0 = time.time()
    seeds = list(range(8000, 8050))   # 50 FRESH seeds x2 = 100 games/cell
    log("=== ROUND 1: aggressive opening (early_expansion_turns) — 100 games/cell ===")

    # Phase 1: sweep early_expansion_turns vs base (the key reference).
    cands = {
        "HOLD (no early)":  HOLD,
        "HOLD+early30":     R(HOLD, early_expansion_turns=30),
        "HOLD+early45":     R(HOLD, early_expansion_turns=45),
        "HOLD+early60":     R(HOLD, early_expansion_turns=60),
    }
    base_builder = PE.cfg_builder(BASE)
    results = {}
    for name, cfg in cands.items():
        wr, aw, bw, dr = vs(cfg, base_builder, seeds)
        results[name] = wr
        log(f"  {name:<18} vs base: {wr:.1f}%  ({aw}-{bw}-{dr})")

    best_name = max(results, key=results.get)
    log(f"  --> best vs base: {best_name} ({results[best_name]:.1f}%)")

    # Phase 2: validate the best early-variant on the diverse pool.
    best_cfg = cands[best_name]
    log(f"=== ROUND 1 Phase 2: {best_name} vs diverse pool (100 games/cell) ===")
    pool = ["1200_base", "expand", "aggressive", "concentrate", "turtle"]
    rates = []
    for oname in pool:
        wr, aw, bw, dr = vs(best_cfg, PE.OPPONENTS[oname], seeds)
        rates.append(wr)
        log(f"  {best_name} vs {oname:<12}: {wr:.1f}%  ({aw}-{bw}-{dr})")
    log(f"  pool AVG: {sum(rates)/len(rates):.1f}%  (HOLDcombo baseline was ~63-67%)")
    log(f"=== ROUND 1 DONE in {(time.time()-t0)/60:.1f} min ===")
    print("DONE", flush=True)
