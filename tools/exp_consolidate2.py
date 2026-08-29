"""Held-out validation + ratio sweep for the consolidation (deathball) pass.

First test (seeds 21000s) showed HOLD+cons.70 beats HOLD ref by ~+4pt vs base,
+3 vs expand, +4 vs aggressive on IDENTICAL seeds; cons1.0 over-triggers (30%).
This re-validates on a FRESH held-out block and maps the trigger-ratio curve, plus
a direct head-to-head vs HOLD. Accept cons only if it replicates the edge here.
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
    "base":   BASE,
    "expand": R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16),
}
CANDS = {
    "HOLD ref":     HOLD,
    "HOLD+cons.60": R(HOLD, enable_consolidate=True, consolidate_ratio=0.60),
    "HOLD+cons.70": R(HOLD, enable_consolidate=True, consolidate_ratio=0.70),
    "HOLD+cons.75": R(HOLD, enable_consolidate=True, consolidate_ratio=0.75),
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
    seeds = list(range(22000, 22060))  # 60 HELD-OUT seeds x2 = 120 games/cell
    log("=== CONSOLIDATION held-out validation (seeds 22000s, 120 games/cell) ===")
    for cname, cfg in CANDS.items():
        for oname, ocfg in OPP.items():
            t0 = time.time()
            w, a, b, d = wr(cfg, ocfg, seeds)
            log(f"  {cname:<13} vs {oname:<7}: {w:.1f}%  ({a}-{b}-{d})  [{time.time()-t0:.0f}s]")
    # decisive head-to-head: does consolidation beat plain HOLDcombo?
    for ratio in (0.60, 0.70, 0.75):
        cfg = R(HOLD, enable_consolidate=True, consolidate_ratio=ratio)
        w, a, b, d = wr(cfg, HOLD, seeds)
        log(f"  HOLD+cons{ratio:.2f} vs HOLDcombo (h2h): {w:.1f}%  ({a}-{b}-{d}) -- accept if >53%")
    log("=== CONSOLIDATION held-out validation DONE ===")
    print("DONE", flush=True)
