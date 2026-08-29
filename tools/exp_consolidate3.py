"""Third independent block, high power: decisive confirmation of cons.70 vs expand.

Two blocks agree cons.70 helps vs the expand archetype (+3pt seeds-21000s, +5pt
seeds-22000s) — the exact ladder loss-mode. But h2h vs HOLD was dead-even, so before
baking cons.70 into the shipped config we confirm the vs-expand/vs-base edge on a
THIRD fresh block at 200 games/cell (~±3.5pt SE). Also re-checks vs concentrate and
the public 1224 bot (must stay 100%, no regression).
"""
from __future__ import annotations
import sys, os, dataclasses, time, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import main as M
import harness as H
import tools.vs_public as VP
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
CONS = R(HOLD, enable_consolidate=True, consolidate_ratio=0.70)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "overnight.log")

OPP = {
    "base":        BASE,
    "expand":      R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16),
    "concentrate": R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4),
}
CANDS = {"HOLD ref": HOLD, "HOLD+cons.70": CONS}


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
    seeds = list(range(23000, 23100))  # 100 fresh seeds x2 = 200 games/cell
    log("=== CONSOLIDATION block-3 high-power confirm (seeds 23000s, 200 games/cell) ===")
    for cname, cfg in CANDS.items():
        for oname, ocfg in OPP.items():
            t0 = time.time()
            w, a, b, d = wr(cfg, ocfg, seeds)
            log(f"  {cname:<13} vs {oname:<11}: {w:.1f}%  ({a}-{b}-{d})  [{time.time()-t0:.0f}s]")
    # public bot must stay 100% (no regression from the deathball pass)
    s2 = list(range(23100, 23140))
    o, p, d = VP.duel_vs_path(lambda: H.make_agent(cfg_1v1=CONS), VP.BOT_1224, s2, "cons.70 vs 1224")
    log(f"  HOLD+cons.70 vs 1224(public): {100*o/(o+p+d):.0f}%  ({o}-{p}-{d})")
    log("=== CONSOLIDATION block-3 confirm DONE ===")
    print("DONE", flush=True)
