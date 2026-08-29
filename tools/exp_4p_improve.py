"""Improve the 4p config — cross-mode validation found CONFIG_4P ~46-47% (below even)
vs a range of archetypes in 4p, while HOLDcombo dominates 1v1.

Suspicious CONFIG_4P values for a 3-opponent game: max_defensive_targets=2 (too few
threats covered), horizon=13 (low). Test principled variants vs base-4p AND expand-4p
on a fresh block; control = CONFIG_4P. Also test whether the 1v1 champion (HOLDcombo)
generalizes to 4p better than the specialized config. Stage-2 re-validation follows
for any winner (anti-overfit). 100 games/cell.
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
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "overnight.log")

OPP = {"base": BASE, "expand": EXPAND}
CANDS = {
    "CFG4 ref":        CFG4,
    "HOLD-in-4p":      HOLD,                                                  # 1v1 champ in 4p
    "CFG4+deft6+b3":   R(CFG4, max_defensive_targets=6, reinforce_size_beta=3.0),
    "CFG4+deft4+h15":  R(CFG4, max_defensive_targets=4, horizon=15),
    "CFG4+deft6+h15+b3": R(CFG4, max_defensive_targets=6, horizon=15, reinforce_size_beta=3.0),
}


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def wr4(cand, opp, seeds):
    aw, bw, dr = H.duel(lambda: H.make_agent(cfg_4p=cand),
                        lambda: H.make_agent(cfg_4p=opp), seeds, mode="4p")
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


if __name__ == "__main__":
    seeds = list(range(30000, 30050))  # 50 seeds x2 = 100 games/cell, fresh block
    log("=== 4p CONFIG improvement (vs base-4p + expand-4p, 100 games/cell, blk-30k) ===")
    for cname, cfg in CANDS.items():
        row = []
        for oname, ocfg in OPP.items():
            t0 = time.time()
            w, a, b, d = wr4(cfg, ocfg, seeds)
            row.append(f"{oname}={w:.0f}%")
            log(f"  {cname:<20} vs {oname:<7}: {w:.1f}%  ({a}-{b}-{d})  [{time.time()-t0:.0f}s]")
        log(f"  --> {cname:<20}: " + "  ".join(row))
    log("=== 4p CONFIG improvement DONE ===")
    print("DONE", flush=True)
