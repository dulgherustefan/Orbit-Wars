"""Fine-tune around the validated 4p COMBO (4p was under-tuned; maybe more to gain).

COMBO = CONFIG_4P now (deft6, h15, b3, waves5). Sweep nearby knobs vs base+expand
(discriminating opponents), paired same-seeds, via fast_duel. Stage-1 screen at 100
games on one block; any clear winner over COMBO gets a fresh-block confirm next.
Anti-overfit: trust only candidates that beat COMBO on the paired comparison here AND
survive a 2nd-block confirm.
"""
from __future__ import annotations
import sys, os, dataclasses, time, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import main as M
from fast_duel import pduel
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
COMBO = M.CONFIG_4P  # already = deft6,h15,b3,waves5,tvw8
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "4p_tune.log")
CANDS = {
    "COMBO ref":   COMBO,
    "deft8":       R(COMBO, max_defensive_targets=8),
    "beta3.5":     R(COMBO, reinforce_size_beta=3.5),
    "beta4":       R(COMBO, reinforce_size_beta=4.0),
    "h16":         R(COMBO, horizon=16),
    "h17":         R(COMBO, horizon=17),
    "waves6":      R(COMBO, max_waves_per_turn=6),
    "deft8+beta4": R(COMBO, max_defensive_targets=8, reinforce_size_beta=4.0),
}


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True)
    open(LOG, "a").write(line + "\n")


def rate(cfg, opp, seeds):
    aw, bw, dr = pduel(cfg, opp, seeds, mode="4p", workers=14)
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


if __name__ == "__main__":
    seeds = list(range(53000, 53050))  # 100 games/cell, paired same seeds
    log("=== 4p FINE-TUNE around COMBO (fast_duel, 100 games/cell, blk-53k) ===")
    for cname, cfg in CANDS.items():
        wb, ab, bb, db = rate(cfg, BASE, seeds)
        we, ae, be, de = rate(cfg, EXPAND, seeds)
        log(f"  {cname:<13}: base={wb:.0f}% ({ab}-{bb})  expand={we:.0f}% ({ae}-{be})  avg={(wb+we)/2:.0f}%")
    log("  (COMBO ref is the bar; a candidate must clearly beat it on BOTH to warrant a 2nd-block confirm)")
    log("=== 4p FINE-TUNE DONE ===")
    print("DONE", flush=True)
