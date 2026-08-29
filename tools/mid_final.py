"""FINAL fresh-block confirm + pick among MID variants before adopting as CONFIG_2P.

MID confirmed > HOLD on blk-82/83k AND blk-84/85k (base+expand, h2h 54.5%). Two
independent block-sets agree -> not block luck. This is the 3rd fresh block (90k) to
pick the best MID variant. Champion = beats HOLD vs base AND expand AND h2h here too,
best avg over pool. Paired, fast_duel.
"""
from __future__ import annotations
import sys, os, dataclasses, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import main as M
from fast_duel import pduel
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
MID = R(HOLD, reinforce_size_beta=2.0, max_defensive_targets=4, roi_threshold=1.20)
MID6 = R(HOLD, reinforce_size_beta=2.0, max_defensive_targets=6, roi_threshold=1.20)
MID25 = R(HOLD, reinforce_size_beta=2.5, max_defensive_targets=6, roi_threshold=1.20)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "mid_final.log")
OPP = {"base": BASE, "expand": EXPAND, "concentrate": CONC}
CANDS = {"MID(b2,d4)": MID, "MID6(b2,d6)": MID6, "MID25(b2.5,d6)": MID25}


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def rate(a, b, seeds):
    aw, bw, dr = pduel(a, b, seeds, mode="1v1", workers=14)
    return 100.0 * aw / max(aw + bw + dr, 1)


if __name__ == "__main__":
    seeds = list(range(90000, 90100)) + list(range(91000, 91100))  # 400 games/cell, FRESH 90/91k
    log("=== MID FINAL pick (FRESH blk-90/91k, 400-game, paired) ===")
    log(f"  HOLD(ctrl)    : base={rate(HOLD,BASE,seeds):.0f}%  expand={rate(HOLD,EXPAND,seeds):.0f}%  conc={rate(HOLD,CONC,seeds):.0f}%")
    for cname, cfg in CANDS.items():
        b = rate(cfg, BASE, seeds); e = rate(cfg, EXPAND, seeds); c = rate(cfg, CONC, seeds)
        h = rate(cfg, HOLD, seeds)
        log(f"  {cname:<14}: base={b:.0f}%  expand={e:.0f}%  conc={c:.0f}%  h2h-HOLD={h:.1f}%  avg={(b+e+c)/3:.1f}%")
    log("=== MID FINAL DONE ===")
    print("DONE", flush=True)
