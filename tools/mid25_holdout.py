"""Held-out 4th-block confirm of the SHIPPED CONFIG_2P (=MID25) on a fresh block (16k).

3 blocks already agree MID25 > HOLD. This validates the actual shipped config object
(import M.CONFIG_2P, not a hand-rebuilt copy) on seeds never used in any prior sweep,
vs the discriminating opponents (base, expand) + h2h vs the old HOLD champion. Cache
makes control rows ~free. Accept (already shipped) stands if CONFIG_2P beats HOLD vs
base AND expand AND h2h here too.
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
SHIP = M.CONFIG_2P  # whatever is actually shipped (should be MID25)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "mid25_holdout.log")


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def rate(a, b, seeds):
    aw, bw, dr = pduel(a, b, seeds, mode="1v1", workers=14)
    return 100.0 * aw / max(aw + bw + dr, 1)


if __name__ == "__main__":
    seeds = list(range(16000, 16100)) + list(range(17000, 17100))  # 400 games/cell, FRESH 16/17k
    log(f"=== MID25 HELD-OUT (shipped CONFIG_2P) blk-16/17k ===  CONFIG_2P={SHIP}")
    log(f"  HOLD(ctrl): base={rate(HOLD,BASE,seeds):.0f}%  expand={rate(HOLD,EXPAND,seeds):.0f}%  conc={rate(HOLD,CONC,seeds):.0f}%")
    log(f"  SHIP(MID25): base={rate(SHIP,BASE,seeds):.0f}%  expand={rate(SHIP,EXPAND,seeds):.0f}%  conc={rate(SHIP,CONC,seeds):.0f}%  h2h-HOLD={rate(SHIP,HOLD,seeds):.1f}%")
    log("=== MID25 HELD-OUT DONE ===")
    print("DONE", flush=True)
