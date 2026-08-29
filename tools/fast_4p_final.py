"""Definitive 4p COMBO validation via fast_duel (parallel, paired, big aggregated sample).

COMBO (CONFIG_4P + deft6,h15,b3) beat current CONFIG_4P h2h on 2 blocks. Lock it in:
big aggregated multi-block sample (300 games) vs CONFIG_4P(h2h)+base+pool, plus a small
horizon check (h13/h18) to confirm h15 is right. Ships only if COMBO clearly beats
CONFIG_4P h2h and base on the aggregate.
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
COMBO = R(CFG4, max_defensive_targets=6, horizon=15, reinforce_size_beta=3.0)
COMBO_h13 = R(COMBO, horizon=13)
COMBO_h18 = R(COMBO, horizon=18)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "4p_final.log")


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def show(cfg, opp, seeds, label):
    t0 = time.time()
    aw, bw, dr = pduel(cfg, opp, seeds, mode="4p", workers=14)
    n = aw + bw + dr
    log(f"  {label:<28}: {100*aw/max(n,1):.1f}%  ({aw}-{bw}-{dr})  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    big = list(range(50000, 50150))   # 150 seeds x2 = 300 games, spans a wide block
    sm = list(range(51000, 51060))    # 120 games for the horizon check
    log("=== 4p COMBO DEFINITIVE (fast_duel, 300-game aggregate) ===")
    show(COMBO, CFG4, big, "COMBO vs CONFIG_4P (h2h)")
    show(COMBO, BASE, big, "COMBO vs base")
    show(COMBO, EXPAND, big, "COMBO vs expand")
    show(COMBO, CONC, big, "COMBO vs concentrate")
    log("  -- horizon check (is h15 right?) --")
    show(COMBO_h13, CFG4, sm, "COMBO_h13 vs CONFIG_4P")
    show(COMBO_h18, CFG4, sm, "COMBO_h18 vs CONFIG_4P")
    log("=== 4p COMBO DEFINITIVE DONE ===")
    print("DONE", flush=True)
