"""Confirm the learned-scorer edge on FRESH blocks (not search/held-out blocks):
LEARNED vs MID25 h2h + both vs pool, paired; plus 4p (weights on COMBO) vs COMBO.
Decide if it's a real, shippable improvement or block-luck.
"""
from __future__ import annotations
import sys, os, dataclasses, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import warnings; warnings.filterwarnings("ignore")
import main as M
from fast_duel import pduel
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
MID25 = M.CONFIG_2P
COMBO = M.CONFIG_4P
W = (-0.992, 0.862, 1.486, -0.234, -1.399, -1.666)
LEARNED = R(MID25, score_feat_weights=W)
LEARNED4 = R(COMBO, score_feat_weights=W)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "confirm_learned.log")


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def rate(a, b, seeds, mode, a4=None, b4=None):
    aw, bw, dr = pduel(a, b, seeds, mode=mode, workers=14, cfg_a4=a4, cfg_b4=b4)
    return 100.0 * aw / max(aw + bw + dr, 1), aw, bw, dr


if __name__ == "__main__":
    s1 = list(range(18000, 18150)) + list(range(19000, 19150))   # 600 games, FRESH
    s4 = list(range(18000, 18100)) + list(range(19000, 19100))   # 400 4p games
    log("=== CONFIRM learned scorer (FRESH blk-18/19k) ===")
    wr, a, b, d = rate(LEARNED, MID25, s1, "1v1")
    log(f"  LEARNED vs MID25 (h2h): {wr:.1f}%  ({a}-{b}-{d})  [>52% on 600 = real]")
    log("  -- both vs pool (paired) --")
    for nm, opp in [("base", BASE), ("expand", EXPAND), ("concentrate", CONC)]:
        lw, *_ = rate(LEARNED, opp, s1, "1v1")
        mw, *_ = rate(MID25, opp, s1, "1v1")
        log(f"    {nm:<12}: LEARNED={lw:.0f}%  MID25={mw:.0f}%  (Δ={lw-mw:+.0f})")
    log("  -- 4p: LEARNED4 vs COMBO h2h + vs pool --")
    wr4, a4, b4, d4 = rate(LEARNED4, COMBO, s4, "4p", a4=LEARNED4, b4=COMBO)
    log(f"    LEARNED4 vs COMBO (h2h): {wr4:.1f}%  ({a4}-{b4}-{d4})")
    for nm, opp in [("base", BASE), ("expand", EXPAND)]:
        lw, *_ = rate(LEARNED4, opp, s4, "4p", a4=LEARNED4, b4=opp)
        mw, *_ = rate(COMBO, opp, s4, "4p", a4=COMBO, b4=opp)
        log(f"    4p {nm:<10}: LEARNED4={lw:.0f}%  COMBO={mw:.0f}%  (Δ={lw-mw:+.0f})")
    log("=== DONE ===")
    print("DONE", flush=True)
