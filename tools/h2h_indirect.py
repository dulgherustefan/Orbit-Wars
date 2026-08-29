"""Mine from public 1224: indirect (positional) wealth in target ranking.
Test MID25 + indirect_wealth_weight vs MID25 head-to-head (the fair decider test).
>52% = real improvement. 1v1 vs MID25, 4p vs COMBO."""
from __future__ import annotations
import sys, os, dataclasses, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import warnings; warnings.filterwarnings("ignore")
import main as M
from fast_duel import pduel
R = dataclasses.replace
MID25 = M.CONFIG_2P
COMBO = M.CONFIG_4P
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "h2h_indirect.log")

WEIGHTS = [0.3, 0.6, 1.0, 2.0]


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def h2h(cand, base, seeds, mode, c4=None, b4=None):
    aw, bw, dr = pduel(cand, base, seeds, mode=mode, workers=14, cfg_a4=c4, cfg_b4=b4)
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


if __name__ == "__main__":
    s1 = list(range(31000, 31120)) + list(range(32000, 32120))  # 480 games
    s4 = list(range(31000, 31080)) + list(range(32000, 32080))  # 320 4p games
    log("=== INDIRECT-WEALTH graft HEAD-TO-HEAD vs champion (>52% = real improvement) ===")
    log("  -- 1v1: MID25+iww vs MID25 --")
    for w in WEIGHTS:
        cfg = R(MID25, indirect_wealth_weight=w)
        wr, a, b, d = h2h(cfg, MID25, s1, "1v1")
        log(f"    iww={w:<4}: {wr:5.1f}%  ({a}-{b}-{d})")
    log("  -- 4p: COMBO+iww vs COMBO --")
    for w in WEIGHTS:
        cfg = R(COMBO, indirect_wealth_weight=w)
        wr, a, b, d = h2h(cfg, COMBO, s4, "4p", c4=cfg, b4=COMBO)
        log(f"    iww={w:<4}: {wr:5.1f}%  ({a}-{b}-{d})")
    log("=== DONE ===")
    print("DONE", flush=True)
