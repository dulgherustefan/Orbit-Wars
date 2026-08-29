"""Fix the REAL ladder loss mode (from holdcombo-1243 loss replays): opening/midgame
EXPANSION STALL — we sit on idle ships (33-57 idle at t12-30) with 16-22 free neutrals
and launch ~nothing (1.1 launches/turn in losses vs 2.0 in wins), top out at ~11
planets (wins reach 26), then get ground to 0. The disabled `early_expansion` knob
targets exactly this. Asymmetric matchup is NOT self-play-blind: a bot that grabs the
board faster reaches a higher peak and should beat one that sits.

Measure BOTH winrate (pduel, cached, large sample) AND mean peak planets reached
(small harness sample) for early-expansion variants over MID25, vs base/expand/HOLD.
A real win = lifts our peak planets AND wins vs base+expand without pool regression.
"""
from __future__ import annotations
import sys, os, dataclasses, datetime, statistics as st
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import warnings; warnings.filterwarnings("ignore")
import main as M
import harness as H
from fast_duel import pduel
from kaggle_environments import make
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
MID25 = M.CONFIG_2P  # current ship
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
# early-expansion variants on top of MID25
EE30 = R(MID25, early_expansion_turns=30)
EE60 = R(MID25, early_expansion_turns=60)
EE60A = R(MID25, early_expansion_turns=60, early_expansion_roi=1.05, early_expansion_min_ships=2.0,
          early_expansion_extra_waves=3, early_expansion_extra_targets=6)
EE100A = R(MID25, early_expansion_turns=100, early_expansion_roi=1.05, early_expansion_min_ships=2.0,
           early_expansion_extra_waves=3, early_expansion_extra_targets=6)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "earlyexp.log")
CANDS = {"MID25(ref)": MID25, "EE30": EE30, "EE60": EE60, "EE60A": EE60A, "EE100A": EE100A}
OPP = {"base": BASE, "expand": EXPAND, "HOLD": HOLD}


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def rate(a, b, seeds):
    aw, bw, dr = pduel(a, b, seeds, mode="1v1", workers=14)
    return 100.0 * aw / max(aw + bw + dr, 1)


def peak_vs(cfg, opp, seeds):
    """Mean peak planets cfg reaches when playing opp (asymmetric, seat 0)."""
    pks = []
    for s in seeds:
        env = make("orbit_wars", configuration={"seed": int(s)})
        env.run([H.make_agent(cfg_1v1=cfg), H.make_agent(cfg_1v1=opp)])
        mx = 0
        for stp in env.steps:
            o = stp[0].get("observation") or {}
            mx = max(mx, sum(1 for p in (o.get("planets") or []) if int(p[1]) == 0))
        pks.append(mx)
    return st.mean(pks)


if __name__ == "__main__":
    wseeds = list(range(20000, 20100)) + list(range(21000, 21100))  # 400 games/cell winrate
    pseeds = list(range(20000, 20012))  # 12 games peak-planet probe (slower, serial)
    log("=== EARLY-EXPANSION fix (winrate + peak planets), blk-20/21k ===")
    for cname, cfg in CANDS.items():
        wr = {on: rate(cfg, o, wseeds) for on, o in OPP.items()}
        pk = peak_vs(cfg, BASE, pseeds)
        log(f"  {cname:<11}: base={wr['base']:.0f}%  expand={wr['expand']:.0f}%  HOLD={wr['HOLD']:.0f}%  peak@base={pk:.1f}")
    log("  (winner: lifts peak planets AND wins base+expand without HOLD-h2h regression)")
    log("=== EARLY-EXPANSION DONE ===")
    print("DONE", flush=True)
