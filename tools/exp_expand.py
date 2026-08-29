"""SIGNIFICANT-IMPROVEMENT experiment: raise expansion rate (the real gap — we stall
at ~9 planets in losses, top-10 reach 23). Strategic levers, tested in BOTH 2p and 4p,
measuring winrate vs pool AND peak planets reached (asymmetric = the trustworthy signal,
not self-play-blind). Large samples, cached.

Levers (on the mode's champion base):
- RS2/RS3: right-sizing (send floor+margin, keep ships for PARALLEL captures instead of
  dumping the whole garrison on one expensive neutral).
- CHEAP: lower target_value_weight -> grab cheaper/closer planets (planet COUNT wins,
  not raw production) + more offensive targets.
- OPT: overnight Optuna best (beta3.43, minship2.08, offt14, waves8).
- RSCHEAP: right-size + cheap-bias + more targets/waves = max parallel expansion.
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
MID25 = M.CONFIG_2P
COMBO = M.CONFIG_4P
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "expand.log")

# 2p candidates on MID25
C2 = {
    "MID25(ref)": MID25,
    "RS2":      R(MID25, enable_right_size=True, capture_margin=2.0, max_offensive_targets=16),
    "CHEAP":    R(MID25, target_value_weight=3.0, max_offensive_targets=16, max_waves_per_turn=8),
    "OPT":      R(BASE, target_value_weight=9.8, max_defensive_targets=7, reinforce_size_beta=3.43,
                 roi_threshold=1.21, max_offensive_targets=14, max_waves_per_turn=8, min_ships_to_launch=2.08, max_sources_per_lane=8),
    "RSCHEAP":  R(MID25, enable_right_size=True, capture_margin=2.0, target_value_weight=4.0,
                 max_offensive_targets=18, max_waves_per_turn=8, min_ships_to_launch=3.0),
}
# 4p candidates on COMBO (the weak spot — 52%)
C4 = {
    "COMBO(ref)": COMBO,
    "RS2":      R(COMBO, enable_right_size=True, capture_margin=2.0, max_offensive_targets=14),
    "CHEAP":    R(COMBO, target_value_weight=3.0, max_offensive_targets=14, max_waves_per_turn=7),
    "RSCHEAP":  R(COMBO, enable_right_size=True, capture_margin=2.0, target_value_weight=4.0,
                 max_offensive_targets=16, max_waves_per_turn=7, min_ships_to_launch=3.0),
}


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def rate(a, b, seeds, mode):
    aw, bw, dr = pduel(a, b, seeds, mode=mode, workers=14)
    return 100.0 * aw / max(aw + bw + dr, 1)


def peak(cfg, opp, seeds):
    pks = []
    for s in seeds:
        env = make("orbit_wars", configuration={"seed": int(s)})
        env.run([H.make_agent(cfg_1v1=cfg, cfg_4p=cfg), H.make_agent(cfg_1v1=opp, cfg_4p=opp)])
        mx = 0
        for stp in env.steps:
            o = stp[0].get("observation") or {}
            mx = max(mx, sum(1 for p in (o.get("planets") or []) if int(p[1]) == 0))
        pks.append(mx)
    return st.mean(pks)


if __name__ == "__main__":
    ws = list(range(26000, 26100)) + list(range(27000, 27100))   # 400 games/cell
    ps = list(range(26000, 26012))
    log("=== EXPANSION levers — 2p (winrate vs base/expand + peak vs expand) ===")
    for cn, cfg in C2.items():
        b = rate(cfg, BASE, ws, "1v1"); e = rate(cfg, EXPAND, ws, "1v1"); pk = peak(cfg, EXPAND, ps)
        log(f"  {cn:<11}: base={b:.0f}%  expand={e:.0f}%  peak@expand={pk:.1f}")
    log("=== EXPANSION levers — 4p (winrate vs base/expand + peak) ===")
    for cn, cfg in C4.items():
        b = rate(cfg, BASE, ws, "4p"); e = rate(cfg, EXPAND, ws, "4p"); pk = peak(cfg, EXPAND, ps)
        log(f"  {cn:<11}: base={b:.0f}%  expand={e:.0f}%  peak@expand={pk:.1f}")
    log("=== EXPANSION DONE ==="); print("DONE", flush=True)
