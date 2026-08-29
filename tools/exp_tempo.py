"""Fix the REAL loss mode (curve_compare.py): MIDGAME PASSIVITY. Opening is fine
(p@30~5 for everyone), but in losses our launch tempo collapses to 0.9/turn and we
lose planets t50->t100 (7.4->6.2) while top-10 sustain 2.6/turn and grow (8.6->11.9).
We hoard idle ships under pressure instead of deploying them.

Lever = SUSTAINED launch tempo: deploy idle ships, accept thinner-margin captures
through the whole game (not just opening). Measure winrate + peak planets + ACHIEVED
launch tempo (lpt) in self-play — lpt is directly measurable and is the gap we close
(push our 1.8 toward top-10's 2.6). A win = higher lpt AND higher peak AND no winrate
regression vs base/expand/HOLD. NB: self-play under-rates anti-hoarding levers (both
sides hoard symmetrically); the asymmetric peak + lpt metrics are the real signal.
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
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
# sustained-tempo candidates (deploy idle ships / thinner captures all game)
T1 = R(MID25, roi_threshold=1.12, max_offensive_targets=16)
T2 = R(MID25, roi_threshold=1.10, max_offensive_targets=16, max_waves_per_turn=8, min_ships_to_launch=3.0)
T3 = R(MID25, roi_threshold=1.08, max_offensive_targets=18, max_waves_per_turn=8, min_ships_to_launch=3.0,
       max_sources_per_lane=10)
MOP = R(MID25, enable_neutral_mopup=True, roi_threshold=1.12, max_offensive_targets=16)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "tempo.log")
CANDS = {"MID25(ref)": MID25, "T1(roi1.12)": T1, "T2(roi1.10,w8)": T2, "T3(roi1.08,w8)": T3, "MOP(mopup)": MOP}
OPP = {"base": BASE, "expand": EXPAND, "HOLD": HOLD}


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def rate(a, b, seeds):
    aw, bw, dr = pduel(a, b, seeds, mode="1v1", workers=14)
    return 100.0 * aw / max(aw + bw + dr, 1)


def peak_lpt(cfg, opp, seeds):
    """Mean peak planets AND launches/turn cfg achieves vs opp (asymmetric, seat 0)."""
    pks, lpts = [], []
    for s in seeds:
        env = make("orbit_wars", configuration={"seed": int(s)})
        env.run([H.make_agent(cfg_1v1=cfg), H.make_agent(cfg_1v1=opp)])
        mx = 0; nl = 0
        for stp in env.steps:
            o = stp[0].get("observation") or {}
            mx = max(mx, sum(1 for p in (o.get("planets") or []) if int(p[1]) == 0))
            a = stp[0].get("action"); nl += len(a) if isinstance(a, list) else 0
        pks.append(mx); lpts.append(nl / len(env.steps))
    return st.mean(pks), st.mean(lpts)


if __name__ == "__main__":
    wseeds = list(range(22000, 22100)) + list(range(23000, 23100))  # 400 games/cell
    pseeds = list(range(22000, 22014))  # 14-game peak/lpt probe
    log("=== SUSTAINED-TEMPO fix (winrate + peak + launches/turn), blk-22/23k ===")
    log("    [target: top-10 lpt~2.6, peak~23; our wins lpt1.8/peak26; losses lpt0.9/peak9]")
    for cname, cfg in CANDS.items():
        wr = {on: rate(cfg, o, wseeds) for on, o in OPP.items()}
        pk, lpt = peak_lpt(cfg, EXPAND, pseeds)  # vs EXPAND = the ladder-nemesis style
        log(f"  {cname:<15}: base={wr['base']:.0f}% expand={wr['expand']:.0f}% HOLD={wr['HOLD']:.0f}% | vsEXPAND peak={pk:.1f} lpt={lpt:.1f}")
    log("=== SUSTAINED-TEMPO DONE ===")
    print("DONE", flush=True)
