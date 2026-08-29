"""Endgame-aggression lever (top-10 deep-study lead).

Top-10 winners ramp to 4.3 launches/turn late with smaller fleets / more attacks; we
stay flat at 1.9 and bank ships. New time-triggered endgame ramp (more waves, lower
ROI, smaller min fleet) added to _adjust_config. Test vs HOLD-ref (h2h, the direct
"is it better" test) + vs base, on 2 fresh blocks (block variance is large). Accept
only if it beats HOLD h2h >53% AND vs base does not regress, on BOTH blocks.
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
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "endgame_run.log")
# blitz from turn 333 (last third), strong ramp vs moderate ramp
EG_AGGR = R(HOLD, endgame_turn=333, endgame_extra_waves=3, endgame_roi=1.10, endgame_min_ships=3.0)
EG_MOD = R(HOLD, endgame_turn=350, endgame_extra_waves=2, endgame_roi=1.15, endgame_min_ships=4.0)
CANDS = {"EG_aggr(333,+3,roi1.1)": EG_AGGR, "EG_mod(350,+2,roi1.15)": EG_MOD}


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def wr(a, b, seeds):
    aw, bw, dr = H.duel(lambda: H.make_agent(cfg_1v1=a),
                        lambda: H.make_agent(cfg_1v1=b), seeds, mode="1v1")
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


if __name__ == "__main__":
    blocks = {"blk-36k": range(36000, 36050), "blk-37k": range(37000, 37050)}  # 100 games/cell
    log("=== ENDGAME AGGRESSION (vs HOLD h2h + vs base, 2 blocks, 100 games/cell) ===")
    for bname, rng in blocks.items():
        seeds = list(rng)
        for cname, cfg in CANDS.items():
            wH, aH, bH, dH = wr(cfg, HOLD, seeds)
            wB, aB, bB, dB = wr(cfg, BASE, seeds)
            wE, aE, bE, dE = wr(cfg, EXPAND, seeds)
            log(f"  [{bname}] {cname:<22}: vsHOLD(h2h)={wH:.0f}%({aH}-{bH})  "
                f"vsbase={wB:.0f}%({aB}-{bB})  vsexpand={wE:.0f}%({aE}-{bE})")
    log("  (accept only if vsHOLD >53% AND vsbase/expand no regress, on BOTH blocks)")
    log("=== ENDGAME AGGRESSION DONE ===")
    print("DONE", flush=True)
