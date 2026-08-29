"""Right-sizing on HOLDcombo — fleet-size is our one out-of-band top-10 divergence.

compare_behavior shows our avg fleet = 74.6 vs top-10's 20-63: we over-commit huge
fleets to single captures, leaving fewer ships to grab planets in parallel → lower
peak (we ~13 planets, winners 20-22) → out-banked over time → cascade. enable_right_size
sends just (defenders + capture_margin), keeping the rest for more captures. It tested
NEUTRAL on raw base long ago, but never on HOLDcombo at high power. Controlled vs
HOLD-ref, 2 fresh blocks (anti-overfit), 100 games/cell.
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
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "rightsize_run.log")
OPP = {"base": BASE, "expand": EXPAND}
CANDS = {
    "HOLD ref":     HOLD,
    "HOLD+rs.m3":   R(HOLD, enable_right_size=True, capture_margin=3.0),
    "HOLD+rs.m6":   R(HOLD, enable_right_size=True, capture_margin=6.0),
}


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
    blocks = {"blk-34k": range(34000, 34050), "blk-35k": range(35000, 35050)}  # 100 games/cell
    log("=== RIGHT-SIZING on HOLDcombo (controlled vs HOLD-ref, 2 blocks, 100 games/cell) ===")
    for bname, rng in blocks.items():
        seeds = list(rng)
        for cname, cfg in CANDS.items():
            row = []
            for oname, ocfg in OPP.items():
                w, a, b, d = wr(cfg, ocfg, seeds)
                row.append(f"{oname}={w:.0f}%")
                log(f"  [{bname}] {cname:<11} vs {oname:<7}: {w:.1f}%  ({a}-{b}-{d})")
            log(f"  --> [{bname}] {cname:<11}: " + "  ".join(row))
    log("=== RIGHT-SIZING DONE ===")
    print("DONE", flush=True)
