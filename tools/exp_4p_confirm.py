"""Confirm the 4p COMBO fix head-to-head vs current CONFIG_4P + isolate the driver.

block-30k+31k: COMBO (CONFIG_4P + deft6,h15,b3) scored a consistent 53-58% vs all
archetypes, while current CONFIG_4P sits ~46-48% and HOLD-in-4p was block-luck (68→46).
Before baking COMBO into CONFIG_4P: (1) beat current CONFIG_4P HEAD-TO-HEAD on 2 fresh
blocks, (2) check vs base stays >50, (3) find whether max_defensive_targets=6 ALONE is
the driver (mechanistic hypothesis from replays) or the full combo is needed.
"""
from __future__ import annotations
import sys, os, dataclasses, time, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import main as M
import harness as H
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
CFG4 = M.CONFIG_4P
COMBO = R(CFG4, max_defensive_targets=6, horizon=15, reinforce_size_beta=3.0)
DEFT6 = R(CFG4, max_defensive_targets=6)                      # isolate the mechanism
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "4p_confirm.log")


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def wr4(a, b, seeds):
    aw, bw, dr = H.duel(lambda: H.make_agent(cfg_4p=a),
                        lambda: H.make_agent(cfg_4p=b), seeds, mode="4p")
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


if __name__ == "__main__":
    blocks = {"blk-32k": range(32000, 32050), "blk-33k": range(33000, 33050)}  # 100 games/cell
    log("=== 4p CONFIRM: COMBO/deft6 head-to-head vs CONFIG_4P + vs base, 2 fresh blocks ===")
    for bname, rng in blocks.items():
        seeds = list(rng)
        for cname, cfg in {"COMBO": COMBO, "deft6-only": DEFT6}.items():
            wH, aH, bH, dH = wr4(cfg, CFG4, seeds)      # head-to-head vs current config
            wB, aB, bB, dB = wr4(cfg, BASE, seeds)      # vs raw base
            log(f"  [{bname}] {cname:<11}: vs CONFIG_4P(h2h)={wH:.1f}% ({aH}-{bH}-{dH})  "
                f"vs base={wB:.1f}% ({aB}-{bB}-{dB})")
    log("  (accept the change only if it beats CONFIG_4P h2h >53% on BOTH blocks AND vs base >50%)")
    log("=== 4p CONFIRM DONE ===")
    print("DONE", flush=True)
