"""High-power hypothesis test: named configs vs base, 100 games each (low noise).

Config-space Optuna is infeasible overnight (losers get wiped to ~0 ships, so even
margin objectives are bimodal; only MORE GAMES cuts variance, and 100-game cells =
~13 min each). So instead of a noisy search, test a SHORT list of principled
hypotheses at high power. A change is believed only if it CLEARLY beats base (>60%)
on 100 games AND holds vs HOLDcombo.

Round: HORIZON depth. Top bots forward-sim ~110 turns; ours uses horizon=18.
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
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "overnight.log")


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def wr(cfg_a, cfg_b, seeds):
    aw, bw, dr = H.duel(lambda: H.make_agent(cfg_1v1=cfg_a),
                        lambda: H.make_agent(cfg_1v1=cfg_b), seeds, mode="1v1")
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


# Round 3: anti-cascade / holding knobs (target the confirmed ladder loss mode —
# out-banked then cascade to 0 because we grab planets we can't hold).
CANDS = {
    "HOLD ref":       HOLD,
    "HOLD+oppr.3":    R(HOLD, opp_response_frac=0.3),
    "HOLD+oppr.5":    R(HOLD, opp_response_frac=0.5),
    "HOLD+hgate.5":   R(HOLD, hold_gate_weight=0.5),
    "HOLD+hgate1":    R(HOLD, hold_gate_weight=1.0),
    "HOLD+rightsize": R(HOLD, enable_right_size=True),
}

if __name__ == "__main__":
    seeds = list(range(17000, 17050))  # 50 fresh seeds x2 = 100 games
    log("=== ROUND 3: anti-cascade/holding knobs (HOLDcombo), 100 games vs base ===")
    best = (None, 0)
    for name, cfg in CANDS.items():
        t0 = time.time()
        w, a, b, d = wr(cfg, BASE, seeds)
        log(f"  {name:<10} vs base: {w:.1f}%  ({a}-{b}-{d})  [{time.time()-t0:.0f}s]")
        if w > best[1]:
            best = (name, w)
    log(f"  --> best: {best[0]} ({best[1]:.1f}% vs base; 'HOLD ref' is HOLDcombo)")
    # If a candidate clearly wins, test it head-to-head vs HOLDcombo too.
    if best[0] not in (None, "HOLD ref") and best[1] >= 58:
        w, a, b, d = wr(CANDS[best[0]], HOLD, seeds)
        log(f"  {best[0]} vs HOLDcombo: {w:.1f}%  ({a}-{b}-{d}) -- accept only if >55%")
    log("=== ROUND 3 DONE ===")
    print("DONE", flush=True)
