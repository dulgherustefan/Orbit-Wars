"""Re-validate the 4p fix (HOLDcombo-in-4p) + HARD timing gate.

Block-30k found HOLD-in-4p = 68%/70% vs base/expand, +20pt over CONFIG_4P. Two gates
before shipping: (1) per-turn TIMING in 4p (HOLD's horizon=18 + more sources is heavy;
must stay << 1000ms or Kaggle marks ERROR), (2) re-validate on a 2nd fresh block vs the
FULL pool (anti-overfit). Compares HOLD-in-4p vs the safer-horizon combo (deft6+h15+b3).
"""
from __future__ import annotations
import sys, os, dataclasses, time, datetime, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import main as M
import harness as H
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
CFG4 = M.CONFIG_4P
COMBO = R(CFG4, max_defensive_targets=6, horizon=15, reinforce_size_beta=3.0)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
AGGR = R(BASE, roi_threshold=1.05, max_waves_per_turn=12)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "overnight.log")
OPP = {"base": BASE, "expand": EXPAND, "aggressive": AGGR, "concentrate": CONC}
CANDS = {"HOLD-in-4p": HOLD, "COMBO(deft6+h15+b3)": COMBO}


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def timing_probe(cfg, seeds):
    """Wall-clock per-turn ms of cfg as one seat in a 4p game (worst case = most planets)."""
    times = []
    for s in seeds:
        base_fn = H.make_agent(cfg_4p=cfg)
        opp = [H.make_agent(cfg_4p=BASE) for _ in range(3)]

        # single-param wrapper: kaggle inspects arg COUNT, so a 2-param signature
        # would make it pass `configuration` as the 2nd arg. Capture base_fn via closure.
        def timed(obs):
            t = time.perf_counter(); r = base_fn(obs); times.append(time.perf_counter() - t); return r
        H.play([timed] + opp, s)
    if not times:
        return float("nan"), float("nan")
    return 1000 * max(times), 1000 * statistics.mean(times)


def wr4(cand, opp, seeds):
    aw, bw, dr = H.duel(lambda: H.make_agent(cfg_4p=cand),
                        lambda: H.make_agent(cfg_4p=opp), seeds, mode="4p")
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


if __name__ == "__main__":
    log("=== 4p FIX validation: timing gate + 2nd-block full-pool re-validation ===")
    # --- gate 1: timing ---
    mx, mn = timing_probe(HOLD, range(31000, 31004))
    log(f"  TIMING HOLD-in-4p: max={mx:.0f}ms  mean={mn:.0f}ms per turn  (limit 1000ms) "
        f"{'OK' if mx < 1000 else 'FAIL'}")
    # --- gate 2: 2nd fresh block, full pool ---
    seeds = list(range(31000, 31050))  # 100 games/cell, fresh block
    for cname, cfg in CANDS.items():
        row = []
        for oname, ocfg in OPP.items():
            w, a, b, d = wr4(cfg, ocfg, seeds)
            row.append(f"{oname}={w:.0f}%")
            log(f"  {cname:<20} vs {oname:<11}: {w:.1f}%  ({a}-{b}-{d})")
        log(f"  --> {cname:<20}: " + "  ".join(row))
    log("=== 4p FIX validation DONE ===")
    print("DONE", flush=True)
