"""CORRECT strong-pool gauntlet: namespaced bots + subprocess-isolated seat-swapped duels.

Builds config-variant candidates on the proven mid25 planner, gives each a unique package
(namespace_bot) so no orbit_lite sharing, and duels each vs a strong, ladder-calibrated
pool (Producer V2 ~1487, i-m-stronger, holdcombo, intruder) one fresh process per game.

  NSEEDS=6 python3 tools/gauntlet_iso.py
"""
from __future__ import annotations
import os, sys, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from tools.make_candidate import make_candidate
from tools.namespace_bot import namespace_bot
from tools.iso_duel import run_match, SEEDS

# config variants on the proven mid25 planner (CONFIG_2P overrides)
VARIANTS = {
    "mid25":        {},
    "roi1.5":       {"roi_threshold": 1.5},
    "prodstyle":    {"roi_threshold": 1.5, "max_defensive_targets": 4,
                     "reinforce_size_beta": 2.2, "target_value_weight": 0.0},
    "holdgate1":    {"hold_gate_weight": 1.0},
    "hg+roi1.4":    {"hold_gate_weight": 1.0, "roi_threshold": 1.4},
}
POOL = {  # already-namespaced strong opponents
    "producerv2": "bots/ns_pub_producerv2/main.py",
    "imstronger": "bots/ns_pub_imstronger/main.py",
    "holdcombo":  "bots/ns_holdcombo/main.py",
    "intruder":   "bots/ns_intruder_1205/main.py",
}


def build(name, ov):
    make_candidate("tmp_" + name, ov, {})
    namespace_bot("tmp_" + name, "ns_v_" + name)
    shutil.rmtree(os.path.join(ROOT, "bots", "tmp_" + name), ignore_errors=True)
    return f"bots/ns_v_{name}/main.py"


def main():
    seeds = SEEDS[: int(os.environ.get("NSEEDS", 6))]
    paths = {n: build(n.replace(".", "").replace("+", "_"), ov) for n, ov in VARIANTS.items()}
    print(f"namespaced + subprocess-isolated, seat-swapped, {len(seeds)} seeds x2 = {2*len(seeds)} games/cell")
    print(f"{'variant':<12} " + " ".join(f"{o:>16}" for o in POOL) + f"{'AVG win%':>10}")
    for vname, vpath in paths.items():
        cells = []; wins = []
        for oname, opath in POOL.items():
            aw, bw, dr, mg = run_match(vpath, opath, seeds, workers=6)
            n = aw + bw + dr; wr = 100 * aw / n
            wins.append(wr)
            cells.append(f"{wr:>3.0f}% ({mg:+5.0f})")
        avg = sum(wins) / len(wins)
        print(f"{vname:<12} " + " ".join(f"{c:>16}" for c in cells) + f"{avg:>9.0f}%")


if __name__ == "__main__":
    main()
