"""Top-10-informed experiment: can we beat the 1200 base by HOLDING better?

Top-10 reinforce 50-82% of their launches (median ~67%) and target above-average
production. Hypothesis: our base under-reinforces and drops 33% from peak. Sweep
the holding knobs (max_defensive_targets, reinforce_size_beta, regroup intensity)
+ the validated value-weighting (tvw=8), and duel each vs the 1200 base on a fresh
seed block. Goal: a config that CLEARLY beats base (not marginal noise).
"""
from __future__ import annotations
import sys, os, dataclasses
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))

import main as M
import harness as H
import tools.compare_behavior as CB

BASE = M.ProducerLiteConfig()
R = dataclasses.replace

CANDS = {
    "tvw8 (ref)":        R(BASE, target_value_weight=8.0),
    "def_tgt=8":         R(BASE, max_defensive_targets=8),
    "beta=3.5":          R(BASE, reinforce_size_beta=3.5),
    "regroup_aggr":      R(BASE, max_regroup_time=10.0, max_regroup_sources_per_lane=10,
                            regroup_pressure_delta_min=0.10),
    "HOLD combo":        R(BASE, target_value_weight=8.0, max_defensive_targets=8,
                            reinforce_size_beta=3.0),
    "HOLD+regroup":      R(BASE, target_value_weight=8.0, max_defensive_targets=8,
                            reinforce_size_beta=3.0, max_regroup_time=10.0,
                            max_regroup_sources_per_lane=10, regroup_pressure_delta_min=0.10),
}


def behavior(label, cfg, seeds):
    agg, neut = CB.run(cfg, seeds)
    import statistics as st
    def m(k): return f"{st.mean(agg[k]):.1f}" if agg.get(k) else "--"
    print(f"  [{label:<14}] reinforce%={m('reinforce%'):>5}  send%={m('send%'):>5} "
          f"lpt={m('lpt'):>4}  fleet={m('fleet'):>5}  neutrals_left={sum(neut)/len(neut):.1f}")


if __name__ == "__main__":
    bhv_seeds = list(range(6000, 6006))   # 6 seeds for behaviour profiling
    duel_seeds = list(range(7000, 7025))  # 25 fresh seeds x2 = 50 games

    print("=== BEHAVIOUR vs top-10 (reinforce% target ~67, neutrals_left target ~4.8) ===", flush=True)
    behavior("base", BASE, bhv_seeds)
    behavior("HOLD combo", CANDS["HOLD combo"], bhv_seeds)

    print("\n=== WINRATE vs 1200 base (50 fresh games each; want CLEAR >55%) ===", flush=True)
    for label, cfg in CANDS.items():
        print(f"--- {label} ---", flush=True)
        H.duel(lambda c=cfg: H.make_agent(cfg_1v1=c),
               lambda: H.make_agent(cfg_1v1=BASE), duel_seeds, mode="1v1")
    print("\nDONE", flush=True)
