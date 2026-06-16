"""Optuna search over ProducerLiteConfig / CONFIG_4P knobs.

Objective = self-play score vs the pristine v47 baseline in harness.duel
(win=1, draw=0.5), maximized. SQLite storage so runs survive/resume and the
best config can be queried while a search runs in the background.

  python3 optimize.py --mode 1v1 --trials 200 --seeds 8
  python3 optimize.py --mode 4p  --trials 150 --seeds 6
  python3 optimize.py --show --mode 1v1     # print best trial so far
"""
from __future__ import annotations
import argparse, dataclasses, warnings
import optuna
from harness import M, make_agent, duel, play_final_scores

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE_1V1 = M.ProducerLiteConfig()   # pristine v47
BASE_4P = M.CONFIG_4P               # pristine v47

SIZE_PRESETS = {
    "full": (1.0,),
    "half": (1.0, 0.5),
    "thirds": (1.0, 0.66, 0.33),
}

def suggest_config(trial, base):
    return dataclasses.replace(
        base,
        min_ships_to_launch=float(trial.suggest_int("min_ships_to_launch", 4, 16)),
        max_sources_per_lane=trial.suggest_int("max_sources_per_lane", 8, 20),
        max_offensive_targets=trial.suggest_int("max_offensive_targets", 8, 24),
        max_defensive_targets=trial.suggest_int("max_defensive_targets", 2, 8),
        max_launch_eta=trial.suggest_int("max_launch_eta", 8, 16),
        horizon=trial.suggest_int("horizon", 18, 30),
        max_waves_per_turn=trial.suggest_int("max_waves_per_turn", 6, 16),
        roi_threshold=trial.suggest_float("roi_threshold", 1.0, 1.5),
        size_multipliers=SIZE_PRESETS[trial.suggest_categorical("size_multipliers", list(SIZE_PRESETS))],
    )

def suggest_config_4p(trial, base):
    """Conservative, LOCAL search around v47's proven CONFIG_4P.
    First 4p search overfit because (a) only 5 seeds/trial and (b) it drifted
    into aggression, which is harmful in FFA. Stay near the known-good config."""
    return dataclasses.replace(
        base,
        min_ships_to_launch=float(trial.suggest_int("min_ships_to_launch", 3, 10)),
        max_sources_per_lane=trial.suggest_int("max_sources_per_lane", 4, 12),
        max_offensive_targets=trial.suggest_int("max_offensive_targets", 5, 12),
        max_defensive_targets=trial.suggest_int("max_defensive_targets", 3, 7),
        max_launch_eta=trial.suggest_int("max_launch_eta", 6, 12),
        horizon=trial.suggest_int("horizon", 12, 22),
        max_waves_per_turn=trial.suggest_int("max_waves_per_turn", 4, 10),
        roi_threshold=trial.suggest_float("roi_threshold", 1.2, 1.9),
        size_multipliers=SIZE_PRESETS[trial.suggest_categorical("size_multipliers", list(SIZE_PRESETS))],
    )

# Anchor 4p search on v47's current config + slightly-more-conservative variants.
SEEDS_4P = [
    {"min_ships_to_launch": 4, "max_sources_per_lane": 6, "max_offensive_targets": 8,
     "max_defensive_targets": 4, "max_launch_eta": 8, "horizon": 15,
     "max_waves_per_turn": 6, "roi_threshold": 1.5, "size_multipliers": "half"},
    {"min_ships_to_launch": 6, "max_sources_per_lane": 6, "max_offensive_targets": 8,
     "max_defensive_targets": 5, "max_launch_eta": 8, "horizon": 15,
     "max_waves_per_turn": 5, "roi_threshold": 1.7, "size_multipliers": "half"},
    {"min_ships_to_launch": 5, "max_sources_per_lane": 8, "max_offensive_targets": 7,
     "max_defensive_targets": 5, "max_launch_eta": 9, "horizon": 17,
     "max_waves_per_turn": 6, "roi_threshold": 1.6, "size_multipliers": "half"},
]

# Known-good starting points (from manual screening) to enqueue first.
SEEDS_1V1 = [
    {"min_ships_to_launch": 8, "max_sources_per_lane": 16, "max_offensive_targets": 16,
     "max_defensive_targets": 4, "max_launch_eta": 12, "horizon": 25,
     "max_waves_per_turn": 12, "roi_threshold": 1.1, "size_multipliers": "half"},
    {"min_ships_to_launch": 8, "max_sources_per_lane": 16, "max_offensive_targets": 16,
     "max_defensive_targets": 4, "max_launch_eta": 8, "horizon": 20,
     "max_waves_per_turn": 9, "roi_threshold": 1.2, "size_multipliers": "half"},
    {"min_ships_to_launch": 15, "max_sources_per_lane": 12, "max_offensive_targets": 12,
     "max_defensive_targets": 4, "max_launch_eta": 12, "horizon": 25,
     "max_waves_per_turn": 9, "roi_threshold": 1.2, "size_multipliers": "half"},
]


def make_objective(mode, n_seeds, seed_start):
    seeds = list(range(seed_start, seed_start + n_seeds))
    base_1v1 = BASE_1V1
    base_4p = BASE_4P

    def objective(trial):
        if mode == "1v1":
            cfg = suggest_config(trial, base_1v1)
            build_v = lambda: make_agent(cfg, base_4p)
            build_b = lambda: make_agent(base_1v1, base_4p)
            try:
                a_w, b_w, draw = duel(build_v, build_b, seeds, mode=mode)
            except Exception as e:
                print("trial failed:", e); return 0.0
            n = a_w + b_w + draw
            return (a_w + 0.5 * draw) / max(n, 1)
        # 4p: ship-score MARGIN objective (continuous, low variance).
        cfg = suggest_config_4p(trial, base_4p)
        margins = []
        for s in seeds:
            for swap in (False, True):
                if swap:
                    agents = [make_agent(base_1v1, base_4p), make_agent(base_1v1, cfg),
                              make_agent(base_1v1, base_4p), make_agent(base_1v1, cfg)]
                    a_idx, b_idx = [1, 3], [0, 2]
                else:
                    agents = [make_agent(base_1v1, cfg), make_agent(base_1v1, base_4p),
                              make_agent(base_1v1, cfg), make_agent(base_1v1, base_4p)]
                    a_idx, b_idx = [0, 2], [1, 3]
                try:
                    sc = play_final_scores(agents, s)
                except Exception as e:
                    print("trial failed:", e); return 0.0
                sa = sum(sc.get(i, 0) for i in a_idx)
                sb = sum(sc.get(i, 0) for i in b_idx)
                margins.append((sa - sb) / (sa + sb + 1.0))
        mean_margin = sum(margins) / max(len(margins), 1)
        return 0.5 + 0.5 * mean_margin   # 0.5 == parity, >0.5 == candidate ahead
    return objective


def study_for(mode):
    return optuna.create_study(
        study_name=f"orbit_{mode}",
        storage=f"sqlite:///data/optuna_{mode}.db",
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="1v1", choices=["1v1", "4p"])
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed-start", type=int, default=2000)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    study = study_for(args.mode)
    if args.show:
        print(f"[{args.mode}] trials so far: {len(study.trials)}")
        if study.best_trial:
            print(f"best value (winrate vs v47): {study.best_value:.3f}")
            print("best params:", study.best_params)
        return

    # enqueue known-good seeds once (only if study is fresh)
    if len(study.trials) == 0:
        for s in (SEEDS_1V1 if args.mode == "1v1" else SEEDS_4P):
            study.enqueue_trial(s)

    obj = make_objective(args.mode, args.seeds, args.seed_start)

    def cb(st, tr):
        v = tr.value if tr.value is not None else float("nan")
        print(f"[{args.mode}] trial {tr.number}: val={v:.3f}  best={st.best_value:.3f}",
              flush=True)

    study.optimize(obj, n_trials=args.trials, catch=(Exception,), callbacks=[cb])
    print(f"\n[{args.mode}] FINAL best winrate={study.best_value:.3f}")
    print("best params:", study.best_params)


if __name__ == "__main__":
    main()
