"""Re-validate the top Optuna configs on FRESH seeds (overfitting guard)."""
from __future__ import annotations
import argparse, dataclasses
import optuna
from harness import M, make_agent, duel
from optimize import SIZE_PRESETS, BASE_1V1, BASE_4P, study_for

def cfg_from_params(base, p):
    return dataclasses.replace(
        base,
        min_ships_to_launch=float(p["min_ships_to_launch"]),
        max_sources_per_lane=p["max_sources_per_lane"],
        max_offensive_targets=p["max_offensive_targets"],
        max_defensive_targets=p["max_defensive_targets"],
        max_launch_eta=p["max_launch_eta"],
        horizon=p["horizon"],
        max_waves_per_turn=p["max_waves_per_turn"],
        roi_threshold=p["roi_threshold"],
        size_multipliers=SIZE_PRESETS[p["size_multipliers"]],
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="1v1", choices=["1v1", "4p"])
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed-start", type=int, default=7000)  # FRESH block
    args = ap.parse_args()

    study = study_for(args.mode)
    base = BASE_1V1 if args.mode == "1v1" else BASE_4P
    # unique top configs by search value
    trials = [t for t in study.trials if t.value is not None]
    trials.sort(key=lambda t: t.value, reverse=True)
    seen = set(); top = []
    for t in trials:
        key = tuple(sorted(t.params.items()))
        if key in seen: continue
        seen.add(key); top.append(t)
        if len(top) >= args.topk: break

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    print(f"\n=== Re-validating top {len(top)} {args.mode} configs on FRESH seeds "
          f"{args.seed_start}..{args.seed_start+args.seeds-1} ({2*args.seeds} games each) ===")
    base_b = lambda: make_agent(BASE_1V1, BASE_4P)
    results = []
    for rank, t in enumerate(top, 1):
        cfg = cfg_from_params(base, t.params)
        if args.mode == "1v1":
            build_v = lambda c=cfg: make_agent(c, BASE_4P)
        else:
            build_v = lambda c=cfg: make_agent(BASE_1V1, c)
        print(f"\n--- #{rank} (search val {t.value:.3f}) ---")
        a, b, d = duel(build_v, base_b, seeds, mode=args.mode)
        n = a + b + d
        wr = (a + 0.5 * d) / max(n, 1)
        results.append((wr, rank, t.params))
        print(f"   FRESH winrate vs v47: {100*wr:.1f}%")
    results.sort(reverse=True)
    print(f"\n=== BEST on fresh seeds ({args.mode}) ===")
    wr, rank, params = results[0]
    print(f"winrate {100*wr:.1f}%  (was search-rank #{rank})")
    print("params:", params)

if __name__ == "__main__":
    main()
