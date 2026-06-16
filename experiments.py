"""Screen config variants vs the v47 baseline."""
import sys, dataclasses, argparse
from harness import M, make_agent, duel

BASE_1V1 = M.ProducerLiteConfig()
BASE_4P = M.CONFIG_4P

def r(cfg, **kw):
    return dataclasses.replace(cfg, **kw)

# --- 1v1 variants ---
VARIANTS_1V1 = {
    # concentration (round 1 - all lost):
    "conc_a": r(BASE_1V1, size_multipliers=(1.0,), max_waves_per_turn=4, roi_threshold=1.3),
    # more aggression / economy (opposite direction):
    "aggro_a": r(BASE_1V1, max_waves_per_turn=12, roi_threshold=1.1, min_ships_to_launch=10.0),
    "aggro_b": r(BASE_1V1, size_multipliers=(1.0, 0.5, 0.33), max_waves_per_turn=12, roi_threshold=1.1),
    "econ_a": r(BASE_1V1, min_ships_to_launch=8.0, max_sources_per_lane=16, max_offensive_targets=16),
    "roi_lo": r(BASE_1V1, roi_threshold=1.05),
    # reach / horizon knobs:
    "eta_long": r(BASE_1V1, max_launch_eta=12, horizon=25),
    "eta_short": r(BASE_1V1, max_launch_eta=6, horizon=15),
    "waves_lo": r(BASE_1V1, max_waves_per_turn=6),
    "thirds": r(BASE_1V1, size_multipliers=(1.0, 0.66, 0.33)),
}

def build_base():   return make_agent(BASE_1V1, BASE_4P)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--mode", default="1v1", choices=["1v1", "4p"])
    ap.add_argument("--only", default=None, help="comma list of variant names")
    args = ap.parse_args()
    seeds = list(range(1000, 1000 + args.seeds))
    names = args.only.split(",") if args.only else list(VARIANTS_1V1)
    for name in names:
        cfg = VARIANTS_1V1[name]
        print(f"\n### Variant {name}  vs baseline ({args.mode}) ###")
        if args.mode == "1v1":
            build_v = lambda c=cfg: make_agent(c, BASE_4P)
        else:
            build_v = lambda c=cfg: make_agent(BASE_1V1, c)
        duel(build_v, build_base, seeds, mode=args.mode)

if __name__ == "__main__":
    main()
