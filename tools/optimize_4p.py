"""Broad anti-overfit Optuna over the 4p config, powered by fast_duel.

4p is the regime that yielded this session's only real gain (CONFIG_4P ~46% -> COMBO
55-58%). My manual sweep only checked knobs adjacent to COMBO; this searches WIDER for
a better-than-COMBO 4p config. Anti-overfit guards (lessons from the v2 lucky-seed
artifact + huge 4p block variance):
  1. Multi-opponent objective: avg 4p winrate vs {base, expand, concentrate}.
  2. 100 games/opponent/trial (fast_duel parallel) — enough to clear 4p noise.
  3. Rotating seed block per trial (can't memorize maps).
  4. Held-out re-validation (--holdout) on fresh seeds vs base+pool AND vs COMBO before
     believing any winner.
Resumable via sqlite. Logs best to logs/overnight.log.

  python3 tools/optimize_4p.py --trials 120
  python3 tools/optimize_4p.py --holdout
"""
from __future__ import annotations
import sys, os, argparse, dataclasses, datetime, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import optuna
import main as M
from fast_duel import pduel
R = dataclasses.replace
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE = M.ProducerLiteConfig()
COMBO = M.CONFIG_4P  # current shipped 4p (deft6,h15,b3,waves5,tvw8)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
OPP = {"base": BASE, "expand": EXPAND, "concentrate": CONC}
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "overnight.log")
DB = "sqlite:///data/optuna_4p.db"


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    open(LOG, "a").write(line + "\n")


def suggest(trial):
    return R(
        BASE,
        horizon=trial.suggest_int("horizon", 13, 18),
        max_defensive_targets=trial.suggest_int("deft", 4, 10),
        reinforce_size_beta=trial.suggest_float("beta", 2.5, 4.5),
        roi_threshold=trial.suggest_float("roi", 1.10, 1.40),
        max_sources_per_lane=trial.suggest_int("src", 6, 12),
        max_offensive_targets=trial.suggest_int("offt", 8, 16),
        max_waves_per_turn=trial.suggest_int("waves", 4, 8),
        max_regroup_targets_per_source=trial.suggest_int("rgt", 6, 12),
        max_regroup_time=trial.suggest_float("rgtime", 5.0, 8.0),
        target_value_weight=trial.suggest_float("tvw", 4.0, 12.0),
    )


def wr(cfg, opp, seeds):
    aw, bw, dr = pduel(cfg, opp, seeds, mode="4p", workers=14)
    n = aw + bw + dr
    return (aw + 0.5 * dr) / max(n, 1)


def objective(trial):
    cfg = suggest(trial)
    start = 70000 + (trial.number * 50) % 20000  # rotating block, away from test seeds
    seeds = list(range(start, start + 50))        # 50 seeds x2 = 100 games/opponent
    return sum(wr(cfg, o, seeds) for o in OPP.values()) / len(OPP)


def study():
    return optuna.create_study(study_name="orbit_4p", storage=DB, direction="maximize",
                               load_if_exists=True,
                               sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=16))


def run_holdout(p=None):
    st = study(); p = p or st.best_params
    cfg = R(BASE, horizon=p["horizon"], max_defensive_targets=p["deft"],
            reinforce_size_beta=p["beta"], roi_threshold=p["roi"], max_sources_per_lane=p["src"],
            max_offensive_targets=p["offt"], max_waves_per_turn=p["waves"],
            max_regroup_targets_per_source=p["rgt"], max_regroup_time=p["rgtime"],
            target_value_weight=p["tvw"])
    seeds = list(range(95000, 95120))  # 240 games, never seen in search
    log(f"HOLDOUT 4p best params: {p}")
    for name, o in OPP.items():
        log(f"  best vs {name:<11}: {100*wr(cfg,o,seeds):.1f}%")
    log(f"  best vs COMBO(current ship) h2h: {100*wr(cfg, COMBO, seeds):.1f}%")
    log("  -> ACCEPT only if it beats COMBO h2h >53% AND vs pool >=COMBO's ~55%.")
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=120)
    ap.add_argument("--holdout", action="store_true")
    args = ap.parse_args()
    st = study()
    if args.holdout:
        run_holdout(); return
    if len(st.trials) == 0:  # seed with COMBO
        st.enqueue_trial({"horizon": 15, "deft": 6, "beta": 3.0, "roi": 1.25, "src": 7,
                          "offt": 12, "waves": 5, "rgt": 8, "rgtime": 6.0, "tvw": 8.0})
    log(f"=== OPTUNA 4p start: {len(st.trials)} trials so far, running {args.trials} more ===")

    def cb(s, t):
        if t.number % 5 == 0 and s.best_trial:
            log(f"4p trial {t.number}: val={t.value:.3f} best={s.best_value:.3f} {s.best_params}")

    st.optimize(objective, n_trials=args.trials, catch=(Exception,), callbacks=[cb])
    log(f"=== OPTUNA 4p done: best avg-wr={st.best_value:.3f} params={st.best_params} ===")
    run_holdout()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
