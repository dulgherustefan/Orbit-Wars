"""Anti-overfit Optuna search over the CURRENT config knobs, around HOLDcombo.

The user's explicit concern is overfitting. Guards:
  1. MULTI-OPPONENT objective: avg winrate vs {base, expand, aggressive, concentrate}
     — a config must be broadly good, not tuned to beat one opponent.
  2. ROTATING SEEDS per trial: each trial sees a different seed block (offset by
     trial number), so the optimizer cannot memorize specific maps.
  3. Search bounded AROUND HOLDcombo (the known-good point) — no drift into junk.
  4. HELD-OUT re-validation (run_holdout): the apparent best is re-tested on a fresh
     large seed block vs base AND vs HOLDcombo before we believe it.
Resumable via sqlite. Logs best to logs/overnight.log.

  python3 tools/optimize_v2.py --trials 400         # run search (hours)
  python3 tools/optimize_v2.py --holdout            # re-validate current best
"""
from __future__ import annotations
import sys, os, argparse, dataclasses, datetime, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import optuna
import main as M
import harness as H
R = dataclasses.replace
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE = M.ProducerLiteConfig()
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "overnight.log")
DB = "sqlite:///data/optuna_v2.db"

# Fixed opponent archetypes (configs of our engine spanning playstyles).
OPP = {
    "base":        BASE,
    "expand":      R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16),
    "aggressive":  R(BASE, roi_threshold=1.05, max_waves_per_turn=12),
    "concentrate": R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4),
}


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def suggest(trial):
    # Focused bounds AROUND HOLDcombo (config is near its ceiling; wide search just
    # wasted trials on junk + chased lucky-seed configs at low sample).
    return R(
        BASE,
        target_value_weight=trial.suggest_float("tvw", 4.0, 16.0),
        max_defensive_targets=trial.suggest_int("def_t", 5, 10),
        reinforce_size_beta=trial.suggest_float("beta", 2.5, 4.0),
        roi_threshold=trial.suggest_float("roi", 1.15, 1.35),
        min_ships_to_launch=float(trial.suggest_int("minL", 4, 8)),
        max_offensive_targets=trial.suggest_int("off_t", 10, 16),
        max_sources_per_lane=trial.suggest_int("src", 10, 16),
        max_waves_per_turn=trial.suggest_int("waves", 5, 8),
        horizon=trial.suggest_int("horizon", 16, 20),
        reinforce_eta_scale=trial.suggest_float("eta_scale", 9.0, 14.0),
    )


def winrate(cfg_a, cfg_b, seeds):
    aw, bw, dr = H.duel(lambda: H.make_agent(cfg_1v1=cfg_a),
                        lambda: H.make_agent(cfg_1v1=cfg_b), seeds, mode="1v1")
    n = aw + bw + dr
    return (aw + 0.5 * dr) / max(n, 1)


def objective(trial):
    cfg = suggest(trial)
    # rotating seeds: each trial sees a different block (anti-overfit)
    start = 9000 + (trial.number * 10) % 4000
    seeds = list(range(start, start + 10))   # 10 seeds x2 = 20 games per opponent (less noisy)
    scores = [winrate(cfg, ocfg, seeds) for ocfg in OPP.values()]
    return sum(scores) / len(scores)


def study():
    return optuna.create_study(
        study_name="orbit_v2", storage=DB, direction="maximize",
        load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=20),
    )


def run_holdout(params=None):
    """Re-validate a config (best by default) on a large HELD-OUT seed block."""
    st = study()
    p = params or st.best_params
    cfg = R(BASE, target_value_weight=p["tvw"], max_defensive_targets=p["def_t"],
            reinforce_size_beta=p["beta"], roi_threshold=p["roi"],
            min_ships_to_launch=float(p["minL"]), max_offensive_targets=p["off_t"],
            max_sources_per_lane=p["src"], max_waves_per_turn=p["waves"],
            horizon=p["horizon"], reinforce_eta_scale=p["eta_scale"])
    seeds = list(range(15000, 15050))  # 50 held-out seeds x2 = 100 games, never seen in search
    log(f"HOLDOUT best params: {p}")
    wr_base = winrate(cfg, BASE, seeds)
    wr_hold = winrate(cfg, HOLD, seeds)
    log(f"HOLDOUT best vs BASE = {100*wr_base:.1f}% | vs HOLDcombo = {100*wr_hold:.1f}%  (100 games each)")
    log("  -> ACCEPT only if it CLEARLY beats HOLDcombo (>55%) AND base (>58%) on held-out.")
    return cfg, wr_base, wr_hold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--holdout", action="store_true")
    args = ap.parse_args()
    st = study()
    if args.holdout:
        run_holdout(); return
    if len(st.trials) == 0:
        # seed with HOLDcombo + base
        st.enqueue_trial({"tvw": 8.0, "def_t": 8, "beta": 3.0, "roi": 1.25, "minL": 4,
                          "off_t": 12, "src": 12, "waves": 6, "horizon": 18, "eta_scale": 12.0})
        st.enqueue_trial({"tvw": 0.0, "def_t": 4, "beta": 2.2, "roi": 1.25, "minL": 4,
                          "off_t": 12, "src": 12, "waves": 6, "horizon": 18, "eta_scale": 12.0})
    log(f"=== OPTUNA v2 start: {len(st.trials)} trials so far, running {args.trials} more ===")

    def cb(s, t):
        if t.number % 10 == 0 and s.best_trial:
            log(f"trial {t.number}: val={t.value:.3f} best={s.best_value:.3f} bestparams={s.best_params}")

    st.optimize(objective, n_trials=args.trials, catch=(Exception,), callbacks=[cb])
    log(f"=== OPTUNA v2 done: best avg-winrate={st.best_value:.3f} params={st.best_params} ===")
    run_holdout()


if __name__ == "__main__":
    main()
