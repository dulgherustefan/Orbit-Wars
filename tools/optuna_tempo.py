"""Overnight anti-overfit Optuna in the tempo/aggression region (1v1), powered by the
cached fast_duel. Ground truth (loss replays): we collapse in the midgame from
passivity; this searches for the config that maximizes winrate vs a diverse pool
WITHOUT overfitting. Guards: multi-opponent objective, rotating seed block per trial,
held-out re-validation, resumable sqlite. Seeds with MID25 + a strong tempo variant.

  python3 tools/optuna_tempo.py --trials 80
  python3 tools/optuna_tempo.py --holdout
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
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
OPP = {"base": BASE, "expand": EXPAND, "concentrate": CONC, "HOLD": HOLD}
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "optuna_tempo.log")
DB = "sqlite:///data/optuna_tempo.db"


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def cfg_of(p):
    return R(BASE, target_value_weight=p["tvw"], max_defensive_targets=p["deft"],
             reinforce_size_beta=p["beta"], roi_threshold=p["roi"],
             max_offensive_targets=p["offt"], max_waves_per_turn=p["waves"],
             min_ships_to_launch=p["minship"], max_sources_per_lane=p["src"],
             enable_neutral_mopup=p["mopup"])


def suggest(t):
    return dict(tvw=t.suggest_float("tvw", 4.0, 12.0), deft=t.suggest_int("deft", 4, 10),
                beta=t.suggest_float("beta", 2.0, 3.5), roi=t.suggest_float("roi", 1.05, 1.30),
                offt=t.suggest_int("offt", 10, 20), waves=t.suggest_int("waves", 5, 10),
                minship=t.suggest_float("minship", 2.0, 6.0), src=t.suggest_int("src", 6, 12),
                mopup=t.suggest_categorical("mopup", [False, True]))


def wr(cfg, opp, seeds):
    aw, bw, dr = pduel(cfg, opp, seeds, mode="1v1", workers=14)
    return (aw + 0.5 * dr) / max(aw + bw + dr, 1)


def objective(trial):
    cfg = cfg_of(suggest(trial))
    start = 30000 + (trial.number * 60) % 20000  # rotating block away from held-out 16/20/22k
    seeds = list(range(start, start + 40))  # 40 seeds x2 = 80 games/opponent
    return sum(wr(cfg, o, seeds) for o in OPP.values()) / len(OPP)


def study():
    return optuna.create_study(study_name="tempo_v1", storage=DB, direction="maximize",
                               load_if_exists=True,
                               sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=20))


def holdout(p):
    cfg = cfg_of(p); seeds = list(range(16000, 16080)) + list(range(20000, 20080))  # 320 games, fresh
    log(f"HOLDOUT params: {p}")
    tot = 0
    for n, o in OPP.items():
        w = 100 * wr(cfg, o, seeds); tot += w; log(f"  vs {n:<11}: {w:.1f}%")
    log(f"  MEAN vs pool: {tot/len(OPP):.1f}%  (MID25 baseline ~ base53/expand50/HOLD53/conc71)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=80)
    ap.add_argument("--holdout", action="store_true"); a = ap.parse_args()
    st = study()
    if a.holdout:
        holdout(st.best_params); return
    if len(st.trials) == 0:
        st.enqueue_trial({"tvw": 8.0, "deft": 6, "beta": 2.5, "roi": 1.20, "offt": 12, "waves": 6, "minship": 4.0, "src": 7, "mopup": False})  # MID25
        st.enqueue_trial({"tvw": 8.0, "deft": 6, "beta": 2.5, "roi": 1.10, "offt": 16, "waves": 8, "minship": 3.0, "src": 10, "mopup": False})  # tempo
    log(f"=== OPTUNA tempo: {len(st.trials)} trials so far, +{a.trials} ===")
    def cb(s, t):
        if t.number % 5 == 0:
            log(f"trial {t.number}: val={t.value:.3f} best={s.best_value:.3f} {s.best_params}")
    st.optimize(objective, n_trials=a.trials, catch=(Exception,), callbacks=[cb])
    log(f"=== DONE best={st.best_value:.3f} {st.best_params} ===")
    holdout(st.best_params); print("DONE", flush=True)


if __name__ == "__main__":
    main()
