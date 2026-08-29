"""Learn a candidate-score adjustment whose OBJECTIVE is to beat MID25 head-to-head.
This is the principled "beat the heuristic" learning attempt: optimize 6 feature
weights (added to the heuristic score in plan_lite_waves) via Optuna/TPE, with fitness
= winrate vs MID25 in 1v1 (asymmetric, fixed opponent — NOT the symmetric self-play
bias). All-zeros = MID25 (~50%). A weight vector that robustly scores >53% across
fresh blocks is a genuine improvement. Resumable; held-out validation at the end.

  python3 tools/learn_scorer.py --trials 120
  python3 tools/learn_scorer.py --holdout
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
MID25 = M.CONFIG_2P
LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "learn_scorer.log")
DB = "sqlite:///data/learn_scorer.db"
NAMES = ["w_prod", "w_neutral", "w_def", "w_eta", "w_enemy", "w_size"]


def log(m):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {m}"
    print(line, flush=True); open(LOG, "a").write(line + "\n")


def cfg_of(w):
    return R(MID25, score_feat_weights=tuple(w))


def wr(cfg, seeds):
    aw, bw, dr = pduel(cfg, MID25, seeds, mode="1v1", workers=14)
    return (aw + 0.5 * dr) / max(aw + bw + dr, 1)


def suggest(t):
    return [t.suggest_float(n, -2.0, 2.0) for n in NAMES]


def objective(trial):
    w = suggest(trial)
    start = 33000 + (trial.number * 70) % 20000   # rotating block, away from held-out
    seeds = list(range(start, start + 50))         # 100 games
    return wr(cfg_of(w), seeds)


def study():
    return optuna.create_study(study_name="scorer_v1", storage=DB, direction="maximize",
                               load_if_exists=True,
                               sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=24))


def holdout(w):
    seeds = list(range(15000, 15120)) + list(range(16000, 16120))  # 480 games, fresh
    log(f"HOLDOUT weights={[round(x,3) for x in w]}")
    aw, bw, dr = pduel(cfg_of(w), MID25, seeds, mode="1v1", workers=14)
    n = aw + bw + dr
    log(f"  vs MID25 h2h: {100*aw/n:.1f}%  ({aw}-{bw}-{dr})  -> ACCEPT if >53%")
    # also vs base/expand to ensure no pool regression
    BASE = M.ProducerLiteConfig()
    EXP = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
    for nm, opp in [("base", BASE), ("expand", EXP)]:
        a, b, d = pduel(cfg_of(w), opp, seeds, mode="1v1", workers=14)
        log(f"  vs {nm}: {100*a/(a+b+d):.1f}%")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=120)
    ap.add_argument("--holdout", action="store_true"); a = ap.parse_args()
    st = study()
    if a.holdout:
        holdout(list(st.best_params.values())); return
    if len(st.trials) == 0:
        st.enqueue_trial({n: 0.0 for n in NAMES})  # zeros == MID25 baseline (~50%)
    log(f"=== LEARN scorer: {len(st.trials)} trials so far, +{a.trials} (fitness=winrate vs MID25) ===")
    def cb(s, t):
        if t.number % 5 == 0:
            log(f"trial {t.number}: val={t.value:.3f} best={s.best_value:.3f} {[round(v,2) for v in s.best_params.values()]}")
    st.optimize(objective, n_trials=a.trials, catch=(Exception,), callbacks=[cb])
    log(f"=== DONE best winrate-vs-MID25={st.best_value:.3f} weights={[round(v,3) for v in st.best_params.values()]} ===")
    holdout(list(st.best_params.values()))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
