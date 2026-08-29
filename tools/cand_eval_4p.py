"""4p candidate evaluation with seat rotation, on the PROVEN bots/mid25 planner.

4p is the regime where mid25 is NOT locally dominant (CONFIG_4P ~46-47%, memory
orbit-wars-4p-weakness), so unlike 1v1 there IS a real local signal to optimize.

A 4p field is [candidate, A, B, C]. For fairness we cyclically rotate the field so the
candidate occupies each of the 4 seats once per seed (seat bias cancels). We count the
candidate's 1st-place finishes (highest final score). Opponents are real bot dirs (a
diverse field beats synthetic archetypes). Candidate = bots/mid25 with a CONFIG_4P
override baked via make_candidate.

  python3 tools/cand_eval_4p.py            # default 6 seeds x4 seats = 24 games/cand
  NSEEDS=10 python3 tools/cand_eval_4p.py
"""
from __future__ import annotations
import os, sys, warnings, statistics as st
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from kaggle_environments import make
from tools.make_candidate import make_candidate

FIELD_OPP = ["bots/holdcombo/main.py", "bots/spray/main.py", "bots/intruder_1205/main.py"]
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777]

# name -> ov4p (CONFIG_4P overrides). ov2p empty (4p games use CONFIG_4P).
CANDIDATES = {
    "COMBO(base)":    {},
    "deft8":          {"max_defensive_targets": 8},
    "b3.5":           {"reinforce_size_beta": 3.5},
    "h17":            {"horizon": 17},
    "deft8+b3.5":     {"max_defensive_targets": 8, "reinforce_size_beta": 3.5},
    "roi1.15":        {"roi_threshold": 1.15},
    "waves7":         {"max_waves_per_turn": 7},
}


def final_score(obs, seat):
    pl = sum(float(p[5]) for p in (obs.get("planets") or []) if int(p[1]) == seat)
    fl = sum(float(f[6]) for f in (obs.get("fleets") or []) if int(f[1]) == seat)
    return pl + fl


def eval_cand(cand_path, seeds):
    field = [cand_path] + FIELD_OPP
    wins = 0; games = 0; ranks = []
    for sd in seeds:
        for rot in range(4):  # candidate occupies each seat
            order = field[rot:] + field[:rot]
            cseat = (4 - rot) % 4  # candidate's seat index after rotation
            env = make("orbit_wars", configuration={"seed": sd})
            env.run(order)
            obs = env.steps[-1][0]["observation"]
            scores = [final_score(obs, s) for s in range(4)]
            my = scores[cseat]
            rank = 1 + sum(1 for s in scores if s > my)  # 1 = best
            ranks.append(rank)
            if rank == 1:
                wins += 1
            games += 1
    return 100 * wins / games, st.mean(ranks)


def main():
    seeds = SEEDS[: int(os.environ.get("NSEEDS", 6))]
    print(f"4p seat-rotated, {len(seeds)} seeds x4 seats = {4*len(seeds)} games/candidate")
    print(f"field: candidate + {[p.split('/')[1] for p in FIELD_OPP]}  (1st-place = win; random=25%)\n")
    print(f"{'candidate':<14}{'win%(1st)':>10}{'avgRank':>9}")
    for name, ov4p in CANDIDATES.items():
        path = make_candidate("c4_" + name.replace("(", "").replace(")", "").replace(".", "").replace("+", "_"), {}, ov4p) + "/main.py"
        win, ar = eval_cand(path, seeds)
        print(f"{name:<14}{win:>9.0f}%{ar:>9.2f}")


if __name__ == "__main__":
    main()
