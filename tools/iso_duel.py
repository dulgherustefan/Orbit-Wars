"""Subprocess-isolated, seat-swapped duels — the CORRECT local simulator.

Bug found 2026-06-19: running multiple ProducerLite-family bots in ONE python process
contaminates results, because each bot ships its own `orbit_lite` package and the
first-loaded one shadows the rest via sys.modules (and module-level _RUNTIME state).
The kaggle ladder runs every agent in its own container, so the faithful local analogue
is ONE FRESH PROCESS PER GAME. Slower, but correct; parallelized across cores.

  python3 tools/iso_duel.py <botA_dir> <botB_dir> [nseeds]
  # or import run_match(a_path, b_path, seeds) -> (aw, bw, draw, mean_margin)
"""
from __future__ import annotations
import os, sys, json, subprocess, statistics as st, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777]

_WORKER = r'''
import os, sys, json, warnings
warnings.filterwarnings("ignore")
a, b, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
from kaggle_environments import make
env = make("orbit_wars", configuration={"seed": seed})
env.run([a, b])
f = env.steps[-1]
obs = env.steps[-1][0]["observation"]
def fs(o, s):
    return sum(float(p[5]) for p in (o.get("planets") or []) if int(p[1]) == s) \
         + sum(float(x[6]) for x in (o.get("fleets") or []) if int(x[1]) == s)
print(json.dumps({"r0": f[0]["reward"], "r1": f[1]["reward"],
                  "m": fs(obs, 0) - fs(obs, 1), "steps": len(env.steps)}))
'''


def _one(args):
    a, b, seed = args
    out = subprocess.run([sys.executable, "-c", _WORKER, a, b, str(seed)],
                         capture_output=True, text=True, cwd=ROOT, timeout=300)
    line = [l for l in out.stdout.splitlines() if l.startswith("{")]
    if not line:
        return None
    return json.loads(line[-1])


def run_match(a_path, b_path, seeds, workers=6):
    """Seat-swapped: A vs B on both seats per seed. Returns (a_win, b_win, draw, mean_margin_for_A)."""
    jobs = []
    for sd in seeds:
        jobs.append((a_path, b_path, sd))   # A seat0
        jobs.append((b_path, a_path, sd))   # A seat1
    aw = bw = dr = 0; margins = []
    ctx = mp.get_context("fork")  # fork: workers don't re-import the caller's __main__
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        results = list(ex.map(_one, jobs))
    for i, res in enumerate(results):
        if res is None:
            continue
        a_seat = 0 if i % 2 == 0 else 1
        ra = res["r0"] if a_seat == 0 else res["r1"]
        rb = res["r1"] if a_seat == 0 else res["r0"]
        margins.append(res["m"] if a_seat == 0 else -res["m"])
        if ra > rb: aw += 1
        elif ra < rb: bw += 1
        else: dr += 1
    return aw, bw, dr, (st.mean(margins) if margins else 0.0)


if __name__ == "__main__":
    a = "bots/" + sys.argv[1] + "/main.py"
    b = "bots/" + sys.argv[2] + "/main.py"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    aw, bw, dr, mg = run_match(a, b, SEEDS[:n])
    tot = aw + bw + dr
    print(f"{sys.argv[1]} vs {sys.argv[2]} (seat-swapped, {tot} games): "
          f"A {aw}W / B {bw}W / {dr}D  ->  A win {100*aw/tot:.0f}%  margin {mg:+.0f}")
