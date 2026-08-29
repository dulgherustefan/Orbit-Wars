"""Test pv2_apd (defense-redistribution) vs baseline on elimination-reproducers.
Pass env settings like APD_RPD=0.1,APD_RGT=10,APD_DEF=8,APD_RTPS=10 (or _ for baseline).
Measures win/elim. Seat-swapped, subprocess-per-game.
"""
import os, sys, json, subprocess, statistics as st
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777,
         2, 5, 13, 29, 64, 88, 101, 222, 333, 555]

WORKER = r'''
import os, sys, json, warnings
warnings.filterwarnings("ignore")
a, b, seed, env = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
if env != "_":
    for kv in env.split(";"):
        k, v = kv.split("=", 1); os.environ[k] = v
from kaggle_environments import make
e = make("orbit_wars", configuration={"seed": seed})
e.run([a, b]); steps = e.steps; n = len(steps)
def ships(o, s):
    return sum(float(p[5]) for p in (o.get("planets") or []) if int(p[1]) == s) \
         + sum(float(x[6]) for x in (o.get("fleets") or []) if int(x[1]) == s)
o = steps[-1][0]["observation"]
print(json.dumps({"r0": steps[-1][0]["reward"], "r1": steps[-1][1]["reward"],
                  "elim": ships(o, 0) == 0, "n": n}))
'''

def one(args):
    cand, opp, seed, env = args
    out = subprocess.run([sys.executable, "-c", WORKER, cand, opp, str(seed), env],
                         capture_output=True, text=True, cwd=ROOT, timeout=400)
    line = [l for l in out.stdout.splitlines() if l.startswith("{")]
    return json.loads(line[-1]) if line else None

def run(cand_dir, opp_dir, env):
    cand = os.path.join("bots", cand_dir, "main.py")
    opp = os.path.join("bots", opp_dir, "main.py")
    jobs = [(cand, opp, s, env) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = [r for r in ex.map(one, jobs) if r]
    n = len(res)
    w = sum(1 for r in res if r["r0"] > r["r1"])
    e = sum(1 for r in res if r["elim"])
    return n, w, e

if __name__ == "__main__":
    opps = sys.argv[1].split(",")
    env = sys.argv[2]
    cand = sys.argv[3]
    print("cand=%s env=%s" % (cand, env))
    print("opp           | n  win  elim")
    for o in opps:
        n, w, e = run(cand, o, env)
        print("%-13s | %d  %3d%% %4d%%" % (o, n, 100*w//n, 100*e//n))
