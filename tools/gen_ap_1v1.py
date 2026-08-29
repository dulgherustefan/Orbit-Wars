#!/usr/bin/env python3
"""Run seat-swapped 1v1 games and dump full replay JSON in the kaggle replay format
so fp_1v1.py can fingerprint OUR bot's actual behavior (not just losses).

  python3 tools/gen_ap_1v1.py <botA_main> <botB_main> <nameA> <nameB> <outdir> [nseeds]
"""
import os, sys, json, subprocess
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123]

_WORKER = r'''
import os, sys, json, warnings
warnings.filterwarnings("ignore")
a, b, seed, na, nb, out = sys.argv[1:7]
seed = int(seed)
from kaggle_environments import make
env = make("orbit_wars", configuration={"seed": seed})
env.run([a, b])
# Build replay in the same shape fp_1v1 expects: info.Agents[].Name, rewards, steps
steps = env.steps
last = steps[-1]
rewards = [last[0]["reward"], last[1]["reward"]]
# strip to just observation/reward per seat (keep seat0 obs which has full board)
slim = []
for st in steps:
    row = []
    for seat in st:
        row.append({"observation": seat["observation"], "reward": seat.get("reward")})
    slim.append(row)
rep = {"info": {"Agents": [{"Name": na}, {"Name": nb}]},
       "rewards": rewards, "steps": slim}
with open(out, "w") as f:
    json.dump(rep, f)
print(json.dumps({"r0": rewards[0], "r1": rewards[1], "steps": len(steps)}))
'''


def _one(args):
    a, b, seed, na, nb, out = args
    r = subprocess.run([sys.executable, "-c", _WORKER, a, b, str(seed), na, nb, out],
                       capture_output=True, text=True, cwd=ROOT, timeout=600)
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if not line:
        sys.stderr.write(r.stderr[-500:])
        return None
    return json.loads(line[-1])


def main():
    a, b, na, nb, outdir = sys.argv[1:6]
    nseeds = int(sys.argv[6]) if len(sys.argv) > 6 else len(SEEDS)
    os.makedirs(outdir, exist_ok=True)
    jobs = []
    for sd in SEEDS[:nseeds]:
        jobs.append((a, b, sd, na, nb, os.path.join(outdir, "g_%d_seat0.json" % sd)))
        jobs.append((b, a, sd, nb, na, os.path.join(outdir, "g_%d_seat1.json" % sd)))
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        res = list(ex.map(_one, jobs))
    ok = [r for r in res if r]
    print("ran %d/%d games -> %s" % (len(ok), len(jobs), outdir))


if __name__ == "__main__":
    main()
