"""Test pv2_apn (neutral_roi expansion) vs pv2_ap baseline on collapse-reproducers.
Measures win/elim AND midgame planet count (the thesis: raise our held-planet count).
Seat-swapped, subprocess-per-game. Set APN_NEUTRAL_ROI to sweep the bar.
"""
import os, sys, json, subprocess, statistics as st
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [1, 3, 7, 11, 21, 42, 99, 123, 256, 777]

WORKER = r'''
import os, sys, json, warnings
warnings.filterwarnings("ignore")
a, b, seed, nrt = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
if nrt != "_": os.environ["APN_NEUTRAL_ROI"] = nrt
from kaggle_environments import make
env = make("orbit_wars", configuration={"seed": seed})
env.run([a, b])
steps = env.steps
n = len(steps)
def planets(o, s): return sum(1 for p in (o.get("planets") or []) if int(p[1]) == s)
def ships(o, s):
    return sum(float(p[5]) for p in (o.get("planets") or []) if int(p[1]) == s) \
         + sum(float(x[6]) for x in (o.get("fleets") or []) if int(x[1]) == s)
# our seat = 0 (a is our candidate). midgame planet count at t=100,150
def at(t):
    o = steps[min(t, n-1)][0]["observation"]; return planets(o, 0), planets(o, 1)
mid = at(150)
o = steps[-1][0]["observation"]
elim = ships(o, 0) == 0
print(json.dumps({"r0": steps[-1][0]["reward"], "r1": steps[-1][1]["reward"],
                  "myMidPl": mid[0], "opMidPl": mid[1], "elim": elim, "steps": n}))
'''

def one(args):
    cand, opp, seed, nrt = args
    out = subprocess.run([sys.executable, "-c", WORKER, cand, opp, str(seed), nrt],
                         capture_output=True, text=True, cwd=ROOT, timeout=400)
    line = [l for l in out.stdout.splitlines() if l.startswith("{")]
    if not line:
        return None
    return json.loads(line[-1])

def run(cand_dir, opp_dir, nrt):
    cand = os.path.join("bots", cand_dir, "main.py")
    opp = os.path.join("bots", opp_dir, "main.py")
    jobs = [(cand, opp, s, nrt) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = [r for r in ex.map(one, jobs) if r]
    wins = sum(1 for r in res if r["r0"] > r["r1"])
    elim = sum(1 for r in res if r["elim"])
    midpl = st.mean([r["myMidPl"] for r in res])
    opmidpl = st.mean([r["opMidPl"] for r in res])
    return len(res), wins, elim, midpl, opmidpl

if __name__ == "__main__":
    opps = sys.argv[1].split(",") if len(sys.argv) > 1 else ["ns_aggro2", "ns_swarm2"]
    nrt = sys.argv[2] if len(sys.argv) > 2 else "_"
    cand = sys.argv[3] if len(sys.argv) > 3 else "ns_apn"
    print("cand=%s nrt=%s" % (cand, nrt))
    print("opp           | n  win  elim | myMidPl opMidPl")
    for o in opps:
        n, w, e, mp, op = run(cand, o, nrt)
        print("%-13s | %d  %3d%% %4d%% | %5.1f   %5.1f" % (o, n, 100*w//n, 100*e//n, mp, op))
