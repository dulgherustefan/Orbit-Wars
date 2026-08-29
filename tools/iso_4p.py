"""Isolated, seat-rotated 4p evaluation. One fresh subprocess per game (avoids orbit_lite
contamination). Candidate occupies each of 4 seats once per seed; counts 1st-place finishes."""
from __future__ import annotations
import os, sys, json, subprocess, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [1,3,7,11,21,42,99,123,256,777]
_W = r'''
import os,sys,json,warnings; warnings.filterwarnings("ignore")
a,b,c,d,seed=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5])
from kaggle_environments import make
env=make("orbit_wars",configuration={"seed":seed}); env.run([a,b,c,d])
obs=env.steps[-1][0]["observation"]
def sc(s): return sum(float(p[5]) for p in (obs.get("planets") or []) if int(p[1])==s)+sum(float(f[6]) for f in (obs.get("fleets") or []) if int(f[1])==s)
print(json.dumps([sc(0),sc(1),sc(2),sc(3)]))
'''
def _one(args):
    order,seed=args
    out=subprocess.run([sys.executable,"-c",_W,*order,str(seed)],capture_output=True,text=True,cwd=ROOT,timeout=400)
    line=[l for l in out.stdout.splitlines() if l.startswith("[")]
    return json.loads(line[-1]) if line else None
def eval_cand(cand, field_opps, seeds, workers=6):
    jobs=[]
    field=[cand]+list(field_opps)
    for sd in seeds:
        for rot in range(4):
            order=field[rot:]+field[:rot]; cseat=(4-rot)%4
            jobs.append(((order,sd),cseat))
    ctx=mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers,mp_context=ctx) as ex:
        res=list(ex.map(_one,[j[0] for j in jobs]))
    wins=0; n=0; ranks=[]
    for (job,cseat),scores in zip(jobs,res):
        if scores is None: continue
        my=scores[cseat]; rank=1+sum(1 for x in scores if x>my); ranks.append(rank)
        if rank==1: wins+=1
        n+=1
    return (100*wins/n if n else 0), (sum(ranks)/len(ranks) if ranks else 0)
