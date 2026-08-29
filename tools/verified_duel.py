import sys,json,subprocess,multiprocessing as mp,os
from concurrent.futures import ProcessPoolExecutor
ROOT="/Users/stefandulgheru/projects/orbit wars"
_W=r'''
import sys,json,warnings; warnings.filterwarnings("ignore")
a,b,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
from kaggle_environments import make
env=make("orbit_wars",configuration={"seed":seed}); env.run([a,b])
r=[env.steps[-1][i].get("reward") for i in range(2)]
print("RES",json.dumps(r))
'''
def one(job):
    a,b,seed=job
    try:
        r=subprocess.run([sys.executable,"-c",_W,a,b,str(seed)],capture_output=True,text=True,cwd=ROOT,timeout=600)
        ln=[l for l in r.stdout.splitlines() if l.startswith("RES")]
        return json.loads(ln[-1][4:]) if ln else None
    except Exception: return None
def duel(A,B,n=20,label=""):
    pa="bots/%s/main.py"%A; pb="bots/%s/main.py"%B
    jobs=[]
    for s in range(n):
        jobs.append((pa,pb,200+s)); jobs.append((pb,pa,200+s))
    with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context("fork")) as ex:
        res=list(ex.map(one,jobs))
    w=l=d=0
    for job,r in zip(jobs,res):
        if r is None: continue
        ai=0 if job[0]==pa else 1
        if (r[ai] or 0)>(r[1-ai] or 0): w+=1
        elif (r[1-ai] or 0)>(r[ai] or 0): l+=1
        else: d+=1
    nn=w+l+d
    print(f"{label} {A} vs {B}: {100*w/nn:.0f}% A-wins  ({w}-{l}-{d})",flush=True)
if __name__=="__main__":
    duel("ns_paci","ns_mid25",20,"[PACIFIST test  expect ~0%]")
    duel("ns_mid25","ns_mid25b",20,"[IDENTITY test  expect ~50%]")
