import os,sys,json,subprocess,statistics as st,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS=[1,3,7,11,21,42,99,123,256,777,2,13,29,64,88,101]
W=r'''
import os,sys,json,warnings; warnings.filterwarnings("ignore")
cand,seed,rot=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
field=[cand,"bots/ns_holdcombo/main.py","bots/ns_intruder_1205/main.py","bots/ns_spray/main.py"]
order=field[rot:]+field[:rot]; cseat=(4-rot)%4
from kaggle_environments import make
e=make("orbit_wars",configuration={"seed":seed}); e.run(order); steps=e.steps; n=len(steps)
def sh(o,s): return sum(float(p[5]) for p in (o.get("planets") or []) if int(p[1])==s)+sum(float(f[6]) for f in (o.get("fleets") or []) if int(f[1])==s)
elim=any(sh(steps[t][0]["observation"],cseat)==0 for t in range(n))
fin=sh(steps[-1][0]["observation"],cseat); rank=1+sum(1 for s in range(4) if sh(steps[-1][0]["observation"],s)>fin)
print(json.dumps({"elim":elim,"win":rank==1,"rank":rank}))
'''
def one(a):
    cand,seed,rot,env=a
    e2=dict(os.environ); 
    for kv in env.split(";"):
        if kv: k,v=kv.split("="); e2[k]=v
    o=subprocess.run([sys.executable,"-c",W,cand,str(seed),str(rot)],capture_output=True,text=True,cwd=ROOT,timeout=400,env=e2)
    l=[x for x in o.stdout.splitlines() if x.startswith("{")]
    return json.loads(l[-1]) if l else None
if __name__=="__main__":
    cand="bots/ns_apst/main.py"
    CONFIGS=[("tvw30 (cur)","AP4_TVW=30"),
             ("tvw30 waves9","AP4_TVW=30;AP4_WAVES=9"),
             ("tvw30 waves12","AP4_TVW=30;AP4_WAVES=12"),
             ("tvw30 waves9 src8","AP4_TVW=30;AP4_WAVES=9;AP4_SRC=8")]
    print("config (64 games)     | win%  elim%  avgRank")
    for name,env in CONFIGS:
        jobs=[(cand,s,r,env) for s in SEEDS for r in range(4)]
        ctx=mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=7,mp_context=ctx) as ex:
            res=[r for r in ex.map(one,jobs) if r]
        win=100*sum(1 for r in res if r["win"])/len(res)
        elim=100*sum(1 for r in res if r["elim"])/len(res)
        rank=st.mean([r["rank"] for r in res])
        print("%-21s | %3.0f%%  %3.0f%%   %.2f"%(name,win,elim,rank))
