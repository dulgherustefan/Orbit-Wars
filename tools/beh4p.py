import os,sys,json,subprocess,statistics as st,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS=[1,3,7,11,21,42,99,123,256,777,2,13,29,64]
W=r'''
import os,sys,json,warnings; warnings.filterwarnings("ignore")
cand,seed,rot=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
field=[cand,"bots/ns_holdcombo/main.py","bots/ns_intruder_1205/main.py","bots/ns_spray/main.py"]
order=field[rot:]+field[:rot]; cseat=(4-rot)%4
from kaggle_environments import make
e=make("orbit_wars",configuration={"seed":seed}); e.run(order); steps=e.steps; n=len(steps)
def sh(o,s): return sum(float(p[5]) for p in (o.get("planets") or []) if int(p[1])==s)+sum(float(f[6]) for f in (o.get("fleets") or []) if int(f[1])==s)
elim=any(sh(steps[t][0]["observation"],cseat)==0 for t in range(n))
prev={int(x[0]):int(x[1]) for x in steps[0][0]["observation"]["planets"]}
neu=en=0
for t in range(1,n):
    for x in steps[t][0]["observation"]["planets"]:
        pid=int(x[0]); ow=int(x[1]); pv=prev.get(pid,-1)
        if ow!=pv and ow==cseat:
            if pv<0: neu+=1
            else: en+=1
        prev[pid]=ow
fin=sh(steps[-1][0]["observation"],cseat); rank=1+sum(1 for s in range(4) if sh(steps[-1][0]["observation"],s)>fin)
print(json.dumps({"elim":elim,"neu":neu,"en":en,"win":rank==1}))
'''
def one(a):
    cand,seed,rot=a
    o=subprocess.run([sys.executable,"-c",W,cand,str(seed),str(rot)],capture_output=True,text=True,cwd=ROOT,timeout=400)
    l=[x for x in o.stdout.splitlines() if x.startswith("{")]
    return json.loads(l[-1]) if l else None
if __name__=="__main__":
    for name,cand in [("pv2_ap baseline","bots/ns_apref/main.py"),("pv2_ap_tvw30","bots/ns_aptvw/main.py")]:
        jobs=[(cand,s,r) for s in SEEDS for r in range(4)]
        ctx=mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=7,mp_context=ctx) as ex:
            res=[r for r in ex.map(one,jobs) if r]
        elim=100*sum(1 for r in res if r["elim"])/len(res)
        win=100*sum(1 for r in res if r["win"])/len(res)
        neu=st.mean([r["neu"] for r in res]); en=st.mean([r["en"] for r in res])
        print("%-16s | win=%.0f%% elim=%.0f%% | neutral=%.1f enemy=%.1f (neu%%=%.0f)"%(name,win,elim,neu,en,100*neu/max(neu+en,1)))
