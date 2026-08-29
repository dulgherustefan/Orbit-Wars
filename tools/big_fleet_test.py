import os, sys, json, subprocess, statistics as st, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
ROOT=os.path.abspath("."); SEEDS=[1,3,7,11,21,42,99,123]
_W=r'''
import os,sys,json,warnings,statistics as st; warnings.filterwarnings("ignore")
cand,opp,seed,cseat=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
from kaggle_environments import make
order=[cand,opp] if cseat==0 else [opp,cand]
env=make("orbit_wars",configuration={"seed":seed}); env.run(order); steps=env.steps
def pl(o,s): return sum(1 for p in (o.get("planets") or []) if int(p[1])==s)
traj=[pl(steps[t][0]["observation"],cseat) for t in range(len(steps))]
sizes=[float(m[2]) for t in range(len(steps)) for m in (steps[t][cseat].get("action") or [])]
peak=max(traj); 
r=env.steps[-1]; my=r[cseat]["reward"]; op=r[1-cseat]["reward"]
print(json.dumps({"win":1 if my>op else 0,"peak":peak,"final":traj[-1],
  "drop":(peak-traj[-1])/max(peak,1),"medFleet":st.median(sizes) if sizes else 0,"n":len(sizes)}))
'''
def _one(a):
    o=subprocess.run([sys.executable,"-c",_W,*a],capture_output=True,text=True,cwd=ROOT,timeout=400)
    l=[x for x in o.stdout.splitlines() if x.startswith("{")]; return json.loads(l[-1]) if l else None
def test(cand,opps,seeds):
    jobs=[]
    for o in opps.values():
        for sd in seeds:
            jobs.append((cand,o,str(sd),"0")); jobs.append((cand,o,str(sd),"1"))
    ctx=mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=6,mp_context=ctx) as ex: res=list(ex.map(_one,jobs))
    res=[r for r in res if r]
    w=sum(r["win"] for r in res); n=len(res)
    return 100*w/n, st.mean([r["medFleet"] for r in res]), st.mean([r["peak"] for r in res]), st.mean([r["drop"] for r in res])
if __name__=="__main__":
    opps={"prodv2_tvw":"bots/ns_big_base/main.py","producerv2":"bots/ns_pub_producerv2/main.py"}
    cands={"big_base":"bots/ns_big_base/main.py","big_min20":"bots/ns_big_min20/main.py",
           "big_min30":"bots/ns_big_min30/main.py","big_roi17":"bots/ns_big_roi17/main.py"}
    print("vs OUR BEST (prodv2_tvw + producerv2), isolated. TARGET: medFleet~63, drop<10%\n")
    print(f"{'variant':<10}{'win%':>6}{'medFleet':>9}{'peak':>6}{'drop%':>7}")
    for cn,cp in cands.items():
        wr,mf,pk,dr=test(cp,opps,SEEDS)
        print(f"{cn:<10}{wr:>5.0f}%{mf:>9.0f}{pk:>6.1f}{dr*100:>6.0f}%",flush=True)
