from kaggle_environments import make
def play(ags,s,mode):
    e=make("orbit_wars",configuration={"seed":s}); e.run(ags)
    return [x["reward"] for x in e.steps[-1]]
INTR="/Users/stefandulgheru/Downloads/submission_intruder_roi/main.py"
V47="work_v47/main.py"; V48="work_v48/main.py"
def duel(A,B,seeds):
    aw=bw=d=0
    for s in seeds:
        for sw in (False,True):
            ags=[B,A] if sw else [A,B]; ai,bi=(1,0) if sw else (0,1)
            r=play(ags,s,"1v1")
            if r[ai]>r[bi]:aw+=1
            elif r[bi]>r[ai]:bw+=1
            else:d+=1
    return aw,bw,d
seeds=list(range(6000,6015))
for name,(A,B) in [("intruder vs v47",(INTR,V47)),("intruder vs v48",(INTR,V48)),("v47 vs v48",(V47,V48))]:
    aw,bw,d=duel(A,B,seeds); n=aw+bw+d
    print(f"1v1 {name}: A={aw} B={bw} draw={d}  (A {100*(aw+0.5*d)/n:.0f}%)")
