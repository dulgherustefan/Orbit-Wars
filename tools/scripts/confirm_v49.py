from kaggle_environments import make
import math
def play(ags,s):
    e=make("orbit_wars",configuration={"seed":s}); e.run(ags)
    return [x["reward"] for x in e.steps[-1]]
NEW="work/main.py"; OLD="work_v47/main.py"
# 4p: 2x NEW vs 2x OLD on fresh seeds (real win/loss)
v=l=d=0
for s in range(9600,9630):
    for swap in (False,True):
        ags=[OLD,NEW,OLD,NEW] if swap else [NEW,OLD,NEW,OLD]
        ni,oi=([1,3],[0,2]) if swap else ([0,2],[1,3])
        r=play(ags,s)
        sn=sum(r[i] for i in ni); so=sum(r[i] for i in oi)
        if sn>so:v+=1
        elif so>sn:l+=1
        else:d+=1
n=v+l+d; wr=(v+0.5*d)/n; std=math.sqrt(0.25/n)
print(f"4p v49 vs v47 (file-based, fresh): {100*wr:.1f}%  ({v}-{l}-{d} / {n})  +{(wr-0.5)/std:.2f} std")
# quick 1v1 re-confirm still strong with both edits in place
v=l=d=0
for s in range(9600,9620):
    for swap in (False,True):
        ags=[OLD,NEW] if swap else [NEW,OLD]
        ni,oi=(1,0) if swap else (0,1)
        r=play(ags,s)
        if r[ni]>r[oi]:v+=1
        elif r[oi]>r[ni]:l+=1
        else:d+=1
n=v+l+d
print(f"1v1 v49 vs v47 (file-based, fresh): {100*(v+0.5*d)/n:.1f}%  ({v}-{l}-{d} / {n})")
