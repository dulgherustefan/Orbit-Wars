from kaggle_environments import make
import math
def play(ags,s):
    e=make("orbit_wars",configuration={"seed":s}); e.run(ags)
    return [x["reward"] for x in e.steps[-1]]
NEW="work/main.py"; OLD="work_v47/main.py"
# 1v1: new vs old
v=l=d=0
for s in range(9500,9530):
    for swap in (False,True):
        ags=[OLD,NEW] if swap else [NEW,OLD]
        ni,oi=(1,0) if swap else (0,1)
        r=play(ags,s)
        if r[ni]>r[oi]:v+=1
        elif r[oi]>r[ni]:l+=1
        else:d+=1
n=v+l+d; wr=(v+0.5*d)/n; std=math.sqrt(0.25/n)
print(f"1v1 v48-file vs v47-file: {100*wr:.1f}%  ({v}-{l}-{d} / {n})  +{(wr-0.5)/std:.2f} std")
# 4p: 2x new vs 2x old (should be ~50% since 4p config unchanged)
v=l=d=0
for s in range(9500,9512):
    for swap in (False,True):
        ags=[OLD,NEW,OLD,NEW] if swap else [NEW,OLD,NEW,OLD]
        ni,oi=([1,3],[0,2]) if swap else ([0,2],[1,3])
        r=play(ags,s)
        sn=sum(r[i] for i in ni); so=sum(r[i] for i in oi)
        if sn>so:v+=1
        elif so>sn:l+=1
        else:d+=1
n=v+l+d
print(f"4p  v48 vs v47 (config unchanged, expect ~50%): {100*(v+0.5*d)/n:.0f}%  ({v}-{l}-{d} / {n})")
