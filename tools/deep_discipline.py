"""Deep disciplined-behavior analysis of real ladder games: peak-drop (cascade), fleet-size
discipline, and the critical-moment behavior of winners vs us. Learn the disciplined style."""
import json, glob, statistics as st
US="Hello San Francisco"
def pl(o,s): return sum(1 for p in (o.get('planets') or []) if int(p[1])==s)
def sh(o,s): return sum(float(p[5]) for p in (o.get('planets') or []) if int(p[1])==s)+sum(float(f[6]) for f in (o.get('fleets') or []) if int(f[1])==s)
def analyze_seat(steps, seat):
    nT=len(steps); traj=[pl(steps[t][0]['observation'],seat) for t in range(nT)]
    peak=max(traj); peakt=traj.index(peak); final=traj[-1]
    drop=(peak-final)/max(peak,1)
    # fleet sizes launched
    sizes=[float(mv[2]) for t in range(nT) for mv in (steps[t][seat].get('action') or [])]
    # send fraction: avg garrison committed vs held (proxy: median fleet / typical garrison)
    return dict(peak=peak,peakt=peakt/max(nT-1,1),final=final,drop=drop,
                medFleet=(st.median(sizes) if sizes else 0),nLaunch=len(sizes))
print("=== DISCIPLINE analysis: winners vs us, all ladder games ===\n")
win_stats=[]; us_loss_stats=[]; us_win_stats=[]
for f in sorted(glob.glob('data/ladder_fresh/*.json'))+sorted(glob.glob('data/ladder_holdgate/*.json')):
    d=json.load(open(f)); steps=d['steps']; names=[a['Name'] for a in d['info']['Agents']]
    if US not in names or len(names)!=2: continue  # 1v1 only for clean comparison
    me=names.index(US); opp=1-me; rew=d['rewards']
    a_me=analyze_seat(steps,me); a_op=analyze_seat(steps,opp)
    we_won = rew[me]>rew[opp]
    if we_won: us_win_stats.append(a_me)
    else:
        us_loss_stats.append(a_me); win_stats.append(a_op)  # winner = opponent
def avg(stats,k): return st.mean([s[k] for s in stats]) if stats else 0
for lab,stats in [("WINNERS (beat us)",win_stats),("US in LOSSES",us_loss_stats),("US in WINS",us_win_stats)]:
    if not stats: continue
    print(f"{lab:18} n={len(stats):2} peak={avg(stats,'peak'):4.1f} peakTurn={avg(stats,'peakt'):.0%} final={avg(stats,'final'):4.1f} DROP={avg(stats,'drop'):.0%} medFleet={avg(stats,'medFleet'):3.0f} launches={avg(stats,'nLaunch'):3.0f}")
