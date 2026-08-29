import json, os, glob, math, statistics as st
from collections import defaultdict

ME = 'Hello San Francisco'

def safe_load(p):
    try: d = json.load(open(p))
    except: return None
    if 'info' not in d or 'Agents' not in d.get('info',{}): return None
    return d

def planets_owned(d, t, seat):
    return [p for p in d['steps'][t][0]['observation']['planets'] if int(p[1])==seat]

def n_owned(d, t, seat):
    return sum(1 for p in d['steps'][t][0]['observation']['planets'] if int(p[1])==seat)

# CLEAN METRIC: count planets we owned at the start of the collapse window that we still own K turns later.
# "Lose-while-attacking": in the window, count (planets we captured) vs (planets we lost). If we lose
# more than we gain while having ATTACKED (committed ships outward), that's the over-extension error.

def window_trade(d, seat, t0, t1):
    pm0 = {p[0]: int(p[1]) for p in d['steps'][t0][0]['observation']['planets']}
    pm1 = {p[0]: int(p[1]) for p in d['steps'][t1][0]['observation']['planets']}
    gained = sum(1 for pid in pm1 if pm1[pid]==seat and pm0.get(pid)!=seat)
    lost   = sum(1 for pid in pm0 if pm0[pid]==seat and pm1.get(pid)!=seat)
    return gained, lost

# Tight threat: enemy fleet(s) inbound to planet pid arriving within ARR turns that, combined,
# exceed the planet's CURRENT garrison (would flip it if undefended).
def tight_threat(d, t, pid, seat, arr=6):
    o = d['steps'][t][0]['observation']
    pm = {p[0]: p for p in o['planets']}
    if pid not in pm: return 0, 0
    p = pm[pid]; px, py = p[2], p[3]; garr = int(p[5])
    inbound = 0
    for f in o.get('fleets') or []:
        if int(f[1])==seat: continue
        fx, fy, ang = f[2], f[3], f[4]
        d_now = math.hypot(px-fx, py-fy)
        nx, ny = fx+math.cos(ang)*3, fy+math.sin(ang)*3
        d_next = math.hypot(px-nx, py-ny)
        if d_next < d_now and d_now <= arr*6:
            inbound += int(f[6])
    return inbound, garr

# For each loss: in [TP-3, TP+15], (a) net planet trade, (b) how many of OUR full-drains were of a
# TIGHTLY threatened planet (inbound>garrison), and did that exact planet flip.
CASES = {
 'episode-81403543-replay.json':38,'episode-81404123-replay.json':51,'episode-81407879-replay.json':35,
 'episode-81408902-replay.json':80,'episode-81414748-replay.json':62,'episode-81416669-replay.json':37,
 'episode-81417053-replay.json':77,
}
print('=== COLLAPSE WINDOW [TP-3, TP+15]: planet trade + tightly-threatened full-drains ===')
print('%-12s | net trade (gain-lost)  | our bad-drains (drained planet w/ inbound>garr that then flipped)' % 'episode')
tot_gain=tot_lost=0; tot_baddrain=0
for fn, tp in CASES.items():
    d = safe_load('data/ap_1v1_loss/'+fn)
    ag=[a['Name'] for a in d['info']['Agents']]; me=ag.index(ME); op=1-me
    n=len(d['steps']); t0=max(0,tp-3); t1=min(n-1,tp+15)
    g,l = window_trade(d, me, t0, t1)
    tot_gain+=g; tot_lost+=l
    # bad drains
    bad=0; baddetail=[]
    for t in range(t0, t1+1):
        acts=d['steps'][t][me].get('action') or []
        by_src=defaultdict(int)
        for a in acts: by_src[int(a[0])]+=int(a[2])
        pm={p[0]:p for p in d['steps'][t][0]['observation']['planets']}
        for pid,sent in by_src.items():
            p=pm.get(pid)
            if not p or int(p[1])!=me: continue
            garr=int(p[5]); resid=garr-sent
            inbound,_=tight_threat(d,t,pid,me,arr=6)
            if inbound>0 and inbound>resid and sent>=garr*0.8:  # we drained ~all of a planet under real threat
                # did it flip within next 8 turns?
                flipped=False
                for tt in range(t+1,min(n,t+9)):
                    pm2={q[0]:int(q[1]) for q in d['steps'][tt][0]['observation']['planets']}
                    if pm2.get(pid)!=me: flipped=True; break
                if flipped:
                    bad+=1; baddetail.append('P%d@t%d(sent%d,inbound%d,resid%d)'%(pid,t,sent,inbound,resid))
    tot_baddrain+=bad
    print('%-12s | +%d -%d (net %+d)   | %d bad-drains: %s' % (fn[8:17], g, l, g-l, bad, ', '.join(baddetail[:4])))
print()
print('AGGREGATE: net planet trade in collapse window = +%d gained / -%d lost (NET %+d)' % (tot_gain, tot_lost, tot_gain-tot_lost))
print('AGGREGATE: confirmed bad full-drains (drained a planet with inbound>residual that then flipped) = %d' % tot_baddrain)
