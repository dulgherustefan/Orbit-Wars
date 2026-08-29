import json, os, glob, math, statistics as st
from collections import defaultdict

ME = 'Hello San Francisco'

def safe_load(p):
    try:
        d = json.load(open(p))
    except Exception:
        return None
    if 'info' not in d or 'Agents' not in d['info']:
        return None
    return d

def inbound_enemy_mass(d, t, pid, owner_seat, horizon=12):
    """Sum of enemy (not owner_seat) fleet ships whose distance to planet pid is shrinking
    and would arrive within ~horizon turns (rough: dist/6 <= horizon, heading toward planet)."""
    o = d['steps'][t][0]['observation']
    pm = {p[0]: p for p in o['planets']}
    if pid not in pm: return 0
    px, py = pm[pid][2], pm[pid][3]
    fl = o.get('fleets') or []
    mass = 0
    # need next-step positions to know direction; approximate heading by angle field [4]
    for f in fl:
        fown = int(f[1])
        if fown == owner_seat: continue
        fx, fy, ang = f[2], f[3], f[4]
        d_now = math.hypot(px-fx, py-fy)
        # projected position one step ahead along angle (speed up to 6)
        nx, ny = fx + math.cos(ang)*3, fy + math.sin(ang)*3
        d_next = math.hypot(px-nx, py-ny)
        if d_next < d_now and d_now <= horizon*6:
            mass += int(f[6])
    return mass

def threat_drain_stats(d, seat, horizon=12):
    """For each launch FROM a planet, is that planet under inbound enemy threat at launch time?
    Returns counts: (threatened_source_launches, total_launches, ships_drained_from_threatened)."""
    n = len(d['steps'])
    thr_launch = 0; tot_launch = 0; ships_thr = 0; ships_tot = 0
    # also: did the threatened, drained planet flip within next 10 turns?
    flips_after_drain = 0; drained_threatened_events = 0
    for t in range(n):
        acts = d['steps'][t][seat].get('action') or []
        if not acts: continue
        o = d['steps'][t][0]['observation']
        pm = {p[0]: p for p in o['planets']}
        by_src = defaultdict(int)
        for a in acts:
            by_src[int(a[0])] += int(a[2])
        for pid, sent in by_src.items():
            p = pm.get(pid)
            if p is None or int(p[1]) != seat: continue
            garr = int(p[5])
            if garr <= 0: continue
            tot_launch += 1; ships_tot += sent
            inbound = inbound_enemy_mass(d, t, pid, seat, horizon)
            residual = garr - sent
            # threatened source = inbound enemy mass exceeds what we leave behind
            if inbound > 0 and inbound > residual:
                thr_launch += 1; ships_thr += sent
                drained_threatened_events += 1
                # did it flip within 10 turns?
                for tt in range(t+1, min(n, t+11)):
                    pm2 = {q[0]: q for q in d['steps'][tt][0]['observation']['planets']}
                    if pid in pm2 and int(pm2[pid][1]) != seat:
                        flips_after_drain += 1
                        break
    return dict(thr=thr_launch, tot=tot_launch, ships_thr=ships_thr, ships_tot=ships_tot,
                events=drained_threatened_events, flips=flips_after_drain)

CASES = sorted(glob.glob('data/ap_1v1_loss/*.json'))
print('=== "Drain a THREATENED planet" rate (launching FROM a planet with more inbound enemy mass than we leave) ===')
print('%-12s %-20s | OUR thr-launch%%  (drain->flip)  | WINNER thr-launch%%' % ('episode','opp'))
agg_my = defaultdict(int); agg_op = defaultdict(int)
for p in CASES:
    d = safe_load(p)
    if d is None: continue
    ag = [a['Name'] for a in d['info']['Agents']]
    if len(ag)!=2 or ME not in ag: continue
    me = ag.index(ME); op = 1-me
    ms = threat_drain_stats(d, me); osd = threat_drain_stats(d, op)
    for k in ms: agg_my[k]+=ms[k]; agg_op[k]+=osd[k]
    mpct = 100*ms['thr']/max(1,ms['tot']); opct=100*osd['thr']/max(1,osd['tot'])
    print('%-12s %-20s | %5.1f%% (%d/%d drained->%d flipped) | %5.1f%%' % (
        os.path.basename(p)[8:17], ag[op][:20], mpct, ms['thr'], ms['tot'], ms['flips'], opct))
print()
print('AGGREGATE (7 losses):')
print('  OURS : threatened-source launches = %d/%d (%.1f%%); of those that were drained, %d flipped to enemy within 10 turns' % (
    agg_my['thr'], agg_my['tot'], 100*agg_my['thr']/max(1,agg_my['tot']), agg_my['flips']))
print('  WINNER: threatened-source launches = %d/%d (%.1f%%); flipped %d' % (
    agg_op['thr'], agg_op['tot'], 100*agg_op['thr']/max(1,agg_op['tot']), agg_op['flips']))

# Top-bot winners baseline (1v1)
print()
print('=== TOP-BOT WINNERS (replays_top20_fresh, 1v1): how often do winners drain a threatened source? ===')
agg_w = defaultdict(int); games=0
for p in glob.glob('data/replays_top20_fresh/*.json'):
    d = safe_load(p)
    if d is None: continue
    ag = [a['Name'] for a in d['info']['Agents']]
    if len(ag)!=2: continue
    rew = d.get('rewards')
    if not rew or max(rew)==min(rew): continue
    win = rew.index(max(rew))
    ws = threat_drain_stats(d, win)
    for k in ws: agg_w[k]+=ws[k]
    games+=1
    if games>=80: break
print('  n_games=%d  winner threatened-source launches = %d/%d (%.1f%%); flipped %d' % (
    games, agg_w['thr'], agg_w['tot'], 100*agg_w['thr']/max(1,agg_w['tot']), agg_w['flips']))
