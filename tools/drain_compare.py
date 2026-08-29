import json, os, glob, statistics as st

ME = 'Hello San Francisco'

# Metric: when a planet is used as a launch SOURCE, what fraction of its garrison is sent?
# Full-drain => ~100% (leaves planet near 0). Defensive players leave a residual garrison.
# We compute: for each launch action, ships_sent / (garrison_before) = drain ratio.
# Also: "leave residual" = garrison_after_launch.

def drain_stats(d, seat):
    ratios = []
    residuals = []
    n = len(d['steps'])
    for t in range(n):
        acts = d['steps'][t][seat].get('action') or []
        if not acts: continue
        pm = {p[0]: p for p in d['steps'][t][seat if False else 0]['observation']['planets']}
        # group launches by source planet
        from collections import defaultdict
        by_src = defaultdict(int)
        for a in acts:
            by_src[int(a[0])] += int(a[2])
        for pid, sent in by_src.items():
            p = pm.get(pid)
            if p is None: continue
            garr = int(p[5])
            # garrison before launch: planet ships at step t already reflect production but not this launch removal
            if garr <= 0: continue
            ratio = sent / garr
            ratios.append(min(ratio, 1.0))
            residuals.append(max(0, garr - sent))
    return ratios, residuals

# Compare in the 7 loss games: us vs the winner
CASES = [
    ('data/ap_1v1_loss/episode-81403543-replay.json'),
    ('data/ap_1v1_loss/episode-81404123-replay.json'),
    ('data/ap_1v1_loss/episode-81407879-replay.json'),
    ('data/ap_1v1_loss/episode-81408902-replay.json'),
    ('data/ap_1v1_loss/episode-81414748-replay.json'),
    ('data/ap_1v1_loss/episode-81416669-replay.json'),
    ('data/ap_1v1_loss/episode-81417053-replay.json'),
]
print('=== DRAIN RATIO: ships_sent / source_garrison (1.0 = full-drain, leaves ~0 defenders) ===')
print('%-12s %-20s | OUR drain (med, %%full)  resid_med | WINNER drain (med, %%full) resid_med' % ('episode','opp'))
all_my=[]; all_op=[]; all_myr=[]; all_opr=[]
for p in CASES:
    d = json.load(open(p))
    ag = [a['Name'] for a in d['info']['Agents']]
    me = ag.index(ME); op = 1-me
    mr, mres = drain_stats(d, me)
    orr, ores = drain_stats(d, op)
    def pf(r): return 100*sum(1 for x in r if x>=0.95)/len(r) if r else 0
    print('%-12s %-20s | med=%.2f full=%2.0f%%  resid=%2d   | med=%.2f full=%2.0f%%  resid=%2d' % (
        os.path.basename(p)[8:17], ag[op][:20],
        st.median(mr) if mr else 0, pf(mr), int(st.median(mres)) if mres else 0,
        st.median(orr) if orr else 0, pf(orr), int(st.median(ores)) if ores else 0))
    all_my+=mr; all_op+=orr; all_myr+=mres; all_opr+=ores
print()
print('AGGREGATE: OUR drain med=%.2f  full(>=0.95)=%.0f%%  median residual=%d' % (st.median(all_my), 100*sum(1 for x in all_my if x>=0.95)/len(all_my), int(st.median(all_myr))))
print('AGGREGATE: WIN drain med=%.2f  full(>=0.95)=%.0f%%  median residual=%d' % (st.median(all_op), 100*sum(1 for x in all_op if x>=0.95)/len(all_op), int(st.median(all_opr))))

# Now the GOLD: top-bot WINNING replays (1v1 only). Measure winners' drain ratio.
print()
print('=== TOP-BOT WINNERS (data/replays_top20_fresh, 1v1 only): winner drain ratio ===')
top_ratios=[]; top_resid=[]
files = glob.glob('data/replays_top20_fresh/*.json')
cnt=0
for p in files:
    try:
        d = json.load(open(p))
    except: continue
    ag = [a['Name'] for a in d['info']['Agents']]
    if len(ag)!=2: continue
    rew = d.get('rewards')
    if not rew: continue
    win = rew.index(max(rew)) if max(rew)>min(rew) else None
    if win is None: continue
    r, res = drain_stats(d, win)
    top_ratios += r; top_resid += res
    cnt+=1
    if cnt>=120: break
print('  n_games=%d  winner drain med=%.2f  full(>=0.95)=%.0f%%  median residual=%d  mean residual=%.0f' % (
    cnt, st.median(top_ratios), 100*sum(1 for x in top_ratios if x>=0.95)/len(top_ratios), int(st.median(top_resid)), st.mean(top_resid)))
