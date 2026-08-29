import json, os, statistics as st

ME = 'Hello San Francisco'
CASES = [
    ('data/ap_1v1_loss/episode-81403543-replay.json', 38),
    ('data/ap_1v1_loss/episode-81404123-replay.json', 51),
    ('data/ap_1v1_loss/episode-81407879-replay.json', 35),
    ('data/ap_1v1_loss/episode-81408902-replay.json', 80),
    ('data/ap_1v1_loss/episode-81414748-replay.json', 62),
    ('data/ap_1v1_loss/episode-81416669-replay.json', 37),
    ('data/ap_1v1_loss/episode-81417053-replay.json', 77),
]

def load(p):
    d = json.load(open(p))
    ag = [a['Name'] for a in d['info']['Agents']]
    me = ag.index(ME); op = 1 - me
    return d, ag, me, op

def actions(d, t, seat):
    return d['steps'][t][seat].get('action') or []

print("Per-loss launch-SIZE distribution in the PRE-collapse window [TP-15, TP] (the moment we should be consolidating):")
print("%-22s %-22s | %-28s | %-28s" % ('episode','opp','OUR launches (size dist)','OPP launches (size dist)'))
agg_my_sizes=[]; agg_op_sizes=[]
agg_my_max_window=[]; agg_op_max_window=[]
agg_my_count=[]; agg_op_count=[]
for path, tp in CASES:
    d, ag, me, op = load(path)
    opp = ag[op]
    w0 = max(1, tp-15); w1 = tp
    my_sizes=[]; op_sizes=[]
    for t in range(w0, w1+1):
        my_sizes += [int(x[2]) for x in actions(d,t,me)]
        op_sizes += [int(x[2]) for x in actions(d,t,op)]
    def desc(s):
        if not s: return 'none'
        tiny = sum(1 for x in s if x<=8)
        return 'n=%d med=%d max=%d tiny<=8:%d/%d(%.0f%%)' % (len(s), int(st.median(s)), max(s), tiny, len(s), 100*tiny/len(s))
    print('%-22s %-22s | %-40s | %-40s' % (os.path.basename(path)[8:17], opp[:20], desc(my_sizes), desc(op_sizes)))
    agg_my_sizes += my_sizes; agg_op_sizes += op_sizes
    agg_my_max_window.append(max(my_sizes) if my_sizes else 0)
    agg_op_max_window.append(max(op_sizes) if op_sizes else 0)
    agg_my_count.append(len(my_sizes)); agg_op_count.append(len(op_sizes))

print()
print("AGGREGATE over all 7 losses, window [TP-15,TP]:")
def agg(s, lbl):
    tiny = sum(1 for x in s if x<=8)
    big = sum(1 for x in s if x>=40)
    print('  %s: launches=%d  med=%d  mean=%.1f  max=%d  tiny(<=8)=%d(%.0f%%)  big(>=40)=%d(%.0f%%)' % (
        lbl, len(s), st.median(s), st.mean(s), max(s), tiny, 100*tiny/len(s), big, 100*big/len(s)))
agg(agg_my_sizes, 'OURS ')
agg(agg_op_sizes, 'OPP  ')
print('  our max single launch per game (avg): %.0f  | opp: %.0f' % (st.mean(agg_my_max_window), st.mean(agg_op_max_window)))
print('  our launch COUNT per game (window): %.0f  | opp: %.0f' % (st.mean(agg_my_count), st.mean(agg_op_count)))

# Now: at TP exactly, what fraction of our total mass is "in flight" (committed/dispersed) vs garrisoned?
print()
print("AT TURNING POINT: ship deployment state (in-flight = committed to moves, can't defend):")
print("%-12s | our_inflight%%  opp_inflight%% | our_top_garr  opp_top_garr | our_planets opp_planets" % 'episode')
mif_pct=[]; oif_pct=[]
for path, tp in CASES:
    d, ag, me, op = load(path)
    o = d['steps'][tp][0]['observation']
    pl = o['planets']; fl = o.get('fleets') or []
    mg = sum(int(p[5]) for p in pl if int(p[1])==me)
    og = sum(int(p[5]) for p in pl if int(p[1])==op)
    mf = sum(int(f[6]) for f in fl if int(f[1])==me)
    of = sum(int(f[6]) for f in fl if int(f[1])==op)
    mtop = max([int(p[5]) for p in pl if int(p[1])==me], default=0)
    otop = max([int(p[5]) for p in pl if int(p[1])==op], default=0)
    mpl = sum(1 for p in pl if int(p[1])==me); opl=sum(1 for p in pl if int(p[1])==op)
    mpct = 100*mf/max(1,mg+mf); opct=100*of/max(1,og+of)
    mif_pct.append(mpct); oif_pct.append(opct)
    print('%-12s | %6.0f%%        %6.0f%%       | %6d       %6d       | %4d       %4d' % (
        os.path.basename(path)[8:17], mpct, opct, mtop, otop, mpl, opl))
print('  AVG our in-flight%% = %.0f%%  vs opp = %.0f%%' % (st.mean(mif_pct), st.mean(oif_pct)))
