import json, os, math, statistics as st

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

def pmap(d, t):
    return {p[0]: p for p in d['steps'][t][0]['observation']['planets']}

# KEY ANALYSIS: For each of OUR planets that we LOST (owner me->op) anywhere in [TP-3, TP+12],
# trace: ship count on that planet over [flip-10, flip+1], and whether WE had launched any
# reinforcement to it, vs how much the opp poured in. This isolates "failure to defend".

def losses_of_our_planets(d, me, op, tp, n):
    events = []
    w0 = max(1, tp-3); w1 = min(n-1, tp+14)
    prev = pmap(d, w0)
    for t in range(w0+1, w1+1):
        cur = pmap(d, t)
        for pid in cur:
            if pid in prev and int(prev[pid][1])==me and int(cur[pid][1])==op:
                events.append((t, pid))
        prev = cur
    return events

def reinforce_check(d, me, op, pid, flip_t, n):
    """Around the flip, how many ships did WE send toward pid vs the OPP, in [flip-8, flip]."""
    # We resolve a launch's target as the planet nearest to the fleet's eventual direction is hard;
    # instead measure garrison decline on pid and our launches FROM pid (draining defender!) vs total.
    series = []
    for t in range(max(0, flip_t-9), min(n, flip_t+2)):
        pm = pmap(d, t)
        p = pm.get(pid)
        own = int(p[1]) if p else None
        ships = int(p[5]) if p else None
        # did WE launch FROM this planet (draining its garrison)?
        out = 0
        for a in (d['steps'][t][0]['action'] or []):
            if int(a[0])==pid: out += int(a[2])
        series.append((t, own, ships, out))
    return series

for path, tp in CASES:
    d, ag, me, op = load(path)
    n = len(d['steps'])
    opp = ag[op]
    print('#'*90)
    print('%s vs %s  TP=%d' % (os.path.basename(path)[8:17], opp, tp))
    ev = losses_of_our_planets(d, me, op, tp, n)
    if not ev:
        print('  (no me->op planet flips in window; loss is by attrition/production, not a defended-planet loss)')
    for flip_t, pid in ev:
        ser = reinforce_check(d, me, op, pid, flip_t, n)
        # did we drain the defender right before it flipped?
        drained = sum(o for (_,_,_,o) in ser if o)
        print('  P%-3d flipped me->op @t%d:' % (pid, flip_t))
        line = '    garrison: ' + ' '.join('t%d:%s%s' % (t, ('?' if s is None else s), ('(drain%d)'%o if o else '')) for (t,own,s,o) in ser)
        print(line)
        if drained:
            print('      >>> WE DRAINED %d ships OFF this planet in the lead-up (launched attacks from the planet that then fell)' % drained)
    print()
