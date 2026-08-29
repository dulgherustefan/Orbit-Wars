import json, os, math

ME = 'Hello San Francisco'

# the 7 genuine 1v1 losses + their turning points (from turning_point.py)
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

def planets(d, t):
    return d['steps'][t][0]['observation']['planets']

def fleets(d, t):
    return d['steps'][t][0]['observation'].get('fleets') or []

def actions(d, t, seat):
    return d['steps'][t][seat].get('action') or []

def pmap(d, t):
    return {p[0]: p for p in planets(d, t)}

def dist(a, b):
    return math.hypot(a[2]-b[2], a[3]-b[3])

def analyze_case(path, tp):
    d, ag, me, op = load(path)
    n = len(d['steps'])
    opp = ag[op]
    print('#'*100)
    print('%s  vs %s  (steps=%d, TP=%d)' % (os.path.basename(path), opp, n, tp))

    # 1) Look at each enemy fleet that LANDS on/near one of our planets in [tp-4, tp+6] and flips/contests it.
    # We track: for the window, which of OUR planets the opponent targeted, with how much mass, and whether we
    # had any incoming reinforcement to that planet.
    w0 = max(1, tp - 6); w1 = min(n - 1, tp + 8)

    # Identify the decisive contested planet: a planet we owned at tp-? that gets pressured.
    # Approach: for each opp launch action in [w0-some, w1], resolve its target by nearest planet to landing trajectory.
    # Simpler: track opp fleets and find which of our planets lost ships / flipped.
    pm0 = pmap(d, tp - 1)
    pm1 = pmap(d, min(tp + 6, n - 1))

    print('  -- ownership change of planets between t%d and t%d --' % (tp-1, min(tp+6, n-1)))
    for pid in sorted(set(pm0) | set(pm1)):
        o0 = int(pm0[pid][1]) if pid in pm0 else None
        o1 = int(pm1[pid][1]) if pid in pm1 else None
        if o0 != o1:
            tag = ''
            if o0 == me and o1 == op: tag = '  *** WE LOST THIS PLANET ***'
            elif o0 == op and o1 == me: tag = '  (we captured)'
            print('    P%-3d owner %s -> %s%s' % (pid, o0, o1, tag))

    # 2) For our planets, show garrison over the window and whether enemy fleets were inbound.
    # inbound enemy fleet to planet pid at time t: an op fleet whose remaining travel will reach pid.
    # We approximate target by: at fleet appearance, nearest planet in direction of travel. Too noisy.
    # Instead: per turn, list opp launches with size and the source planet, and our launches with size & source.
    print('  -- launches around TP (src->size) --')
    print('  t   | OUR launches                         | OPP launches')
    for t in range(w0, w1 + 1):
        ma = actions(d, t, me); oa = actions(d, t, op)
        def fmt(a):
            return ' '.join('P%d:%d' % (int(x[0]), int(x[2])) for x in a) or '-'
        mark = '  <<<TP' if t == tp else ''
        print('  t%3d | %-36s | %-30s%s' % (t, fmt(ma), fmt(oa), mark))

    # 3) Concentration metric: at TP, what is our single biggest garrison vs opp biggest garrison,
    #    and how dispersed are our ships (how many planets hold > 50% of mass).
    def concentration(t):
        ps = [p for p in planets(d, t) if int(p[1]) == me]
        op_ps = [p for p in planets(d, t) if int(p[1]) == op]
        mg = sorted((int(p[5]) for p in ps), reverse=True)
        og = sorted((int(p[5]) for p in op_ps), reverse=True)
        my_in_flight = sum(int(f[6]) for f in fleets(d, t) if int(f[1]) == me)
        op_in_flight = sum(int(f[6]) for f in fleets(d, t) if int(f[1]) == op)
        return mg, og, my_in_flight, op_in_flight
    for t in [max(0, tp-3), tp, min(n-1, tp+3)]:
        mg, og, mif, oif = concentration(t)
        mtot = sum(mg)+mif; otot=sum(og)+oif
        print('  [t%d] OUR garr sorted %s (max %d, %.0f%% on top, %d in flight)  |  OPP garr %s (max %d, %.0f%% on top, %d in flight)' % (
            t, mg[:6], mg[0] if mg else 0, 100*(mg[0] if mg else 0)/max(1,mtot), mif,
            og[:6], og[0] if og else 0, 100*(og[0] if og else 0)/max(1,otot), oif))
    print()

for path, tp in CASES:
    analyze_case(path, tp)
