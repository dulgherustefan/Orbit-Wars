import json, glob, os, sys, math

ME = 'Hello San Francisco'

FILES = []
for d in ['data/ap_1v1_loss', 'data/last_losses']:
    FILES += sorted(glob.glob(d + '/*.json'))

def load(p):
    d = json.load(open(p))
    ag = [a['Name'] for a in d['info']['Agents']]
    if len(ag) != 2 or ME not in ag:
        return None
    me = ag.index(ME); op = 1 - me
    return d, ag, me, op

def snap(d, t, me, op):
    o = d['steps'][t][0]['observation']
    pl = o['planets']
    fl = o.get('fleets') or []
    mp = [p for p in pl if int(p[1]) == me]
    opp = [p for p in pl if int(p[1]) == op]
    mf = sum(int(f[6]) for f in fl if int(f[1]) == me)
    of = sum(int(f[6]) for f in fl if int(f[1]) == op)
    ms = sum(int(p[5]) for p in mp) + mf
    os_ = sum(int(p[5]) for p in opp) + of
    # production rate (sum of production of owned planets)
    mprod = sum(int(p[6]) for p in mp)
    oprod = sum(int(p[6]) for p in opp)
    return dict(myPl=len(mp), opPl=len(opp), myShip=ms, opShip=os_,
                myGarr=sum(int(p[5]) for p in mp), opGarr=sum(int(p[5]) for p in opp),
                myFlight=mf, opFlight=of, myProd=mprod, opProd=oprod)

def actions(d, t, seat):
    a = d['steps'][t][seat].get('action')
    return a if a else []

def planet_owner_at(d, t, pid):
    for p in d['steps'][t][0]['observation']['planets']:
        if p[0] == pid:
            return int(p[1]), int(p[5])
    return None, None

def find_turning_point(d, me, op):
    n = len(d['steps'])
    # combined ship advantage series
    adv = []
    for t in range(n):
        s = snap(d, t, me, op)
        adv.append(s['myShip'] - s['opShip'])
    # find last t where adv>=0 (we are even/ahead), turning point = transition to negative and never recovers
    # define collapse start: first t after our peak ship-advantage where adv goes negative and stays negative
    peak_t = max(range(n), key=lambda t: adv[t])
    tp = None
    for t in range(peak_t, n):
        if adv[t] < 0:
            tp = t
            break
    if tp is None:
        tp = peak_t
    return tp, peak_t, adv

def planet_flips(d, me, op, t0, t1):
    """Return list of (turn, planet_id, from_owner, to_owner) flips between t0 and t1."""
    flips = []
    prev = {}
    for p in d['steps'][t0][0]['observation']['planets']:
        prev[p[0]] = int(p[1])
    for t in range(t0+1, min(t1+1, len(d['steps']))):
        for p in d['steps'][t][0]['observation']['planets']:
            pid = p[0]; own = int(p[1])
            if pid in prev and prev[pid] != own:
                flips.append((t, pid, prev[pid], own))
            prev[pid] = own
    return flips

def main():
    for p in FILES:
        r = load(p)
        if r is None:
            continue
        d, ag, me, op = r
        n = len(d['steps'])
        tp, peak_t, adv = find_turning_point(d, me, op)
        opp_name = ag[op]
        # elimination?
        elim_t = None
        for t in range(n):
            s = snap(d, t, me, op)
            if s['myShip'] == 0:
                elim_t = t; break
        print('='*100)
        print('%s  vs %s   steps=%d  %s' % (os.path.basename(p), opp_name, n,
              'ELIM@%d'%elim_t if elim_t else 'ship-loss'))
        print('  peak ship-adv @t%d (+%d)   turning point (adv<0) @t%d' % (peak_t, adv[peak_t], tp))
        # snapshot at peak and turning point and a few key turns
        for lbl, t in [('peak', peak_t), ('turn', tp)]:
            if t >= n: continue
            s = snap(d, t, me, op)
            print('  [%s t%3d] planets %d-%d  ships %d-%d  garr %d-%d  flight %d-%d  prod %d-%d' % (
                lbl, t, s['myPl'], s['opPl'], s['myShip'], s['opShip'],
                s['myGarr'], s['opGarr'], s['myFlight'], s['opFlight'], s['myProd'], s['opProd']))
        # window around turning point
        w0 = max(0, tp - 12); w1 = min(n-1, tp + 8)
        print('  --- window t%d..t%d ---' % (w0, w1))
        print('  t   | myPl opPl | myShip opShip adv | myGarr opGarr | myLaunch(n/ships)  opLaunch(n/ships)  flips')
        for t in range(w0, w1+1):
            s = snap(d, t, me, op)
            ma = actions(d, t, me); oa = actions(d, t, op)
            mships = sum(int(x[2]) for x in ma); oships = sum(int(x[2]) for x in oa)
            fl = planet_flips(d, me, op, t-1, t) if t > 0 else []
            flipstr = ' '.join('P%d:%d->%d'%(f[1],f[2],f[3]) for f in fl)
            mark = ' <<<TP' if t == tp else ('  <peak' if t == peak_t else '')
            print('  t%3d| %4d %4d | %6d %6d %+4d | %5d %5d | %d/%-4d           %d/%-4d           %s%s' % (
                t, s['myPl'], s['opPl'], s['myShip'], s['opShip'], adv[t],
                s['myGarr'], s['opGarr'], len(ma), mships, len(oa), oships, flipstr, mark))
        print()

if __name__ == '__main__':
    main()
