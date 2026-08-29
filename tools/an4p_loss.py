"""Trace each 4p LOSS: who eliminates us, were we ahead/even before collapse, did we
have ships banked (mis-positioned) when we fell? Distinguishes 'focus-fired while
passive' (fixable by defense) from 'over-extended' (tested-dead)."""
import json, glob, os

D = "data/pv2ap_4p"
ME = "Hello San Francisco"

def ps(o, s):
    pl = o.get("planets") or []; fl = o.get("fleets") or []
    p = sum(1 for x in pl if int(x[1]) == s)
    sh = sum(float(x[5]) for x in pl if int(x[1]) == s) + sum(float(f[6]) for f in fl if int(f[1]) == s)
    onpl = sum(float(x[5]) for x in pl if int(x[1]) == s)
    return p, sh, onpl

for path in sorted(glob.glob(D + "/episode-*.json")):
    d = json.load(open(path)); ag = [a.get("Name") for a in d["info"]["Agents"]]
    if len(ag) < 4:
        continue
    me = ag.index(ME); steps = d["steps"]; n = len(steps); P = len(ag)
    rew = [steps[-1][i]["reward"] for i in range(P)]
    if rew[me] == 1:
        continue  # only losses
    # find our elimination turn
    elim_t = None
    for t in range(n):
        if ps(steps[t][0]["observation"], me)[1] == 0:
            elim_t = t; break
    if elim_t is None:
        continue
    # who captured our planets (eliminator) over the whole game
    taker = {s: 0 for s in range(P)}
    prev = {int(x[0]): int(x[1]) for x in steps[0][0]["observation"]["planets"]}
    for t in range(1, elim_t + 1):
        for x in steps[t][0]["observation"]["planets"]:
            pid = int(x[0]); ow = int(x[1]); pv = prev.get(pid, -1)
            if ow != pv and pv == me and ow >= 0:
                taker[ow] += 1
            prev[pid] = ow
    eliminator = max(range(P), key=lambda s: taker[s]) if max(taker.values()) > 0 else None
    # our peak share + state shortly before collapse
    peak = 0.0; peak_t = 0
    for t in range(n):
        o = steps[t][0]["observation"]
        tot = sum(ps(o, k)[0] for k in range(P)) or 1
        sh = ps(o, me)[0] / tot
        if sh > peak:
            peak, peak_t = sh, t
    # state at 60% of the way to elimination (mid-collapse)
    midt = int(elim_t * 0.7)
    mp, msh, monpl = ps(steps[midt][0]["observation"], me)
    # did the eliminator attack us, or did WE attack them first? early captures each way
    we_hit_elim = 0; elim_hit_us = 0
    prev = {int(x[0]): int(x[1]) for x in steps[0][0]["observation"]["planets"]}
    for t in range(1, elim_t + 1):
        for x in steps[t][0]["observation"]["planets"]:
            pid = int(x[0]); ow = int(x[1]); pv = prev.get(pid, -1)
            if ow != pv and ow >= 0:
                if eliminator is not None and ow == me and pv == eliminator:
                    we_hit_elim += 1
                if eliminator is not None and ow == eliminator and pv == me:
                    elim_hit_us += 1
            prev[pid] = ow
    print("%s  elim@%d/%d  peak=%.0f%%@t%d" % (os.path.basename(path)[-16:], elim_t, n, 100*peak, peak_t))
    print("    eliminated mostly by seat %s (%s)  | we->them captures=%d  them->us=%d" % (
        eliminator, ag[eliminator][:18] if eliminator is not None else "?", we_hit_elim, elim_hit_us))
    print("    at t%d (70%% to death): planets=%d ships=%.0f (onPlanet=%.0f, inFlight=%.0f)" % (
        midt, mp, msh, monpl, msh - monpl))
