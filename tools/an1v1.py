import json, os, glob, sys

D = "data/pv2ap_1v1b"
ME = "Hello San Francisco"

def analyze(path):
    d = json.load(open(path))
    agents = [a.get("Name") for a in d["info"]["Agents"]]
    if len(agents) != 2:
        return None
    me = agents.index(ME)
    op = 1 - me
    steps = d["steps"]
    n = len(steps)
    # owner ids: planet owner is the SEAT index (0/1). Confirm via observation 'player'.
    def snap(t):
        o = steps[t][0]["observation"]
        pl = o["planets"]
        # ships on planets per owner
        mp = [p for p in pl if int(p[1]) == me]
        opp = [p for p in pl if int(p[1]) == op]
        # add fleets in flight per owner
        fl = o.get("fleets") or []
        mf = sum(int(f[3]) for f in fl if int(f[1]) == me) if fl and len(fl[0]) > 3 else 0
        of = sum(int(f[3]) for f in fl if int(f[1]) == op) if fl and len(fl[0]) > 3 else 0
        ms = sum(int(p[5]) for p in mp) + mf
        os_ = sum(int(p[5]) for p in opp) + of
        return len(mp), ms, len(opp), os_
    # final result
    rew = d.get("rewards")
    # elimination detection: our ships hit 0 before last step
    elim_t = None
    for t in range(n):
        _, ms, _, _ = snap(t)
        if ms == 0:
            elim_t = t
            break
    # launches: count fleet appearances by counting new fleet ids over time per owner
    seen = set()
    launches = {me: [], op: []}
    for t in range(n):
        o = steps[t][0]["observation"]
        fl = o.get("fleets") or []
        for f in fl:
            fid = f[0]
            if fid in seen:
                continue
            seen.add(fid)
            owner = int(f[1]); size = int(f[3])
            if owner in launches:
                launches[owner].append(size)
    # snapshots at fractions
    fr = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99]
    rows = []
    for f in fr:
        t = min(n - 1, int(f * (n - 1)))
        rows.append((t,) + snap(t))
    return dict(name=os.path.basename(path), n=n, opp=agents[op], elim_t=elim_t,
                rows=rows, my_launches=launches[me], op_launches=launches[op])

files = sorted(glob.glob(D + "/episode-*.json"))
losses = []
for p in files:
    r = analyze(p)
    if r is None:
        continue
    # only keep where final shows we lost (fewer ships at end)
    last = r["rows"][-1]
    _, mp, ms, op_, os_ = last
    if ms <= os_:
        losses.append(r)

print("=== pv2_ap 1v1 LOSSES (n=%d) ===" % len(losses))
import statistics as st
def med(x): return round(st.median(x), 1) if x else 0
elim = sum(1 for r in losses if r["elim_t"] is not None)
print("elimination losses: %d/%d" % (elim, len(losses)))
print()
print("PLANET & SHIP trajectory (avg across losses), as game fraction:")
print("frac  | myPl opPl | myShip opShip | planetGap shipGap")
fr_labels = ["t0", "10%", "20%", "30%", "50%", "70%", "90%", "end"]
for i, lab in enumerate(fr_labels):
    mp = st.mean([r["rows"][i][1] for r in losses])
    op = st.mean([r["rows"][i][3] for r in losses])
    ms = st.mean([r["rows"][i][2] for r in losses])
    os_ = st.mean([r["rows"][i][4] for r in losses])
    print("%-5s | %4.1f %4.1f | %6.0f %6.0f | %+6.1f %+7.0f" % (lab, mp, op, ms, os_, mp-op, ms-os_))
print()
allmy = [s for r in losses for s in r["my_launches"]]
allop = [s for r in losses for s in r["op_launches"]]
print("launches/game: me=%.0f opp=%.0f | median fleet: me=%.0f opp=%.0f | mean fleet: me=%.0f opp=%.0f" % (
    len(allmy)/len(losses), len(allop)/len(losses), med(allmy), med(allop),
    st.mean(allmy) if allmy else 0, st.mean(allop) if allop else 0))
print()
for r in losses:
    last = r["rows"][-1]
    print("  %s vs %-28s end=%d elim@%s  finalPl %d-%d ships %d-%d  myLaunch=%d(med%d) opLaunch=%d(med%d)" % (
        r["name"][-20:], r["opp"][:28], r["n"], r["elim_t"], last[1], last[3], last[2], last[4],
        len(r["my_launches"]), med(r["my_launches"]), len(r["op_launches"]), med(r["op_launches"])))
