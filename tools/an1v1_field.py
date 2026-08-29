"""Classify ALL 1v1 opponents from a submission's replays as disciplined vs aggressive
(by launch tempo + median fleet), and cross with our win/loss. Tells us whether the
lead-gated-hold variant (gains vs disciplined, loses vs aggressive) is a net ladder win.
"""
import json, glob, os, statistics as st

D = "data/pv2ap_field"
ME = "Hello San Francisco"

def analyze(path):
    d = json.load(open(path))
    agents = [a.get("Name") for a in d["info"]["Agents"]]
    if len(agents) != 2:
        return None
    me = agents.index(ME); op = 1 - me
    steps = d["steps"]; n = len(steps)
    seen = set(); opl = []
    for t in range(n):
        fl = steps[t][0]["observation"].get("fleets") or []
        for f in fl:
            fid = f[0]
            if fid in seen:
                continue
            seen.add(fid)
            if int(f[1]) == op:
                opl.append(int(f[3]))
    rew = steps[-1][me]["reward"]
    won = rew is not None and rew == 1
    lpt = len(opl) / max(n, 1)
    medf = st.median(opl) if opl else 0
    return dict(opp=agents[op][:26], n=n, won=won, lpt=round(lpt, 2),
                medf=round(medf, 0), launches=len(opl))

rows = [r for r in (analyze(p) for p in sorted(glob.glob(D + "/episode-*.json"))) if r]
# aggression class: high tempo (lpt) = aggressive (punishes consolidation).
# threshold calibrated so swarm-like spammers (lpt>~2.5) are 'aggressive'.
THRESH = 2.5
for r in rows:
    r["aggr"] = r["lpt"] >= THRESH

print("=== 1v1 opponents in last submission (n=%d) ===" % len(rows))
print("opp                        | result | lpt  medFleet | class")
for r in sorted(rows, key=lambda x: -x["lpt"]):
    print("%-26s | %-6s | %4.2f  %5.0f   | %s" % (
        r["opp"], "WIN" if r["won"] else "loss", r["lpt"], r["medf"],
        "AGGRESSIVE" if r["aggr"] else "disciplined"))

agg = [r for r in rows if r["aggr"]]
dis = [r for r in rows if not r["aggr"]]
def wr(g): return (100 * sum(1 for r in g if r["won"]) // len(g)) if g else 0
print()
print("FIELD SPLIT (tempo threshold lpt>=%.1f):" % THRESH)
print("  disciplined: %d/%d (%.0f%%)  our winrate vs them = %d%%" % (
    len(dis), len(rows), 100*len(dis)/len(rows), wr(dis)))
print("  aggressive : %d/%d (%.0f%%)  our winrate vs them = %d%%" % (
    len(agg), len(rows), 100*len(agg)/len(rows), wr(agg)))
