"""For each 1v1 loss: WHICH planets each side captures — production, timing, distance
from own home. Goal: find what winners grab that we don't (target-selection quality).
"""
import json, glob, os, math, statistics as st

D = "data/pv2ap_1v1b"
ME = "Hello San Francisco"

def home_xy(planets, seat):
    for p in planets:
        if int(p[1]) == seat:
            return p[2], p[3]
    return None

def analyze(path):
    d = json.load(open(path))
    agents = [a.get("Name") for a in d["info"]["Agents"]]
    if len(agents) != 2:
        return None
    me = agents.index(ME); op = 1 - me
    steps = d["steps"]
    n = len(steps)
    p0 = steps[0][0]["observation"]["planets"]
    # static planet geometry by id
    geo = {int(p[0]): (p[2], p[3], float(p[6])) for p in p0}  # id -> (x,y,prod)
    hx_me, hy_me = home_xy(p0, me)
    hx_op, hy_op = home_xy(p0, op)
    def dist(pid, hx, hy):
        x, y, _ = geo[pid]; return math.hypot(x - hx, y - hy)
    # track owner of each planet over time; record first-capture by each side
    owner_prev = {int(p[0]): int(p[1]) for p in p0}
    caps = {me: [], op: []}   # (pid, step, prod)
    for t in range(1, n):
        pl = steps[t][0]["observation"]["planets"]
        for p in pl:
            pid = int(p[0]); ow = int(p[1])
            if pid not in geo:
                geo[pid] = (p[2], p[3], float(p[6]))
            if ow != owner_prev.get(pid, -1) and ow in (me, op):
                caps[ow].append((pid, t, geo[pid][2]))
            owner_prev[pid] = ow
    # neutral-only first-captures in first 60 turns (the expansion race)
    def summ(side, hx, hy, hostx, hosty):
        early = [c for c in caps[side] if c[1] <= 60]
        prods = [c[2] for c in caps[side]]
        # closer-to-me vs closer-to-enemy split for our captures
        toward_enemy = sum(1 for c in caps[side]
                           if dist(c[0], hostx, hosty) < dist(c[0], hx, hy))
        return dict(total=len(caps[side]), early=len(early),
                    earlyProd=round(sum(c[2] for c in early), 1),
                    medProd=round(st.median(prods), 2) if prods else 0,
                    towardEnemy=toward_enemy)
    return dict(name=os.path.basename(path)[-18:], opp=agents[op][:20], n=n,
                me=summ(me, hx_me, hy_me, hx_op, hy_op),
                op=summ(op, hx_op, hy_op, hx_me, hy_me))

rows = []
for p in sorted(glob.glob(D + "/episode-*.json")):
    r = analyze(p)
    if r is None:
        continue
    # only 1v1 losses (we'll just print all; the dir is losses)
    rows.append(r)

print("=== captures per 1v1 loss: ME vs OPP ===")
print("opp                  | n  | ME tot/early eProd medP towardEn | OP tot/early eProd medP towardEn")
for r in rows:
    m, o = r["me"], r["op"]
    print("%-20s |%4d| %3d/%-3d %5.1f %4.2f %3d        | %3d/%-3d %5.1f %4.2f %3d" % (
        r["opp"], r["n"], m["total"], m["early"], m["earlyProd"], m["medProd"], m["towardEnemy"],
        o["total"], o["early"], o["earlyProd"], o["medProd"], o["towardEnemy"]))

print()
def avg(side, k): return round(st.mean([r[side][k] for r in rows]), 1)
print("AVG  ME: total=%.1f early(<=t60)=%.1f earlyProd=%.1f medProd=%.2f towardEnemy=%.1f" % (
    avg("me","total"), avg("me","early"), avg("me","earlyProd"), avg("me","medProd"), avg("me","towardEnemy")))
print("AVG  OP: total=%.1f early(<=t60)=%.1f earlyProd=%.1f medProd=%.2f towardEnemy=%.1f" % (
    avg("op","total"), avg("op","early"), avg("op","earlyProd"), avg("op","medProd"), avg("op","towardEnemy")))
