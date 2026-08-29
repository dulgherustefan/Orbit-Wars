"""Deep 4p analysis of pv2_ap's last-submission replays: how we place, how we lose,
and what the WINNER does differently — expansion, conflict avoidance, prey targeting.
"""
import json, glob, os, statistics as st

DIRS = ["data/pv2ap_4p"]
ME = "Hello San Francisco"

def load(path):
    d = json.load(open(path))
    ag = [a.get("Name") for a in d["info"]["Agents"]]
    if len(ag) < 4:
        return None
    return d, ag

def planets_ships(o, s):
    pl = o.get("planets") or []
    fl = o.get("fleets") or []
    p = sum(1 for x in pl if int(x[1]) == s)
    sh = sum(float(x[5]) for x in pl if int(x[1]) == s) + \
         sum(float(f[6]) for f in fl if int(f[1]) == s)
    return p, sh

def analyze(path):
    r = load(path)
    if r is None:
        return None
    d, ag = r
    me = ag.index(ME)
    steps = d["steps"]; n = len(steps)
    P = len(ag)
    rew = [steps[-1][i]["reward"] for i in range(P)]
    winner = rew.index(1) if 1 in rew else None
    won = (winner == me)
    # elimination turn per player (ships hit 0)
    elim = {s: None for s in range(P)}
    # capture matrix: cap[a][b] = times a captured a planet previously owned by b (b=-1 neutral)
    cap = {s: {**{t: 0 for t in range(P)}, -1: 0} for s in range(P)}
    # early (<=25% game) captures split neutral vs enemy, per player
    early_cut = int(0.25 * n)
    early = {s: {"neu": 0, "enemy": 0} for s in range(P)}
    prev = {int(x[0]): int(x[1]) for x in steps[0][0]["observation"]["planets"]}
    for t in range(1, n):
        o = steps[t][0]["observation"]
        for x in o["planets"]:
            pid = int(x[0]); ow = int(x[1])
            pv = prev.get(pid, -1)
            if ow != pv and ow >= 0:
                cap[ow][pv if pv >= 0 else -1] += 1
                if t <= early_cut:
                    early[ow]["neu" if pv < 0 else "enemy"] += 1
            prev[pid] = ow
        for s in range(P):
            if elim[s] is None:
                _, sh = planets_ships(o, s)
                if sh == 0:
                    elim[s] = t
    # our finish rank by final ships
    finals = [planets_ships(steps[-1][0]["observation"], s)[1] for s in range(P)]
    my_rank = 1 + sum(1 for s in range(P) if finals[s] > finals[me])
    # share trajectory (planets) at fractions
    def share_at(frac, s):
        o = steps[min(n - 1, int(frac * (n - 1)))][0]["observation"]
        ps = [planets_ships(o, k)[0] for k in range(P)]
        tot = sum(ps) or 1
        return ps[s] / tot
    fr = [0.1, 0.25, 0.5, 0.75]
    return dict(name=os.path.basename(path)[-18:], won=won, n=n, me=me, winner=winner,
                my_rank=my_rank, my_elim=elim[me], win_elim=elim.get(winner),
                cap=cap, early=early, finals=finals, P=P,
                my_share=[round(share_at(f, me), 2) for f in fr],
                win_share=[round(share_at(f, winner), 2) for f in fr] if winner is not None else None)

rows = []
for D in DIRS:
    for p in sorted(glob.glob(D + "/episode-*.json")):
        a = analyze(p)
        if a:
            rows.append(a)

wins = [r for r in rows if r["won"]]
loss = [r for r in rows if not r["won"]]
print("=== pv2_ap 4p: %d games, %dW-%dL (%.0f%%) ===" % (
    len(rows), len(wins), len(loss), 100*len(wins)/max(len(rows), 1)))
print()
print("per-game: result rank myElim winElim  myShare(10/25/50/75%)  winShare")
for r in rows:
    print("  %-18s %-4s rank%d myElim=%-4s winElim=%-4s  me%s  win%s" % (
        r["name"], "WIN" if r["won"] else "loss", r["my_rank"],
        r["my_elim"], r["win_elim"], r["my_share"], r["win_share"]))

# our rank distribution in losses
print()
ranks = [r["my_rank"] for r in loss]
print("LOSS finish ranks: ", {k: ranks.count(k) for k in (1,2,3,4)})
elim_rate = sum(1 for r in loss if r["my_elim"] is not None) / max(len(loss), 1)
print("LOSS elimination rate: %.0f%%" % (100*elim_rate))

# aggregate capture behavior: ME vs WINNER (neutral vs enemy captures)
def cap_profile(rows, who):
    neu, enemy = [], []
    for r in rows:
        s = r[who]
        if s is None:
            continue
        c = r["cap"][s]
        neu.append(c[-1])
        enemy.append(sum(v for k, v in c.items() if k >= 0))
    return (round(st.mean(neu), 1) if neu else 0, round(st.mean(enemy), 1) if enemy else 0)

print()
mn, me_ = cap_profile(rows, "me")
wn, we_ = cap_profile([r for r in rows if not r["won"]], "winner")
print("CAPTURE PROFILE (avg per game):")
print("  US (all games):        neutral=%.1f  enemy=%.1f  (enemy/total=%.0f%%)" % (
    mn, me_, 100*me_/max(mn+me_,1)))
print("  WINNERS (our losses):  neutral=%.1f  enemy=%.1f  (enemy/total=%.0f%%)" % (
    wn, we_, 100*we_/max(wn+we_,1)))

# EARLY (<=25%) capture behavior: us vs winner — the decisive 4p question
def early_prof(rows, who):
    neu, en = [], []
    for r in rows:
        s = r[who]
        if s is None:
            continue
        neu.append(r["early"][s]["neu"]); en.append(r["early"][s]["enemy"])
    return (round(st.mean(neu), 1) if neu else 0, round(st.mean(en), 1) if en else 0)

print()
print("EARLY-GAME (first 25%) captures — the decisive 4p signal:")
en_me = early_prof(rows, "me"); en_win = early_prof([r for r in rows if not r["won"]], "winner")
print("  US:       neutral=%.1f  enemy=%.1f" % en_me)
print("  WINNERS:  neutral=%.1f  enemy=%.1f" % en_win)
# us in our LOSSES specifically
en_meloss = early_prof([r for r in rows if not r["won"]], "me")
print("  US-in-losses: neutral=%.1f  enemy=%.1f" % en_meloss)
