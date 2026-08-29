#!/usr/bin/env python3
"""1v1 winner behavioral fingerprint.

Planet = [id, owner(-1 neutral), x, y, radius, ships, production]
Fleet  = [id, owner, x, y, angle, from_id, ships]   (ships = idx 6)

For each 2-agent game we extract the WINNER (reward==1) seat and measure:
  - launches/turn, fleet-size distribution
  - planet-count expansion deciles
  - production of captured planets
  - neutral-vs-enemy capture ratio over time
  - garrison depth on freshly captured planets (~3 turns post-capture)
  - reinforcement-when-threatened
  - endgame behavior
Usage:
  python3 tools/fp_1v1.py <replaydir> [--name "Hello San Francisco"] [--side winner|me]
"""
import json, glob, os, sys, statistics as st
from collections import defaultdict

PL_OWNER, PL_X, PL_Y, PL_R, PL_SHIPS, PL_PROD = 1, 2, 3, 4, 5, 6
FL_ID, FL_OWNER, FL_X, FL_Y, FL_FROM, FL_SHIPS = 0, 1, 2, 3, 5, 6


def load(p):
    d = json.load(open(p))
    info = d.get("info")
    if not info or len(info.get("Agents", [])) != 2:
        return None
    return d


def obs_at(d, t):
    return d["steps"][t][0]["observation"]


def pick_side(d, mode, name):
    rew = d.get("rewards") or [0, 0]
    names = [a.get("Name") for a in d["info"]["Agents"]]
    if mode == "me":
        if name in names:
            seat = names.index(name)
            return seat, 1 - seat, (rew[seat] == 1)
        return None
    # winner
    if rew[0] == 1:
        return 0, 1, True
    if rew[1] == 1:
        return 1, 0, True
    return None  # draw / no winner


def planets_owned(o, seat):
    return [p for p in o["planets"] if int(p[PL_OWNER]) == seat]


def ships_total(o, seat):
    s = sum(int(p[PL_SHIPS]) for p in o["planets"] if int(p[PL_OWNER]) == seat)
    fl = o.get("fleets") or []
    s += sum(int(f[FL_SHIPS]) for f in fl if int(f[FL_OWNER]) == seat)
    return s


def analyze_game(d, mode, name):
    pick = pick_side(d, mode, name)
    if pick is None:
        return None
    me, op, won = pick
    steps = d["steps"]
    n = len(steps)

    # --- launches: new fleet ids per owner, record (turn, size, from_planet) ---
    seen = set()
    my_launch_sizes = []
    op_launch_sizes = []
    my_launch_turns = []
    for t in range(n):
        o = obs_at(d, t)
        for f in (o.get("fleets") or []):
            fid = (t > 0, f[FL_ID])  # fleet ids reused? use id; dedupe across whole game
            fid = f[FL_ID]
            if fid in seen:
                continue
            # a fleet id could be reused after it lands; guard by also tracking first-seen turn
            seen.add(fid)
            owner = int(f[FL_OWNER]); sz = int(f[FL_SHIPS])
            if owner == me:
                my_launch_sizes.append(sz); my_launch_turns.append(t)
            elif owner == op:
                op_launch_sizes.append(sz)

    # --- planet ownership tracking for capture analysis ---
    prev_owner = {}
    cap_events = []   # (turn, planet_id, prev_owner, prod, was_neutral)
    o0 = obs_at(d, 0)
    for p in o0["planets"]:
        prev_owner[int(p[0])] = int(p[PL_OWNER])
    for t in range(1, n):
        o = obs_at(d, t)
        for p in o["planets"]:
            pid = int(p[0]); ow = int(p[PL_OWNER])
            po = prev_owner.get(pid, -1)
            if ow == me and po != me:
                cap_events.append((t, pid, po, int(p[PL_PROD]), po == -1))
            prev_owner[pid] = ow

    n_cap = len(cap_events)
    cap_neutral = sum(1 for c in cap_events if c[4])
    cap_enemy = n_cap - cap_neutral
    cap_prods = [c[3] for c in cap_events]

    # capture timing: neutral vs enemy in first vs second half
    half = n // 2
    early_neutral = sum(1 for c in cap_events if c[4] and c[0] <= half)
    early_enemy = sum(1 for c in cap_events if (not c[4]) and c[0] <= half)
    late_neutral = sum(1 for c in cap_events if c[4] and c[0] > half)
    late_enemy = sum(1 for c in cap_events if (not c[4]) and c[0] > half)

    # --- garrison depth: ships on a freshly-captured planet ~3 turns after capture ---
    garr = []
    for (t, pid, po, prod, wasn) in cap_events:
        tt = t + 3
        if tt >= n:
            continue
        o = obs_at(d, tt)
        for p in o["planets"]:
            if int(p[0]) == pid and int(p[PL_OWNER]) == me:
                garr.append(int(p[PL_SHIPS]))
                break

    # --- planet expansion deciles (planet count owned by `me`) ---
    decile_planets = []
    decile_ships = []
    decile_prod = []
    for k in range(11):
        t = min(n - 1, int(k / 10 * (n - 1)))
        o = obs_at(d, t)
        own = planets_owned(o, me)
        decile_planets.append(len(own))
        decile_ships.append(ships_total(o, me))
        decile_prod.append(sum(int(p[PL_PROD]) for p in own))

    # --- peak planet count & drop to end (cascade detection) ---
    series = []
    for t in range(n):
        o = obs_at(d, t)
        series.append(len(planets_owned(o, me)))
    peak = max(series) if series else 0
    peak_t = series.index(peak) if series else 0
    end_pl = series[-1] if series else 0
    drop_frac = (peak - end_pl) / peak if peak else 0

    # --- elimination of opponent: opp ships hit 0 ---
    op_elim_t = None
    me_elim_t = None
    for t in range(n):
        o = obs_at(d, t)
        if ships_total(o, op) == 0 and op_elim_t is None:
            op_elim_t = t
        if ships_total(o, me) == 0 and me_elim_t is None:
            me_elim_t = t

    # --- launch tempo over game thirds (launches per turn) ---
    thirds = [0, 0, 0]
    third_len = max(1, n // 3)
    for tt in my_launch_turns:
        idx = min(2, tt // third_len)
        thirds[idx] += 1
    tempo_thirds = [thirds[i] / third_len for i in range(3)]

    # --- reinforce-when-threatened proxy: launches whose target planet is one we own
    #     AND under enemy fleet pressure. Approx via fraction of launches landing on own planets.
    #     (we don't decode targets; use defensive proxy = launches in turns when we are losing planets)
    return dict(
        won=won, n=n, opp=d["info"]["Agents"][op].get("Name"),
        my_launch_sizes=my_launch_sizes, op_launch_sizes=op_launch_sizes,
        lpt=len(my_launch_sizes) / n, op_lpt=len(op_launch_sizes) / n,
        n_cap=n_cap, cap_neutral=cap_neutral, cap_enemy=cap_enemy, cap_prods=cap_prods,
        early_neutral=early_neutral, early_enemy=early_enemy,
        late_neutral=late_neutral, late_enemy=late_enemy,
        garr=garr,
        decile_planets=decile_planets, decile_ships=decile_ships, decile_prod=decile_prod,
        peak=peak, peak_t_frac=peak_t / n if n else 0, end_pl=end_pl, drop_frac=drop_frac,
        op_elim_t=op_elim_t, me_elim_t=me_elim_t,
        tempo_thirds=tempo_thirds,
    )


def med(x):
    return st.median(x) if x else 0


def mean(x):
    return st.mean(x) if x else 0


def pctile(x, q):
    if not x:
        return 0
    xs = sorted(x)
    i = min(len(xs) - 1, int(q * len(xs)))
    return xs[i]


def main():
    d_dir = sys.argv[1] if len(sys.argv) > 1 else "data/replays_top20_fresh"
    name = "Hello San Francisco"
    mode = "winner"
    if "--name" in sys.argv:
        name = sys.argv[sys.argv.index("--name") + 1]
    if "--side" in sys.argv:
        mode = sys.argv[sys.argv.index("--side") + 1]

    files = sorted(glob.glob(os.path.join(d_dir, "*.json")))
    games = []
    for p in files:
        d = load(p)
        if d is None:
            continue
        r = analyze_game(d, mode, name)
        if r is None:
            continue
        games.append(r)

    print("=== FINGERPRINT  dir=%s  side=%s  games=%d ===" % (d_dir, mode, len(games)))
    if not games:
        return
    wins = [g for g in games if g["won"]]
    losses = [g for g in games if not g["won"]]
    print("won=%d lost=%d  (avg game length=%.0f turns)" % (
        len(wins), len(losses), mean([g["n"] for g in games])))

    G = wins if (mode == "winner" or wins) else games
    if mode == "me":
        # show losses fingerprint primarily for our bot if any
        print("\n[showing LOSSES fingerprint]" if losses else "\n[showing WINS]")
        G = losses if losses else wins

    # launches
    all_my = [s for g in G for s in g["my_launch_sizes"]]
    all_op = [s for g in G for s in g["op_launch_sizes"]]
    print("\n-- LAUNCH TEMPO --")
    print("launches/turn: subject=%.2f  opponent=%.2f" % (
        mean([g["lpt"] for g in G]), mean([g["op_lpt"] for g in G])))
    tt = [g["tempo_thirds"] for g in G]
    print("launches/turn by game-third: early=%.2f mid=%.2f late=%.2f" % (
        mean([x[0] for x in tt]), mean([x[1] for x in tt]), mean([x[2] for x in tt])))
    print("-- FLEET SIZE (per launch) --")
    print("subject: median=%.0f mean=%.1f p25=%.0f p75=%.0f p90=%.0f max=%.0f" % (
        med(all_my), mean(all_my), pctile(all_my, .25), pctile(all_my, .75),
        pctile(all_my, .90), max(all_my) if all_my else 0))
    # fleet size buckets
    buckets = defaultdict(int)
    for s in all_my:
        if s <= 5: buckets["1-5"] += 1
        elif s <= 15: buckets["6-15"] += 1
        elif s <= 30: buckets["16-30"] += 1
        elif s <= 60: buckets["31-60"] += 1
        else: buckets["60+"] += 1
    tot = sum(buckets.values()) or 1
    print("  size buckets: " + "  ".join("%s=%.0f%%" % (k, 100 * buckets[k] / tot)
                                          for k in ["1-5", "6-15", "16-30", "31-60", "60+"]))

    print("\n-- PLANET EXPANSION (deciles 0..100%% of game) --")
    print("  decile:    " + " ".join("%4d" % (k * 10) for k in range(11)))
    pl = [mean([g["decile_planets"][k] for g in G]) for k in range(11)]
    sh = [mean([g["decile_ships"][k] for g in G]) for k in range(11)]
    pr = [mean([g["decile_prod"][k] for g in G]) for k in range(11)]
    print("  planets:   " + " ".join("%4.1f" % x for x in pl))
    print("  ships:     " + " ".join("%4.0f" % x for x in sh))
    print("  prod(own): " + " ".join("%4.1f" % x for x in pr))
    print("  peak planets=%.1f  peak@%.0f%% of game  end=%.1f  DROP from peak=%.0f%%" % (
        mean([g["peak"] for g in G]), 100 * mean([g["peak_t_frac"] for g in G]),
        mean([g["end_pl"] for g in G]), 100 * mean([g["drop_frac"] for g in G])))

    print("\n-- CAPTURE BEHAVIOR --")
    print("captures/game: total=%.1f  neutral=%.1f  enemy=%.1f  enemy-cap-ratio=%.0f%%" % (
        mean([g["n_cap"] for g in G]), mean([g["cap_neutral"] for g in G]),
        mean([g["cap_enemy"] for g in G]),
        100 * mean([g["cap_enemy"] for g in G]) / max(1e-9, mean([g["n_cap"] for g in G]))))
    print("captured-planet production: median=%.1f mean=%.1f p75=%.1f" % (
        med([p for g in G for p in g["cap_prods"]]),
        mean([p for g in G for p in g["cap_prods"]]),
        pctile([p for g in G for p in g["cap_prods"]], .75)))
    print("capture timing (avg/game): EARLY neutral=%.1f enemy=%.1f | LATE neutral=%.1f enemy=%.1f" % (
        mean([g["early_neutral"] for g in G]), mean([g["early_enemy"] for g in G]),
        mean([g["late_neutral"] for g in G]), mean([g["late_enemy"] for g in G])))

    print("\n-- GARRISON (ships on planet 3 turns after capture) --")
    allg = [x for g in G for x in g["garr"]]
    print("garrison depth: median=%.1f mean=%.1f p25=%.0f p75=%.0f  (frac left thin <=2 ships=%.0f%%)" % (
        med(allg), mean(allg), pctile(allg, .25), pctile(allg, .75),
        100 * sum(1 for x in allg if x <= 2) / max(1, len(allg))))

    print("\n-- ENDGAME / ELIMINATION --")
    elim_op = [g for g in G if g["op_elim_t"] is not None]
    print("games where SUBJECT eliminated opponent: %d/%d (%.0f%%)" % (
        len(elim_op), len(G), 100 * len(elim_op) / max(1, len(G))))
    print("  avg elimination turn (frac of game): %.0f%%" % (
        100 * mean([g["op_elim_t"] / g["n"] for g in elim_op]) if elim_op else 0))
    survived = [g for g in G if g["n"] >= 500]
    print("games reaching turn 500 (no elimination): %d/%d" % (len(survived), len(G)))


if __name__ == "__main__":
    main()
