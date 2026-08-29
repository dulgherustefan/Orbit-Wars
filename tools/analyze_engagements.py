"""Engagement-level tactic mining from top-10 replays.

Decodes the Kaggle replay format and measures, per top player, the
*decision-level* tactics our bot might be missing — not macro stats.

planet  = [id, owner, x, y, radius, ships, production]   owner -1 = neutral
fleet   = [fleet_id, owner, x, y, angle, source_planet_id, num_ships]
action  = [from_planet_id, angle, num_ships]   (a launch)
"""
from __future__ import annotations
import json, glob, math, statistics as st
from collections import defaultdict

TOP_NAMES = set(json.load(open("data/top10_subs.json")).keys())

def dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)

def analyze():
    per_player = defaultdict(lambda: {
        "launches": 0, "turns_seen": 0, "open_turn": None,
        "retain_frac": [],          # ships kept home / garrison-before
        "send_frac": [],            # ships sent / garrison-before
        "reinforce": 0, "attack_neutral": 0, "attack_enemy": 0,
        "target_prod": [],          # production of targeted planet
        "avail_prod": [],           # mean production of all attackable planets that turn
        "fleet_size": [],           # ships per launch
        "react_latency": [],        # turns between threat-detect and reinforce
        "stack_targets": [],        # # launches aimed at same target within 3 turns
        "games": 0,
    })

    files = sorted(glob.glob("data/replays_top10/*.json"))
    for f in files:
        d = json.load(open(f))
        names = d["info"].get("TeamNames", [])
        steps = d["steps"]
        nag = len(names)
        # which agent indices are top players
        top_idx = [i for i, n in enumerate(names) if n in TOP_NAMES]
        for ai in top_idx:
            name = names[ai]
            P = per_player[name]
            P["games"] += 1
            # track recent targets for stacking
            recent_targets = []  # (turn, target_planet_id)
            for ti, step in enumerate(steps):
                if ai >= len(step):
                    continue
                cell = step[ai]
                obs = cell.get("observation") or {}
                planets = obs.get("planets") or []
                if not planets:
                    continue
                P["turns_seen"] += 1
                # index planets by id
                pby = {int(p[0]): p for p in planets}
                myid = ai  # player index == owner id in 2p/4p
                my_planets = [p for p in planets if int(p[1]) == myid]
                # attackable = enemy or neutral, alive
                attackable = [p for p in planets if int(p[1]) != myid]
                if attackable:
                    P["avail_prod"].append(st.mean(float(p[6]) for p in attackable))

                action = cell.get("action") or []
                if action:
                    if P["open_turn"] is None:
                        P["open_turn"] = ti
                    for launch in action:
                        frm, ang, nships = int(launch[0]), float(launch[1]), float(launch[2])
                        P["launches"] += 1
                        P["fleet_size"].append(nships)
                        src = pby.get(frm)
                        if src is not None:
                            g = float(src[5])
                            if g > 0:
                                P["send_frac"].append(min(1.0, nships / g))
                                P["retain_frac"].append(max(0.0, (g - nships) / g))
                        # classify target by angle->nearest planet in that direction
                        # (we only have angle, not target id; approximate by nearest
                        # planet along the launch ray from the source)
                        if src is not None:
                            sx, sy = float(src[2]), float(src[3])
                            best = None; bestd = 1e9
                            for p in planets:
                                if int(p[0]) == frm:
                                    continue
                                px, py = float(p[2]), float(p[3])
                                # angle from src to p
                                pa = math.atan2(py - sy, px - sx)
                                da = abs((pa - ang + math.pi) % (2 * math.pi) - math.pi)
                                if da < 0.4:  # within ~23 deg of launch heading
                                    dd = dist(sx, sy, px, py)
                                    if dd < bestd:
                                        bestd = dd; best = p
                            if best is not None:
                                owner = int(best[1])
                                if owner == myid:
                                    P["reinforce"] += 1
                                elif owner < 0:
                                    P["attack_neutral"] += 1
                                    P["target_prod"].append(float(best[6]))
                                else:
                                    P["attack_enemy"] += 1
                                    P["target_prod"].append(float(best[6]))
                                recent_targets.append((ti, int(best[0])))
                # stacking: targets hit 2+ times within 3 turns
                recent_targets = [(t, g) for (t, g) in recent_targets if ti - t <= 3]
    return per_player

def fmt(xs, pct=False):
    if not xs:
        return "  --"
    m = st.mean(xs)
    return f"{m*100:5.1f}%" if pct else f"{m:6.1f}"

def main():
    pp = analyze()
    # order by known rank
    order = ["Isaiah", "Jake Will", "Xiangyu Liu", "Hober Malloc", "M&J&M.ver2",
             "Felix M Neumann", "TonyK", "Vadasz&Ascalon", "flg", "dragon warrior"]
    print(f"{'player':<16} {'gms':>3} {'lpt':>5} {'open':>4} {'send%':>6} {'retain%':>7} "
          f"{'reinf%':>6} {'fleet':>6} {'tgtProd':>7} {'avlProd':>7}")
    print("-" * 84)
    for name in order:
        if name not in pp:
            continue
        P = pp[name]
        lpt = P["launches"] / max(P["turns_seen"], 1)
        tot_cls = P["reinforce"] + P["attack_neutral"] + P["attack_enemy"]
        reinf_pct = P["reinforce"] / max(tot_cls, 1)
        print(f"{name:<16} {P['games']:>3} {lpt:>5.2f} {str(P['open_turn']):>4} "
              f"{fmt(P['send_frac'],1):>6} {fmt(P['retain_frac'],1):>7} "
              f"{reinf_pct*100:>5.1f}% {fmt(P['fleet_size']):>6} "
              f"{fmt(P['target_prod']):>7} {fmt(P['avail_prod']):>7}")

if __name__ == "__main__":
    main()
