"""Replay-mine: quantify mechanical behaviors of strong/winning bots vs losers.
Focus: (i) launch TIMING vs orbital position of target, (ii) garrison/peak holding,
(iii) target selection. Schema: planets=[id,owner,x,y,angle,ships,prod];
fleets=[id,owner,x,y,heading,ships,src_id]; action=[[ships,launch_angle,src_id]].
"""
import json, glob, math, sys
from collections import defaultdict

CENTER = 50.0  # board 100x100, sun at center (BOARD_SIZE/2)

def load(fp):
    try:
        return json.load(open(fp))
    except Exception:
        return None

def planet_dict(planets):
    return {p[0]: p for p in planets}

def dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)

def radius_of(x, y):
    return math.hypot(x - CENTER, y - CENTER)

def analyze_set(files, label):
    # Per-seat aggregate stats, separated by winner/loser
    stats = {
        'win': defaultdict(float),
        'lose': defaultdict(float),
    }
    counts = {'win': 0, 'lose': 0}
    # launch-timing: for each launch, was the target near its closest approach to source?
    timing = {'win': [], 'lose': []}
    # garrison: ships on owned planets / (ships + reserve). measure peak-hold = ships retained on planets
    # target selection: target prod, target was-neutral vs enemy, target size
    tgt = {'win': defaultdict(list), 'lose': defaultdict(list)}

    for fp in files:
        d = load(fp)
        if not d:
            continue
        steps = d['steps']
        nseat = len(steps[0])
        rew = d.get('rewards') or [steps[-1][i].get('reward', 0) for i in range(nseat)]
        rew = [r if r is not None else 0 for r in rew]
        best = max(rew)
        for seat in range(nseat):
            grp = 'win' if rew[seat] == best else 'lose'
            counts[grp] += 1
            # walk steps
            launches = 0
            launch_steps = 0
            ships_launched = 0.0
            n_steps_with_obs = 0
            garr_sum = 0.0  # ships sitting on owned planets
            owned_planet_sum = 0.0
            for t in range(len(steps)):
                o = steps[t][seat].get('observation') or {}
                pls = o.get('planets')
                if not pls:
                    continue
                n_steps_with_obs += 1
                pd = planet_dict(pls)
                # garrison: sum ships on owned planets
                my = [p for p in pls if p[1] == seat]
                garr_sum += sum(p[5] for p in my)
                owned_planet_sum += len(my)
                # action this step
                act = steps[t][seat].get('action')
                if act:
                    for a in act:
                        if not a or len(a) < 3:
                            continue
                        ships, ang, src = a[0], a[1], a[2]
                        launches += 1
                        ships_launched += ships
                        src_p = pd.get(src)
                        if src_p is None:
                            continue
                        sx, sy = src_p[2], src_p[3]
                        # find which target this heading points at: the planet whose
                        # direction from src best matches ang, among non-owned planets
                        best_tp = None
                        best_err = 1e9
                        for p in pls:
                            if p[0] == src:
                                continue
                            d_ang = math.atan2(p[3] - sy, p[2] - sx)
                            err = abs(math.atan2(math.sin(d_ang - ang), math.cos(d_ang - ang)))
                            if err < best_err:
                                best_err = err
                                best_tp = p
                        if best_tp is None:
                            continue
                        # orbital timing: target's current radius-distance to source vs
                        # its MIN possible distance over an orbit (closest approach).
                        # If target & source share a center, closest approach = |R_t - R_s|.
                        R_t = radius_of(best_tp[2], best_tp[3])
                        R_s = radius_of(sx, sy)
                        cur_d = dist(sx, sy, best_tp[2], best_tp[3])
                        min_d = abs(R_t - R_s)
                        max_d = R_t + R_s
                        # closeness fraction: 0 = at closest approach, 1 = at farthest
                        denom = (max_d - min_d)
                        frac = (cur_d - min_d) / denom if denom > 1e-6 else 0.0
                        timing[grp].append(frac)
                        # target selection
                        tgt[grp]['prod'].append(best_tp[6])
                        tgt[grp]['ships'].append(best_tp[5])
                        tgt[grp]['is_neutral'].append(1.0 if best_tp[1] == -1 else 0.0)
                        tgt[grp]['is_enemy'].append(1.0 if best_tp[1] not in (-1, seat) else 0.0)
                        tgt[grp]['send_ships'].append(ships)
                        tgt[grp]['overkill'].append(ships - best_tp[5] if best_tp[1] != seat else 0.0)
                        tgt[grp]['R_t'].append(R_t)
                if act:
                    launch_steps += 1
            if n_steps_with_obs == 0:
                continue
            stats[grp]['launches_per_game'] += launches
            stats[grp]['launch_step_frac'] += launch_steps / n_steps_with_obs
            stats[grp]['ships_launched_per_game'] += ships_launched
            stats[grp]['avg_garrison'] += garr_sum / n_steps_with_obs
            stats[grp]['avg_owned_planets'] += owned_planet_sum / n_steps_with_obs

    print(f"\n===== {label} =====")
    for grp in ('win', 'lose'):
        c = counts[grp]
        if c == 0:
            continue
        print(f"\n  [{grp}] seats={c}")
        for k, v in stats[grp].items():
            print(f"    {k:28s} {v/c:10.3f}")
        if timing[grp]:
            tl = timing[grp]
            tl_sorted = sorted(tl)
            print(f"    launch_target_closeness_frac mean={sum(tl)/len(tl):.3f} "
                  f"median={tl_sorted[len(tl)//2]:.3f} (0=closest approach,1=farthest) n={len(tl)}")
            # fraction of launches fired when target in nearest quartile of its orbit
            near = sum(1 for x in tl if x < 0.25) / len(tl)
            far = sum(1 for x in tl if x > 0.75) / len(tl)
            print(f"    launches_in_nearest_quartile={near:.3f}  in_farthest_quartile={far:.3f}")
        for k in ('prod', 'send_ships', 'overkill', 'is_neutral', 'is_enemy', 'R_t'):
            lst = tgt[grp].get(k)
            if lst:
                print(f"    tgt_{k:14s} mean={sum(lst)/len(lst):8.3f}")

if __name__ == '__main__':
    strong = sorted(glob.glob('data/replays_strong/*.json'))
    top10 = sorted(glob.glob('data/replays_top10_fresh/*.json'))
    # split strong by seat-count
    s2 = [f for f in strong if len(load(f)['steps'][0]) == 2]
    s4 = [f for f in strong if len(load(f)['steps'][0]) == 4]
    analyze_set(top10, "TOP10_FRESH (all)")
    analyze_set(s2, "STRONG 1v1")
    analyze_set(s4, "STRONG 4p")
