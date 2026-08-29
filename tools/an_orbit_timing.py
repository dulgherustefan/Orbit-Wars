"""Proper orbital-timing replay analysis.

KEY FACT (verified): observation `planets`/`initial_planets` store FROZEN initial
x,y. The engine ACTUALLY orbits planets whose orbital_radius+radius < 50 at
`angular_velocity` rad/step: pos(t) = C + r0*[cos(a0+av*t), sin(a0+av*t)].
Outer-ring planets (R~47-49) are STATIC. ~10 inner planets orbit, ~16 static.

Schema: planet=[id,owner,x,y,RADIUS,ships,prod]; action=[ships,launch_angle,src_id].
The action records ONLY launch angle, not target. We reconstruct the intended
target as the planet whose TRUE (orbital) position best matches the launch angle
from the source's TRUE position at that step, considering ship flight time.
"""
import json, glob, math, sys
from collections import defaultdict

C = 50.0
ROT = 50.0
SHIP_SPEED = 6.0  # from config (fleet base speed; larger fleets slower but ~6)


def load(fp):
    try:
        return json.load(open(fp))
    except Exception:
        return None


def orbit_params(initial_planets):
    """Return {pid: (r0, a0, orbits)} from frozen initial positions."""
    out = {}
    for p in initial_planets:
        pid = p[0]
        if pid < 0:
            continue
        r0 = math.hypot(p[2] - C, p[3] - C)
        a0 = math.atan2(p[3] - C, p[2] - C)
        rad = p[4]
        orbits = (r0 + rad) < ROT and r0 > 0.5
        out[pid] = (r0, a0, orbits)
    return out


def pos_at(op, pid, av, step):
    r0, a0, orbits = op[pid]
    if not orbits:
        # static -> initial position
        return C + r0 * math.cos(a0), C + r0 * math.sin(a0)
    ang = a0 + av * step
    return C + r0 * math.cos(ang), C + r0 * math.sin(ang)


def closest_approach_frac(op, src_pid, tgt_pid, av, step):
    """For the (src,tgt) pair, where is tgt in its orbit relative to the
    closest-approach to src's current position? 0=at closest, 1=at farthest.
    Only meaningful when tgt orbits. Uses true positions over one orbital period."""
    r0t, a0t, orbits_t = op[tgt_pid]
    sx, sy = pos_at(op, src_pid, av, step)
    cur = math.hypot(pos_at(op, tgt_pid, av, step)[0] - sx,
                     pos_at(op, tgt_pid, av, step)[1] - sy)
    if not orbits_t or abs(av) < 1e-9:
        return None
    # scan one full period of tgt orbit (relative to current src pos held fixed
    # during the short flight; src may also orbit but flight is short)
    period = int(abs(2 * math.pi / av)) + 1
    dmin = 1e9
    dmax = -1e9
    for k in range(period):
        ang = a0t + av * (step + k)
        tx = C + r0t * math.cos(ang)
        ty = C + r0t * math.sin(ang)
        dd = math.hypot(tx - sx, ty - sy)
        dmin = min(dmin, dd)
        dmax = max(dmax, dd)
    denom = dmax - dmin
    if denom < 1e-6:
        return None
    return (cur - dmin) / denom, cur, dmin, dmax


def match_target(op, pls_by_id, src_pid, launch_angle, av, step, seat):
    """Reconstruct intended target: the non-own planet whose TRUE position (with a
    rough flight-time lead) is most angularly aligned with launch_angle from src's
    TRUE position. Returns (tgt_pid, ang_err)."""
    sx, sy = pos_at(op, src_pid, av, step)
    best = None
    best_err = 1e9
    for pid, p in pls_by_id.items():
        if pid == src_pid or pid not in op:
            continue
        # rough eta: straight-line dist / speed using current true pos
        tx0, ty0 = pos_at(op, pid, av, step)
        d0 = math.hypot(tx0 - sx, ty0 - sy)
        eta = d0 / SHIP_SPEED
        # lead the target by eta along its orbit
        tx, ty = pos_at(op, pid, av, step + eta)
        ang = math.atan2(ty - sy, tx - sx)
        err = abs(math.atan2(math.sin(ang - launch_angle), math.cos(ang - launch_angle)))
        if err < best_err:
            best_err = err
            best = pid
    return best, best_err


def analyze(files, label, max_files=None):
    if max_files:
        files = files[:max_files]
    # buckets: launches at ORBITING targets, split win/lose
    frac = {'win': [], 'lose': []}          # closest-approach frac of orbiting tgt at launch
    near_q = {'win': 0, 'lose': 0}          # launches in nearest-quartile window
    far_q = {'win': 0, 'lose': 0}
    n_orb_launch = {'win': 0, 'lose': 0}    # launches at orbiting targets
    n_total_launch = {'win': 0, 'lose': 0}
    counts = {'win': 0, 'lose': 0}

    for fp in files:
        d = load(fp)
        if not d:
            continue
        steps = d['steps']
        nseat = len(steps[0])
        rew = d.get('rewards') or [steps[-1][i].get('reward', 0) for i in range(nseat)]
        rew = [r if r is not None else 0 for r in rew]
        best = max(rew)
        o0 = steps[0][0]['observation']
        av = o0['angular_velocity']
        op = orbit_params(o0['initial_planets'])
        for seat in range(nseat):
            grp = 'win' if rew[seat] == best else 'lose'
            counts[grp] += 1
            for t in range(len(steps)):
                o = steps[t][seat].get('observation') or {}
                pls = o.get('planets')
                if not pls:
                    continue
                step = o.get('step', t)
                act = steps[t][seat].get('action')
                if not act:
                    continue
                pls_by_id = {p[0]: p for p in pls if p[0] >= 0 and p[1] == seat}
                # candidate targets = all alive planets not owned (or any non-src)
                all_by_id = {p[0]: p for p in pls if p[0] >= 0}
                for a in act:
                    if not a or len(a) < 3:
                        continue
                    ships, ang, src = a[0], a[1], int(a[2])
                    if src not in op:
                        continue
                    n_total_launch[grp] += 1
                    tgt, err = match_target(op, all_by_id, src, ang, av, step, seat)
                    if tgt is None or err > 0.25:  # only confident matches
                        continue
                    if not op[tgt][2]:  # target not orbiting -> skip (timing N/A)
                        continue
                    n_orb_launch[grp] += 1
                    r = closest_approach_frac(op, src, tgt, av, step)
                    if r is None:
                        continue
                    fv = r[0]
                    frac[grp].append(fv)
                    if fv < 0.25:
                        near_q[grp] += 1
                    elif fv > 0.75:
                        far_q[grp] += 1

    print(f"\n===== {label} =====")
    for grp in ('win', 'lose'):
        c = counts[grp]
        if not c:
            continue
        fl = frac[grp]
        if not fl:
            print(f"  [{grp}] seats={c}  no orbiting-target launches matched")
            continue
        fls = sorted(fl)
        orb_share = n_orb_launch[grp] / max(1, n_total_launch[grp])
        print(f"  [{grp}] seats={c}  launches matched-to-orbiting={len(fl)} "
              f"(orbiting share of all launches={orb_share:.3f})")
        print(f"        closest_approach_frac mean={sum(fl)/len(fl):.3f} "
              f"median={fls[len(fls)//2]:.3f} (0=closest,1=farthest)")
        print(f"        in_nearest_quartile={near_q[grp]/len(fl):.3f} "
              f"in_farthest_quartile={far_q[grp]/len(fl):.3f}")


if __name__ == '__main__':
    strong = sorted(glob.glob('data/replays_strong/*.json'))
    top10 = sorted(glob.glob('data/replays_top10_fresh/*.json'))
    s2 = [f for f in strong if len(load(f)['steps'][0]) == 2]
    s4 = [f for f in strong if len(load(f)['steps'][0]) == 4]
    mf = int(sys.argv[1]) if len(sys.argv) > 1 else None
    analyze(top10, "TOP10_FRESH", mf)
    analyze(s2, "STRONG 1v1", mf)
    analyze(s4, "STRONG 4p", mf)
