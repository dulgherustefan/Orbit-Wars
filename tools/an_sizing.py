"""Per-launch ship-SIZING & WAVING analysis. Compares strong-bot winners to
pv2_ap's own behavior on matched metrics. Target reconstructed via true orbital
position (see an_orbit_timing). Schema planet=[id,owner,x,y,RADIUS,ships,prod].

Metrics per launch:
  send            = ships in the fleet
  tgt_ships       = defenders on the reconstructed target at launch time
  size_ratio      = send / max(1, tgt_ships)   (1.0 = exactly enough, >1 overkill)
  frac_src        = send / source garrison at launch (how much of source is drained)
Aggregate per seat:
  multi_launch_steps = fraction of acting steps where seat fired >1 fleet
  distinct_tgt_per_step = avg distinct targets hit per acting step (waving width)
"""
import json, glob, math, sys
from collections import defaultdict

C = 50.0
ROT = 50.0
SHIP_SPEED = 6.0


def load(fp):
    try:
        return json.load(open(fp))
    except Exception:
        return None


def orbit_params(initial_planets):
    out = {}
    for p in initial_planets:
        pid = p[0]
        if pid < 0:
            continue
        r0 = math.hypot(p[2] - C, p[3] - C)
        a0 = math.atan2(p[3] - C, p[2] - C)
        orbits = (r0 + p[4]) < ROT and r0 > 0.5
        out[pid] = (r0, a0, orbits)
    return out


def pos_at(op, pid, av, step):
    r0, a0, orbits = op[pid]
    if not orbits:
        return C + r0 * math.cos(a0), C + r0 * math.sin(a0)
    ang = a0 + av * step
    return C + r0 * math.cos(ang), C + r0 * math.sin(ang)


def match_target(op, all_by_id, src, launch_angle, av, step):
    if src not in op:
        return None, 1e9
    sx, sy = pos_at(op, src, av, step)
    best, best_err = None, 1e9
    for pid in all_by_id:
        if pid == src or pid not in op:
            continue
        tx0, ty0 = pos_at(op, pid, av, step)
        eta = math.hypot(tx0 - sx, ty0 - sy) / SHIP_SPEED
        tx, ty = pos_at(op, pid, av, step + eta)
        ang = math.atan2(ty - sy, tx - sx)
        err = abs(math.atan2(math.sin(ang - launch_angle), math.cos(ang - launch_angle)))
        if err < best_err:
            best_err, best = err, pid
    return best, best_err


def analyze(files, label, seat_filter=None, max_files=None):
    """seat_filter: if set, only analyze this seat index (for pv2_ap = seat 0)."""
    if max_files:
        files = files[:max_files]
    size_ratio = {'win': [], 'lose': []}
    send = {'win': [], 'lose': []}
    frac_src = {'win': [], 'lose': []}
    overkill = {'win': [], 'lose': []}   # send - tgt_ships (only non-own targets)
    multi = {'win': [0, 0], 'lose': [0, 0]}   # [multi_steps, acting_steps]
    distinct = {'win': [], 'lose': []}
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
        seats = [seat_filter] if seat_filter is not None else range(nseat)
        for seat in seats:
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
                all_by_id = {p[0]: p for p in pls if p[0] >= 0}
                mine = {p[0]: p for p in pls if p[1] == seat}
                multi[grp][1] += 1
                if len(act) > 1:
                    multi[grp][0] += 1
                tgts_this_step = set()
                for a in act:
                    if not a or len(a) < 3:
                        continue
                    ships, ang, src = a[0], a[1], int(a[2])
                    send[grp].append(ships)
                    src_p = mine.get(src)
                    if src_p is not None and src_p[5] > 0:
                        frac_src[grp].append(min(2.0, ships / src_p[5]))
                    tgt, err = match_target(op, all_by_id, src, ang, av, step)
                    if tgt is None or err > 0.25:
                        continue
                    tgts_this_step.add(tgt)
                    tp = all_by_id.get(tgt)
                    if tp is None:
                        continue
                    if tp[1] == seat:   # reinforcing own planet
                        continue
                    tgt_ships = tp[5]
                    size_ratio[grp].append(min(10.0, ships / max(1.0, tgt_ships)))
                    overkill[grp].append(ships - tgt_ships)
                if tgts_this_step:
                    distinct[grp].append(len(tgts_this_step))

    print(f"\n===== {label} =====")
    for grp in ('win', 'lose'):
        c = counts[grp]
        if not c:
            continue

        def m(x):
            return sum(x) / len(x) if x else float('nan')

        def med(x):
            xs = sorted(x)
            return xs[len(xs) // 2] if xs else float('nan')

        ms = multi[grp]
        multi_frac = ms[0] / ms[1] if ms[1] else float('nan')
        print(f"  [{grp}] seats={c}  launches={len(send[grp])}")
        print(f"        send         mean={m(send[grp]):7.2f} median={med(send[grp]):6.1f}")
        print(f"        frac_src     mean={m(frac_src[grp]):7.3f} median={med(frac_src[grp]):6.3f}  (send/source_garrison)")
        print(f"        size_ratio   mean={m(size_ratio[grp]):7.2f} median={med(size_ratio[grp]):6.2f}  (send/target_defenders; 1=exact)")
        print(f"        overkill     mean={m(overkill[grp]):7.2f}  (send-target_defenders)")
        print(f"        multi_launch_step_frac={multi_frac:.3f}  distinct_tgts/acting_step={m(distinct[grp]):.2f}")


if __name__ == '__main__':
    mf = int(sys.argv[1]) if len(sys.argv) > 1 else None
    strong = sorted(glob.glob('data/replays_strong/*.json'))
    s2 = [f for f in strong if len(load(f)['steps'][0]) == 2]
    s4 = [f for f in strong if len(load(f)['steps'][0]) == 4]
    pv2_2p = sorted(glob.glob('data/replays_pv2_gen/pv2_2p_*.json'))
    pv2_4p = sorted(glob.glob('data/replays_pv2_gen/pv2_4p_*.json'))
    analyze(s2, "STRONG 1v1 (both seats)", None, mf)
    analyze(s4, "STRONG 4p (all seats)", None, mf)
    analyze(pv2_2p, "PV2_AP 1v1 (seat0=pv2_ap)", 0, mf)
    analyze(pv2_4p, "PV2_AP 4p (seat0=pv2_ap)", 0, mf)
