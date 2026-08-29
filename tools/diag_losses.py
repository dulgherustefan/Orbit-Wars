"""Diagnose HOW we lose on the real ladder. Reads downloaded loss replays + the
episode->our-seat map (re-fetched from ListEpisodes), traces our planet/ship
trajectory vs the field, and classifies the loss mode.

  python3 tools/diag_losses.py <submissionId> <replay_dir>
"""
from __future__ import annotations
import json, os, sys, glob, ssl, urllib.request
try:
    import certifi; _CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _CTX = ssl._create_unverified_context()
TOK = open(os.path.expanduser("~/.kaggle/access_token")).read().strip()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def seat_map(sub_id):
    url = "https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes"
    req = urllib.request.Request(url, data=json.dumps({"submissionId": int(sub_id)}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + TOK, "User-Agent": "kaggle-cli"})
    eps = json.loads(urllib.request.urlopen(req, timeout=60, context=_CTX).read())["episodes"]
    m = {}
    for ep in eps:
        for a in ep.get("agents", []):
            if a.get("submissionId") == int(sub_id):
                m[ep["id"]] = a.get("index", 0)
    return m


def counts(obs, seat, nseats):
    pl = obs.get("planets") or []
    fl = obs.get("fleets") or []
    pln = [0] * nseats; shp = [0.0] * nseats
    for p in pl:
        o = int(p[1])
        if 0 <= o < nseats:
            pln[o] += 1; shp[o] += float(p[5])
    for f in fl:
        o = int(f[1])
        if 0 <= o < nseats:
            shp[o] += float(f[6])
    return pln, shp


def analyze(fp, seat):
    d = json.load(open(fp)); steps = d["steps"]; nseats = len(steps[0])
    traj = []  # (turn, my_pl, my_sh, lead_opp_pl, lead_opp_sh, my_launches)
    for t, step in enumerate(steps):
        obs = step[seat]["observation"]
        pln, shp = counts(obs, seat, nseats)
        opp = [(pln[i], shp[i]) for i in range(nseats) if i != seat]
        act = step[seat].get("action")
        nl = len(act) if isinstance(act, list) else 0
        traj.append((t, pln[seat], shp[seat], max(p for p, _ in opp), max(s for _, s in opp), nl))
    my_pk = max(x[1] for x in traj); my_fin = traj[-1][1]
    drop = (my_pk - my_fin) / max(my_pk, 1)
    # turn we peak, and our planets/ships at the moment we permanently fall behind in planets
    behind_turn = None
    for t, mp, ms, op, os_, nl in traj:
        if mp < op:
            if behind_turn is None:
                behind_turn = t
        else:
            behind_turn = None  # reset until permanent
    pk_turn = next(t for t, mp, *_ in traj if mp == my_pk)
    # ship ratio at peak-planets turn (are we out-banked at parity?)
    at_pk = traj[pk_turn]
    sr_pk = at_pk[2] / max(at_pk[4], 1e-9)
    total_launch = sum(x[5] for x in traj); active = sum(1 for x in traj if x[5] > 0)
    return dict(end=len(steps), nseats=nseats, peak=my_pk, final=my_fin, drop=drop,
                pk_turn=pk_turn, behind=behind_turn, sr_at_peak=sr_pk,
                launch_per_turn=total_launch / len(steps), active_frac=active / len(steps))


def main():
    sub = int(sys.argv[1]); d = sys.argv[2]
    sm = seat_map(sub)
    files = sorted(glob.glob(os.path.join(ROOT, "data", d, "*.json")))
    print(f"{'episode':>10} {'np':>2} {'end':>4} {'peak':>4} {'fin':>3} {'drop%':>5} {'pkT':>4} {'behindT':>7} {'shipR@pk':>8} {'lpt':>4} {'act%':>4}")
    agg = {2: [], 4: []}
    for fp in files:
        eid = int(os.path.basename(fp).split("-")[1])
        seat = sm.get(eid, 0)
        a = analyze(fp, seat)
        agg.setdefault(a["nseats"], []).append(a)
        print(f"{eid:>10} {a['nseats']:>2} {a['end']:>4} {a['peak']:>4} {a['final']:>3} {100*a['drop']:>4.0f}% {a['pk_turn']:>4} {str(a['behind']):>7} {a['sr_at_peak']:>8.2f} {a['launch_per_turn']:>4.1f} {100*a['active_frac']:>3.0f}%")
    for np_, lst in agg.items():
        if not lst: continue
        import statistics as st
        print(f"  [{np_}p mean] drop={100*st.mean(x['drop'] for x in lst):.0f}%  peak={st.mean(x['peak'] for x in lst):.1f}  shipR@pk={st.mean(x['sr_at_peak'] for x in lst):.2f}  lpt={st.mean(x['launch_per_turn'] for x in lst):.1f}")


if __name__ == "__main__":
    main()
