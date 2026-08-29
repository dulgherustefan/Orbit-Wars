"""Quantify what top-10 do that we don't: planet-expansion curve + launch tempo.
Compares fresh top-10 wins vs our wins vs our losses on the SAME metrics.
"""
from __future__ import annotations
import json, os, glob, ssl, urllib.request, statistics as st, sys
try:
    import certifi; _CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _CTX = ssl._create_unverified_context()
TOK = open(os.path.expanduser("~/.kaggle/access_token")).read().strip()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def seat_map_for(sub_id):
    req = urllib.request.Request("https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes",
        data=json.dumps({"submissionId": int(sub_id)}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + TOK, "User-Agent": "kaggle-cli"})
    eps = json.loads(urllib.request.urlopen(req, timeout=60, context=_CTX).read())["episodes"]
    return {ep["id"]: next((a.get("index", 0) for a in ep["agents"] if a.get("submissionId") == int(sub_id)), 0) for ep in eps}


def curve(fp, seat):
    d = json.load(open(fp)); steps = d["steps"]
    def planets(t):
        o = steps[t][seat]["observation"]
        return sum(1 for p in (o.get("planets") or []) if int(p[1]) == seat)
    T = len(steps)
    def at(t): return planets(min(t, T - 1))
    pk = max(planets(t) for t in range(T))
    launches = sum(len(steps[t][seat].get("action") or []) for t in range(T))
    early_l = sum(len(steps[t][seat].get("action") or []) for t in range(min(30, T)))
    return dict(t10=at(10), t30=at(30), t50=at(50), t100=at(100), peak=pk, end=T,
                lpt=launches / T, early_lpt=early_l / min(30, T))


def summarize(name, items):
    if not items: print(f"{name}: no data"); return
    k = ["t10", "t30", "t50", "t100", "peak", "lpt", "early_lpt", "end"]
    m = {x: st.mean(it[x] for it in items) for x in k}
    print(f"{name:<22} n={len(items):<3} | p@10={m['t10']:.1f} p@30={m['t30']:.1f} p@50={m['t50']:.1f} "
          f"p@100={m['t100']:.1f} PEAK={m['peak']:.1f} | lpt={m['lpt']:.1f} early_lpt={m['early_lpt']:.1f} end={m['end']:.0f}")


if __name__ == "__main__":
    # top-10 fresh (manifest seats)
    man = json.load(open(os.path.join(ROOT, "data", "top10_fresh_manifest.json")))
    top = []
    for nm, info in man.items():
        seats = {e[0]: e[1] for e in info["wins"]}
        for eid, seat in seats.items():
            fp = os.path.join(ROOT, "data", "replays_top10_fresh", f"episode-{eid}-replay.json")
            if os.path.exists(fp):
                c = curve(fp, seat); c["_2p"] = (json.load(open(fp))["steps"][0].__len__() == 2)
                top.append(c)
    # our wins / losses (kaggle seat map for sub 53768694)
    sm = seat_map_for(53768694)
    def ours(dirn):
        out = []
        for fp in glob.glob(os.path.join(ROOT, "data", dirn, "*.json")):
            eid = int(os.path.basename(fp).split("-")[1])
            out.append(curve(fp, sm.get(eid, 0)))
        return out
    win = ours("replays_hc1243_win"); loss = ours("replays_hc1243")
    print("=== EXPANSION CURVE: top-10 vs our wins vs our losses ===")
    summarize("TOP-10 (fresh wins)", top)
    summarize("OUR WINS (1243)", win)
    summarize("OUR LOSSES (1243)", loss)
    print("\nKey: p@30 = planets at turn 30 (opening tempo). PEAK = max planets held.")
