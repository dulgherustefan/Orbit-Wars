"""Fetch our own ladder episodes + replays from Kaggle to diagnose real losses.

Uses the Kaggle EpisodeService (token at ~/.kaggle/access_token, Bearer auth).
  python3 tools/fetch_replays.py <submissionId> <out_dir> [max_replays] [win|loss|all]
Lists episodes for the submission, classifies our agent's result, downloads replay
JSONs (default: losses first), saves to data/<out_dir>/. Prints a win/loss summary.
"""
from __future__ import annotations
import json, os, sys, ssl, urllib.request, time
try:
    import certifi; _CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _CTX = ssl._create_unverified_context()
TOK = open(os.path.expanduser("~/.kaggle/access_token")).read().strip()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def call(method, body):
    url = "https://www.kaggle.com/api/i/competitions.EpisodeService/" + method
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + TOK, "User-Agent": "kaggle-cli"})
    return json.loads(urllib.request.urlopen(req, timeout=60, context=_CTX).read())


def list_episodes(sub_id):
    d = call("ListEpisodes", {"submissionId": int(sub_id)})
    return d.get("episodes", [])


def get_replay(ep_id):
    # Replay JSON is served (no auth) from kaggleusercontent; the EpisodeService
    # GetEpisodeReplay method 404s. ListEpisodes (auth) is only for listing/results.
    url = f"https://www.kaggleusercontent.com/episodes/{int(ep_id)}.json"
    req = urllib.request.Request(url, headers={"User-Agent": "kaggle-cli"})
    return json.loads(urllib.request.urlopen(req, timeout=90, context=_CTX).read())


def our_result(ep, sub_id):
    """Return (our_reward, n_agents, scores) for the episode; None if our sub absent."""
    mine = [a for a in ep.get("agents", []) if a.get("submissionId") == int(sub_id)]
    if not mine:
        return None
    a = mine[0]
    return a.get("reward"), len(ep.get("agents", [])), a.get("updatedScore")


def main():
    sub_id = int(sys.argv[1]); out = sys.argv[2]
    maxr = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    want = sys.argv[4] if len(sys.argv) > 4 else "loss"
    outdir = os.path.join(ROOT, "data", out); os.makedirs(outdir, exist_ok=True)
    eps = list_episodes(sub_id)
    rows = []
    for ep in eps:
        r = our_result(ep, sub_id)
        if r is None:
            continue
        rew, na, sc = r
        rows.append((ep["id"], rew, na, ep.get("endTime", "")))
    wins = [x for x in rows if x[1] is not None and x[1] > 0]
    losses = [x for x in rows if x[1] is not None and x[1] <= 0]
    print(f"sub {sub_id}: {len(rows)} episodes  | wins={len(wins)} losses={len(losses)}")
    by_np = {}
    for eid, rew, na, _ in rows:
        by_np.setdefault(na, [0, 0])
        if rew is not None and rew > 0: by_np[na][0] += 1
        else: by_np[na][1] += 1
    for na in sorted(by_np):
        w, l = by_np[na]; print(f"  {na}-player: {w}W-{l}L ({100*w/max(w+l,1):.0f}%)")
    pick = {"loss": losses, "win": wins, "all": rows}[want]
    pick = sorted(pick, key=lambda x: x[3], reverse=True)[:maxr]
    print(f"downloading {len(pick)} {want} replays -> {outdir}")
    for eid, rew, na, _ in pick:
        fp = os.path.join(outdir, f"episode-{eid}-replay.json")
        if os.path.exists(fp):
            continue
        try:
            d = get_replay(eid)
            open(fp, "w").write(json.dumps(d))
            print(f"  saved {eid} (rew={rew}, {na}p)")
            time.sleep(0.5)
        except Exception as e:
            print(f"  FAIL {eid}: {str(e)[:120]}")
    print("DONE")


if __name__ == "__main__":
    main()
