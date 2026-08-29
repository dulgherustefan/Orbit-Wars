"""Parallel paired duel — the time/results-optimal evaluator (per user request).

Games are independent, so run them across cores. Mirrors harness.duel's exact seat
logic (each seed played twice, swapped) so results match, but uses a process pool —
~Ncore faster (15 cores here: a 100-game cell ~5min -> ~25-40s). Use this for all
sweeps instead of the serial harness.duel.

API:
    pduel(cfg_a, cfg_b, seeds, mode="1v1", workers=12, cfg_a4=None, cfg_b4=None)
      -> (a_wins, b_wins, draws)   [a-perspective; same as harness.duel]
    screen(cfg_a, cfg_b, n=30, ...) -> cheap triage at small n.

cfg_a/cfg_b are the 1v1 configs; cfg_a4/cfg_b4 the 4p configs (default to the 1v1 cfg
for the missing slot, matching how make_agent is parameterized).
"""
from __future__ import annotations
import sys, os, multiprocessing as mp, hashlib, sqlite3
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
import warnings
warnings.filterwarnings("ignore")
import harness as H

# --- persistent result cache (statistically free speedup) ---------------------
# Each game is deterministic in (cfg_a, cfg_b, seed, swap, mode), so its outcome
# never needs recomputing. Control rows (HOLD vs base/expand/...) repeat across
# every sweep; with this cache the 2nd+ time a matchup is seen it costs ~0.
# Parent-side only: _play_one and the task tuple are untouched, so spawned
# workers (incl. those re-imported by an already-running experiment) are safe.
_CACHE_DB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "duel_cache.sqlite")


def _cache_key(task):
    cfg_a1, cfg_a4, cfg_b1, cfg_b4, seed, swap, mode = task
    s = repr((repr(cfg_a1), repr(cfg_a4), repr(cfg_b1), repr(cfg_b4), seed, swap, mode))
    return hashlib.sha1(s.encode()).hexdigest()


def _cache_conn():
    conn = sqlite3.connect(_CACHE_DB, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS duels (k TEXT PRIMARY KEY, r INTEGER)")
    return conn


def _cache_get(keys):
    try:
        conn = _cache_conn()
    except Exception:
        return {}
    out = {}
    try:
        for i in range(0, len(keys), 900):  # sqlite var limit
            chunk = keys[i:i + 900]
            q = "SELECT k, r FROM duels WHERE k IN (%s)" % ",".join("?" * len(chunk))
            for k, r in conn.execute(q, chunk):
                out[k] = r
    finally:
        conn.close()
    return out


def _cache_put(items):
    if not items:
        return
    try:
        conn = _cache_conn()
        conn.executemany("INSERT OR IGNORE INTO duels(k, r) VALUES(?, ?)", items)
        conn.commit()
        conn.close()
    except Exception:
        pass


def _play_one(task):
    cfg_a1, cfg_a4, cfg_b1, cfg_b4, seed, swap, mode = task

    def A():
        return H.make_agent(cfg_1v1=cfg_a1, cfg_4p=cfg_a4)

    def B():
        return H.make_agent(cfg_1v1=cfg_b1, cfg_4p=cfg_b4)

    if mode == "1v1":
        agents = [B(), A()] if swap else [A(), B()]
        ai, bi = (1, 0) if swap else (0, 1)
        r = H.play(agents, seed)
        ra, rb = r[ai], r[bi]
    else:  # 4p: 2 of A, 2 of B
        if swap:
            agents = [B(), A(), B(), A()]; a_idx, b_idx = [1, 3], [0, 2]
        else:
            agents = [A(), B(), A(), B()]; a_idx, b_idx = [0, 2], [1, 3]
        r = H.play(agents, seed)
        ra = sum(r[i] for i in a_idx); rb = sum(r[i] for i in b_idx)
    return 1 if ra > rb else (-1 if rb > ra else 0)


def pduel(cfg_a, cfg_b, seeds, mode="1v1", workers=12, cfg_a4=None, cfg_b4=None, use_cache=True):
    a4 = cfg_a4 if cfg_a4 is not None else cfg_a
    b4 = cfg_b4 if cfg_b4 is not None else cfg_b
    tasks = [(cfg_a, a4, cfg_b, b4, int(s), sw, mode) for s in seeds for sw in (False, True)]
    if not use_cache:
        with mp.Pool(min(workers, len(tasks))) as pool:
            res = pool.map(_play_one, tasks)
    else:
        keys = [_cache_key(t) for t in tasks]
        cached = _cache_get(keys)
        todo = [(t, k) for t, k in zip(tasks, keys) if k not in cached]
        if todo:
            with mp.Pool(min(workers, len(todo))) as pool:
                new = pool.map(_play_one, [t for t, _ in todo])
            _cache_put([(k, r) for (_, k), r in zip(todo, new)])
            for (_, k), r in zip(todo, new):
                cached[k] = r
        res = [cached[k] for k in keys]
    aw = res.count(1); bw = res.count(-1); dr = res.count(0)
    return aw, bw, dr


def rate(cfg_a, cfg_b, seeds, **kw):
    aw, bw, dr = pduel(cfg_a, cfg_b, seeds, **kw)
    n = aw + bw + dr
    return 100.0 * aw / max(n, 1), aw, bw, dr


def screen(cfg_a, cfg_b, n=30, start=40000, **kw):
    """Cheap triage at small n — kill clear losers before spending big samples."""
    return rate(cfg_a, cfg_b, list(range(start, start + n)), **kw)


if __name__ == "__main__":
    # self-test: parallel result should match serial harness.duel on the same seeds
    import time, dataclasses, main as M
    R = dataclasses.replace
    HOLD = R(M.ProducerLiteConfig(), target_value_weight=8.0, max_defensive_targets=8,
             reinforce_size_beta=3.0)
    BASE = M.ProducerLiteConfig()
    seeds = list(range(40000, 40030))  # 60 games
    t0 = time.time(); aw, bw, dr = pduel(HOLD, BASE, seeds, workers=12); tp = time.time() - t0
    print(f"PARALLEL HOLD vs base: {aw}-{bw}-{dr}  ({100*aw/(aw+bw+dr):.1f}%)  {tp:.0f}s")
    t0 = time.time(); a2, b2, d2 = H.duel(lambda: H.make_agent(cfg_1v1=HOLD),
                                          lambda: H.make_agent(cfg_1v1=BASE), seeds, mode="1v1")
    ts = time.time() - t0
    print(f"SERIAL   HOLD vs base: {a2}-{b2}-{d2}  ({100*a2/(a2+b2+d2):.1f}%)  {ts:.0f}s")
    print(f"speedup: {ts/max(tp,0.1):.1f}x   results match: {aw==a2 and bw==b2}")
