"""Tournament: our MID25 vs each downloaded HF competitor agent, in the REAL kaggle
env (file agents). These are diverse real opponents — far better signal than self-play
vs archetypes. Tells us where we actually stand + gives a realistic test pool + reveals
which agent is strongest (to study/adopt). Parallel.

  python3 tools/tournament.py [n_games]
"""
from __future__ import annotations
import sys, os, multiprocessing as mp, warnings, time
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUR = os.path.join(ROOT, "bots", "mid25", "main.py")
AG = os.path.join(ROOT, "refs", "hf", "agents")
HF = {
    "kvatsa5":   os.path.join(AG, "kvatsa5_submission.py"),
    "neekhil":   os.path.join(AG, "neekhil_submission.py"),
    "subham_v18": os.path.join(AG, "subham_v18_submission.py"),
    "subham_v15": os.path.join(AG, "subham_v15_submission.py"),
    "shoaib_ppo": os.path.join(AG, "shoaib_ppo", "main.py"),
    "devaanshpa": os.path.join(ROOT, "refs", "hf", "devaanshpa", "agent__main.py"),
}


def _result(env, our_idx):
    rs = env.steps[-1]
    rew = [rs[i].get("reward") for i in range(len(rs))]
    our = rew[our_idx]
    others = [rew[i] for i in range(len(rew)) if i != our_idx]
    if our is None:
        return 0
    if all(our > o for o in others):
        return 1
    if any(o > our for o in others):
        return -1
    return 0


def play(task):
    hf, seed, swap, mode = task
    try:
        from kaggle_environments import make
        env = make("orbit_wars", configuration={"seed": int(seed)})
        if mode == "1v1":
            agents = [hf, OUR] if swap else [OUR, hf]
            our_idx = 1 if swap else 0
        else:
            agents = ([hf, OUR, hf, OUR] if swap else [OUR, hf, OUR, hf])
            our_idx = 1 if swap else 0  # representative our seat
        env.run(agents)
        if mode == "4p":  # sum our two seats vs their two
            rs = env.steps[-1]; rew = [rs[i].get("reward") or 0 for i in range(4)]
            ours = (rew[1] + rew[3]) if swap else (rew[0] + rew[2])
            theirs = (rew[0] + rew[2]) if swap else (rew[1] + rew[3])
            return 1 if ours > theirs else (-1 if theirs > ours else 0)
        return _result(env, our_idx)
    except Exception as e:
        return ("ERR", str(e)[:80])


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    only = sys.argv[2] if len(sys.argv) > 2 else None
    seeds = list(range(60000, 60000 + n))
    print(f"MID25 vs HF agents — {2*n} games/agent (1v1, paired seats)\n")
    for name, path in HF.items():
        if only and name != only:
            continue
        if not os.path.exists(path):
            print(f"  {name:<12}: MISSING"); continue
        tasks = [(path, s, sw, "1v1") for s in seeds for sw in (False, True)]
        t0 = time.time()
        with mp.Pool(12) as pool:
            res = pool.map(play, tasks)
        errs = [r for r in res if isinstance(r, tuple)]
        good = [r for r in res if not isinstance(r, tuple)]
        w = good.count(1); l = good.count(-1); d = good.count(0)
        tot = w + l + d
        wr = 100.0 * w / max(tot, 1)
        msg = f"  MID25 vs {name:<12}: {wr:5.1f}%  ({w}-{l}-{d})  [{time.time()-t0:.0f}s]"
        if errs:
            msg += f"  ERRORS={len(errs)} e.g. {errs[0][1]}"
        print(msg, flush=True)
    print("\nDONE")


if __name__ == "__main__":
    main()
