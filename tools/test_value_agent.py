"""h2h: value-guided agent (work/value_agent_test.py) vs MID25 (bots/mid25/main.py)."""
import warnings, multiprocessing as mp, os, sys, statistics as st
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VA = os.path.join(ROOT, "work", "value_agent_test.py")
MID = os.path.join(ROOT, "bots", "mid25", "main.py")


def play(task):
    seed, swap = task
    from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": int(seed)})
    ag = [MID, VA] if swap else [VA, MID]
    vi = 1 if swap else 0
    env.run(ag)
    r = [env.steps[-1][i].get("reward") for i in range(2)]
    res = 1 if (r[vi] or 0) > (r[1 - vi] or 0) else (-1 if (r[1 - vi] or 0) > (r[vi] or 0) else 0)
    return res, len(env.steps)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    tasks = [(60000 + s, sw) for s in range(n) for sw in (False, True)]
    with mp.Pool(12) as p:
        out = p.map(play, tasks)
    w = sum(1 for r, _ in out if r == 1); l = sum(1 for r, _ in out if r == -1); d = len(out) - w - l
    print(f"value-guided vs MID25: {100*w/len(out):.1f}%  ({w}-{l}-{d})  avg_len={st.mean(x for _, x in out):.0f}")
