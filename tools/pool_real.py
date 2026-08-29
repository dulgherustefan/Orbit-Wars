"""Real-engine pool evaluator — the validator we were missing.

Past tweaks were rejected because they were tested in SELF-PLAY vs the MID25
mirror, and our own research report + memory both say local self-play correlates
poorly with the live ladder. This runs a candidate config against a DIVERSE pool
of real external agents (public + HF bots) in the REAL kaggle_environments engine,
seat-swapped over many seeds, and reports average win-rate. A config that wins on
average across many playstyles is the robustness signal that maps to ELO.

Candidate = work/main.py with an OW_CFG2P / OW_CFG4P JSON override (applied in the
worker, so spawn-safe). Opponents are different agent files => never contaminated.

Usage:
  python3 tools/pool_real.py --seeds 12 --cfg '{"enable_right_size": true}'
  python3 tools/pool_real.py --seeds 12 --cfg '{}'              # base MID25 baseline
  python3 tools/pool_real.py --seeds 8 --mode 4p --cfg4 '{...}'
"""
from __future__ import annotations
import sys, os, json, argparse, time, multiprocessing as mp
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAND = os.path.join(ROOT, "work", "main.py")
MIRROR = os.path.join(ROOT, "bots", "mid25", "main.py")

POOL = {
    "1224":        "refs/public/clean_1224.py",
    "producer_v2": "refs/public/clean_the-producer-v2.py",
    "im_stronger": "refs/public/clean_orbit-wars-i-m-stronger.py",
    "light1200":   "refs/public/clean_light-ver-1200-simple-orbit-intruder.py",
    "kvatsa5":     "refs/hf/agents/kvatsa5_submission.py",
    "neekhil":     "refs/hf/agents/neekhil_submission.py",
    "subham_v18":  "refs/hf/agents/subham_v18_submission.py",
    "subham_v15":  "refs/hf/agents/subham_v15_submission.py",
    "shoaib_ppo":  "refs/hf/agents/shoaib_ppo/main.py",
    "devaanshpa":  "refs/hf/devaanshpa/agent__main.py",
    "mid25_mirror": MIRROR,
}


def play(task):
    opp, seed, swap, mode, cfg2, cfg4 = task
    try:
        import warnings; warnings.filterwarnings("ignore")
        if cfg2:
            os.environ["OW_CFG2P"] = cfg2
        if cfg4:
            os.environ["OW_CFG4P"] = cfg4
        from kaggle_environments import make
        env = make("orbit_wars", configuration={"seed": int(seed)})
        if mode == "1v1":
            agents = [opp, CAND] if swap else [CAND, opp]
            env.run(agents)
            rs = env.steps[-1]; rew = [rs[i].get("reward") for i in range(2)]
            ci = 1 if swap else 0
            our, their = rew[ci], rew[1 - ci]
            if our is None:
                return 0
            return 1 if our > their else (-1 if their > our else 0)
        else:  # 4p: candidate holds 2 seats vs opponent's 2 seats
            agents = [opp, CAND, opp, CAND] if swap else [CAND, opp, CAND, opp]
            env.run(agents)
            rs = env.steps[-1]; rew = [rs[i].get("reward") or 0 for i in range(4)]
            ours = (rew[1] + rew[3]) if swap else (rew[0] + rew[2])
            theirs = (rew[0] + rew[2]) if swap else (rew[1] + rew[3])
            return 1 if ours > theirs else (-1 if theirs > ours else 0)
    except Exception as e:
        return ("ERR", str(e)[:90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--cfg", default="{}", help="OW_CFG2P JSON override")
    ap.add_argument("--cfg4", default="{}", help="OW_CFG4P JSON override")
    ap.add_argument("--mode", default="1v1", choices=["1v1", "4p"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--base", type=int, default=40000, help="seed base")
    ap.add_argument("--only", default=None, help="single opponent name")
    args = ap.parse_args()

    cfg2 = "" if args.cfg.strip() in ("{}", "") else args.cfg
    cfg4 = "" if args.cfg4.strip() in ("{}", "") else args.cfg4
    seeds = list(range(args.base, args.base + args.seeds))
    label = cfg2 or cfg4 or "BASE (MID25, no override)"
    print(f"=== POOL-REAL [{args.mode}] candidate: {label} ===")
    print(f"  {args.seeds} seeds x2 seats = {2*args.seeds} games/opponent\n")

    pool = {args.only: POOL[args.only]} if args.only else POOL
    tot_w = tot_l = tot_d = 0
    wrs = []
    t_all = time.time()
    for name, path in pool.items():
        if not os.path.exists(path):
            print(f"  {name:<14}: MISSING"); continue
        tasks = [(path, s, sw, args.mode, cfg2, cfg4)
                 for s in seeds for sw in (False, True)]
        t0 = time.time()
        with mp.Pool(args.workers) as pool_:
            res = pool_.map(play, tasks)
        errs = [r for r in res if isinstance(r, tuple)]
        good = [r for r in res if not isinstance(r, tuple)]
        w = good.count(1); l = good.count(-1); d = good.count(0)
        tot = max(w + l + d, 1)
        wr = 100.0 * w / tot
        wrs.append(wr); tot_w += w; tot_l += l; tot_d += d
        msg = f"  vs {name:<14}: {wr:5.1f}%  ({w}-{l}-{d})  [{time.time()-t0:.0f}s]"
        if errs:
            msg += f"  ERR={len(errs)} {errs[0][1]}"
        print(msg, flush=True)
    gtot = max(tot_w + tot_l + tot_d, 1)
    print(f"\n  OVERALL win%      : {100.0*tot_w/gtot:5.1f}%  ({tot_w}-{tot_l}-{tot_d})")
    print(f"  MEAN per-opp win% : {sum(wrs)/max(len(wrs),1):5.1f}%   [{time.time()-t_all:.0f}s]")


if __name__ == "__main__":
    main()
