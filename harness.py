"""In-process tournament harness for Orbit Wars config variants.

Shares the orbit_lite import; each agent gets its own runtime+memory and a
custom (config_1v1, config_4p) pair. Mirrors main.agent() exactly otherwise.
"""
from __future__ import annotations
import sys, os, time, dataclasses, argparse, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"))

import torch
import main as M  # work/main.py
from orbit_lite.adapter import single_obs_to_tensor, sparse_action_row_to_moves


def make_agent(cfg_1v1=None, cfg_4p=None):
    """Return a fresh callable agent using the given configs."""
    cfg_1v1 = cfg_1v1 if cfg_1v1 is not None else M.ProducerLiteConfig()
    cfg_4p = cfg_4p if cfg_4p is not None else M.CONFIG_4P
    mem = M.ProducerLiteMemory()

    def agent(obs):
        player_id = int(obs.get("player", 0) if isinstance(obs, dict) else obs.player)
        obs_t = single_obs_to_tensor(obs, player_id=player_id)
        if bool((obs_t["step"] == 0).all()):
            mem.cached_player_count = None
        if mem.cached_player_count is None:
            mem.cached_player_count = M.largest_initial_player_count(obs_t)
        # intruder base: run_turn applies _adjust_config internally; the
        # terminal-phase tweak is folded into _adjust_config, so pass the base
        # config straight through (no _apply_phase_config in this lineage).
        config = cfg_4p if int(mem.cached_player_count) >= 4 else cfg_1v1
        with torch.no_grad():
            row = M.run_turn(obs_t, config=config,
                             player_count=int(mem.cached_player_count), memory=mem)
        return sparse_action_row_to_moves(row, obs, player_id=player_id)
    return agent


def play(agents, seed):
    from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": int(seed)})
    env.run(agents)
    final = env.steps[-1]
    return [s["reward"] for s in final]


def play_final_scores(agents, seed):
    """Run a game; return {player_id: total_ships} from the final observation
    (ships on owned planets + ships in owned fleets) — the actual game score."""
    from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": int(seed)})
    env.run(agents)
    obs = env.steps[-1][0]["observation"]
    scores = {}
    for p in obs.get("planets", []):
        if p[1] >= 0:
            scores[p[1]] = scores.get(p[1], 0) + p[5]
    for f in obs.get("fleets", []):
        scores[f[1]] = scores.get(f[1], 0) + f[6]
    return scores


def duel(build_a, build_b, seeds, mode="1v1", verbose=False):
    """build_a/build_b: zero-arg factories returning fresh agents.
    Returns (a_wins, b_wins, draws). Plays each seed twice with swapped seats."""
    a_w = b_w = draw = 0
    t0 = time.time()
    for s in seeds:
        for swap in (False, True):
            if mode == "1v1":
                agents = [build_b(), build_a()] if swap else [build_a(), build_b()]
                ai, bi = (1, 0) if swap else (0, 1)
            else:  # 4p: 2 of A, 2 of B, seats interleaved/rotated by swap
                if swap:
                    agents = [build_b(), build_a(), build_b(), build_a()]
                    a_idx, b_idx = [1, 3], [0, 2]
                else:
                    agents = [build_a(), build_b(), build_a(), build_b()]
                    a_idx, b_idx = [0, 2], [1, 3]
            r = play(agents, s)
            if mode == "1v1":
                ra, rb = r[ai], r[bi]
                if ra > rb: a_w += 1
                elif rb > ra: b_w += 1
                else: draw += 1
            else:
                sa = sum(r[i] for i in a_idx); sb = sum(r[i] for i in b_idx)
                if sa > sb: a_w += 1
                elif sb > sa: b_w += 1
                else: draw += 1
            if verbose:
                print(f"  seed={s} swap={swap} rewards={r}")
    dt = time.time() - t0
    n = a_w + b_w + draw
    print(f"[{mode}] A={a_w} B={b_w} draw={draw}  (A winrate {100*a_w/max(n,1):.1f}% over {n} games, {dt:.0f}s)")
    return a_w, b_w, draw


if __name__ == "__main__":
    # quick smoke
    seeds = list(range(3))
    duel(lambda: make_agent(), lambda: make_agent(), seeds, mode="1v1", verbose=True)
