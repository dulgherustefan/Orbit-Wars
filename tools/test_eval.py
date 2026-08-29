"""De-risk the forward-eval foundation for search: prove that projecting a plan
onto a CLONED movement model and reading garrison_status@H gives sane values
(greedy plan should score >= do-nothing), and that it's timing-safe.
"""
from __future__ import annotations
import sys, os, copy, time, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "work"))
import torch
import main as M
from orbit_lite.obs import parse_obs
from orbit_lite.adapter import single_obs_to_tensor
from orbit_lite.movement_step import ensure_planet_movement, infer_planned_launches_from_entries
from orbit_lite.distance_cache import build_distance_cache
plan_lite_waves = None  # bound from main below


def value_at_H(mv, our_pid, H):
    """Projected ship differential at horizon H: my ships - best opponent ships."""
    gs = mv.garrison_status(max_horizon=H)
    owner = gs.owner[..., H]          # [P]
    ships = gs.ships[..., H].clamp(min=0)
    pc = int(mv.player_count or 2)
    totals = []
    for pid in range(pc):
        totals.append(float(ships[owner == pid].sum()))
    mine = totals[our_pid]
    opp = max(totals[p] for p in range(pc) if p != our_pid)
    return mine - opp, totals


def project_plan_value(base_mv, obs, obs_tensors, entries, our_pid, H):
    """Clone, inject the plan's launches as arrivals, read value@H."""
    mv = copy.deepcopy(base_mv)
    launches = infer_planned_launches_from_entries(
        obs_tensors=obs_tensors, movement=mv, entries=entries, player_id=our_pid)
    mv.record_fleet_arrivals(
        target_slots=launches.target_slots, owner_ids=our_pid,
        ships=launches.ships, eta=launches.eta_turns, valid=launches.valid)
    return value_at_H(mv, our_pid, H)


def main():
    global plan_lite_waves
    plan_lite_waves = M.plan_lite_waves
    from kaggle_environments import make
    # grab a mid-game observation from a real game
    env = make("orbit_wars", configuration={"seed": 123})
    env.run(["bots/mid25/main.py", "refs/public/clean_1224.py"])
    step_idx = 60
    obs_dict = env.steps[step_idx][0]["observation"]
    our_pid = int(obs_dict.get("player", 0))

    obs_tensors = single_obs_to_tensor(obs_dict, player_id=our_pid)
    obs = parse_obs(obs_tensors)
    cfg = M.CONFIG_2P
    movement = ensure_planet_movement(
        obs_tensors=obs_tensors,
        expected_cfg=M._movement_config(cfg, player_count=2),
        cached_movement=None)
    H = int(cfg.horizon)
    cache = build_distance_cache(movement, max_k=H)
    status = movement.garrison_status(max_horizon=H)
    alive = movement.alive_by_step[: H + 1]

    base_val, base_tot = value_at_H(movement, our_pid, H)
    print(f"do-nothing value@H={H}: {base_val:+.1f}  totals={[round(t,1) for t in base_tot]}")

    # greedy plan under several configs; project each
    import dataclasses as dc
    variants = {
        "mid25":       cfg,
        "tempo":       dc.replace(cfg, roi_threshold=1.10, max_waves_per_turn=9),
        "rightsize":   dc.replace(cfg, enable_right_size=True, capture_margin=3.0),
        "aggressive":  dc.replace(cfg, roi_threshold=1.05, max_waves_per_turn=12,
                                  enable_right_size=True),
        "defensive":   dc.replace(cfg, roi_threshold=1.35, reinforce_size_beta=3.5,
                                  max_defensive_targets=8),
    }
    t0 = time.time(); n = 0
    rows = []
    for name, vcfg in variants.items():
        vH = int(vcfg.horizon)
        vcache = build_distance_cache(movement, max_k=vH)
        vstatus = movement.garrison_status(max_horizon=vH)
        valive = movement.alive_by_step[: vH + 1]
        entries = plan_lite_waves(
            movement=movement, obs=obs, obs_tensors=obs_tensors, cache=vcache,
            garrison_status=vstatus, prod=movement.planet_prod,
            alive_by_step=valive, config=vcfg, player_count=2)
        val, tot = project_plan_value(movement, obs, obs_tensors, entries, our_pid, H)
        nl = int(entries.valid.sum()) if hasattr(entries, "valid") else -1
        rows.append((name, val, val - base_val, nl))
        n += 1
    dt = time.time() - t0
    print(f"\n{'variant':<12} {'value@H':>9} {'delta':>8} {'launches':>9}")
    for name, val, dval, nl in rows:
        print(f"{name:<12} {val:>9.1f} {dval:>+8.1f} {nl:>9}")
    print(f"\n{n} plans projected in {dt*1000:.0f}ms  (~{dt*1000/n:.0f}ms/plan, deepcopy)")
    best = max(rows, key=lambda r: r[1])
    print(f"best by forward-eval: {best[0]} ({best[1]:+.1f})")


if __name__ == "__main__":
    main()
