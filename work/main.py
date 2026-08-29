from __future__ import annotations

import dataclasses
import os
import sys
from dataclasses import dataclass, replace

# Make the sibling ``orbit_lite`` package importable wherever this file runs.
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch
from torch import Tensor

from orbit_lite.geometry import fleet_speed
from orbit_lite.intercept_aim import intercept_angle
from orbit_lite.movement import MovementConfig, PlanetMovement
from orbit_lite.movement_step import (
    apply_private_planned_launches,
    concat_launch_entries,
    disambiguate_duplicate_launches,
    ensure_planet_movement,
    infer_planned_launches_from_entries,
)
from orbit_lite.obs import parse_obs
from orbit_lite.distance_cache import build_distance_cache
from orbit_lite.garrison_launch import LaunchSet
from orbit_lite.planner_core import (
    _candidate_indices,
    _empty_entries,
    _greedy_select,
    _plan_consolidate,
    _plan_neutral_mopup,
    _plan_regroup,
    build_target_shortlist,
    capture_floor,
    empty_action_row,
    entries_to_sparse_payload,
    largest_initial_player_count,
    make_launch_set,
    reachable_mask,
    reinforcement_timing_factor,
    safe_drain,
    score_candidates,
)
from orbit_lite.adapter import single_obs_to_tensor, sparse_action_row_to_moves


TOTAL_STEPS = 500


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProducerLiteConfig:
    """Minimal config with dynamic-adjustment hooks."""
    # Planning
    horizon: int = 18
    max_sources_per_lane: int = 12
    max_offensive_targets: int = 12
    max_defensive_targets: int = 4
    max_waves_per_turn: int = 6
    roi_threshold: float = 1.25
    # Separate, lower ROI bar for capturing NEUTRAL targets (board-saturation knob):
    # grabbing a neutral is pure upside/denial, so it shouldn't face the full trade
    # gate. None ⇒ neutrals use roi_threshold (base behaviour). Still budget/wave-capped.
    neutral_roi_threshold: float | None = None
    min_ships_to_launch: float = 4.0
    # Reinforcement risk (β)
    reinforce_size_beta: float = 2.2
    reinforce_eta_free: float = 3.0
    reinforce_eta_scale: float = 12.0
    # Hold gate (bet A): devalue captures we can't HOLD. Real-ladder replay
    # analysis shows we collapse from our peak (drop 33% vs winners' 8-18%) —
    # we grab planets that the enemy immediately retakes. This subtracts a
    # ship-unit penalty from a candidate's score when nearby enemy mass exceeds
    # the garrison we'd hold the target with post-capture (+ its production over
    # a hold window). 0.0 = off (base behaviour unchanged).
    hold_gate_weight: float = 0.0
    hold_window: float = 6.0
    # Right-sizing (user insight from top-10 replays): top players capture in
    # SMALLER waves — they send just enough to take a planet and keep the rest to
    # grab MORE planets in parallel, reaching a higher peak (the win correlate:
    # winners peak 20-22 planets vs our 13). We launch the FULL garrison at one
    # target, wasting ships that could fund a second capture. When enabled, we
    # add a second candidate tier sized to (defenders + capture_margin) so one
    # source can fund multiple captures via the multi-wave source budget.
    enable_right_size: bool = False
    capture_margin: float = 3.0
    # Value-weighted targeting (adopted from public 1224 bot): rank offensive
    # targets by tvw*production − proximity, so high-production planets make the
    # shortlist even if not nearest. 0.0 = pure proximity (base).
    target_value_weight: float = 0.0
    # Early-expansion push (research + replay: "production advantage wins; every
    # ship not heading to a planet is wasted"; top-10 out-open us 5.0 vs 4.2
    # planets@t30). For the first `early_expansion_turns` turns, lower the capture
    # bar + add waves/targets so we grab the production base FAST, then revert to
    # the consolidation config. 0 = off (base behaviour).
    early_expansion_turns: int = 0
    early_expansion_roi: float = 1.10
    early_expansion_min_ships: float = 3.0
    early_expansion_extra_waves: int = 2
    early_expansion_extra_targets: int = 4
    # Neutral mop-up (board-saturation fix): replay analysis shows we leave ~9-11
    # neutral planets uncaptured at game end — including prod-3/4/5 — while top-10
    # players saturate the board (~0-5 left, mostly prod-1). After the main attack
    # plan + regroup, spend ONLY spare ships (leftover beyond safe_drain defensive
    # commitments) to capture the highest-value reachable uncaptured neutral per
    # source. Sends spare-as-garrison (never strips defense). 0/off = base.
    enable_neutral_mopup: bool = False
    # Opponent-response scoring (bet A, principled): the flow projection assumes
    # the enemy launches NOTHING — so captures the enemy can cheaply retake still
    # score well, and we lose them (drop 33% from peak). We score each candidate
    # as a 2-launch set [my launch, enemy's likely counter to the same target],
    # using the EXACT combat projection (not a linear pad like the β-floor). The
    # enemy counter = opp_response_frac of the nearest enemy planet's garrison,
    # arriving at its natural ETA. Only used for SCORING; the executed action is
    # still just my launch. 0.0 = off.
    opp_response_frac: float = 0.0
    # Opponent-prediction injection (2-ply lookahead, 2026-06-18): the flow projection
    # ignores enemy NEW launches, so we make indefensible captures and under-defend
    # threatened planets (the real ladder loss mode: eliminated at ~9 planets). Fix:
    # before planning our turn, run THIS SAME planner from each opponent's seat to
    # predict their launches, inject them as in-flight fleets into the world-model,
    # recompute the garrison projection, then plan ours against it — so captures are
    # sized to hold vs the predicted response and reinforcement targets the planets
    # the enemy will actually hit. Unlike opp_response_frac (per-candidate scoring pad
    # that caused timidity), this changes the WORLD MODEL the whole plan sees. Costs
    # ~n_opp extra planner passes/turn. 0/off = base. Validatable head-to-head.
    enable_opp_prediction: bool = False
    # Learned candidate-score adjustment (2026-06-18): add a linear term over per-
    # candidate features to the heuristic score, with weights LEARNED to maximize
    # head-to-head winrate vs the MID25 champion (CMA-ES/Optuna, asymmetric objective
    # — not the symmetric self-play bias). Features (normalized): [target_prod/5,
    # is_neutral, is_defense, eta/H, enemy_mass/50, fleet_size/100]. Empty = off
    # (identical to base). The principled "beat the heuristic" learning attempt.
    score_feat_weights: tuple = ()
    # Indirect (positional) wealth (2026-06-18, mined from the public 1224 bot):
    # a target's value also reflects the wealth it UNLOCKS — sum over other planets of
    # prod/(dist+12), weighted by owner (friendly 0.35, neutral 0.9, enemy 1.25). Added
    # to the target-shortlist rank so we prefer capturing planets that open up the map /
    # give a forward base (the documented "reach/out-expand" win factor), not just the
    # nearest high-prod one. 0 = off (pure tvw*prod − proximity, base behaviour).
    indirect_wealth_weight: float = 0.0
    # Consolidation / "deathball" (cascade-to-zero fix): the do-nothing garrison
    # projection is self-defeating under attack — it predicts our pressured planets
    # fall, so _plan_regroup's still-mine destination gate refuses to reinforce them,
    # leftover ships sit idle on doomed peripheries, and we cascade to 0 (the
    # confirmed ladder loss mode vs concentrators). When our strength ratio vs the
    # leader is at/below `consolidate_ratio` (we're matched or losing), rally spare
    # ships onto our strongest owned planet (economic anchor) WITHOUT the still-mine
    # / pressure-gap gates — our own reinforcement is exactly what changes the
    # outcome. Replaces the regroup pass while triggered. 0/off = base behaviour.
    enable_consolidate: bool = False
    consolidate_ratio: float = 0.85
    # Endgame aggression (top-10 study): top-10 WINNERS ramp to ~4.3 launches/turn
    # in the late game with smaller fleets (send 87%) and more attacks (reinf 60%),
    # converting their economy into board control to close out; we stay flat at ~1.9
    # lpt, big fleets (96%), defensive (73% reinf) — we bank ships instead of pressing.
    # Our existing _adjust_config late ramp fires only when BEHIND; top-10 press even
    # when ahead. From `endgame_turn` on, add waves + lower the capture bar + shrink
    # min fleet, UNCONDITIONALLY (not just on deficit). 0 = off (base behaviour).
    endgame_turn: int = 0
    endgame_extra_waves: int = 0
    endgame_roi: float | None = None
    endgame_min_ships: float | None = None
    # Regroup
    enable_regroup: bool = True
    max_regroup_time: float = 7.0
    regroup_pressure_delta_min: float = 0.25
    max_regroup_sources_per_lane: int = 6
    max_regroup_targets_per_source: int = 7
    regroup_pressure_norm: str = "none"
    regroup_time_penalty_weight: float = 1e-3
    # Forward-eval policy search (2026-06-19, the top-10 differentiator). Instead of
    # executing the single greedy plan, generate one plan per named config variant,
    # project each onto a cloned movement model, and execute the one with the best
    # ship+production value at the search horizon. Empty = off (greedy, unchanged).
    # See orbit_lite/search.py. Variants: base/tempo/rightsize/aggressive/expand/defensive.
    search_ensemble: tuple = ()
    search_w_planets: float = 4.0
    search_horizon: int = 0  # 0 => use config.horizon for the eval projection
    search_reactive: bool = True  # inject opponent best-response into the eval projection


# ---------------------------------------------------------------------------
# Dynamic adjustment — single lightweight function
# ---------------------------------------------------------------------------

def _owner_strength(obs, prod: Tensor, player_count: int) -> Tensor:
    """Per-owner production + 2.5% ships as strength proxy. [player_count]"""
    dtype = prod.dtype
    device = prod.device
    strength = torch.zeros(int(player_count), dtype=dtype, device=device)
    owner = obs.owner_abs.to(device=device)
    alive = obs.alive.to(device=device)
    ships = obs.ships.to(device=device, dtype=dtype)
    prod_v = prod.to(device=device, dtype=dtype)
    for oid in range(int(player_count)):
        mask = alive & (owner == oid)
        if bool(mask.any()):
            strength[oid] = prod_v[mask].sum() + 0.025 * ships[mask].sum()
    return strength


def _adjust_config(
    config: ProducerLiteConfig,
    *,
    obs,
    prod: Tensor,
    step: int,
    player_count: int,
) -> ProducerLiteConfig:
    """Continuous dynamic adjustment based on game state.

    Two knobs:
      1. Strength-ratio → ROI / waves (continuous, not tiered)
      2. Time remaining  → suppress late arrivals + devalue late neutrals
         (applied later in candidate scoring)
    No hard thresholds, no phase switches — smooth interpolation.
    """
    pid = int(obs.player_id)
    strength = _owner_strength(obs, prod, int(player_count))
    if pid < 0 or pid >= int(player_count) or strength.numel() == 0:
        return config

    # --- Early-expansion push (production-advantage opening) ---
    # Grab the production base fast in the opening, then fall through to the
    # normal ratio/time logic for the consolidation phase.
    et = int(getattr(config, "early_expansion_turns", 0))
    if et > 0 and int(step) < et:
        config = replace(
            config,
            roi_threshold=min(float(config.roi_threshold), float(config.early_expansion_roi)),
            min_ships_to_launch=min(float(config.min_ships_to_launch),
                                    float(config.early_expansion_min_ships)),
            max_waves_per_turn=int(config.max_waves_per_turn) + int(config.early_expansion_extra_waves),
            max_offensive_targets=int(config.max_offensive_targets) + int(config.early_expansion_extra_targets),
        )

    my = float(strength[pid].item())
    leader = float(strength.max().item())
    ratio = my / max(leader, 1e-6)  # my_strength / leader_strength

    # --- ROI: continuous ramp ---
    #   ratio >= 1.0  → no change (we are leading)
    #   ratio = 0.80  → ROI - 0.05
    #   ratio = 0.50  → ROI - 0.15
    #   ratio = 0.30  → ROI - 0.25
    if ratio < 1.0:
        # deficit in [0, 1]: 0 = even, 1 = we have nothing
        deficit = 1.0 - ratio
        roi_drop = 0.25 * deficit * deficit  # quadratic: small deficit → small drop
        new_roi = max(1.10, float(config.roi_threshold) - roi_drop)
        # Late-game extra push: after step 350, if still behind, drop more
        remaining = TOTAL_STEPS - int(step)
        if remaining < 150 and ratio < 0.90:
            time_urgency = (150 - remaining) / 150.0  # 0→1 as game ends
            new_roi = max(1.10, new_roi - 0.10 * time_urgency * deficit)
        config = replace(config, roi_threshold=new_roi)

    # --- Waves: one extra wave when behind or in late game ---
    base_waves = int(config.max_waves_per_turn)
    if ratio < 0.70:
        base_waves = min(7, base_waves + 1)
    remaining = TOTAL_STEPS - int(step)
    if remaining < 100 and ratio < 0.95:
        base_waves = min(7, base_waves + 1)
    config = replace(config, max_waves_per_turn=base_waves)

    # --- Endgame aggression (time-triggered, NOT deficit-gated) ---
    # Top-10 winners blitz late regardless of lead; press economy into board control.
    egt = int(getattr(config, "endgame_turn", 0))
    if egt > 0 and int(step) >= egt:
        repl = dict(max_waves_per_turn=min(12, int(config.max_waves_per_turn)
                                           + int(config.endgame_extra_waves)))
        if config.endgame_roi is not None:
            repl["roi_threshold"] = min(float(config.roi_threshold), float(config.endgame_roi))
        if config.endgame_min_ships is not None:
            repl["min_ships_to_launch"] = min(float(config.min_ships_to_launch),
                                              float(config.endgame_min_ships))
        config = replace(config, **repl)

    return config


# ---------------------------------------------------------------------------
# Movement + pressure helpers
# ---------------------------------------------------------------------------

def _movement_config(config: ProducerLiteConfig, *, player_count: int) -> MovementConfig:
    return MovementConfig(
        movement_horizon=int(config.horizon),
        drift_epsilon=1e-3,
        track_fleets=True,
        player_count=int(player_count),
        max_tracked_fleets=128,
    )


def cheap_enemy_pressure(obs, cache, *, horizon: float, player_id: int) -> Tensor:
    """Distance-decayed reachable enemy mass per planet — [P]."""
    P = int(obs.P)
    device = obs.device
    dtype = obs.ships.dtype
    if P == 0:
        return torch.zeros(P, dtype=dtype, device=device)
    d0 = cache.cross_dist[0].to(dtype)
    ships = obs.ships.to(dtype)
    speeds = fleet_speed(ships.clamp(min=1e-6))
    reach_dist = (speeds.view(P, 1) * float(horizon)).clamp(min=1e-6)
    enemy = obs.alive & (obs.owner_abs >= 0) & (obs.owner_abs != int(player_id))
    eye = torch.eye(P, device=device, dtype=torch.bool)
    valid = enemy.view(P, 1) & obs.alive.view(1, P) & ~eye
    decay = (1.0 - d0 / reach_dist).clamp(min=0.0)
    contrib = torch.where(valid, ships.view(P, 1) * decay, torch.zeros_like(decay))
    return contrib.sum(dim=0)


# ---------------------------------------------------------------------------
# Late-game candidate suppression
# ---------------------------------------------------------------------------

def _suppress_late_candidates(
    *,
    score: Tensor,
    obs,
    target_idx: Tensor,
    cand_tgt_short: Tensor,
    cand_is_def: Tensor,
    cand_eta: Tensor,
    step: int,
    player_id: int,
) -> Tensor:
    """Suppress attacks that arrive too late; devalue late neutral captures."""
    remaining = TOTAL_STEPS - int(step)
    # Only activate in last 120 turns
    if remaining > 120:
        return score
    P = int(obs.P)
    if P <= 0 or score.numel() == 0:
        return score
    device = score.device
    dtype = score.dtype
    pid = int(player_id)
    tgt_abs = target_idx[cand_tgt_short].clamp(0, P - 1)
    tgt_owner = obs.owner_abs.to(device=device)[tgt_abs].long()
    eta = cand_eta.reshape(score.shape).to(device=device, dtype=dtype)

    is_neutral = tgt_owner < 0
    is_enemy = (tgt_owner >= 0) & (tgt_owner != pid) & (~cand_is_def)

    # Too late to matter
    neutral_margin = max(1.0, float(remaining) - 8.0)
    enemy_margin = max(1.0, float(remaining) - 4.0)
    too_late = (is_neutral & (eta > neutral_margin)) | (is_enemy & (eta > enemy_margin))

    # Late neutrals depreciate — fewer turns to repay launch cost
    neutral_factor = ((float(remaining) - eta) / max(1.0, 80.0)).clamp(min=0.20, max=1.0)
    score = torch.where(is_neutral, score * neutral_factor, score)
    return torch.where(too_late, torch.full_like(score, float("-inf")), score)


# ---------------------------------------------------------------------------
# Hold gate (bet A) — devalue captures we can't keep
# ---------------------------------------------------------------------------

def _hold_gate(
    *,
    score: Tensor,          # [C] candidate scores (C = S*T, one size tier)
    sizes: Tensor,          # [S, T] ships sent
    floor_at_arr: Tensor,   # [S, T] defenders to clear at arrival
    enemy_mass_t: Tensor,   # [T] reachable enemy mass at the target
    prod_t: Tensor,         # [T] target production
    target_is_mine: Tensor, # [T] bool — reinforcement, never devalued
    weight: float,
    hold_window: float,
) -> Tensor:
    """Subtract a ship-unit penalty for captures the enemy can likely retake.

    post_garrison = ships landing − defenders cleared (what I'd hold the planet
    with). buffer = production over a hold window. shortfall = reachable enemy
    mass − (post_garrison + buffer). A positive shortfall means the target is
    under-defended against nearby enemy strength → likely to flip back → its
    score is reduced by ``weight * shortfall`` (competitive_score is already in
    net-ship-delta units, so the subtraction is dimensionally consistent).
    Reinforcements (target already mine) are never penalised.
    """
    if weight <= 0.0:
        return score
    S, T = sizes.shape
    post_garrison = (sizes - floor_at_arr).clamp(min=0.0)             # [S, T]
    buffer = prod_t.view(1, T) * float(hold_window)                   # [1, T]
    shortfall = (enemy_mass_t.view(1, T) - post_garrison - buffer).clamp(min=0.0)
    shortfall = torch.where(target_is_mine.view(1, T), torch.zeros_like(shortfall), shortfall)
    penalty = float(weight) * shortfall                              # [S, T]
    return score - penalty.reshape(-1)


def _estimate_opp_response(obs, cache, *, target_idx, player_id, frac, dtype):
    """Per-target estimate of the enemy's most likely counter-launch.

    For each target t, find the nearest enemy-owned planet e; the enemy commits
    ``frac`` of e's garrison toward t, arriving at the natural travel ETA. Returns
    (src_slot[T], ships[T], eta[T], owner[T], valid[T]) — angle is irrelevant to
    the flow projection. Models contest/retake of t WITHOUT a linear pad.
    """
    P = int(obs.P)
    device = obs.device
    T = int(target_idx.shape[0])
    pid = int(player_id)
    d0 = cache.cross_dist[0].to(dtype)                              # [P, P]
    enemy = (obs.alive & (obs.owner_abs >= 0) & (obs.owner_abs != pid))  # [P]
    tgt = target_idx.clamp(0, P - 1)
    # distance from every planet to each target: [P, T]
    d_to_t = d0[:, tgt]
    big = torch.full_like(d_to_t, float("inf"))
    d_enemy = torch.where(enemy.view(P, 1), d_to_t, big)           # [P, T]
    # nearest enemy planet per target
    nearest = d_enemy.argmin(dim=0)                                # [T]
    has_enemy = torch.isfinite(d_enemy.gather(0, nearest.view(1, T)).squeeze(0))
    e_ships = obs.ships.to(dtype)[nearest]                         # [T]
    e_owner = obs.owner_abs[nearest].to(torch.long)               # [T]
    e_dist = d0[nearest, tgt]                                      # [T]
    speed = fleet_speed((frac * e_ships).clamp(min=1.0))           # [T]
    e_eta = (e_dist / speed.clamp(min=1e-6)).ceil().clamp(min=1.0) # [T]
    e_send = (frac * e_ships).floor().clamp(min=0.0)
    valid = has_enemy & (e_send > 0.0)
    return nearest, e_send, e_eta, e_owner, valid


# ---------------------------------------------------------------------------
# Core planner
# ---------------------------------------------------------------------------

def plan_lite_waves(
    *,
    movement: PlanetMovement,
    obs,
    obs_tensors: dict,
    cache,
    garrison_status,
    prod: Tensor,
    alive_by_step: Tensor,
    config: ProducerLiteConfig,
    player_count: int,
):
    """Single-size attack planner + regroup. One candidate per (source, target)."""
    P = obs.P
    device = obs.device
    dtype = obs.ships.dtype
    pid = int(obs.player_id)
    step = int(obs_tensors["step"].reshape(-1)[0].item())

    H_axis = int(garrison_status.ships.shape[-1])
    H = max(H_axis - 1, 0)
    K_eta = max(1, min(int(config.horizon), H))
    W = max(1, int(config.max_waves_per_turn))

    source_mask = obs.owned & obs.alive & (obs.ships >= float(config.min_ships_to_launch))
    if not bool(source_mask.any()):
        return _empty_entries(device, dtype)

    S_cap = max(1, min(int(config.max_sources_per_lane), P))
    source_idx, source_exists = _candidate_indices(obs.ships, source_mask, S_cap)
    target_idx, target_exists = build_target_shortlist(
        obs, obs_tensors, garrison_status, cache,
        config=config, K_eta=K_eta, H=H, prod=prod, source_mask=source_mask,
    )
    if not bool(target_exists.any()):
        return _empty_entries(device, dtype)
    S = int(source_idx.shape[0])
    T = int(target_idx.shape[0])
    target_is_mine = obs.owned[target_idx.clamp(0, P - 1)]
    _tgt_owner = obs.owner_abs[target_idx.clamp(0, P - 1)]
    target_is_enemy = (_tgt_owner >= 0) & (_tgt_owner != float(pid))
    target_is_neutral = _tgt_owner < 0

    source_ships = obs.ships[source_idx.clamp(0, P - 1)].to(dtype)
    H_eff = torch.full((), float(H), dtype=dtype, device=device)
    drain = safe_drain(
        garrison_status, source_idx=source_idx, source_ships=source_ships,
        H_eff=H_eff, player_id=pid,
    )

    eta_cap = torch.full((T,), float(K_eta), dtype=dtype, device=device)

    # Enemy pressure — reused for β floor and regroup
    beta = float(config.reinforce_size_beta)
    enemy_mass = (
        cheap_enemy_pressure(obs, cache, horizon=float(K_eta), player_id=pid)
        if beta > 0.0 or bool(config.enable_regroup) else None
    )

    # Reinforcement risk floor
    reinforcement = None
    if beta > 0.0:
        enemy_mass_t = enemy_mass[target_idx.clamp(0, P - 1)]
        k_arange = torch.arange(1, K_eta + 1, device=device, dtype=dtype)
        rho = reinforcement_timing_factor(
            k_arange, eta_free=float(config.reinforce_eta_free),
            eta_scale=float(config.reinforce_eta_scale),
        )
        reinforcement = beta * rho.view(1, K_eta) * enemy_mass_t.view(T, 1)
    floor = capture_floor(
        garrison_status, target_idx=target_idx, k_max=K_eta,
        capture_overhead=1.0, player_id=pid,
        reinforcement=reinforcement,
    )
    K = int(floor.shape[-1])
    src_neq_tgt = source_idx.view(S, 1) != target_idx.view(1, T)
    em_t = (enemy_mass[target_idx.clamp(0, P - 1)] if enemy_mass is not None else None)
    prod_t = prod[target_idx.clamp(0, P - 1)]

    # Opponent-response: per-target estimate of the enemy's likely counter-launch.
    opp_frac = float(config.opp_response_frac)
    opp_resp = None
    if opp_frac > 0.0:
        opp_resp = _estimate_opp_response(
            obs, cache, target_idx=target_idx, player_id=pid, frac=opp_frac, dtype=dtype)

    def _build(sizes):
        """Build scored [S*T] candidates for one fleet-size tier. Returns the
        cand_* arrays + score + per-cell floor_at_arr."""
        sizes_c = sizes.floor().clamp(min=1.0)
        active = reachable_mask(
            movement, source_idx=source_idx, target_idx=target_idx,
            fleet_sizes=sizes_c.unsqueeze(-1), eta_cap=eta_cap,
        ).squeeze(-1)
        aim = intercept_angle(
            movement, source_idx.unsqueeze(1), target_idx.unsqueeze(0), sizes_c, active=active,
        )
        angle = aim["angle"]; eta = aim["eta"]
        viable = aim["viable"] & (eta <= eta_cap.view(1, T))
        if K > 0:
            k_arr = (eta.clamp(min=1.0, max=float(K)).ceil().long() - 1).clamp(0, K - 1)
            f_arr = floor.unsqueeze(0).expand(S, T, K).gather(-1, k_arr.unsqueeze(-1)).squeeze(-1)
        else:
            f_arr = torch.ones(S, T, dtype=dtype, device=device)
        valid = (
            viable & (sizes_c >= f_arr) & (sizes_c >= float(config.min_ships_to_launch))
            & src_neq_tgt & source_exists.view(S, 1) & target_exists.view(1, T)
        )
        C = S * T
        c_src = source_idx.view(S, 1).expand(S, T).reshape(C, 1)
        c_tgt_slot = target_idx.view(1, T).expand(S, T).reshape(C)
        c_tgt_short = torch.arange(T, device=device).view(1, T).expand(S, T).reshape(C)
        c_send = torch.where(valid, sizes_c, torch.zeros_like(sizes_c)).reshape(C, 1)
        c_angle = angle.reshape(C, 1)
        c_eta = torch.where(valid, eta, torch.ones_like(eta)).reshape(C, 1)
        c_active = valid.reshape(C, 1)
        c_valid = valid.reshape(C)
        c_is_def = target_is_mine[c_tgt_short]
        c_is_neutral = target_is_neutral[c_tgt_short]
        if opp_resp is None:
            launches = make_launch_set(
                source_slots=c_src, target_slots=c_tgt_slot.unsqueeze(-1).expand(C, 1),
                ships=c_send, eta=c_eta, valid=c_active & c_valid.unsqueeze(-1), player_id=pid,
            )
        else:
            # L=2: [my launch (owner=pid), enemy counter to the same target].
            o_src, o_send, o_eta, o_owner, o_valid = opp_resp
            sh = c_tgt_short
            my_src = c_src.squeeze(-1)                                   # [C]
            my_active = (c_active.squeeze(-1) & c_valid)
            src2 = torch.stack([my_src, o_src[sh]], dim=-1)              # [C, 2]
            tgt2 = torch.stack([c_tgt_slot, c_tgt_slot], dim=-1)
            ships2 = torch.stack([c_send.squeeze(-1), o_send[sh]], dim=-1)
            eta2 = torch.stack([c_eta.squeeze(-1), o_eta[sh].to(dtype)], dim=-1)
            owner2 = torch.stack([torch.full_like(my_src, pid), o_owner[sh]], dim=-1)
            # Only model enemy counter on ENEMY-owned targets — neutrals far from
            # the enemy aren't contested, and phantom-contesting them makes the
            # bot too timid to expand (kills the economy).
            opp_leg = o_valid[sh] & my_active & target_is_enemy[sh]
            valid2 = torch.stack([my_active, opp_leg], dim=-1)
            launches = LaunchSet(source_slots=src2, target_slots=tgt2, ships=ships2,
                                 eta=eta2, owner=owner2, valid=valid2)
        sc = score_candidates(
            garrison_status, prod=prod, alive_by_step=alive_by_step,
            player_count=int(player_count), launches=launches, player_id=pid,
        )
        if float(config.hold_gate_weight) > 0.0 and em_t is not None:
            sc = _hold_gate(
                score=sc, sizes=sizes_c, floor_at_arr=f_arr, enemy_mass_t=em_t, prod_t=prod_t,
                target_is_mine=target_is_mine, weight=float(config.hold_gate_weight),
                hold_window=float(config.hold_window),
            )
        sc = _suppress_late_candidates(
            score=sc, obs=obs, target_idx=target_idx, cand_tgt_short=c_tgt_short,
            cand_is_def=c_is_def, cand_eta=c_eta, step=int(step), player_id=pid,
        )
        fw = getattr(config, "score_feat_weights", ())
        if fw:
            C2 = c_tgt_short.shape[0]
            sh = c_tgt_short
            f_prod = prod_t[sh].to(dtype) / 5.0
            f_neu = c_is_neutral.to(dtype)
            f_def = c_is_def.to(dtype)
            f_eta = c_eta.reshape(C2) / max(float(K), 1.0)
            f_em = (em_t[sh].to(dtype) / 50.0) if em_t is not None else torch.zeros(C2, dtype=dtype, device=device)
            f_size = sizes_c.reshape(C2) / 100.0
            feats = torch.stack([f_prod, f_neu, f_def, f_eta, f_em, f_size], dim=-1)  # [C,6]
            w = torch.tensor(tuple(fw)[:6], dtype=dtype, device=device)
            if w.numel() < 6:
                w = torch.cat([w, torch.zeros(6 - w.numel(), dtype=dtype, device=device)])
            sc = sc + (feats * w).sum(-1)
        sc = torch.where(c_valid, sc, torch.full_like(sc, float("-inf")))
        return dict(src=c_src, send=c_send, angle=c_angle, eta=c_eta, active=c_active,
                    tgt_slot=c_tgt_slot, tgt_short=c_tgt_short, is_def=c_is_def,
                    is_neutral=c_is_neutral, valid=c_valid, score=sc, floor=f_arr)

    drain_st = drain.view(S, 1).expand(S, T)
    tiers = [_build(drain_st)]  # tier 1: full garrison drain (base behaviour)
    if bool(config.enable_right_size):
        # tier 2: send just enough to clear defenders + a margin, so the source
        # keeps ships to fund more captures in the same turn (higher peak).
        right = torch.minimum(drain_st, tiers[0]["floor"] + float(config.capture_margin))
        # only meaningfully smaller than full drain → otherwise it duplicates tier 1
        if bool((right < drain_st - 0.5).any()):
            tiers.append(_build(right))

    if len(tiers) == 1:
        t0 = tiers[0]
        cand_src, cand_send, cand_angle, cand_eta, cand_active = (
            t0["src"], t0["send"], t0["angle"], t0["eta"], t0["active"])
        cand_tgt_slot, cand_tgt_short, cand_is_def, score = (
            t0["tgt_slot"], t0["tgt_short"], t0["is_def"], t0["score"])
        cand_is_neutral = t0["is_neutral"]
    else:
        cand_src = torch.cat([t["src"] for t in tiers], dim=0)
        cand_send = torch.cat([t["send"] for t in tiers], dim=0)
        cand_angle = torch.cat([t["angle"] for t in tiers], dim=0)
        cand_eta = torch.cat([t["eta"] for t in tiers], dim=0)
        cand_active = torch.cat([t["active"] for t in tiers], dim=0)
        cand_tgt_slot = torch.cat([t["tgt_slot"] for t in tiers], dim=0)
        cand_tgt_short = torch.cat([t["tgt_short"] for t in tiers], dim=0)
        cand_is_def = torch.cat([t["is_def"] for t in tiers], dim=0)
        cand_is_neutral = torch.cat([t["is_neutral"] for t in tiers], dim=0)
        score = torch.cat([t["score"] for t in tiers], dim=0)

    wave_entries, leftover = _greedy_select(
        P=P, W=W, device=device, dtype=dtype, score=score,
        cand_src=cand_src, cand_send=cand_send, cand_angle=cand_angle, cand_eta=cand_eta,
        cand_active=cand_active, cand_tgt_slot=cand_tgt_slot, cand_tgt_short=cand_tgt_short,
        cand_is_def=cand_is_def, source_budget=obs.ships.to(dtype).clone(),
        target_exists=target_exists, roi_threshold=float(config.roi_threshold),
        cand_is_neutral=cand_is_neutral,
        neutral_roi_threshold=getattr(config, "neutral_roi_threshold", None),
    )

    mopup_entries = None
    if bool(getattr(config, "enable_neutral_mopup", False)):
        mopup_entries, leftover = _plan_neutral_mopup(
            movement=movement, obs=obs, obs_tensors=obs_tensors,
            garrison_status=garrison_status, cache=cache, leftover=leftover,
            original_ships=obs.ships.to(dtype), prod=prod, config=config, H=H, K_eta=K_eta,
        )

    # Consolidation trigger: when matched/losing, rally spare ships onto our
    # strongest planet (deathball) instead of the pressure-gradient regroup whose
    # still-mine gate goes inert in a cascade. Gated on strength ratio vs leader.
    consolidating = False
    if bool(getattr(config, "enable_consolidate", False)):
        strength = _owner_strength(obs, prod, int(player_count))
        if pid >= 0 and pid < int(player_count) and strength.numel() > 0:
            ratio = float(strength[pid].item()) / max(float(strength.max().item()), 1e-6)
            consolidating = ratio <= float(config.consolidate_ratio)

    if not bool(config.enable_regroup) and not consolidating:
        parts = [wave_entries] + ([mopup_entries] if mopup_entries is not None else [])
        return concat_launch_entries(parts) if len(parts) > 1 else wave_entries

    if consolidating:
        tail_entries = _plan_consolidate(
            movement=movement, obs=obs, obs_tensors=obs_tensors, garrison_status=garrison_status,
            leftover=leftover, original_ships=obs.ships.to(dtype), prod=prod, config=config, H=H,
        )
    else:
        tail_entries = _plan_regroup(
            movement=movement, obs=obs, obs_tensors=obs_tensors, garrison_status=garrison_status,
            leftover=leftover, original_ships=obs.ships.to(dtype), pressure=enemy_mass,
            config=config, H=H,
        )
    parts = [wave_entries] + ([mopup_entries] if mopup_entries is not None else []) + [tail_entries]
    return concat_launch_entries(parts)


# ---------------------------------------------------------------------------
# Turn pipeline
# ---------------------------------------------------------------------------

def _predict_opponent_arrivals(*, movement, obs_tensors, cache, base_status, prod,
                               alive_by_step, config, player_count, our_pid, H):
    """2-ply lookahead: predict each opponent's launches (run this planner from their
    seat) and inject them as in-flight fleets into a throwaway movement, returning an
    AUGMENTED garrison projection. The cached `movement` is left untouched (fleet
    tracking continuity); we only read it for geometry. Returns the augmented status,
    or None if no opponents / nothing predicted."""
    owner_abs = obs_tensors["planets"][..., 1]
    alive_owners = owner_abs[(owner_abs >= 0)].unique().tolist()
    opps = [int(o) for o in alive_owners if int(o) != int(our_pid)]
    if not opps:
        return None
    pred_mv = ensure_planet_movement(
        obs_tensors=obs_tensors,
        expected_cfg=_movement_config(config, player_count=int(player_count)),
        cached_movement=None,
    )
    injected = False
    for opp in opps:
        obs_o = parse_obs(obs_tensors, player_id=opp)
        ent_o = plan_lite_waves(
            movement=movement, obs=obs_o, obs_tensors=obs_tensors, cache=cache,
            garrison_status=base_status, prod=prod, alive_by_step=alive_by_step,
            config=config, player_count=int(player_count),
        )
        launch_o = infer_planned_launches_from_entries(
            obs_tensors=obs_tensors, movement=movement, entries=ent_o, player_id=int(opp),
        )
        if bool(launch_o.valid.any()):
            pred_mv.record_fleet_arrivals(
                target_slots=launch_o.target_slots, owner_ids=int(opp),
                ships=launch_o.ships, eta=launch_o.eta_turns, valid=launch_o.valid,
            )
            injected = True
    if not injected:
        return None
    return pred_mv.garrison_status(max_horizon=H)


_VNET = None
_VALUE_PORTFOLIO = []   # list[ProducerLiteConfig]; if set, run_turn picks the policy whose H-projected state scores highest under the learned value net
_VALUE_V2 = False       # if True, use reactive projection (opponent best-response) + learned net + margin-pref for policy[0]
_VALUE_MARGIN = 0.02    # only switch away from policy[0] if an alternative beats it by > this learned-value margin


def _value_net_forward(feats_list):
    global _VNET
    if _VNET is None:
        import json as _json, sys as _sys
        cands = []
        try:
            cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "value_net.json"))
        except NameError:
            pass  # __file__ undefined in the Kaggle agent exec context
        # Robust: locate via an imported orbit_lite submodule's file (the bot dir is
        # the parent of the orbit_lite package). Works even when __file__/sys.path don't.
        try:
            _m = _sys.modules.get(parse_obs.__module__)
            if _m is not None and getattr(_m, "__file__", None):
                _botdir = os.path.dirname(os.path.dirname(os.path.abspath(_m.__file__)))
                cands.append(os.path.join(_botdir, "value_net.json"))
        except Exception:
            pass
        for _d in _sys.path:
            try:
                cands.append(os.path.join(_d, "value_net.json"))
            except Exception:
                pass
        cands.append("value_net.json")
        path = next((c for c in cands if os.path.exists(c)), cands[-1])
        _VNET = _json.load(open(path))
    x = torch.tensor(feats_list, dtype=torch.float32)
    layers = _VNET["layers"]
    for i, layer in enumerate(layers):
        W = torch.tensor(layer["W"], dtype=torch.float32)
        b = torch.tensor(layer["b"], dtype=torch.float32)
        x = x @ W.t() + b
        if i < len(layers) - 1:
            x = torch.relu(x)
    return float(torch.sigmoid(x).reshape(-1)[0])


def _features_from_projection(proj, planet_prod, our_pid, nseats, step, H):
    """22 features (matching gen_value_data.feats) from the projected garrison state at
    horizon H — used to score a candidate policy's outcome with the value net."""
    owner = proj.owner[..., H].reshape(-1)            # [P] projected owner at H
    ships = proj.ships[..., H].reshape(-1).clamp(min=0.0)
    prod = planet_prod.reshape(-1)
    me = owner == int(our_pid)
    neu = owner < 0
    my_pl = float(me.sum()); my_sh = float(ships[me].sum()); my_pr = float(prod[me].sum())
    opp_pl = opp_sh = opp_pr = 0.0
    for o in range(nseats):
        if o == int(our_pid):
            continue
        m = owner == o
        opp_pl = max(opp_pl, float(m.sum())); opp_sh = max(opp_sh, float(ships[m].sum()))
        opp_pr = max(opp_pr, float(prod[m].sum()))
    tot_pl = float((owner >= 0).sum())
    my_max = float(ships[me].max()) if bool(me.any()) else 0.0
    return [
        step / 500.0, (500.0 - step) / 500.0, float(nseats) / 4.0,
        my_pl / 20.0, opp_pl / 20.0, float(neu.sum()) / 20.0, (my_pl - opp_pl) / 20.0,
        my_pl / max(tot_pl, 1.0), my_sh / 500.0, opp_sh / 500.0,
        my_sh / max(my_sh + opp_sh, 1.0), (my_sh - opp_sh) / 500.0,
        my_pr / 50.0, opp_pr / 50.0, (my_pr - opp_pr) / 50.0,
        my_pr / max(my_pr + opp_pr, 1.0), my_sh / 500.0, my_max / 300.0,
        0.0, 0.0, float(my_pl > opp_pl), float(my_pr > opp_pr),
    ]


def _value_guided_action(obs_tensors, *, player_count, memory):
    """Run each portfolio policy, project its plan H turns, score the projected state
    with the learned value net, execute the highest-scoring policy's plan."""
    obs0 = parse_obs(obs_tensors)
    step = int(obs_tensors["step"].reshape(-1)[0].item())
    nseats = int(player_count)
    best_v, best_entries, best_payload = -1.0, None, None
    planet_ids = obs_tensors["planets"][..., 0].long()
    for cfg0 in _VALUE_PORTFOLIO:
        cfg = _adjust_config(cfg0, obs=obs0, prod=None, step=step, player_count=nseats) if False else cfg0
        mv = ensure_planet_movement(obs_tensors=obs_tensors,
                                    expected_cfg=_movement_config(cfg, player_count=nseats),
                                    cached_movement=None)
        obs = parse_obs(obs_tensors)
        cfg = _adjust_config(cfg, obs=obs, prod=mv.planet_prod, step=step, player_count=nseats)
        cache = build_distance_cache(mv, max_k=int(cfg.horizon))
        H = int(cfg.horizon)
        status = mv.garrison_status(max_horizon=H)
        entries = plan_lite_waves(movement=mv, obs=obs, obs_tensors=obs_tensors, cache=cache,
                                  garrison_status=status, prod=mv.planet_prod,
                                  alive_by_step=mv.alive_by_step[: H + 1], config=cfg, player_count=nseats)
        launches = infer_planned_launches_from_entries(obs_tensors=obs_tensors, movement=mv,
                                                       entries=entries, player_id=int(obs.player_id))
        if bool(launches.valid.any()):
            mv.record_fleet_arrivals(target_slots=launches.target_slots, owner_ids=int(obs.player_id),
                                     ships=launches.ships, eta=launches.eta_turns, valid=launches.valid)
        proj = mv.garrison_status(max_horizon=H)
        feats = _features_from_projection(proj, mv.planet_prod, int(obs.player_id), nseats, step, H)
        v = _value_net_forward(feats)
        if v > best_v:
            best_v = v
            best_entries = disambiguate_duplicate_launches(entries)
            best_payload = entries_to_sparse_payload(best_entries, planet_ids=planet_ids)
    return best_payload if best_payload is not None else empty_action_row(obs_tensors["planets"].device)


def _project_reactive_value(*, movement, obs_tensors, entries, base_cache, config,
                            player_count, our_pid, eval_H, w_planets, opps, reactive):
    """Clone movement, inject MY plan, optionally inject each opponent's best
    response to it (so over-extensions the enemy retakes score LOW), read value@H."""
    import copy as _copy
    from orbit_lite.search import board_value
    mv = _copy.deepcopy(movement)
    my_l = infer_planned_launches_from_entries(
        obs_tensors=obs_tensors, movement=mv, entries=entries, player_id=int(our_pid))
    mv.record_fleet_arrivals(target_slots=my_l.target_slots, owner_ids=int(our_pid),
                             ships=my_l.ships, eta=my_l.eta_turns, valid=my_l.valid)
    if reactive and opps:
        opp_status = mv.garrison_status(max_horizon=eval_H)
        opp_alive = mv.alive_by_step[: eval_H + 1]
        for opp in opps:
            obs_o = parse_obs(obs_tensors, player_id=int(opp))
            ent_o = plan_lite_waves(
                movement=mv, obs=obs_o, obs_tensors=obs_tensors, cache=base_cache,
                garrison_status=opp_status, prod=mv.planet_prod,
                alive_by_step=opp_alive, config=config, player_count=int(player_count))
            l_o = infer_planned_launches_from_entries(
                obs_tensors=obs_tensors, movement=mv, entries=ent_o, player_id=int(opp))
            if bool(l_o.valid.any()):
                mv.record_fleet_arrivals(target_slots=l_o.target_slots, owner_ids=int(opp),
                                         ships=l_o.ships, eta=l_o.eta_turns, valid=l_o.valid)
    return board_value(mv, int(our_pid), int(eval_H), w_planets=float(w_planets))


def _search_plan(*, movement, obs, obs_tensors, base_cache, base_status, config,
                 player_count: int, our_pid: int, H: int):
    """Forward-eval policy search: generate one plan per ensemble config variant,
    project each (with the opponent's reactive best-response) onto a cloned movement
    model, return the highest-value plan's entries. Greedy planning on the shared
    movement is read-only; eval clones."""
    from orbit_lite.search import ensemble_configs
    variants = ensemble_configs(config, tuple(config.search_ensemble))
    eval_H = int(config.search_horizon) or H
    eval_H = min(eval_H, int(movement.movement_horizon))
    w_pl = float(config.search_w_planets)
    reactive = bool(getattr(config, "search_reactive", True))
    owner_abs = obs_tensors["planets"][..., 1]
    alive_owners = owner_abs[(owner_abs >= 0)].unique().tolist()
    opps = [int(o) for o in alive_owners if int(o) != int(our_pid)]
    best_entries, best_val = None, float("-inf")
    for name, vcfg in variants.items():
        vH = int(vcfg.horizon)
        if vH == H:
            vcache, vstatus = base_cache, base_status
        else:
            vcache = build_distance_cache(movement, max_k=vH)
            vstatus = movement.garrison_status(max_horizon=vH)
        valive = movement.alive_by_step[: vH + 1]
        entries = plan_lite_waves(
            movement=movement, obs=obs, obs_tensors=obs_tensors, cache=vcache,
            garrison_status=vstatus, prod=movement.planet_prod,
            alive_by_step=valive, config=vcfg, player_count=int(player_count),
        )
        val = _project_reactive_value(
            movement=movement, obs_tensors=obs_tensors, entries=entries,
            base_cache=base_cache, config=config, player_count=player_count,
            our_pid=our_pid, eval_H=eval_H, w_planets=w_pl, opps=opps, reactive=reactive)
        if val > best_val:
            best_val, best_entries = val, entries
    if best_entries is None:  # empty ensemble safety => fall back to greedy
        best_entries = plan_lite_waves(
            movement=movement, obs=obs, obs_tensors=obs_tensors, cache=base_cache,
            garrison_status=base_status, prod=movement.planet_prod,
            alive_by_step=movement.alive_by_step[: H + 1], config=config,
            player_count=int(player_count),
        )
    return best_entries


def _value_guided_action_v2(obs_tensors, *, player_count, memory):
    """Reactive value search: for each portfolio policy, project its plan H turns WITH
    each opponent's best-response (so over-extensions the enemy retakes score LOW), then
    score the resulting state with the LEARNED value net. Policy[0] is the trusted base
    (mid25); only switch to an alternative if it beats the base by > _VALUE_MARGIN."""
    import copy as _copy
    step = int(obs_tensors["step"].reshape(-1)[0].item())
    nseats = int(player_count)
    planet_ids = obs_tensors["planets"][..., 0].long()
    owner_abs = obs_tensors["planets"][..., 1]
    pid0 = int(parse_obs(obs_tensors).player_id)
    opps = [int(o) for o in owner_abs[(owner_abs >= 0)].unique().tolist() if int(o) != pid0]
    # Build the movement model ONCE per turn from the cross-turn cache (like the normal
    # path) so in-flight fleet tracking is accurate; share it read-only across policies.
    base_cfg = _VALUE_PORTFOLIO[0]
    mv = ensure_planet_movement(obs_tensors=obs_tensors,
                                expected_cfg=_movement_config(base_cfg, player_count=nseats),
                                cached_movement=getattr(memory, "movement", None))
    memory.movement = mv
    base_v, base_payload = None, None
    best_v, best_payload, best_is_base = -1e9, None, True
    for idx, cfg0 in enumerate(_VALUE_PORTFOLIO):
        obs = parse_obs(obs_tensors)
        cfg = _adjust_config(cfg0, obs=obs, prod=mv.planet_prod, step=step, player_count=nseats)
        cache = build_distance_cache(mv, max_k=int(cfg.horizon))
        H = int(cfg.horizon)
        status = mv.garrison_status(max_horizon=H)
        entries = plan_lite_waves(movement=mv, obs=obs, obs_tensors=obs_tensors, cache=cache,
                                  garrison_status=status, prod=mv.planet_prod,
                                  alive_by_step=mv.alive_by_step[: H + 1], config=cfg, player_count=nseats)
        # reactive projection on a clone: inject MY plan + each opponent's best response
        mvc = _copy.deepcopy(mv)
        my_l = infer_planned_launches_from_entries(obs_tensors=obs_tensors, movement=mvc,
                                                   entries=entries, player_id=pid0)
        if bool(my_l.valid.any()):
            mvc.record_fleet_arrivals(target_slots=my_l.target_slots, owner_ids=pid0,
                                      ships=my_l.ships, eta=my_l.eta_turns, valid=my_l.valid)
        if opps:
            ostat = mvc.garrison_status(max_horizon=H)
            oalive = mvc.alive_by_step[: H + 1]
            for opp in opps:
                obs_o = parse_obs(obs_tensors, player_id=int(opp))
                ent_o = plan_lite_waves(movement=mvc, obs=obs_o, obs_tensors=obs_tensors, cache=cache,
                                        garrison_status=ostat, prod=mvc.planet_prod,
                                        alive_by_step=oalive, config=cfg, player_count=nseats)
                l_o = infer_planned_launches_from_entries(obs_tensors=obs_tensors, movement=mvc,
                                                          entries=ent_o, player_id=int(opp))
                if bool(l_o.valid.any()):
                    mvc.record_fleet_arrivals(target_slots=l_o.target_slots, owner_ids=int(opp),
                                              ships=l_o.ships, eta=l_o.eta_turns, valid=l_o.valid)
        proj = mvc.garrison_status(max_horizon=H)
        feats = _features_from_projection(proj, mvc.planet_prod, pid0, nseats, step, H)
        v = _value_net_forward(feats)
        payload = entries_to_sparse_payload(disambiguate_duplicate_launches(entries), planet_ids=planet_ids)
        if idx == 0:
            base_v, base_payload = v, payload
        # only an ALTERNATIVE (idx>0) beating base by margin can displace the base
        eff = v if idx == 0 else (v - _VALUE_MARGIN)
        if eff > best_v:
            best_v, best_payload, best_is_base = eff, payload, (idx == 0)
    chosen = best_payload if best_payload is not None else base_payload
    return chosen if chosen is not None else empty_action_row(obs_tensors["planets"].device)


_VALUE_V3 = False        # action-level search: force different target choices via forbid-masking
_VALUE_V3_K = 3          # max number of base targets to try forbidding (alternatives generated)


def _plan_score_forbid(obs_tensors, cfg, pid, nseats, step, mv, cache, H, status, opps, forbid):
    """Plan with `forbid` planet indices masked out, project reactively, score with the
    learned net. Returns (value, payload, attacked_target_indices)."""
    import copy as _copy
    from orbit_lite import planner_core as _PC
    _PC._FORBID_IDX = tuple(int(x) for x in forbid)
    try:
        obs = parse_obs(obs_tensors)
        entries = plan_lite_waves(movement=mv, obs=obs, obs_tensors=obs_tensors, cache=cache,
                                  garrison_status=status, prod=mv.planet_prod,
                                  alive_by_step=mv.alive_by_step[: H + 1], config=cfg, player_count=nseats)
    finally:
        _PC._FORBID_IDX = ()
    planet_ids = obs_tensors["planets"][..., 0].long()
    payload = entries_to_sparse_payload(disambiguate_duplicate_launches(entries), planet_ids=planet_ids)
    mvc = _copy.deepcopy(mv)
    my_l = infer_planned_launches_from_entries(obs_tensors=obs_tensors, movement=mvc, entries=entries, player_id=pid)
    attacked = sorted(set(int(t) for t, v in zip(my_l.target_slots.tolist(), my_l.valid.tolist()) if v))
    if bool(my_l.valid.any()):
        mvc.record_fleet_arrivals(target_slots=my_l.target_slots, owner_ids=pid,
                                  ships=my_l.ships, eta=my_l.eta_turns, valid=my_l.valid)
    if opps:
        ostat = mvc.garrison_status(max_horizon=H); oalive = mvc.alive_by_step[: H + 1]
        for opp in opps:
            obs_o = parse_obs(obs_tensors, player_id=int(opp))
            ent_o = plan_lite_waves(movement=mvc, obs=obs_o, obs_tensors=obs_tensors, cache=cache,
                                    garrison_status=ostat, prod=mvc.planet_prod,
                                    alive_by_step=oalive, config=cfg, player_count=nseats)
            l_o = infer_planned_launches_from_entries(obs_tensors=obs_tensors, movement=mvc, entries=ent_o, player_id=int(opp))
            if bool(l_o.valid.any()):
                mvc.record_fleet_arrivals(target_slots=l_o.target_slots, owner_ids=int(opp),
                                          ships=l_o.ships, eta=l_o.eta_turns, valid=l_o.valid)
    proj = mvc.garrison_status(max_horizon=H)
    feats = _features_from_projection(proj, mvc.planet_prod, pid, nseats, step, H)
    return _value_net_forward(feats), payload, attacked


def _value_guided_action_v3(obs_tensors, *, player_count, memory):
    """Action-level value search: plan the base greedy, then generate alternatives that
    forbid each base-attacked target (forcing different choices). Score each by reactive
    learned value; keep the base unless an alternative beats it by > _VALUE_MARGIN."""
    step = int(obs_tensors["step"].reshape(-1)[0].item())
    nseats = int(player_count)
    cfg0 = _VALUE_PORTFOLIO[0]
    mv = ensure_planet_movement(obs_tensors=obs_tensors,
                                expected_cfg=_movement_config(cfg0, player_count=nseats),
                                cached_movement=getattr(memory, "movement", None))
    memory.movement = mv
    obs = parse_obs(obs_tensors); pid0 = int(obs.player_id)
    owner_abs = obs_tensors["planets"][..., 1]
    opps = [int(o) for o in owner_abs[(owner_abs >= 0)].unique().tolist() if int(o) != pid0]
    cfg = _adjust_config(cfg0, obs=obs, prod=mv.planet_prod, step=step, player_count=nseats)
    cache = build_distance_cache(mv, max_k=int(cfg.horizon)); H = int(cfg.horizon)
    status = mv.garrison_status(max_horizon=H)
    base_v, base_payload, attacked = _plan_score_forbid(obs_tensors, cfg, pid0, nseats, step, mv, cache, H, status, opps, ())
    best_v, best_payload = base_v, base_payload
    # try forbidding each of the (up to K) base-attacked targets, plus forbidding all of them
    forbids = [(t,) for t in attacked[:_VALUE_V3_K]]
    if len(attacked) > 1:
        forbids.append(tuple(attacked))  # full hold/redirect alternative
    for fb in forbids:
        v, payload, _ = _plan_score_forbid(obs_tensors, cfg, pid0, nseats, step, mv, cache, H, status, opps, fb)
        if v - _VALUE_MARGIN > best_v:
            best_v, best_payload = v - _VALUE_MARGIN, payload
    return best_payload if best_payload is not None else empty_action_row(obs_tensors["planets"].device)


def run_turn(obs_tensors: dict, *, config: ProducerLiteConfig, player_count: int, memory) -> dict:
    if _VALUE_PORTFOLIO:
        if _VALUE_V3:
            return _value_guided_action_v3(obs_tensors, player_count=int(player_count), memory=memory)
        if _VALUE_V2:
            return _value_guided_action_v2(obs_tensors, player_count=int(player_count), memory=memory)
        return _value_guided_action(obs_tensors, player_count=int(player_count), memory=memory)
    device = obs_tensors["planets"].device
    obs = parse_obs(obs_tensors)
    P = obs.P
    if P == 0:
        return empty_action_row(device)

    movement = ensure_planet_movement(
        obs_tensors=obs_tensors,
        expected_cfg=_movement_config(config, player_count=int(player_count)),
        cached_movement=getattr(memory, "movement", None),
    )
    memory.movement = movement
    step = int(obs_tensors["step"].reshape(-1)[0].item())

    # Dynamic adjustment: continuously tune ROI + waves based on game state
    config = _adjust_config(
        config, obs=obs, prod=movement.planet_prod, step=step, player_count=int(player_count)
    )

    cache = build_distance_cache(movement, max_k=int(config.horizon))
    H = int(config.horizon)
    status = movement.garrison_status(max_horizon=H)
    alive_by_step = movement.alive_by_step[: H + 1]

    if bool(getattr(config, "enable_opp_prediction", False)):
        aug = _predict_opponent_arrivals(
            movement=movement, obs_tensors=obs_tensors, cache=cache, base_status=status,
            prod=movement.planet_prod, alive_by_step=alive_by_step, config=config,
            player_count=int(player_count), our_pid=int(obs.player_id), H=H,
        )
        if aug is not None:
            status = aug

    if tuple(getattr(config, "search_ensemble", ()) or ()):
        entries = _search_plan(
            movement=movement, obs=obs, obs_tensors=obs_tensors, base_cache=cache,
            base_status=status, config=config, player_count=int(player_count),
            our_pid=int(obs.player_id), H=H,
        )
    else:
        entries = plan_lite_waves(
            movement=movement, obs=obs, obs_tensors=obs_tensors, cache=cache,
            garrison_status=status, prod=movement.planet_prod,
            alive_by_step=alive_by_step, config=config, player_count=int(player_count),
        )
    entries = disambiguate_duplicate_launches(entries)
    launches = infer_planned_launches_from_entries(
        obs_tensors=obs_tensors, movement=movement, entries=entries, player_id=int(obs.player_id),
    )
    apply_private_planned_launches(
        movement=movement, launches=launches, owner_id=int(obs.player_id),
        obs_tensors=obs_tensors,
    )
    planet_ids = obs_tensors["planets"][..., 0].long()
    return entries_to_sparse_payload(entries, planet_ids=planet_ids)


# ---------------------------------------------------------------------------
# Mode presets
# ---------------------------------------------------------------------------

# MID25 (best validated, 2026-06-17): a gentle relaxation of the prior HOLDcombo
# champion (β3/deft8/roi1.25). The ladder loss mode is cascade-to-zero — HOLDcombo
# over-banks at parity (out-banked at equal planets, then collapses). MID25 trims roi
# (1.25→1.20) and beta (3.0→2.5) to keep slightly more tempo while preserving HOLD's
# defensive breadth (deft6) and value-weighted targeting. Beats HOLDcombo on THREE
# independent fresh blocks (82/83k, 84/85k, 90/91k) vs base AND expand (our cascade
# nemesis: 46%→53%) AND head-to-head (~54.5%), with NO concentrate regression (≥HOLD
# every block). Uniform direction across 4 opponents + h2h = real signal, not block
# luck. tvw picks above-avg-production targets like the top-10.
CONFIG_2P = replace(
    ProducerLiteConfig(),
    target_value_weight=8.0,
    max_defensive_targets=6,
    reinforce_size_beta=2.5,
    roi_threshold=1.20,
)

CONFIG_3P = replace(
    ProducerLiteConfig(),
    horizon=15,
    max_sources_per_lane=8,
    max_offensive_targets=10,
    max_defensive_targets=3,
    roi_threshold=1.35,
    target_value_weight=8.0,
)

# 4p "COMBO" (2026-06-17): cross-mode validation found the old CONFIG_4P at ~46-48%
# (below even) vs the archetype field in 4p — corroborated by the real ladder (4p
# 1W-2L) where we reach near-parity then get out-banked and cascade. Fix = hold under
# multi-side pressure: more defensive targets (2→6) WITH bigger reinforcement fleets
# (β 2.2→3.0) and a deeper horizon (13→15). All three matter together (deft6-alone or
# h13 each test BELOW 50%). Validated 55-58% vs base/expand/concentrate on a 300-game
# aggregate + multiple blocks; beats the old CONFIG_4P head-to-head. Timing fine (4p
# << 1000ms/turn). β is the key driver; h15 beats h13 by ~10pt paired.
CONFIG_4P = replace(
    ProducerLiteConfig(),
    horizon=15,
    roi_threshold=1.25,
    max_sources_per_lane=7,
    max_defensive_targets=6,
    reinforce_size_beta=3.0,
    max_waves_per_turn=5,
    max_regroup_time=6.0,
    max_regroup_targets_per_source=8,
    target_value_weight=8.0,
)


# Experiment override: a JSON dict in OW_CFG2P / OW_CFG4P is applied via replace()
# to the selected config. Lets the real-engine pool runner test knobs without
# repackaging. ONLY this file reads it; pool opponents are different agent files,
# so they are never contaminated. No env var => shipped behaviour, unchanged.
import json as _json


def _apply_override(cfg: ProducerLiteConfig, env_key: str) -> ProducerLiteConfig:
    raw = os.environ.get(env_key)
    if not raw:
        return cfg
    try:
        overrides = _json.loads(raw)
        return replace(cfg, **{k: (tuple(v) if isinstance(v, list) else v)
                               for k, v in overrides.items()})
    except Exception:
        return cfg


def _config_for(player_count: int) -> ProducerLiteConfig:
    pc = int(player_count)
    if pc >= 4:
        return _apply_override(CONFIG_4P, "OW_CFG4P")
    elif pc == 3:
        return CONFIG_3P
    return _apply_override(CONFIG_2P, "OW_CFG2P")


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------

class ProducerLiteMemory:
    def __init__(self) -> None:
        self.movement = None
        self.cached_player_count: int | None = None
        self.last_sparse_action_row: dict | None = None

    def reset(self) -> None:
        self.movement = None
        self.cached_player_count = None
        self.last_sparse_action_row = None


class ProducerLiteRuntime:
    def __init__(self, memory: ProducerLiteMemory | None = None) -> None:
        self.memory = memory if memory is not None else ProducerLiteMemory()

    def reset(self) -> None:
        self.memory.reset()

    def tensor_action(self, obs_tensors: dict):
        mem = self.memory
        if bool((obs_tensors["step"] == 0).all()):
            mem.cached_player_count = None
        if mem.cached_player_count is None:
            mem.cached_player_count = largest_initial_player_count(obs_tensors)
        config = _config_for(mem.cached_player_count)
        row = run_turn(
            obs_tensors, config=config,
            player_count=int(mem.cached_player_count), memory=mem,
        )
        mem.last_sparse_action_row = row
        return row


_RUNTIME = ProducerLiteRuntime()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def agent(obs):
    """Single-observation entry point for local play and Kaggle."""
    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    player_id = int(player)
    obs_tensors = single_obs_to_tensor(obs, player_id=player_id)
    with torch.no_grad():
        sparse_row = _RUNTIME.tensor_action(obs_tensors)
    return sparse_action_row_to_moves(sparse_row, obs, player_id=player_id)
