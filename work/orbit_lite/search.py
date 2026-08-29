"""Forward-eval policy search (the top-10 differentiator our greedy planner lacks).

Greedy plan_lite_waves scores candidate launches against a do-nothing garrison
projection. Top bots run forecast-and-score search. This module evaluates a small
ENSEMBLE of candidate plans (each from a different config variant) by projecting
each onto a CLONED movement model and reading the resulting ship/planet value at
the horizon, then returns the best plan's entries. Optionally the eval injects the
opponent's predicted best response so plans are scored against a reactive enemy.

Proven foundation (tools/test_eval.py): clone (deepcopy) + record_fleet_arrivals +
garrison_status(H) is correct and ~5ms/plan, so an ensemble of ~6 plans/turn costs
~30ms << the 1s budget.

All of this is OFF unless config.search_ensemble is non-empty => shipped greedy path
is byte-for-byte unchanged when the knob is unset.
"""
from __future__ import annotations
import copy
import dataclasses as _dc
from typing import Callable

import torch
from torch import Tensor


# --- value function ---------------------------------------------------------

def board_value(mv, our_pid: int, H: int, w_planets: float = 4.0) -> float:
    """Projected value at horizon H: (my ships + w*my future production) minus the
    strongest opponent's equivalent. Ships@H already integrate production to H, so
    w_planets adds weight on *owning the production base* (robustness beyond H)."""
    gs = mv.garrison_status(max_horizon=H)
    owner = gs.owner[..., H].reshape(-1)
    ships = gs.ships[..., H].reshape(-1).clamp(min=0)
    prod = mv.planet_prod.reshape(-1)
    pc = int(mv.player_count or 2)
    val = [0.0] * pc
    for pid in range(pc):
        m = owner == pid
        val[pid] = float(ships[m].sum()) + w_planets * float(prod[m].sum())
    mine = val[our_pid]
    opp = max(val[p] for p in range(pc) if p != our_pid) if pc > 1 else 0.0
    return mine - opp


# --- plan projection --------------------------------------------------------

def project_value(base_mv, obs_tensors, entries, our_pid: int, H: int,
                  infer_fn: Callable, w_planets: float = 4.0,
                  opp_arrivals: list | None = None) -> float:
    """Clone base_mv, inject `entries` (my launches) as arrivals, optionally inject
    predicted opponent arrivals, then read board_value@H."""
    mv = copy.deepcopy(base_mv)
    launches = infer_fn(obs_tensors=obs_tensors, movement=mv, entries=entries,
                        player_id=our_pid)
    mv.record_fleet_arrivals(
        target_slots=launches.target_slots, owner_ids=int(our_pid),
        ships=launches.ships, eta=launches.eta_turns, valid=launches.valid)
    if opp_arrivals:
        for (pid, ls) in opp_arrivals:
            mv.record_fleet_arrivals(
                target_slots=ls.target_slots, owner_ids=int(pid),
                ships=ls.ships, eta=ls.eta_turns, valid=ls.valid)
    return board_value(mv, our_pid, H, w_planets=w_planets)


# --- ensemble of plan-generating config variants ----------------------------
# Each entry transforms the base config into a variant whose greedy plan becomes
# one search candidate. Kept diverse along the axes that matter: tempo (roi/waves),
# fleet sizing (right_size), and defense (beta/deft).

def _variant(base, **kw):
    return _dc.replace(base, **kw)


def ensemble_configs(base, names: tuple) -> dict:
    reg = {
        "base":       lambda c: c,
        "tempo":      lambda c: _variant(c, roi_threshold=min(c.roi_threshold, 1.10),
                                         max_waves_per_turn=max(c.max_waves_per_turn, 9)),
        "rightsize":  lambda c: _variant(c, enable_right_size=True, capture_margin=3.0),
        "aggressive": lambda c: _variant(c, roi_threshold=1.05, max_waves_per_turn=12,
                                         enable_right_size=True, capture_margin=2.0),
        "expand":     lambda c: _variant(c, roi_threshold=1.10, max_waves_per_turn=12,
                                         max_offensive_targets=c.max_offensive_targets + 6,
                                         enable_right_size=True),
        "defensive":  lambda c: _variant(c, roi_threshold=1.35, reinforce_size_beta=3.5,
                                         max_defensive_targets=c.max_defensive_targets + 2),
    }
    out = {}
    for n in names:
        if n in reg:
            out[n] = reg[n](base)
    return out
