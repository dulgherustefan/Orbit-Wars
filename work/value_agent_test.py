"""Value-guided agent for h2h testing: each turn, run a portfolio of policies, project
each H turns, score the projected state with the learned value net, execute the best.
Uses work/main + work/value_net.json. (Separate module from bots/mid25 so the
_VALUE_PORTFOLIO global doesn't leak to the opponent.)"""
import os, sys, dataclasses
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main as M
R = dataclasses.replace
BASE = M.ProducerLiteConfig()
MID25 = M.CONFIG_2P
HOLD = R(BASE, target_value_weight=8.0, max_defensive_targets=8, reinforce_size_beta=3.0)
EXPAND = R(BASE, enable_right_size=True, max_waves_per_turn=10, max_offensive_targets=16)
CHEAP = R(MID25, target_value_weight=3.0, max_offensive_targets=16, max_waves_per_turn=8)
CONC = R(BASE, max_offensive_targets=6, min_ships_to_launch=15.0, max_waves_per_turn=4)
M._VALUE_PORTFOLIO = [MID25, EXPAND, HOLD, CHEAP, CONC]


def agent(obs):
    return M.agent(obs)
