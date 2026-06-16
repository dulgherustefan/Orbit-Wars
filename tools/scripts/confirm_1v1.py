import dataclasses
from harness import M, make_agent, duel
from optimize import SIZE_PRESETS, BASE_1V1, BASE_4P
p={'min_ships_to_launch':8,'max_sources_per_lane':16,'max_offensive_targets':17,
   'max_defensive_targets':5,'max_launch_eta':11,'horizon':23,'max_waves_per_turn':13,
   'roi_threshold':1.3305371928029202,'size_multipliers':'thirds'}
cfg=dataclasses.replace(BASE_1V1, min_ships_to_launch=float(p['min_ships_to_launch']),
   max_sources_per_lane=p['max_sources_per_lane'],max_offensive_targets=p['max_offensive_targets'],
   max_defensive_targets=p['max_defensive_targets'],max_launch_eta=p['max_launch_eta'],
   horizon=p['horizon'],max_waves_per_turn=p['max_waves_per_turn'],
   roi_threshold=p['roi_threshold'],size_multipliers=SIZE_PRESETS[p['size_multipliers']])
seeds=list(range(8000,8080))  # 80 seeds = 160 games, fresh
a,b,d=duel(lambda:make_agent(cfg,BASE_4P), lambda:make_agent(BASE_1V1,BASE_4P), seeds, mode="1v1")
n=a+b+d; wr=(a+0.5*d)/n
import math
std=math.sqrt(0.25/n)
print(f"\nCONFIRM 1v1: winrate {100*wr:.1f}% over {n} games  (+{(wr-0.5)/std:.2f} std vs 50%)")
