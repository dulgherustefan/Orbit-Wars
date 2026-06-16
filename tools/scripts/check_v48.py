"""Timing + robustness for the chosen 1v1 config before shipping v48."""
import time, dataclasses, math
from harness import M, make_agent, duel
from optimize import SIZE_PRESETS, BASE_1V1, BASE_4P
from kaggle_environments import make

P1V1 = {'min_ships_to_launch':8,'max_sources_per_lane':16,'max_offensive_targets':17,
   'max_defensive_targets':5,'max_launch_eta':11,'horizon':23,'max_waves_per_turn':13,
   'roi_threshold':1.3305371928029202,'size_multipliers':'thirds'}

def build_cfg(base, p):
    return dataclasses.replace(base, min_ships_to_launch=float(p['min_ships_to_launch']),
        max_sources_per_lane=p['max_sources_per_lane'],max_offensive_targets=p['max_offensive_targets'],
        max_defensive_targets=p['max_defensive_targets'],max_launch_eta=p['max_launch_eta'],
        horizon=p['horizon'],max_waves_per_turn=p['max_waves_per_turn'],
        roi_threshold=p['roi_threshold'],size_multipliers=SIZE_PRESETS[p['size_multipliers']])

CFG = build_cfg(BASE_1V1, P1V1)

# ---- TIMING: wrap agent to record per-turn wall time over a full game ----
def timed_agent():
    inner = make_agent(CFG, BASE_4P)
    times = []
    def a(obs):
        t0 = time.time(); r = inner(obs); times.append(time.time()-t0); return r
    a.times = times
    return a, times

print("=== TIMING (new 1v1 config, full 500-turn game) ===")
ta, times = timed_agent()
env = make("orbit_wars", configuration={"seed": 9001})
env.run([ta, "work/main.py"])
import statistics
print(f"per-turn: max={max(times)*1000:.0f}ms  p95={sorted(times)[int(len(times)*0.95)]*1000:.0f}ms  "
      f"mean={statistics.mean(times)*1000:.1f}ms  (Kaggle limit 1000ms)")

# ---- ROBUSTNESS: new config vs weak/diverse opponents ----
print("\n=== ROBUSTNESS (new 1v1 config as A) ===")
seeds = list(range(9100, 9112))
# vs sniper / random (file via refbots) — run in-process callables
import refbots
def play_vs_callable(opp, seeds):
    a_w=b_w=d=0
    for s in seeds:
        for swap in (False, True):
            ags=[opp, build_agent()] if swap else [build_agent(), opp]
            ai,bi=(1,0) if swap else (0,1)
            env=make("orbit_wars",configuration={"seed":s}); env.run(ags)
            r=[x["reward"] for x in env.steps[-1]]
            if r[ai]>r[bi]:a_w+=1
            elif r[bi]>r[ai]:b_w+=1
            else:d+=1
    n=a_w+b_w+d; return a_w,b_w,d,(a_w+0.5*d)/n
def build_agent():
    return make_agent(CFG, BASE_4P)

for name, opp in [("sniper", refbots.sniper), ("random", refbots.randomish),
                  ("HF-bot", "refs/hf_kvatsa5.py")]:
    a,b,d,wr = play_vs_callable(opp, seeds)
    print(f"  vs {name:8s}: {100*wr:.0f}%  ({a}-{b}-{d} over {2*len(seeds)})")
