# Orbit Wars

My bot and tooling for the Kaggle Orbit Wars competition. It's a real-time strategy game:
you spread across a map of planets, build ships, and launch fleets to take your opponents'
planets before they take yours. Both 1v1 and 4-player matches count on the ladder.

I finished **288th**. This repo is the workshop behind that, not just the bot: the planner
engine, the self-play harness I used to test changes, the optuna studies, and a lot of dead
ends I kept on purpose. Knowing what didn't work was most of the effort.

## The one thing worth knowing

Local self-play does not predict the ladder. More than once I had a variant that won
everything in my own tournament and then dropped rank when it went live. The ladder rewards
discipline: out-expand, hold your peak, don't overcommit. Local win-rate rewards aggression,
which just overfits. Once I got that, I stopped chasing local win-rate and only trusted live
results.

## Layout

```
work/orbit_lite/   the planner engine (movement sim, wave planner, aiming, garrisons)
work/main.py       the agent entry point and the base config
bots/              a few of the variants (the tuned winners are kept private)
harness.py         in-process tournament, plays configs against each other
optimize.py        optuna search over the config knobs
sweep_*.py         one-knob sweeps (hold_gate, opponent response, fleet sizing)
tools/             ~100 helpers: replay downloaders, loss analyzers, packagers
validate.py        checks a packaged bot before upload
holding_metrics.py peak-planets and drop metrics I used to score discipline
```

## How the bot works

The engine is a tensorized planner I called ProducerLite. Each turn it reads the board into
tensors, estimates how much enemy pressure can reach each of my planets within a horizon
(`cheap_enemy_pressure`), then plans launch waves: which planets fire, at what target, and how
big the fleet has to be to actually hold the capture instead of just taking it. The rest is
aiming and movement against the game's orbital mechanics.

A bot is basically a config: horizon, the floor that stops thin launches, how much to inflate
a capture so it survives the counter, whether to skip planets the enemy can immediately retake,
and the score a launch has to beat before it fires. 4-player games get a separate config because
they play nothing like 1v1.

## What worked

The opponent-response model was the one structural change that clearly helped. Sizing fleets
against what the enemy can throw back, instead of just what's in front of me. Everything after
that was tuning around it: bigger, deeper capture waves, and not grabbing planets I couldn't
keep. All of it came from watching my actual losses on the ladder, not from theory.

The 4p fix came the same way. I pulled my real replays and split win-rate by mode. The bot was
fine in 1v1 and much worse in 4p, and the 4p games were the ones dragging me down. The traces
showed me peaking small and then getting eliminated while the winner snowballed. A dedicated 4p
config that defended more planets fixed it, and I left 1v1 untouched so I couldn't break the part
that already worked.

## What didn't work

Behavioral cloning from the top players' replays looked reasonable and then landed well below my
tuned config live. A learned value net for ranking forward-simulated moves came out
miscalibrated and kept preferring losing lines, so greedy selection stayed. Variable fleet sizing
and a few targeting tweaks were either inert or slightly worse once I tested them for real. Config
knobs move behavior less than you'd hope.

## Running it

The harness needs `kaggle_environments` and `torch`:

```bash
pip install kaggle-environments torch
python harness.py      # play the default configs against each other
python optimize.py     # optuna search over the knobs
```

Each dir under `bots/` is a standalone Kaggle submission: `main.py` plus its own copy of
`orbit_lite/`.
