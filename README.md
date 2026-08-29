# Orbit Wars

My bot and all the tooling I built for the Kaggle **Orbit Wars** competition — a real-time
strategy game where you spread across a map of planets, build ships, and launch fleets to
capture your opponents' planets before they capture yours. Both 1v1 and 4-player matches
count toward the ladder.

This repo is the whole workshop, not just the final bot: the planner engine, the self-play
harness I used to test config changes, the optuna studies, the replay analysis, and the ~40
submission variants I cycled through. A lot of it is dead ends I kept around on purpose,
because knowing what *didn't* move the needle was most of the work.

## Where it landed

- Best bot peaked around **1243 ELO** on the live ladder (`holdcombo`), which cleared the
  strongest public kernel I could find (~1224).
- The reliable workhorse lineage (`pv2` / ProducerLite-v2) sat around **1190–1224**.
- Top-10 cutoff was roughly **1547**, so I never touched the very top — but I got a
  disciplined, stable bot that beat the public baselines and held its rank.

The single most important thing I learned: **local self-play does not predict the ladder.**
More than once I had a variant that crushed everything in my own tournament and then lost
ELO when it went live. The ladder rewards discipline (out-expand, hold your peak, don't
overcommit); local win-rate rewards aggression, which overfits. After I figured that out I
stopped chasing local win-rate and only trusted live A/B tests.

## Layout

```
work/orbit_lite/   the planner engine (movement sim, wave planner, aiming, garrison logic)
work/main.py       the agent entry point + the config that defines a bot's behavior
bots/              84 variants I tried — each is a self-contained Kaggle submission dir
submissions/       ~40 packaged .tar.gz submissions (the ones I actually uploaded)
harness.py         in-process tournament — plays configs against each other, fast
optimize.py        optuna hyperparameter search over the config knobs
sweep_*.py         focused one-knob sweeps (hold_gate, opponent-response, fleet sizing)
tools/             ~100 helper scripts: replay downloaders, loss analyzers, packagers
validate.py        sanity checks a packaged bot before upload
holding_metrics.py peak-planets / drop metrics I used to score "discipline"
data/              replays + optuna DBs (bulk self-play caches are gitignored — 7GB)
HANDOFF.md         my running notes between sessions (in Romanian)
```

## How the bot works

The engine is a tensorized planner I called **ProducerLite**. Every turn it:

1. Builds a distance cache and reads the board into tensors (`obs.py`, `distance_cache.py`).
2. Estimates how much enemy pressure can reach each planet within a horizon
   (`cheap_enemy_pressure`) — this is the opponent-response model, and it was the single
   biggest source of real improvement.
3. Plans launch "waves": which of my planets fire, at what target, and how big the fleet
   has to be to actually *hold* the capture, not just take it (`plan_lite_waves`).
4. Resolves aiming and movement against the game's orbital mechanics (`intercept_aim.py`,
   `movement.py`, `aiming.py`).

A "bot" is basically a `ProducerLiteConfig` — a handful of knobs:

- `horizon` — how far ahead the planner looks
- `min_ships_to_launch` — the floor that stops thin, wasteful launches
- `reinforce_size_beta` — how much to inflate a capture so it survives the counter-attack
- `hold_gate_weight` — devalues captures the enemy can immediately retake
- `roi_threshold` — the score a launch has to beat before it fires

There's a separate `CONFIG_4P` because 4-player games play completely differently (more on
that below).

## What actually worked

- **Opponent-response modeling.** Adding `cheap_enemy_pressure` so the planner sizes fleets
  against what the enemy can actually throw back was the one structural change that clearly
  raised ELO. Almost everything after that was tuning around it.
- **Discipline over aggression.** `hold_gate` (don't grab planets you can't keep) plus
  bigger, deeper capture waves (`reinforce_size_beta` up, `min_ships_to_launch` up) — this
  is what pushed the winning bots. It came directly from watching my real losses.
- **The 4p fix.** I pulled my actual ladder replays and split the win-rate by mode: the bot
  was 68% in 1v1 but only 36% in 4p, and the 4p games were dragging my ELO down. The trace
  showed me peaking at ~6 planets in 4p and then getting eliminated while the winner
  snowballed to 20–30. The fix was a dedicated `CONFIG_4P` (wider horizon, more defensive
  targets, higher reinforce) so I could actually defend when attacked from three sides —
  while leaving 1v1 byte-for-byte identical so I couldn't regress the part that already
  worked.

## What didn't work (kept for the record)

- **Behavioral cloning.** I cloned a policy from the top-10 players' replays. It looked
  reasonable and then landed ~325 ELO *below* my tuned config on the ladder. The `bc_*`
  bots are the graveyard.
- **Learned-value search.** I trained a value net and used it to rank forward-simulated
  moves. It was miscalibrated — it ranked losing mop-up lines above the greedy baseline at
  every horizon I tried. Greedy selection turned out to be near-optimal, so I closed this.
- **Variable fleet sizing, leader-attack targeting, pressure-consolidation.** All either
  inert or slightly harmful once I A/B'd them live. Config knobs mostly don't move behavior
  as much as you'd hope.

## Running the harness

The self-play harness needs `kaggle_environments` and `torch`:

```bash
pip install kaggle-environments torch
python harness.py            # play the default configs against each other
python optimize.py           # optuna search over the config knobs
```

A packaged bot (any dir under `bots/`) is a standard Kaggle submission — `main.py` plus its
own copy of `orbit_lite/` so it runs standalone in the competition sandbox.
