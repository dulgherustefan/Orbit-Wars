# Overnight autonomous run — Orbit Wars (started 2026-06-18 ~01:00)

Mission: push toward a top-10 solution. NEVER submit to Kaggle (user uploaded MID25 themselves).
Ground truth: holdcombo=1246 (beats public 1224); top-10 cutoff ~1547 (gap ~300). MID25 just
uploaded (sub 53788313), provisional 600 — needs games to converge; monitor + learn from its losses.

## Loss diagnosis (DONE, from real replays)
- Opening fine (p@30~5 all). Loss = MIDGAME passivity: lpt 0.9 (loss) vs 1.8 (our win) vs 2.6 (top10);
  planets t50->t100 go 7.4->6.2 (we lose them) vs top10 8.6->11.9.
- early_expansion REJECTED (EE30-100A all ~flat/worse than MID25). Opening isn't the lever.
- ships/planet similar across groups (~55) -> not crude hoarding; it's planet count + activity.

## Experiment queue (chained, sequential — 14 cores, don't run two heavy local sims at once)
1. [RUNNING] tools/exp_tempo.py -> logs/tempo.log  (sustained-tempo: roi1.08-1.12, mopup; measures winrate+peak+lpt)
2. [CHAINED after #1] tools/optuna_tempo.py --trials 120 -> logs/optuna_tempo.log (anti-overfit config squeeze)
3. [TODO] best tempo variant -> fresh-block confirm (2+ blocks) + held-out 16/20/22k
4. [TODO] defensive-midgame lever: are we losing held planets t50-100? test stronger midgame reinforce
5. [TODO] attack-enemy lever: do we under-attack enemy planets in losses vs top10? (analyze + test)

## Loop checklist each wakeup
- read logs/tempo.log, logs/optuna_tempo.log -> record results below
- accept a candidate only if it beats MID25/HOLD on winrate AND lifts peak/lpt, on 2+ fresh blocks
- check `kaggle competitions submissions orbit-wars` for MID25 (53788313) score; once it has >=15 games,
  `python3 tools/fetch_replays.py 53788313 replays_mid25 10 loss` then diag_losses + curve_compare
- launch next queued experiment if cores free; update this file; schedule next wakeup
- ALL testing via fast_duel (cached). Never submit.

## Findings log (append)
- (01:00) tempo experiment launched; optuna chained.
- (01:28) TEMPO REJECTED: MID25(ref) best (base62/expand55/HOLD51). Lower roi (T1-T3 1.08-1.12) all WORSE,
  esp expand 55->48-50. lpt barely moved 1.1->1.2 -> launch tempo is NOT roi-gated; the gap to top10's
  2.6 is STRUCTURAL (planner generates ~1 launch/turn well under the wave cap; lowering bar doesn't add
  launches). MOP(enable_neutral_mopup)=0% everywhere -> BROKEN/buggy, do NOT use. Implication: config
  aggression is exhausted; MID25 ~ config ceiling (matches engagement-analysis verdict). Closing 300pt to
  top-10 likely needs an algorithmically stronger agent, not config.
- (01:30) MID25 (sub 53788313) ladder: score 600->1060 climbing; 8 games 7W-1L (87.5%!) [2p 3-0, 4p 4-1].
  Only 1 loss yet (4p ep 80375127) -> too few for analysis; re-check as games accumulate. Early signal GOOD.
- (01:30) Optuna tempo running (2 trials). Let it run overnight; check best + holdout next wakeups.
- NEXT: (a) monitor MID25 score + fetch losses when >=10 losses exist; (b) read Optuna best, holdout-validate;
  (c) investigate the STRUCTURAL launch-tempo gap: why planner emits ~1 launch/turn under cap — candidate
  generation / parallel-capture, not thresholds. Possibly right-size (smaller fleets to more targets) but
  it tested neutral before; re-evaluate with asymmetric peak metric.

## MORNING 06-18 (~08:30)
- MID25 (53788313) ladder = 1231 climbing; 64 games 37W-27L. **2p 65% (20-11), 4p 52% (17-16).** This BEATS
  holdcombo on the ladder in BOTH modes (holdcombo 2p59/4p44). => MID25 is confirmed our best; 4p is the weak spot.
- Optuna killed overnight (machine slept) at 35 trials. Best val 0.634 (rotating block, NOT comparable to MID25
  trial0 0.537). Best params OPTBEST: tvw9.8 deft7 beta3.43 roi1.21 offt14 waves8 minship2.08 src8 mopup off.
  Held-out validation RUNNING (tools/holdout_optbest.py, blk-24/25k) -> logs/holdout_opt.log.
- MID25 loss diag: 2p peak9.4/lpt1.2, 4p peak6.2/lpt0.8. Same idle-hoarding/under-expansion, worse in 4p.
- MECHANISM RULED OUT: not roi (tempo exp: lower roi didn't raise lpt), not reachability/fleet-speed
  (fleet_speed INCREASES with ships: 70 ships=3.41/turn; at the frozen 4p t20 state we had 70 ships + a prod-2
  neutral 10.8 away/ETA4 + 5/16 neutrals in horizon, yet launched 0). The non-launch is genuine SCORING
  conservatism (competitive_score too low for those captures), likely the frozen-opponent projection.
- NEXT: (1) finish held-out -> adopt OPTBEST only if it beats MID25 h2h on fresh blocks; (2) 4p is the highest
  score lever (ladder ~half 4p, we're 52%) -> sweep 4p config (COMBO variants: lower beta, right-size, more
  offt) vs 4p archetype pool measuring winrate+peak; (3) consider instrumenting plan_lite_waves on the frozen
  state to see why competitive_score rejects easy captures.

## SESSION 06-18 (user wants SIGNIFICANT improvement, strategy+config, target 1300-1400)
- Instrumented planner on a real frozen 4p loss state (ORBIT_DEBUG hook in _greedy_select, planner_core.py).
  At t20 (70 ships, 1 planet): only 3 of 126 candidates valid (rest unreachable); nearest neutral id8 (dist10.8,
  prod2) has **42 defenders** -> capture legitimately costs ~45 ships. Planner sends 70 to it. So NOT scoring-
  conservatism and NOT roi; the map simply has expensive neutrals and few reachable targets when you hold 1 planet.
- Surface metrics ALL match top-10: opening p@30~5, median fleet ~20, early launches/turn ~0.96. The gap is
  purely MIDGAME decision quality (t50-150: we lose held planets while they gain). Reconfirms engagement-analysis:
  needs lookahead/search, not a knob. #1 bot = "search + learned value".
- DECISIVE EXPERIMENT RUNNING: tools/exp_expand.py -> logs/expand.log. Strategic levers (right-size, cheap-bias
  tvw3-4, Optuna OPTBEST) in BOTH 2p and 4p, winrate + asymmetric peak. (Covers OPTBEST 2p, so no separate held-out.)
- ORBIT_DEBUG instrumentation left in planner_core.py (env-guarded, ~0 overhead) — REMOVE before any submission build.
- HONEST: config can plausibly nudge past 1250; a jump to 1400 likely needs the algorithmic search agent (multi-day).
  Deliver best validated config + honest framing + offer to start the search build.
