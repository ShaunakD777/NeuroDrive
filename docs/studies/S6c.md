# Study S6c — Do Study S6's comparisons hold with 10 seeds?

Limitation L7.3 (limitations Phase 7). *Status: done 2026-12-21. Predictions written before any
S6c run (commit `09820cd`).* The numbers come from `scripts/study_s6c.py` and are in
[`S6c_results.json`](S6c_results.json) (the same bytes on two analyses of the same runs, SHA-256
`5ca50b70…`).

## The answer

**S6's findings hold, and two of its "unclear" mutation results become clear.** With 10 pairs
instead of 5, all four predictions hold:

- **σ = 0.2** is still clearly above the default in best fitness (+0.067, interval +0.038 to
  +0.110) and laps 1.9 s faster.
- **p = 0.1** is now clearly above it too (+0.038, +0.006 to +0.085) and laps 1.3 s faster.
- **N = 20 and N = 100** stay unclear.
- **Without the time bonus** laps are still clearly slower, by 6.3 s.

Of the 38 comparisons that S6 could test, 4 became clear (p = 0.005 and p = 0.1, each in best
fitness and in lap time), 9 stayed clear and 25 stayed unclear. **None turned from clear to
unclear.** Stronger mutation helps at 40 M steps; weaker mutation hurts. That is the starting
point L7.4 tunes from.

Beside this, choosing each run's checkpoint on the validation roads instead of by its best
training fitness raises Q on the 40 test roads in every arm, clearly in seven of ten (default GA:
median 0.34 → 0.54). Under that rule no arm differs clearly from the default on the test roads.

## Question and predictions

**Question.** Study [S6](S6.md) compared the default genetic algorithm (GA) with eight arms that
each change one thing: population size N = 20 or 100, mutation rate p = 0.005 or 0.1, mutation
strength σ = 0.02 or 0.2, and two fitness formulas without the time bonus (`finish_bonus`,
f = p + c, and `progress`, f = p). Those eight arms had seeds 0–4 only, so every comparison with
the default rested on 5 pairs and most came out "unclear". Do S6's findings hold when each arm
gets seeds 5–9 too?

**Predictions** (from the phase Brief, written before any run). Each is judged on the paired
difference arm − default over seeds 0–9: the median of the 10 per-seed differences and its
bootstrap 95 % interval (10,000 resamples, seed 2026), as S6 computes it. "Clearly above" means
the interval lies wholly above 0; "unclear" means it holds 0.

| | Prediction | Rule |
|---|---|---|
| K1 | σ = 0.2 stays clearly above the default in best fitness | interval of best fitness(σ 0.2) − best fitness(default) above 0 |
| K2 | p = 0.1 becomes clearly above the default in best fitness | interval of best fitness(p 0.1) − best fitness(default) above 0 |
| K3 | N = 20 and N = 100 both stay unclear in best fitness | both intervals hold 0 |
| K4 | the time bonus still buys clearly faster laps | interval of L(finish_bonus) − L(default) above 0 |

## Design

- **New runs:** the eight arms × seeds 5–9 = 40 runs. Each is S6's config of that arm
  (`study_s6.study_config`, `configs/ga.yaml` with one change) with only the seed changed:
  40 M environment steps, the exam's 10 starts on `train_loop_01`, no exams during training, the
  chosen checkpoint (`best_unit`, the highest training fitness) examined afterwards, exactly as S6
  did. Tags as S6's (`s6-<arm>-s<seed>`), `"study": "S6c"` in `meta.json`.
- **Reused:** S6's 60 runs (the default GA and random search with seeds 0–9, the eight arms with
  seeds 0–4).
- **Reproduction first:** all of S6's 60 runs are read again with today's code, including Part E's
  re-drives on the training loop. Every record must equal `S6_results.json`, and S6's hypotheses
  and comparisons computed again on seeds 0–4 must equal the stored ones; otherwise nothing is
  judged. Checked before any S6c run: 60 of 60 records and all four parts identical. One S6 run
  (σ = 0.2, seed 0) is also trained again for 10 generations and compared file by file.
- **Judging again:** S6's own rule code, with the Part B and C arms paired with the default's
  seeds 0–9 instead of 0–4: every per-arm comparison (T, P, C, L, best fitness), N1, M1, M2, F1,
  F2, R2, the finish bonus's early-checkpoint check and how long the ablations share the default's
  history. Seeds 5–9 alone are shown as well, as a fresh replication.
- **Beside S6's rule (exploratory, decides nothing):** every saved checkpoint of all 100 runs
  drives the 8 validation roads; the validation pick is the highest V, the earliest among equals
  (ADR-109). Both picks drive the 40 test roads from the exam's 10 starts, and Q is their average
  progress, as in S11.

## Setup

- **Training:** `uv run python scripts/study_s6c.py --train --only-train --workers 11` on
  2026-12-21, 11 processes with one BLAS thread each, after L7.6's faster scoring. All 40 runs
  took about 1 h together (S6's 60 had taken 4 h 35 min before L7.6). Each ended between 40.0 and
  41.3 M environment steps.
- **Retraining check** (`--retrain-check`): S6's σ = 0.2 run of seed 0 trained again for 10
  generations with today's code is identical to the stored one: 23 files, 52,000 numbers and
  1.9 MB of arrays, 0 differences.
- **Reproduction:** all 60 S6 records, the expert's racing line and S6's hypotheses and
  comparisons on seeds 0–4 are identical to `S6_results.json` (also checked before any S6c run).
  Every one of the 100 re-drives finishes exactly the training starts its exam card says.
- **Validation and test drives** (`--validate --drive`): 2,538 saved checkpoints of the 100 runs
  on the 8 validation roads (39 min), then 192 networks on the 40 test roads (46 min; the two
  picks of a run are one network when they agree).

## Results

### Every comparison with the default, 5 pairs and 10 pairs

Median paired difference arm − default and its 95 % interval. **Bold** = clear. "Seeds 5–9" uses
only the new seeds, a fresh replication with 5 pairs. T is 0 [0, 0] in every arm and C is unclear
everywhere, so they are left out of this table (they are in the results file).

| Arm | Measure | S6, seeds 0–4 | S6c, seeds 0–9 | Seeds 5–9 alone |
|---|---|---|---|---|
| N = 20 | best fitness | +0.024 [−0.040, +0.049] | −0.003 [−0.105, +0.060] | −0.068 [−0.966, +0.095] |
| | L (s) | −0.0 [−1.7, +1.0] | −0.0 [−2.0, +1.4] | −0.3 [−3.8, +5.3] |
| | P | −0.016 [−0.022, +0.025] | −0.020 [−0.065, +0.005] | −0.065 [−0.094, +0.035] |
| N = 100 | best fitness | +0.059 [−0.124, +0.125] | +0.034 [−0.096, +0.099] | +0.008 [−0.118, +0.113] |
| | L (s) | −2.6 [−3.6, +3.7] | −1.4 [−3.1, +2.2] | −0.6 [−5.3, +3.4] |
| | P | −0.004 [−0.035, +0.025] | −0.001 [−0.027, +0.025] | +0.003 [−0.099, +0.038] |
| p = 0.005 | best fitness | −0.052 [−0.132, +0.025] | **−0.049 [−0.080, −0.021]** | **−0.035 [−0.077, −0.007]** |
| | L (s) | +1.8 [−1.0, +6.4] | **+1.4 [+0.2, +2.5]** | +1.0 [−0.2, +2.9] |
| | P | +0.016 [−0.017, +0.101] | +0.001 [−0.009, +0.028] | −0.001 [−0.156, +0.021] |
| p = 0.1 | best fitness | +0.030 [−0.035, +0.132] | **+0.038 [+0.006, +0.085]** | **+0.038 [+0.006, +0.142]** |
| | L (s) | −1.2 [−3.9, +0.6] | **−1.3 [−2.6, −0.4]** | **−1.4 [−5.3, −0.4]** |
| | P | −0.006 [−0.022, +0.032] | −0.003 [−0.023, +0.004] | −0.000 [−0.102, +0.005] |
| σ = 0.02 | best fitness | **−0.065 [−0.119, −0.016]** | **−0.058 [−0.098, −0.016]** | **−0.050 [−0.101, −0.001]** |
| | L (s) | **+1.8 [+0.4, +5.8]** | **+1.8 [+0.4, +3.5]** | **+1.3 [+0.2, +4.4]** |
| | P | **+0.021 [+0.012, +0.131]** | **+0.013 [+0.001, +0.034]** | +0.001 [−0.001, +0.013] |
| σ = 0.2 | best fitness | **+0.062 [+0.021, +0.142]** | **+0.067 [+0.038, +0.110]** | **+0.071 [+0.013, +0.226]** |
| | L (s) | **−1.9 [−4.0, −0.9]** | **−1.9 [−3.0, −1.3]** | **−1.7 [−7.6, −0.3]** |
| | P | −0.019 [−0.028, +0.012] | +0.001 [−0.024, +0.010] | +0.001 [−0.034, +0.012] |
| finish bonus | L (s) | **+6.9 [+2.0, +8.6]** | **+6.3 [+3.6, +8.6]** | **+5.7 [+0.8, +10.6]** |
| | P | **+0.119 [+0.014, +0.552]** | **+0.046 [+0.014, +0.131]** | +0.036 [−0.029, +0.119] |
| progress only | L, P | the same as the finish bonus | the same | the same |

![Every comparison with 5 and 10 pairs](figures/S6c_comparisons.png)

What the table shows:
- **The intervals shrink**, often to half their width. With 5 pairs a single odd seed decides the
  interval's edge; with 10 it no longer does.
- **Mutation is a clear dial.** The weaker either knob (p or σ), the lower the best fitness and the
  slower the lap; the stronger, the higher and faster. With 5 pairs only the σ side showed it.
- **The finish bonus's held-out gain shrinks** from +0.119 to +0.046. It is still the earlier
  checkpoint, not the formula: against the default's first checkpoint that laps every training
  start the difference is +0.000 [+0.000, +0.023] over 10 pairs.
- **finish_bonus and progress still choose the same network in every seed**, now 10 of 10. They
  share the default's history until generation 5 to 36 (`shared_history`).

### The predictions

| | Prediction | Result (10 pairs) | Holds? |
|---|---|---|---|
| K1 | σ = 0.2 stays clearly above in best fitness | +0.067 [+0.038, +0.110] | **Yes** |
| K2 | p = 0.1 becomes clearly above in best fitness | +0.038 [+0.006, +0.085] | **Yes** |
| K3 | N = 20 and N = 100 stay unclear in best fitness | −0.003 [−0.105, +0.060]; +0.034 [−0.096, +0.099] | **Yes** |
| K4 | the time bonus still buys clearly faster laps | L(finish bonus) − L(default) +6.3 s [+3.6, +8.6] | **Yes** |

### S6's own hypotheses with 10 pairs

| | S6 (5 pairs) | S6c (10 pairs) |
|---|---|---|
| N1, a middle population is best | No: N 20 1.235, N 50 1.208, N 100 1.267 | **No**: N 20 1.221, N 50 1.227, N 100 1.251 (median best fitness) |
| M1, diversity rises with p and σ | Yes | **Yes**: p 0.25 < 0.61 < 1.39; σ 0.26 < 0.61 < 2.33 |
| M2, too strong mutation hurts | No, the opposite for σ | **No, the opposite for both**: p 0.1 +0.038 [+0.006, +0.085], σ 0.2 +0.067 [+0.038, +0.110] |
| F1, the time bonus buys speed | Yes, +6.9 s | **Yes**, +6.3 s [+3.6, +8.6] |
| F2, finishing needs a reward | Yes, trivially | **Yes, trivially** (median T 1.0 in both) |
| R2, the time bonus makes the inside line | No | **No**: e_in(default) − e_in(finish bonus) +0.16 m [−0.42, +1.71] |

G1, G2 and R1 already had 10 seeds in S6 and are unchanged.

### Beside S6's rule: the validation pick (exploratory)

![Both picks on the test roads](figures/S6c_picks.png)

| Arm | Q, S6's pick | Q, validation pick | Gain, paired | Same pick | Validation pick − default |
|---|---|---|---|---|---|
| GA default | 0.34 | 0.54 | **+0.210 [+0.098, +0.378]** | 0 of 10 | – |
| random search | 0.32 | 0.68 | **+0.297 [+0.200, +0.451]** | 0 | – |
| N = 20 | 0.26 | 0.56 | **+0.228 [+0.123, +0.380]** | 0 | +0.028 [−0.256, +0.113] |
| N = 100 | 0.41 | 0.52 | +0.090 [+0.000, +0.177] | 1 | −0.051 [−0.213, +0.030] |
| p = 0.005 | 0.33 | 0.57 | **+0.108 [+0.030, +0.191]** | 1 | −0.085 [−0.182, +0.036] |
| p = 0.1 | 0.39 | 0.59 | **+0.183 [+0.133, +0.295]** | 0 | +0.038 [−0.016, +0.068] |
| σ = 0.02 | 0.37 | 0.58 | **+0.138 [+0.043, +0.340]** | 0 | −0.054 [−0.108, +0.072] |
| σ = 0.2 | 0.37 | 0.53 | **+0.169 [+0.029, +0.261]** | 1 | −0.005 [−0.125, +0.030] |
| finish bonus | 0.52 | 0.54 | +0.085 [+0.000, +0.182] | 3 | +0.000 [+0.000, +0.000] |
| progress only | 0.52 | 0.54 | +0.085 [−0.007, +0.182] | 2 | +0.000 [+0.000, +0.000] |

- **The pick matters more than the arm.** Choosing on the validation roads raises Q in every arm,
  by a paired +0.09 to +0.30, clearly in seven of ten. The arms themselves do not differ clearly
  from the default under either rule.
- **Why the finish-bonus arms gain least:** their own rule already takes an early checkpoint (the
  first full finisher, S6 Part C). Their validation pick is a checkpoint from the generations
  they still share with the default GA in 8 (finish bonus) and 9 (progress) of 10 seeds, the same
  network as the default's validation pick, so the paired difference is exactly 0 there.
- **Random search gains most** and has the highest Q under the validation rule (0.68). Its many
  checkpoints are unrelated networks, so the validation roads have more to choose from. This is
  a single exploratory row, not a test.
- Mutation strength, which clearly speeds up laps on the training loop, buys nothing measurable on
  roads never trained on. That repeats S6's message: training-loop fitness is not driving skill.

## Failure analysis

**N = 20, seed 8** (`20261220-224946-ga-s6-n20-s8`) is the only one of the 100 runs that never
lapped the training loop: T = 0, best fitness 0.280 after 304 generations and 40 M steps. Every
other run, including all 9 other N = 20 seeds, laps all 10 starts.

What happened, from its `metrics.jsonl`:
- **Diversity collapsed at once.** It fell from 7.66 in generation 1 to 0.30 in generation 5 and
  stayed between 0.28 and 0.53 for the rest of the run.
- **The best fitness crept** from 0.216 at generation 4 to 0.264 at generation 11, then to 0.280
  over the next 290 generations, without a single finished start.
- **On the exam** its chosen network covers 28 % of two laps on the training loop and crashes on
  every start (training crash rate 1.0).

With only 20 networks, 2 of them elites, a tournament of 3 lets a few early networks fill the
whole population within a handful of generations. Once every network is a small variation of the
same driver, which always crashes at the same place, mutations of size 0.05 rarely find the
change that gets past it. N = 20's best-fitness interval with seeds 5–9 alone (−0.966 at its
lower end) is this one seed. It is the strongest argument in this study for the selection
pressure and diversity questions of L7.5.

## Conclusion

- **S6's mutation findings were real.** With 10 pairs, stronger mutation (σ = 0.2 or p = 0.1)
  clearly raises best fitness and speeds up laps, and weaker mutation (σ = 0.02 or p = 0.005)
  clearly lowers them. M2 is reversed for both knobs, not only σ.
- **Population size still makes no clear difference** at equal steps, but N = 20 can get stuck:
  one of ten seeds never lapped.
- **The time bonus still buys 6 s per lap**, and the finish-only formulas still choose the first
  full finisher, the same network in both formulas.
- **None of the arms drives better on roads it never saw.** Which checkpoint is chosen matters far
  more than any setting tested here.
- **Uncertainty:** one training track and one budget, as in S6. "Unclear" with 10 pairs is a
  stronger statement than with 5, but it is still not proof of no effect.

## What this teaches about AI

Five seeds were enough to see the direction of the biggest effects, but not to separate a small
real effect from noise: p = 0.1 looked "unclear" and was not. A larger sample did not overturn
anything; it sharpened what was there. And a small population is not just a little worse on
average: occasionally it fails completely, which only shows up when there are enough seeds to
catch the rare case.

## Run IDs

All under `runs/` (local, never committed), each with `"study": "S6c"` in `meta.json`. Seeds 0–4
are S6's runs, listed in [S6.md](S6.md).

| Arm | Seed: run ID |
|---|---|
| `finish_bonus` | 5: `20261220-221826-ga-s6-finish-s5`, 6: `20261220-221833-ga-s6-finish-s6`, 7: `20261220-221833-ga-s6-finish-s7`, 8: `20261220-221918-ga-s6-finish-s8`, 9: `20261220-221920-ga-s6-finish-s9` |
| `n100` | 5: `20261220-220256-ga-s6-n100-s5`, 6: `20261220-220256-ga-s6-n100-s6`, 7: `20261220-220256-ga-s6-n100-s7`, 8: `20261220-220256-ga-s6-n100-s8`, 9: `20261220-220256-ga-s6-n100-s9` |
| `n20` | 5: `20261220-224903-ga-s6-n20-s5`, 6: `20261220-224932-ga-s6-n20-s6`, 7: `20261220-224937-ga-s6-n20-s7`, 8: `20261220-224946-ga-s6-n20-s8`, 9: `20261220-224953-ga-s6-n20-s9` |
| `p005` | 5: `20261220-223412-ga-s6-p005-s5`, 6: `20261220-223414-ga-s6-p005-s6`, 7: `20261220-223416-ga-s6-p005-s7`, 8: `20261220-223434-ga-s6-p005-s8`, 9: `20261220-223439-ga-s6-p005-s9` |
| `p01` | 5: `20261220-220256-ga-s6-p01-s5`, 6: `20261220-220256-ga-s6-p01-s6`, 7: `20261220-220256-ga-s6-p01-s7`, 8: `20261220-220256-ga-s6-p01-s8`, 9: `20261220-220256-ga-s6-p01-s9` |
| `progress` | 5: `20261220-221939-ga-s6-progress-s5`, 6: `20261220-221940-ga-s6-progress-s6`, 7: `20261220-223305-ga-s6-progress-s7`, 8: `20261220-223328-ga-s6-progress-s8`, 9: `20261220-223409-ga-s6-progress-s9` |
| `s002` | 5: `20261220-223444-ga-s6-s002-s5`, 6: `20261220-223512-ga-s6-s002-s6`, 7: `20261220-223529-ga-s6-s002-s7`, 8: `20261220-224807-ga-s6-s002-s8`, 9: `20261220-224845-ga-s6-s002-s9` |
| `s02` | 5: `20261220-220256-ga-s6-s02-s5`, 6: `20261220-221729-ga-s6-s02-s6`, 7: `20261220-221729-ga-s6-s02-s7`, 8: `20261220-221819-ga-s6-s02-s8`, 9: `20261220-221820-ga-s6-s02-s9` |
