# Study S7b — Imitation against evolution again: on ten roads, picked on validation roads, with the same chances and 20 seeds. Does a teacher make driving more general?

Limitation L8.1 of `docs/LIMITATIONS_CHECKLIST.md`. The question, the design, the measures and every prediction's rule below were written on 2026-12-26, **before any S7b run**, and committed with the study script `scripts/study_s7b.py`. The results are added below the predictions after the runs; the predictions are not changed.

## Why this study

[Study S7](S7.md) asked whether a teacher (imitation, DAgger) or a score for the whole drive (the GA, random search) makes driving more general. It left the main question open: the teacher methods' median held-out progress was higher, but the intervals included 0 (G1, G2 not supported), because ten seeds fell into two groups. S7's own report named three causes: one training track, a checkpoint rule that stops at the first lap and cannot see generality, and too few seeds. Later work removed each cause: ten training roads (limitation L5.1, [S13](S13.md)), a rule that chooses on separate validation roads (L5.2, [S11b](S11b.md)), and an exam schedule that gives every method the same number of chances to be picked (L8.2, ADR-129). S7b repeats S7 with all three.

## Question and predictions

**Question:** with ten training roads, the validation rule and the same chances, which kind of feedback makes driving more general on roads never seen: a teacher's labels or a score?

Symbols:
- **Q:** a network's average progress on the 40 test roads of `tracks/test/` (the exam's 10 starts, 2 laps; a road and its mirror image averaged first; gentle and tight roads weighted equally), S11's and S13's measure.
- **C:** its average progress on the 23 real circuits of `tracks/circuits/` (5 centred starts, 1 lap).
- **V:** its average progress on the 8 validation roads (`nd validate`), what the rule reads.
- **T:** the share of its 10 training-road starts it finishes (start k on road k mod 10).
- **X:** experience, car-steps the training read (environment steps plus demonstration frames). **X_lap:** X at a run's first examined checkpoint with T = 1 (infinity, "never", when none).
- **The primary pick:** among a run's 10 equal-schedule chances (ADR-129), the checkpoint with the highest V, then the earliest. **Secondary picks:** the same rule among every examined checkpoint ("all"), and the last checkpoint.
- **Clear difference between two arms:** median(a) − median(b) over the 20 seeds, with S11's two bootstrap 95 % intervals (seeds resampled; seeds and roads resampled), both excluding 0 on the same side (10,000 resamples, seed 2026). Two picks of one run are **paired** (S7's paired interval over the per-seed differences). Circuit differences use S7's unpaired interval over the seeds.

The priors: on ten roads at 10 M of experience, S13 found median Q of 0.68 (imitation), 1.00 (DAgger, S11's narrow-start DAgger), 0.74 (GA) and 0.74 (random search), and C of 0.32, 0.76, 0.32 and 0.33. Imitation never finished all ten training roads (0 of 10 runs), DAgger did in 9 of 10. S6b's ten-road GA at 40 M reached Q 0.80 and finished all ten roads in 2 of 10 runs.

| | Prediction, written before any run | Rule | Expected |
|---|---|---|---|
| X1 | A teacher laps its training roads far more cheaply | median X_lap(DAgger) is finite and ≤ 0.1 × median X_lap(GA) and ≤ 0.1 × median X_lap(random search) (a median of "never" counts as infinite) | holds |
| G1 | Cloning generalises better than evolution | Q(imitation) − Q(GA) clear and > 0 | does **not** hold (S13: 0.68 against 0.74, and the GA gains from 40 M) |
| G2 | DAgger generalises better than evolution | Q(DAgger) − Q(GA) clear and > 0 | holds |
| G3 | DAgger generalises better than cloning | Q(DAgger) − Q(imitation) clear and > 0 | holds |
| G4 | The GA and random search do not differ (S6, S7 again) | Q(GA) − Q(random search) not clear | holds |
| C1 | On real circuits DAgger beats the GA | C(DAgger) − C(GA) > 0 with the unpaired interval excluding 0 | holds |
| B1 | No more "two groups" | for imitation and for DAgger, at most 4 of 20 seeds have Q more than 0.25 below their arm's median | holds |
| E1 | The number of chances hardly changes what is picked | for every arm, the paired interval of Q(primary) − Q(all) includes 0 | holds |
| R1 | For imitation the rule beats the last checkpoint | paired Q(primary) − Q(last) > 0, interval excluding 0 | holds |
| R2 | … and for the GA | the same for the GA | does **not** hold (on ten roads V still rises late: S6b) |

**Failure analysis, chosen by a rule written now:** the teacher run (imitation or DAgger) whose primary pick has the lowest Q (ties: the lowest seed, imitation first). It is driven again from its worst start on its worst test road, with the expert's answer at every step (S11b's replay).

## What changed versus what was held fixed

| Arm | S7's config | S7b changes (and nothing else, checked by `check_config` and its test) | Budget | Examined |
|---|---|---|---|---|
| `imitation` | `configs/imitation.yaml`, 300 epochs, `checkpoint_every: 3` | dataset `20261218-151336-expert-s13` (the expert on the 10 training roads, S11's recipe, as S13) | 300 epochs | about 109 times |
| `dagger` | `configs/dagger_wide.yaml` (collection starts ±3 m, ±0.35 rad) | the same dataset; `dagger.tracks` = the 10 roads | 10 rounds × 30 epochs | 11 times |
| `ga` | `configs/ga.yaml`, 40 M environment steps | `fitness.tracks` = the 10 roads (start k on road k mod 10) | 40 M | every new best and the schedule |
| `random_search` | `configs/random_search.yaml`, 40 M | `fitness.tracks` = the 10 roads | 40 M | the same |

Held fixed: the network [7, 16, 16, 2], tanh/tanh, Xavier; observation, action, physics, exam v1; the teacher (the first scripted expert); every learning setting of S7. **Seeds 50–69** for every arm (no study has used them). Baselines made again for S7b: random networks 0–9, the hand-wired neuron, the scripted expert.

Never used for training, tuning or choosing: the 40 test roads and the 23 circuits. The validation roads are read only by the rule.

## Run plan

`uv run python scripts/study_s7b.py --train --only-train --workers 11`, then `--validate` (every examined checkpoint on the validation roads and its own training roads), then `--drive` (the three picks on the test roads, the primary pick on the circuits, the baselines), then the analysis with `--figures`. Estimated from S13's and S6b's runs: random search about 100 min a run, the GA 15, imitation about 20 with its exams, DAgger 6, so about 4 h of training on 11 workers; about 1 h of validation and road drives; about 45 min of test drives.

## Results

*Added 2026-12-26 after the runs; the predictions above are unchanged.* All 80 runs completed (seeds 50–69, run folders `runs/<time>-<method>-s7b-<arm>-s<seed>`, from `20261225-203445-random_search-s7b-random_search-s50` to `20261225-234803-dagger-s7b-dagger-s69`, every id in `S7b_results.json`'s `per_run`), plus the 12 S7b baselines. Training took 3 h 19 min on 11 workers (a random-search run 68 min, the GA 15, DAgger 6, imitation 1.2 min of training plus its exams), validation 1 h 14 min (3,216 checkpoints), the test drives 64 min (287 networks). The analysis, `uv run --with matplotlib python scripts/study_s7b.py --figures`, writes `S7b_results.json`, the same bytes on a second run.

### The four arms at the primary pick

Median [Q1, Q3] over the 20 seeds; Q on the 40 test roads (gentle and tight bands below it), C on the 23 circuits, X the experience the whole run spent.

| Arm | Q | Q gentle | Q tight | C | Runs that ever finished all 10 training roads | X spent | Training time |
|---|---|---|---|---|---|---|---|
| imitation | 0.689 [0.620, 0.795] | 1.000 [1.000, 1.000] | 0.379 [0.240, 0.590] | 0.313 [0.299, 0.380] | 0 of 20 | 45,842 frames | 1.2 min |
| DAgger | **0.982** [0.952, 1.000] | 1.000 [1.000, 1.000] | **0.963** [0.904, 1.000] | **0.594** [0.545, 0.803] | 17 of 20 | 207,349 | 5.8 min |
| GA | 0.799 [0.776, 0.851] | 0.968 [0.938, 0.991] | 0.653 [0.575, 0.715] | 0.320 [0.289, 0.408] | 1 of 20 | 40.97 M | 14.8 min |
| random search | 0.831 [0.797, 0.883] | 0.974 [0.928, 0.986] | 0.699 [0.610, 0.814] | 0.360 [0.327, 0.475] | 0 of 20 | 40.01 M | 68.4 min |

Baselines: the scripted expert Q 1.000 and C 1.000; the hand-wired neuron 0.636 and 0.210; random networks 0.001 and 0.000. No arm's network finished all 23 circuits.

![Each seed's Q and C](figures/S7b_seeds.png)

### The predictions

| | Rule | Measured | Expected | Verdict |
|---|---|---|---|---|
| X1 | median X_lap(DAgger) finite and ≤ 0.1 × the GA's and random search's | DAgger 106,946; the GA and random search "never" (1 GA run of 20 and no random-search run ever finished all ten training roads) | holds | **holds** |
| G1 | Q(imitation) − Q(GA) clear and > 0 | −0.110, intervals [−0.184, −0.011] (seeds) and [−0.201, −0.006] (seeds and roads): clear, but **below** 0 | does not hold | **does not hold** — and the opposite is clear |
| G2 | Q(DAgger) − Q(GA) clear and > 0 | +0.182 [0.135, 0.203] and [0.121, 0.224] | holds | **holds** |
| G3 | Q(DAgger) − Q(imitation) clear and > 0 | +0.292 [0.190, 0.360] and [0.188, 0.366] | holds | **holds** |
| G4 | Q(GA) − Q(random search) not clear | −0.031 [−0.085, 0.021] and [−0.086, 0.028] | holds | **holds** |
| C1 | C(DAgger) − C(GA) > 0, unpaired interval excluding 0 | +0.273 [0.187, 0.479] | holds | **holds** |
| B1 | at most 4 of 20 seeds more than 0.25 below their arm's median, imitation and DAgger | 0 and 0 | holds | **holds** |
| E1 | for every arm the paired interval of Q(primary) − Q(all) includes 0 | imitation 0.000 [0.000, 0.000], DAgger 0.000 [0.000, 0.000], GA −0.005 [−0.024, 0.004], random search 0.000 [0.000, 0.000] | holds | **holds** |
| R1 | imitation: paired Q(primary) − Q(last) > 0, interval excluding 0 | +0.560 [0.338, 0.610]; the last checkpoint's Q is 0.166 | holds | **holds** |
| R2 | the same for the GA | 0.000 [0.000, 0.019]; 8 of 20 GA picks are the last checkpoint | does not hold | **does not hold** |

Every verdict came out as predicted. G1 went further than predicted: plain cloning is not just "not better" than evolution, it is clearly worse on roads it has never seen.

### What the answers mean

1. **Does a teacher make driving more general? It depends on how the teacher teaches.** A teacher that labels the learner's *own* states (DAgger) gives by far the most general driver: 0.98 on the test roads, 0.96 on the tight ones and 0.59 on real circuits, clearly ahead of every other arm on every measure, from 0.5 % of the GA's experience and in less than half its training time (5.8 against 14.8 min). A teacher that only shows its own laps (imitation) gives a driver that is perfect on gentle roads (1.000) but the weakest of all on tight ones (0.38), and below both evolution methods overall. S7's open question is closed: the teacher's advantage is DAgger's, not cloning's.
2. **S7's "two groups" were not the methods.** With 20 seeds, ten roads and the validation rule, no seed of imitation or DAgger is more than 0.25 below its arm's median (B1). S7's split went away together with its one training road and its first-lap rule (which of the two caused it, this study does not separate).
3. **The number of chances hardly matters here.** Giving every method the same 10 chances (L8.2) left DAgger's 20 picks and 13 of imitation's unchanged, and the paired change in Q is 0 for three arms and −0.005 for the GA, with intervals around 0 (E1). It cut the cost of choosing: imitation's validation drives fell from 2.74 M to 0.52 M car-steps, the GA's from 2.18 M to 0.78 M. So S7's imitation was not flattered by its 109 chances; the rule mattered (R1), the number of chances did not.
4. **The GA is still random search** (G4, as in S6, S6c and S7): at 40 M steps on ten roads the two do not differ, and random search's median is even 0.03 higher.
5. **When to stop.** Imitation's last epoch collapses (Q 0.166 against 0.689, R1: the S5g collapse again), so a clone must be picked; the GA's picks are no better than its last generation (R2), so evolution can just be stopped at the end.

![The pick with 10 chances against the pick among every checkpoint](figures/S7b_schedule.png)

### The failure, replayed

The rule chose imitation's seed 59 (`20261225-232558-imitation-s7b-imitation-s59`), the teacher run with the lowest Q (0.526, unit 45). Its worst test road is `test_tight_06` (sharpest bend radius 12 m), where it makes 9.1 % progress; from start 4 it crashes after 152 steps, 2.1 % of the way round, in a left bend of radius 13.1 m at 9.96 m/s. In its last second the expert, asked at every step, would have steered at −0.61 on average and braked in 57 % of the steps; the network steered at +0.20 (between +0.07 and +0.42), the opposite way, with throttle 0.09, braking in 37 %. It never saw a state like this in the expert's laps, which stay on the centreline at the expert's speed; DAgger's labels on its own mistakes are exactly what such a state needs.

### Limitations of this study

- Each arm has its own seeds' networks, so the differences between arms are unpaired; two picks of one run are paired.
- The GA and random search had 40 M steps, the teacher methods far less experience; S7's question was about the kind of feedback at each method's own budget, not at equal experience (that is S11's and S13's).
- One teacher (the first scripted expert) and one network size; S5d and S5e varied those.
- DAgger here is S7's wide DAgger (±3 m, ±0.35 rad collection starts), not S13's narrow one.
