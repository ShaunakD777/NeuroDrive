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

*Added after the runs.*
