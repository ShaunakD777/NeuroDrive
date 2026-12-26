# Study S8f — Tuning ES: more seeds, combined settings and weight decay

Limitation L9.3, limitations Phase 9. Script: `scripts/study_s8f.py`. Numbers:
`S8f_results.json`. It follows [S8a](S8a.md), which ran ES with settings from a two-seed pilot,
and [S8c](S8c.md), which ran the same ES on the ten training roads.

> **Status:** predictions written 2026-12-26, before any S8f run. Results follow below them.

## Why

ES moves one network, the centre θ. Each generation it tries N nudged copies θ + σε (σ, the
noise scale, sets how far a nudge goes; ε is a list of standard normal numbers, one per weight),
estimates from their scores which way the score rises, and lets Adam take a step of rate η that
way. Task 9A.2 chose σ 0.05 and η 0.05 from a pilot of two seeds. S8a tried only η 0.02 beside
it, never σ, never both together, and never weight decay (which arrived later, limitation L4.2).
A win or a loss for ES could be its settings'.

## Design

- **Tuning.** Eleven settings. Nine are σ ∈ {0.02, 0.05, 0.1} × η ∈ {0.02, 0.05, 0.1}, the
  default (σ 0.05, η 0.05) among them, so both settings change together. Two add decoupled
  weight decay λ at the default σ and η: `decay01` (λ 0.1) and `decay1` (λ 1). Decay pulls every
  weight towards 0 by η·λ·θ a step: with η 0.05 and λ 1 a weight of 2.0 loses 0.1 a generation
  besides its ES step; with λ 0.1 it loses 0.01. Each setting is S13's ten-road ES config (seed
  20's, with only the seed changed) with the setting's changes, 10 M environment steps, seeds
  40–44 (no study used them for ES), 55 runs. At 10 M S8c's ES centre does not yet finish every
  training road (its centre fitness was 0.72 at 9.2 M in seed 20), so the settings have room to
  differ. Each run's network is picked by the validation rule under the equal schedule; a
  setting's score is the median V of its five picks. The test roads are not used to tune.
- **The winner** is the setting with the highest score, if that score beats the default's by at
  least 0.03. Otherwise the default stays. Ties go to the earlier setting.
- **Confirmation** (only when the winner is not the default): the winner is trained at 10 M on
  seeds 20–29, each S13 twin's own config with only the tag and the setting changed, so every
  pair starts from the same network. It is compared, paired by seed, with the S13 twins on Q
  (the 40 test roads), with C (the 23 circuits) beside it. At 40 M S8c's ES already scores
  Q 1.000 in its median run, so 10 M is where a gain can show. If it wins,
  `configs/es_tuned.yaml` is written; `configs/es.yaml` stays as it is.
- *Example of the score.* Five picks with V 0.90, 0.95, 0.80, 1.00 and 0.85 give a median of
  0.90. Against a default of 0.86 that setting wins (0.90 ≥ 0.86 + 0.03); against 0.88 it does
  not.

## Predictions (written before any run)

| ID | Prediction | Holds when |
|---|---|---|
| T1 | The pilot's choice is not the best: some setting beats the default by the margin | the winner is not `default` |
| T2 | Weight decay does not help ES | neither `decay01` nor `decay1` reaches the default's median V + 0.03 |
| T3 | The winner also drives the test roads better at 10 M, on fresh seeds | paired median Q tuned − default > 0, interval above 0 |

**Estimated time.** Tuning: about 25 min of training and 12 min of validation with 11 workers.
Confirmation: about 10 min of training and 10 min of validation and test drives.
