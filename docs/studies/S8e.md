# Study S8e — Tuning NEAT's species settings

Limitation L9.2, limitations Phase 9. Script: `scripts/study_s8e.py`. Numbers:
`S8e_results.json`. It follows [S8b](S8b.md), which ran NEAT on untuned defaults, and
[S8c](S8c.md), whose shipped-NEAT arm it is compared with.

> **Status:** predictions written 2026-12-26, before any S8e run. Results follow below them.

## Why

NEAT sorts its genomes into species by a compatibility distance δ. A genome joins a species when
δ is below the threshold δ_t, and δ_t moves by a step after each generation, towards a target
number of species. S8b and 9B.4a ran the defaults as shipped: target 10, step 0.3, floor 0.3,
start 3.0, N_g = 1 below 20 genes, N 50. There the threshold swung over its whole range, and a
population of 150 was never tried. A loss for NEAT could be the settings' fault.

## Design

- **Tuning.** Eight settings, one factor at a time. Each is S13's ten-road NEAT config (seed
  20's, with only the seed changed) with the setting's change:

  | Setting | Change |
  |---|---|
  | `default` | none |
  | `target5` | target 5 species |
  | `target20` | target 20 species |
  | `step01` | threshold step 0.1 |
  | `fixed1` | no target: a fixed threshold of 1.0 |
  | `norm0` | always divide by the genome size (`normalise_from: 0`) |
  | `n150` | 150 genomes |
  | `n150_target20` | 150 genomes and a target of 20 species |

  10 M environment steps, seeds 40–44 (no study used them for NEAT), 40 runs. Each run's
  network is picked by the validation rule under the equal schedule. A setting's score is the
  median V of its five picks (the 8 validation roads; the test roads are not used to tune).
- **The winner** is the setting with the highest score, if that score beats the default's by at
  least 0.03. Otherwise the default stays. Ties go to the earlier setting in the table.
- **Confirmation** (only when the winner is not the default): the winner is trained at 40 M on
  seeds 20–29 from the S13 twins, which is S8c's `neat` recipe with the winner's change. It is
  compared with S8c's `neat` runs, paired by seed, on Q (the 40 test roads), with C (the 23
  circuits) beside it. If it wins, `configs/neat_tuned.yaml` is written. `configs/neat.yaml`
  stays as it is.

## Predictions (written before any run)

| ID | Prediction | Holds when |
|---|---|---|
| N1 | The default's threshold swings: it falls to its floor 0.3 and later climbs back to at least 2.7 | in at least 4 of the 5 default tuning runs |
| N2 | Some setting beats the default by the margin | the winner is not `default` |
| N3 | The winner also generalises better than the shipped NEAT at 40 M | paired median Q tuned − shipped > 0, interval above 0 |

**Estimated time.** Tuning: about 35 min of training and 5 min of validation with 11 workers.
Confirmation: about 30 min of training and 10 min of validation and test drives.

## Results (2026-12-26)

40 tuning runs of 10 M environment steps (8 settings × seeds 40-44), 27 min of training with 11
workers, then 379 candidates on the validation roads (9 min). Command: `uv run --with matplotlib
python scripts/study_s8e.py --tune --workers 11`. Numbers: [S8e_results.json](S8e_results.json).

| Setting | median V of the five picks |
|---|---|
| `default` | 1.000 |
| `target5` | 1.000 |
| `target20` | 0.998 |
| `fixed1` | 0.996 |
| `step01` | 0.989 |
| `norm0` | 0.979 |
| `n150_target20` | 0.978 |
| `n150` | 0.951 |

| ID | Verdict | Numbers |
|---|---|---|
| N1 | does not hold | 0 of 5 default runs swing back: within 10 M (about 20 generations) the threshold falls from 3.0 by 0.3 a generation to 0.3-0.6 and climbs back only part of the way (seed 42 to 2.1) |
| N2 | does not hold | the winner is `default`: no setting beats it by 0.03; four settings tie within 0.02, at V's ceiling |
| N3 | not tested | the design trains the confirmation only for a winner that is not the default |

**What it says.** On the ten training roads the shipped species settings already reach V = 1.00
in three of five runs at 10 M; tuning has no room to show a gain on these roads. 150 genomes are
worse at an equal budget (0.95): three times the genomes means a third of the generations (5-10
picked units against 13-21). `configs/neat.yaml` stays as it is; no `configs/neat_tuned.yaml` is
written. N1's window was too short: S8b saw the swing over 40 M; 10 M covers only the first fall.
