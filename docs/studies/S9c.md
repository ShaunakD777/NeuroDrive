# Study S9c — Tuning PPO and its critic on the ten training roads

Limitation L10.5, limitations Phase 10. Script: `scripts/study_s9c.py`. Numbers:
`S9c_results.json`. It follows [S13](S13.md), which trained PPO on the ten training roads with
the settings of task 10.7, and [S9b](S9b.md), which tested four changes to PPO one at a time.

> **Status:** predictions written 2026-12-26, before any S9c run. Results follow below them.

## Why

PPO runs on textbook defaults: Adam's rate η 3·10⁻⁴, GAE's λ 0.95, the clip ε 0.2, 10 epochs of
32 minibatches, no entropy bonus, a critic with rate 0.003, and a floor of 0.05 on the policy's
spread σ. The steering σ of S9's runs sat on that floor. Task 10.7 chose these settings from the
literature and a corridor check; no study has tuned them. A win or a loss for PPO, against the GA
or imitation, could be its settings'.

## Design

- **Tuning.** One setting changed at a time, each from S13's ten-road PPO config (seed 20's, with
  only the seed, the tag and the budget changed), 10 M environment steps, seeds 40–44 (no study
  used them for PPO). Ten base settings:

  | Setting | Change |
  |---|---|
  | `default` | none |
  | `lr_1e-4`, `lr_1e-3` | the actor's Adam rate η 1·10⁻⁴ or 1·10⁻³ (default 3·10⁻⁴) |
  | `min_std_01` | the floor on σ 0.1 (default 0.05, where S9's steering σ sat) |
  | `entropy_0003` | entropy bonus c_H 0.003 (S9: 10 of 10 seeds learned with it) |
  | `lambda_09`, `lambda_099` | GAE's λ (default 0.95) |
  | `clip_01` | PPO's clip ε 0.1 (default 0.2) |
  | `epochs_4` | 4 epochs over each rollout (default 10) |
  | `critic_lr_1e-3` | the critic's Adam rate 0.001 (default 0.003) |

  Plus each change of S9b whose main prediction held, as one more setting: the shrinking noise
  (if S2 held), squashed noise (Q1), the growing crash fine (W4), and the finishing bonus with
  γ 0.999 (R3). The script reads `S9b_results.json` when the tuning starts. The rule was fixed
  before any S9b result was known. That makes 50 to 70 runs.
- **The score.** Each run's network is picked by the validation rule under the equal schedule
  (ADR-129). A setting's score V̄ is the median V of its five picks. The test roads and circuits
  are not used to tune.
- **The winner** is the setting with the highest V̄, but only if it beats the default's by at least
  0.03 (S8f's margin); otherwise the default stays. Ties: the earlier setting in the list.
  - *Example.* Default V̄ 0.82, settings at 0.84 and 0.86: only the second wins (0.86 ≥ 0.85).
- **Confirmation** (only if a setting other than the default wins): the winner at 10 M on seeds
  20–29, each from its S13 twin's config with only the tag and the setting changed, so every pair
  starts from the same network. Paired with S13's PPO run of the same seed at the validation pick:
  Q on the 40 test roads and C on the 23 circuits. 10 paired differences, their median and a
  bootstrap 95 % interval. `configs/ppo_tuned.yaml` is written then; `configs/ppo.yaml` stays.

## Predictions (written before any run)

| ID | Prediction | Holds when |
|---|---|---|
| K1 | The default is not the winner | some setting's V̄ is at least 0.03 above the default's |
| K2 | The tuned PPO is not clearly worse on the test roads | paired Q, tuned − S13: the interval reaches 0 or above (S13's PPO is at Q 0.954, near the ceiling, so a clear gain is not expected) |
| K3 | The tuned PPO drives the real circuits better | paired C, tuned − S13: interval above 0 (S13's PPO: 0.663) |

K2 and K3 are not tested if the default wins.

**Estimated time.** A ten-road PPO run took a median 62 min in S13. 50–70 runs with 11 at once:
about 5–6.5 h, then about 20 min of validation. The confirmation: 10 runs, about 1 h, then about
30 min of validation and test drives.

**Commands.** `uv run python scripts/study_s9c.py --list` prints the settings;
`uv run python scripts/study_s9c.py --tune --workers 11`, then
`uv run python scripts/study_s9c.py --confirm --workers 11`; without options it only analyses.
