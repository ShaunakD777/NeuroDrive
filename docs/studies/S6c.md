# Study S6c — Do Study S6's comparisons hold with 10 seeds?

Limitation L7.3 (limitations Phase 7). *Status: predictions written 2026-12-21, before any S6c
run.* The numbers will come from `scripts/study_s6c.py` and go to
[`S6c_results.json`](S6c_results.json).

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
