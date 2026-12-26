# Study S9b — Changes to PPO, each tested against S9's stored runs

Limitations Phase 10. Script: `scripts/study_s9b.py`. Numbers: `S9b_results.json`, one key per
part. It follows [S9](S9.md), which trained PPO with seven settings on `train_loop_01`, seeds
10–19, 10 M environment steps. Every part of S9b changes one thing in one of S9's arms and pairs
each new run with S9's stored run of the same seed, its **twin**.

| Part | Limitation | Change | Twin |
|---|---|---|---|
| 1 | L10.1a | the noise shrinks toward the end of training (`policy.shrink`, ADR-133) | `default` |

Parts 2–4 (L10.6, L10.2, L10.4) are added by their tasks, each with its predictions written before
its runs.

## Part 1 — Does shrinking the noise make the exam's driver the practised one? (L10.1a)

> **Status:** predictions written 2026-12-26, before any S9b run. Results follow below them.

### Why

PPO practises with noise. Every action is the network's choice μ plus σε, where ε is a standard
normal draw and σ (one per action, steering and throttle) is learned, kept inside [0.05, 1]. The
Driving Exam drives μ alone, for every method. So the exam tests a driver PPO never practised as.
In S9 the default arm's median exam T at the last checkpoint (the share of the training loop's 10
starts finished) is **0.00**. The same checkpoints driven with their own σ finish **0.89**. A
learner that is meant to be examined without noise should end its practice without noise: the
noise is **annealed**.

### Design

- **The change.** `policy.shrink` = {start 0.5, end 0.9, final_std 0.01}. Let p be the share of
  the 10 M budget driven before an update. The ceiling on σ is 1 while p ≤ 0.5. Between 0.5 and
  0.9 it falls by the same factor for every equal step of p:
  c(p) = (0.01)^((p − 0.5)/0.4). From p 0.9 on it is 0.01. The floor is min(0.05, c(p)). Each
  learned σ is clipped into [floor, ceiling] before the update's practice drives and after every
  optimizer step. σ stays learned.
  - *Example.* p 0.6: c = 0.01^0.25 = 0.316, so a throttle σ of 0.85 becomes 0.316 and a
    steering σ of 0.05 stays. p 0.7: c = 0.1. p 0.8: c = 0.0316 and the floor is 0.0316 too, so
    both σ are 0.0316. From p 0.9 (the last tenth, about 30 updates) both are 0.01, a hundredth
    of full lock.
- **The arm.** `shrink`: S9's `default` config (configs/ppo.yaml, 20 cars from random starts on
  `train_loop_01`, 10 M environment steps) with only `policy.shrink` added; tag
  `s9b-shrink-s<seed>`, seeds 10–19. The script checks that each config differs from its twin's
  stored `config.yaml` only in `policy.shrink` and the tag.
- **The built-in check.** Until p passes 0.5 the range is S9's, and the same generators draw the
  same numbers. So every update up to then must equal the twin's: metrics lines (clock fields
  left out), checkpoints, critic arrays and episode lines byte for byte, exam cards number for
  number. If any differs, the comparison is not one change, and the part stops.
- **The two drivers**, at the last checkpoint and at the checkpoint S9's rule picks (the highest
  T, then the training progress, then the earliest):
  - the **exam**: its own card, T and P;
  - the **noisy driver**: the checkpoint with the σ that drove that update, from the exam's 50
    starts, 5 seeded repeats, by S9's own `NoisyDriver` and generator rule (reused unchanged).
    So the twins' noisy numbers are S9's stored ones; seed 10's twin is driven again to check
    that it gives exactly those numbers.
- **Statistics.** As in S9: the 10 paired differences (shrink − twin), their median and a
  bootstrap 95 % interval (10,000 resamples, seed 2026). "Supported" needs the expected sign and
  an interval that leaves out 0.
  - *Example.* Exam-T differences of 0.9, 0.0 and 1.0 have median 0.9. An interval of
    [0.0, 1.0] touches 0, so the prediction would be "not supported (too uncertain)".
- **Descriptive, no prediction:** P (held-out progress) by both drivers, T at the rule's
  checkpoint, the noisy lap time L, E_lap and E_fin on log10, σ at the last checkpoint, and σ
  against its ceiling over the run.
- **Held-out tracks** are used only to report P. Nothing is chosen or tuned on them.

### Predictions (written before any run)

| ID | Prediction | Holds when |
|---|---|---|
| S1 | With the shrink, the exam's driver is the practised one | at the last checkpoint \|T exam − T noisy\| ≤ 0.1 in at least 9 of 10 seeds (S9 default: median 0.00 against 0.89) |
| S2 | The exam's driver finishes more often than the twin's | paired exam T at the last checkpoint, shrink − twin: median above 0, interval above 0 |
| S3 | Shrinking costs the practised driver nothing | paired noisy T at the last checkpoint, shrink − twin: the interval reaches 0 or above |

**The failure to replay (chosen before the runs):** the seed whose shrink run has the lowest exam T
at the last checkpoint (ties: the lowest training progress, then the lowest seed). Its first failed
exam drive on the training loop is described (how and where it ends), beside the twin's exam drive
and the noisy driver's drive (repeat 0) from the same start.

**Estimated time.** About 55–65 min of training with 10 runs at once (S9's two slowest default
seeds, 11 and 12, took 55 min each with 11 runs at once, the others 27–37 min), plus about 10 min
for the checks and the noisy drives.

**Command.** `uv run python scripts/study_s9b.py --train --only-train --workers 10`, then
`uv run --with matplotlib python scripts/study_s9b.py --figures` (twice: the results file must be
the same bytes both times).
