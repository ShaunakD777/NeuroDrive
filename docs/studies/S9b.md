# Study S9b — Changes to PPO, each tested against S9's stored runs

Limitations Phase 10. Script: `scripts/study_s9b.py`. Numbers: `S9b_results.json`, one key per
part. It follows [S9](S9.md), which trained PPO with seven settings on `train_loop_01`, seeds
10–19, 10 M environment steps. Every part of S9b changes one thing in one of S9's arms and pairs
each new run with S9's stored run of the same seed, its **twin**.

| Part | Limitation | Change | Twin |
|---|---|---|---|
| 1 | L10.1a | the noise shrinks toward the end of training (`policy.shrink`, ADR-133) | `default` |
| 2 | L10.6 | the noise goes in before the network's tanh, so no action is clipped (`policy.squash`, ADR-135) | `default` |

Parts 3–4 (L10.2, L10.4) are added by their tasks, each with its predictions written before its
runs.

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

### Results (2026-12-26)

10 runs of 10 M environment steps, seeds 10–19, trained from 16:23 to 17:14 IST (51 min, 10
processes, one BLAS thread each) at commit `0f43b22` (the study script, committed before the
runs), none dirty. Training took 29–32 min a run, 47 and 50 min for seeds 12 and 11. Command:
`uv run python scripts/study_s9b.py --train --only-train --workers 10`, then
`uv run --with matplotlib python scripts/study_s9b.py --figures`. The analysis ran twice with
byte-identical `S9b_results.json` (SHA-256 `51d7ec86…`). Numbers:
[S9b_results.json](S9b_results.json), key `part1`.

**The checks.**
- Every config differs from its twin's stored `config.yaml` only in `policy.shrink` and the tag.
- **All 10 runs equal their twins in every update before the shrink**: 164 to 4,163 updates a
  seed, the last of them ending between 5.000 M and 5.030 M steps. Metrics lines, checkpoints
  (16–53 a seed), exam cards and critic arrays are the same, as are the episode lines. The first
  shrunk update's ceiling lay between 0.966 and 0.9997.
- Seed 10's twin driven again with its noise gives exactly S9's stored noisy numbers.
- The database mirror lists exactly the 10 run folders.

**What the shrink did to the two drivers, at the last checkpoint.**

![Exam and noisy T per seed, twin and shrink](figures/S9b_shrink.png)

| Seed | Twin: T exam | Twin: T noisy | Shrink: T exam | Shrink: T noisy | Shrink: P exam (twin) |
|---|---|---|---|---|---|
| 10 | 0.00 | 0.82 | 1.00 | 1.00 | 1.000 (0.098) |
| 11 | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 (0.000) |
| 12 | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 (0.000) |
| 13 | 0.00 | 0.96 | 1.00 | 1.00 | 0.126 (0.102) |
| 14 | 0.00 | 1.00 | 1.00 | 1.00 | 1.000 (0.204) |
| 15 | 0.00 | 0.68 | 1.00 | 1.00 | 1.000 (0.066) |
| 16 | 1.00 | 1.00 | 1.00 | 1.00 | 1.000 (0.216) |
| 17 | 0.20 | 0.74 | 1.00 | 1.00 | 1.000 (0.250) |
| 18 | 1.00 | 1.00 | 1.00 | 1.00 | 1.000 (0.225) |
| 19 | 1.00 | 1.00 | 0.00 | 0.00 | 0.107 (0.182) |
| **median** | **0.00** | **0.89** | **1.00** | **1.00** | **1.000 (0.142)** |

Seeds 11 and 12 never learned to drive in either run (they stood still before the shrink began,
as in S9). Both σ end at 0.01 in every seed.

![σ under the shrinking ceiling](figures/S9b_sigma.png)

| ID | Prediction | Result | Holds? |
|---|---|---|---|
| S1 | \|T exam − T noisy\| ≤ 0.1 in at least 9 of 10 seeds | **10 of 10** (every difference is 0.00) | **Yes** |
| S2 | Exam T higher than the twin's, interval above 0 | +0.40 [0.00, +1.00]; per seed +1, 0, 0, +1, +1, +1, 0, +0.8, 0, −1 | **No** (the interval touches 0) |
| S3 | Noisy T not clearly lower than the twin's | 0.00 [0.00, +0.18] | **Yes** |

**Described, no prediction** (paired, shrink − twin, last checkpoint unless said):
- Held-out P by the exam: +0.76 [0.00, +0.84]. Seven runs go from 0.07–0.25 to 1.00. Held-out
  completion C goes from a median 0.00 to 0.75.
- Held-out P with the noise: +0.35 [0.00, +0.80].
- The noisy lap time L: +0.71 s [0.00, +1.91], a little slower. That is 28.3 s against 29.8 s
  in median.
- The rule's checkpoint (the highest T, then the earliest): T and P are 0.00 [0.00, 0.00]. The
  rule picks the first checkpoint that laps, which comes before the shrink in 9 of 10 seeds, so
  it picks the same network as the twin. The exception is seed 13, which first passed the exam
  at 9.92 M steps, during the shrink (its twin never did).
- E_fin (the first update in which 90 % of the practice drives finish) is unchanged in every
  seed: that always happened before the shrink.

**The failure to replay (chosen before the runs): seed 12.** Its last checkpoint, update 8,330,
has exam T 0.00, as do its noisy driver and its twin. Its first exam drive on the training loop
(start 0, at rest on the centreline) ends **stalled after 60 steps** (2 s) at 0 m, 227 m before the
first bend. The noisy driver (repeat 0) and the twin's exam drive end the same way. The car never
moves: the run stood still in 99.8 % of its updates, before and after the shrink. This failure
is S9's standing-still problem (L10.2), not the shrink's.

**Post hoc: seed 19 lost its drive during the shrink.** Its twin passes the exam at the last
checkpoint (T 1.00); the shrink run does not (T 0.00 by both drivers).
- Its practice drives all finished up to about 8.3 M steps, with σ down to 0.024.
- Between 8.3 M and 8.8 M, as σ fell from 0.024 to 0.013, the finished share dropped from 1.00
  to 0.35.
- From about 9.2 M on (σ 0.01) every practice drive crashed, and it stayed that way to the end.

The other seven runs that learned to drive kept finishing all their practice drives at σ 0.01.
Why one run fell apart at small σ is not tested here. One possible reason: with σ near 0.01, a
tiny change in the mean action changes each action's probability a lot, so PPO's clip
([0.8, 1.2] on the probability ratio) can be hit by very small steps.

**What it means.**
1. The shrink does what L10.1a asked. At the end of training, the exam's driver *is* the practised
   driver, in all 10 seeds (S1).
2. It did not cost the practised driver anything that the test could see (S3).
3. The exam's driver finished more often in 5 seeds and less often in one (seed 19). But four
   seeds could not change (two never drove, two were already at 1.00), so the median gain of
   +0.40 is not clear on 10 pairs (S2).
4. The held-out tracks moved most: the last checkpoint finishes a median 75 % of the held-out
   exam drives, against 0 % for the twin. That was not predicted and should be tested on fresh
   seeds and the test roads before it is relied on.
5. The rule S9 and FINAL read picks a checkpoint from before the shrink, so their numbers would
   not change. The gain is at the end of training, where the shrink acts.

## Part 2 — Does in-range noise learn faster? (L10.6)

> **Status:** predictions written 2026-12-26, before any part 2 run. Results follow below them.

### Why

PPO's network ends in a tanh, so its own choice μ lies in [−1, 1]. The practice action is
μ + σε, which can land outside: a throttle of 1.16. The world clips that to 1.0, so the car
drives as it would at 1.0. The learning step, though, treats the action as 1.16 and pulls μ
toward it, where tanh can never get. μ then creeps toward 1, where the tanh's slope 1 − μ² is
nearly 0 and learning slows (the 10.3 Report). How often does this happen? For S9's default
twin of seed 10, 17 % of the throttle draws in its first update were clipped, and 11 % in a
practice rollout at its last checkpoint (measured while the script was written; the study
reports every twin).

**Squashing** moves the nudge *before* the tanh. The draw is u = z + σε, where z is the output
layer's weighted sum (so μ = tanh z), and the car drives a = tanh u. Every action lies inside
(−1, 1), and what the learner thinks it did is what the car did. The log-probability needs a
correction for how much the tanh squeezes the bell curve there:
log π(a) = Σ [log N(u; z, σ) − ln(1 − tanh² u)].

- *Example.* z = 1.0, σ = 0.5, ε = 0.8. Today: μ = 0.762, the draw 1.162 is clipped to 1.0, and
  the pull on μ is toward 1.162. Squashed: u = 1.4 and a = tanh 1.4 = 0.885. Nothing is clipped,
  and the pull on z is toward 1.4, which z can reach. log N(1.4; 1, 0.5) = −0.546, the correction
  is +1.532, so log π = 0.986.

The exam is unchanged: it still drives tanh z, the network's own output. That is now the
*median* draw of the practice driver, no longer its average.

### Design

- **The arm.** `squash`: S9's `default` config (configs/ppo.yaml, 20 cars from random starts on
  `train_loop_01`, 10 M environment steps) with only `policy.squash: true`; tag
  `s9b-squash-s<seed>`, seeds 10–19. The script checks that each config differs from its twin's
  stored `config.yaml` only in `policy.squash` and the tag.
- **What the twins share.** The same first actor and critic (checkpoint 0 and the critic that
  judged update 1, checked byte for byte), the same starts and the same random draws ε. The
  actions differ from the first step (tanh u against clip(μ + σε)), so nothing later can be equal
  and no "identical until" check is possible.
- **The two drivers**, at the last checkpoint and at the checkpoint S9's rule picks: the exam's
  card (T, P, L), and the noisy driver of that checkpoint, 5 seeded repeats of the exam's 50
  starts by S9's own drive function. For the squash runs the noisy driver is the squashed one,
  tanh(z + σε) with the same generators; the twins' numbers are S9's stored ones, and seed 10's
  twin is driven again to check them.
- **How often the world clipped.** For every run: its update 1 collected again with the learner's
  own generators (it must have as many rows as its first metrics line), and one practice rollout
  of its last checkpoint with that checkpoint's σ from fresh seeded starts. Counted: the share of
  drawn numbers outside [−1, 1] (must be 0 for the squash runs) and, for the squash runs, the
  share whose tanh is exactly ±1 in floating point (`saturated_share`, also in every metrics
  line).
- **σ is not on the same scale.** A squash run's σ measures the spread of u, before the tanh;
  near the ends of the tanh the same σ moves the action much less. σ is reported, not compared.
- **Statistics.** As in S9 and part 1: the 10 paired differences (squash − twin), their median and
  a bootstrap 95 % interval (10,000 resamples, seed 2026). E_fin is compared on log10, "never"
  counted as 10 × the budget (8.0).
- **Held-out tracks** are used only to report P. Nothing is chosen or tuned on them.

### Predictions (written before any run)

| ID | Prediction | Holds when |
|---|---|---|
| Q1 | With in-range noise PPO learns to finish its practice drives sooner | paired log10 E_fin, squash − twin: median below 0 and interval below 0 |
| Q2 | Its practised driver's lap is not clearly slower | paired noisy lap time L at the last checkpoint, squash − twin: the interval reaches 0 or below |

**A check, not a prediction:** no action the world receives from a squash run lies outside
[−1, 1].

**Described, no prediction:** the exam's T, P and L and the noisy T and P at the last and the
rule's checkpoint; E_lap on log10; standing still (S9's rule); σ; `saturated_share` over the
run; the twins' clipped shares.

**The failure to replay (chosen before the runs):** the seed with the largest paired log10 E_fin
difference, squash − twin (ties: the lowest seed); if no squash run reaches E_fin, the lowest exam
T at the last checkpoint (ties: the lowest seed). Its last checkpoint's first failed exam drive on
the training loop (if it has none, its held-out exam drive that ended soonest) is described, beside
the twin's exam drive and the squashed noisy driver (repeat 0) from the same start.

**Estimated time.** About 50–60 min of training with 10 runs at once (part 1: 51 min), plus about
15 min for the checks, the clipped shares and the noisy drives.

**Command.** `uv run python scripts/study_s9b.py --part part2 --train --only-train --workers 10`,
then `uv run --with matplotlib python scripts/study_s9b.py --part part2 --figures` (twice: the
results file must be the same bytes both times). `--part part2 --dry-check` first trains 3
updates of seed 10 and checks the first networks and the range of the actions.
