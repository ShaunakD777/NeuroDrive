# Study S9b — Changes to PPO, each tested against S9's stored runs

Limitations Phase 10. Script: `scripts/study_s9b.py`. Numbers: `S9b_results.json`, one key per
part. It follows [S9](S9.md), which trained PPO with seven settings on `train_loop_01`, seeds
10–19, 10 M environment steps. Every part of S9b changes one thing in one of S9's arms and pairs
each new run with S9's stored run of the same seed, its **twin**.

| Part | Limitation | Change | Twin |
|---|---|---|---|
| 1 | L10.1a | the noise shrinks toward the end of training (`policy.shrink`, ADR-133) | `default` |
| 2 | L10.6 | the noise goes in before the network's tanh, so no action is clipped (`policy.squash`, ADR-135) | `default` |
| 3 | L10.2 | the crash fine grows from 0 to 5 over the first 30 % of the budget (`reward.crash_growth`, ADR-136) | `default` and `no_crash_penalty` |
| 4 | L10.4 | a bonus for finishing sooner (`reward.finish_bonus`, ADR-137), with γ 0.999 | `gamma_0999` |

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

> **Status:** predictions written 2026-12-26, before any part 2 run; results added 2026-12-26.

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

### Results (2026-12-26)

10 runs of 10 M environment steps, seeds 10–19, trained from 19:18 to about 20:10 IST with 10
processes, one BLAS thread each, at commit `77a93cf` (the study script, committed before the
runs), none dirty. For part of the time part 3's runs shared the machine, so the clock numbers are
not comparable with part 1's. Command:
`uv run python scripts/study_s9b.py --part part2 --train --only-train --workers 10`, then
`uv run --with matplotlib python scripts/study_s9b.py --part part2 --figures`. The analysis ran
twice with byte-identical `S9b_results.json` (SHA-256 `4cc06346…`). Numbers:
[S9b_results.json](S9b_results.json), key `part2`.

**The checks.**
- Every config differs from its twin's stored `config.yaml` only in `policy.squash` and the tag.
- Every run starts from its twin's networks: checkpoint 0 and the critic that judged update 1
  are byte-identical in all 10 pairs.
- **No action a squash run sent to the world lies outside [−1, 1]**, in update 1 collected again
  or in a practice rollout of the last checkpoint. `saturated_share` (a draw whose tanh is exactly
  ±1 in floating point) is 0 in every update of every run.
- Each update 1 collected again has as many rows as its stored metrics line; seed 10's twin,
  driven again with its noise, gives S9's stored numbers; the database lists the 10 runs.

**How often the twins were clipped** (share of drawn numbers outside [−1, 1], median over seeds):
8.8 % in update 1 (steering 6.4 %, throttle 7.2 %), 8.4 % in a practice rollout of the last
checkpoint (steering 2.2 %, throttle 13.0 %). So about one throttle draw in eight was clipped
once the twins drove well.

**The predictions.**

| ID | Measured (squash − twin, median and 95 % interval) | Verdict |
|---|---|---|
| Q1 | log10 E_fin −0.01 [−1.05, +0.30], 10 pairs | **does not hold**: no clear change in when PPO learns to finish |
| Q2 | noisy lap time L −0.10 s [−31.7, +0.16] | **holds**: the practised driver is not slower |

**Described, no prediction** (last checkpoint, squash − twin):
- *Learning to finish.* 9 of 10 squash runs reach E_fin (the twins: 8 of 10). But the failures
  are not the same seeds. **Seed 19 stood still** in 8,326 of its 8,332 updates (99.9 %) and
  never finished, where its twin learned at 0.76 M steps. Seeds 11 and 12 did the opposite: their
  twins got stuck, the squash runs learned.
- *The noisy driver.* T = 1.0 in 9 of 10 squash runs, against 4 of 10 twins: +0.11 [0.00, +0.63].
- *The exam's driver.* T = 1.0 in 6 of 10 squash runs, against 3 of 10 twins: 0.00 [0.00, +1.00].
  Not clear on 10 pairs.
- *Held-out progress.* Exam P +0.004 [−0.10, +0.06], noisy P −0.06 [−0.14, +0.05].
- *σ.* The steering σ sits on its floor of 0.05 in the median squash run, as in S9; throttle σ
  0.17. (A squash run's σ is measured before the tanh and is not compared.)

**The failure, replayed.** By the rule stated first, seed 19 (the largest E_fin difference, +2.12
on log10: "never" against 0.76 M). Its last checkpoint (unit 8,332) drives the exam's first start
on `train_loop_01` and **stalls after 60 steps (2 s) without moving**; its noisy driver (repeat 0)
does the same. Its σ is [0.050, 0.052], both on the floor. The twin's exam driver finishes from
that start in 1,737 steps. This is S9's standing-still trap: with σ on its floor no car tries
anything else, so nothing is left to learn from.

**What this answers.** In-range noise removes clipping completely and costs the practised driver
nothing in lap time. It does not make PPO learn to finish sooner on this loop: the median paired
change in E_fin is 0. The noisy driver finished every start in more seeds, but on 10 pairs that
is not clear either. The one seed that failed failed in the way S9 explained, by standing still,
which part 3 tests directly.

## Part 3 — Does a crash fine that starts at 0 stop PPO from learning to stand still? (L10.2)

> **Status:** predictions written 2026-12-26, before any part 3 run; results added 2026-12-26.

### Why

In S9, 3 of the 10 default runs never learned to finish, and two of them spent most of their
updates with all 20 cars **standing still**. S9 explained it after the runs (seed 12 in
[S9](S9.md)): a beginner crashes after a few metres. It earns a few tenths and pays the crash fine
C = 5. Standing still earns 0, which is better, so PPO learns to stand still, and once every car
stands still there is nothing left to learn from. The `no_crash_penalty` arm never got stuck.
Without a fine, though, crashing costs nothing, and S9 found that arm crashes more on held-out
tracks.

A fine that **grows** tries to get both: no fine while the driver is a beginner, the full fine
once it can drive.

- *The fine.* C(p) = C·min(1, p/p_g), with C = 5 (reward v1's), p_g = 0.3 and p the share of the
  10 M step budget used before the update.
- *Break-even distance.* A drive that crashes after d metres returns k·d − C(p), and standing
  still returns 0, so a crash beats standing still once d > C(p)/k, with k = 0.1 per metre. With
  the full fine that is 50 m. With this schedule the first update (p = 0) has no fine at all.
  After 300,000 steps (p = 0.03, about 10 default updates) the fine is 0.5 and the break-even
  distance 5 m. After 1.5 M steps it is 2.5, or 25 m, and from 3 M steps on it is the full 5, or
  50 m.

### Design

- **The arm.** `grow_crash`: S9's `default` config with only `reward.crash_growth: 0.3`; tag
  `s9b-grow_crash-s<seed>`, seeds 10–19, 10 M environment steps on `train_loop_01`. The script
  checks that each config differs from its `default` twin's stored `config.yaml` only in that key
  and the tag.
- **Two twins of each seed**, S9's stored runs: `default` (the full fine from the start) and
  `no_crash_penalty` (no fine ever). All three start from the same networks and draw the same
  random numbers.
- **An exact check.** Update 1 drives with fine 0. Its practice drives are therefore the `default`
  run's (the fine changes the score, not the driving), and everything it learns from them is the
  `no_crash_penalty` run's. So the update-1 metrics line, episodes line and checkpoint 0 must equal
  the `no_crash_penalty` twin's (clock fields and the new `crash_penalty` left out), and its
  drives' lengths and endings the `default` twin's. From update 2 on the fine is above 0, and the
  runs part.
- **Standing still** is S9's rule: an update in which every practice drive was ended as stalled at
  the first moment the stall rule is checked (2 s).
- **The two drivers**, at the last checkpoint and at the checkpoint S9's rule picks: the exam's
  card and the noisy driver of that checkpoint, 5 seeded repeats of the exam's 50 starts by S9's
  own drive function (as in part 1; seed 10's `default` twin is driven again to check S9's stored
  numbers).
- **Statistics.** As in S9: 10 paired differences, their median and a bootstrap 95 % interval
  (10,000 resamples, seed 2026). E_fin is compared on log10, "never" counted as 8.0.
- **Held-out tracks** are used only to report P. Nothing is chosen or tuned on them.

### Predictions (written before any run)

| ID | Prediction | Holds when |
|---|---|---|
| W4 | Every seed learns to finish, and none gets stuck standing still | all 10 seeds reach E_fin, and no seed has every car standing still in more than half its updates (S9 default: 8 of 10 reached E_fin; two stood still for most of the run) |
| W5 | The growing fine does not cost the driving that no fine gets | paired grow_crash − no_crash_penalty at the last checkpoint: the intervals of the exam's T and of held-out P both reach 0 or above |
| W6 | Seed 12 does not stand still where the default did | in seed 12's update 12 fewer than half of the cars stand still (stalled share below 0.5; S9 default: 1.0) |

**The explanation's test.** S9's explanation predicts W4 and W6. If either fails, the
explanation is refuted for this schedule.

**Described, no prediction:** the paired differences against both twins of the exam's and the
noisy driver's T and P, of P at the rule's checkpoint, and of E_fin and E_lap on log10; standing
still per seed in all three arms; seed 12's early updates beside S9's table; the fine over each
run.

**The failure to replay (chosen before the runs):** the seed whose `grow_crash` run has the
lowest exam T at the last checkpoint (ties: the lowest training progress, then the lowest seed).
Its first failed exam drive on the training loop is described, beside the `default` twin's mean
driver and the noisy driver from the same start (part 1's rule).

**Estimated time.** About 50–60 min of training with 10 runs at once, plus about 10 min for the
checks and the noisy drives.

**Command.** `uv run python scripts/study_s9b.py --part part3 --train --only-train --workers 10`,
then `uv run --with matplotlib python scripts/study_s9b.py --part part3 --figures` (twice: the
results file must be the same bytes both times). `--part part3 --dry-check` first trains 3
updates of seed 10 and checks update 1 against both twins.

### Results (2026-12-26)

10 runs of 10 M environment steps, seeds 10–19, trained from 19:36 to 20:29 IST with 10
processes beside part 2's last runs, at commit `d642c9d` (the study script, committed before the
runs). The runs are marked dirty: two documentation files of L10.6 (CLAUDE.md and the glossary)
were not yet committed when they started; no code was. Command:
`uv run python scripts/study_s9b.py --part part3 --train --only-train --workers 10`, then
`uv run --with matplotlib python scripts/study_s9b.py --part part3 --figures`. The analysis ran
twice with byte-identical `S9b_results.json` (SHA-256 `2ebbf36f…`). Numbers:
[S9b_results.json](S9b_results.json), key `part3`.

**The checks.**
- Every config differs from its `default` twin's stored `config.yaml` only in
  `reward.crash_growth` and the tag.
- **Update 1 of every run drove with fine 0 and equals the `no_crash_penalty` twin's update 1 in
  every number** (metrics line, episodes line, checkpoint 0), and its practice drives are the
  `default` twin's (same lengths and endings), in all 10 seeds.
- The fine reached 5 after 3.01 to 3.07 M steps (updates 113 to 727).
- Seed 10's `default` twin, driven again with its noise, gives S9's stored numbers; the database
  lists the 10 runs.

**The predictions.**

| ID | Measured | Verdict |
|---|---|---|
| W4 | 8 of 10 seeds reach E_fin; **no seed** has every car standing still in more than half its updates (at most 4.5 % of a run's updates; S9 default: 49 % in seed 11, 99.8 % in seed 12) | **does not hold**: seeds 11 and 14 never learn to finish |
| W5 | grow_crash − no_crash_penalty: exam T 0.00 [−1.00, 0.00], held-out P −0.02 [−0.10, +0.02] | **holds** (both intervals reach 0), only just for T |
| W6 | seed 12's update 12: 0 % of cars standing still (S9 default: 100 %) | **holds** |

**The explanation's test.** By the rule written before the runs, W4 failing refutes S9's
explanation for this schedule. *(Post hoc)* the failure is of a different kind from the one the
explanation is about: no seed stood still. Seeds 11 and 14 got going and then got stuck
**crashing**. Over their last 20 updates every practice drive crashed, after 395 and 251 steps on
average, with the steering σ on its floor of 0.05. The standing-still trap itself is gone in all
10 seeds. Seed 12 now looks like the no-fine run in S9's table (update 12: every car crashing on
the way, mean return 18.0, beside 14.6 without a fine and 0.07 with the full fine), and by update
60 it returns 132.6 where the default twin stood still at 0.01.

**Described, no prediction.**
- *Against the `default` twin:* exam T 0.00 [0.00, +0.80], noisy T 0.00 [−0.06, +0.26], held-out
  P +0.02 [−0.04, +0.32], log10 E_fin +0.08 [−0.13, +0.35]. The default's two stuck seeds (11, 12)
  became one stuck-crashing seed (11) and one that learned (12); seed 14 went the other way.
- *Against `no_crash_penalty`:* exam T 0.00 [−1.00, 0.00] (3 seeds worse, 1 better), noisy T
  0.00 [−0.49, 0.00], log10 E_fin +0.04 [−0.05, +0.92]. The no-fine arm reached E_fin in 10 of
  10 seeds.

**The failure, replayed.** By the rule stated first, seed 11 (exam T 0 at the last checkpoint,
the lowest training progress). Its last checkpoint (unit 1,238) drives the exam's first start on
`train_loop_01` and **crashes after 237 steps at 172.7 m**, 54 m before the first bend, a left
bend of radius 39.5 m. Its noisy driver (repeat 0) crashes after 485 steps. The `default` twin
from that start stalls after 2 s without moving.

**What this answers.** A fine that starts at 0 removes the standing-still trap S9 found: no seed
stood still, and seed 12, S9's example, learned. But it did not make every seed learn to finish,
so the prediction as written fails. Two seeds were caught by a second trap, crashing at the same
place with the steering noise on its floor, which the full fine from the start had not produced
in those seeds. The no-fine arm, which never fines a crash, learned in all 10.

## Part 4 — Does a bonus for finishing sooner make PPO faster, and does it find a racing line? (L10.4)

> **Status:** predictions written 2026-12-26, before any part 4 run; results added 2026-12-26.

### Why

Reward v1 pays 0.1 per metre along the **centreline**. It pays for distance, not for time: a car
that hugs the inside of the loop is paid as much as one that drives a racing line. In S9 no run
drove a racing line (wide at entry, inside at the apex, wide at exit). The runs cut the inside
instead.

A reward for time could change that, but PPO only sees rewards a few seconds ahead. The discount
γ = 0.99 halves a reward's weight every 69 steps (2.3 s). Seen 30 s (900 steps) before the
finish, a reward is worth 0.99⁹⁰⁰ = 0.0001 of itself: nothing. With γ = 0.999 it is worth
0.999⁹⁰⁰ = 0.41.

- *The bonus.* A car that finishes its 2 laps at t seconds gets B·(1 − t/T) in its finishing step,
  with T = 92 s, the time limit, and B = β·k·2L = 1 · 0.1 · 1,462 = 146.2, as large as the whole
  drive's progress reward.
- *Example.* Finishing at 60 s pays 146.2 · (1 − 60/92) = 50.9; at 58 s it pays 54.0. Two
  seconds sooner earn 3.2 more. Seen 30 s earlier with γ 0.999 that is 3.2 · 0.41 = 1.3, about
  as much as 13 m of progress.

**Why the answer may still be "no racing line".** PPO's best training laps in S9 (28.3 s) and
S10 (28.0 s) are already about as fast as the full-power racing expert's: 56.3 s for two laps
from rest ([S5d](S5d.md)). For the GA, S6b part 2 found that closing the inside shortcut changed
neither its line nor its speed. So on this loop the inside line may simply be fast.

### Design

- **The arm.** `finish_bonus`: S9's `gamma_0999` config (configs/ppo.yaml with γ 0.999) with only
  `reward.finish_bonus: 1.0`; tag `s9b-finish_bonus-s<seed>`, seeds 10–19, 10 M environment steps
  on `train_loop_01`. The script checks that each config differs from its twin's stored
  `config.yaml` only in that key and the tag.
- **The twin** is S9's `gamma_0999` run of the same seed. It has the same γ, so the bonus is the
  only change.
- **An exact check.** The two rewards differ only in a step in which a car finishes. So every
  update before the twin's first update with a finished practice drive must equal the twin's, bit
  for bit: metrics lines, checkpoints, critics, exam cards and episode lines (part 1's check, cut
  at that update instead of at the shrink).
- **The lap and the line**, both S9's own measures of the noisy driver at the last checkpoint: the
  lap time L on the training loop (5 repeats of the exam's 50 starts, 92 s when no drive
  finishes), and the line through the bends: e_in, the offset toward the inside at the apex, and
  e_wide and e_exit at entry and exit. The expert's e_in is S9's stored 0.631 m.
- **Statistics.** As in S9: 10 paired differences, their median and a bootstrap 95 % interval
  (10,000 resamples, seed 2026). The lap is compared over the seeds where both drivers finish, as
  in S9's post hoc lap comparison.
- **Held-out tracks** are used only to report P. Nothing is chosen or tuned on them.

### Predictions (written before any run)

| ID | Prediction | Holds when |
|---|---|---|
| R3 | The noisy driver laps faster than its twin | paired L, finish_bonus − twin, over the seeds where both finish: interval below 0 (S9: γ 0.999 lapped 1.56 s slower than the default) |
| R4 | Still no finishing run drives a racing line | no finishing run's noisy driver is wide at entry (e_wide > 0), deeper inside than the expert at the apex (e_in > 0.631 m) and wide at exit (e_exit > 0) |
| R5 | It cuts the apex deeper than its twin | paired e_in, finish_bonus − twin: interval above 0 |

**Described, no prediction:** the exam's and the noisy driver's T, P and L; P at the rule's
checkpoint; E_fin and E_lap on log10; the mean distance from the centreline; which side each run
keeps to; each run's first finished practice drive.

**The failure to replay (chosen before the runs):** the seed whose `finish_bonus` run has the
lowest exam T at the last checkpoint (ties: the lowest training progress, then the lowest seed).
Its first failed exam drive on the training loop is described, beside the twin's mean driver and
the noisy driver from the same start (part 1's rule).

**Estimated time.** About 50–60 min of training with 10 runs at once, plus about 10 min for the
checks and the noisy drives.

**Command.** `uv run python scripts/study_s9b.py --part part4 --train --only-train --workers 10`,
then `uv run --with matplotlib python scripts/study_s9b.py --part part4 --figures` (twice: the
results file must be the same bytes both times). `--part part4 --dry-check` first trains 3
updates of seed 10 and compares them with its twin.

### Results (2026-12-26)

10 runs of 10 M environment steps, seeds 10–19, trained from 20:32 to 21:26 IST (9 processes at
once, seed 19 after the first finished) at commit `f146717`, which holds the study script
`06dc7ed`. Nine runs are marked dirty: L10.6's results and documentation were not yet committed
when they started; no code was. Command:
`uv run python scripts/study_s9b.py --part part4 --train --only-train --workers 9`, then
`uv run --with matplotlib python scripts/study_s9b.py --part part4 --figures`. The analysis ran
twice with byte-identical `S9b_results.json` (SHA-256 `eaa44c91…`). Numbers:
[S9b_results.json](S9b_results.json), key `part4`.

**The checks.**
- Every config differs from its twin's stored `config.yaml` only in `reward.finish_bonus` and the
  tag.
- **Every run equals its `gamma_0999` twin, bit for bit, in every update before the twin's first
  finish**: metrics lines, checkpoints, critics, exam cards and episode lines, from 19 updates
  (seed 15) to the whole run. Seeds 11 and 19 never had a practice drive finish, so the bonus never
  paid and they equal their twins through all 2,041 and 8,333 updates.
- Seed 10's twin, driven again with its noise, gives S9's stored numbers; the database lists the
  10 runs.

**The predictions.**

| ID | Measured (finish_bonus − twin, median and 95 % interval) | Verdict |
|---|---|---|
| R3 | noisy lap L −1.21 s [−1.64, −0.77], the 8 seeds where both finish; faster in all 8 | **holds** |
| R4 | 1 of 8 finishing runs drives wide, inside, wide: seed 17 (e_wide +0.63 m, e_in 0.96 m against the expert's 0.63, e_exit +2.28 m) | **does not hold** |
| R5 | e_in +0.22 m [−1.78, +1.32], 8 pairs | **does not hold**: no clear change in the cut |

**Described, no prediction.**
- *The lap.* The bonus runs lap in 28.45–29.36 s (median 28.96 s over the 8 finishing seeds), the
  twins in 29.56–31.00 s (median 30.02 s). The bonus wins back most of what γ 0.999 cost, but not
  all of it: S9's `default` (γ 0.99, no bonus) has a median noisy lap of 28.3 s.
- *The exam.* T 0.00 [0.00, +0.10], noisy T 0.00 [0.00, +0.02]. Both arms finish the exam's
  training starts in the same seeds. Held-out P +0.08 [0.00, +0.40] in the exam and +0.18
  [0.00, +0.59] with noise; the exam's lap −0.88 s [−1.27, 0.00].
- *The line.* 7 of the 8 finishing runs keep to the left of the road (median side offset beyond
  1 m), as 7 of the twins' 8 did. Seed 17 is the exception: it keeps near the centre (−0.41 m)
  and drives the only racing line seen in any S9 or S9b run. Its lap, 29.36 s, is the slowest of
  the eight bonus runs.
- *Learning to finish.* Unchanged: log10 E_fin 0.00 [−0.01, +0.05]. The first finished practice
  drive came after 0.19 to 0.74 M steps, and only then could the bonus act.

**The failure, replayed.** By the rule stated first, seed 19 (exam T 0, the lowest training
progress). It stood still in 99.9 % of its 8,333 updates, as its twin did, with σ on its floor
(0.052, 0.052). Its exam drive from the first start stalls after 2 s without moving, and so do its
noisy driver and its twin's exam driver. A bonus paid at the finish cannot help a run that never
finishes.

**What this answers.** Paying for time works for speed: with the bonus, every finishing seed laps
faster than its twin, by 1.2 s in the median. It does not produce a racing line: one seed of
eight found one, and that seed was the slowest. The cut at the apex did not change clearly. This
fits the re-check before the runs. On this loop the inside line is about as fast as a racing
line, so a reward for time has no reason to prefer one.
