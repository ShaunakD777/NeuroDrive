# Study S1c — The hand-wired driver with its stuck knobs freed

Limitations Phase 1 (follow-up to [Study S1](S1.md) and [Study S1b](S1b.md); ADR-100).

S1 and S1b tested one hand-wired neuron that steers at a fixed throttle. Their Reports left
several knobs stuck: the neuron cannot brake, sigmoid cannot steer left, it reads only two rays,
and it was never tested with noise, other physics or other starting speeds. S1c frees them one at
a time. It is shared by the Phase 1 limitation tasks and grows in parts. Each part writes its
predictions here before its runs and never changes an earlier part. All numbers are in
`docs/studies/S1c_results.json`, one key per part, and come from `scripts/study_s1c.py`.

---

## Part 1 — Braking (limitation L1.1)

### Question and hypotheses

**Question.** S1b found that no fixed throttle finishes half-size Monza: 0.19 survives but needs
392 s for 2 laps (limit 363 s), and anything faster crashes in a chicane. It concluded that the
driver fails because it cannot brake, not because its weights are badly chosen. Does a second
hand-wired neuron that controls the throttle, and so can brake, finish Monza?

**The driver.** The S1 steering neuron is unchanged: steer = tanh(−12 · d_left + 12 · d_right),
with d_left and d_right the far-left and far-right rays. A second neuron sets the throttle:

- throttle = tanh(w_c · c + w_v · v + b), where c is the centre ray (distance ahead ÷ 50 m,
  capped at 1), v the speed reading (speed ÷ 30 m/s), w_c and w_v its weights and b its bias.
  Negative throttle brakes (16 m/s² at −1).
- The throttle is zero at the **aim speed** 30 · (w_c · c + b) / (−w_v) m/s. Below it the car
  accelerates, above it the car brakes. With w_c = 4, w_v = −4, b = 0 the aim speed is 30 · c:
  30 m/s on a clear road, 12 m/s with a wall 20 m ahead, which is the grip speed of Monza's T1-T2
  chicane (12.5 m/s).
- Together the two neurons are a 7 → 2 network with no hidden layer
  (`experiment/baselines.two_neurons_network`). With w_c = w_v = 0 and b = atanh(0.24) it is the
  old neuron exactly.

**Hypotheses** (written 2026-12-17, before any run of this part; the L1.1 Brief states the same):

- **H1 (the brake was what was missing).** At least one grid setting finishes 10 of 10 on both
  training tracks, and on `monza_cw` within 363 s.
- **H2 (how it gets there).** The chosen setting is fast on straights and slow before bends: its
  aim speed is above 19 m/s at c = 1 and below 13 m/s at c = 0.3. Driven from the start line of
  `monza_cw`, its throttle goes below 0 in the last 100 m before the T1-T2 chicane.
- **H3 (the loop gets faster).** On `train_loop_01` the chosen setting still finishes 10 of 10,
  with a median best lap shorter than the old neuron's 38.2 s.
- **H4 (held-out tracks).** Its held-out completion in the Driving Exam is above the old neuron's
  0.25, and it finishes at least 5 of 10 on `monza_ccw` (the same road driven the other way, never
  used for choosing).
- **H5 (controls).** The chosen setting with both throttle signs flipped (w_c negative, w_v
  positive) never finishes `monza_cw`. Throttle weights of zero with b = atanh(0.24) give the old
  neuron's numbers exactly.

A risk named in advance: the steering weights −12 / +12 were tuned at 19 m/s. At higher speeds
the same steering may weave on straights. This part keeps the steering fixed; steering inputs are
part of limitation L1.3.

**The verdict of L1.1** follows its Brief: ✅ if the old numbers come back exactly, the chosen
setting finishes 10 of 10 on `monza_cw`, it takes the exam beside the old neuron, and the tests
pass; ◑ if only the `monza_cw` target is missed but the driver gets further than the fixed
throttle's best (median 0.924 of 2 laps); ✗ if no braking setting beats the fixed throttle there.

### What changed versus what was held fixed

- **Changed:** a throttle neuron replaces the fixed throttle (its weights w_c, w_v and bias b).
- **Held fixed:** the steering neuron (−12 / +12, bias 0, tanh), physics v1, observation v1, the
  exam's rules (2 laps, the per-track time limit of ADR-022, the stall rule), the ten exam-like
  starts.

### Setup

1. **Reproduce first.** The old neuron's numbers must come back exactly before anything new is
   trusted: S1's 86.23 s on `train_loop_01` (90 s limit) and from the start line, S1b's 92 s
   re-check, S1b's baseline on `monza_cw` and `monza_ccw` (every car's crash place, time and
   speed), the same drives by the old neuron written as the two-neuron network, and its exam card
   as S7 recorded it (training 1.00, held-out 0.25, held-out median progress 0.2336).
2. **Grid** of 180 throttle neurons: w_c ∈ {2, 4, 6, 8, 12, 16}, w_v ∈ {−2, −4, −6, −8, −12, −16},
   b ∈ {−2, −1, 0, 1, 2}. Each drives the ten exam-like starts of the two **training** tracks,
   `train_loop_01` (92 s) and `monza_cw` (363 s), all 1,800 cars of a track in one world, scored
   by the code that scores every evolution method (`random_search.evaluate`).
3. **Choice**, on the training tracks only: among settings that finish 10 of 10 on both, the
   fastest median finish on `monza_cw`, ties broken by the loop; if none, the most finishes over
   both, then the highest median progress on `monza_cw`.
4. **Confirmation** in a batch of exactly 10 cars, as the exam drives (a batch of 1,800 can differ
   in the last bits). If it disagrees with the grid, the next setting by the same rule is taken.
5. The chosen setting from ten seeded random starts (seeds 0 to 9, as S1b's E7) on both training
   tracks, and from the start line of `monza_cw`, where its throttle before T1-T2 is read.
6. Controls on `monza_cw`: flipped throttle signs; the old neuron as the network.
7. The baselines `two_neurons` (the chosen setting, `configs/baselines/two_neurons.yaml`) and
   `hand_neuron`, made with study tag S1c, each with its Driving Exam v1 card. The held-out tracks
   are driven only here, once.
8. The new driver's first failed exam drive, replayed with the numbers the Network view shows.

Commands: `uv run python scripts/study_s1c.py --drive`, then `--baselines`, then
`uv run --with matplotlib python scripts/study_s1c.py --figures`.

Run on 2026-12-17 from commit `8e9b080` (the study script, committed before the runs). The grid
and its checks took about 3 minutes; the two baseline runs `20261217-133435-two_neurons-baseline`
and `20261217-133441-hand_neuron-baseline` (study S1c) 11 s. The post-hoc analysis (`--analyse`)
was added after the grid was seen and drives one replay only.

### Results

**The old numbers came back exactly.** All nine checks were the same, number for number: S1's
86.23 s (90 s limit) and its start-line drive, S1b's 92 s re-check, S1b's baseline on `monza_cw`
and `monza_ccw` (every car's crash place, time and speed), the same drives by the old neuron
written as the network, and its exam card (training 1.00, held-out 0.25, progress 0.2336).

**The grid: a brake is enough.** Of 180 throttle neurons, 50 finish all 10 starts on the loop, 60
on `monza_cw` and **47 on both**. No fixed throttle finished `monza_cw` in S1b.

![The grid: finishes on monza_cw](figures/s1c_grid.png)

The finishers lie on a diagonal band in every panel: w_c and w_v in roughly the same ratio. What
sorts the outcomes is the aim speed with a wall 15 m ahead (c = 0.3), 30 · (0.3 w_c + b) / (−w_v):

| aim speed at c = 0.3 | settings | `monza_cw` drives: finished / crashed / timed out / stalled |
|---|---|---|
| below 6 m/s | 66 | 100 / 0 / 306 / 254 |
| 6 to 10 m/s | 31 | 182 / 0 / 128 / 0 |
| 10 to 14 m/s | 20 | 190 / 10 / 0 / 0 |
| 14 to 18 m/s | 13 | 110 / 20 / 0 / 0 |
| 18 m/s or more | 50 | 20 / 480 / 0 / 0 |

Too low an aim and the car is too slow (time-out) or, when the road ahead is short at the start
and the bias is negative, never gets going (stall). Too high and it crashes in the chicanes.

**The choice** (training tracks only): w_c = 16, w_v = −12, b = 1, confirmed in a batch of 10.
It finishes 10 of 10 on both training tracks: 2 laps of `monza_cw` in a median **219.3 s** (limit
363 s; the fixed throttle needed 392 s with no time limit) and of `train_loop_01` in 61.0 s (the
old neuron 86.2 s). From ten seeded random starts it finishes 10 of 10 on both (median 219.3 s
and 60.7 s). The choice hardly matters among the best: the first nine settings by the rule all
finish Monza between 219.3 and 221.9 s. The chosen driver spends 63 % of the time at the top
speed of 30 m/s (mean 26.5 m/s); the straights are capped by the car, not the neuron. The
chosen w_c is the largest of the grid, so the grid does not show whether a larger one is faster;
with the time spent at top speed, it could gain little.

**From the start line of `monza_cw`**, it reaches T1-T2 at 25.7 m/s with its throttle at −0.79 in
the last 100 m before it, and slows to 11.2 m/s inside (grip speed 12.5 m/s). The old neuron
crashed there at 18.8 m/s.

![Speed and throttle on monza_cw, first lap](figures/s1c_speed_throttle.png)

**The Driving Exam** (v1, the held-out tracks driven once):

| track | old neuron: finished, median best lap | two neurons: finished, median best lap |
|---|---|---|
| `train_loop_01` (training) | 10 / 10, 38.23 s | 10 / 10, 29.55 s |
| `hairpins_01` | 0 / 10 (all crash) | 10 / 10, 63.53 s |
| `monza_ccw` | 0 / 10 (all crash) | 10 / 10, 108.67 s |
| `sweeper_01` | 0 / 10 (all crash) | 10 / 10, 34.82 s |
| `train_loop_01_mirror` | 10 / 10, 38.23 s | 10 / 10, 29.55 s |
| held-out completion | 0.25 | **1.00** |

![The exam, old neuron against two neurons](figures/s1c_exam.png)

**Controls** on `monza_cw`: with both throttle signs flipped (w_c = −16, w_v = +12, b = 1) all
ten cars stall: at rest with the road clear, z = −16 + 1 = −15 and the throttle is −1, a full
brake at standstill. The old neuron as the network crashes all ten, exactly as S1b.

### Failure analysis

No exam drive of the new driver failed. The fallback fixed in advance, the flipped-sign control,
stalls trivially (step 59, 2.0 s: speed 0, centre ray 1.0, throttle sum −15.0, throttle −1.0).
So one more failure was chosen **after** the grid was seen, by the rule "the first of the ten
best settings whose neighbour with the bias one step higher crashes every Monza start". That is
w_c = 12, w_v = −8: with b = 1 it finishes everything, with **b = 2** it crashes all 10 starts on
both tracks. Replayed (`monza_cw`, start 0, from the start line), with the numbers the Network
view shows at its last step before the crash (step 617, 20.6 s):

- It reaches T1-T2 at 30 m/s and **does brake**: its throttle falls to −0.74 and it slows to
  13.6 m/s.
- Inside the chicane the road opens up again: the centre ray reads 0.511 (25.5 m). The throttle
  sum is z = 12 × 0.511 − 8 × 0.454 + 2 = 4.49, so the throttle is **+1.0** (full) and the aim
  speed for what it sees is 30.5 m/s. The steering neuron is at +0.99 (far-left ray 0.021, far
  right 0.264): it is turning hard right with the left wall 1 m away.
- At 13.6 m/s in a bend whose grip speed is 13.3 m/s (tightest radius 19.7 m) it slides wide and
  crashes. Its twin with b = 1 aims 30 / 8 = 3.75 m/s lower at every reading, and survives.

The throttle neuron sees only straight ahead. In the middle of a chicane the centre ray looks
down the short straight between the two bends and says "road clear", while the car is still
turning. A high bias turns that into full throttle too early.

To see it in the views: Experiment → Timeline, the `two_neurons` baseline run of study S1c,
replay, track `monza_cw`; in the Network view the throttle output turns negative before each
chicane. For the crashing neighbour, the what-if can set the throttle bias to 2.

### Conclusion

- **H1 supported.** 47 of 180 throttle neurons finish all 10 starts on both training tracks, and
  the chosen one laps `monza_cw` in 219 s against a 363 s limit. S1b's claim holds: the fixed
  throttle, not the steering weights, kept the hand-wired driver off Monza.
- **H2 not supported as written.** The mechanism is as predicted: 30 m/s on every straight, a
  throttle of −0.79 before T1-T2, 11.2 m/s inside it. But the predicted aim speed with a wall
  15 m ahead, below 13 m/s, was wrong: the chosen setting's is 14.5 m/s. The best settings aim at
  10 to 18 m/s there; my estimate from one chicane's grip speed was too strict, because the
  centre ray rarely reads exactly the distance to the bend.
- **H3 supported.** 10 of 10 on the loop, median best lap 29.55 s against 38.23 s.
- **H4 supported, far beyond the prediction.** Held-out completion 1.00 against 0.25: every
  held-out drive finishes, including the hairpins and `monza_ccw`, which the old neuron never
  finished.
- **H5 supported.** Flipped signs never move; the old neuron as the network is the old neuron.

Uncertain: the choice sits at the grid's edge (w_c = 16), and only one steering setting was
tried. A grid on two training tracks chose a driver that generalised to every exam track, but the
exam's held-out tracks are only four, and S11's 40 generated roads were not driven here.

### What this teaches about AI

Expressiveness comes before tuning. S1b searched the fixed-throttle driver's settings carefully
and nothing finished Monza; one more neuron with three hand-chosen numbers finishes every exam
track. The second neuron is a feedback controller: it compares the road ahead with the speed and
acts on the difference, which a constant can never do. It also gives every learned driver of
Phases 2 to 11 a harder reference: a hand-wired 7 → 2 network with 5 non-zero numbers finishes
all 50 exam drives. Comparing the learned methods with it is left to later work (it is now a
baseline anyone can make, `nd baseline --name two_neurons`). Its failure is also a lesson about inputs: a throttle that sees only straight ahead can
be fooled in the middle of a chicane, where "clear road" does not mean "go".

---

## Part 2 — Sigmoid stretched (limitation L1.2)

### Question and hypotheses

**Question.** S1 and S1b found that a sigmoid steering neuron never drives: its output lies
between 0 and 1, and the car reads steer < 0 as "left", so it can steer straight or right but
never left. Does stretching its output to −1…1 make it drive, and does it then give anything that
tanh does not?

**The driver.** S1's neuron, z = −w · d_left + w · d_right + b, at a fixed throttle, with the
**stretched sigmoid** steer = 2σ(z) − 1, where σ(z) = 1 / (1 + e^−z). The stretch moves σ's
middle, 0.5, to 0 and its ends to −1 and +1. On paper it equals tanh(z / 2): weights ±12 should
drive like tanh ±6, and ±24 like the old neuron (tanh ±12). In S1's sigmoid crash z was −5.364:
the plain sigmoid said 0.0047 ("straight on"), the stretched one says −0.991 (almost full left).
The stretch is a policy of the study script (`StretchedSigmoidPolicy`); no activation was added to
the code that networks use (decision D1 of L1.2).

**Hypotheses** (written 2026-12-17, before any run of this part; the L1.2 Brief states the same):

- **H1 (the stretch lets it drive).** The stretched sigmoid with weights −12 / +12, bias 0,
  throttle 0.24 finishes 10 of 10 exam-like starts on `train_loop_01` (92 s limit); the plain
  sigmoid with the same settings finishes 0 in the same run.
- **H2 (it steers left).** Its most negative steering on those drives is below −0.5; the plain
  sigmoid's never goes below 0.
- **H3 (it is tanh in disguise).** For every weight |w| in a sweep, the stretched sigmoid ±|w|
  gives the same finished, crashed, stalled and time-out counts as tanh ±|w|/2, and a median
  finish time within 0.1 s. Sweep: the loop at throttle 0.24 with S1's |w| ∈ {1, 2, 4, 8, 12, 16,
  24}; `monza_cw` and `monza_ccw` at throttles 0.17 and 0.19 with S1b's |w| ∈ {4, 8, 12, 24}.
- **H4 (it does not fix Monza).** No stretched-sigmoid setting of the sweep finishes `monza_cw`
  within 363 s: the output range was one stuck knob, the brake (part 1) is another.
- **H5 (the exam).** The Driving Exam card of the stretched sigmoid ±24 (throttle 0.24) equals the
  old neuron's (tanh ±12) within 0.01 on training completion, held-out completion and held-out
  median progress, and the stretched ±12 equals tanh ±6 the same way.

**The verdict of L1.2** follows its Brief: ✅ if H1 holds and the tests pass; ◑ if the stretched
sigmoid finishes some but not all 10 starts; ✗ if it finishes none.

### What changed versus what was held fixed

- **Changed:** the steering activation (plain sigmoid, stretched sigmoid, tanh) and the weight |w|.
- **Held fixed:** S1's ray inputs, bias 0, the fixed throttles of S1 and S1b, physics v1,
  observation v1, the exam's rules (2 laps, the per-track time limit of ADR-022, the stall rule),
  the ten exam-like starts. Nothing is chosen in this part, so driving `monza_ccw` and taking the
  exam does not touch the held-out rule.

### Setup

1. **Maths check, no driving:** the largest gap between 2σ(z) − 1 and tanh(z / 2) for z from −30
   to +30 in steps of 0.01.
2. **E1:** on `train_loop_01`, the ten exam-like starts as one batch, throttle 0.24, weights
   −12 / +12, bias 0: plain sigmoid, stretched sigmoid and tanh ±6.
3. **E2:** the loop sweep of H3, each stretched sigmoid beside tanh with half its weight.
4. **E3:** the Monza sweep of H3, both directions (363 s limits).
5. **E4:** the Driving Exam for the stretched sigmoid ±24 and ±12, tanh ±12 and tanh ±6, all at
   throttle 0.24.
6. **Replay:** S1's sigmoid crash (from the loop's start line; the crash was at step 121) driven
   again with the stretch.

Command: `uv run python scripts/study_s1c.py --sigmoid`, then
`uv run --with matplotlib python scripts/study_s1c.py --figures`. Nothing is random.

### Results

Run on 2026-12-17 from commit `limitation L1.2: study script`, about 3 minutes. Numbers under
`parts.part2_stretched_sigmoid` of `S1c_results.json`; figure `figures/s1c_stretched_sigmoid.png`.

**Maths check.** Over z from −30 to +30, 2σ(z) − 1 and tanh(z / 2) differ by at most
3.3 × 10⁻¹⁶. S1's crash sum z = −5.364 gives σ = 0.0047 and a stretched −0.9907 = tanh(−2.682).

**E1, the criterion** (`train_loop_01`, ten exam-like starts, throttle 0.24, 92 s):

| Steering | Finished | Median 2-lap time | Most negative steer |
|---|---|---|---|
| plain sigmoid ±12 | **0** of 10 (10 crash) | – | 0.0 |
| stretched sigmoid ±12 | **10** of 10 | 86.43 s | −0.668 |
| tanh ±6 | 10 of 10 | 86.43 s | −0.668 |

**E2 and E3, the pairs.** All 23 pairs (7 on the loop, 16 on Monza) gave the same counts and the
same median time. On the loop, the stretched sigmoid crashes at |w| = 1, 2, 4 and finishes at 8, 12,
16, 24 (86.63, 86.43, 86.33, 86.23 s), exactly like tanh at 0.5, 1, 2 and 4, 6, 8, 12, and ±24
reproduces S1's 86.23 s. On Monza nothing finishes, in either direction, at either throttle, plain
or stretched. Driven side by side for the 2,594 steps of E1, the stretched ±12 and tanh ±6 steering
commands differ by at most 5.5 × 10⁻¹⁴: the same drive up to rounding.

![The stretched sigmoid](figures/s1c_stretched_sigmoid.png)

**E4, the exam** (throttle 0.24):

| Driver | Training completion | Held-out completion | Held-out median progress | Best lap, loop |
|---|---|---|---|---|
| stretched sigmoid ±24 | 1.00 | 0.25 | 0.2336 | 38.23 s |
| tanh ±12 (the old neuron) | 1.00 | 0.25 | 0.2336 | 38.23 s |
| stretched sigmoid ±12 | 1.00 | 0.25 | 0.2115 | 38.35 s |
| tanh ±6 | 1.00 | 0.25 | 0.2115 | 38.35 s |

**Replay of S1's sigmoid crash.** From the loop's start line the plain sigmoid crashes after
12.6 m, as in S1; at step 121 it reads d_right = 0.022 (the wall 1.1 m away) and steers +0.005. The
stretched sigmoid finishes the 2 laps in 86.43 s; at step 121 it is in the middle of the road
(0.141 and 0.136) and steers −0.035, a gentle left it could never give before.

### Failure analysis

The plain sigmoid fails as S1 explained: on a straight z ≈ 0 gives a steady right turn of +0.5,
and when the right-hand wall comes close the neuron's sum turns strongly negative ("go left"), but
the sigmoid squashes every negative sum into 0…0.5, which the car reads as "less right". The
stretched sigmoid's only failures in this part are the ones tanh shares: weights too weak on the
loop (|w| ≤ 4, the same crash as tanh ≤ 2), and Monza at a fixed throttle. There, with |w| ≥ 8 at
0.17, the car survives but times out at about 0.83 of the 2 laps; at 0.19 only ±24 survives on
`monza_cw` (0.924, S1b's best), and everything else crashes in a chicane, exactly as S1b found for
tanh with the same halved weights.

### Conclusion

- **H1 supported.** Plain 0 of 10, stretched 10 of 10, in the same run.
- **H2 supported.** The stretched sigmoid steers down to −0.668; the plain one never below 0.
- **H3 supported.** 23 of 23 pairs match, and the steering of one pair agrees to 5.5 × 10⁻¹⁴.
- **H4 supported.** No fixed-throttle setting finishes Monza, stretched or not.
- **H5 supported.** The exam cards match to every reported digit.

S1's conclusion "sigmoid fails as a steering output" is narrowed: it was the sigmoid's **range**
that failed, not its S-shape. Stretched to −1…1 it is tanh with half the weights, so it adds
nothing that tanh did not already give. This was certain on paper; the drives confirm that the
simulator treats the two the same.

### What this teaches about AI

The range of an output layer decides what a network can say, before any weight is chosen. A
sigmoid output suits a quantity that is never negative (a probability, a share of full throttle
without braking); a signed command needs a signed output. Choosing an activation is therefore part
of designing the action, not a matter of taste: two activations that look different (sigmoid and
tanh) can be the same function once the range is matched, and then nothing about learning or
driving can tell them apart.

---

## Part 3 — Steering inputs, one at a time (limitation L1.3)

### Question and hypotheses

**Question.** S1b's steering neuron reads only the ±60° rays. Its fastest safe throttle on
`monza_cw` is 0.19, which needs 392 s for 2 laps against a 363 s limit; about
0.19 × 392.1 / 363 = 0.205 would finish in time. S1b blamed the missing brake (part 1 showed a
brake fixes it), but never ruled out the cheaper fix of better steering. Does one more steering
input let the fixed-throttle neuron go faster safely?

**The drivers.** steer = tanh(−12 · d1 + 12 · d5 + addition) at a fixed throttle t, with one
addition at a time: a bias b; w · d3 (centre ray); w · v (speed); −w · d2 + w · d4 (the ±30° rays,
the old rays' sign pattern); or w · h (heading error / π, positive when the car points left of the
road). The **fastest safe throttle** is S1b's: the largest throttle of the sweep at which none of
the ten exam-like starts crashes or stalls (time-outs count as safe). The bias, centre ray and
speed read the same whichever side the wall is on; the ±30° rays and the heading error do not.

**Hypotheses** (written 2026-12-17, before any run of this part; the L1.3 Brief states the same):

- **H1 (side-less inputs do not help).** The best bias, centre-ray and speed neurons raise the
  fastest safe throttle on `monza_cw` by at most one sweep step, to 0.1925 or less.
- **H2 (side-carrying inputs help).** The ±30° rays or the heading error raise it to at least 0.195.
- **H3 (steering is not enough).** No single addition finishes `monza_cw` from all ten starts within
  363 s at any throttle of the sweep.
- **H4 (the loop is kept).** The best neuron of each addition still finishes `train_loop_01` 10 of
  10 at throttle 0.24.
- **H5 (held out).** On `monza_ccw` (never used for choosing), the best side-carrying addition's
  fastest safe throttle is at least S1b's 0.1825.

**The verdict of L1.3** follows its Brief: ✅ when S1b's fine sweep comes back exactly and each of
the five additions has a measured fastest safe throttle (whatever it is), and the tests pass.

### What changed versus what was held fixed

- **Changed:** one steering input or the bias, its weight, and the fixed throttle.
- **Held fixed:** the ±60° weights (−12 / +12), tanh, physics v1, observation v1, the exam's rules
  (2 laps, 363 s on Monza, the stall rule), the ten exam-like starts.

### Setup

1. **Reproduce:** S1b's fine sweep on `monza_cw` (throttle 0.180 to 0.200 in steps of 0.0025),
   driven as the network form of the old neuron in batches of 10; every row must match.
2. **Sweep** on `monza_cw` only: per addition eight weights (bias ±0.05, ±0.1, ±0.2, ±0.4; centre
   ray, speed and heading error ±1, ±2, ±4, ±8; ±30° rays ±2, ±4, ±8, ±16) and the reference, each
   at 21 throttles from 0.180 to 0.230, ten starts each, one world per addition
   (`random_search.evaluate`).
3. **Best per addition:** the weight with the highest fastest safe throttle; ties go to the higher
   median progress there, then the smaller |weight|.
4. **Confirm** each best in batches of exactly 10 cars, at its fastest safe throttle (no crash or
   stall) and one step above (some crash or stall).
5. **Held out and the loop:** each best swept the same way on `monza_ccw`, reported only; and driven
   on `train_loop_01` at 0.24.
6. **Replay:** the best side-carrying addition one step above its safe throttle: its first crash.

Command: `uv run python scripts/study_s1c.py --inputs`. Nothing is random.
7. **Post hoc extension** (added 2026-12-17 after the sweep, before its runs): the ±30° rays were
   still safe at the sweep's top throttle 0.23, so their limit was only bounded. Every weight safe
   at 0.23 is swept on from 0.2325 to 0.40 on `monza_cw`; the best is confirmed in batches of 10,
   swept the same way on `monza_ccw` (reported only), driven on the loop, and its first crash one
   step above its limit is replayed. Command: `--inputs-ceiling`.

### Results

Run on 2026-12-17 from commits `limitation L1.3: study script` (the sweep, about 11 minutes) and
`... post hoc ceiling extension` (about 4 minutes). Numbers under `parts.part3_steering_inputs` of
`S1c_results.json` (the extension under its key `ceiling`); figure `figures/s1c_steering_inputs.png`.

**Reproduce.** All nine rows of S1b's fine sweep on `monza_cw` came back exactly (fastest safe
throttle 0.19), driven as the network form of the neuron.

**The sweep** (`monza_cw`, ten exam-like starts; every best confirmed in a batch of 10: safe at its
limit, and one step above crashed all ten):

| Addition | Best weight | Fastest safe throttle | Median progress there | `monza_cw` finished | `monza_ccw` (held out) | Loop at 0.24 |
|---|---|---|---|---|---|---|
| none (S1b's neuron) | – | 0.19 | 0.924 | never | 0.1825 | 10 / 10, 86.23 s |
| bias b | −0.1 | 0.1925 | 0.935 | never | 0.185 | 10 / 10, 86.13 s |
| centre ray w · d3 | +1 | 0.185 | 0.902 | never | 0.18 | 10 / 10, 86.83 s |
| speed w · v | −2 | **0.1975** | 0.956 | never | 0.1925 | 10 / 10, 84.93 s |
| ±30° rays −w · d2 + w · d4 | +2 | **0.235** (extension) | 1.00 | **10 / 10 from 0.205 up**, fastest 318.3 s | 0.2325 (10 / 10, 321.7 s) | 10 / 10, 85.87 s |
| heading error w · h | +8 | 0.1925 | 0.936 | never | 0.195 | 10 / 10, 86.20 s |

![One more steering input at a time](figures/s1c_steering_inputs.png)

- **The ±30° rays** with the old sign pattern (negative on the left ray) finish `monza_cw` from all
  ten starts at every weight 2 to 16, from throttle 0.205, exactly the throttle estimated from S1b's
  time; 44 settings of the first sweep finish. With the opposite signs they crash even at 0.18. The
  first sweep's top, 0.23, was still safe; the extension found the limit at **0.235** for w = 2
  (0.2325 for 4, 8 and 16), where the car laps Monza in **318.3 s**. At 0.2375 all ten crash.
- **The centre ray** hurts at every weight (0.185 at best; |w| ≥ 2 on one side crashes even at
  0.18), and **the bias** and **the heading error** gain one step at most.
- **The speed** with w = −2 gains two steps (0.1975), and helps on `monza_ccw` too (0.1925 against
  0.1825). Its added term is about −1.2 at 18 m/s: a lean to the left that grows with speed, which
  the ±60° rays balance by holding the car off-centre. Why that lean helps in both directions was
  not inspected.

**Replay** (the ±30° rays, w = 2, one step above the limit, throttle 0.2375): the first car crashes
after 51.9 s, 799 m from its start, at Lesmo 1, at 18.9 m/s where the bend (radius 24.9 m) allows
about 15.0 m/s at the grip limit. The neuron is steering full right (steer +0.9995, sum z = 4.1):
the left wall is 1.2 m away (d1 = 0.023, d2 = 0.034) and the car is sliding wide, not steering
wrong.

### Failure analysis

Above 0.235 the fixed-throttle car is simply too fast for Lesmo 1: its steering asks for the
tightest turn it can, and the grip limit (9 m/s²) caps the turn, so the car slides into the outside
wall. That is the failure S1b described, a bend entered faster than its grip speed, and it is the
one place a brake (part 1) is needed. Below that, the ±30° rays change *where* the old neuron
failed: S1b's neuron at 0.1925 first crashed in the T1-T2 chicane (15.4 m/s, grip speed 12.5 m/s);
with the ±30° rays the car gets through the chicanes even at 0.235 and the limit moves to Lesmo 1.
A likely reason, not inspected step by step: rays at ±30° meet the chicane's walls further ahead
than rays at ±60°, so the turn starts earlier and needs less grip.

### Conclusion

- **H1 not supported.** The bias and the centre ray stayed within one step, but the speed term
  gained two (0.1975). The centre ray made things worse, as expected of an input with no side.
- **H2 supported,** far beyond the prediction: the ±30° rays reach 0.235; the heading error only
  0.1925.
- **H3 not supported.** The ±30° rays finish `monza_cw` from all ten starts within 363 s at a fixed
  throttle (318.3 s at best). S1b's conclusion, and the phase Brief's reading of it, that the
  fixed-throttle neuron fails on Monza *because it cannot brake*, was too strong: with two more
  inputs it finishes without braking. The brake is still worth about 100 s a race (part 1's 219 s
  against 318 s).
- **H4 supported.** Every best still finishes the loop 10 of 10.
- **H5 supported.** On the held-out `monza_ccw` the ±30° rays reach 0.2325 and finish 10 of 10 in
  321.7 s, against S1b's 0.1825.

### What this teaches about AI

Which inputs a model reads can matter as much as which outputs it has. S1b looked at a missing
output (the brake) and concluded that it alone was to blame, but two wasted inputs were part of the
problem: the ±30° rays were in the observation from the start and the neuron ignored them.
A diagnosis of "the model cannot do X" should first rule out "the model is not looking at the
information X needs". The lesson also runs the other way: an input that carries no information for
the decision (the centre ray carries no side for steering) does not just fail to help, it hurts,
because it adds a push in the same direction in every bend.

---

## Part 4 — Sensor noise (limitation L1.4)

### Question and hypotheses

**Question.** Phase 1's world has no noise, so "10 of 10" says nothing about robustness. S12 (task
12.2) drove the old neuron on the loop with noisy distance sensors and found it the most fragile
driver in the project (mean progress 0.63 already at σ = 1 m). How much noise do the old neuron and
the new braking driver of part 1 survive, below 1 m too, and on Monza?

**The noise** is task 12.2's (`env/disturb.NoisySensors`): every step each of the five ray readings
gets a fresh error, d' = clip(d + (σ / 50) · z, 0, 1), z from the bell curve with spread 1; speed and
heading error stay exact. The steering sum −12 · d1 + 12 · d5 is then off by a spread of
12 · (σ / 50) · √2: 0.17 at σ = 0.5 m, 0.34 at 1 m. The new driver's throttle sum 16 · d3 − 12 · v + 1
is off by 16 · σ / 50: 0.16 at 0.5 m. A driver **survives** a level σ when at least 90 of the 100
drives at that level, and at every smaller level, finish.

**Hypotheses** (written 2026-12-17, before any run of this part; the L1.4 Brief states the same):

- **H1 (the old neuron is fragile).** On `train_loop_01` the old neuron survives at most σ = 0.25 m.
- **H2 (the brake does not buy noise robustness).** On `train_loop_01` the new driver's largest σ
  survived is within one level of the old neuron's: the steering, which carries most of the noise,
  is unchanged.
- **H3 (Monza is harder).** On `monza_cw` the new driver's largest σ survived is at most its value
  on the loop. (The old neuron never finishes `monza_cw`; its Monza numbers are progress only.)
- **H4 (smooth decline).** For both drivers on both tracks, mean progress never rises by more than
  0.02 from one level to the next larger one.
- **H5 (speed costs robustness).** At σ = 1 m on the loop the new driver finishes fewer drives than
  the old neuron: at higher speed the same steering error carries the car further sideways before
  the next correction.

**The verdict of L1.4** follows its Brief: ✅ when S12's numbers come back exactly and both drivers
have their share finished, mean progress and largest σ survived on both tracks, ten seeds a level,
and the tests pass.

### What changed versus what was held fixed

- **Changed:** the noise size σ (0.25, 0.5, 1, 2, 4, 8 m) and its seed (0 to 9).
- **Held fixed:** both drivers as in their baseline files, physics v1, observation v1 (the noise is
  a test condition, ADR-093), the exam's rules and ten exam-like starts.

### Setup

1. **Reproduce:** S12's mean progress of the old neuron at σ = 1, 2, 4, 8, 12 m, from S12's own
   streams (seed 122, 5 repeats).
2. **Drive:** per driver, training track, σ and seed k: the ten exam-like starts as one batch of
   10 cars, behind the noise stream child_rng(seed 1004, "sigma σ seed k"); both drivers meet the
   same errors. 100 drives a level.
3. **Replay:** the new driver's first crash on the loop at the smallest σ where it crashes.

Command: `uv run python scripts/study_s1c.py --noise`.

### Results

Run on 2026-12-17 from commit `limitation L1.4: study script` (about 15 minutes), plus a post hoc
analysis from `limitation L1.4: post hoc analysis reads the first lap` (seconds). Numbers under
`parts.part4_sensor_noise` of `S1c_results.json`; figure `figures/s1c_sensor_noise.png`.

**Reproduce.** S12's mean progress of the old neuron came back exactly at all five sizes
(0.6275, 0.3928, 0.2841, 0.1742, 0.0946 at σ = 1, 2, 4, 8, 12 m).

**Drives finished, of 100 a level** (mean progress in brackets where below 1):

| σ (m) | old neuron, loop | two neurons, loop | old neuron, `monza_cw` | two neurons, `monza_cw` |
|---|---|---|---|---|
| 0 (clean) | 100 | 100 | 0 | 100 |
| 0.25 | **100** | 100 | 0 (0.12) | 100 |
| 0.5 | 75 (0.94) | 100 | 0 (0.12) | 100 |
| 1 | 6 (0.63) | 100 | 0 (0.10) | 100 |
| 2 | 0 (0.39) | 100 | 0 (0.10) | 100 |
| 4 | 0 (0.28) | **100** | 0 (0.07) | **100** |
| 8 | 0 (0.17) | 75 (0.90) | 0 (0.06) | 45 (0.69) |
| **largest σ survived** | **0.25 m** | **4 m** | – | **4 m** |

![Sensor noise](figures/s1c_sensor_noise.png)

At σ = 0.5 m the old neuron's ten seeds finish 6 to 9 of their 10 drives each: the losses are
spread over every seed, not one unlucky stream. Every one of its 25 crashes there is in one of the
loop's two tightest bends (at 401 to 412 m and 497 to 506 m of the lap).

**Replay** (the braking driver's first crash on the loop, σ = 8 m, seed 0): after 14.4 s and 213 m,
at 8.7 m/s. Over its last second the rays it was shown were off by 5.2 m on average; its steering
jumped between −1 and +0.9 and its throttle between −1 and +1 from one step to the next. At this
size the readings no longer say where the walls are.

**Post hoc: is it speed margin?** One explanation would be that the braking driver is simply slower
in the bends where the old neuron crashes, so a steering error has room. It is not: the old neuron
crashes there at a median 19.2 m/s, and the clean braking driver passes the same places faster, at a
median 20.5 m/s. (Both are above the 17.6 m/s grip speed estimated from the centre line, which
limitation L1.7 calls cautious.)

### Failure analysis

The old neuron fails in the two tightest bends of the loop, where its fixed 19 m/s leaves no room:
a small steering error turns into a slide it cannot slow down from. The braking driver has the same
steering and is faster there, yet does not crash until the errors are 8 m. The likely reason, not
traced step by step: when the car runs wide, the wall comes into the centre ray, the throttle neuron
(weight 16 on that ray) brakes, and at lower speed the grip limit allows a tighter turn, so the
mistake is corrected. The old neuron has no way to act on that same warning. At σ = 8 m both
neurons get readings that are wrong by several metres, and the braking driver crashes too.

### Conclusion

- **H1 supported.** The old neuron survives 0.25 m on the loop; at 0.5 m it already loses 25 of 100.
- **H2 not supported.** The braking driver survives 4 m, four levels more, with the same steering
  neuron. Most of the old neuron's fragility came from the fixed throttle, not from the steering's
  large weights, which is what S12 suggested.
- **H3 supported, at the edge.** 4 m on `monza_cw` as on the loop; at 8 m Monza is harder (45
  against 75).
- **H4 supported.** Progress falls at every level.
- **H5 not supported.** At σ = 1 m the braking driver finishes 100, the old neuron 6.

So "10 of 10" for the old neuron was a perfect-world number: 0.5 m of sensor error already breaks
it. The braking driver's "every exam track" holds up to 4 m of error.

### What this teaches about AI

Robustness is a property of the whole controller, not of one part. The steering weights were the
obvious suspect, since they amplify each error twelvefold, but a second output that can act on the
same warning (slow down when the wall comes closer) absorbed most of the harm. A controller with a
way to correct its mistakes survives noise that a precise but rigid one does not. It also warns
against blaming the most visible number: S12's explanation for the neuron's fragility was
reasonable, and this part shows it was only part of the story.

---

## Part 5 — Physics values (limitation L1.5)

### Question and hypotheses

**Question.** Physics v1's grip (9 m/s²), drag (0.1 per second) and brakes (16 m/s²) were chosen
once in task 1.3 and never checked. Which conclusions of Phase 1 and S1c are about driving, and
which are about these three numbers?

**The changes**, one at a time (`env/disturb.changed_car`, as in S12): grip × 0.75, 0.9, 1.1, 1.25;
drag × 0.5, 0.75, 1.5, 2; brakes × 0.5, 0.25. Grip speed in a bend of radius r is
√(a_lat_max · r), so it scales with √f: a 22.5 m bend allows 14.2 m/s, 12.3 m/s at grip × 0.75,
15.9 m/s at × 1.25. A fixed throttle t cruises at t · 8 / k, so with drag × f the same speed needs
f times the throttle. A fixed throttle never brakes, so the brake changes only touch the braking
driver.

**The four conclusions tested:**
- **C1 (S1).** The old neuron (tanh ±12) at throttle 0.24 finishes `train_loop_01` from all ten
  starts, and some window of fixed throttles does.
- **C2 (S1b).** No fixed throttle lets the old neuron finish `monza_cw` from all ten starts within
  363 s.
- **C3 (S1c part 1).** The braking driver finishes `monza_cw` and `train_loop_01` from all ten starts.
- **C4 (S1c part 3).** With the ±30° rays (w = 2), some fixed throttle finishes `monza_cw` from all
  ten starts.

**Hypotheses** (written 2026-12-17, before any run of this part; the L1.5 Brief states the same):

- **H1 (C1's throttle, not its window).** The old neuron at 0.24 fails the loop with grip × 0.9 and
  × 0.75 (as S12 found for 0.9) and with drag × 0.5 (it would cruise at 30 m/s), and with no other
  change; for every changed car some fixed throttle still finishes the loop from all ten starts.
- **H2 (C2 depends on grip only).** The old neuron finishes `monza_cw` at some fixed throttle with
  grip × 1.25 (about 17 m/s safe, where 16.4 m/s is needed), and with no other change.
- **H3 (C3 is robust).** The braking driver finishes both tracks 10 of 10 with every change except
  possibly grip × 0.75 and brakes × 0.25.
- **H4 (C4 is robust).** The ±30° driver finishes `monza_cw` at some fixed throttle with every change
  except possibly grip × 0.75.
- **H5 (drag moves the throttle, not the speed).** For each drag change the old neuron's fastest safe
  throttle on `monza_cw` is within 15 % of 0.19 × f.

**The verdict of L1.5** follows its Brief: ◑ partly cleared when the known numbers come back, every
conclusion has a verdict for every change, and the tests pass. What would remain is whether physics
v1's values are realistic, and the engine's acceleration, which is not varied.

### What changed versus what was held fixed

- **Changed:** one car constant at a time; for the fixed-throttle drivers also the throttle (loop
  0.10 to 0.40 in steps of 0.01, `monza_cw` 0.10 to 0.40 in steps of 0.005).
- **Held fixed:** the drivers (old neuron, the ±30° driver of part 3 with w = 2, the braking driver
  of part 1), the engine (8 m/s²), the top speed, observation v1, the exam's rules and starts.

### Setup

1. **Reproduce** with physics v1: the old neuron's loop rows at 0.20 to 0.25 equal S1b's re-check;
   fastest safe throttles 0.19 (old neuron) and 0.235 (±30° rays) on `monza_cw`; the braking driver
   10 of 10 on both tracks, 219.27 s on Monza. And S12's mean progress of the old neuron on the loop
   with grip × 0.9 and drag × 0.5, 0.75, 1.5, 2.
2. **Per changed car:** the throttle sweeps of the old neuron (loop, `monza_cw`) and the ±30° driver
   (`monza_cw`), all in one world per sweep (the evolution scorer's loop with a car argument); the
   braking driver on both tracks.
3. **Replay** the braking driver's first failure under the first change that breaks C3.

Command: `uv run python scripts/study_s1c.py --physics`.
4. **Post hoc extension** (added 2026-12-17 after the drives, before its runs): with drag × 2 a
   fixed throttle of 0.40, the sweep's top, still only timed out, so those windows were cut off.
   Every sweep whose top row had no crash or stall is swept on to 0.60, and C1 to C4 are judged
   again on the joined sweep. One stalled car (old neuron, drag × 0.5, throttle 0.12) is looked at
   to check that a stall at low throttle means the car turning on the spot. Command:
   `--physics-extend`.

### Results

Run on 2026-12-17 from commits `limitation L1.5: study script` (about 25 minutes) and
`... post hoc extension` (about 3 minutes). Numbers under `parts.part5_physics` of
`S1c_results.json` (the extension under `extension`); figure `figures/s1c_physics.png` (the
verdicts after the extension).

**Reproduce.** With physics v1 every known number came back: S1b's loop re-check at 0.20 to 0.25,
the fastest safe throttles 0.19 (old neuron) and 0.235 (±30° rays) on `monza_cw`, the braking
driver's 10 of 10 on both tracks and 219.27 s; and S12's mean progress of the old neuron with grip
× 0.9 and drag × 0.5, 0.75, 1.5 and 2.

**Per changed car** (window: the fixed throttles that finish all ten starts; "safe": the fastest
safe throttle; times are the fastest median 2-lap time in the window, or the braking driver's):

| Car | Old neuron, loop: window | Old neuron, `monza_cw`: window (safe) | ±30° rays, `monza_cw`: window (safe), time | Braking driver: loop / `monza_cw` |
|---|---|---|---|---|
| physics v1 | 0.23–0.25 | none (0.19) | 0.205–0.235 (0.235), 318.3 s | 10, 61.0 s / 10, 219.3 s |
| grip × 0.75 | **none** (safe 0.21) | none (0.165) | **none** (0.20) | 10, 67.3 s / 10, 229.2 s |
| grip × 0.9 | 0.23 only | none (0.18) | 0.205–0.22, 339.2 s | 10 / 10, 222.3 s |
| grip × 1.1 | 0.23–0.26 | none (0.20) | 0.205–0.245, 305.7 s | 10 / 10, 216.9 s |
| grip × 1.25 | 0.23–0.28 | **0.21 (0.21), 355.6 s** | 0.205–0.26, 288.6 s | 10 / 10, 215.0 s |
| drag × 0.5 | **none** | none | **none** | 10 / 10, 218.1 s |
| drag × 0.75 | 0.18 only | none (0.14) | 0.16–0.175, 323.7 s | 10 / 10, 218.6 s |
| drag × 1.5 | 0.33–0.37 | none (0.285) | 0.305–0.35, 317.1 s | 10 / 10, 221.0 s |
| drag × 2 | 0.43–0.50 (extension) | none (0.38) | 0.405–0.47 (extension), 313.3 s | 10 / 10, 223.9 s |
| brakes × 0.5 | – | – | – | 10, 62.0 s / 10, 220.8 s |
| brakes × 0.25 | – | – | – | **0 / 0**, all crash |

![Which conclusions survive a changed car](figures/s1c_physics.png)

**The stall at low throttle** (post hoc). With drag × 0.5 every throttle up to 0.12 ends as
"stalled" and every one from 0.14 crashes (0.13: 4 finish, 6 crash). The car looked at (start 0,
throttle 0.12) had turned 0.01 rad, reached 1.8 m/s and covered 1.9 m when the stall rule first
checked at 2 s: the rule wants 2 m in any 3 s, and with an engine force of 0.12 × 8 = 0.96 m/s² a car
from rest covers ½ × 0.96 × 2² = 1.92 m in 2 s. So any fixed throttle below about 0.125 stalls on
every track whatever the drag. With half the drag, the throttles slow enough for the loop's bends
(about 0.115 to 0.125 for 18.4 to 20 m/s) fall below it. That missing window, and the missing
±30° window there, come from the stall rule and the start from rest, not from driving.

**Replay** (the braking driver with brakes × 0.25, its first crash): on the loop after 11.0 s, at
19.1 m/s, in the bend at 496 m (radius 26.5 m, grip speed 15.4 m/s), braking with −1.0 for the whole
last second. At a quarter of the brakes (4 m/s²) a second of full braking takes off only about
4 m/s; the throttle neuron, set for 16 m/s², starts braking too late.

### Failure analysis

Three kinds of failure. **Too little grip** (× 0.75): the old neuron's safe speed on the loop falls
below what the 92 s limit asks, and the ±30° driver's safe throttle on Monza (0.20) falls just
below the 0.205 it needs. **A fixed throttle meets the stall rule** (drag × 0.5), as above.
**Too little brake** (× 0.25): the braking driver's set points assume 16 m/s².

### Conclusion

- **H1 not supported.** The number 0.24 is an accident of the values: it laps the loop only with
  physics v1 and more grip, and fails with every drag change (the cruising speed 0.24 · 8 / k moves
  with k), not only with drag × 0.5 as I predicted. A window exists for every change except grip
  × 0.75 (a real limit) and drag × 0.5 (the stall rule).
- **H2 supported.** "No fixed throttle finishes Monza" breaks only with 25 % more grip (0.21, 355.6 s
  against 363 s).
- **H3 supported.** The braking driver finishes both tracks with every change but a quarter of the
  brakes; its Monza time moves by at most 10 s (215 to 229 s).
- **H4 not supported, narrowly.** The ±30° rays finish Monza at a fixed throttle with every change
  except grip × 0.75 (0.20 safe against 0.205 needed) and drag × 0.5 (the stall rule), the second
  of which I did not foresee.
- **H5 not supported, only through drag × 0.5.** The fastest safe throttle on Monza scaled with the
  drag as predicted elsewhere: 0.14 at × 0.75 (0.1425 predicted), 0.285 at × 1.5 (0.285), 0.38 at
  × 2 (0.38). At × 0.5 no throttle is safe.

**Which conclusions are about driving and which about the numbers:** S1's throttle 0.24 and its
window are about physics v1 (drag and grip). S1b's "no fixed throttle finishes Monza" is about grip:
it is a close call (0.19 safe, 0.205 needed) that 25 % more grip reverses. S1c's braking driver is
about driving: it survives every change but a car with a quarter of the brakes. The ±30° driver is
in between: it survives drag, but not 25 % less grip. Whether physics v1's values are realistic was
not checked here (decision D2 A; `future/physics-v2/`).

### What this teaches about AI

A simulator's constants are hidden assumptions behind every result trained or tested in it.
Sensitivity analysis sorts conclusions into the ones that describe the problem and the ones that
describe the constants: a hand-tuned number (throttle 0.24) is fragile; a feedback rule (the brake
neuron, which aims for a speed the road allows) carries over. The same holds for learned drivers.
It also shows that a world's *rules* are part of its physics: here a stall rule meant for cars that
have given up also catches cars that are only slow off the line.

---

## Part 6 — Starting speed (limitation L1.6)

### Question and hypotheses

**Question.** Every Phase 1 drive starts from rest. What happens to the old neuron, which cannot
brake, and to the braking driver when they start already fast, up to the top speed of 30 m/s?

**The physics.** With a fixed throttle u the speed approaches the cruising speed u · 8 / 0.1
(19.2 m/s at 0.24), and any extra speed shrinks by e^(−0.1 · t): it halves every 6.9 s. Started at
30 m/s the old neuron is still at 25.8 m/s after 5 s and has covered about 185 m by the time the
extra speed has halved, so a start less than about 200 m before a tight bend (grip speed about
17.6 m/s on the loop) should crash. The braking driver reads its speed: at 30 m/s with a wall 15 m
ahead its throttle sum is 16 × 0.3 − 12 × 1 + 1 = −6.2, full braking.

**Hypotheses** (written 2026-12-17, before any run of this part; the L1.6 Brief states the same):

- **H1 (the old neuron breaks when started fast).** On `train_loop_01` it finishes 10 of 10 at
  every starting speed up to 20 m/s, crashes at least once at 25 m/s and at least 5 times at 30 m/s.
- **H2 (the braking driver does not care).** It finishes 10 of 10 on both tracks at every starting
  speed.
- **H3 (it only saves the run-up).** Its median 2-lap time on `monza_cw` is within 5 s of 219.27 s
  at every starting speed, and never longer than from rest.
- **H4 (Monza stays out of reach).** The old neuron finishes no drive of `monza_cw` at any starting
  speed.

**The verdict of L1.6:** ✅ when the known numbers come back at speed 0, the finishes are known for
every starting speed, and the tests pass.

### Setup

Starting speeds 0, 5, 10, 15, 20, 25 and 30 m/s; the ten exam-like starts as one batch of 10 per
driver, track and speed, every car pointing along the road. At speed 0 the batches must equal S1b's
(the loop re-check at 0.24, the `monza_cw` baseline) and part 1's. Held fixed: the drivers, physics
v1, the exam's rules. Command: `uv run python scripts/study_s1c.py --speeds`.

### Results

Run on 2026-12-17 from commit `limitation L1.6: study script` (about 3 minutes). Numbers under
`parts.part6_start_speed` of `S1c_results.json`; figure `figures/s1c_start_speed.png`.

**Reproduce.** At starting speed 0 all three batches equal S1b's and part 1's.

**Finished of 10** (median 2-lap time):

| Start speed (m/s) | Old neuron, loop | Braking driver, loop | Old neuron, `monza_cw` | Braking driver, `monza_cw` |
|---|---|---|---|---|
| 0 | 10 (86.23 s) | 10 (60.97 s) | 0 | 10 (219.27 s) |
| 5 | 10 (83.63 s) | 10 (60.40 s) | 0 | 10 (218.67 s) |
| 10 | 10 (81.03 s) | 10 (59.93 s) | 0 | 10 (218.17 s) |
| 15 | 10 (78.47 s) | 10 (59.58 s) | 0 | 10 (217.73 s) |
| 20 | 10 (75.97 s) | 10 (59.35 s) | 0 | 10 (217.40 s) |
| 25 | **0** (10 crash) | 10 (59.18 s) | 0 | 10 (217.20 s) |
| 30 | **0** (10 crash) | 10 (59.20 s) | 0 | 10 (217.13 s) |

![Starting speed](figures/s1c_start_speed.png)

**The old neuron's crashes at 25 m/s** come after 1.6 to 18.9 s and 38 to 410 m. Even the two cars
that start 400 m before the loop's tightest bend crash there (at 402 to 410 m of the lap), at
20.1 to 21.0 m/s, where the centre-line grip speed is 17.6 m/s. At 20 m/s all ten finish. The first
crash (start 9, 25 m/s) comes after 1.6 s and 38 m, at 24.1 m/s, in a bend whose grip speed is
18.0 m/s.

### Failure analysis

The old neuron's speed limit on the loop is not "bends allow 19 m/s" but "the tightest bend allows
about 20 m/s": its own cruising speed, 19.2 m/s, sits just under it (the throttle window ends at
0.25, 20 m/s). Started at 25 m/s, the extra 5.8 m/s must shrink to under 0.8 m/s before that bend,
which takes ln(5.8 / 0.8) / 0.1 = 20 s, about 400 m, more than any start has. Drag is its only brake.

### Conclusion

- **H1 supported, more strongly than predicted.** 10 of 10 up to 20 m/s; at 25 and 30 m/s every
  drive crashes, not only those just before a bend.
- **H2 supported.** The braking driver finishes all 140 drives.
- **H3 supported.** A flying start saves it at most 2.1 s on Monza (217.13 s from 30 m/s) and 1.8 s on
  the loop; it never costs time.
- **H4 supported.** The old neuron finishes nothing on `monza_cw`, whatever the starting speed.

"10 of 10" for the old neuron holds for starting speeds up to 20 m/s and fails completely above, a
cliff at its own cruising speed plus one: it cannot shed speed it did not choose.

### What this teaches about AI

A controller is tested only where its tests put it. The old neuron never leaves 19 m/s by itself,
so starting from rest hid that it has no way back from a faster state. Testing from unusual initial
conditions, as S5b did with shifted starts for learned drivers, finds this kind of cliff. A
controller that reads the quantity it must keep in range (here the braking driver reading its
speed) returns to its normal operating point from anywhere.

---

## Part 7 — The radius the car really drove (limitation L1.7)

### Question and hypotheses

**Question.** S1b explains each crash of the baseline by its speed against the bend's grip speed
√(9 · r), with r the tightest radius of the road's *centre line* in the 40 m before the crash
(heading change across 10 m). A car can cut across the 12 m road on a wider arc, so S1b called that
grip speed a cautious estimate. What radius did the cars really drive?

**The measure.** The **driven radius** is S1b's measure taken along the car's own path: at each
metre of its last 40 m, the change of its heading across 10 m of its path, radius 10 / |change|, the
smallest. Physics v1 caps the curvature at a_lat_max / v², so a car turning as hard as it can
follows exactly v² / 9 m: at S1b's first crash (T1-T2, 18.8 m/s) that is 39.3 m, against the road's
17.5 m (grip speed 12.5 m/s).

**Hypotheses** (written 2026-12-17, before any run of this part; the L1.7 Brief states the same):

- **H1 (wider than the road).** At every one of the 22 crashes (10 exam-like and 1 start-line drive
  on each of `monza_cw` and `monza_ccw`) the driven radius is larger than the centre-line radius.
- **H2 (at the grip limit).** At every crash the car asked for more turn than grip allows in at
  least 90 % of its last second, and its radius over its last 10 m is within 10 % of v² / 9.
- **H3 (the proxy is cautious).** The braking driver, which finishes, drives through the same places
  on a radius at least as large as the centre-line radius at 80 % of them or more.
- **H4 (the measure is sound).** At no point of any crashed drive is the driven radius below 98 % of
  v² / 9 for the slowest speed in those 10 m.

**The verdict of L1.7:** ✅ when S1b's 22 crash reports come back exactly, both radii are reported
for each, and the tests pass.

### Setup

S1b's baseline batches driven again (old neuron, throttle 0.24, ten exam-like starts and the start
line, both directions); every crash report must equal S1b's. Per crash: the driven radius, the radius
of the last 10 m, v² / 9 and the share of the last 30 steps at the grip limit. The braking driver
from the start line of each track: its speed and driven radius at each crash place, on its first
pass. Command: `uv run python scripts/study_s1c.py --radius`.

### Results

Run on 2026-12-17 from commit `limitation L1.7: study script` (about 2 minutes). Numbers under
`parts.part7_driven_radius` of `S1c_results.json`; figure `figures/s1c_driven_radius.png`.

**Reproduce.** All four of S1b's baseline crash tables (exam-like and start line, both directions)
came back exactly.

**Per crash place** (the 22 crashes fall in five places; cars from the two sideways offsets of the
same start crash at the same place):

| Track, place | Crashes | Centre line: radius, grip speed (S1b) | Crash speed | Driven radius (v² / 9) | Braking driver there: radius, speed |
|---|---|---|---|---|---|
| `monza_cw`, T1-T2 | 5 | 17.5 m, 12.5 m/s | 18.8–19.2 m/s | 38.9–40.9 m (39.3–40.9) | **14.9 m**, 12.4–12.9 m/s |
| `monza_cw`, Roggia | 2 | 17.2 m, 12.4 m/s | 18.9 m/s | 39.3 m (39.6) | 21.0 m, 16.0 m/s |
| `monza_cw`, Ascari | 4 | 24.1–27.5 m, 14.7–15.7 m/s | 18.0–19.1 m/s | 34.9–40.7 m (36.1–40.7) | 26.9–30.9 m, 17.9–18.8 m/s |
| `monza_ccw`, Ascari | 5 | 24.0–24.1 m, 14.7 m/s | 19.1–19.2 m/s | 40.6–40.9 m (40.6–40.9) | **22.1 m**, 14.5–14.7 m/s |
| `monza_ccw`, Lesmo 1 and 2 | 4 | 21.8–24.9 m, 14.0–15.0 m/s | 18.3–19.1 m/s | 36.7–40.5 m (37.3–40.6) | 26.0 m, 17.5–17.8 m/s |
| `monza_ccw`, T1-T2 | 2 | 17.6 m, 12.6 m/s | 18.9 m/s | 39.7 m (39.8) | 18.9 m, 14.2 m/s |

![The road's radius against the radius really driven](figures/s1c_driven_radius.png)

At every crash the old neuron asked for more turn than grip allows in 97 to 100 % of its last second,
and the radius of its last 10 m equals v² / 9 to within 1.5 %: it was turning as hard as physics v1
lets a car turn at that speed, on an arc of 35 to 41 m through bends of 17 to 28 m.

### Failure analysis

The old neuron did not misjudge any bend; it could not follow one. Its steering was at the grip limit
for its whole last second, so the arc it drove was set by its speed alone (v² / 9), twice the road's
radius or more. The measure itself is sound (H4): no driven radius of any crashed drive falls below
what physics v1 allows.

### Conclusion

- **H1 supported.** 22 of 22 driven radii are larger than the centre-line radius, by 1.3 to 2.3 times.
- **H2 supported.** 22 of 22 crashes were at the grip limit (last 10 m within 1.5 % of v² / 9).
- **H3 not supported.** The braking driver's line is wider than the centre line at 12 of the 22
  crash places (Roggia, Lesmo, Ascari clockwise, T1-T2 counter-clockwise), but tighter at the other 10
  (T1-T2 clockwise: 14.9 m against 17.5 m; Ascari counter-clockwise: 22.1 m against 24.1 m). In the
  tight chicanes it takes them at almost exactly S1b's grip speed (12.4 to 12.9 m/s against 12.5;
  14.5 to 14.7 against 14.7); in the open bends it is 2 to 4 m/s faster than S1b's grip speed.
- **H4 supported.** The measure never undercuts the physics.

So S1b's centre-line grip speed is not simply cautious: it is close to right in Monza's tight
chicanes, where a car cannot cut much of a 12 m road across two quick changes of direction, and
cautious by 2 to 4 m/s in the open bends, where a wider line exists. Every crash explanation of S1b
stands: each car crashed 3 to 7 m/s above whichever estimate is used.

### What this teaches about AI

A stand-in measure (a proxy) is useful only once you know which way, and where, it errs. "Cautious"
was a reasonable guess about the centre-line radius, but measuring the real thing showed the error
depends on the kind of bend. The same caution applies to the proxies a learning method optimises
(training loss for driving, fitness for the exam): check them against what they stand for, in more
than one situation, before trusting them.
