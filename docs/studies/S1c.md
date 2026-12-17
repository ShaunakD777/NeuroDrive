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

### Results

*To be filled in after the runs.*
