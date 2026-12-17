# Study S2c — Random brains, continued

Limitations Phase 2 (follow-up to [Study S2a](S2a.md)).

S2a drove 2,000 untrained [7, 16, 16, 2] networks ("random brains") on `train_loop_01` and asked
what they do and whether the views can explain why. Its Report left three things open: only tanh
with Xavier starting weights was tried, a brain's wiring was read at a single moment, and the
straight-line breakdown was checked on four cars. S2c takes them one at a time. It grows in parts,
one per limitation; each part writes its predictions here before its runs and never changes an
earlier part. All numbers are in `docs/studies/S2c_results.json`, one key per part, and come from
`scripts/study_s2c.py`, which builds every brain and start exactly as S2a (and the app) does.

---

## Part 1 — Other activations and starting weights (limitation L2.3)

### Question and hypotheses

**Question.** Which of S2a's findings belong to random networks in general, and which to tanh
with Xavier starting weights? The same 100 seeds × 20 brains are driven with every combination of
hidden activation (tanh, ReLU, sigmoid) and starting weights (Xavier, He, uniform on ±0.5); the
outputs stay tanh, because steer and throttle must lie in −1…1.

**What theory says** (an average squared input of 0.25, as in S2a):
- The first layer's weighted sum has variance 7 × Var(w) × 0.25: Xavier (Var 2/23) 0.15, He
  (2/7) 0.50, uniform 0.5 (Var 0.25/3 = 0.083) 0.15. He's sums are about 1.8 times larger.
- ReLU passes on half of each sum's mean square. With Xavier the signal roughly halves at each
  of the three layers, so ReLU/Xavier brains should give the smallest outputs of all; He was made
  to keep the size.
- Sigmoid's outputs sit near 0.5 with slope 1/4. Each sigmoid layer passes on a constant 0.5 plus
  about a quarter of the input-dependent wobble, so after two layers the steering's reaction to
  the walls is about 1/16 of tanh's, while its constant part is not small: an almost fixed steer.
- Every scheme draws weights symmetric around 0 and biases are 0, so the first throttle's sign
  is still a coin flip.

**Hypotheses** (written before any run of part 1):

- **H1 (reproduction).** Tanh with Xavier gives S2a's summary exactly (1,433 stalled, 553
  crashed, 13 timeouts, 1 finisher, and every other number of S2a's `summary`).
- **H2 (the start is a coin flip everywhere).** In all nine configurations the first throttle is
  positive for 45–55 % of the brains, and 40–55 % never move.
- **H3 (the scale follows the variance).** Within tanh and within ReLU, He gives the largest
  median |steer| at step 0; ReLU with Xavier gives the smallest of all nine.
- **H4 (harder brains crash more and sooner).** Tanh/He and ReLU/He each crash more often than
  tanh/Xavier (28 %), with a shorter median crash time than its 4.6 s.
- **H5 (sigmoid hidden layers make nearly blind brains).** For every scheme, the median
  sensitivity of steer to the four side rays at step 0 (mean |s_k| over the four) with sigmoid is
  under a quarter of tanh's with the same scheme, and no sigmoid brain finishes.
- **H6 (still no circling).** No brain in any configuration turns more than 270° relative to the
  road.
- **H7 (wiring decides survival everywhere).** In every configuration with at least 5 long
  drivers (timeouts and finishers), at least 80 % of them have 3 or 4 of the side-ray signs right;
  and crashers average 2 ± 0.3 signs right, as four coin flips would.

### What changed versus what was held fixed

- **Changed:** the hidden activation (3) and the starting-weight scheme (3): 9 configurations ×
  2,000 brains = 18,000 brains.
- **Held fixed:** the shape [7, 16, 16, 2], tanh outputs, biases 0, track `train_loop_01`,
  seeds 0–99 with 20 cars each, S2a's random starts, physics v1, observation v1 and the exam's
  rules (2 laps, the stall rule, 92 s). Car c of seed s gets the c-th network of the seed's
  "init" stream in every configuration, so the nine brains of one (seed, car) share the same
  random draws, scaled by a different limit and squashed by a different activation.

### Setup

- He: weights evenly from ±√(6 / n_in) (limitation L2.2, ADR-101). Uniform: ±0.5 in every layer.
- Per brain, besides S2a's numbers: the size of the first throttle, the side-ray sensitivity at
  step 0 (exact, by backpropagation) and, for brains that moved, the spread (standard deviation)
  of steer over the drive.
- Run: `uv run python scripts/study_s2c.py --grid` (11 worker processes; the numbers do not
  depend on how many).

### Results

Run on 2026-12-17 (commit `limitation L2.3: study script, failure case chosen by a fixed rule`;
34 s on 11 processes). **Tanh with Xavier reproduced S2a's summary exactly**, every number.

| Hidden / starting weights | Stalled | Crashed | Timeout | Finished | Median \|steer\| at step 0 | Median side-ray sensitivity at step 0 | Median crash time |
|---|---:|---:|---:|---:|---:|---:|---:|
| tanh / Xavier (S2a) | 1,433 | 553 | 13 | 1 | 0.192 | 0.229 | 4.57 s |
| tanh / He | 1,342 | 644 | 7 | 7 | 0.399 | 0.390 | 3.23 s |
| tanh / uniform 0.5 | 1,439 | 547 | 13 | 1 | 0.187 | 0.223 | 4.63 s |
| ReLU / Xavier | 1,647 | 352 | 1 | 0 | 0.099 | 0.133 | 5.62 s |
| ReLU / He | 1,344 | 651 | 5 | 0 | 0.263 | 0.303 | 3.70 s |
| ReLU / uniform 0.5 | 1,657 | 342 | 1 | 0 | 0.097 | 0.130 | 5.65 s |
| sigmoid / Xavier | 1,145 | 855 | 0 | 0 | 0.436 | 0.012 | 2.63 s |
| sigmoid / He | 1,135 | 865 | 0 | 0 | 0.458 | 0.029 | 2.53 s |
| sigmoid / uniform 0.5 | 1,170 | 830 | 0 | 0 | 0.385 | 0.012 | 2.87 s |

![Outcomes, starting steer and side-ray sensitivity for the nine kinds](figures/s2c_part1_grid.png)

- **The coin flip at the start is the same for every kind.** The first throttle is positive for
  1,009 to 1,045 brains (50–52 %), and 958 to 995 never move (48–50 %).
- **What else stalls depends on the kind.** ReLU with Xavier or uniform weights gives weak
  throttles (median |throttle| at step 0 is 0.09, against 0.20 for tanh/Xavier), so 641 and 651
  brains are "too slow at 2 s", nearly twice tanh/Xavier's 339. Sigmoid brains never stop
  themselves and never crawl (0 of each): their throttle hardly changes during a drive, so a brain
  that starts moving keeps going until it crashes.
- **He brains act harder.** With tanh, He doubles the median starting steer (0.399 against 0.192),
  turns 237 brains into self-stoppers (118 with Xavier), and gives the most finishers of the study:
  7 of 2,000, against 1. ReLU/He is the only ReLU kind that steers as hard as tanh/Xavier.
- **Sigmoid brains steer hard but blindly.** Their median starting steer is the largest (0.39 to
  0.46), but steer reacts to the side rays 14 to 19 times less than tanh's with the same weights
  (0.012 against 0.229 for Xavier). Over a moving brain's drive the median spread of its steer is
  at most 0.01 (tanh/Xavier 0.05): it holds one steering angle. They crash soonest (median 2.5 to
  2.9 s) and none lasts 92 s.
- **Uniform 0.5 drives like Xavier.** Its weight variance (0.083 in every layer) is close to
  Xavier's in this shape (0.087, 0.0625, 0.111), and its numbers are within a few brains of
  Xavier's for tanh and for ReLU.
- **No circling anywhere.** The largest turn relative to the road is 104° (sigmoid / He).
- **Crashers stay coin flips.** Their average number of side-ray signs right is 1.87 to 2.02 in
  every kind (four fair coins: 2). Long drivers are well wired where there are enough of them:
  13 of 14 (tanh/Xavier and tanh/uniform) and 12 of 14 (tanh/He) have 3 or 4 right, but only
  3 of ReLU/He's 5.

### Failure analysis

- **Rule, fixed before looking:** the first sigmoid / Xavier brain, in seed and car order, that
  crashes. It is seed 0, car 2.
- **What it did:** it drove 9.5 m and hit the left wall after 2.77 s at 6.6 m/s.
- **Its steer was almost a constant:** −0.766 at the start, −0.754 at the crash, never outside
  −0.773 to −0.754, a fixed left turn. Its left rays shrank from 8.1 m and 17.2 m to 2.0 m and
  1.3 m, and the steering did not move: it was steering towards the wall it hit.
- **The sensitivity row explains it.** Steer's largest slope to a side ray at any step was 0.012
  (tanh/Xavier's median brain: 0.229). The +60° and +30° slopes at the crash are −0.006 and
  −0.013: the right sign, but about 50 times too weak to matter.
- **Why the slope is so small:** each of the second hidden layer's 16 sigmoid neurons stayed
  within 0.023 of its own average over the whole drive (the averages lie between 0.47 and 0.65).
  The output layer sees an almost fixed list of 16 numbers, so it gives an almost fixed answer.
  That answer is far from 0 only because the 16 averages are not all 0.5 and the output weights
  add them up.

### Conclusion

- **H1 supported:** tanh with Xavier gave S2a's summary exactly.
- **H2 supported:** the first throttle is a coin flip for every kind (50–52 % positive, 48–50 %
  never move).
- **H3 partly supported:** He gives the hardest steering within tanh (0.399) and within ReLU
  (0.263), as predicted. But the softest kind is ReLU with uniform 0.5 (0.0968), just below
  ReLU with Xavier (0.0988); the two are practically tied. (A first judge, which read S2a's
  2-decimal quartiles, tied them at 0.10 and would have called H3 supported by the order of the
  list; the judge was changed to 4 decimals before the numbers above were judged.)
- **H4 supported:** tanh/He crashes 32 % of its brains at a median 3.23 s, ReLU/He 33 % at 3.70 s,
  against 28 % at 4.57 s for tanh/Xavier.
- **H5 supported:** sigmoid's side-ray sensitivity is 1/19 (Xavier), 1/14 (He) and 1/18
  (uniform) of tanh's, close to the predicted 1/16, and no sigmoid brain finishes.
- **H6 supported:** no brain turns more than 104°.
- **H7 not supported as stated:** crashers average 2 ± 0.13 signs right in every kind, but
  ReLU/He's long drivers have 3 or more right in only 3 of 5 (60 %, the prediction said at least
  80 %). Five brains are too few to say whether ReLU survives by other means; the tanh kinds
  (14 long drivers each) are 86–93 %.
- **Which of S2a's findings are general:** the coin flip at the start, the absence of circling, and
  crashers wired like coin flips hold for all nine kinds. How hard the brains steer, how soon they
  crash and how many get far are properties of the activation and the weights' scale.

### What this teaches about AI

"A random network" is a sample from a distribution that we choose. The activation and the
starting-weight rule decide how big a random brain's decisions are and, separately, how much they
depend on what it sees. A sigmoid hidden layer gives large but nearly constant outputs: a brain
that has made up its mind before looking. A learner starting there must first make the network
sensitive to its inputs at all, which is part of why sigmoid networks learned slowly in S2b. He
initialisation does what it was made for: it gives ReLU brains the input-sensitivity tanh brains
have with Xavier.

---

## Part 2 — The wiring over the whole drive (limitation L2.4)

### Question and hypotheses

**Question.** S2a read a brain's "wiring" (whether steer's sensitivity to each of the four side
rays has the sign that avoids walls) once, at its last decision, and found crashers wired like four
coin flips and long drivers wired right. Is that one reading typical of the whole drive, or do the
signs change as the inputs change?

**Measures.** For S2a's own 2,000 tanh/Xavier brains on `train_loop_01`, for every brain that
moved and every step t of its drive: s_k(t), steer's exact sensitivity to side ray k (+60°, +30°,
−30°, −60°), and whether it is wired right (s < 0 for a left ray, s > 0 for a right ray). Per
brain and ray: the share of steps wired right and the number of sign changes. A brain's
**whole-drive wiring** is the number of rays wired right at more than half of its steps (0 to 4);
a brain is **steady** if no ray ever changes sign. Example: a ray wired right at steps 3 and 4 of
5 has a share of 0.4 and 2 sign changes, and does not count towards the whole-drive wiring.

**Why signs might change.** A tanh network's sensitivity is a sum over paths through the hidden
neurons, each weighted by the slopes (1 − h²) of the neurons on it. When the inputs change, the
slopes change, and a ray whose paths nearly cancel can change sign. A ray with a large |s| is
dominated by a few paths and should keep its sign.

**Hypotheses** (written before any run of part 2):

- **H8 (signs are steady).** At least 70 % of the moving brains keep all four signs at every step
  of their drive.
- **H9 (the last decision is typical).** For at least 90 % of the brains S2a read (crashed,
  timeout, finished), the number of rays wired right at the last decision equals the whole-drive
  wiring.
- **H10 (S2a's H4 holds over the drive).** Crashers' whole-drive wiring averages 2 ± 0.2 rays
  right (four coin flips: 2), and at least 12 of the 14 long drivers have 3 or 4 rays right over
  the drive (S2a at the last decision: 13).
- **H11 (the rays that change sign are weak ones).** The median |s| of rays that change sign at
  least once is under a quarter of the median |s| of rays that never do (each ray's |s| is its
  median over the drive).

### Setup

- The brains and drives are S2a's (car c of seed s is car c of seed s in the app); the brains
  that never moved are left out, since their inputs never change.
- Sensitivities by one batched forward and backward pass per brain, equal to the Network view's
  sensitivity row at every step (a test).
- Run: `uv run python scripts/study_s2c.py --wiring`.

### Results

Run on 2026-12-17 (commit `limitation L2.4: study script, post hoc analysis of the sign changes`;
7 s on 11 processes). 1,038 brains moved, 201,979 steps in all.

![Crashers' wiring read once and over the drive; how often a ray is wired right](figures/s2c_part2_wiring.png)

- **Signs are mostly a fixed trait of the brain.** 856 of the 1,038 moving brains (82 %) keep all
  four signs at every step. 160 have one ray that changes sign, 20 two, 2 three, none all four.
  Of the 4,152 rays of moving brains, 2,009 are wired right at every step, 1,997 at none, and only
  206 (5 %) in between; a ray that changes sign usually does so once or twice (median 1, IQR 1–2).
- **The rays that change are the weak ones.** Their median |s| over the drive is 0.025, against
  0.222 for rays that never change: a ninth.
- **Crashers' wiring is the same coin flip over the whole drive.** With the whole-drive count the
  crasher histogram is 49, 129, 204, 139, 32 (0 to 4 rays right), against 45, 128, 214, 138, 28 at
  the last decision and 34.6, 138.2, 207.4, 138.2, 34.6 for four fair coins; the mean is 1.957 in
  both readings. Long drivers: 13 of 14 have 3 or 4 rays right over the drive, as at the last
  decision; 12 of the 14 never change a sign.
- **The last decision agrees with the whole drive for 504 of 567 brains (89 %).** All 63 that
  disagree are crashers. 42 of them changed a sign in their last second.
- **Signs change most near the end of a crash.** The last second is 14 % of the crashers' steps
  but holds 40 % of their sign changes; 73 of the 142 crashers that ever change a sign do so in
  their last second. (This and the next point are post hoc, added after the run to explain the 63.)

### Failure analysis

- **Rule (fixed in the Brief before the run):** the crasher or long driver with the most sign
  changes. It is seed 35, car 12, a crasher that drove 66 s (1,982 steps).
- **Its +60° ray changed sign 57 times**, its other three rays never. The ray was wired right at
  95 % of the steps; its sensitivity ranged from −0.042 to +0.026 (median −0.034): the right sign
  most of the time, but tiny all the time.
- **The changes come in a burst.** They start at step 1,852, 4.3 s before the crash, and alternate
  every one to three steps while the ray reads 8.2 to 9.1 m. A slope that sits on zero changes sign
  with every small change of the inputs: it is chatter, not a change of the brain's rule.

### Conclusion

- **H8 supported:** 82 % of the moving brains keep all four signs for their whole drive (≥ 70 %
  predicted).
- **H9 not supported, narrowly:** the last decision matches the whole drive for 89 % of the brains
  S2a read (≥ 90 % predicted). The misses are all crashers and mostly sign changes in the last
  second, when the wall comes close and the inputs change fastest.
- **H10 supported:** crashers average 1.957 rays right over the drive, exactly S2a's mean at the
  last decision, and 13 of 14 long drivers are wired right over the drive.
- **H11 supported:** rays that change sign have a ninth of the |s| of rays that do not.
- **S2a's H4 stands.** Its reading at the last decision was slightly noisier for crashers, which
  are read where their signs are least stable, but neither the crashers' coin flip nor the long
  drivers' good wiring depends on the moment chosen.

### What this teaches about AI

A sensitivity is a local explanation: the slope at one point of a curved function. For random
tanh brains it is also a good global one, because a ray's sign changes only when its slope is
near zero, and then the ray hardly matters anyway. The moment the explanation is least reliable
is the moment people look hardest: just before a crash, when the inputs change fastest. Reading
the Network view at several steps, not one, is cheap insurance.

---

## Part 3 — The straight-line breakdown on every drive (limitation L2.5)

### Question and hypotheses

**Question.** To explain why an output changed between two steps a and b, S2a gave each input k
the share s_k(b) × (o_k(b) − o_k(a)), with s_k(b) the output's sensitivity to input k at the later
step and o_k the inputs; the shares add up to a predicted change. This is the what-if panel's
prediction read backwards. It treats the network as a flat slope, and S2a checked it on four cars
(within 0.06 of the actual change). How good is it over every stretch of every drive?

**Measures.** For S2a's 1,038 moving tanh/Xavier brains, every pair of steps (a, b = a + Δ) with
Δ = 1, 10 and 30 steps (1/30 s, 1/3 s, 1 s), for steer and for throttle: the error, predicted
minus actual change. Reported: the median, 95th percentile and largest |error|; the share within
S2a's 0.06; and, where the output really moved (|actual| ≥ 0.05), the share within a quarter of
the actual change. A second prediction uses the mean of the slopes at a and at b (the trapezoid
rule). A window **has a ray jump** when some ray reading changes by more than 10 m between two
consecutive steps inside it (a ray grazing a corner, S2a's "chattering").

**Worked example** (S2a's): steer's slope to the centre ray is −0.5 at b and the ray grows by 0.3;
its slope to the +60° ray is −0.01 and that ray shrinks by 0.05. Predicted change:
−0.5 × 0.3 + (−0.01) × (−0.05) = −0.15 + 0.0005 = −0.1495. If the actual change was −0.16, the
error is +0.0105, within 0.06. If the slope to the centre ray was −0.3 at a, the trapezoid uses
(−0.3 − 0.5) / 2 = −0.4 and predicts −0.12 + 0.00025 = −0.1198.

**Why the error should grow with Δ.** Over a short stretch the network is nearly flat; the error of
the end-slope rule grows with the square of the input change (the curvature times the change,
times the change), while the trapezoid's grows with its cube when the inputs move along a nearly
straight line.

**Hypotheses** (written before any run of part 3):

- **H12 (one step).** Over one step the end-slope breakdown is within 0.06 of the actual change in
  at least 99 % of the windows, for steer and for throttle.
- **H13 (one second).** Over 30 steps it is within 0.06 in at least 90 % of the windows, for both
  outputs, and its median error grows from 1 to 10 to 30 steps.
- **H14 (big misses come with jumps).** Of the 30-step windows it misses by more than 0.06, at
  least 80 % contain a ray jump, for both outputs, while fewer than half of all 30-step windows do.
- **H15 (both ends are better).** Over 30 steps the trapezoid's median error is at most half the
  end-slope's, for both outputs.

### Setup

- The brains and drives are S2a's; brains that never moved are left out (their inputs and outputs
  never change). The recorded actions are exactly the brains' outputs at the recorded
  observations, and the slopes are the Network view's (both checked by tests).
- Run: `uv run python scripts/study_s2c.py --breakdown`.
