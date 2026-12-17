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
