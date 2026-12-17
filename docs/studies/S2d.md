# Study S2d — Learning by backpropagation, continued

Limitations Phase 3 (follow-up to [Study S2b](S2b.md)).

S2b trained small networks on the toy tasks sine and XOR with full-batch gradient descent and
compared the hidden activations sigmoid, tanh, ReLU and linear at depths 1, 3 and 5. Its
conclusion: sigmoid's learning signal vanishes with depth (about 4.5 times weaker per layer at the
start), deep sigmoid networks stall on the "predict the average" plateau, tanh and ReLU keep the
signal at full strength. Its Report left open that ReLU was judged with Xavier starting weights
(meant for tanh), that sigmoid's best learning rate sat at the top of its grid and its plateaus
might end after 3,000 epochs, that only one width, full batches and 10 seeds were tried, and
(task 3.7) that nobody checked whether the two-spirals config solves its task. S2d takes them one
at a time. It grows in parts, one per limitation; each part writes its predictions here before its
runs and never changes an earlier part. All numbers are in `docs/studies/S2d_results.json`, one
key per part, and come from `scripts/study_s2d.py`, whose `run_one` is S2b's `run_one` when
nothing is changed (a guard test checks that).

---

## Part 1 — ReLU with He starting weights (limitation L3.1)

### Question and hypotheses

**Question.** S2b judged ReLU with Xavier starting weights. He starting weights (limitation L2.2,
ADR-101) were designed for ReLU. Does ReLU learn differently with them, and do S2b's conclusions
about ReLU (it fits sine best at every depth; on XOR it is as good as tanh; too large a step kills
whole layers) still hold?

**What theory says.** Both schemes draw every weight as −a + 2a·u from the same uniform numbers u,
so with the same seed a He weight is the Xavier weight times c = √((n_in + n_out) / n_in) for its
layer. Biases start at 0, and ReLU(c·z) = c·ReLU(z) for any c > 0 (ReLU is *positively
homogeneous*). So at the start:
- every hidden weighted sum of the He network is the Xavier one times the product of the c's so
  far: the same signs, so **exactly the same dead neurons**;
- the output (the output layer's weighted sum, for XOR's sigmoid) is the Xavier one times
  **K = c₁·c₂·…·c_L**. Sine, depth 3: c₁ = √(17/1) = 4.12, c₂ = c₃ = √(32/16) = 1.41,
  c₄ = √(17/16) = 1.03, K = 4.12 × 1.41 × 1.41 × 1.03 = 8.50. Depth 1: K = 4.25; depth 5: 17.0.
  XOR: c₁ = √(10/2) = 2.24, middle √2, output √(9/8) = 1.06; K = 2.37, 4.74, 9.49;
- for the same error signal, the gradient of a weight in layer l is K / c_l times the Xavier one,
  so the vanishing ratio ρ = |g₁| / |g_out| changes by about c_out / c₁: 0.25 for sine,
  0.47 for XOR. **He should lower ρ for ReLU**, because it enlarges the first layer most. Only
  "about": the outputs, and so the error signals, differ.
- He's larger outputs and gradients act like a larger step, so its best learning rate should be
  smaller.

**Hypotheses** (written before any run of part 1):

- **H1 (reproduction).** ReLU with Xavier at S2b's four rates gives S2b's per-run final loss,
  solved, epochs to 0.01, ρ and dead shares exactly (to S2b's 4 significant digits).
- **H2 (homogeneity, exact).** For every He run, the share of dead neurons at the start equals the
  Xavier run's with the same seed, and its starting output is the Xavier output times K (relative
  error below 10⁻⁹).
- **H3 (ρ falls).** The median ρ with He is lower than with Xavier at every task and depth: by a
  factor between 2 and 8 for sine (theory about 4) and between 1.3 and 4 for XOR (theory about 2).
- **H4 (smaller best rates).** He's best rate is not larger than Xavier's in at least 5 of the 6
  (task, depth) cases.
- **H5 (ReLU still fits sine best).** At its best rate, He-ReLU's median final sine loss is below
  S2b's tanh (at tanh's best rate) at every depth.
- **H6 (XOR still learned).** At its best rate, He-ReLU solves at least 8 of 10 XOR seeds at every
  depth.
- **H7 (no big win).** At each scheme's own best rate, He's median final loss is within a factor
  of 3 of Xavier's in at least 5 of the 6 cases.
- **H8 (large steps still kill).** At XOR depth 5 with rate 3, He solves at most 2 of 10 seeds
  (Xavier solved 0, with two thirds of the neurons dead at the end).

### What changed versus what was held fixed

- **Changed:** the starting weights (Xavier, He) and one more rate below S2b's grid (sine 0.003,
  XOR 0.03), for ReLU only: 2 tasks × 3 depths × 2 schemes × 5 rates × 10 seeds = 600 runs.
- **Held fixed:** everything else of S2b: the tasks and their data, the widths (sine 16, XOR 8),
  the outputs (sine linear, XOR sigmoid), zero biases, MSE, full-batch gradient descent, 3,000
  epochs, seeds 0–9, the measures (final loss, solved = below 0.01, epochs to 0.01, ρ at epoch 1,
  dead share at the start and the end) and the statistics (median and IQR; paired bootstrap of
  the difference in medians of log₁₀ values, 10,000 resamples, seed 2026).
- **Reproduce:** `uv run python scripts/study_s2d.py --he`; figure with
  `uv run --with matplotlib python scripts/study_s2d.py --figures`.

### Results (run 2026-12-17, 600 runs, 55 s on 11 processes)

**Reproduction and homogeneity.** ReLU with Xavier at S2b's four rates reproduced all 240 of
S2b's ReLU runs field for field (final loss, solved, epochs to 0.01, ρ, dead shares). All 300 He
runs started with exactly the same dead neurons as their Xavier twins, and their starting output
was the Xavier output times K to a relative error of 9 × 10⁻¹⁵ (rounding only).

**Each scheme at its best rate** (median over 10 seeds; S2b's tanh at its best rate for reference):

| Task | Depth | Xavier: rate, final loss, solved, epochs to 0.01 | He: rate, final loss, solved, epochs to 0.01 | S2b tanh | ρ Xavier → He |
|---|---|---|---|---|---|
| sine | 1 | 0.1 · 0.00064 · 10/10 · 249 | 0.03 · 0.0042 · 9/10 · 1,902 | 0.0051 | 1.08 → 0.27 |
| sine | 3 | 0.03 · 0.00011 · 10/10 · 559 | 0.03 · 0.0037 · 6/10 · 1,800 | 0.0013 | 1.11 → 0.24 |
| sine | 5 | 0.03 · 0.00010 · 10/10 · 607 | 0.01 · 0.0029 · 9/10 · 1,764 | 0.0017 | 1.16 → 0.18 |
| XOR | 1 | 3 · 0.000048 · 10/10 · 47 | 3 · 0.000047 · 10/10 · 37 | 0.000044 | 1.58 → 0.71 |
| XOR | 3 | 1 · 0.000011 · 10/10 · 55 | 3 · 0.0000036 · 9/10 · 17 | 0.0000089 | 1.69 → 0.69 |
| XOR | 5 | 1 · 0.0000084 · 8/10 · 57 | 1 · 0.0000039 · 9/10 · 28 | 0.0000048 | 1.96 → 0.68 |

Paired bootstrap of log₁₀ final loss, He − Xavier (each at its best rate): sine +0.82, +1.46,
+1.45 at depths 1, 3, 5, every interval above 0 (He 6.5 to 29 times worse); XOR −0.01 [−0.20,
−0.006], −0.48 [−1.07, −0.33], −0.31 [−2.26, +0.10] (He equal at depth 1, 3 times better at
depth 3, no clear difference at depth 5). On sine He diverges where Xavier learns: every He seed
diverges at rate 0.1 at depth 1, 5 of 10 at depth 3, 7 of 10 at depth 5; Xavier never diverges
in part 1.

![Median final loss against the rate, ReLU with Xavier and with He, S2b's tanh as a dotted line](figures/s2d_part1_he.png)

### The hypotheses

- **H1 (reproduction): holds.** 240 of 240 runs equal.
- **H2 (homogeneity): holds.** 300 of 300 starts have the same dead neurons; output ratio error
  9 × 10⁻¹⁵.
- **H3 (ρ falls): holds.** Xavier's ρ over He's: sine 3.9, 4.6, 6.4 (theory about 4), XOR 2.2,
  2.5, 2.9 (theory about 2.1). It grows a little with depth because the error signals differ.
- **H4 (smaller best rates): holds.** He's best rate is not larger in 5 of 6 cases (smaller at
  sine depths 1 and 5, equal at sine depth 3 and XOR depths 1 and 5, larger at XOR depth 3).
- **H5 (ReLU still fits sine best): fails at depths 3 and 5.** He-ReLU (0.0037, 0.0029) is worse
  than S2b's tanh (0.0013, 0.0017) there; it is better only at depth 1 (0.0042 against 0.0051).
  ReLU with Xavier stays the best on sine at every depth.
- **H6 (XOR still learned): holds.** 10, 9 and 9 of 10 seeds solved.
- **H7 (no big win): fails.** On sine He is 6.5 to 29 times worse; on XOR it is within a factor
  of 3 at depths 1 and 5 and just over 3 times better at depth 3 (3.02). Only 2 of 6 cases are
  within 3, not 5.
- **H8 (large steps still kill): fails.** At XOR depth 5, rate 3, He solves 4 of 10 seeds where
  Xavier solved 0; both end with half to two thirds of the neurons dead (0.54 and 0.66).

### Post hoc: why He is worse on sine (written after the results above)

Two measurements on sine with one hidden layer, where the network's output is a broken line whose
corners ("kinks") sit where a first-layer neuron switches on, at x* = −b / w
(`--he-posthoc`, 30 more runs):

| Scheme, rate | Starting loss | Final loss | Mean \|w₁\| at the end | Spread of the kinks (standard deviation) |
|---|---|---|---|---|
| Xavier, 0.1 | 0.41 | 0.00064 | 0.35 | 1.62 |
| Xavier, 0.03 | 0.41 | 0.00067 | 0.33 | 1.54 |
| He, 0.03 | 3.93 | 0.0042 | 0.97 | 1.04 |

Kinks spread evenly over [−π, π] would have a standard deviation of π / √3 = 1.81. Every neuron
starts with its kink at 0, because all biases are 0. To fit a sine the kinks must spread out, and
a kink moves by −Δb / w when the bias changes by Δb: the larger the first-layer weight, the slower
the kink moves. Sine has a single input, so He's first-layer limit is √(6 / 1) = 2.45 against
Xavier's √(6 / 17) = 0.59, 4.1 times larger. He also starts 10 times further from the answer
(loss 3.9 against 0.41) because its output is K = 4.25 times larger, and that large error forces
a smaller rate: at 0.1 every He seed diverges. With the smaller rate and the larger weights, He's
kinks spread only to 1.04 in 3,000 epochs, against 1.54 for Xavier at the same rate. XOR has only
four points, which a few well-placed corners separate, which is probably why He does no harm
there.

### Conclusion of part 1

- He and Xavier ReLU networks start as **the same function at different volume** (exact, by
  positive homogeneity): the same dead neurons, an output K = 2.4 to 17 times larger. Everything
  that differs comes from the step sizes that volume implies.
- **He is not better for ReLU here; on sine it is clearly worse.** These networks are narrow
  (8 or 16) and shallow (at most 5 layers), and sine has one input, where He's rule √(6 / n_in)
  gives its largest first-layer weights. The signal-keeping He was built for matters for deep
  networks; at depth 5 Xavier ReLU's ρ was already 1.2 to 2.
- **S2b's conclusions about ReLU stand for Xavier, the setting S2b used,** and partly change with
  He: ReLU fits sine best only with Xavier; on XOR, ReLU with either scheme is as good as tanh;
  large steps still kill layers with He, though less often (4 of 10 solved at rate 3, depth 5).
- He lowers ρ (the first layer gets relatively less gradient), as the homogeneity argument
  predicts, by about c_out / c₁.
- Uncertain: He's best XOR rate at depth 1 and 3 was the top of the grid (3); one width per task.

---

## Part 2 — Sigmoid with larger rates and ten times the epochs (limitation L3.2)

### Question and hypotheses

**Question.** In S2b, sigmoid's best learning rate was the largest on the grid in 5 of 6 cases,
so the grid may have stopped too early, and the plateaus of the deep sigmoid networks might end
after more than 3,000 epochs. With larger rates and ten times the epochs, does sigmoid catch up,
and does S2b's depth gap survive?

**What theory says.** Sigmoid's slope is at most 1/4, so each sigmoid layer passes back at most a
quarter of the learning signal: with one hidden layer the gradient reaching the first layer is
about a quarter of tanh's, so sigmoid's "right" rate should be roughly four times tanh's. With
five layers the first layer gets about (1/4)⁵ ≈ 1/1,000 of the signal (S2b measured ρ = 0.0006 to
0.0008). A larger rate scales every layer's step by the same factor, so it cannot fix the
*ratio*: the last layers, which already get a full signal, diverge before the first layers move.
More epochs give more steps, but on a plateau each step moves almost nothing.

**Hypotheses** (written before any run of part 2):

- **H9 (reproduction).** At epoch 3,000, S2b's four rates give S2b's sigmoid numbers exactly (loss,
  epochs to 0.01 when within 3,000, ρ).
- **H10 (the grid now brackets the best).** In every (task, depth), the best rate at 3,000 epochs
  is not the largest of the seven: the top rate is worse or diverges.
- **H11 (depth 1 gets faster).** At depth 1 the best rate at 3,000 epochs lies above S2b's grid on
  at least one task, and solves 10 of 10 seeds on both tasks.
- **H12 (the depth gap survives the rates).** At 3,000 epochs, depth-5 sigmoid at its best rate
  has a median loss at least 10 times S2b's tanh at depth 5 on both tasks.
- **H13 (patience rescues depth 3).** By 30,000 epochs, depth-3 sigmoid at its best rate solves at
  least 8 of 10 seeds on both tasks.
- **H14 (deep XOR stays stuck).** By 30,000 epochs, depth-5 sigmoid solves at most 5 of 10 XOR
  seeds at every rate.
- **H15 (ten times the budget is not enough).** At 30,000 epochs, depth-5 sigmoid's median loss at
  its best rate is still above S2b's tanh at depth 5 after 3,000 epochs, on both tasks.

### What changed versus what was held fixed

- **Changed:** three rates above S2b's grid (sine 1, 3, 10; XOR 10, 30, 100) and the budget, 30,000
  epochs with the loss kept after 3,000, 10,000 and 30,000. Sigmoid only: 2 tasks × 3 depths × 7
  rates × 10 seeds = 420 runs.
- **Held fixed:** everything else of S2b (data, widths, outputs, Xavier, zero biases, MSE, full
  batch, seeds 0–9, measures, statistics). "Best rate" is chosen per checkpoint by the lowest
  median loss there (ties: the smaller rate).
- **Reproduce:** `uv run python scripts/study_s2d.py --sigmoid`.
