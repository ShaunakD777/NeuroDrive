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

### Results (run 2026-12-17, 420 runs, 9 min on 11 processes)

**Reproduction.** At epoch 3,000, all 240 runs at S2b's four rates gave S2b's loss, epochs to
0.01 and ρ exactly.

**Each depth at its best rate** (median over 10 seeds; the best rate chosen at each checkpoint;
"solved" = loss below 0.01 at that checkpoint):

| Task | Depth | Best rate (3,000 / 30,000) | Loss at 3,000 | Loss at 10,000 | Loss at 30,000 | Solved by 30,000 | Median epochs to 0.01 | S2b tanh: loss at 3,000, epochs to 0.01 |
|---|---|---|---|---|---|---|---|---|
| sine | 1 | 0.3 / 0.3 | 0.0032 | 0.00020 | 0.000012 | 10/10 | 1,646 | 0.0051, 569 |
| sine | 3 | 0.1 / 0.3 | 0.023 | 0.0049 | 0.00096 | 10/10 | 6,817 | 0.0013, 316 |
| sine | 5 | 0.3 / 0.3 | 0.065 | 0.018 | 0.00073 | 10/10 | 12,910 | 0.0017, 629 |
| XOR | 1 | 30 / 30 | 0.000024 | 0.0000067 | 0.0000022 | 10/10 | 95 | 0.000044, 55 |
| XOR | 3 | 10 / 10 | 0.000020 | 0.0000044 | 0.0000013 | 10/10 | 720 | 0.0000089, 33 |
| XOR | 5 | 10 / 10 | 0.25 | 0.083 | 0.0000020 | 8/10 (10/10 at rate 3) | 9,788 (10,880 at rate 3) | 0.0000048, 92 |

**Above the old grid.** On sine every rate above 0.3 fails: at rate 1 the one-layer network
diverges (8 of 10 seeds), and the deeper ones stop at a loss of 510 (depth 3) and 390 (depth 5)
with saturated sigmoids (56 % and 36 % of the hidden pairs at the end, against 0 % at the start); rates 3 and 10
diverge everywhere. So S2b's top rate, 0.3, was in fact sine's best. On XOR the best moves up:
30 at depth 1 (S2b's top was 3), 10 at depths 3 and 5; rate 100 ends every depth at a loss of
0.5, the score of a network that answers 1 (or 0) for every corner, with its sigmoids saturated.

**The plateau has a length.** At XOR depth 3 the epochs to 0.01 fall as the rate rises: 14,110
(rate 0.3), 4,237 (1), 1,435 (3), 720 (10). The first three multiply to about the same "distance"
η × epochs ≈ 4,200–4,300: at small rates the plateau is a fixed stretch of the path that the rate
only crosses faster. At XOR depth 5 the plateau is about 7 to 8 times longer (η × epochs ≈ 32,600
at rate 3), which S2b's 3,000 epochs could not cross at any rate.

![Median loss against the rate after 3,000, 10,000 and 30,000 epochs; S2b's grid shaded; S2b's tanh dotted](figures/s2d_part2_sigmoid.png)

### The hypotheses

- **H9 (reproduction): holds.** 240 of 240.
- **H10 (the grid now brackets the best): holds.** In all six cases the top rate is worse or
  diverges, at every checkpoint.
- **H11 (depth 1 gets faster): fails on sine.** XOR's best moved above S2b's grid (30, loss
  0.000024 against 0.00024 at rate 3, solving 10 of 10), but sine's best stayed at 0.3, which
  solves 7 of 10 by epoch 3,000; rate 1 diverges.
- **H12 (the depth gap survives the rates): holds.** At 3,000 epochs depth-5 sigmoid at its best
  rate is 39 times (sine) and 53,000 times (XOR) worse than S2b's tanh.
- **H13 (patience rescues depth 3): holds.** 10 of 10 by 30,000 epochs on both tasks.
- **H14 (deep XOR stays stuck): fails.** At rate 3, every seed leaves the plateau by 30,000 epochs
  (median epoch 10,880); at rate 10, 8 of 10.
- **H15 (ten times the budget is not enough): fails.** At 30,000 epochs depth-5 sigmoid reaches
  0.00073 (sine) and 0.0000020 (XOR), below S2b's tanh after 3,000 epochs (0.0017, 0.0000048).
  It needs about 20 (sine: 12,910 against 629) to 120 (XOR: 10,880 against 92) times as many
  epochs as tanh to reach 0.01.

### Conclusion of part 2

- **S2b's grid edge was real on XOR, not on sine.** XOR's sigmoid wants rates of 10–30, three to
  ten times S2b's top; sine's best was S2b's top, 0.3, and every larger rate fails. That matches
  "a sigmoid layer passes back at most a quarter of the signal" only roughly: sine's linear output
  layer gets the full signal and diverges first.
- **S2b's depth lesson changes from "cannot learn" to "learns 20 to 120 times more slowly".**
  Deep sigmoid networks are not stuck for good on the plateau; with ten times the epochs every
  depth solves both tasks, and depth 5 then ends below tanh's 3,000-epoch loss. What S2b showed
  was a plateau longer than its budget.
- **A rate cannot fix a ratio.** Larger rates shorten the plateau only until the layers that
  already get the full signal saturate or diverge (XOR depth 5: rate 3 is best by 30,000 epochs;
  30 and 100 end at 0.37 and 0.5). The vanishing ratio ρ is a property of the network at its
  start, not of the step size.
- Why the driving networks use tanh stays right: the same answer at 1/20 to 1/120 of the epochs.
- Uncertain: tanh was not given 30,000 epochs or larger rates here; the plateau lengths are
  medians of 10 seeds; one width per task.

---

## Part 3 — Fresh seeds, other widths, minibatches (limitation L3.3)

### Question and hypotheses

**Question.** S2b used 10 seeds, one width per task (sine 16, XOR 8) and full batches. Do its
findings survive 30 fresh seeds, narrower and wider networks, and minibatch gradient descent?

**What theory says.**
- *Seeds:* with 10 seeds a share like "2 of 10 fail" has a wide uncertainty (anything from about
  3 % to 56 % is plausible); 30 more seeds narrow it.
- *Width:* with Xavier and equal layer widths n, each weight has variance 1/n, so a layer's
  weighted sum keeps roughly the same size at any width; sigmoid's slope ceiling 1/4 does not
  depend on the width either. So the vanishing factor per layer should stay about 4–5. Width
  should matter for ReLU's dead layers: a layer dies when all its n neurons switch off for every
  example, which gets much less likely as n grows.
- *Minibatches:* with N examples and batch size B, an epoch is N / B steps, each with the average
  gradient of B examples. Sine (N = 128) with B = 8 takes 16 steps per epoch, XOR (N = 4) with
  B = 1 takes 4. Part 2 found that, at small rates, a plateau is crossed after a roughly fixed
  rate × steps; with 4 to 16 times the steps, sigmoid's depth-5 plateau (about 10,000 full-batch
  epochs at rate 3 on XOR, 13,000 at 0.3 on sine) might be crossed within 3,000 epochs. The noise
  of small batches should make the largest rates fail more often.

**Hypotheses** (written before any run of part 3):

*Fresh seeds 10–39, each activation at S2b's best rate:*
- **H16 (S2b's extremes hold).** Every condition S2b solved 10 of 10 is solved by at least 80 % of
  the fresh seeds, and every one it solved 0 of 10 by at most 20 %.
- **H17 (ReLU fits sine best).** The paired bootstrap interval of ReLU − tanh (log₁₀ final loss)
  lies below 0 at every depth.
- **H18 (sigmoid is worse deep).** The interval of tanh − sigmoid lies below 0 at depths 3 and 5 on
  both tasks.
- **H19 (ReLU's XOR failures are rare and all-or-nothing).** At XOR depth 5 between 5 % and 40 % of
  the fresh ReLU runs are stuck (final loss ≥ 0.1 or diverged), and none ends between 0.01 and 0.1.

*Widths (sine 8, 32, 64; XOR 4, 16, 32), sigmoid, tanh and ReLU, S2b's four rates, seeds 0–9:*
- **H20 (vanishing does not depend on width).** Sigmoid's per-layer factor (ρ at depth 1 over ρ at
  depth 5, to the power 1/4) is between 3 and 6 at every width on both tasks.
- **H21 (deep sigmoid fails at every width).** At depth 5 and its best rate, sigmoid solves at most
  1 of 10 seeds at every width on both tasks (3,000 epochs).
- **H22 (tanh and ReLU learn when wider).** At depth 5 and their best rates, tanh and ReLU each
  solve at least 8 of 10 seeds at every width larger than S2b's (sine 32, 64; XOR 16, 32).
- **H23 (width protects ReLU).** At XOR depth 5 the number of stuck ReLU seeds at its best rate
  does not rise with width: width 4 ≥ width 8 (S2b: 2) ≥ width 32.

*Minibatches (sine B = 8 and 32; XOR B = 1), sigmoid, tanh and ReLU, S2b's four rates, seeds 0–9,
3,000 epochs:*
- **H24 (more steps, faster).** At depth 1, tanh and ReLU at their best rate reach 0.01 in fewer
  epochs (median) with every batch size than S2b's full batch.
- **H25 (more steps shorten the plateau).** Depth-5 sigmoid at its best rate solves at least 5 of 10
  seeds with XOR B = 1 and with sine B = 8.
- **H26 (the ranking holds at depth 5).** With every batch size, depth-5 sigmoid's median final loss
  at its best rate is above tanh's and ReLU's.
- **H27 (small batches make the top rate riskier).** At each task's largest rate (sine 0.3, XOR 3)
  more runs end stuck with sine B = 8 and with XOR B = 1 than with the full batch (summed over
  the three activations and three depths).

### What changed versus what was held fixed

- **Changed, one at a time:** the seeds (10–39, 720 runs: 2 tasks × 3 depths × 4 activations ×
  30 seeds, each activation at S2b's best rate, so the fresh seeds test S2b's choices without
  re-choosing them); the width (2,160 runs); the batch size (1,080 runs). Every width and batch
  run uses S2b's four rates and picks the best per condition, as S2b did.
- **Held fixed:** S2b's tasks and data per seed, outputs, Xavier, zero biases, MSE, 3,000 epochs,
  the measures and statistics. A minibatch epoch shuffles the examples from the seed's "batches"
  stream; ρ is still measured on the full batch before the first step.
- **Reproduce:** `uv run python scripts/study_s2d.py --fresh-seeds --widths --batches`.

### Results (run 2026-12-17/18, 3,960 runs, about 20 min on 11 processes)

**(a) Fresh seeds 10–39, at S2b's best rates.** S2b's table survives almost line for line:

| Task | Depth | Solved of 30 (S2b of 10): sigmoid · tanh · ReLU · linear | Median final loss, fresh (S2b): sigmoid · tanh · ReLU |
|---|---|---|---|
| sine | 1 | 21 (7) · 30 (10) · 30 (10) · 0 (0) | 0.0032 (0.0032) · 0.0050 (0.0051) · 0.00036 (0.00064) |
| sine | 3 | 0 (0) · 30 (10) · 30 (10) · 0 (0) | 0.023 (0.023) · 0.0018 (0.0013) · 0.00013 (0.00011) |
| sine | 5 | 0 (0) · 30 (10) · 30 (10) · 0 (0) | 0.064 (0.065) · 0.0017 (0.0017) · 0.00013 (0.00010) |
| XOR | 1 | 30 (10) · 30 (10) · 29 (10) · 0 (0) | 0.00025 (0.00024) · 0.000047 (0.000044) · 0.000048 (0.000048) |
| XOR | 3 | 30 (10) · 30 (10) · 29 (10) · 0 (0) | 0.000067 (0.000073) · 0.0000088 (0.0000089) · 0.000010 (0.000011) |
| XOR | 5 | 0 (0) · 25 (8) · 25 (8) · 0 (0) | 0.25 (0.25) · 0.0000064 (0.0000048) · 0.0000044 (0.0000084) |

The paired bootstrap on the fresh seeds gives the same verdicts as S2b's: ReLU − tanh on sine
−1.15, −1.13, −1.12 (every interval below 0); tanh − sigmoid below 0 at depths 3 and 5 on both
tasks and at XOR depth 1 (−0.73), no clear difference at sine depth 1 (+0.20 [−0.13, +0.34]);
ReLU − tanh on XOR no clear difference at any depth. At XOR depth 5, 5 of 30 ReLU runs and 5 of
30 tanh runs end stuck at losses of 0.167 to 0.5, and no run ends between 0.01 and 0.1: all-or-nothing, 17 %
(S2b: 2 of 10 each).

**(b) Widths** (each activation at its best of S2b's four rates; 10 seeds):

| Task | Width | Sigmoid's per-layer factor (ρ₁/ρ₅)^¼ | Depth 5 solved: sigmoid · tanh · ReLU | Depth 1 median loss: sigmoid · tanh · ReLU |
|---|---|---|---|---|
| sine | 8 | 4.3 | 0 · 10 · 9 | 0.0062 · 0.0083 · 0.0010 |
| sine | 16 (S2b) | 4.7 | 0 · 10 · 10 | 0.0032 · 0.0051 · 0.00064 |
| sine | 32 | 4.2 | 0 · 10 · 10 | 0.0050 · 0.0031 · 0.00016 |
| sine | 64 | 4.3 | 0 · 10 · 10 | 0.012 · 0.0018 · 0.00027 |
| XOR | 4 | 5.1 | 0 · 6 · 5 | 0.00029 · 0.000062 · 0.125 |
| XOR | 8 (S2b) | 4.4 | 0 · 8 · 8 | 0.00024 · 0.000044 · 0.000048 |
| XOR | 16 | 4.1 | 0 · 10 · 10 | 0.00024 · 0.000039 · 0.000048 |
| XOR | 32 | 4.5 | 0 · 10 · 6 | 0.00022 · 0.000039 · 0.000022 |

ReLU at XOR depth 5, stuck seeds by rate and width (S2b's width 8 from S2b):

| Rate | Width 4 | Width 8 | Width 16 | Width 32 |
|---|---|---|---|---|
| 0.1 | 5 | 0 | 0 | 0 |
| 1 | 8 | 2 | 0 | 0 |
| 3 | 10 | 10 | 6 | 4 |

![Median final loss at the best rate against the width](figures/s2d_part3_widths.png)

**(c) Minibatches** (each activation at its best rate; 3,000 epochs, so 16 (sine B = 8), 4
(sine B = 32) or 4 (XOR B = 1) times as many steps as the full batch):

| Task, batch | Depth 1 epochs to 0.01: tanh · ReLU (full batch) | Depth 5 solved: sigmoid · tanh · ReLU (full batch) | Depth 5 median loss: sigmoid · tanh · ReLU |
|---|---|---|---|
| sine, 8 | 40 · 55 (569 · 249) | 9 · 10 · 10 (0 · 10 · 10) | 0.000028 · 0.0000039 · 0.0000072 |
| sine, 32 | 145 · 65 (569 · 249) | 6 · 10 · 10 (0 · 10 · 10) | 0.0082 · 0.000051 · 0.000015 |
| XOR, 1 | 46 · 32 (55 · 47) | 0 · 10 · 10 (0 · 8 · 8) | 0.25 · 0.000013 · 0.000032 |

With single examples, deep sigmoid on XOR does worse than with the full batch: at depth 3 it
solves 0 of 10 at every rate (full batch: 10 of 10 at rate 3) and stays at 0.25. At each task's
largest rate small batches end stuck more often: 40 against 33 runs (sine B = 8) and 69 against
27 (XOR B = 1), out of 90.

![Median final loss at the best rate against the batch size](figures/s2d_part3_batches.png)

### The hypotheses

- **H16 (S2b's extremes hold): holds.** All 21 conditions S2b solved 10/10 or 0/10 keep that
  pattern on the fresh seeds (lowest: 25 of 30 at XOR depth 5).
- **H17 (ReLU fits sine best): holds** at every depth.
- **H18 (sigmoid is worse deep): holds** at depths 3 and 5 on both tasks.
- **H19 (ReLU's XOR failures rare and all-or-nothing): holds.** 5 of 30 (17 %), none in between.
- **H20 (vanishing does not depend on width): holds.** Factor 4.1 to 5.1 at every width.
- **H21 (deep sigmoid fails at every width): holds.** 0 of 10 everywhere.
- **H22 (tanh and ReLU learn when wider): fails in one case.** ReLU at XOR width 32 solves 6 of
  10 at its best rate (3); at rate 1 it solves 10 of 10. The other seven cases solve 10 of 10.
- **H23 (width protects ReLU): fails as written.** At each width's best rate the stuck counts are
  5 (width 4), 2 (8), 4 (32): the median picks rate 3 for width 32, where 4 seeds die while the
  other 6 reach the lowest losses. At the same rate, width does protect: rate 1 gives 8, 2, 0, 0
  stuck seeds from width 4 to 32; rate 3 gives 10, 10, 6, 4.
- **H24 (more steps, faster): holds.** Every minibatch case reaches 0.01 in fewer epochs at depth 1
  (sine B = 8: tanh 40 against 569).
- **H25 (more steps shorten the plateau): half.** Sine B = 8 solves 9 of 10 at depth 5 within
  3,000 epochs (median epoch 771; full batch 0). XOR B = 1 solves 0 at every rate.
- **H26 (the ranking holds at depth 5): holds.** Sigmoid stays worst with every batch size.
- **H27 (small batches make the top rate riskier): holds.** 40 against 33 and 69 against 27.

### Conclusion of part 3

- **S2b's table is not a 10-seed accident.** On 30 seeds it never saw, every activation's solved
  pattern, ranking and paired comparison came out the same, at the rates S2b chose.
- **Vanishing does not depend on width.** Sigmoid's signal falls by a factor of 4.1 to 5.1 per
  layer at every width from 4 to 64, and deep sigmoid networks fail within 3,000 full-batch epochs
  at all of them. Width changes losses by a few times, not the ranking.
- **Width protects ReLU from dead layers at a given rate,** as the "all n neurons must switch off"
  argument says (rate 1: 8, 2, 0, 0 stuck seeds from width 4 to 32). But wider ReLU networks also
  tolerate larger rates for most seeds, so choosing the rate by the median can pick a rate that
  kills a large minority: a median hides a 40 % failure rate.
- **Minibatches are many cheaper steps, and they change the speed, not the ranking.** On sine
  (128 points) 16 steps per epoch make everything 4 to 14 times faster and let deep sigmoid escape
  within 3,000 epochs. On XOR (4 points) single-example steps help tanh and ReLU but stop deep
  sigmoid altogether, even at depth 3, which the full batch solves. Our guess, not tested: near
  the "predict 0.5" plateau the four examples' gradients nearly cancel, so the full batch follows
  the small sum that remains, while single-example steps are dominated by the large parts that
  cancel; the deep sigmoid's weak signal at the first layers is lost in that noise.
- Uncertain: widths and batches each used seeds 0–9 and S2b's four rates; the XOR minibatch
  explanation is a guess; no width × batch combinations.

---

## Part 4 — Settings that solve two spirals (limitation L3.4)

### Question and hypotheses

**Question.** The toy lab offers a two-spirals config (task 3.7: network [2, 16, 16, 1], tanh
hidden, sigmoid output, MSE, plain gradient descent at rate 0.5 for 5,000 epochs), but nobody
checked that it solves its task. Does it, and if not, which settings do?

**Solved** means every one of the 200 training points on the right side of 0.5 *and* an MSE below
0.01. Example: outputs 0.02, 0.97, 0.45 for labels 0, 1, 1 put the third point on the wrong side,
so the network has not solved it, whatever its loss. As a second check that the network learned
the two curves rather than fencing off its 200 points, it is also scored on 198 points it never
sees: on each arm, the points halfway between two training points (no noise).

**Procedure (fixed before the runs).**
1. The shipped default on seeds 0–9.
2. Eight candidates on the tuning seeds 0–4, each for 20,000 epochs, scored after 2,000, 5,000,
   10,000 and 20,000: plain gradient descent at rates 0.5, 1 and 2, and Adam (β₁ 0.9, β₂ 0.999,
   ε 10⁻⁸) at 0.003, 0.01 and 0.03, all at width 16; plus width 32 with gradient descent at 1 and
   with Adam at 0.01.
3. The choice: among the (candidate, checkpoint) pairs that solve all 5 tuning seeds, the fewest
   epochs; then plain gradient descent before Adam (simpler), the smaller width, the smaller rate.
4. Confirmation on seeds 5–14, which played no part in the choice. If it solves at least 9 of
   10, it becomes the shipped two-spirals default (ADR-102).

**Hypotheses** (written before any run of part 4):

- **H28 (the default nearly works).** The shipped default solves at most 2 of 10 seeds, but
  classifies at least 95 % of the points right (median).
- **H29 (patience alone is enough).** Gradient descent at 0.5 solves all 5 tuning seeds by 20,000
  epochs.
- **H30 (Adam is faster).** At least one Adam candidate solves all 5 tuning seeds by 5,000 epochs.
- **H31 (the choice holds).** The chosen setting solves at least 9 of the 10 confirmation seeds.
- **H32 (it learned the curves).** On the points between, the chosen setting classifies at least
  95 % right (median over the confirmation seeds).

- **Reproduce:** `uv run python scripts/study_s2d.py --spirals`.

### Results (run 2026-12-18, 60 runs, 68 s on 11 processes)

**The shipped default** (plain gradient descent at 0.5, 5,000 epochs) solves 2 of 10 seeds. The
median seed gets 98.3 % of the training points right (loss 0.019) and 98.7 % of the points
between; the worst seed, 5, only 51.5 %: its boundary cuts across the spirals.

**The candidates** on the tuning seeds 0–4 (seeds solved of 5, and the median loss, at each
checkpoint; no run diverged):

| Candidate | 2,000 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|
| SGD 0.5, width 16 (the old default) | 0 · 0.22 | 0 · 0.016 | 4 · 0.0025 | 5 · 0.00038 |
| SGD 1, width 16 | 0 · 0.082 | 4 · 0.0030 | 5 · 0.00057 | 5 · 0.00013 |
| SGD 2, width 16 | 1 · 0.014 | 4 · 0.00053 | 5 · 0.00012 | 5 · 0.000044 |
| Adam 0.003, width 16 | **5 · 0.00047** | 5 · 0.000031 | 5 · 0.0000017 | 5 · 1.4 × 10⁻⁸ |
| Adam 0.01, width 16 | 5 · 0.000077 | 5 · 0.0000073 | 5 · 3.9 × 10⁻⁷ | 5 · 2.2 × 10⁻⁹ |
| Adam 0.03, width 16 | 4 · 0.000022 | 5 · 0.0000022 | 5 · 1.4 × 10⁻⁷ | 5 · 9.9 × 10⁻¹⁰ |
| SGD 1, width 32 | 0 · 0.10 | 3 · 0.0051 | 5 · 0.00090 | 5 · 0.00017 |
| Adam 0.01, width 32 | 5 · 0.000036 | 5 · 0.0000033 | 5 · 1.9 × 10⁻⁷ | 5 · 1.0 × 10⁻⁹ |

**The choice**, by the rule fixed before the runs: the fewest epochs that solve all five tuning
seeds is 2,000, reached by three Adam candidates; the narrower and then the smaller rate wins:
**Adam at 0.003, width 16, 2,000 epochs.** **Confirmation** on seeds 5–14: 10 of 10 solved,
median loss 0.00028, every training point and every point between classified right on every
seed. It is now the shipped two-spirals default (ADR-102); `nd train --config
configs/toy_two_spirals.yaml` (seed 0) ends at a loss of 0.00028 after 2,000 epochs.

![The output over the plane for seed 5: the old default (left) and the chosen setting (right)](figures/s2d_part4_spirals.png)

### The hypotheses

- **H28 (the default nearly works): holds.** 2 of 10 solved; median 98.3 % right.
- **H29 (patience alone is enough): holds.** Plain gradient descent at 0.5 solves 4 of 5 by 10,000
  epochs and 5 of 5 by 20,000: the old default was a budget too short, not a wrong method.
- **H30 (Adam is faster): holds.** All four Adam candidates solve 5 of 5 by 5,000 epochs, three of
  them by 2,000.
- **H31 (the choice holds): holds.** 10 of 10 confirmation seeds.
- **H32 (it learned the curves): holds.** Median 100 % of the points between.

### Conclusion of part 4

- Task 3.7's two-spirals config did not solve its task: 2 of 10 seeds, with most points right and a
  few on the wrong side, and one seed lost. It needed four times the epochs (20,000) with the same
  method.
- Adam solves it ten times faster than plain gradient descent (2,000 against 20,000 epochs at the
  rates tried), the same lesson as Study S3: an optimiser that scales each weight's step by its own
  gradient history crosses long flat stretches faster.
- The shipped config is now one known to work on 15 of 15 seeds (5 tuning, 10 confirmation).
- Uncertain: eight candidates only; no minibatches; "solved" is about the training points and the
  points between them, not about points off the arms.
