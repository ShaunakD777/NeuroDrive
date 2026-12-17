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
