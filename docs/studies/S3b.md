# Study S3b — Optimisers, continued

Limitations Phase 4 (follow-up to [Study S3](S3.md)).

S3 trained the sine network [1, 16, 1] with SGD, Momentum, RMSProp and Adam at eight learning
rates (0.001 to 3) on the tuning seeds 0–4, chose each optimiser's best rate, compared them at
those rates on the test seeds 5–14 (Adam best, then Momentum, RMSProp, SGD), and showed
overfitting on `noisy_sine`. Its Report left open that RMSProp's best rate was the smallest one
tried, that no optimiser could lower its rate or pull its weights towards zero, and that
everything was one small network on one smooth task with 16 validation points. S3b takes them one
at a time, one part per limitation; each part writes its predictions here before its runs and
never changes an earlier part. All numbers are in `docs/studies/S3b_results.json`, one key per
part, and come from `scripts/study_s3b.py`, whose runs are S3's `run_sine` (imported).

---

## Part 1 — RMSProp at smaller rates (limitation L4.1)

### Question and hypotheses

**Question.** RMSProp's best rate in S3 was 0.001, the smallest on the grid, so its true best may
lie below and S3's comparison may have been unfair to it. With 0.0001 and 0.0003 added, where is
its best, and does S3's ranking (Adam, Momentum, RMSProp, SGD) change?

**What theory says.** RMSProp divides each gradient by the root of its recent mean square, so
every weight moves by about η per step whatever the gradient's size (task 4.4). Near a minimum it
therefore keeps jumping about η back and forth instead of settling ("hovering"); a smaller η
hovers closer, so its final loss can be lower. But a smaller η also travels less: in 3,000 steps a
weight can move at most about 3,000 × η, which is 3 at η = 0.001, 0.9 at 0.0003 and 0.3 at 0.0001.
The sine network's starting weights are of order 0.5, and fitting sine needs changes of order 1,
so 0.0001 should be too slow to arrive, and 0.0003 may be the best compromise.

**Hypotheses** (written before any run of part 1):

- **H1 (reproduction).** RMSProp at S3's eight rates on the tuning seeds, and all four optimisers
  at their S3 rates on the test seeds, give S3's stored final loss, divergence epoch and first
  epoch below 0.01 exactly (to S3's 4 significant digits).
- **H2 (the best lies inside the grid).** RMSProp's best rate is 0.0003: its median final loss
  there is below that at 0.001 (S3: 0.00183), and 0.0001 is worse than 0.0003.
- **H3 (RMSProp stays third).** On the test seeds, at each optimiser's best rate, the order of the
  median final losses is still Adam, Momentum, RMSProp, SGD, and the paired bootstrap intervals
  of Adam − RMSProp and Momentum − RMSProp (log₁₀ final loss) both lie below 0.
- **H4 (RMSProp still beats SGD).** The interval of RMSProp − SGD lies below 0.

### What changed versus what was held fixed

- **Changed:** RMSProp's grid gains 0.0001 and 0.0003 (10 rates × 5 tuning seeds = 50 runs);
  RMSProp at its new best rate on the test seeds (10 runs); S3's 40 test runs again for the paired
  comparison.
- **Held fixed:** everything of S3 parts A and B: sine (128 points), [1, 16, 1] tanh with a linear
  output, Xavier, MSE, full batch, 3,000 epochs, RMSProp's ρ 0.9 and ε 10⁻⁸, the best-rate rule
  (lowest median final loss on the tuning seeds, ties to the smaller rate), the statistics (paired
  bootstrap of the difference in medians of log₁₀ final loss, 10,000 resamples, seed 2026).
- **Reproduce:** `uv run python scripts/study_s3b.py --rmsprop`.

### Results (run 2026-12-18, 90 runs, under a minute on 11 processes)

**Reproduction.** All 80 runs that S3 also made (RMSProp's eight rates on the tuning seeds, the
four optimisers at their best rates on the test seeds) gave S3's stored numbers exactly.

**RMSProp's sweep on the tuning seeds 0–4** (median [IQR] final loss after 3,000 epochs, solved of
5, median first epoch below 0.01):

| η | Final loss | Solved | First epoch below 0.01 |
|---|---|---|---|
| 0.0001 (new) | 0.0073 [0.0057, 0.0077] | 4 | 2,792 |
| 0.0003 (new) | 0.0021 [0.0020, 0.0022] | 5 | 946 |
| **0.001** | **0.0018** [0.0017, 0.0019] | 5 | 289 |
| 0.003 | 0.0026 [0.0019, 0.0029] | 5 | 133 |
| 0.01 | 0.0073 [0.0071, 0.0085] | 5 | 1,369 |

The best rate stays 0.001, now with a worse rate on both sides: it lies inside the grid. So S3's
test runs of RMSProp were already at its best rate, and S3's comparison stands as it was:

| On the test seeds 5–14 | η | Median final loss | Paired bootstrap, log₁₀ difference (95 %) |
|---|---|---|---|
| Adam | 0.01 | 0.0000090 | Adam − RMSProp −2.29 [−2.52, −1.76] |
| Momentum | 0.1 | 0.000080 | Momentum − RMSProp −1.37 [−1.78, −0.91] |
| RMSProp | 0.001 | 0.0017 | |
| SGD | 0.03 | 0.0052 | RMSProp − SGD −0.48 [−0.61, −0.42] |

![RMSProp's sweep extended to 0.0001, beside S3's sweeps](figures/s3b_part1_rmsprop.png)

### The hypotheses

- **H1 (reproduction): holds.** 80 of 80.
- **H2 (the best lies inside the grid at 0.0003): fails.** The best is inside the grid, but at
  0.001, not 0.0003: 0.0003 ends at 0.0021, a little above 0.001's 0.0018, though it is the most
  consistent rate (IQR 0.0020–0.0022). The travel argument was right about 0.0001 (it reaches 0.01
  only at a median epoch of 2,792 and solves 4 of 5) but too pessimistic about 0.0003: it arrives by
  epoch 946 and then improves slowly.
- **H3 (RMSProp stays third): holds.** Adam, Momentum, RMSProp, SGD; both intervals below 0.
- **H4 (RMSProp still beats SGD): holds.** −0.48 [−0.61, −0.42], about 3 times lower.

### Conclusion of part 1

- S3's comparison was fair to RMSProp: its best rate on a grid reaching 0.0001 is still 0.001, the
  rate S3 used. RMSProp ranks third, about 3 times below SGD, 22 times above Momentum and 190
  times above Adam (medians on the test seeds).
- Below 0.001 RMSProp gains nothing: at 0.0003 it settles more consistently but no lower within
  3,000 epochs, and 0.0001 is too slow to arrive. Its hovering near the minimum is not what keeps
  it behind Adam; Adam's averaged direction (its first moment) is.

---

## Part 2 — Learning-rate decay and weight decay (limitation L4.2)

### Question and hypotheses

**Question.** Until now every optimiser kept one learning rate for the whole run and nothing
pulled the weights towards zero. Limitation L4.2 adds two settings to every optimiser (ADR-103):
`lr_half_life` h, with which the rate halves every h steps (η_t = η₀ · 2^(−(t − 1)/h)), and
`weight_decay` λ, with which every parameter also moves by −η_t · λ · θ each step (decoupled, as
in AdamW). Do they do what they are for: does a decaying rate let runs settle where a fixed rate
hovered, and does weight decay keep S3's overfitting network's weights smaller and its overfitting
lower?

**What theory says.** *Decay.* Near a minimum a fixed rate keeps the parameters jumping about one
step from it; RMSProp and Adam, whose steps are about η per weight whatever the gradient, hover at
a distance of order η (S3: RMSProp at 0.1 ends at a median of 0.072, Adam at 1 at 0.035). Halving
the rate every h steps shrinks those jumps, so the loss should settle lower. Where the fixed rate
was already right and the run is still descending at epoch 3,000 (SGD, Momentum, RMSProp at their
best rates), a falling rate only slows it, so decay should cost. *Weight decay.* With λ the
pull −η λ θ grows with the weight, while Adam's own step is at most about η, so a weight that the
data pushes the same way every step settles near |θ| ≈ 1/λ and a weight the data pushes back and
forth (fitting noise) decays towards 0. The big network's weights grew from ‖θ‖ ≈ 8 to about 24 in
S3's set-up; weight decay should hold them smaller, and with them the sharp wiggles that fit the
noise, so the validation loss should rise less after its best epoch. Too much (λ = 1, |θ| ≲ 1)
should keep the network from fitting even the training points.

**Which runs.** *Decay*, on S3's sine set-up (seeds 5–14, S3's test seeds; nothing is chosen on
them): the conditions where a fixed rate *hovered*, by a rule fixed before any run (on S3's tuning
seeds no run diverged, the median final loss stayed above 0.01, the rate is above that optimiser's
best): RMSProp at 0.1, 0.3, 1 and 3, Adam at 1 and 3 (SGD and Momentum have none: above their best
rate they diverge); and each optimiser's best rate (SGD 0.03, Momentum 0.1, RMSProp 0.001, Adam
0.01). Each with a fixed rate and with h = 250, 500 and 1,000 (the rate ends 1/4096, 1/64 and 1/8
of its start). h = 500 is the main setting. 10 conditions × 4 × 10 seeds = 400 runs. *Hovering*
is measured as the tail range, log₁₀(max / min) of the loss over the last 100 epochs (0 = settled,
1 = the loss still moves by a factor 10). *Weight decay*, on S3's overfitting set-up (noisy_sine,
48 training and 16 validation points, [1, 64, 64, 1], Adam 0.01, 5,000 epochs, seeds 0–9): λ = 0,
0.001, 0.01, 0.1 and 1, 50 runs. ‖θ‖ is the square root of the sum of every weight and bias
squared.

**Hypotheses** (written before part 2's runs; the judging code in `judge_part2` was written with
them. Before writing them two single runs were made to check the code, not repeated as evidence:
RMSProp 0.1 on seed 5 ended at 0.20 with a fixed rate and 0.000033 with h = 500, and λ = 0 on seed 0
reproduced S3's run, ‖θ‖ 8.3 → 24.4):

- **H5 (reproduction).** The 40 fixed-rate runs at the best rates are S3's test runs, and the 10
  runs with λ = 0 are S3's big-network overfitting runs, exactly (to S3's 4 significant digits).
- **H6 (decay lowers the loss where a fixed rate hovered).** With h = 500, the median final loss
  is lower than with the fixed rate, with the paired bootstrap interval of the difference in
  log₁₀ final loss below 0, in at least 5 of the 6 hovering conditions.
- **H7 (decay settles).** With h = 500 the median tail range is smaller than with the fixed rate
  in all 6 hovering conditions.
- **H8 (a 10–100 times too large rate is rescued).** For RMSProp at 0.1 and 0.3 and Adam at 1, the
  best of the three half-lives brings the median final loss within a factor 10 of that optimiser's
  median at its best fixed rate on the same seeds (S3: RMSProp 0.0017, Adam 0.0000090).
- **H9 (a 1,000–3,000 times too large rate is not).** RMSProp at 1 and 3 still end above 0.01
  (median) at every half-life: before the rate has fallen, thousands of steps of size 1–3 per weight
  have driven the hidden units into saturation, and the remaining travel cannot undo it.
- **H10 (decay slows what was still descending).** At the best rates of SGD, Momentum and RMSProp,
  h = 500 ends with a higher median final loss than the fixed rate.
- **H11 (Adam settles further at its best rate).** At Adam's best rate (0.01), h = 1,000 ends with
  a lower median final loss than the fixed rate.
- **H12 (smaller weights).** The median final ‖θ‖ falls strictly as λ rises through 0, 0.001,
  0.01, 0.1 and 1.
- **H13 (less overfitting).** The median overfitting ratio (final / best validation loss; S3: 2.49)
  is below 1.5 at λ = 0.1, and lower at λ = 0.01 than at λ = 0.
- **H14 (better validation).** At some λ the final validation loss is lower than at λ = 0, with
  the paired bootstrap interval (log₁₀) below 0.
- **H15 (too much underfits).** At λ = 1 the median final training loss stays above the noise
  level 0.04 (the loss of the true sine curve on the noisy points).

### What changed versus what was held fixed

- **Changed:** the rate's half-life h (none, 250, 500, 1,000) on the sine runs; the weight decay λ
  (0, 0.001, 0.01, 0.1, 1) on the overfitting runs.
- **Held fixed:** everything else of S3 parts A, B and C: the tasks and their data, the networks,
  Xavier, MSE, full batch, 3,000 (sine) and 5,000 (noisy_sine) epochs, each optimiser's other
  settings, the seeds, the statistics (paired bootstrap of the difference in medians of log₁₀,
  10,000 resamples, seed 2026). The validation set stays S3's 16 points (part 3 enlarges it).
- **Reproduce:** `uv run python scripts/study_s3b.py --decay`.

### Results (run 2026-12-18, 450 runs, about 1 minute on 11 processes)

**Reproduction.** All 50 runs that S3 also made (the four best rates with a fixed rate on the test
seeds, the big network with λ = 0) gave S3's stored numbers exactly.

**Learning-rate decay on sine** (median final loss after 3,000 epochs, seeds 5–14; solved = final
loss below 0.01, of 10; the interval is the paired bootstrap of h = 500 minus the fixed rate in
log₁₀ final loss):

| Optimiser, rate | Fixed rate | h = 1,000 | h = 500 | h = 250 | h = 500 − fixed (95 %) |
|---|---|---|---|---|---|
| RMSProp 0.1 (hovering) | 0.036 (3) | 0.00069 (10) | 0.000038 (10) | **0.000015** (10) | −2.9 [−3.44, −2.28] |
| RMSProp 0.3 (hovering) | 2.09 (0) | 0.0033 (10) | 0.00037 (10) | **0.000080** (10) | −3.7 [−4.23, −3.08] |
| RMSProp 1 (hovering) | 22.7 (0) | 0.36 (0) | 0.0081 (7) | **0.00015** (10) | −3.4 [−3.72, −3.05] |
| RMSProp 3 (hovering) | 427 (0) | 6.2 (0) | 0.13 (0) | **0.052** (0) | −3.5 [−3.69, −3.34] |
| Adam 1 (hovering) | 0.027 (4) | **0.000060** (8) | 0.00023 (7) | 0.00057 (7) | −2.0 [−2.73, +0.02] |
| Adam 3 (hovering) | 0.056 (0) | 0.038 (1) | **0.036** (1) | 0.052 (1) | −0.2 [−1.26, +0.04] |
| SGD 0.03 (best) | **0.0052** (10) | 0.0078 (10) | 0.0096 (6) | 0.013 (1) | +0.27 [+0.24, +0.30] |
| Momentum 0.1 (best) | **0.000080** (9) | 0.00011 (10) | 0.00090 (10) | 0.0022 (10) | +1.0 [+0.44, +1.41] |
| RMSProp 0.001 (best) | 0.0017 (10) | **0.0017** (10) | 0.0022 (10) | 0.0047 (9) | +0.14 [+0.07, +0.23] |
| Adam 0.01 (best) | **0.0000090** (10) | 0.000015 (10) | 0.000073 (10) | 0.00090 (10) | +0.8 [+0.37, +1.21] |

The median tail range (log₁₀ of max / min loss over the last 100 epochs) fell with h = 500 in all
six hovering conditions: RMSProp 0.1 from 2.74 to 0.41, 0.3 from 2.51 to 0.40, 1 from 1.77 to
0.81, 3 from 0.74 to 0.31; Adam 1 from 0.70 to 0.0032, Adam 3 from 0.57 to 0.0003. For Adam at 1
the h = 1,000 interval does lie below 0 (−2.6 [−3.16, −0.56]), and so does h = 250's (−1.7
[−2.22, −0.03]).

![Median training loss with the rate halving every h steps, against a fixed rate](figures/s3b_part2_lr_decay.png)

**Weight decay on S3's overfitting network** (noisy_sine, [1, 64, 64, 1], Adam 0.01, 5,000
epochs, seeds 0–9; medians; ‖θ‖ was 8.2 at the start of every run; the interval is the paired
bootstrap of λ minus λ = 0 in log₁₀ final validation loss):

| λ | ‖θ‖ at the end | Final training loss | Best validation loss (epoch) | Final validation loss | Ratio final / best | Final validation − λ 0 (95 %) |
|---|---|---|---|---|---|---|
| 0 | 27.5 | 0.011 | 0.039 (520) | 0.097 | 2.49 | |
| 0.001 | 27.1 | 0.011 | 0.039 (463) | 0.099 | 2.54 | +0.01 [−0.03, +0.03] |
| 0.01 | 25.2 | 0.012 | 0.039 (466) | 0.091 | 2.63 | −0.03 [−0.09, +0.02] |
| 0.1 | 14.8 | 0.028 | 0.039 (478) | 0.059 | 1.40 | −0.21 [−0.42, −0.04] |
| 1 | 5.1 | 0.044 | 0.038 (2,760) | **0.050** | **1.21** | −0.29 [−0.49, −0.13] |

![Weight decay: validation and training loss, final weight size and overfitting ratio](figures/s3b_part2_weight_decay.png)

### The hypotheses

- **H5 (reproduction): holds.** 50 of 50.
- **H6 (decay lowers the loss where a fixed rate hovered, in at least 5 of 6): fails, 4 of 6.**
  RMSProp's four hovering rates all fell by a factor 900 to 5,700 with h = 500, with intervals far
  below 0. Adam at 1 fell from 0.027 to 0.00023 (a factor 120), but on two seeds it stayed near 0.03
  and on one it got worse (0.0018 → 0.055), so the interval just touches 0 (upper end +0.02); with h = 1,000 or 250 it lies below 0. Adam at 3
  did not improve: it ends near 0.04–0.05 whatever h.
- **H7 (decay settles): holds.** The tail range fell in all six.
- **H8 (10–100 times too large rates are rescued): holds,** and more than rescued. RMSProp at 0.1
  with h = 250 ends at 0.000015, more than 100 times *below* RMSProp's best fixed rate (0.0017) and
  near Adam's best (0.0000090). RMSProp at 0.3 ends at 0.000080 (h = 250), Adam at 1 at 0.000060
  (h = 1,000), within a factor 7 of Adam's best.
- **H9 (1,000–3,000 times too large rates are not rescued): fails** for RMSProp at 1, which with
  h = 250 ends at 0.00015 and solves 10 of 10; RMSProp at 3 stays above 0.01 at every h (0.052 at
  best), as predicted. The post hoc look below shows where the line falls.
- **H10 (decay slows what was still descending): holds.** SGD, Momentum and RMSProp at their best
  rates all end higher with h = 500, the more so the shorter h.
- **H11 (Adam settles further at its best rate): fails.** h = 1,000 ends at 0.000015 against the
  fixed rate's 0.0000090; the interval contains 0 (−0.17 to +0.62). Adam at its best rate is still
  descending at epoch 3,000 (the figure's last panel), like the other three, so decay only slows it.
- **H12 (smaller weights): holds.** 27.5, 27.1, 25.2, 14.8, 5.1.
- **H13 (less overfitting): fails as written.** At λ = 0.1 the ratio is 1.40, below 1.5 as
  predicted, but at λ = 0.01 it is 2.63, not below λ 0's 2.49: a pull of 0.01 changes the weights
  by under 10 % and the overfitting not at all.
- **H14 (better validation): holds** at λ = 0.1 and 1: the final validation loss falls from 0.097
  to 0.059 and 0.050, with intervals below 0.
- **H15 (too much underfits): holds, narrowly.** At λ = 1 the final training loss is 0.044, just
  above the noise level 0.04, against 0.011 without decay: the network can no longer fit the noise,
  and fits about the true curve.

### Post hoc: why some too-large rates are rescued and others are not

*Not planned before the runs; added after seeing H9 fail and Adam at 3 not improve.* Every run of
the six hovering conditions with a fixed rate and with h = 250, and of the four best rates with a
fixed rate, was made again (160 runs, every final loss equal to part 2's), counting at epochs 100,
500 and 3,000 the *pinned* hidden units: those with |tanh(w·x + b)| > 0.99 at every training input,
so stuck at +1 or −1 with a slope 1 − tanh² below 0.02 everywhere, which almost no gradient
reaches. (A first version counted *flat* units, whose output changes by less than 0.1 over the
inputs; it also counted units switched off by small weights, which can come back, and was
replaced before any conclusion was drawn.) Medians over seeds 5–14, of 16 hidden units
(`uv run python scripts/study_s3b.py --decay-posthoc`):

| Condition | Pinned at epoch 100 | 500 | 3,000 | Final loss |
|---|---|---|---|---|
| The four best rates, fixed | 0 | 0 | 0 | 0.0000090–0.0052 |
| RMSProp 0.1 and 0.3, fixed / h = 250 | 0 | 0 | 0–1 / 0 | 0.036, 2.09 / 0.000015, 0.000080 |
| Adam 1, fixed / h = 250 | 2 / 2.5 | 2 / 2 | 5.5 / 2 | 0.027 / 0.00057 |
| RMSProp 1, fixed / h = 250 | 8 / 7 | 7 / 2.5 | 5 / 2.5 | 22.7 / 0.00015 |
| Adam 3, fixed / h = 250 | 7.5 / 7 | 7.5 / 7 | 7.5 / 6.5 | 0.056 / 0.052 |
| RMSProp 3, fixed / h = 250 | 12 / 10 | 12.5 / 10.5 | 14 / 9.5 | 427 / 0.052 |

At the rates of 1 and 3 the first hundred steps pin about half of the hidden units or more (their
biases reach 20–40). With the rate decaying, RMSProp at 1 frees most of them again by epoch 500
(7 → 2.5) and solves every seed; at 3, RMSProp and Adam keep 7 to 10 pinned to the end and fail.
Over all 160 runs, 30 of the 76 that ended above 0.01 had 8 or more pinned units, against 1 of the
84 that ended below it. So decay rescues a too-large rate when the early steps have not pinned too
many units, and cannot revive units once they stay pinned; the other failures (RMSProp at 0.1 and
0.3 with a fixed rate) are hovering, not pinning. Why RMSProp at 1 frees its units and Adam at 3
does not was not examined; a likely reason is that RMSProp divides each step by the root mean square
of recent gradients alone, so even a pinned unit's tiny gradients make steps of about η, while
Adam's first moment averages them towards zero.

### Conclusion of part 2

- **Both settings do what they are for.** With the rate halving every 250–1,000 steps, RMSProp
  and Adam stop hovering (the tail range falls in every hovering condition) and, at the best h,
  end 400 to over 10,000 times lower, except Adam at 3; RMSProp started at 0.1 and decayed ends 100 times below RMSProp's best fixed rate,
  near Adam's best. Weight decay shrinks the weights in order of λ and, at λ = 0.1 and 1, lowers
  the final validation loss by a factor 1.6 to 1.9 and the overfitting ratio from 2.5 to 1.2–1.4.
- **Neither is free.** Where the fixed rate was already the best and the run was still descending
  at epoch 3,000 (all four optimisers here), decay only slows it, and the shorter h the more (SGD
  0.0052 → 0.013 with h = 250). Weight decay does not find a better fit (the best validation loss
  is 0.038–0.039 at every λ); it stops the fit from getting worse later, and at λ = 1 it keeps the
  network from fitting even its training points below the noise level.
- **Decay cannot repair everything a too-large rate breaks.** Steps of size 3 pin most hidden
  units in the first hundred epochs; a decaying rate does not free them (post hoc).
- So decay is a tool for runs whose rate is too large for the end of training, not a free
  improvement of a well-chosen one; and λ must be large enough to change the weights noticeably
  (here 0.1 and above with Adam at 0.01) before it changes overfitting. Both are now available to
  every learner for L6.4 and L9.3; their best values there must be found there.

---

## Part 3 — A second task, and a larger validation set (limitation L4.3)

### Question and hypotheses

**Question.** S3 compared the four optimisers on one small network on one smooth task, and
measured overfitting with 16 validation points. Does its ranking (Adam, Momentum, RMSProp, SGD)
and its picture of which rates are usable hold on a harder task with a deeper network, and do its
overfitting measures hold when the validation set is 12 times larger?

**What theory says.** Two spirals ([2, 16, 16, 1], tanh hidden, sigmoid output, MSE, 200 points)
needs two hidden layers to bend a boundary around interleaved arms; its loss surface has long flat
stretches (S2d part 4: plain gradient descent needs 10,000 epochs). Optimisers that adapt each
weight's step (RMSProp, Adam) should cross flat stretches faster than SGD, and Adam's averaged
direction should keep its lead. With a sigmoid output the loss cannot exceed 1, so very large rates
should stall rather than diverge, but the range of rates that reaches 0.01 should be narrower than
on sine. *Validation.* With 16 points the measured validation loss has a standard error of about
35 % of its value (each point's squared error, noise variance σ² = 0.04, has a standard deviation
of about √2 · σ² = 0.057; divided by √16 that is 0.014 against a mean near 0.04); with 192 points it
is about 10 %. So S3's overfitting ratio and best epoch should move, but its conclusion, that the
big network overfits and the small one does not, should stay.

**Which runs.** *Two spirals*: S3 parts A and B: each optimiser at ten rates (S3's eight, 0.001 to
3, plus 0.0001 and 0.0003, as part 1 taught) on seeds 0–4 for 2,000 epochs (the shipped length,
ADR-102), full batch, each optimiser's best rate by S3's rule (lowest median final loss, ties to
the smaller rate) on seeds 5–14, paired bootstrap comparisons. Also recorded: *solved* (S2d part 4:
every point on the right side of 0.5 and MSE below 0.01) and the accuracy on S2d's 198 points
between the training points. 200 + 40 runs. *Validation*: S3's overfitting runs (noisy_sine, big
[1, 64, 64, 1] and small [1, 4, 1], Adam 0.01, 5,000 epochs, seeds 0–9) again, unchanged, measured
at every epoch also on 192 fresh points of the same distribution from a generator training never
uses (`child_rng(make_rng(seed), "s3b_validation")`). 20 runs.

**Hypotheses** (written before part 3's runs. Prior knowledge used: S2d part 4's stored two-spirals
numbers at 2,000 epochs, e.g. Adam's median losses 0.00047 (0.003), 0.000077 (0.01), 0.000022
(0.03) and SGD at 2: 0.014, 1 of 5 solved. Before writing them two smoke runs were made on seed 0,
a tuning seed, to check the code, and are disclosed: Adam 0.003 ended at 0.00028, solved; SGD 3 at
0.0024, solved):

- **H16 (reproduction).** Every S2d part 4 two-spirals setting on S3b's grid (Adam 0.003, 0.01,
  0.03 and SGD 1 on seeds 0–4; Adam 0.003 on seeds 5–14) gives S2d's stored solved count and median
  loss at epoch 2,000 exactly.
- **H17 (S3's ranking holds).** On the test seeds, at each optimiser's best rate, the median final
  losses are in S3's order: Adam, Momentum, RMSProp, SGD.
- **H18 (Adam beats every other).** Adam is first, and the paired intervals of Adam minus each
  other optimiser (log₁₀ final loss) all lie below 0.
- **H19 (SGD solves fewer).** At its best rate SGD solves fewer of the 10 test seeds than Adam at
  its best.
- **H20 (grid edges).** Momentum's, RMSProp's and Adam's best rates lie strictly inside the grid;
  SGD's is at its top, 3 (S2d: SGD improves up to 2; the smoke run at 3 solved), so SGD's
  comparison is limited by the grid.
- **H21 (fewer usable rates).** Each optimiser has fewer usable rates (median final loss below
  0.01 on the tuning seeds) on spirals than on sine (S3: SGD 3, Momentum 5, RMSProp 4, Adam 6).
- **H22 (S3's rule picks a larger rate than the shipped one).** Adam's best rate by S3's rule is
  0.03, not the shipped 0.003 (which S2d chose by a different rule: the fewest epochs that solve
  every tuning seed).
- **H23 (reproduction).** With the extra points measured, every one of the 20 runs gives S3's
  stored best validation epoch, best and final validation loss, final training loss and ratio.
- **H24 (the big network still overfits).** On the 192 points its ratio (final / best validation
  loss) is at least 1.5 in at least 8 of 10 seeds (S3 on 16 points: 8), with a median of at least 2.
- **H25 (the small one does not).** On the 192 points its ratio is at most 1.2 in at least 6 of 10
  seeds (S3: 6).
- **H26 (16 points are noisy).** For the big network the median over seeds of |final validation
  loss on 16 points / on 192 points − 1| is above 0.2, and in at least 3 of 10 seeds the best epoch
  found on 16 points differs from that found on 192 by more than a factor 1.5.
- **H27 (big worse than small).** On the 192 points the big network's final validation loss is
  above the small one's: the paired interval of big minus small (log₁₀) lies above 0.

### What changed versus what was held fixed

- **Changed:** the task and network (two spirals [2, 16, 16, 1], 2,000 epochs, ten rates); the
  validation measurement (192 more points).
- **Held fixed:** S3's optimisers and their settings, full batch, Xavier, MSE, the best-rate rule,
  the seeds, the statistics; S3's overfitting runs themselves (the extra points do not change the
  training).
- **Reproduce:** `uv run python scripts/study_s3b.py --spirals --validation`.

### Results (run 2026-12-18, 260 runs, under a minute on 11 processes)

**Reproduction.** All five S2d part 4 settings on the grid gave S2d's stored solved counts and
median losses at epoch 2,000, and all 20 overfitting runs gave S3's stored numbers exactly.

**Two spirals, the sweep on seeds 0–4** (median final loss after 2,000 epochs; tasks solved of 5 in
brackets where any; no run diverged: with a sigmoid output a too-large rate stalls at a loss of
0.5, every point given the same certain answer):

| η | SGD | Momentum | RMSProp | Adam |
|---|---|---|---|---|
| 0.0001 | 0.249 | 0.243 | 0.229 | 0.232 |
| 0.0003 | 0.247 | 0.237 | 0.190 | 0.190 |
| 0.001 | 0.243 | 0.235 | 0.125 | 0.0097 (1) |
| 0.003 | 0.237 | 0.234 | 0.083 | 0.00047 (5) |
| 0.01 | 0.235 | 0.234 | 0.00029 (5) | 0.000077 (5) |
| 0.03 | 0.234 | 0.223 | 0.234 (1) | 0.000022 (4) |
| 0.1 | 0.234 | 0.134 | **0.0000000001** (5) | **0.0000060** (5) |
| 0.3 | 0.223 | 0.0014 (4) | 0.015 (1) | 0.0000080 (3) |
| 1 | 0.082 | 0.00013 (5) | 0.5 | 0.5 |
| 3 | **0.017** (2) | **0.000025** (5) | 0.5 | 0.5 |

The "usable" rates (median below 0.01) are SGD none (sine: 3 rates), Momentum 0.3–3 (sine 5),
RMSProp 0.01 and 0.1 but not 0.03 between them (sine 4), Adam 0.001–0.3 (sine 6, the same count).

**At each optimiser's best rate on the test seeds 5–14** (paired bootstrap of the difference in
medians of log₁₀ final loss between neighbours in the ranking):

| Optimiser | η | Median final loss | Solved of 10 | Median first epoch below 0.01 | Neighbour difference (95 %) |
|---|---|---|---|---|---|
| RMSProp | 0.1 | 0.00000000011 | 10 | 167 | RMSProp − Adam −4.66 [−4.92, −4.58] |
| Adam | 0.1 | 0.0000049 | 10 | 103 | Adam − Momentum −0.70 [−0.80, −0.51] |
| Momentum | 3 | 0.000025 | 10 | 228 | Momentum − SGD −2.21 [−3.13, −1.84] |
| SGD | 3 | 0.0040 | 5 | 1,730 | |

All four classify every one of S2d's 198 points between the training points right (median between
accuracy 1.0 for each).

![S3's optimiser sweep on two spirals beside S3's sine sweep, and the best rates' training curves](figures/s3b_part3_spirals.png)

**S3's overfitting runs on 192 fresh validation points** (medians over seeds 0–9 [IQR]; the true
sine curve scores 0.043 on these points):

| Measure | Big [1, 64, 64, 1], 16 points (S3) | Big, 192 points | Small [1, 4, 1], 16 points (S3) | Small, 192 points |
|---|---|---|---|---|
| Best validation epoch | 520 [206, 969] | 383 [235, 502] | 1,184 [519, 2,590] | 2,098 [1,399, 4,299] |
| Best validation loss | 0.039 | 0.046 | 0.044 | 0.048 |
| Final validation loss | 0.097 | 0.103 | 0.061 | 0.056 |
| Ratio final / best | 2.49 [1.99, 2.99] | 2.08 [1.84, 2.79] | 1.12 [1.05, 1.34] | 1.09 [1.01, 1.15] |
| Ratio ≥ 1.5 / ≤ 1.2 (of 10) | 8 / 0 | 10 / 0 | 2 / 6 | 0 / 8 |

For the big network the final validation loss on 16 points is off the 192-point value by a median
of 23 % (IQR 13–42 %); in seeds 5 and 6 the 16 points put the best epoch at 3,488 and 2,632, the 192
at 510 and 304, so 16 points had made two clearly overfitting runs look nearly harmless (ratios 1.25
and 1.48 on 16 points, 1.56 and 4.04 on 192). Stopping at the epoch the 16 points call best gives a
192-point loss of 0.054, against 0.046 at the true best. Big minus small final validation loss
(log₁₀): +0.27 [+0.19, +0.38] on 192 points, +0.20 [+0.05, +0.37] on S3's 16.

![S3's overfitting runs: training, S3's 16 validation points and 192 fresh ones](figures/s3b_part3_validation.png)

### The hypotheses

- **H16 (reproduction): holds.** 5 of 5 S2d settings.
- **H17 (S3's ranking holds): fails.** RMSProp, Adam, Momentum, SGD: RMSProp moves from third to
  first, Momentum from second to third.
- **H18 (Adam beats every other): fails.** Adam beats Momentum and SGD, but RMSProp's median final
  loss is 46,000 times lower than Adam's. The post hoc look below shows what that number measures.
- **H19 (SGD solves fewer): holds.** 5 of 10 against Adam's 10 (Momentum and RMSProp also 10).
- **H20 (grid edges): fails.** Adam's and RMSProp's best (0.1) lie inside the grid and SGD's is at
  its top as predicted, but so is Momentum's (3). The post hoc extension below settles both.
- **H21 (fewer usable rates): fails, 3 of 4.** SGD (0 against 3), Momentum (3 against 5) and RMSProp
  (2 against 4) have fewer; Adam has the same six (0.001–0.3) on both tasks.
- **H22 (S3's rule picks 0.03): fails.** It picks 0.1 (median 0.0000060, 5 of 5 solved), larger
  still; 0.03 left one seed unsolved.
- **H23 (reproduction): holds.** 20 of 20.
- **H24 (the big network still overfits): holds.** Ratio ≥ 1.5 in 10 of 10 seeds (16 points: 8),
  median 2.08.
- **H25 (the small one does not): holds.** Ratio ≤ 1.2 in 8 of 10 (16 points: 6), median 1.09.
- **H26 (16 points are noisy): holds.** A median gap of 23 %; the best epoch off by more than a
  factor 1.5 in 3 of 10 seeds.
- **H27 (big worse than small): holds.** +0.27 [+0.19, +0.38].

### Post hoc: larger rates for SGD and Momentum, and what RMSProp's tiny loss measures

*Not planned before the runs; added after seeing SGD's and Momentum's best at the grid's top and
RMSProp's loss of 10⁻¹⁰* (`uv run python scripts/study_s3b.py --spirals-posthoc`, 30 + 40 runs).

*Larger rates.* SGD and Momentum at 10, 30 and 100 on the tuning seeds: SGD at 10 ends at a median of 0.235
(stuck), the others at a median of 0.5 (outputs pinned). So 3 is the best rate of both inside a grid that
now reaches 100, and the ranking above stands.

*Output confidence.* The best-rate runs on the test seeds were made again, measuring the output
neuron's sum z before the sigmoid (|z| = 5 gives 0.993 or 0.007, a squared error of about 0.00005
for a right point; |z| = 12 gives 0.999994, a squared error of about 10⁻¹¹) and the smallest margin
(z signed so that positive is right):

| Optimiser, η | Median final loss | Median \|z\| | Median smallest margin | Largest output weight |
|---|---|---|---|---|
| RMSProp 0.1 | 0.00000000011 | 12.4 | 10.2 | 11.0 |
| Adam 0.1 | 0.0000049 | 6.7 | 4.6 | 5.9 |
| Momentum 3 | 0.000025 | 6.2 | 3.6 | 7.5 |
| SGD 3 | 0.0040 | 3.9 | 0.03 | 5.2 |

Once every point is right, the MSE of a sigmoid output only measures how sure the network is:
RMSProp's sums are about twice Adam's, which is enough for a loss 46,000 times lower, while both
classify all 200 training points and all 198 points between them right. RMSProp keeps pushing
because it divides each step by the root of its recent squared gradients: as the sigmoid saturates
and the gradients shrink, its steps do not. So on this task "lowest final loss" ranks confidence,
not whether the task was learned; by points right the top three tie (10 of 10, every between point
right) and only SGD falls short (5 of 10, its smallest margin 0.03, a coin's edge). By speed (the
first epoch below 0.01) the order is Adam (103), RMSProp (167), Momentum (228), SGD (1,730).

### Conclusion of part 3

- **S3's ranking does not carry over to two spirals as measured by S3** (final loss): RMSProp comes
  first, Momentum third. But the measure misleads here: once solved, a sigmoid output's MSE ranks
  confidence. What does carry over: SGD is clearly last (it solves half the seeds in 2,000 epochs and
  only at the grid's top rate), Adam reaches 0.01 fastest and works over the widest range of rates
  (0.001–0.3, six rates, as on sine), and RMSProp's usable rates are narrow and patchy (0.01 and 0.1
  work, 0.03 between them does not).
- **The best rates move with the task.** Momentum's and SGD's best rise from 0.1 and 0.03 on sine
  to 3 on spirals; Adam's and RMSProp's from 0.01 and 0.001 to 0.1. A rate tuned on one task is not
  a default for another.
- **S3's overfitting conclusion survives a 12 times larger validation set** and becomes clearer:
  the big network overfits in 10 of 10 seeds (not 8), the small one stays within 1.2 in 8 of 10.
  But 16 points were noisy: their final validation loss was off by about a quarter, and in two
  seeds they hid strong overfitting behind a late, accidental best epoch. Early stopping on 16
  points would have stopped at the wrong epoch.
- For later studies: compare optimisers on what the task needs (solved, accuracy on held-out
  points, time to a target), not on a final loss that keeps falling after the task is done; and
  judge overfitting on more than a handful of validation points.
