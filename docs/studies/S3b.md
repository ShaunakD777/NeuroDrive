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
