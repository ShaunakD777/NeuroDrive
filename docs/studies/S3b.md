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
