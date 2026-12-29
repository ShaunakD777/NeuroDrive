# Replication — Do the studies reach the same verdicts on another platform?

Limitation L12.7. The final validation ([REPRODUCIBILITY.md](REPRODUCIBILITY.md)) made every study
again on the Windows laptop that ran it, number for number. On another operating system, with another
build of NumPy's matrix library, the last bit of some sums differs, and evolution can turn a last bit
into another champion. This check asks whether the *conclusions* survive that.

*Status: predictions written and committed (`438e911`) 2026-12-29, before any of these runs; results the same day.*

## Question and predictions

**Question.** Trained and analysed again from the same configs and seeds under Linux, do five studies
reach the same verdicts?

**The sample** (decision D8 of the Phase 12 Brief): S2b and S3 (toy networks), S4 (random search), S5a
(imitation) and S8a (the GA and ES), each whole, in CI's image `python3.12-bookworm-slim` under Docker,
on the same laptop. So the operating system, the compiler and the matrix library change; the processor
does not.

**A verdict** is what the study concluded by its own rule: supported or not and, where two arms are
compared, on which side a clear difference lies. S4, S5a and S8a store theirs. S2b's and S3's were
written by hand, so `scripts/replicate.py` restates them as rules, and a test checks that those rules
give the written verdicts on the stored results.

*Worked example.* S8a's G1 says ES's median held-out progress is above the GA's: +0.107, interval
[+0.034, +0.562], supported. If Linux gave +0.09 [+0.01, +0.40], the numbers differ and the verdict is
the same. If it gave +0.05 [−0.02, +0.30], the verdict moved.

**Predictions:**

- **P1:** every hypothesis verdict of S2b, S3, S4 and S5a is the same.
- **P2:** S8a's verdicts are the same, while at least half of its 10 GA runs differ in some number.
- **P3:** inside the container nothing differs from itself: S2b and S3 computed twice give the same
  results, and the lowest seed of every trained arm, trained again for its first quarter, equals its
  first run.

**Descriptive:** S4's comparison verdicts beside its hypotheses; for every trained run, whether it
differs from its Windows twin and from which unit on.

## Setup

`uv run python scripts/replicate.py --run`; 1 h 4 min with 11 processes. Everything is trained from
nothing except S5a's demonstration dataset, which is copied in as an input.
Linux 6.18 (WSL2), glibc 2.36, NumPy 2.5.3, the versions of `uv.lock`. Array files are compared by
what they hold, because Linux packs the same numbers into other bytes.

## Results

**All 52 verdicts are the same. P1, P2 and P3 hold.** Full record:
[REPLICATION_results.json](REPLICATION_results.json).

| Study | Verdicts, all the same | Largest change in the numbers |
|---|---|---|
| S2b, toy networks | 9 | the best learning rate of 4 of 24 conditions, all four without an activation function |
| S3, optimisers | 8 | SGD's usable rates are 0.01 and 0.03, no longer also 0.1 (2 seeds solve sine there, before 3) |
| S4, random search | 19 | none in the results |
| S5a, imitation | 4 | one quartile of a correlation, in its fifth digit |
| S8a, the GA and ES | 12 | rule minus last checkpoint for ES, median +0.041 instead of +0.100; both intervals include 0 |

S8a's main result barely moves: ES is above the GA in held-out progress by +0.107 [+0.033, +0.562],
on Windows [+0.034, +0.562].

**Run by run**, 45 trained runs beside their Windows twins:

| Method | Runs with some number different | Runs with a saved network different |
|---|---|---|
| Random search | 5 of 5 | 0 |
| Imitation | 10 of 10 | 10, from the first epoch, by about 3 in 10¹⁶ |
| GA | 10 of 10 | **0** |
| ES (η 0.05) | 10 of 10 | 3, from generations 35, 37 and 50 |
| ES (η 0.02) | 10 of 10 | 0 |

**Inside the container** nothing differs from itself: S2b and S3 computed twice agree, and all five
quarter runs equal their first run.

## Interpretation

- **Evolution was the sturdiest here, not the most fragile.** The limitation expected a GA to blow up a
  last-bit difference. Fitness values did differ in the last bits, from the first generations on. But the
  GA only asks *who beat whom*, and ES only uses ranks. A tiny change that leaves the order alone changes
  nothing. Every saved champion of the ten GA runs is the same network, to the last bit.
- **When an order does flip, runs part at once.** This probably happened in the three ES runs: they
  matched for 34 generations or more and then differed for good. We did not trace the flips themselves.
- **Gradient learning differs from the first step.** It uses the exact numbers, so all ten clones
  differ immediately. At sensible learning rates the differences stay tiny. S3's edge, SGD at 0.1, is
  where training is barely stable, and there they grow enough to change which seeds succeed.

*Worked example.* Three cars score 1.20, 1.10 and 0.90. Add 0.0000000000000002 to the second: the order
is still 1, 2, 3, so the same parents are chosen and the same children are born. A gradient step of
−0.1 times 1.10 against −0.1 times 1.1000000000000002 gives two different weights straight away.

## Limitations

- The processor is the same. Another chip can choose other instructions, which this did not test.
- Five studies of about 40, on the training loop and toy tasks. No reinforcement learning was sampled.
- S2b's and S3's verdicts were written by hand; rules restate them, and a test ties the rules to the text.
- P2's second half was easy to satisfy: one digit in one logged number counts as a difference.

## What this teaches about AI

Asking for the same numbers elsewhere is too strict, and asking for the same conclusions is the useful
test. Conclusions drawn from many seeds survived. What moved were edges: which rate is just best, and
which seed just succeeds. Those are the statements to make carefully in any study.
