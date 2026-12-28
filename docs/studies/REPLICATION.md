# Replication — Do the studies reach the same verdicts on another platform?

Limitation L12.7. The final validation ([REPRODUCIBILITY.md](REPRODUCIBILITY.md)) made every study
again on the Windows laptop that ran it, number for number. On another operating system, with another
build of NumPy's matrix library, the last bit of some sums differs, and evolution can turn a last bit
into another champion. This check asks whether the *conclusions* survive that.

*Status: predictions written 2026-12-29, before any of these runs.*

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

`uv run python scripts/replicate.py --run`; a few hours on 11 processors. Everything is trained from
nothing except S5a's demonstration dataset, which is copied in as an input.
