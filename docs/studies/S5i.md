# Study S5i — Is the person's line or the person's labels the problem?

A study in parts, one per limitation of limitations Phase 6, as S1c was (ADR-100).

- **Part 1 (limitation L6.7):** the expert relabels the person's own drives.
- **Part 2 (limitation L6.6):** another person, or a smoother session. Not started: it needs a person to drive.

## Part 1 — The expert relabels the person's own drives

*Status: predictions written 2026-12-21, before any run of this part.*

### Question and predictions

**Question.** In Study [S5c](S5c.md), networks that copied a person's 22 keyboard drives never lapped the training
loop in any of ten seeds, while networks that copied the scripted expert from the same starts drove far better.
Two things differed between those lessons: **whose states** they show (the person's line or the expert's) and
**whose answers** they give (the keyboard's full lock or the expert's fine steering). Which one was the problem?

**The middle lesson.** The expert is asked what it would do in every one of the person's states. The states stay,
only the answers change:

| Lesson | States | Answers | Runs |
|---|---|---|---|
| `human` | the person's | the person's | S5c's, stored |
| `relabelled` | the person's | the expert's | 10 new ones |
| `e_match` | the expert's, from the same 22 starts | the expert's | S5c's, stored |

All three hold 33,812 frames. A new run is S5c's human run of the same seed with only the dataset changed:
network [7, 16, 16, 2], Adam 0.003, 300 epochs, examined every third, seeds 0–9. It starts from the same network
and holds back the same drives.

**Relabelling** (`nd demo-relabel`, ADR-121) puts a car at each recorded position, heading and speed, checks
that its seven sensor readings equal the recorded ones, and stores the expert's steering and throttle there as the
new label. It is one round of DAgger with a person at the wheel.

*Worked example.* The person takes a bend at 18.7 m/s with the accelerator down: label throttle +1. The expert plans
12.7 m/s there. Its answer is 0.5 × (12.7 − 18.7) = −3, limited to **−1**: full braking.

**Choosing and testing.** The validation rule (ADR-109) picks one epoch per run; S5c's runs are older than
that rule, so their stored networks get their validation drives now. Q is the average share of two laps covered on
the 40 test roads. "Clear" is S11's: two bootstrap 95 % intervals on the same side of 0. A run **laps** if any examined
epoch finishes all 10 starts of the training loop, as in S5c's T2.

**Predictions** (from the limitations Phase 6 Brief, 2026-12-20):
- **R1:** clones of the relabelled drives lap the training loop in at least 5 of 10 seeds (human: 0 of 10).
- **R2:** their Q is clearly above the human clones'.

**Reported without a verdict:** the same comparison with `e_match`, Q on gentle and tight roads and on the 23
circuits, and how far the two sets of answers differ.

**Known before the predictions were committed:** S5c's results on the old exam. Nobody has seen Q or V of its
clones. The person, the sitting and the keyboard are the same single ones as in S5c.

**The failure to inspect** (rule fixed before the runs): the relabelled clone with the lowest Q (ties: the
lowest seed), on the test road where it got least far, from its worst start there, beside the human clone of its
seed.
