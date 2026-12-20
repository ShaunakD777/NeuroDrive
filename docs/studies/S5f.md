# Study S5f — When should a clone stop, and does DAgger beat cloning at equal training?

A study in parts, one per limitation of limitations Phase 6, as S1c was (ADR-100).

- **Part 1 (limitation L6.2):** is "two epochs after the first lap" a good place to stop?
- **Part 2 (limitation L6.3):** DAgger against cloning at equal training. Not started.

## Part 1 — Is "two epochs after the first lap" a good place to stop?

*Status: predictions written 2026-12-20 and committed with `scripts/study_s5f.py` **before any S5f
run**. No results yet.*

### Question and predictions

**Question.** An imitation network (a *clone*) copies recorded drives of an expert. Its loss keeps
falling for hundreds of epochs, but its driving gets worse long before that, so someone must decide
which epoch's network to keep. Study [S7](S7.md) kept the one at the **first lap**: the first epoch
whose network finishes all 10 starts on the training loop. Looking back, the networks two or so
epochs later drove better on other tracks. That was seen after the results were known, so it was an
idea, not evidence. Here the idea becomes a rule, fixed in advance, and is tested on new runs.

**Symbols.** An *epoch* is one pass over the training frames. For the network after epoch u:
- **T(u)**: the share of the Driving Exam's 10 starts on `train_loop_01` that it finishes;
- **V(u)**: its average progress in 40 drives on the 8 validation roads, 0 to 1 (ADR-109);
- **F**: the first lap, the smallest u with T(u) = 1.

**The four rules.** Each one chooses one network per run:

| Rule | Chooses | What it drives to choose |
|---|---|---|
| first lap | F | the training loop, until F |
| **first lap + 2** (under test) | F + 2, or 100 if that is past the end | the training loop, until F |
| last epoch | 100 | nothing |
| validation | the highest V(u), the earliest of equals | the 8 validation roads, all 101 checkpoints |

A run that never laps has no F. Both first-lap rules then take the protocol's training pick (the
highest T, then median progress, then the earliest), so their gain is 0.

**The runs.** 20 runs of the shipped `configs/imitation.yaml` (network [7, 16, 16, 2], Adam, learning
rate 0.003, batches of 256), 100 epochs, examined after every epoch, **seeds 30–49**. No earlier run
of the project used these seeds. The dataset is the one of S7, S10 and S11,
`20261104-084617-expert-default`: 39,338 frames of the scripted expert on one road.

**The test.** The four chosen networks of each run drive the **40 test roads** (the exam's 10 starts,
2 laps). **Q** is S11's score, the average share of the distance covered: a road and its mirror image
averaged first, then the 10 pairs of the gentle and of the tight band, then the two bands. For seed
k the gain is **Δ_k = Q(first lap + 2) − Q(other rule)**. The two networks come from the same run, so
the luck of its starting weights cancels.

**Clear** (S11's rule): two bootstrap 95 % intervals exclude 0 on the same side (10,000 resamples,
seed 2026), one resampling the seeds, the other seeds and roads together.

*Worked example (the rules).* T = 0, 0.6, 1, 1, 1, 1 and V = 0.02, 0.50, 0.70, 0.75, 0.82, 0.90 at
epochs 0 to 5. F = 2, so the first-lap rule takes epoch 2, the tested rule 4, the validation rule 5.

*Worked example (the gain).* Three seeds score 0.60, 0.70, 0.65 at the first lap and 0.75, 0.72, 0.80
two epochs later: gains 0.15, 0.02 and 0.15, median 0.15.

**Measured before the predictions were committed**, on S10's runs of seeds 20–29 (already seen,
validation roads only; some epochs were not saved there, so "two epochs later" is F + 2 or the next
saved epoch): median V 0.71 at the first lap (median epoch 2), 0.82 two epochs later, 0.47 at epoch
100 and 0.90 at the run's best epoch. The test roads themselves are not new: earlier studies drove
them with other networks, and those results shaped which questions this phase asks. No network was
ever trained or chosen on them.

**Predictions** (proposed in the limitations Phase 6 Brief, 2026-12-20):

- **W1:** the tested rule is **clearly better** than the first lap.
- **W2:** it is **clearly better** than the last epoch.
- **W3:** it is **not clearly different** from the validation rule.

W3 was doubted when it was written down: on the seen seeds the tested rule fell a median 0.09 of V
short of the run's best. That comparison favours the validation rule, which takes the highest V by
definition; Q on the test roads decides. If W3 holds, it says only that no difference was shown, not
that the rules are equal.

**Reported without a verdict:** every gain on gentle and tight roads and on the 23 real circuits; V
at F + k for k = 0 to 20 (was 2 a good number?); the validation rule against the first lap; how many
epochs and how many car-steps of driving each rule needs to choose.

**The failure to inspect** (rule fixed before the runs): the seed whose tested network lost the most
Q on the test roads against its first-lap network (ties: the lowest seed); if none lost, the seed
whose tested network has the lowest Q. Both networks are replayed on the test road where the later
one lost the most against the earlier (if it lost on none: where it got least far), from the later
one's worst start there, with the expert's answers to the same moments.

### Setup

To be filled in after the runs.
