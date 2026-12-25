# Study S5f — When should a clone stop, and does DAgger beat cloning at equal training?

A study in parts, one per limitation of limitations Phase 6, as S1c was (ADR-100).

- **Part 1 (limitation L6.2):** is "two epochs after the first lap" a good place to stop?
- **Part 2 (limitation L6.3):** does DAgger beat cloning at equal training?

## Part 1 — Is "two epochs after the first lap" a good place to stop?

*Status: done 2026-12-20. The predictions below are unchanged since their commit; the answer, the
setup, the results, the failure analysis and the conclusion were added after the runs. Every number
comes from [`S5f_results.json`](S5f_results.json), key `part1`, unless the text says otherwise.
Numbers marked *(descriptive)* were planned without a prediction; *(post hoc)* ones were looked at
after the results were known.*

### The answer in short

- **Waiting two epochs helps.** The network two epochs after the first lap drives the test roads
  clearly further than the first-lap network: median gain +0.075, better in 17 of 20 seeds (W1
  holds).
- **Training on to the end is far worse.** The tested rule beats the network of epoch 100 in all 20
  seeds, median gain +0.318 (W2 holds).
- **It is no substitute for validation roads.** The validation rule's networks are clearly better
  still: the tested rule falls a median 0.130 short of them (W3 does not hold).
- **Two was too early** *(descriptive)*. The validation rule's networks come a median 8 epochs after
  the first lap, not 2.
- **The gain over the first lap is mostly on tight roads.** On gentle roads the median seed already
  scores 1.00 at its first lap.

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

- **Script:** `scripts/study_s5f.py`, committed with the predictions (`cc108fb`) before the first run.
- **Runs:** 20, all completed, 13:38 to 14:03 on 2026-12-20 with 11 processes. One run trains for 20 to
  27 s; most of the time went into its 101 exams.
- **Drives:** 2,020 checkpoints on the validation roads (33 min), then 78 different chosen networks on
  the circuits and on the test roads (22 min). The whole study took 80 minutes.
- **Checks before any new number was read:** on S10's ten stored runs this script's first-lap and
  validation picks and their Q equal S11b's 20 stored values exactly. All 20 configs are the shipped
  one except for seed, tag and dataset name, and all runs read the same frames. Before the runs, seed
  20 trained again for 3 epochs gave S10's losses and checkpoints exactly (a separate check, not in
  the results file).
- **One change after the runs:** the failure record also stores both cars at five places on the road
  (`moments`). Everything else in the results file stayed the same.

### Results

All 20 runs lap. The first lap comes at epoch 1 to 7, median 2.5. Medians over the 20 seeds, with the
quartiles for Q:

| Rule | Epoch | V | **Q, 40 test roads** | Q gentle | Q tight | Q, 23 circuits | Car-steps driven to choose |
|---|---|---|---|---|---|---|---|
| first lap | 2.5 | 0.619 | **0.614** (0.597 to 0.649) | 1.000 | 0.229 | 0.268 | 28,584 |
| **first lap + 2** | 4.5 | 0.786 | **0.698** (0.661 to 0.725) | 1.000 | 0.396 | 0.353 | 28,584 |
| validation | 10 | 0.901 | **0.817** (0.752 to 0.880) | 1.000 | 0.634 | 0.448 | 5,714,480 |
| last epoch | 100 | 0.391 | **0.365** (0.160 to 0.525) | 0.608 | 0.125 | 0.132 | 0 |

![Test scores of the four rules](figures/S5f_rules.png)

**The gains of "first lap + 2"** (median over seeds of Q(first lap + 2) − Q(other rule)):

| Against | Median gain | Interval, seeds | Interval, seeds and roads | Better / worse / same network | Verdict |
|---|---|---|---|---|---|
| first lap | **+0.075** | +0.029 to +0.123 | +0.017 to +0.155 | 17 / 3 / 0 | **W1 holds** |
| last epoch | **+0.318** | +0.181 to +0.507 | +0.175 to +0.510 | 20 / 0 / 0 | **W2 holds** |
| validation | **−0.130** | −0.183 to −0.072 | −0.196 to −0.048 | 2 / 16 / 2 | **W3 does not hold** |

**By kind of road** *(descriptive)*. Against the first lap the gain is 0.000 on gentle roads and +0.113
on tight ones (clear). Against the validation rule it is 0.000 and −0.259 (clear). On the real
circuits it is +0.107 against the first lap, +0.225 against the last epoch and −0.096 against the
validation rule; all three seed intervals exclude 0.

**The whole gain that was available** *(descriptive)*. The validation rule beats the first lap by a
median +0.182 (clear). Two extra epochs bring +0.075, less than half of that.

**Was 2 a good number?** *(descriptive)* V in the epochs after the first lap:

| Epochs after the first lap | 0 | 1 | 2 | 3 | 5 | 8 | 10 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| median V | 0.619 | 0.724 | 0.786 | 0.801 | 0.789 | 0.809 | 0.852 | 0.800 | 0.796 | 0.699 |
| median change since the first lap | 0 | +0.109 | +0.119 | +0.156 | +0.108 | +0.190 | +0.188 | +0.193 | +0.211 | +0.086 |
| runs that still finish every training start | 20 | 20 | 20 | 20 | 20 | 20 | 19 | 19 | 17 | 17 |

![V after the first lap](figures/S5f_after_the_first_lap.png)

The first two epochs bring the steepest rise. After that the median stays level until about epoch 16,
then drops. But single runs move a lot from one epoch to the next, and two of them fall far below the
rest. The best epoch differs from run to run: the validation rule picks 1 to 27 epochs after the first
lap, median 8. So no fixed wait can match a rule that looks at each run.

**What choosing costs** *(descriptive)*. The validation rule drives 5.7 million car-steps per run, about
200 times as many as finding the first lap, and it needs all 100 epochs trained. The tested rule can
stop training after a median of 4.5 epochs, about a second of training.

### Failure analysis

**Chosen by the rule fixed before the runs:** seed 34, run `20261220-080818-imitation-s5f-imitation-s34`,
where waiting cost the most: Q fell by 0.053 between its first lap (epoch 7) and epoch 9. The road it
lost most on is `test_tight_09`: average progress 0.90 at epoch 7, 0.28 at epoch 9. The start is the
exam's sixth (index 5). The epoch 7 network finishes both laps. The epoch 9 network crashes after 291
steps (9.7 s), having covered 8 % of the two laps.

**Where.** The first bend is a left-hander with a radius of 15.7 m, tighter than any on the training
loop (25.8 m). The car leaves the road on the outside, just after it. The results file's `bend_at_end` names
the *next* bend (30.6 m), because the crash lies between the two. At epoch 9 all ten starts end at
this one place *(post hoc, from the saved drives)*.

Both networks at the same places (positive offset: left of the centreline, towards the inside; the
road's edges are at ±5 m; steering to the left is negative):

| Metres before the crash | Offset, epoch 7 | Offset, epoch 9 | Speed 7 / 9 | Steering 7 / 9 | The expert would steer 7 / 9 |
|---|---|---|---|---|---|
| 35 | +3.49 m | +0.76 m | 12.2 / 13.9 m/s | −0.17 / −0.16 | −0.06 / −0.20 |
| 25 | +3.25 m | +0.72 m | 6.2 / 9.3 m/s | −0.20 / −0.17 | −0.17 / −0.33 |
| 15 | +0.35 m | −2.11 m | 12.3 / 14.9 m/s | −0.14 / −0.16 | −0.32 / −0.34 |
| 5 | −2.88 m | −4.50 m | 16.6 / 18.5 m/s | −0.14 / −0.21 | −0.27 / −0.25 |
| 0 | −3.85 m | −5.00 m, off the road | 18.1 / 19.5 m/s | −0.13 / −0.21 | −0.22 / −0.21 |

**What happened.** Both networks make the same mistake: in the second half of the bend they steer about
half as much as the expert would, with the accelerator nearly fully down, and slide outwards. The
network of epoch 7 came in about 2.5 m further to the inside and slower, so it had room to slide and
stayed on the road. The network of epoch 9 had no such room.

**What the Network view's numbers show.** The *sensitivity* says how much the steering output moves when
one input moves a little. 15 m before the crash it is almost the same in both networks: +1.36 and
+1.48 for the right ray, −1.29 and −1.31 for the far right ray, −0.10 and −0.07 for the speed. So the
two networks react alike; the later one did not forget the bend. Neither had learned it, and the
earlier one got through with room to spare on the inside. This reads one drive; it is not a test.

### Conclusion

- **The idea from S7 survives a fair test.** On one training road, "two epochs after the first lap" is
  clearly better than the first lap, at no extra driving cost. It is also far better than training to
  the end.
- **But it is second best.** Choosing on separate validation roads is clearly better. Use those when
  they exist; wait two epochs when they do not.
- **A longer wait may be better** *(descriptive)*. V suggests that about 8 to 12 epochs would gain
  more than 2. That number was read off these very runs, so it is an idea of the same kind S7's was:
  it would need its own fresh seeds.
- **Where it applies.** One road, one dataset of the first expert, one network size and learning rate.
  On ten training roads no clone of Study S13 ever finished all its training starts, so there is no
  first lap to count from. The test roads were not new to the project, only to these networks.

### What this teaches about AI

The same 20 training runs look good (0.70 to 0.82) or poor (0.37) depending only on the moment they are
read, so *when to stop* is part of the method and not a detail. A rule found by looking back can be
right and still promise too much: its direction held on fresh seeds, its claim to be as good as a
real validation set did not. And the failure shows why stopping is hard to time: on a bend sharper
than any the teacher showed, whether an epoch's network survives can depend on a few metres of
luck, which the training road cannot reveal.

### Run IDs

All under `runs/` (local, never committed), each with `"study": "S5f"` in `meta.json`.

| Seed | Run ID |
|---|---|
| 30 | `20261220-080818-imitation-s5f-imitation-s30` |
| 31 | `20261220-080818-imitation-s5f-imitation-s31` |
| 32 | `20261220-080818-imitation-s5f-imitation-s32` |
| 33 | `20261220-080818-imitation-s5f-imitation-s33` |
| 34 | `20261220-080818-imitation-s5f-imitation-s34` |
| 35 | `20261220-080818-imitation-s5f-imitation-s35` |
| 36 | `20261220-080818-imitation-s5f-imitation-s36` |
| 37 | `20261220-080818-imitation-s5f-imitation-s37` |
| 38 | `20261220-080818-imitation-s5f-imitation-s38` |
| 39 | `20261220-080818-imitation-s5f-imitation-s39` |
| 40 | `20261220-080818-imitation-s5f-imitation-s40` |
| 41 | `20261220-081757-imitation-s5f-imitation-s41` |
| 42 | `20261220-081759-imitation-s5f-imitation-s42` |
| 43 | `20261220-081830-imitation-s5f-imitation-s43` |
| 44 | `20261220-081837-imitation-s5f-imitation-s44` |
| 45 | `20261220-081929-imitation-s5f-imitation-s45` |
| 46 | `20261220-082023-imitation-s5f-imitation-s46` |
| 47 | `20261220-082037-imitation-s5f-imitation-s47` |
| 48 | `20261220-082044-imitation-s5f-imitation-s48` |
| 49 | `20261220-082114-imitation-s5f-imitation-s49` |

## Part 2 — Does DAgger beat cloning at equal training?

*Status: done 2026-12-21. The predictions below are unchanged since their commit; the answer, the setup,
the results, the failure analysis and the conclusion were added after the runs. Every number comes
from [`S5f_results.json`](S5f_results.json), key `part2`, unless the text says otherwise.*

### The answer in short

- **On ten roads DAgger's lead is real.** A clone with as many gradient steps falls a median 0.300 short of it, a
  clone with as many steps *and* at least as many labels 0.192. DAgger is ahead in all ten seeds both times (D1, D2
  hold).
- **So neither longer training nor more labels explains it.** What is left is whose states were labelled.
- **On one road it is the other way round** (D3 does not hold): both clones are clearly ahead, by 0.181 and 0.246, in
  all ten seeds. The clone with equal steps owes this to being read in its first 20 epochs. Read only where DAgger is
  read, it is level with DAgger.
- **More ordinary laps help a little.** The clone with six times the frames is a median 0.105 better than
  the one without on ten roads (clear).

### Question and predictions

**Question.** DAgger lets the network drive, asks the expert what to do in every state the network
reached, adds those answers to the lesson and trains on. In Study [S13](S13.md), on ten training roads,
it reached Q 1.00 on the 40 test roads where cloning reached 0.68. But DAgger also trained almost three times as
long and had over four times as many labels. Which of the three made the difference: the longer training, the
number of labels, or *whose* states were labelled?

**The DAgger runs** are stored ones, seeds 20–29: [S11](S11.md)'s on one road, S13's on ten.

**The clones**, two for each DAgger run, all starting from that run's first network (40 new runs):

| Clone | Frames | Gradient steps |
|---|---|---|
| equal steps (`steps`) | the dataset DAgger started from | as many as DAgger |
| equal steps and labels (`labels`) | that dataset plus whole expert laps from starts like DAgger's, up to 3 m sideways and 0.35 rad turned (112 on one road, 100 on ten): at least as many training frames as the DAgger run with the most | as many as DAgger |

**Counting steps.** A *gradient step* is one change of the weights from one batch of 256 frames. A set of n
frames costs b = n ÷ 256 steps an epoch, rounded up. DAgger trains 30 epochs a round on a growing set, so
after round r it has made G_r = 30 (b₁ + … + b_r) steps. A clone trains G₁₀ ÷ b epochs and is read beside
round r at the saved epoch nearest to G_r steps.

*Worked example.* Rounds of 100, 150 and 200 steps an epoch make 30 × 450 = 13,500 steps. A clone with 100
steps an epoch needs 135 epochs, not 90.

**Choosing a network.** The validation rule (ADR-109). The clones are read at their ten matched epochs and
at their saved epochs up to 20, where clones are known to peak ([S5g](S5g.md)): more chances than DAgger's
11, in the clones' favour. The picks among the matched epochs alone are reported beside it.

**The test.** Q on the 40 test roads and "clear" as in part 1. For seed k the difference is DAgger's Q minus
the clone's.

**Predictions** (proposed in the limitations Phase 6 Brief, 2026-12-20):

- **D1:** on ten roads DAgger is **clearly above** the clone with equal steps.
- **D2:** on ten roads it is also **clearly above** the clone with equal steps and labels.
- **D3:** on one road **neither difference is clear**.
- **D4:** on ten roads DAgger's median V is above both clones' after every round from 3 to 10.

**Known before the predictions were committed:** the DAgger runs' scores and those of S11's and S13's
300-epoch clones. The test roads are not new to the project.

**The failure to inspect** (rule fixed before the runs): on ten roads, the `labels` clone that lost the
most Q against its DAgger run (ties: the lowest seed; if none lost, the clone with the lowest Q), replayed
beside DAgger on the test road where it got least far, from its worst start there.

### Setup

- **Script:** `scripts/study_s5f_part2.py`, committed with the predictions (`cbe3248`) before the first run.
- **Runs:** 40, all completed, 2026-12-20 to 2026-12-21 with 11 processes: about 15 minutes of training, 18 of
  validation (1,003 checkpoints) and 21 of test drives (80 chosen networks), 56 minutes in all. The clones took no
  Driving Exams.
- **The larger datasets:** `20261220-182327-expert-s5f-labels-one` (259,734 frames) and
  `20261220-182345-expert-s5f-labels-ten` (274,793). Every clone learned from at least 1.02 times as many frames as
  its own DAgger run ended with.
- **Checks before any new number was read:** all 20 DAgger runs gave their published pick, V and Q again. All 40
  clones start from their DAgger run's network. The equal-steps clone at epoch 30 equals DAgger's round 1 byte for
  byte in all 20 pairs: up to there they are the same training.
- **How well the steps match:** the last epochs differ from DAgger's total by less than one epoch. Single rounds are off
  by at most 11 % (round 1 of the large one-road clones, which have 5 epochs there).

### Results

Medians over the ten seeds:

| Trained on | Driver | Picked at | Gradient steps in all | Training frames | **Q, 40 test roads** | Q gentle | Q tight | Q, 23 circuits |
|---|---|---|---|---|---|---|---|---|
| ten roads | **DAgger** | round 5 | 122,355 | 199,114 | **1.000** | 1.000 | 1.000 | 0.755 |
| ten roads | clone, equal steps and labels | epoch 2 | 122,120 | 219,748 | **0.793** | 1.000 | 0.586 | 0.370 |
| ten roads | clone, equal steps | epoch 2 | 122,323 | 36,750 | **0.682** | 1.000 | 0.365 | 0.317 |
| one road | **DAgger** | round 1 | 124,845 | 190,656 | **0.630** | 0.990 | 0.268 | 0.292 |
| one road | clone, equal steps and labels | epoch 3 | 125,102 | 208,560 | **0.879** | 1.000 | 0.758 | 0.525 |
| one road | clone, equal steps | epoch 9 | 124,845 | 31,472 | **0.812** | 1.000 | 0.624 | 0.435 |

**DAgger minus the clone** (median over seeds of the difference in Q on all 40 roads):

| Trained on | Against | Difference | Interval over seeds | DAgger better in | Verdict |
|---|---|---|---|---|---|
| ten roads | equal steps | **+0.300** | +0.223 to +0.340 | 10 of 10 | clear, **D1 holds** |
| ten roads | equal steps and labels | **+0.192** | +0.113 to +0.254 | 10 of 10 | clear, **D2 holds** |
| one road | equal steps | **−0.181** | −0.200 to −0.128 | 0 of 10 | clear, **D3 does not hold** |
| one road | equal steps and labels | **−0.246** | −0.266 to −0.171 | 0 of 10 | clear, **D3 does not hold** |

Nearly all of it is on the tight roads; on gentle roads no difference is clear.

**Round by round** (median V on the validation roads, at equal steps):

| After round | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|
| ten roads: DAgger | 0.35 | 0.30 | 0.77 | 0.86 | 0.95 | 1.00 | 1.00 | 1.00 |
| ten roads: equal steps and labels | 0.72 | 0.31 | 0.14 | 0.19 | 0.19 | 0.36 | 0.20 | 0.20 |
| ten roads: equal steps | 0.35 | 0.18 | 0.17 | 0.18 | 0.32 | 0.17 | 0.15 | 0.21 |
| one road: DAgger | 0.69 | 0.28 | 0.46 | 0.46 | 0.60 | 0.50 | 0.52 | 0.51 |
| one road: equal steps and labels | 0.80 | 0.27 | 0.35 | 0.31 | 0.37 | 0.34 | 0.44 | 0.37 |
| one road: equal steps | 0.69 | 0.35 | 0.45 | 0.29 | 0.39 | 0.28 | 0.33 | 0.47 |

**D4 holds:** on ten roads DAgger is above both clones after every round from 3 to 10. Both clones collapse, as in
[S5g](S5g.md); DAgger climbs and stays up.

![DAgger and two clones at equal steps](figures/S5f_dagger.png)

**The same comparison with equal chances to be picked** *(planned, without a prediction)*. Clones were also read in
their first 20 epochs, so they had 22 to 29 chances against DAgger's 11. Read only at the ten matched points:

| Trained on | DAgger minus equal steps | DAgger minus equal steps and labels |
|---|---|---|
| ten roads | +0.528, clear | +0.307, clear |
| one road | 0.000, not clear | −0.110, clear |

So on one road the equal-steps clone's whole lead comes from its early epochs. DAgger's first round is 30 epochs long, and
its best moment lies inside that round, where nobody looks. In 6 of the 10 seeds the pick is round 1 itself, which is plain
cloning.

**What the labels show** *(descriptive)*: the share of frames where the expert's answer is hard steering (beyond 0.29 of
full lock) or hard braking (beyond 0.7).

| Ten roads | Hard steering | Hard braking |
|---|---|---|
| the starting dataset | 0.01 % | 0.5 % |
| the whole laps added for the clone | 0.4 % | 0.4 % |
| the frames DAgger collected (median run) | 1.5 % | 6.7 % |

The laps added to the clone started in the same kind of places as DAgger's. After a second or two the expert is back on
its line, and the rest of the lap is ordinary driving. The network stays in trouble longer, so its frames hold fifteen
times as much hard braking.

### Failure analysis

**Chosen by the rule fixed before the runs:** seed 25, where the equal-labels clone (epoch 1) lost the most against its DAgger run,
0.299. Its worst road is `test_tight_06_mirror`, whose sharpest bend has a radius of 12 m: average progress 0.09 against
1.00. The start is the exam's fifth (index 4).

| | Clone | DAgger (round 5) |
|---|---|---|
| Result | crash after 139 steps (4.6 s), 2 % of the two laps | both laps finished in 98.1 s |

In its last second the clone drives at 15.5 m/s into a right-hander of 13.1 m radius. It holds the accelerator at
+0.85, where the expert would brake almost fully (−0.97) during the whole second, and steers +0.26 where the expert would
steer +0.46. It slides from 0.4 m to 4.8 m left of the centreline, off the outside. This is S5g's pattern: too fast, and the
brake missing. It reads one drive; it is not a test.

### Conclusion

- **Where the labels are given matters, beyond their number.** With the same first network, the same steps and no fewer
  labels, cloning stays clearly behind DAgger on ten roads.
- **But only when there is something to learn from the mistakes.** On one road DAgger's corrections all come from that road. They
  keep its V higher than the clones' in the later rounds, but below the clones' own early peak.
- **Earlier one-road verdicts on DAgger judged it unfairly.** S7, S11 and S12 read it at the ends of 30-epoch rounds only. Shorter
  rounds, or exams inside round 1, would give it the clones' early networks as well. That was not tested.
- **Beside part of S5e:** rescues shown in advance (45,698 frames) lifted a clone to about DAgger's level. Here six times as
  many *ordinary* frames did not. Which states are shown counts more than how many.
- **Where it applies:** one expert, one network size, one learning rate, ten seeds, test roads the project has used
  before. DAgger's collection starts were wide (±3 m, ±0.35 rad) in both settings.

### What this teaches about AI

More data of the same kind and more training on it are the two usual answers to a model that is not good enough. Here both
together closed only about a third of the gap. The rest came from asking the teacher about the learner's own mistakes. And
the one-road half shows how easily a method is misjudged: the same networks look better or worse depending on how often,
and when, somebody looks.

### Run IDs

All under `runs/` (local, never committed), each with `"study": "S5f"` in `meta.json` and the tag
`s5f2-<one or ten>-<steps or labels>-s<seed>`. Every ID is in the results file under `part2`, `per_run`.
