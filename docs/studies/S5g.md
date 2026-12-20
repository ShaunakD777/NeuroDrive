# Study S5g — Why does a clone's driving collapse while its loss falls, and does decay stop it?

Limitation L6.4. It builds on:
- [S5a](S5a.md), which found the collapse in 10 of 10 seeds and looked at one crash;
- [S5b](S5b.md), which showed that late networks copy better on the expert's states and worse off them;
- the stored runs of S5a (seeds 0–9) and S10 (seeds 20–29);
- weight decay and the falling learning rate (limitation L4.2, ADR-103).

*Status: done 2026-12-20. The question and predictions below are unchanged since their commit; the
answer, the setup, the results, the failure analysis and the conclusion were added after the runs.
Every number comes from [`S5g_results.json`](S5g_results.json) unless the text says otherwise.
Numbers marked *(descriptive)* were planned without a prediction; *(post hoc)* ones were looked at
after the results were known.*

## The answer in short

- **There is no single culprit.** In 11 of the 19 collapsed networks the throttle is to blame: put the
  early network's throttle back and the car laps again. C2 asked for at least 8 of 10 seeds in both
  sets and got 6 and 5, so it **does not hold**. In 6 others the late steering fails even beside the
  expert's throttle *(post hoc)*. In 2, neither output fails beside the expert *(post hoc)*.
- **The late throttle is narrow, not broken** *(post hoc)*. Beside the expert's steering it laps in all 19
  seeds. Beside the early network's steering it laps in none. It works only where the expert's own
  drives went.
- **The cars do arrive too fast.** The median seed has all of its failed drives faster than the expert
  ever was at that place (C1 holds): 154 of 191 drives. The early network was too fast at the same
  places in 53 of 191 *(post hoc)*.
- **Mild decay and a falling rate remove most of the collapse.** V_late rises by a median 0.207 with
  λ = 0.1 (C3 holds) and 0.237 with the falling rate, without a clear loss on the test roads (C4 holds).
- **But they do it by stopping early in disguise** *(post hoc)*. Both keep the loss about 7 to 11 times
  higher. Read at the same loss, a run without a remedy drives about as well.

## Question and predictions

**Question.** An imitation network (a *clone*) copies recorded drives of an expert. Its loss falls for
300 epochs, but after about 50 its driving collapses. (a) Which of its two outputs is to blame, the
steering or the throttle? (b) Do the failing cars arrive faster than the expert ever did? (c) Does
pulling the weights towards zero, or taking ever smaller steps, prevent the collapse?

**The two networks of a run**, read from the stored exam cards:
- **E** (early): the first epoch whose network finishes all 10 exam starts on `train_loop_01`;
- **L** (late): of the examined epochs 200 to 300, the one that finishes the fewest of those starts
  (ties: the lowest validation loss). A failing network is chosen on purpose: the failure is what is
  to be explained.

**The swap test.** Two mixed drivers take one output from each network, on the same 10 starts. A
driver *laps* if it finishes more than 5 of them. Where L itself does not lap:

| Steering L, throttle E | Steering E, throttle L | Cause |
|---|---|---|
| laps | does not | **throttle** |
| does not | laps | **steering** |
| does not | does not | both, each alone is enough |
| laps | laps | only the two together |

*Worked example:* E finishes 10, L 0, L's steering with E's throttle 9, E's steering with L's throttle
1. The cause is the throttle.

**Arriving too fast.** For each failed drive of L, take the car 1 second (30 steps) before its end.
It came *too fast* if its speed there is above the highest speed of any recorded expert frame within
5 m of that place along the loop. *Worked example:* frames at 19, 21 and 24 m/s there; a car at 28 m/s
came too fast by 4 m/s, a car at 23 m/s did not.

**The remedies.** S10's 10 runs are trained again, each from the same first network on the same
frames, with one change:
- **λ = 0.1**: weight decay; a weight nothing else pushes halves in 2,310 steps, about 19 epochs;
- **λ = 1**: the same, ten times faster;
- **falling rate**: the learning rate 0.003 halves every 2,500 steps, about 20 epochs.

**V_late** is the mean, over the examined epochs 51 to 300, of V, the average progress on the 8
validation roads (0 to 1). The gain of seed k is V_late(remedy) − V_late(twin). *Worked example:* V =
0.5, 0.3, 0.1 without and 0.8, 0.7, 0.6 with the remedy: a gain of 0.40. **Q** is S11's score on the 40
test roads, for the network the validation rule picks (ADR-109).

**Clear** (S11's rule): two bootstrap 95 % intervals exclude 0 on the same side (10,000 resamples,
seed 2026), one resampling the seeds, the other seeds and roads. V has only 4 different roads, each
also mirrored, so its second interval is rough.

**Predictions** (proposed in the limitations Phase 6 Brief, 2026-12-20; the wording was made
decidable in L6.4's Brief the same day):

- **C1:** the median seed has more than half of L's failed drives arriving too fast.
- **C2:** the throttle is the cause in at least 8 of 10 seeds, in both sets.
- **C3:** λ = 0.1 **clearly raises** V_late.
- **C4:** λ = 0.1 does **not clearly lower** Q.

**Known before the predictions were committed:** every stored exam card and S5a's, S5b's and S11b's
results. L finishes none of the 10 starts in 19 seeds and 9 of 10 in seed 24, so seed 24 cannot count
for C2. The twins' V_late comes from stored drives. No mixed driver of these seeds had been driven and
no remedy trained, apart from a 3-epoch test of the training code.

**Reported without a verdict:** λ = 1 and the falling rate; the swap at every other epoch from 200 to
300 that does not lap; the size of the weights; the validation loss; the circuits; the training
rule's picks.

**The failure to inspect** (rule fixed before the runs): the S10 seed whose V falls most from its best
epoch to epoch 300 (ties: the lowest seed), from the start where L ends earliest. All four drivers are
read at the same five places before L's end, with the expert's answers to the same moments.

**Roads.** Training: `train_loop_01` only. The test roads only score the picked networks. Earlier
studies drove them with other networks, and those results shaped which questions this phase asks.

## Setup

- **Script:** `scripts/study_s5g.py`, committed with the predictions (`c436ab6`) before the first drive.
- **Runs:** 30, all completed, 300 epochs each, 71 to 91 s of training per run. With 11 processes the
  whole study took 1 h 55 min: swap test 3.5 min, training with exams 49 min, 3,270 checkpoints on the
  validation roads 48 min, 52 chosen networks on the circuits and the test roads 14 min.
- **Checks:** the two unmixed drivers repeat their stored exam cards exactly in all 20 runs. The twins'
  20 picks, V and Q equal S11b's stored values. All 30 new configs differ from their twins' only in the
  remedy and the tag, and start from the same network. The analysis run twice gives the same file.
- **Added after the results were seen:** three extra drives (`--control`, under 2 minutes) and the
  comparison at equal loss. They are marked *(post hoc)* and stored under `post_hoc`. No number planned
  in advance changed.

## Results

### Which output causes the collapse?

Starts finished of 10, one column per seed:

![Starts finished by the four drivers](figures/S5g_swap.png)

| Reading by the table above | S5a, 10 seeds | S10, 10 seeds |
|---|---|---|
| **throttle** | 6 (0, 1, 5, 6, 7, 9) | 5 (21, 25, 26, 27, 28) |
| steering | 0 | 0 |
| both, each alone is enough | 4 (2, 3, 4, 8) | 4 (20, 22, 23, 29) |
| only the two together | 0 | 0 |
| no collapse | 0 | 1 (24) |

**C2 does not hold.** One late epoch is not a fluke: over the 413 other late epochs that do not lap, 211
read "throttle", 191 "both" and 11 "steering" *(descriptive)*.

**One half of the test has no power** *(post hoc)*. Seed 24 gave the warning: its late network laps, yet
its throttle with the early steering finishes no start. So the swap was repeated with 100 *healthy* later
networks, up to five per run, each finishing all 10 starts by itself:

| Mixed driver that laps | Healthy network from epoch 50 or before | From epoch 51 on |
|---|---|---|
| its steering, early throttle | 53 of 56 | 41 of 44 |
| its throttle, early steering | 49 of 56 | **1 of 44** |

The first mix is a fair test: healthy steering passes it. The second fails almost every later network,
good or bad, so failing it proves nothing. The 11 "throttle" seeds stand, because there replacing the
throttle *repairs* the driver. The 8 "both" seeds show only that the steering is at fault with that
partner.

**A fairer partner: the expert** *(post hoc; the rule was fixed before these drives)*. Each output drives
while the scripted expert does the other job. An output is broken if that driver does not lap, and the
test counts if at least 9 in 10 healthy later networks pass. They do: 43 of 44 for the steering, 44 of
44 for the throttle.

| Seeds | Late steering, expert's throttle | Late throttle, expert's steering | Reading |
|---|---|---|---|
| the 11 "throttle" seeds | laps | laps | the throttle must be replaced, and either partner's repairs the driver |
| 3, 4, 8, 20, 23, 29 | **fails** | laps | the steering is broken |
| 2, 22 | laps | laps | neither alone; only the two together |

So the late throttle is fine as long as the expert steers, in all 19 seeds. It fails as soon as another
network steers, even a good one. The expert's steering keeps the car on the path of the recorded
drives; any other steering leaves it a little. This agrees with S5b: late networks copy better on the
expert's states and worse off them.

### Do the cars arrive too fast?

**C1 holds.** The median seed's share of failed drives arriving too fast is 1.00, and 16 of 20 seeds are
above one half. Over all 191 failed drives 154 came too fast (81 %), a median 3.5 m/s above the
expert's highest speed there. 172 of them end in a crash and 19 in a standstill.

Is that unusual? The early network, from the same start at the same place, was too fast in 53 of 191
cases (28 %), and a median 1.7 m/s *below* the expert's highest speed *(post hoc)*. So the speed separates
the failing network from the good one, but being a little too fast is not deadly by itself.

The two kinds of failure differ *(post hoc)*: all 11 throttle seeds have at least 90 % of their failures
too fast. Of the 6 steering seeds, three (8, 23, 29) have at most 30 %, and many of their drives end at
a standstill.

### Do the remedies stop it?

![V by epoch, each remedy beside no remedy](figures/S5g_remedies.png)

Medians over seeds 20 to 29:

| | V_late | V at epoch 300 | Best V | Training starts finished, epochs 51–300 | Validation loss at 300 | Size of the weights | Q, 40 test roads | Q, 23 circuits |
|---|---|---|---|---|---|---|---|---|
| no remedy | 0.402 | 0.393 | 0.902 | 0.23 | 0.0049 | 39.3 | 0.827 | 0.435 |
| **λ = 0.1** | **0.633** | 0.665 | 0.893 | 0.97 | 0.0347 | 19.9 | 0.781 | 0.420 |
| λ = 1 | 0.024 | 0.025 | 0.067 | 0.00 | 0.1052 | 8.0 | 0.068 | 0.040 |
| falling rate | 0.679 | 0.664 | 0.902 | 0.92 | 0.0536 | 15.6 | 0.824 | 0.436 |

The gains against the same seed without a remedy:

| Remedy | What | Median gain | Interval, seeds | Interval, seeds and roads | Better / worse | Verdict |
|---|---|---|---|---|---|---|
| λ = 0.1 | V_late | **+0.207** | +0.109 to +0.474 | +0.062 to +0.474 | 9 / 1 | **C3 holds** |
| λ = 0.1 | Q | −0.033 | −0.106 to +0.007 | −0.100 to +0.006 | 3 / 7 | **C4 holds** |
| λ = 1 | V_late | −0.378 | −0.469 to −0.198 | −0.481 to −0.198 | 0 / 10 | *(descriptive)* |
| λ = 1 | Q | −0.737 | −0.785 to −0.704 | −0.799 to −0.694 | 0 / 10 | *(descriptive)* |
| falling rate | V_late | +0.237 | +0.146 to +0.381 | +0.114 to +0.470 | 9 / 1 | *(descriptive)* |
| falling rate | Q | +0.004 | −0.004 to +0.021 | −0.001 to +0.022 | 8 / 2 | *(descriptive)* |

C4 holds only just: λ = 0.1 lost Q in 7 of 10 seeds. "Not clearly lower" is not "equal". λ = 1 pulls so
hard that the network never learns to drive. With the training rule's picks the gains in Q
are −0.011 for λ = 0.1 and −0.003 for the falling rate, neither clear *(descriptive)*.

**Is it the remedy, or only the higher loss?** *(post hoc)* The remedies keep the loss from falling, and the
collapse comes with a falling loss. So for every epoch from 51 on, the run without a remedy was read at
its own epoch with the nearest validation loss:

| Remedy | V_late | Twin at the same loss, gain of the remedy | Interval, seeds | The twin's epoch, by seed |
|---|---|---|---|---|
| λ = 0.1 | 0.633 | +0.007 | −0.100 to +0.196 | 27 to 57 |
| falling rate | 0.679 | −0.003 | −0.057 to +0.016 | 33 to 36 |

No advantage is left to see. The falling rate simply holds the run near its epoch 35. For λ = 0.1 the
interval is wide: three seeds gained 0.20 to 0.49 at equal loss and three lost 0.10 to 0.21, so a real
effect in some runs is not ruled out.

## Failure analysis

**Chosen by the rule fixed before the runs:** seed 20, run
`20261216-061912-imitation-s10-imitation-s20`, E = epoch 3, L = epoch 291, start index 5. E finishes both
laps. L crashes after 224 steps (7.5 s), 11 % of the way.

Positive offset is left of the centreline, the road's edges are at ±5 m for the car, and negative
steering is to the left:

| Metres before L's end | Offset E / L | Speed E / L | The expert's highest there | L's steering, expert's | L's throttle, expert's |
|---|---|---|---|---|---|
| 35 | +0.3 / +2.3 m | 28.7 / 30.0 m/s | 26.9 | −0.06, +0.03 | +0.84, 0.00 |
| 25 | 0.0 / +2.9 m | 28.8 / 30.0 m/s | 28.7 | −0.04, +0.05 | +0.66, 0.00 |
| 15 | 0.0 / +3.7 m | 28.6 / 30.0 m/s | 29.1 | −0.05, +0.06 | +0.24, +0.02 |
| 5 | +0.1 / +4.5 m | 28.0 / 29.1 m/s | 29.2 | −0.05, +0.08 | −0.18, −0.10 |
| 0 | +0.1 / +4.9 m | 27.6 / 28.2 m/s | 29.1 | −0.05, +0.09 | −0.32, −0.25 |

**What happened.** The late network drifts to the left and never steers back. The expert, put in its
place, would steer right, and harder the further out the car is. The network keeps answering about
−0.05, which is the answer E gives *on the centreline*. It copies the usual action for this stretch of road
and ignores that the car is not where the usual action applies.

**The swaps agree.** Late steering with the early throttle takes the same path: 4.9 m left, crashed 3 m
earlier. Early steering with the late throttle stays within 0.3 m of the centreline here and crashes
later, 245 m along the loop. So in this drive the steering did it, although the car also
came 3 m/s too fast.

**What the Network view's numbers show.** The *sensitivity* says how much the throttle moves when one input
moves a little. 25 m before the end, the late throttle reacts about 5 times as strongly to the heading
error as the early one (−49 against −10) and 7 times as strongly to the far left ray (+20 against +2.7).
Both networks see different moments there, so this is a reading of one drive, not a test.

## Conclusion

- **Why driving collapses while the loss falls.** Training on makes both outputs copy better on
  the expert's own path, and their driving fails beside it. In 11 of 19 seeds it is the throttle that
  must be replaced, and the car comes too fast; in 6 it is the steering; in 2 only the pair fails.
- **A copied action is only as good as the states it was copied on.** The late throttle laps in every
  seed while the expert steers, and in none when the early network steers.
- **Weight decay of 0.1 and a falling rate protect a run that trains too long.** They do not make a
  better driver: the best network of a run is as good without them. Where validation roads or a
  stopping rule (S5f) exist, they add nothing that was shown here.
- **Where it applies.** One road, one dataset of the first expert, one network size, 20 networks chosen
  because they fail. The readings with the expert as partner, the base rate of the speeds and the
  comparison at equal loss were all made after the results were seen, on the same runs. They explain;
  they were not predicted.

## What this teaches about AI

A falling loss says that a network answers the questions in its textbook better and better. It does not
say what it answers when the question is slightly different, and a car that steers for itself always ends
up somewhere slightly different. The study also shows how a convincing test can mislead: the planned swap
blamed the late throttle in every seed, but it would have blamed a *healthy* late throttle too. Only
trying the test on networks known to be good showed which half of it could be trusted.

## Run IDs

All under `runs/` (local, never committed), each with `"study": "S5g"` in `meta.json`. The 20 stored runs
are S5a's (seeds 0–9, tags `s5a-s<seed>`) and S10's (seeds 20–29, tags `s10-imitation-s<seed>`); their IDs
are in the results file.

| Seed | λ = 0.1 | λ = 1 | Falling rate |
|---|---|---|---|
| 20 | `20261220-095200-imitation-s5g-decay01-s20` | `20261220-095201-imitation-s5g-decay1-s20` | `20261220-101417-imitation-s5g-falling-s20` |
| 21 | `20261220-095200-imitation-s5g-decay01-s21` | `20261220-095553-imitation-s5g-decay1-s21` | `20261220-101421-imitation-s5g-falling-s21` |
| 22 | `20261220-095200-imitation-s5g-decay01-s22` | `20261220-095938-imitation-s5g-decay1-s22` | `20261220-101452-imitation-s5g-falling-s22` |
| 23 | `20261220-095200-imitation-s5g-decay01-s23` | `20261220-100322-imitation-s5g-decay1-s23` | `20261220-101452-imitation-s5g-falling-s23` |
| 24 | `20261220-095200-imitation-s5g-decay01-s24` | `20261220-100714-imitation-s5g-decay1-s24` | `20261220-101529-imitation-s5g-falling-s24` |
| 25 | `20261220-095200-imitation-s5g-decay01-s25` | `20261220-101100-imitation-s5g-decay1-s25` | `20261220-101540-imitation-s5g-falling-s25` |
| 26 | `20261220-095200-imitation-s5g-decay01-s26` | `20261220-101207-imitation-s5g-decay1-s26` | `20261220-101546-imitation-s5g-falling-s26` |
| 27 | `20261220-095200-imitation-s5g-decay01-s27` | `20261220-101244-imitation-s5g-decay1-s27` | `20261220-101602-imitation-s5g-falling-s27` |
| 28 | `20261220-095200-imitation-s5g-decay01-s28` | `20261220-101326-imitation-s5g-decay1-s28` | `20261220-101603-imitation-s5g-falling-s28` |
| 29 | `20261220-095200-imitation-s5g-decay01-s29` | `20261220-101353-imitation-s5g-decay1-s29` | `20261220-101633-imitation-s5g-falling-s29` |
