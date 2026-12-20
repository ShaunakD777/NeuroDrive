# Study S5g — Why does a clone's driving collapse while its loss falls, and does decay stop it?

Limitation L6.4. It builds on:
- [S5a](S5a.md), which found the collapse in 10 of 10 seeds and looked at one crash;
- [S5b](S5b.md), which showed that late networks copy better on the expert's states and worse off them;
- the stored runs of S5a (seeds 0–9) and S10 (seeds 20–29);
- weight decay and the falling learning rate (limitation L4.2, ADR-103).

*Status: the question and predictions below were committed before any drive or run of this study.*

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
