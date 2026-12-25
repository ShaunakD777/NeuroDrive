# Study S5i — Is the person's line or the person's labels the problem?

A study in parts, one per limitation of limitations Phase 6, as S1c was (ADR-100).

- **Part 1 (limitation L6.7):** the expert relabels the person's own drives.
- **Part 2 (limitation L6.6):** another person, with smoother steering. Done 2026-12-25.

## Part 1 — The expert relabels the person's own drives

*Status: done 2026-12-21. Predictions written before any run of this part (commit `4ade35d`).*

### The answer

**The labels were the problem, not the line.** Keep the person's own states and let the expert answer in them, and the
clones change from never lapping the training loop (0 of 10 seeds) to lapping it in **10 of 10**. On the 40 test roads Q
rises from **0.16 to 0.69** (median gain +0.551, 95 % interval +0.461 to +0.662). What is left between them and clones of
the expert's own drives (0.82) is not clear: −0.057 (−0.235 to +0.078).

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

### Results

**Guards.** All 10 new runs start from the same network as their S5c twin and hold back the same drives; the only changes
in their configs are the tag and the dataset. S5c's 20 stored runs give their published choices again. Relabelling
recomputed all 33,812 sets of readings within 1e-9 of the stored ones.

**How different the answers are.** In the same 33,812 states:

| | The person | The expert |
|---|---|---|
| Steering at full lock (beyond 0.9) | 75 % of frames | 0 % |
| Braking (throttle below 0) | 8 % | 47 % |
| Mean distance between the two answers | steering 0.71, throttle 0.98 (on a scale of −1 to +1) | |
| Throttle of opposite sign | 32 % of frames | |

**The clones**, picked by the validation rule, median of ten seeds:

| Lesson | Seeds that lap the loop | Chosen epoch | V | Q, 40 test roads | gentle | tight | 23 circuits |
|---|---|---|---|---|---|---|---|
| `human` (your states, your answers) | 0 | 210 | 0.19 | **0.16** | 0.22 | 0.09 | 0.09 |
| `relabelled` (your states, the expert's answers) | 10 | 119 | 0.80 | **0.69** | 1.00 | 0.39 | 0.30 |
| `e_match` (the expert's states and answers) | 10 | 16.5 | 0.91 | **0.82** | 1.00 | 0.64 | 0.44 |

| Paired by seed, Q | All 40 roads | Gentle | Tight | Circuits |
|---|---|---|---|---|
| `relabelled` − `human` | **+0.551** (+0.461 to +0.662), clear, 10 of 10 | +0.782, clear | +0.291 (+0.124 to +0.545), clear | +0.208, clear |
| `relabelled` − `e_match` | −0.057 (−0.235 to +0.078), not clear, 5 of 10 better | 0.000 | −0.115, not clear | −0.114, not clear |
| `e_match` − `human` | +0.637 (+0.567 to +0.736), clear | +0.770 | +0.492 | |

![Q per seed, and V over the epochs](figures/S5i_relabelled.png)

**Over the epochs** (right of the figure) the three lessons behave differently. Clones of the expert's own drives peak
early (median V 0.88 around epoch 18) and then collapse to about 0.3, as in S5a. Clones of the relabelled drives climb
to about 0.58 by epoch 50 and **stay there** until epoch 300; in 80 to 100 of their 100 examined epochs they lap the
training loop. The person's states go to more places than the expert's, beside the line and at odd angles, so the
relabelled lesson already holds some rescues, like S5e's lessons.

### Predictions

- **R1 (laps in at least 5 of 10 seeds): holds**, in 10 of 10. The first lap comes at epoch 1 to 3 in nine seeds, 18 in one.
- **R2 (Q clearly above the human clones'): holds**, +0.551.

### The failure, replayed

The rule picks seed 1 (Q 0.589, chosen at epoch 2), on `test_tight_09_mirror` (sharpest bend 13.6 m), where it covered
8 % of two laps on average.

- From its worst start it **crashes after 2.5 s**, in a right bend of 17.9 m. In its last second it drives 11.0 m/s, points 16°
  off the road and drifts from 1.5 to 4.9 m left of the middle. It steers **+0.15**, where the expert in the same moments
  steers **+0.45**, and brakes in 30 % of the steps where the expert would keep full throttle. It turns too little and too slowly.
- The human clone of seed 1 crashes there too, later and differently: after 5.5 s at 25.5 m/s with the throttle at +0.83
  where the expert would give +0.26.

### Conclusion

A person's drives were not a bad lesson because of where the person drove. They were bad because of what the keyboard
told the network to do there: full lock or nothing, and almost never the brake. Given the expert's answers, the same
states teach a clone that laps the loop in every seed and keeps doing so for 300 epochs. Whether the person's states are
slightly worse than the expert's own is not settled by ten seeds (−0.06, interval across 0).

**What this does not show.** One person, one sitting, one keyboard (part 2, limitation L6.6, needs another). The
relabelled clones learn from a lesson whose answers are the expert's, so they are no longer copies of the person at all.
The expert answers each moment by itself; what would have happened after its answer is not in the lesson.

### What this teaches about neural networks

- **The labels decide what a copy learns; the states decide where it knows it.** Here the labels were the fault.
- **A clumsy driver can be a useful explorer.** The person's wandering states, answered by a good teacher, gave a lesson that
  does not collapse with long training.

## Part 2 — Another person, with smoother steering

*Status: done 2026-12-25 (limitation L6.6, ADR-125). Predictions and script written 2026-12-21, before any recording or run (commit `3062e8d`). Script: `scripts/study_s5i_part2.py`; numbers: `S5i_results.json`, key `part2`; figure: `figures/S5i_friend.png`.*

### The answer

**A second person did not teach better, and smoother steering barely helped; the expert's answers rescued both again.** The friend's clones never lapped the training loop (0 of 10 seeds, with smooth steering and with plain keys), and scored *below* S5c's person: Q 0.07 (smooth) and 0.05 (plain) against 0.16 on the 40 test roads. Put the expert's answers into the friend's own states and every seed laps (10 of 10) and Q rises to 0.76 (smooth) and 0.68 (plain), as it did for the first person (0.69). So "the person's labels are the problem" holds for two people; "the person's line is the problem" holds for neither.

### Question

Every result about people as teachers (S5c, part 1, FINAL) rests on one person, in one sitting, on a keyboard with three steering values. Part 1 showed that this person's *answers* were the trouble, not their line. Two things can be asked now:

1. Does the same hold for **another person**?
2. Does **smoother steering**, which gives a person more than three answers, teach a clone better without any help from the expert?

A new driver and a new steering feel arrive together, so one more group separates them: the same friend also drives with the plain keys (the **control**).

### The recordings

A friend drives S5c's 22 drives on the same 8 starting places (the fixed start with 3 drives, then seeds 1 to 7 with 3, 4, 2, 3, 2, 3 and 2 drives), once with smooth steering (the wheel moves 0.1 a step toward the held key and back to centre when it is released) and once with the plain keys. The starts are the same, so the starting poses are checked against S5c's. Each recording should have S5c's size, 33,812 frames, within 20 % (27,050 to 40,574); if it does not, one more session is recorded.

### The six lessons, ten seeds each (0 to 9), S5c's settings

| Arm | States and answers | Runs |
|---|---|---|
| `human` | S5c's person, plain keys, as recorded | S5c's stored runs |
| `relabelled` | S5c's person's states, the expert's answers | part 1's stored runs |
| `smooth` | the friend, smooth steering, as recorded | 10 new |
| `smooth_rel` | the friend's smooth states, the expert's answers | 10 new |
| `plain` | the friend, plain keys (control), as recorded | 10 new |
| `plain_rel` | the friend's plain states, the expert's answers | 10 new |

Each new run is S5c's human clone of its seed with only the dataset changed: same first network and same settings (checked).

### Predictions (written before any recording or run)

Q is the average share of two laps covered on the 40 test roads, at the checkpoint chosen on the 8 validation roads. A difference is **clear** when both bootstrap 95 % intervals (over seeds, and over seeds and roads) lie on the same side of 0 (S11's meaning).

- **N1:** `smooth` has a clearly higher Q than `human` (paired by seed).
- **N2:** at least 3 of 10 `smooth` clones lap the training loop (`human`: 0 of 10).
- **N3:** `smooth_rel` has a clearly higher Q than `smooth`: the expert's answers help a second person's drives too.
- **N4 (control):** `plain` is not clearly different from `human`. If it holds, the person is not the cause of any N1 gain.
- **N5 (control):** `smooth` has a clearly higher Q than `plain`: the steering, with the person and the starts unchanged.

**The failure to inspect:** the `smooth` clone with the lowest Q on the 40 test roads (ties: the lowest seed), on the test road where it got least far, from its worst start there, beside its `smooth_rel` twin of the same seed, with the expert's answer to every moment.

**Reported but not predicted:** both recordings' frames, drives and endings, the share of frames at full lock (S5c's person: about three quarters), steering reversals per second, mean speed, brake share; the gains of `smooth_rel` and `plain_rel` against part 1's `relabelled`; V over the epochs.

**Limits written down in advance:** one friend is one more person, not a sample of people; a friend's skill can change over an hour (the plain recording is made after the smooth one, so practice favours the control, not the claim); the timers of the browser and the server tick unevenly on Windows, so a recording cannot be repeated, and the saved data is what is analysed.

### Results

**The recordings.** Both are inside the 20 % rule (S5c: 33,812 frames, 22 drives), but the friend drove 25 drives in each, so the held-back drives of every new run differ from its twin's (40 of 40 runs; reported, not a fault).

| | S5c's person | friend, smooth | friend, plain (control) |
|---|---|---|---|
| frames, drives | 33,812, 22 | 38,764, 25 | 39,110, 25 |
| finished 2 laps / crashed | 16 / 6 | 16 / 9 | 20 / 5 |
| share of frames at full lock | 0.76 | 0.53 | 0.78 |
| steering reversals per second | 1.75 | 1.58 | 1.39 |
| mean speed (m/s) | 24.8 | 25.3 | 25.4 |
| share of frames braking | 0.08 | 0.06 | 0.06 |

Smooth steering did what it was built for: full lock fell from about three quarters of the frames to about half, and the friend crashed more often with it (9 of 25 drives against 5). Both drove fast and hardly braked, like the first person; the expert brakes in 51 % of the same states and its throttle is the opposite of theirs in 30 %.

**Q on the 40 test roads** (median of 10 seeds; the pick is the validation rule's):

| Lesson | Q | seeds that lap the training loop |
|---|---|---|
| S5c's person, as recorded (`human`) | 0.156 | 0 |
| friend, plain keys (`plain`) | 0.052 | 0 |
| friend, smooth (`smooth`) | 0.074 | 0 |
| S5c's person, expert's answers (`relabelled`, part 1) | 0.694 | 10 |
| friend, plain, expert's answers (`plain_rel`) | 0.680 | 10 |
| friend, smooth, expert's answers (`smooth_rel`) | 0.765 | 10 |

**Differences** (Q on the 40 test roads; 95 % interval over seeds; clear = both intervals on one side of 0):

| Comparison | Difference | Clear? |
|---|---|---|
| smooth − human | −0.091 [−0.113, −0.027] | yes, below |
| plain − human | −0.097 [−0.132, −0.063] | yes, below |
| smooth − plain | +0.022 [+0.003, +0.045] | yes, above (small) |
| smooth_rel − smooth | +0.698 [+0.652, +0.741] | yes |
| plain_rel − plain | +0.595 [+0.556, +0.685] | yes |
| smooth_rel − relabelled (part 1) | +0.050 [−0.043, +0.144] | no |
| plain_rel − relabelled (part 1) | −0.070 [−0.178, +0.047] | no |
| smooth_rel − plain_rel | +0.112 [+0.078, +0.155] | yes; on tight roads +0.197 |

### Predictions

| | Prediction | Result |
|---|---|---|
| **N1** | `smooth` clearly above `human` | **does not hold**: clearly *below* (−0.091) |
| **N2** | at least 3 of 10 smooth clones lap the loop | **does not hold**: 0 of 10 |
| **N3** | `smooth_rel` clearly above `smooth` | **holds**: +0.698 |
| **N4** | `plain` not clearly different from `human` | **does not hold**: clearly below (−0.097) |
| **N5** | `smooth` clearly above `plain` | **holds**, but small: +0.022, the interval's lower end is +0.003 |

### The failure, replayed

The smooth clone with the lowest Q is seed 4 (Q 0.07). On `test_tight_07_mirror` (sharpest bend 14.2 m) it never leaves the start: speed 0, steering held at +1.0 and throttle −0.21, a brake pressed on a car that is standing still, where the expert would give +1.0 on the throttle. The run ends as stalled after 2 s with 0.8 % of the road covered. This is the standstill deadlock of S5h: a car at rest sees the same inputs at every step, so it gives the same answer for ever. I did not count how many standing-still frames the friend's recordings hold, so why this network learned "brake" there is not tested here. Its relabelled twin (`smooth_rel`) does leave the start, and drives 15.7 % of this road before it crashes on a right bend at 16 m/s with a heading error of 51° and 4.97 m off the line, braking too late.

### Conclusion

1. **Another person did not rescue the lesson.** The friend, with either steering, taught clones that never lapped the loop, and teaching was *worse* than S5c's person (N1, N4). So the person matters, in the direction of "worse"; the result "a person is a poor teacher" is not one person's quirk.
2. **Smoother steering helped a little and not where it counts.** Smooth beats plain by 0.022 (N5), and the friend's smooth drives are at full lock in about half the frames instead of three quarters, but the clones still never lap. The wheel moved gradually; the friend still held the key to its end most of the time.
3. **The expert's answers are the repair, for two people.** In both of the friend's recordings, relabelling raises Q by +0.6 to +0.7 and every seed laps (N3). The relabelled friend (0.68 and 0.76) is not clearly different from the relabelled first person (0.69). With smooth steering the relabelled clones are clearly better than with plain keys (+0.112, +0.197 on the tight roads). Why is not tested; the smooth session's states may simply be better ones for the expert to answer in.

**Limits.** One friend is one more person, not a sample of people. The friend's skill may have grown over the session, and the plain recording was made after the smooth one (so practice favours plain, which still lost to S5c's person). The held-back drives differ from the twins' because the friend drove 25 drives. Recordings cannot be repeated exactly: the timers tick unevenly on Windows.

### What this teaches about neural networks

A network copies what it is shown, answer by answer. A person's key presses are a coarse answer to a fine question, and smoothing the wheel does not change what the key is held for: the clone sees large corrections and learns large corrections. The labels carry the lesson; the line a person drives matters far less. That is why handing the person's *states* to a better teacher works for two different drivers, and why it is the same one extra step as DAgger's: let the learner reach the states, let an expert say what to do there.
