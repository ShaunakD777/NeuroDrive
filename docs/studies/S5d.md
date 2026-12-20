# Study S5d — What changes when the teacher takes a racing line, and when it drives at the limit?

Limitation L5.3. Every result about learning from a teacher in this project (S5a, S5c, S7, S10, S11,
S13) is a result about **one** teacher, a scripted expert that follows the centreline. L5.3 built two
faster ones that use the width of the road (ADR-112). This study trains imitation and DAgger again,
seed for seed, with each of them, and compares every network with its twin that learned from the first
expert. The design, every prediction and the rule that picks the failure were written in the L5.3
Brief on 2026-12-19, approved by the user on the same day, and committed here with
`scripts/study_s5d.py` **before any S5d run and before either new expert drove a held-out road**.

*Status: predictions written 2026-12-19; runs 2026-12-19; results below (done).*

> 2026-12-20: [S5e](S5e.md) (limitation L6.1b) repeated the racing expert's lesson on ten roads: its copy is
> clearly worse there too (Q 0.18 instead of 0.68). Rescues shown by the first expert help instead.

## Question and predictions

**Question.** Does a faster teacher give a faster student, a worse one, or both? A better driver is
not always a better teacher: the racing experts plan their line from a map, while the student sees
five distances, its speed and its heading error. Driving wide *before* a bend only makes sense to
someone who knows that the bend is coming, and a line nearer to the edges leaves less room for a
copying error.

**The three teachers.** A car's grip limits its speed in a bend of radius r to v = √(g · a · r):
a = 9 m/s² is its sideways grip, g the share of it the driver plans to use.

| Teacher | Line | Share of the grip g | Share of the brakes | Pedal (throttle per m/s of speed error) | Looks ahead |
|---|---|---|---|---|---|
| first expert (`expert`, the twins') | centreline | 80 % | 70 % | 0.5 | 8 m + 0.5 s × speed |
| racing expert (`racing_expert`) | straightest path within 3.5 m of the centre | 80 % | 70 % | 0.5 | 5 m + 0.25 s × speed |
| full-power expert (`racing_expert_full`) | straightest path within 4.0 m of the centre | 100 % | 100 % | 2.0 | 4 m + 0.2 s × speed |

The racing expert differs from the first only in its line (and the shorter look-ahead the line
needs), so it is the fair comparison. The full-power expert also changes how hard the car is driven.

**The arms.** 2 teachers × 2 methods × seeds 20–29 = 40 runs. Each run's config is its **twin**'s own
`config.yaml` with only the teacher changed: the dataset and, for DAgger, the expert that labels
(`dagger.expert`). The twin is S11's run of the same method and seed. Twins start from the same
network.

| Method | Twin (first expert) | S5d |
|---|---|---|
| imitation | S10's runs, `imitation.yaml`, 300 epochs, dataset `20261104-084617-expert-default` | the new teacher's dataset |
| DAgger | S11's runs, `dagger_wide.yaml`, 10 rounds, the same dataset | the new teacher's dataset and labels |

**The datasets.** Each new teacher drives from the same 20 start poses as the twins' dataset, 2 laps
each, on `train_loop_01`. It is faster, so the same drives give fewer frames.

**Budget.** At most 10 M of experience, as in S11 (no run comes near it).

**The checkpoint that speaks for a run:** the **validation rule** (ADR-109) for every run: the
highest V, the average progress on the 8 validation roads, then the earliest. The twins' picks are
S11b's. The training rule's pick is driven and reported beside it.

**The tests.** The primary one: the **40 test roads** (the exam's 10 starts, 2 laps). Q is the
average share of the distance covered: a road and its mirror image are averaged first, then the 10
pairs of the gentle and of the tight band, then the two bands. Beside it the **23 real circuits** (5
centred starts, 1 lap) and S11's 40 roads.

**The gain** of seed k is **Δ_k = Q(new run k) − Q(twin k)**; an arm's Δ is the median over its 10
seeds. **Clear** (S11's rule): two bootstrap 95 % intervals exclude 0 on the same side (10,000
resamples, seed 2026), one resampling the seeds, the other seeds and roads together. Laps, times and
offsets have no roads to resample: there, clear means the seeds interval excludes 0.

**Also measured**, for both twins at their validation pick:
- **the training lap:** the fastest of the exam's median best laps on `train_loop_01` among the
  checkpoints that finish every start (S2e's measure);
- **the time ratio:** on the test drives that both twins finish, the new network's time divided by
  its twin's; the median over those drives;
- **the line:** on the loop's finished exam drives, **e_in**, how many metres inside the centreline
  the car is at the middle of a bend (Study S6's measure), and e_wide and e_exit, how far outside it
  is 20 m before and after.

*Worked example (the gain).* Twins score 0.80, 0.85, 0.75 on three seeds, the new runs 0.70, 0.80,
0.80. Δ_k = −0.10, −0.05, +0.05, so the median Δ is −0.05.

*Worked example (the time ratio).* On two starts both finish, the new network needs 60 s and 66 s,
its twin 66 s and 66 s: 0.909 and 1.0, median 0.955, so 4.5 % faster. A start that only one finishes
does not count.

**Measured before the predictions were committed** (no S5d run existed; the twins at S11b's
validation picks; the experts on the training loop only):

| Driver | median Q, 40 test roads (all / gentle / tight) | circuits | training lap (median) | 2 laps of the loop | e_in (range over seeds) | e_wide / e_exit |
|---|---|---|---|---|---|---|
| imitation twins | 0.827 / 1.000 / 0.654 | 0.435 | 30.89 s | 65.4 s | 0.72 m (0.30 to 0.81) | −0.19 / +0.25 m |
| DAgger twins | 0.630 / 0.990 / 0.268 | 0.292 | 31.66 s | 66.0 s | 0.66 m (0.49 to 0.87) | −0.07 / +0.15 m |
| first expert | 1.000 | 1.000 | | 65.6 s | 0.63 m | −0.12 / +0.12 m |
| racing expert | not driven yet | not driven yet | | 61.4 s | 3.57 m | −2.47 / −2.35 m |
| full-power expert | not driven yet | not driven yet | | 56.3 s | 3.82 m | −2.58 / −2.33 m |

Positive offsets are inside the bend: the first expert and its clones cut a little through every bend
because they aim ahead across it; the racing experts swing about 2.4 m wide, then cut 3.6 m inside.

**Predictions** (approved by the user 2026-12-19; E2 to E4 are judged on the racing expert and
reported for the full-power one):

- **E1, the experts:** each racing expert finishes every start on the 6 exam tracks, the 40 test
  roads and the 23 circuits, and laps `train_loop_01` in at most **62.3 s** (median, 2 laps; 5 %
  below the first expert's 65.6 s).
- **E2, faster but fragile clones:** the racing expert's imitation clones have a **clearly faster**
  training lap than their twins, and cover **clearly less** of the test roads (Δ clearly below 0).
- **E3, DAgger keeps its reach:** with the racing expert, DAgger's Δ on the test roads is **not
  clearly below 0**: the expert corrects the states the network itself reaches.
- **E4, the clones copy the line:** on the loop they drive at least **0.5 m further inside** at the
  bends' apexes (e_in) than their twins, in at least **8 of 10** seeds, for both methods.
- **E5, the limit is hard to copy:** the full-power expert's imitation clones reach **clearly less
  far** on the test roads than the racing expert's (paired by seed).

**Reported without a verdict:** every arm's Δ on all, gentle and tight test roads, the circuits,
S11's roads and the exam's 4 held-out tracks; the share of test drives finished; one-sidedness |M|;
the training rule's pick against the validation pick; e_wide and e_exit; the time ratio; the loss on
the teacher's own held-back drives, for steer and throttle apart (comparable between teachers only
loosely: the targets differ); DAgger, full-power against racing.

**The failure to inspect** (rule fixed before the runs): the run, of all 40, whose validation pick
lost the most Q on the 40 test roads against its twin (ties: the lowest seed, then the racing expert
before the full-power one, imitation before DAgger); if none lost, the one with the lowest tight Q.
Both twins are replayed on the test road where the new pick got least far, from its worst start: where
each drive ended, the bend there and its radius; speed, steering, throttle, rays and place on the road
over the last second; and what each one's own teacher would have done in those states.

## Setup

- **Runs:** tags `s5d-<racing or full>-<method>-s<seed>`, study `S5d`; datasets
  `<time>-racing_expert-s5d` and `<time>-racing_expert_full-s5d`.
- **Guards before any new number is trusted:** the datasets are the named teacher from the twins' 20
  starts, every drive finished; every run's unit-0 checkpoint file equals its twin's; every stored
  config differs from its twin's only in the teacher; the twins' picks and test Q equal what S11b
  stored.
- **Seeds:** 20–29. Bootstrap seed 2026, 10,000 resamples.
- **Run plan** (approved 2026-12-19, about 1.5 h with 11 workers): training about 30 min, validation
  drives about 30 min, test drives about 30 min.
- **Caches:** validation drives in each run folder; test drives in `runs/.s5d_drives/`. S11b's are
  only read.
- **Command:** `uv run --with matplotlib python scripts/study_s5d.py --train --validate --drive
  --figures`.

## How the runs went

- **Datasets:** `20261219-141434-racing_expert-s5d` (36,736 frames) and
  `20261219-141437-racing_expert_full-s5d` (33,698), against the twins' 39,338; all 20 drives of each
  finished.
- **Runs:** all 40 completed at the first attempt (19:44 to 20:02, 18 minutes with 11 workers). Run
  IDs are in `S5d_results.json` (`per_run`).
- **Drives:** 2,400 validation drives of checkpoints and 198 sets of test drives, finished at 20:34.
- **Guards passed for all 40 pairs:** twins' picks and test Q equal S11b's; the same first network;
  configs that differ only in the teacher.
- **Script changes after the runs** (nothing about a prediction, a pick or a test changed; every other
  number in the results file stayed identical): the "Post hoc" section, and the line figure, which
  first left out drives that crashed.

## Results

**The teachers.** Both racing experts finished every start on all 6 tracks, the 40 test roads and the
23 circuits.

| Driver | 2 laps of `train_loop_01` | time against the first expert, 40 test roads | 23 circuits |
|---|---|---|---|
| first expert | 65.6 s | 1.000 | 1.000 |
| racing expert | **61.4 s** (−6.5 %) | 0.944 | 0.931 |
| full-power expert | **56.3 s** (−14.3 %) | 0.896 | 0.887 |

**The students.** Medians over 10 seeds; Δ is the gain over the twin, with the seeds interval.

| Arm | Q, 40 test roads: twin → new | Δ all | Δ gentle | Δ tight | circuits: twin → new | runs that ever lap the loop |
|---|---|---|---|---|---|---|
| imitation, racing expert | 0.827 → 0.252 | **−0.563** [−0.687, −0.534] ▼ | −0.603 ▼ | −0.542 ▼ | 0.435 → 0.087 ▼ | 1 of 10 (twins 10) |
| imitation, full-power expert | 0.827 → 0.117 | **−0.702** [−0.798, −0.636] ▼ | −0.825 ▼ | −0.569 ▼ | 0.435 → 0.071 ▼ | 0 of 10 |
| DAgger, racing expert | 0.630 → 0.516 | **−0.105** [−0.213, −0.015] ▼ | −0.256 ▼ | +0.014 | 0.292 → 0.194 ▼ | 10 of 10 (twins 10) |
| DAgger, full-power expert | 0.630 → 0.402 | **−0.264** [−0.307, −0.178] ▼ | −0.421 ▼ | −0.101 ▼ | 0.292 → 0.114 ▼ | 7 of 10 |

▼ = clearly below 0. DAgger with the racing expert is only just clear: its interval over seeds and
roads together ends at −0.0003.

![Distance on the test roads and best training lap, per seed](figures/S5d_delta.png)

**Where a clone does drive, it is faster.**

| Arm | best training lap: twin → new | time ratio on test drives both finish | e_in on the loop: twin → new | seeds ≥ 0.5 m further inside |
|---|---|---|---|---|
| imitation, racing expert | 30.89 → 29.65 s (one run only) | 0.934 | 0.72 → 3.46 m (the 2 seeds that finish a drive) | 2 of 10 |
| imitation, full-power expert | 30.89 s → none laps | 0.939 (few drives) | 0.72 m → none finishes | 0 of 10 |
| DAgger, racing expert | 31.66 → **29.63 s** (Δ −1.98 ▼) | **0.946** | 0.66 → **3.32 m** (9 seeds) | 9 of 10 |
| DAgger, full-power expert | 31.66 → **27.63 s** (Δ −4.04 ▼, 7 seeds) | 0.913 | 0.66 → 2.44 m (6 seeds) | 6 of 10 |

![The first drive on the loop: teachers, imitation clones, DAgger clones](figures/S5d_line.png)

**Verdicts on the predictions**

| | Prediction | Verdict | Numbers |
|---|---|---|---|
| E1 | both experts finish everywhere, ≤ 62.3 s | **holds** | 61.4 s and 56.3 s; every start finished |
| E2 | imitation clones clearly faster, and clearly less far | **fails** | less far: yes, −0.563. Faster: cannot be shown, only 1 of 10 ever laps |
| E3 | DAgger keeps its reach | **fails** | −0.105, just clearly below 0 |
| E4 | the clones cut ≥ 0.5 m further in, 8 of 10 seeds, both methods | **fails** | DAgger 9 of 10; imitation 2 of 10, because the other 8 finish no drive to measure |
| E5 | full-power imitation clones reach clearly less far | **holds** | −0.102 [−0.156, −0.072] against the racing expert's clones |

**Reported without a verdict**
- **One-sidedness:** DAgger's clones became one-sided, |M| 0.068 → 0.411 (racing) and 0.483 (full).
- **S11's roads, the exam's held-out tracks, the share of drives finished:** every arm clearly below
  its twins.
- **The training rule's pick** is not clearly different from the validation pick in any arm (medians
  −0.013 to −0.083).
- **DAgger, full-power against racing expert:** −0.101 [−0.264, −0.010], clear.

## Post hoc: why the clones fail on their own training loop

Chosen after the results were seen. The 10 networks of each arm, at their picks, on the exam's 10
starts of `train_loop_01`:

| Arm | drives not finished, of 100 | ended on the outside of the turn | speed in the last second | steering into the turn: own / what the teacher asked | steering error after the last epoch (RMS, teacher's held-back drives) |
|---|---|---|---|---|---|
| imitation, first expert (twins) | 0 | | | | 0.009 |
| imitation, racing expert | 84 | 81 | 29.4 m/s | 0.22 / 0.44 | 0.028 |
| imitation, full-power expert | 100 | 80 | 28.8 m/s | 0.34 / 0.57 | 0.051 |
| DAgger, first expert (twins) | 1 (a stall) | | | | 0.014 |
| DAgger, racing expert | 10 (one network) | 10 | 27.2 m/s | 0.37 / 0.37 | 0.055 |
| DAgger, full-power expert | 43 | 40 | 23.5 m/s | 0.59 / 0.66 | 0.092 |

1. **The typical failure:** the clone runs wide at close to top speed and leaves the road on the
   outside, turning in about half as much as its teacher would from the same place.
2. **The racing steering is harder to copy.** With the same network, epochs and starts, the error left
   after 300 epochs is about 3 times the first expert's (0.028 against 0.009), and about 5.5 times for
   the full-power expert.
3. **There is less room for that error.** The racing line already runs up to 3.5 m from the centre,
   and a car is out at 5 m: 1.5 m of room on that side, where the centreline leaves 5 m.

Why the steering is harder to copy was **not** tested. One guess: the teacher's line depends on bends
the student cannot see yet, so two places that look alike to the network need different steering.

## The failure, replayed

The fixed rule picked **imitation, full-power expert, seed 25**: Q 0.081 against its twin's 0.940.
Road `test_tight_09` (sharpest bend 13.6 m), start index 8 (the ninth). The clone left the road after 66 steps (2.2 s),
0.9 % of the way. In its last second it drifted from 0.3 m to 4.8 m right of the centre at 12.4 m/s
mean speed, full throttle, steering −0.05 (straight on), its left rays showing open road (14 and 47 m)
and its right ones the edge (4.5 and 3.6 m). Its teacher would have steered −0.75, hard left. The twin
finished the same drive.

The rays showed the bend plainly, and the clone did not react to it. One possible reason, not tested:
on the training loop the sharpest bend is 22.5 m, so a hard turn at low speed was never shown.

## Conclusion

**The better driver was the worse teacher.** Two experts that are 6 and 10 % faster on the test roads,
and never crash, produce imitation clones that mostly cannot lap the one road they were taught on,
against 10 of 10 for the slower expert. What makes a teacher good here is not its lap time but how
well its choices can be read from what the student sees, and how much room they leave for a mistake.

**DAgger repairs most of it, at a price.** When the racing expert also corrects the network's own
states, all 10 networks lap the loop, 2 s faster than their twins, and on the teacher's racing line.
But they generalise less far, mostly on gentle roads.

For the project: "learning from a teacher" in S7, S10, S11 and S13 means learning from *this*
centreline teacher. Imitation's lead there depends on the teacher, not only on the method.

## Limitations

- One training road, as in S11. Whether several roads (S13) make a racing line teachable is open.
- The full-power expert changes the line, the grip, the brakes and the pedal at once; E5 does not say
  which of them hurts.
- The racing expert changes the line *and* the look-ahead its line needs.
- e_in and lap times exist only for networks that finish drives, so for imitation they describe the few
  survivors.
- The training settings (epochs, learning rate, wide starts) were tuned with the first expert. Other
  settings might suit a racing teacher better.
- The post hoc section explains how the clones fail, not why the steering is harder to copy.

## What to study next

- What a teacher should show (limitations Phase 6, S5e): the racing line from wide starts, or a line
  with less offset, between the two extremes.
- The racing expert on the 10 training roads.
- A racing teacher followed by PPO (as S10), where reward can correct what copying cannot.

## Reproduce

`uv run --with matplotlib python scripts/study_s5d.py --train --validate --drive --figures` (about 50
minutes with 11 workers; without options it only analyses, about 3 minutes).
