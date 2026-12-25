# Study S5e — What should the teacher show?

Limitation L6.1b. It builds on:
- [S13](S13.md), whose imitation runs on the ten training roads are this study's twins;
- [S5d](S5d.md), which changed the teacher on one road;
- [S5g](S5g.md), which measured how a clone's driving collapses while its loss falls;
- the recorder's short recovery drives (limitation L6.1a, ADR-120).

*Status: done 2026-12-20. The question, the predictions and the setup below are unchanged since their
commit (`c33d38c`), before any S5e run. The answer, the results, the failure analysis and the conclusion
were added after the runs. Every number comes from [`S5e_results.json`](S5e_results.json) unless the
text says otherwise. Numbers marked *(descriptive)* were planned without a prediction; *(post hoc)* ones
were looked at after the results were known.*

## The answer in short

- **Show rescues.** Half the frames stay ordinary laps; the other half become 2-second drives that start
  in trouble. With the same number of frames, Q on the tight test roads rises from 0.36 to **0.96**.
  Every one of the 10 seeds gains, by a median 0.60 (T1 holds).
- **The best lesson mixes two kinds of trouble:** cars beside the road's middle and cars that are too
  fast. It is clearly better than too-fast starts alone *(post hoc)*. Against rescues from rest alone the
  difference is not clear (+0.08 on tight roads) *(post hoc)*.
- **It comes close to DAgger.** The median Q is 0.98 against DAgger's 1.00. The prediction that it would
  stay clearly below **fails** (T4). "Not clearly below" does not prove that they are equal.
- **The driving no longer collapses.** At epoch 99 the median V is 0.95 instead of 0.14 (T3 holds).
- **More laps on tight roads and a network three times as large do not clearly help** (T2 and T5 hold).
- **A faster teacher makes the copy much worse:** Q falls from 0.68 to 0.18 (T6 holds).
- **Not shown:** that the *rescues* do it, rather than the 380 different starting places. No arm had
  short drives without trouble.

## Question and predictions

**Question.** A network that copies the scripted expert on ten roads reaches Q 0.68 on roads it has
never seen, and only 0.36 on the tight ones. DAgger, with the same expert, reaches 1.00. The expert
hardly ever steers hard in the recorded drives (0.01 % of the frames beyond 0.29 of full lock), so the
network never sees a rescue. For the same number of frames, what should the teacher show instead? And
is the network too small for ten roads, as S13 suspected?

**The lesson.** A dataset has two halves. In the first four arms the first half is S13's own: one whole
two-lap drive on each of the ten training roads, 22,898 frames. Only the second half changes. S13 filled
it with ten more ordinary drives. A *short drive* is cut after 2 s, so it has 60 frames.

| Arm | What changes | Frames | Steers hard | Brakes hard |
|---|---|---|---|---|
| S13 (the twins) | — | 45,842 | 0.01 % | 0.5 % |
| `wide` | second half: 380 short drives from rest, up to ±3 m beside the centreline and turned up to ±20° | 45,698 | 6.1 % | 0.2 % |
| `fast` | second half: 380 short drives from mild places (±1 m, ±0.1 rad), up to 8 m/s above the expert's planned speed | 45,698 | 0.2 % | 1.9 % |
| `both` | second half: 190 short drives as in `wide`, 190 as in `fast` | 45,698 | 3.1 % | 1.2 % |
| `tight` | second half: 10 ordinary drives, all on the four tight training roads | 45,904 | 0.01 % | 0.7 % |
| `large` | S13's dataset, but the network [7, 32, 32, 2] (1,378 numbers to learn) instead of [7, 16, 16, 2] (434) | 45,842 | 0.01 % | 0.5 % |
| `racing` | S13's recipe driven by the racing expert (ADR-112), with one random start more because its drives are shorter | 45,071 | 1.2 % | 0.3 % |

*Steers hard*: |steer| above 0.29. *Brakes hard*: throttle below −0.7. These numbers were measured on
the training roads before the predictions were committed. *Worked example (the size):* 22,898 + 380 × 60
= 45,698 frames, 0.3 % fewer than S13's 45,842.

**The runs.** 6 arms × seeds 20–29 = 60 runs of 300 epochs. Each config is its twin's own `config.yaml`
(S13's imitation run of the same seed) with only the dataset, or only the layer sizes, changed. Twins
start from the same network, except in `large`, whose network has another shape.

**The checkpoint that speaks for a run:** the validation rule (ADR-109), the highest V, the average
progress on the 8 validation roads, then the earliest. The training rule's pick is shown beside it.

**The tests.** The primary one is S13's: the **40 test roads**, the exam's 10 starts, 2 laps. Q averages
the share of the distance covered over a road and its mirror image, then over the 10 pairs of the gentle
and of the tight band, then over the two bands. Beside it the 23 real circuits and S11's 40 roads.

**The gain** of seed k is **Δ_k = Q(new run k) − Q(twin k)**; an arm's Δ is the median over its 10
seeds. *Worked example:* tight scores 0.30, 0.40, 0.35 with S13's lesson and 0.50, 0.45, 0.65 with a new
one give gains +0.20, +0.05, +0.30, so Δ = +0.20.

**Clear** (S11's rule): two bootstrap 95 % intervals exclude 0 on the same side (10,000 resamples, seed
2026), one resampling the seeds, the other seeds and roads together. The circuits have one interval
(seeds), and clear there means that interval excludes 0.

**Predictions** (approved by the user 2026-12-20 in the phase Brief; T1 to T6):

- **T1:** `both` gains **clearly** on the **tight** test roads.
- **T2:** `tight` does **not** gain clearly on the tight test roads. More ordinary laps still show no rescue.
- **T3:** the median V of `both` at epoch 99 is above the twins' 0.144. Its driving collapses less.
- **T4:** `both` stays **clearly below S13's DAgger** on all 40 test roads (two different methods, so
  their seeds are resampled separately, as in S13).
- **T5:** `large` does **not** gain clearly on all 40 test roads.
- **T6:** `racing` is **clearly worse** than its twins on all 40 test roads, as it was on one road.

**Reported without a verdict:** every arm's Δ on all, gentle and tight test roads, the circuits, S11's
roads and the exam's held-out tracks; V over the epochs and V_late, its mean over the examined epochs 51
to 300 (S5g); every arm against DAgger; one-sidedness |M|; how the drives on the tight roads end; the
training rule's pick against the validation rule's; the frames each run learned from.

**The failure to inspect** (rule fixed before the runs): the run, of all 60, whose validation pick lost
the most Q against its twin (ties: the lowest seed, then the arms' order above). If none lost, the one
with the lowest tight Q. Both twins are replayed on the test road where the new pick got least far, from
its worst start, each beside its own teacher's answers.

**Known before the runs**
- The 40 test roads were never used for training or choosing. But results on them shaped the questions
  of this phase.
- Training holds back 20 % of the *drives* to measure the loss. A lesson with 390 drives loses mostly
  short ones, and between zero and a few of its ten whole drives, depending on the seed. The frames each
  run really learned from are reported.
- The losses of two lessons cannot be compared: their held-back drives differ.

## Setup

- **Runs:** tags `s5e-<arm>-s<seed>`, study `S5e`; datasets `<time>-<teacher>-s5e-<arm>`.
- **Guards before any new number is trusted:** S13's imitation and DAgger runs give S13's stored picks, V
  and Q; every dataset has the right teacher, roads and size, and (for the first expert) S13's first ten
  drives frame for frame; every run except `large` starts from its twin's network; every config differs
  only as the table says.
- **Seeds:** 20–29. Dataset seeds 0 (and 1 for the too-fast half of `both`). Bootstrap seed 2026.
- **Run plan** (approved 2026-12-20, about 3.5 h with 11 workers): training with exams about 45 min,
  validation about 1 h 55 min, test drives about 45 min.
- **Caches:** validation drives in each run folder; test drives in `runs/.s5e_drives/`. S13's are only
  read.
- **Command:** `uv run --with matplotlib python scripts/study_s5e.py --train --validate --drive
  --figures`.

## How the runs went

- All 60 runs completed 300 epochs. With 11 processes the study took 3 h 38 min: training with exams
  1 h 2 min, 6,540 checkpoints on the validation and the training roads 2 h 7 min, 246 test drives of
  chosen networks 30 min.
- **The guards passed:** S13's 20 imitation and DAgger runs give their stored picks, V and Q; 50 of 50
  runs start from their twin's network (`large` cannot); all 60 configs differ only as the table says.
  The analysis run twice gives the same file.
- **Added after the results were seen:** the comparison of the lessons with each other, the roads that
  stay unfinished and DAgger's number of labels. They are marked *(post hoc)*, stored under `post_hoc`,
  and needed no new drive. No planned number changed.

## Results

### Which lesson makes the copy go further?

![Gain of every seed against its twin](figures/S5e_delta.png)

Median gains over 10 seeds against S13's lesson, on the 40 test roads:

| Lesson | Tight roads | Interval, seeds | Interval, seeds and roads | Better / worse | All 40 roads | Verdict |
|---|---|---|---|---|---|---|
| `wide` | +0.480 | +0.405 to +0.567 | +0.366 to +0.604 | 10 / 0 | +0.240, clear | *(descriptive)* |
| `fast` | +0.349 | +0.293 to +0.531 | +0.248 to +0.554 | 10 / 0 | +0.175, clear | *(descriptive)* |
| **`both`** | **+0.596** | +0.518 to +0.653 | +0.476 to +0.692 | 10 / 0 | +0.298, clear | **T1 holds** |
| `tight` | +0.088 | +0.012 to +0.188 | −0.001 to +0.200 | 8 / 2 | +0.044, not clear | **T2 holds**, only just |
| `large` | +0.033 | −0.128 to +0.208 | −0.160 to +0.224 | 5 / 5 | +0.003, not clear | **T5 holds** |
| `racing` | −0.250 | −0.318 to −0.207 | −0.393 to −0.154 | 0 / 10 | −0.526, clear | **T6 holds** |

The intervals belong to the tight roads. On all 40 roads (seeds; seeds and roads) `large` has −0.064 to
+0.104 and −0.080 to +0.110, and `racing` −0.547 to −0.443 and −0.588 to −0.444.

The median scores themselves:

| Lesson | Q, 40 test roads | Gentle | Tight | 23 circuits | S11's 40 roads | Best V | V_late | Runs that finish all ten training starts |
|---|---|---|---|---|---|---|---|---|
| S13 (the twins) | 0.678 | 1.000 | 0.356 | 0.317 | 0.810 | 0.817 | 0.213 | 0 of 10 |
| `wide` | 0.927 | 1.000 | 0.853 | 0.533 | 0.942 | 1.000 | 0.395 | 10 of 10 |
| `fast` | 0.884 | 1.000 | 0.767 | 0.442 | 0.918 | 1.000 | 0.818 | 5 of 10 |
| **`both`** | **0.981** | 1.000 | **0.961** | **0.661** | 0.976 | 1.000 | **0.899** | 10 of 10 |
| `tight` | 0.748 | 1.000 | 0.496 | 0.335 | 0.835 | 0.817 | 0.196 | 0 of 10 |
| `large` | 0.656 | 1.000 | 0.345 | 0.302 | 0.801 | 0.801 | 0.283 | 0 of 10 |
| `racing` | 0.177 | 0.247 | 0.108 | 0.078 | 0.203 | 0.262 | 0.107 | 0 of 10 |
| *DAgger (S13)* | 1.000 | 1.000 | 1.000 | 0.755 | | | | |

- **The gentle roads were already solved.** Every median is 1.000 except `racing`'s, so the gains come from
  the tight roads.
- **The circuits agree** *(descriptive)*: `both` gains 0.371 (seeds: +0.222 to +0.473), `wide` 0.207,
  `fast` 0.135, all clear. `tight` gains a tiny clear 0.009 (+0.003 to +0.070).
- **How the drives on the tight roads end** *(descriptive)*: the twins finish 17 % of them and crash in
  80 %. With `both`, 95 % finish and 5 % crash.
- **One-sidedness** |M| falls from 0.113 to 0.039 with `both`. With `tight` it is 0.238 *(descriptive)*.
- **Which rule picks the network hardly matters:** in no arm does the training rule's pick differ clearly
  from the validation rule's. In `wide` it is 0.061 better, not clearly.

### Are the two kinds of trouble both needed? *(post hoc)*

| Difference, same seeds | Tight roads | Interval, seeds | Interval, seeds and roads | |
|---|---|---|---|---|
| `both` − `fast` | +0.196 | +0.092 to +0.271 | +0.049 to +0.351 | clear |
| `both` − `wide` | +0.079 | +0.015 to +0.165 | 0.000 to +0.224 | not clear |
| `wide` − `fast` | +0.049 | −0.026 to +0.199 | −0.033 to +0.213 | not clear |

### Does the driving still collapse?

![Median V over the epochs, one panel per lesson](figures/S5e_curves.png)

**T3 holds.** At epoch 99 the median V of `both` is 0.955, the twins' is 0.144.

The two kinds of trouble do different jobs *(descriptive)*. `wide` drives perfectly by epoch 9 and then
collapses, later than the twins: its median V is below 0.3 at epoch 150. `fast` is lower at first, about 0.8, but
never falls below 0.70 after epoch 5 and ends at 0.90. `both` has the early peak of the first and the endurance of the second. This fits
S5g, where 81 % of the late networks' failed drives came too fast. A copy that has seen how to brake
from too high a speed can still do it after 300 epochs.

### Is it as good as DAgger?

| Lesson, minus DAgger | All 40 roads | Interval, seeds | Interval, seeds and roads | |
|---|---|---|---|---|
| S13's lesson (from S13) | −0.322 | | | clear |
| `both` | −0.019 | −0.019 to +0.043 | −0.058 to +0.044 | not clear: **T4 fails** |
| `wide` | −0.073 | −0.093 to −0.010 | −0.135 to +0.007 | not clear |
| `fast` | −0.117 | −0.146 to −0.042 | −0.199 to −0.016 | clear |

- Most of the gap to DAgger is closed by one recording made in advance.
- It also needs fewer labels *(post hoc)*: 45,698 frames against a median of 97,069 for DAgger at its chosen
  round. The training effort was not made equal; L6.3 does that.
- **One road is left over** *(post hoc)*: `test_tight_06`, whose sharpest bend has a radius of 12.0 m. Of the
  10 `both` networks 7 do not finish it from every start, and they cover 69 % of it on average. Three other
  roads each fail in one seed. DAgger leaves that road unfinished in 2 seeds, but misses nine other roads
  in one to three seeds each.

### What did each run really learn from?

Training holds back 20 % of the drives. With the short drives these are mostly short ones, so 7 to 10 of the
ten whole drives were kept, and the runs learned from 34,155 to 41,018 frames (the twins: 36,481 to
36,826). A seed with fewer whole drives was not visibly worse: seed 27 kept 7 and gained 0.37 on tight
roads, seed 24 kept 7 and gained 0.65 *(descriptive)*.

## Failure analysis

**Chosen by the rule fixed before the runs:** `racing`, seed 27, run
`20261220-132230-imitation-s5e-racing-s27`, epoch 276. It lost 0.609 of Q against its twin. The test road on
which it got least far is `test_tight_09`: 5 % on average, where its twin finishes every start. The worst start
has index 9.

| The last second of the drive | `racing` network | Its teacher in the same place |
|---|---|---|
| speed | 0.0 m/s | |
| steering | −0.32 | −1.00 |
| throttle | −0.22 (brakes at every step) | +1.00 |
| place | 1.5 m left of the centreline, a left bend of 18 m radius | |

**What happened.** The car starts from rest just before a bend and rolls a few metres. Then the network brakes
until it stands, and keeps braking. Nothing moves any more, so its seven inputs stay the same, and so does
its answer. After 4.1 s the drive is over as a standstill. The twin, from the same start, finishes both
laps and passes this place at the end of its second one at 18.5 m/s.

**Why.** "Bend ahead, so brake" is right at 25 m/s and wrong at 0. The teacher was recorded from rest only 21
times, so frames that show a standing car in front of a bend are rare. That is an explanation, not a tested
result. S13's replayed failure ended in the same way, with the brake on at a standstill.

**It is not the typical failure.** Of `racing`'s drives on tight roads 91 % crash and 9 % end at a
standstill. The short drives of `both` show 190 cars that start from rest in a difficult place. Its
networks never came to a standstill on the tight roads.

## Conclusion

- **What a teacher shows matters more than how much.** The same expert, the same network and 0.3 % fewer
  frames give 0.36 or 0.96 on tight roads, depending only on the second half of the lesson.
- **S13's two suspects are not the main cause.** Its imitation did not fail clearly for want of tight roads,
  nor for want of neurons. `tight` gains 8 of 10 seeds and misses "clear" by 0.001, so a small effect is possible.
- **A better driver is not a better teacher.** The racing expert finishes every test road and is faster
  (S5d), but its copy is the worst of all.
- **DAgger's advantage in S13 was mostly one of data.** It let the learner's mistakes choose what the expert
  had to show. Showing likely mistakes in advance gets most of the way.

**Limitations**
- **No arm had short drives without trouble.** `wide`, `fast` and `both` also show 380 starting places
  instead of 10. How much of the gain comes from that variety is open.
- Each lesson was recorded once. The seeds vary the network and the order of the frames, not the recording.
- One expert for the first five arms, one way to train, one size of rescue (2 s, half of the lesson).
- V reaches its highest possible value, 1.0, in every chosen `wide` and `both` network. Among such
  networks the validation rule can only take the earliest.
- Questions of this phase were shaped by earlier results on these test roads.

## What this teaches about AI

A copy learns what to do where its teacher has been. A perfect driver is never in trouble, so it never shows
the way out of it, and its perfection becomes a gap in the lesson. Two ways close the gap: let the learner
make its mistakes and ask about them (DAgger), or think of likely mistakes and show their repair in
advance. The second is cheaper, but someone has to know which mistakes to expect.

## What to study next

- L6.3: DAgger against cloning at equal training, now with a cloning lesson worth comparing.
- L8.1 should give imitation the `both` lesson.
- A control with 380 short drives from rest in the middle of the road would separate "rescue" from "variety".

## Run IDs

All under `runs/` (local, never committed), each with `"study": "S5e"` in `meta.json`. A run's name is the time
below followed by `-imitation-s5e-<arm>-s<seed>`. The twins are S13's runs `s13-imitation-s<seed>`. Datasets:
`20261220-122353-expert-s5e-wide`, `20261220-122359-expert-s5e-fast`, `20261220-122406-expert-s5e-both`,
`20261220-122414-expert-s5e-tight`, `20261220-122428-racing_expert-s5e-racing`, and S13's
`20261218-151336-expert-s13` for `large`.

| Seed | `wide` | `fast` | `both` | `tight` | `large` | `racing` |
|---|---|---|---|---|---|---|
| 20 | `20261220-122429` | `20261220-122429` | `20261220-123852` | `20261220-125541` | `20261220-131045` | `20261220-131659` |
| 21 | `20261220-122429` | `20261220-123258` | `20261220-123959` | `20261220-125929` | `20261220-131147` | `20261220-131807` |
| 22 | `20261220-122429` | `20261220-123428` | `20261220-124753` | `20261220-130028` | `20261220-131210` | `20261220-132001` |
| 23 | `20261220-122429` | `20261220-123447` | `20261220-124919` | `20261220-130311` | `20261220-131211` | `20261220-132021` |
| 24 | `20261220-122429` | `20261220-123458` | `20261220-125129` | `20261220-130655` | `20261220-131418` | `20261220-132059` |
| 25 | `20261220-122429` | `20261220-123520` | `20261220-125131` | `20261220-130829` | `20261220-131512` | `20261220-132145` |
| 26 | `20261220-122429` | `20261220-123526` | `20261220-125155` | `20261220-130829` | `20261220-131519` | `20261220-132203` |
| 27 | `20261220-122429` | `20261220-123531` | `20261220-125233` | `20261220-130905` | `20261220-131524` | `20261220-132230` |
| 28 | `20261220-122429` | `20261220-123631` | `20261220-125321` | `20261220-130918` | `20261220-131608` | `20261220-132254` |
| 29 | `20261220-122429` | `20261220-123710` | `20261220-125439` | `20261220-130940` | `20261220-131624` | `20261220-132332` |
