# Study S5e — What should the teacher show?

Limitation L6.1b. It builds on:
- [S13](S13.md), whose imitation runs on the ten training roads are this study's twins;
- [S5d](S5d.md), which changed the teacher on one road;
- [S5g](S5g.md), which measured how a clone's driving collapses while its loss falls;
- the recorder's short recovery drives (limitation L6.1a, ADR-120).

*Status: predictions written 2026-12-20, committed with `scripts/study_s5e.py` before any S5e run.*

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
