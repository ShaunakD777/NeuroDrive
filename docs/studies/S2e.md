# Study S2e — How much does the heading-error input help, and is it a fair input?

Limitation L2.1 (a Phase 2 limitation, done in limitations Phase 5). The observation's seventh entry,
o7, is the **heading error**: the angle between the car's heading and the road's direction at its
nearest centreline point, divided by π (observation v1, ADR-005). A human driver has no such number;
the car reads it straight off the map. This study trains imitation, the GA and PPO again, seed for
seed, **blind to the heading error**, and compares each run with its twin that saw it, on roads
neither has seen. The design, every prediction and the rule that picks the failure were written in the
L2.1 Brief on 2026-12-19 and are copied below **before any S2e run**. They were approved by the user
on the same day and committed with `scripts/study_s2e.py`, before its runs started.

*Status: predictions written 2026-12-19; runs not started.*

## Question and predictions

**Question.** Every comparison in this project was made with the heading error as an input. Earlier
studies touched it only from the side: in S5b a clone's steer moved by only +0.06 per unit of
heading error against +0.43 per unit of the −30° ray, because the expert's data covers 3.4 % of the
heading error's range; some NEAT champions in S8b wired heading error → steer directly; in S9 a PPO
network "reacts most to the heading error and the right ray". How much does each kind of learner owe
to this hint, does it still learn to drive without it, and does the order of the methods depend on it?

**Blind to an input** (ADR-111). A network is blind to input 7 when all 16 weights from it into the
first hidden layer are 0: hidden neuron j's sum z_j = w_{j,1} o1 + … + w_{j,7} o7 + b_j then has
w_{j,7} o7 = 0 whatever o7 is, so nothing after it can depend on o7. A config names the inputs with
`network.blind_inputs: [heading_error]`; the learner zeroes those weights in its first network and
keeps them at exactly 0 at every step:
- imitation and PPO set their gradient to 0 before every optimizer step (so Adam's running averages
  for them stay 0 and its step for them is 0), and zero them again after the step as a guard;
- the GA draws mutation's random numbers for every gene as before, then puts a blind gene back and
  leaves it out of the mutation record. Its parents hold 0 there, so crossover gives 0.

The network file stays an ordinary [7, 16, 16, 2] network with 16 zeros: the exam, every replay and
every view need no mask. PPO's critic, a training aid that never drives, still sees all 7 inputs
(decision 1).

**Twins.** Every learner draws its first network from its own named random stream ("init"), then
zeroes the 16 weights. So the S2e run of method m and seed k starts from exactly the network S11's run
of m and seed k started from, minus those 16 weights (checked: the unit-0 checkpoint of every S2e run
equals its twin's with the 16 weights set to 0). The GA's generators also stay in step with the twin's
(mutation still draws for every gene). The only difference between the twins is the hint.

**The arms.** Imitation, the GA and PPO (one per kind of feedback: labels, an episode score, a step
reward), seeds 20–29, on one road, `train_loop_01`, as their twins. Each S2e config is its twin's own
`config.yaml` with only these changes: `network.blind_inputs: [heading_error]`, the tag, and for the
GA the 10 M budget.

| Method | Twin that sees (S11's arm) | Blind (S2e) |
|---|---|---|
| imitation | S10's runs, `imitation.yaml`, 300 epochs, dataset `expert-default` | `blind_inputs` |
| GA | S8a's runs, `ga.yaml`, 40 M, read within 10 M | `blind_inputs`; the budget stops at 10 M (the same run up to there) |
| PPO | S10's runs, `ppo.yaml`, 10 M | `blind_inputs` (the actor only) |

**Budget.** At most 10 M of experience X = car-steps + demonstration frames; no checkpoint past it is
read, for either twin.

**The checkpoint that speaks for a run** (decision 3): the **validation rule** (ADR-109) for both
twins: the highest V, the average progress on the 8 validation roads, then the earliest. The twin's
pick is S11b's. S11's training rule's pick is driven and reported beside it.

**The tests.** The primary test: the **40 test roads** of `tracks/test/`, the exam's 10 starts, 2
laps, mirrored starts on a mirror road, as S11b and S13 drove them. q_{r,j} is the progress of start j
on road r (0 to 1); Q_r the mean over the 10 starts; a pair (layout and mirror image) is scored
(Q_r + Q_mirror) / 2; Q of a band (gentle or tight) is the mean over its 10 pairs, Q of all roads the
mean of the two bands. The second table: the **23 real circuits** (5 centred starts, 1 lap). The
third: S11's 40 roads.

**The gain** of seed k is **Δ_k = Q_blind,k − Q_with,k**; negative means the hint helped. An arm's Δ
is the median over its 10 seeds. **Clear** (S11's rule): two bootstrap 95 % intervals exclude 0 on
the same side (10,000 resamples, seed 2026), one resampling the seeds, the other seeds and roads
together (a road and its mirror image as one unit). For Δ the seeds are resampled as pairs, twin with
twin; two different methods are resampled separately.

**The first lap.** X_lap is the experience at a run's first examined checkpoint that finishes all 10
exam starts on `train_loop_01`; a run that never gets there within 10 M counts as "more than 10 M",
above every run that does. Imitation's X is always its dataset's 39,338 frames, so its first lap is
counted in **epochs** instead. **The training lap** is the fastest of the exam's median best lap times
on `train_loop_01` among the checkpoints within 10 M that finish every start (descriptive).

*Worked example (the gain).* Imitation with the input scores 0.83, 0.80, 0.85 on three seeds; blind
0.80, 0.82, 0.70. Δ_k = −0.03, +0.02, −0.15, so the median Δ is −0.03: a drop of 0.03, within H2's
0.10.

*Worked example (the first lap).* The GA with the input has a median X_lap of 4.26 M, so H1 allows a
blind median of at most 8.52 M. Blind X_lap of 5, 7, 9, 12 M and "never" on five seeds sorts to
5, 7, 9, 12, ∞: the median is 9 M, so H1 would fail for the GA although 4 of 5 lapped.

**Measured before the predictions** (the twins that see, S11b's validation picks; no S2e run
existed):

| Method | median Q, 40 test roads (all / gentle / tight) | circuits | first lap on `train_loop_01`, per seed | median first lap | fastest training lap (median) |
|---|---|---|---|---|---|
| imitation | 0.827 / 1.000 / 0.654 | 0.435 | epochs 3, 3, 2, 1, 2, 1, 1, 1, 6, 2 | epoch 2 | 30.89 s |
| GA | 0.586 / 0.896 / 0.253 | 0.171 | 3.26, 4.15, 1.19, 1.12, 4.63, 4.25, 6.64, 4.27, 5.57, 4.46 M | 4.26 M | 34.34 s |
| PPO | 0.650 / 0.999 / 0.371 | 0.256 | 1.20, 0.13, 0.29, 0.14, 0.63, 2.10, 1.23, 0.06, 0.62, 0.04 M | 0.45 M | 28.03 s |

All 30 lap the training loop within 10 M. Imitation is clearly ahead of the GA (+0.241 [+0.194,
+0.392], seeds interval) and of PPO (+0.177 [+0.056, +0.290]) on the 40 test roads.

**Predictions** (approved by the user 2026-12-19, decision 2):

- **H1, still learns to lap:** for each of the three methods, at least **8 of 10** blind runs finish
  all 10 exam starts on `train_loop_01` within 10 M, and the median first lap costs at most **twice**
  the twin's: the GA X_lap ≤ 8.52 M, PPO X_lap ≤ 0.91 M, imitation by epoch 4. The rays alone show
  where the road goes.
- **H2, imitation hardly uses it:** imitation's median Δ on all 40 test roads is at least **−0.10**.
  The expert's data barely varies the heading error, so the clones learned to steer by the rays.
- **H3, reward learning uses it most:** PPO's median Δ is **below imitation's**, and PPO's Δ is
  clearly below 0. Reward learning explores poses far from the centreline, where the hint varies most.
- **H4, the order does not depend on the hint:** blind, imitation is still **clearly ahead** of the
  blind GA and the blind PPO on all 40 test roads (unpaired contrast), as it is with the input. If the
  gap closes for either, the old order partly measured the hint.

**Reported without a verdict:** each method's Q on all, gentle and tight test roads for both twins,
and the gentle and tight Δ; Δ on the 23 circuits and on S11's 40 roads; the exam's 4 held-out tracks,
from the stored exam cards; how many runs lap, X_lap (epochs for imitation) and the training lap per
method; the GA's Δ (no prediction: nothing earlier measured how its networks use the hint); the
training rule's pick against the validation pick; one-sidedness |M|; training time.

**The failure to inspect** (rule fixed before the runs): the blind run whose validation pick lost the
most Q on all 40 test roads against its twin (ties: the lowest seed, then imitation, GA, PPO). If no
run lost, the blind pick with the lowest tight Q. Both twins are replayed on the test road where the
blind pick got least far (ties: the earliest road), from its worst start (ties: the lowest): where
each drive ended, the bend there and its radius; speed, steering, throttle, the rays and the heading
error (which the blind car could not see) over the last second; the twin's sensitivity of steer to the
heading error in the blind car's states; and what the expert would have done.

## Setup

- **Runs:** 30 new runs, tags `s2e-<method>-s<seed>`, study `S2e`; the twins are S11's runs, found by
  S11's own reader (`study_s11.find_runs`), and read as S11b read them.
- **Guards before any new number is trusted:** the twins' validation picks and their Q on the test
  roads equal what S11b stored, for all 30; every S2e run's unit-0 checkpoint equals its twin's with
  the 16 weights zeroed; **every checkpoint of every S2e run holds exactly 0 in the 16 weights**;
  every S2e run's stored config differs from its twin's only in `network.blind_inputs`, the budget and
  the tag. The tests (`tests/learn/test_blind_inputs.py`, `tests/learn/test_study_s2e.py`) check the
  mask in every learner that accepts it, and the pairing directly from the learners.
- **Seeds:** 20–29. Bootstrap seed 2026, 10,000 resamples.
- **Run plan** (approved: phase decision D16, about 2.5 h; 11 workers): 30 runs, about 50 min with
  their exams; validation drives of every checkpoint within 10 M, about 20 min; both picks on the test
  roads and the circuits, the validation pick on S11's roads, about 15 min. About 1.5 h, at most 2 h.
- **Caches:** validation drives in each run folder (`validation/`, as `nd validate` writes them); test
  drives in `runs/.s2e_drives/`. S11b's and S11's caches are only read.
- **Command:** `uv run --with matplotlib python scripts/study_s2e.py --train --validate --drive
  --figures`.
