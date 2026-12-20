# Study S2e — How much does the heading-error input help, and is it a fair input?

Limitation L2.1 (a Phase 2 limitation, done in limitations Phase 5). The observation's seventh entry,
o7, is the **heading error**: the angle between the car's heading and the road's direction at its
nearest centreline point, divided by π (observation v1, ADR-005). A human driver has no such number;
the car reads it straight off the map. This study trains imitation, the GA and PPO again, seed for
seed, **blind to the heading error**, and compares each run with its twin that saw it, on roads
neither has seen. The design, every prediction and the rule that picks the failure were written in the
L2.1 Brief on 2026-12-19 and are copied below **before any S2e run**. They were approved by the user
on the same day and committed with `scripts/study_s2e.py`, before its runs started.

*Status: predictions written 2026-12-19; runs 2026-12-19; results below (done).*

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

## How the runs went

- **Guards passed for all 30 pairs:**
  - every twin's validation pick and its Q on the test roads equal what S11b stored;
  - every S2e run's unit-0 checkpoint equals its twin's with the 16 weights set to 0;
  - **all 1,619 checkpoints of the 30 blind runs hold exactly 0 in the 16 weights**;
  - every S2e config differs from its twin's only in `network.blind_inputs`, the budget and the tag.
- **All 30 runs trained without a failure.** A GA generation ends past 10 M (10.1–11.1 M), so only
  its checkpoints within 10 M are read, as for the twins. PPO's blind seed 28 made 8,101 updates
  where the others made 297–426: it never learned to move (see the failure), so its cars stopped
  within a second and each update held few car-steps.
- **Time:** 48 min of training (11 workers), 14 min of validation drives for the 1,599 checkpoints
  within 10 M, 19 min of test drives for 140 networks, seconds of analysis: about 1 h 22 min, against
  the 1.5 h (at most 2 h) planned. The first validation attempt stopped at once on a Python error
  (S11b's job function could not be handed to a worker process from another script); the job was
  defined in `study_s2e.py` itself (commit `2e8a1b1`) and validation ran again from the start. No
  number was made before the fix.

## Results

Each Q column is the median over the 10 seeds. Each Δ = Q(blind) − Q(sees it) is the median of the
10 paired differences, so it need not equal the difference of the two medians. Brackets give the
seeds interval. ▲ or ▼ means clear (both intervals on one side of 0); · means not clear.
[Figure: every seed's Δ](figures/S2e_delta.png).

**Table 1. The 40 test roads** (validation picks):

| Method | Q sees it → blind (all) | gentle | tight | Δ, all | Δ, gentle | Δ, tight |
|---|---|---|---|---|---|---|
| imitation | 0.827 → 0.828 | 1.000 → 0.990 | 0.654 → 0.660 | · −0.018 [−0.046, +0.044] | · −0.010 [−0.010, −0.005] | · −0.027 [−0.077, +0.094] |
| GA | 0.586 → 0.613 | 0.896 → 0.912 | 0.253 → 0.280 | · +0.006 [−0.010, +0.050] | · +0.000 [−0.103, +0.086] | · +0.018 [−0.038, +0.114] |
| PPO | 0.650 → 0.602 | 0.999 → 0.972 | 0.371 → 0.277 | · −0.063 [−0.111, +0.109] | · −0.010 [−0.100, +0.125] | · −0.070 [−0.226, +0.129] |

No Δ is clear. Imitation's gentle Δ comes closest: its seeds interval excludes 0, but the
seeds-and-roads interval reaches it ([−0.030, +0.000]). That −0.010 is one place: 9 of the 10 blind
imitation networks stand still at two starts of `test_gentle_06_mirror` (below). Per seed, imitation
loses a little in 7 of 10 (largest −0.128) and gains in 3; PPO loses in 7 of 10 (−0.03 to −0.11,
and −0.80 for seed 28) and gains in 3 (up to +0.29); the GA is spread both ways (−0.48 for seed 29,
which never lapped blind, to +0.40 for seed 25).

**Table 2. The other roads, one-sidedness, laps:**

| Method | Q, 23 circuits: sees → blind | Δ circuits | Δ, S11's 40 roads | Δ, exam's 4 held-out tracks | \|M\|: sees → blind | runs that lap: sees / blind | median first lap: sees → blind | fastest training lap (median): sees → blind |
|---|---|---|---|---|---|---|---|---|
| imitation | 0.435 → 0.513 | ▲ +0.095 [+0.003, +0.149] | · +0.010 | · +0.001 | 0.318 → 0.116 | 10 / 10 | epoch 2 → 2 | 30.89 → 31.33 s |
| GA | 0.171 → 0.214 | ▲ +0.039 [+0.002, +0.053] | · +0.010 | · +0.000 | 0.173 → 0.136 | 10 / 9 | 4.26 → 2.97 M | 34.34 → 32.92 s |
| PPO | 0.256 → 0.211 | · −0.052 [−0.077, +0.007] | · −0.076 | · −0.004 | 0.206 → 0.112 | 10 / 9 | 0.45 → 0.62 M | 28.03 → 27.88 s |

The circuits and the exam's held-out tracks have one interval each (the seeds), so ▲ there means that
interval excludes 0. On S11's 40 roads the medians are imitation 0.875 → 0.876, GA 0.570 → 0.624,
PPO 0.666 → 0.646.

The first laps per seed ([figure](figures/S2e_first_lap.png)):
- **imitation**, epochs: 5, 3, 2, 1, 2, 1, 1, 1, 9, 2 blind against 3, 3, 2, 1, 2, 1, 1, 1, 6, 2.
  The blind clone's fastest training lap is slower in 9 of 10 seeds, by 0.05–0.90 s.
- **GA**, X_lap: 1.26, 5.27, 1.17, 1.15, 2.04, 3.42, 2.52, 4.26, 6.41 M and never (seed 29).
- **PPO**, X_lap: 0.13, 0.58, 6.93, 0.12, 0.88, 1.86, 0.66, 0.06 M, never (seed 28), 0.17 M.

**The order of the methods** on the 40 test roads: with the input imitation 0.83, PPO 0.65, GA 0.59;
blind imitation 0.83, GA 0.61, PPO 0.60. Blind imitation is clearly ahead of the blind GA (+0.214
[+0.109, +0.416]) and the blind PPO (+0.226 [+0.096, +0.348]), as imitation with the input is ahead of
the GA (+0.241) and PPO (+0.177) with it. GA and PPO swap places, but the script does not compare them
with each other, and both medians are within 0.02.

**The two pick rules, blind.** On the test roads, the training rule's pick is clearly worse than the
validation pick for all three: imitation −0.119 [−0.233, −0.001], GA −0.045 [−0.213, −0.012], PPO
−0.191 [−0.282, −0.008]. The rules pick the same checkpoint in 1, 2 and 2 runs of 10. Two or more
checkpoints shared the training rule's top score in 10, 9 and 8 runs; the validation rule's in 5, 0
and 0.

**Training time** is not compared: the twins were trained in other sessions beside other loads (the
GA's twins in S8a beside 40 M runs). Median minutes within 10 M, blind: imitation 0.9, GA 4.0, PPO 19.9.

## Predictions

| | Prediction | Verdict | Measured |
|---|---|---|---|
| H1 | ≥ 8 of 10 blind runs lap, median first lap ≤ 2 × the twin's | **holds** | imitation 10 of 10, epoch 2 (limit 4); GA 9 of 10, 2.97 M (limit 8.52 M); PPO 9 of 10, 0.62 M (limit 0.91 M) |
| H2 | imitation's median Δ ≥ −0.10 | **holds** | −0.018 |
| H3 | PPO's Δ below imitation's, and clearly below 0 | **does not hold** | PPO −0.063 is below imitation's −0.018, but not clearly below 0: [−0.111, +0.109] and [−0.128, +0.100] |
| H4 | blind imitation clearly ahead of the blind GA and the blind PPO | **holds** | +0.214 [+0.109, +0.416] and +0.226 [+0.096, +0.348]; seeds and roads [+0.099, +0.418] and [+0.096, +0.354] |

## The failure, replayed

The pre-stated rule picks **PPO, seed 28**. Its blind validation pick (update 991, V 0.002) lost the
most Q on the test roads against its twin (update 310, V 0.891): 0.810 → 0.008, −0.802. This run never
learned to drive within 10 M: it drives 0.05 of `train_loop_01` and never laps.

The road where it got least far is `test_gentle_01` (sharpest bend radius 34.9 m): blind 0.000, the
twin 1.000. Both were replayed from start 0:
- **blind:** stalled after 60 steps (1 s) without moving, 0.0 m into the road. Over that second its
  speed was 0 m/s, it steered −0.50 and braked (throttle −0.56) at every step. The expert would have
  steered −0.09 and not braked.
- **sees it:** finished the road in 2,554 steps.

Over that second the heading error was **0°** at the first and the last step: the car stands still on
the centreline, lined up with the road. So the blind car missed nothing there: its twin would have
read o7 = 0, which adds nothing to any neuron. The twin's steer moves by +0.165 per unit of heading
error in that state, the blind network's by exactly 0. The loss here is not the missing number at that
moment; it is a run whose policy never learned to drive. One seed cannot tell whether that is the
blindness or bad luck.

**Post hoc (not predicted): the same kind of failure in imitation.** 9 of the 10 blind imitation picks
stand still at starts 2 and 4 of `test_gentle_06_mirror` (60 steps, stalled; seed 23 instead crashes
at the same two starts of `test_gentle_06`). That is the whole of imitation's gentle Δ. At start 2 both
twins get exactly the same 7 numbers: the rays read 6.8, 10.4, 23.5, 50 (nothing) and 7.1 m (60° left
to 60° right), speed 0, heading error 0. The 9 blind networks answer with throttle −0.17 to −0.81
(brake) and stay put; seed 26's blind network gives +0.31 and finishes. All 10 seeing twins give
+0.50 to +1.00.

A first guess was that the twins go *because* o7 = 0 tells them they are lined up. A check says no:
the same start given to each seeing twin with the heading error set to −20°, −10°, −5°, +5°, +10°,
+20°. 6 of the 10 twins still accelerate at both −20° and +20° (throttle +0.56 to +1.00); three
brake only at +20°; one (seed 28) brakes from −5° on. So the blind clones did not simply lose a "go"
signal: trained without o7 they learned a different throttle response to the rays, and at a standing
start in this bend it says brake. Why is not tested.

## Is the heading error a fair input?

**The comparisons do not rest on it.** Trained blind to the heading error, seed for seed from the same
first networks:
- no method's Q on the 40 test roads changes clearly, on all roads, gentle or tight;
- all three still learn to lap the training loop (29 of 30 runs), the GA and imitation as early as
  with the input, PPO a little later (0.62 M against 0.45 M);
- the order at the top does not change: imitation stays clearly first.

The hint is information a human driver gets by looking at the road; the car reads it from the map. It
is a shortcut, but the rays already carry what the three methods need, so the earlier studies measured
the methods, not the hint. Imitation owes it least (Δ −0.018). PPO may owe it most (−0.063, with 7 of
10 seeds losing), but 10 seeds cannot separate that from 0.

Two side results, reported without a prediction:
- **Blind networks are less one-sided** for all three (|M| 0.318 → 0.116, 0.173 → 0.136,
  0.206 → 0.112), and blind imitation and GA drive the 23 circuits clearly further (+0.095, +0.039).
  Why is not tested.
- **The blind failures are standing starts.** The clearest losses (PPO seed 28, imitation's gentle
  drop) are cars that brake at a standing start, where the heading error is 0 anyway: they come from
  what the remaining weights learned, not from a missing number at that moment.

**Limits:**
- three methods (one per kind of feedback); one network size; one training road;
- seeds 20–29; one budget, 10 M of experience;
- one pick rule for the headline (the validation rule);
- only the heading error was taken away; the rays and speed were not.

The observation contract stays v1: nothing here asks for o7 to be dropped.

## Run IDs

The twins are S11's (listed in [S11.md](S11.md)); their validation picks are S11b's.

| Method | S2e runs (seed: run ID) |
|---|---|
| `imitation` | 20: `20261219-122014-imitation-s2e-imitation-s20`, 21: `20261219-122022-imitation-s2e-imitation-s21`, 22: `20261219-122058-imitation-s2e-imitation-s22`, 23: `20261219-122112-imitation-s2e-imitation-s23`, 24: `20261219-122210-imitation-s2e-imitation-s24`, 25: `20261219-122543-imitation-s2e-imitation-s25`, 26: `20261219-122546-imitation-s2e-imitation-s26`, 27: `20261219-122559-imitation-s2e-imitation-s27`, 28: `20261219-122601-imitation-s2e-imitation-s28`, 29: `20261219-122607-imitation-s2e-imitation-s29` |
| `ga` | 20: `20261219-114840-ga-s2e-ga-s20`, 21: `20261219-115453-ga-s2e-ga-s21`, 22: `20261219-120245-ga-s2e-ga-s22`, 23: `20261219-120923-ga-s2e-ga-s23`, 24: `20261219-121530-ga-s2e-ga-s24`, 25: `20261219-121950-ga-s2e-ga-s25`, 26: `20261219-121953-ga-s2e-ga-s26`, 27: `20261219-121954-ga-s2e-ga-s27`, 28: `20261219-121955-ga-s2e-ga-s28`, 29: `20261219-122011-ga-s2e-ga-s29` |
| `ppo` | 20: `20261219-114840-ppo-s2e-ppo-s20`, 21: `20261219-114840-ppo-s2e-ppo-s21`, 22: `20261219-114840-ppo-s2e-ppo-s22`, 23: `20261219-114840-ppo-s2e-ppo-s23`, 24: `20261219-114840-ppo-s2e-ppo-s24`, 25: `20261219-114840-ppo-s2e-ppo-s25`, 26: `20261219-114840-ppo-s2e-ppo-s26`, 27: `20261219-114840-ppo-s2e-ppo-s27`, 28: `20261219-114840-ppo-s2e-ppo-s28`, 29: `20261219-114840-ppo-s2e-ppo-s29` |

The run IDs carry the clock in UTC (the log's times are local, UTC+5:30).

Results: [S2e_results.json](S2e_results.json). Figures: [the gain](figures/S2e_delta.png),
[the first lap](figures/S2e_first_lap.png).
