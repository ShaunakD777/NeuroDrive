# NeuroDrive — Experiment and Testing Protocol

## 1. Verifying components

| Component | Verification |
|---|---|
| Neuron, activations, forward pass | Hand-computed small examples, exact match (tolerance 1e-9) |
| Derivatives, backprop, policy log-probabilities | Gradient check vs. finite differences, relative error < 1e-6 |
| Optimisers | First steps on a known function vs. hand calculation |
| Track geometry, raycasts | Hand cases + property tests vs. a simple scalar reference |
| Physics | Invariants: speed bounds, steering direction, dead cars frozen, batched = unbatched |
| Environment | **Determinism:** same seed + actions → identical trajectory |
| Learners | Sanity checks: imitation overfits 10 samples; GA improves a trivial fitness; RL solves the toy corridor |
| Runner and store | Valid run folders; resume gives the same result as an uninterrupted run |
| Server | Endpoint and WebSocket tests with the FastAPI test client |
| Web | Vitest for selection logic; Playwright smoke test for linking |

## 2. Rules for fair comparison

1. **Write the question and hypothesis before running anything.** Change one variable at a time.
2. **Fixed contract:** observation v1, action v1, physics v1, and the same network architecture
   for all methods unless the architecture is the variable being studied.
3. **The Driving Exam is the only cross-method yardstick.** Loss, fitness and reward are shown
   only within their own method, in separately labelled panels. Never on a shared axis.
4. **Budgets in several currencies:** environment steps (main x-axis for learning curves),
   wall-clock time, demonstration frames, teacher queries. Report all of them. Since task 8.2
   (ADR-070) the definitions are the ledger of `ARCHITECTURE.md` §6.12, and a study that picks
   checkpoints on the training track also reports the **selection steps** (the training-track
   exam drives the rule read) with its exam schedule; Compare methods shows both in its budget
   table.
5. **Seeds:** at least 5, and 10 for headline studies. Report the median and interquartile range
   (IQR). Never report a single best run as the result.
6. **Baselines are always shown:** random network, random search, hand-wired neuron, scripted expert.
   Since task 5.6 (ADR-039) `nd baseline --runs-dir <folder>` makes the three fixed ones as run folders
   with exam cards: the random network for seeds 0–9 (one sweep; report the median and IQR), the
   hand-wired neuron (`configs/baselines/hand_neuron.yaml`) and the scripted expert (deterministic, one
   run each). Random search is a learner (5.7) and is run like any other method.
7. **Held-out tracks** are never used for training, tuning or checkpoint selection. Since
   limitation L5.1a (ADR-105) there are three separate road sets, which never share a road:
   **training** roads (`tracks/training/`, split `train`) to learn from, **validation** roads
   (`tracks/validation/`, split `validation`) to choose with, and **test** roads
   (`tracks/test/`, split `heldout`) to report on; the 23 real circuits (`tracks/circuits/`,
   `heldout`, ADR-107) are a second test set. Configs and learners refuse every road that is not
   `train` for training.
8. **Checkpoint selection** uses the training track only (or a validation track), never the
   held-out tracks. Since limitation L5.2 (ADR-109) the validation tracks are the 8 roads of
   `tracks/validation/` (split `validation`), and the **validation rule** picks the checkpoint
   with the highest V, its average progress over their 40 drives (`nd validate`), then the
   earliest. A run on several training roads reads its training rule from drives on its own
   training roads (the exam's 10 starts, start k on road k mod K). The training rule stays the
   default; a study names the rule it reports in its Brief, and the drives a rule reads are
   reported as selection steps.
9. **Failure analysis is required:** every study inspects at least one failure in the linked views.
10. **Reproducibility:** each study lists its configs, seeds, run IDs and the git commit. Since
    task 5.10 (ADR-043) every run made for a study carries `"study": "<ID>"` in its meta.json
    (`--study` on `nd train`, `nd sweep`, `nd baseline`), including its own baseline runs, so the
    study's runs are found with one query (`experiment/db.py: runs_of_study`).

## 3. Driving Exam v1

- **Tracks:** `train_loop_01` (reported separately) + every track with `split: heldout`. Since
  task 5.1 (ADR-034) the held-out tracks are `hairpins_01` (two 13 m hairpins, 1,540 m, 193 s),
  `sweeper_01` (a 70 m bend held for 240 m, 856 m, 107 s), `train_loop_01_mirror` (the training
  loop reflected left to right, 731 m, 92 s) and `monza_ccw` (half-size Monza driven
  counter-clockwise, 2,900 m, 363 s). `monza_cw` has split `train` and is not examined; studies may
  train on it as a long road. Exam v1 fixes this list (`experiment/exam.py: EXAM_V1`, task 5.4);
  a test fails if a held-out track file is added, so a new track means a new exam version.
- **Starts per track:** 5 positions at 0 %, 20 %, 40 %, 60 % and 80 % of the track length,
  centred and aligned with the tangent, plus the same 5 with a +1.5 m lateral offset → 10 episodes
  per track.
- **Limits:** target 2 laps; time limit per track, ceil(2 × track length / 16 m/s) (ADR-022:
  92 s on `train_loop_01`, 363 s on the Monza tracks; every track's ideal 2-lap time, from the
  grip-limited speed profile, is at most 0.75 of its limit, `tests/env/test_track_set.py`); stall
  rule as in ARCHITECTURE §6.6. (Until
  2026-10-18 this read "90 s"; it changed before the exam was first implemented, and Study S1
  used 90 s.)
- **Policy mode:** deterministic (RL policies use their mean action).
- **Beside the exam, for RL checkpoints (limitation L10.1b, ADR-134):** a *noisy card*, the same
  tracks, starts, limits and scoring driven by the policy with its own noise (σ of the checkpoint's
  update, seeded nudges, Study S9's first repeat), in `noisy_exams/`. It is reported next to the
  exam card, labelled, and never replaces it: every checkpoint rule and every cross-method number
  reads the mean driver's card.
- **Per-episode metrics** (exact definitions in `experiment/metrics.py`, task 5.2; only the steps
  a car took before its episode ended count, never its frozen frames or later actions):
  - `progress_m`: cumulative forward progress at the end
  - `progress_frac`: progress ÷ (2 × track length), capped at 1 and, since task 5.2, at 0 below
    (driving backwards scores 0)
  - `completed`: the target laps were reached (status finished)
  - `crashed`: the episode ended by leaving the road
  - `lap_time_s` (`lap_times_s`, plus `best_lap_s`): time of each completed lap; a lap ends at the
    first moment progress reaches k × track length, found by linear interpolation between frames;
    laps are counted from each car's own start position
  - `mean_speed`: m/s while alive, the mean of the speeds after each step taken (= distance
    driven ÷ time driven)
  - `smoothness`: mean absolute change in steering per step (lower is smoother). Beside the exam,
    never on a card: **steering reversals per second** (limitation L5.4, ADR-113), how often the
    steering came back by at least 0.05 from its furthest point. Smoothness says how much the wheel
    moves, reversals how often it turns back; a claim that a driver is "jerky" names which one
  - `time_to_crash_s`: if crashed
  - Added in task 5.2, before the exam was first implemented: `status` (finished, crashed,
    stalled, timeout), `end_s_m` (where on the lap the episode ended), plus `steps`, `time_s`
    and `laps`.
- **Aggregates per track and overall** ("overall" = the training track on its own, plus all
  held-out episodes pooled; each held-out track has 10 episodes, so each weighs the same):
  completion rate, crash rate, median and IQR of
  `progress_frac`, median best lap time (completed episodes only), median smoothness. Lap times
  are never pooled across tracks (they compare only within a track, ADR-022): the held-out
  summary gives each held-out track's median best lap instead (ADR-036, 2026-11-02).
- The exam spec version is stored with every result. Changing the exam requires an ADR and a new
  version, and old results are not compared with new ones.

## 4. Statistics

- Median and IQR across seeds for every reported metric.
- For "A vs B" claims: a bootstrap 95 % confidence interval for the difference in medians
  (10 000 resamples, seeded). If the interval includes 0, say "no clear difference".
- Learning curves: median line with an IQR band, x-axis = environment steps.
- Small seed counts are a known limitation and are stated in every report.

## 5. Planned studies (mapped to the central question)

| ID | Phase | Question |
|---|---|---|
| S1 | 1 | How far can a hand-wired single neuron go, and why does sigmoid fail as a steering output? |
| S1c | L1 | The hand-wired driver with its stuck knobs freed, one part per Phase 1 limitation (`docs/studies/S1c.md`, ADR-100). Part 1, braking (L1.1, done): a second hand-wired neuron for the throttle finishes `monza_cw` (47 of 180 settings, all ten starts) and every Driving Exam track, held-out completion 1.00 against 0.25. Part 2, the stretched sigmoid (L1.2, done): 2σ(z) − 1 finishes the loop 10 of 10 where the plain sigmoid finishes 0, and matches tanh with half the weights in 23 of 23 pairs and in the exam. Part 3, steering inputs (L1.3, done): one more input at a time at a fixed throttle on `monza_cw`; the ±30° rays raise the fastest safe throttle from 0.19 to 0.235 and finish all ten starts (318 s), the centre ray hurts, bias and heading error gain one step, speed two. Part 4, sensor noise (L1.4, done): ten seeds a level; the old neuron survives 0.25 m on the loop, the braking driver 4 m on the loop and on `monza_cw`, with the same steering neuron. Part 5, physics values (L1.5, partly cleared by design): grip, drag, brakes changed one at a time; throttle 0.24 is about physics v1, "no fixed throttle finishes Monza" breaks only with 25 % more grip, the braking driver holds except with a quarter of the brakes. Part 6, starting speed (L1.6, done): the old neuron finishes the loop from 0 to 20 m/s and crashes every drive from 25 and 30 m/s; the braking driver finishes all 140 drives. Part 7, driven radius (L1.7, done): all 22 baseline crashes on Monza were at the grip limit on arcs of v² / 9; S1b's centre-line grip speed is about right in the tight chicanes and cautious by 2 to 4 m/s in the open bends |
| S2a | 2 | What do random networks do, and can the views explain why? |
| S2c | L2 | Random brains, continued, one part per Phase 2 limitation (`docs/studies/S2c.md`; S1c's pattern of a study in parts, ADR-100). Part 1, other activations and starting weights (L2.3, done): S2a's 2,000 brains for hidden tanh, ReLU and sigmoid × Xavier, He and uniform 0.5; tanh/Xavier reproduces S2a exactly; the start's coin flip, no circling and coin-flip crashers hold for all nine kinds; He brains act harder (tanh: 7 finishers against 1), sigmoid brains steer hard but blind (side-ray sensitivity 1/14 to 1/19 of tanh's). Part 2, the wiring over the whole drive (L2.4, done): 82 % of moving brains keep all four side-ray signs at every step; S2a's H4 holds over the drive; sign changes are weak rays chattering, most often in a crasher's last second. Part 3, the straight-line breakdown on every drive (L2.5, done): within 0.06 for 97.8 % of one-second windows; misses are mostly ray jumps; the mean of the slopes at both ends is within 0.06 for 99.7–99.9 % |
| S2e | L2 | How much does the heading-error input help, and is it a fair input? (Done, limitation L2.1: `docs/studies/S2e.md`, ADR-111; imitation, the GA and PPO of S11, seeds 20–29, trained again blind to the heading error, its 16 first-layer weights held at exactly 0, each pair starting from the same network minus those weights; validation picks on the 40 test roads of `tracks/test/` and the 23 circuits. No method's Q on the test roads changes clearly: imitation −0.018, GA +0.006, PPO −0.063; 29 of 30 runs still lap, imitation and the GA as early as with the input; blind imitation stays clearly first. Blind networks are less one-sided, and blind imitation and GA drive the circuits clearly further. The clearest losses are cars that brake at a standing start, where the heading error is 0 anyway. H1, H2, H4 hold, H3 fails (PPO's loss is not clear)) |
| S2d | L3 | Learning by backpropagation, continued, one part per Phase 3 limitation (`docs/studies/S2d.md`; S1c's pattern of a study in parts, ADR-100). Part 1, ReLU with He starting weights (L3.1, done): S2b's ReLU runs reproduced exactly; He starts as the Xavier network times a constant (same dead neurons) and lowers ρ; as good or better on XOR, 6.5–29 times worse on sine, where its large first-layer weights move the kinks slowly. Part 2, sigmoid with larger rates and 30,000 epochs (L3.2, done): the best rate lies inside the grid everywhere (sine 0.3 was already best, XOR 10–30); with ten times the epochs every depth solves both tasks, so deep sigmoid needs 20–120 times tanh's epochs rather than failing. Part 3, fresh seeds, widths and minibatches (L3.3, done): S2b's table holds on 30 fresh seeds; the vanishing factor (4.1–5.1 per sigmoid layer) does not depend on width; width protects ReLU at a fixed rate; minibatches change speeds, not the ranking (on XOR single examples stop deep sigmoid). Part 4, two spirals (L3.4, done): task 3.7's default solves 2 of 10 seeds; Adam at 0.003 for 2,000 epochs, chosen on seeds 0–4, solves 10 of 10 confirmation seeds and is now the shipped default (ADR-102) |
| S2b | 3 | How does the activation choice affect gradient-based learning (vanishing gradients)? |
| S3 | 4 | How do learning rate and optimizer choice affect convergence and stability? |
| S3b | L4 | Optimisers, continued, one part per Phase 4 limitation (`docs/studies/S3b.md`; S1c's pattern of a study in parts, ADR-100). Part 1, RMSProp at smaller rates (L4.1, done): S3 reproduced; RMSProp's best stays 0.001, now inside a grid reaching 0.0001; S3's ranking (Adam, Momentum, RMSProp, SGD) stands on the test seeds. Part 2, learning-rate decay and weight decay (L4.2, done, ADR-103): halving the rate every 250–1,000 steps ends RMSProp's and Adam's hovering at too-large rates (RMSProp from 0.1 ends 100 times below its best fixed rate) but slows every best-rate run; rates of 3 pin hidden units that decay cannot free (post hoc); weight decay λ 0.1–1 shrinks the overfitting network's weights and cuts its final validation loss by 1.6–1.9 times, λ 0.01 does nothing. Part 3, a second task and a larger validation set (L4.3, done): on two spirals [2, 16, 16, 1] the order by final loss is RMSProp, Adam, Momentum, SGD, but the top three all solve every seed and the order measures output confidence (post hoc); Adam is fastest and usable over the widest range, SGD solves half; the best rates rise 10–100 times from sine. S3's overfitting runs measured on 192 fresh points: the big network overfits in 10 of 10 seeds, the small one in none; 16 points were off by about a quarter |
| S4 | 5 | Does random search beat the baselines, and at what budget? |
| S5a–c | 6 | Does low imitation loss mean good driving? Where does cloning fail, and does DAgger fix it? Human vs scripted teacher? (S5a done, task 6.4: `docs/studies/S5a.md`; S5b done, task 6.5: `docs/studies/S5b.md`; S5c done, task 6.7: `docs/studies/S5c.md`) |
| S5d | L6 | What changes when the teacher takes a racing line, and when it drives at the limit? (Done, limitation L5.3: `docs/studies/S5d.md`, ADR-112; imitation and DAgger of S11, seeds 20–29, taught again by a racing expert (the first expert's grip and brakes on the line of least bend) and by a full-power one, each run starting from its twin's network; validation picks on the 40 test roads and the 23 circuits. The faster teachers teach worse: imitation −0.563 and −0.702, DAgger −0.105 and −0.264, all clear; only 1 of 20 imitation clones ever laps the training loop, against 10 of 10 twins; DAgger's do, about 2 to 4 s a lap faster than their twins. E1 and E5 hold, E2, E3 and E4 fail) |
| S5e | L6 | What should the teacher show? (L6.1b, done, `docs/studies/S5e.md`) S13's imitation on ten roads, seeds 20–29, again with six lessons of the same size, 60 runs. Half the frames as 2-second drives that start in trouble lift Q on the tight test roads from 0.36 to 0.96 (median gain +0.596), not clearly below DAgger, and the driving no longer collapses; rescues from rest alone +0.480, too-fast starts alone +0.349; more laps on tight roads (+0.088) and a three times larger network (+0.033) not clear; the racing expert's copy clearly worse (−0.526 on all 40 roads) |
| S5f | L6 | When should a clone stop, and does DAgger beat cloning at equal training? One part per limitation (`docs/studies/S5f.md`). Part 1, the stopping rule "first lap + 2 epochs" (L6.2, done): 20 fresh seeds, 30–49, 100 epochs on one road; on the 40 test roads it is clearly better than the first lap (+0.075) and than the last epoch (+0.318), and clearly worse than choosing on validation roads (−0.130). Part 2, DAgger against cloning at equal training (L6.3, done): seeds 20–29, 40 clones beside 20 stored DAgger runs. On ten roads DAgger is clearly above a clone with equal gradient steps (+0.300) and one with equal steps and labels (+0.192); on one road both clones are clearly above DAgger (0.181 and 0.246), largely because they are read in their early epochs |
| S5g | L6 | Why does a clone's driving collapse while its loss falls, and does decay stop it? (L6.4, done, `docs/studies/S5g.md`) The 20 stored one-road clones of S5a and S10: steering and throttle swapped between an early and a late network. The throttle must be replaced in 11 of 19 collapsed networks, the steering is broken in 6, only the pair fails in 2; 81 % of the failed drives came too fast. Then 30 runs, seeds 20–29: weight decay 0.1 (+0.207) and a falling rate (+0.237) clearly raise the late validation score, but not beyond a run without them read at the same loss; decay 1 prevents learning |
| S5h | L6 | Clones that start moving, and the +30° weakness (L6.5, done, `docs/studies/S5h.md`) S5b's 300 starts at 0 to 20 m/s and on the mirrored loop, 40 stored clones, nothing trained. Moving clones finish more, not fewer (+0.131 at 15 m/s, clear). The weakness is the network's: turned left at rest it brakes and never leaves. Clones of ten roads do not have it |
| S5i | L6 | Is the person's line or the person's labels the problem? One part per limitation (`docs/studies/S5i.md`). Part 1, the expert relabels the person's drives (L6.7, done): 10 clones of S5c's 33,812 keyboard states with the expert's answers lap the loop in 10 of 10 seeds and reach Q 0.69 on the 40 test roads (human 0.16, +0.551, clear; matched expert 0.82, not clearly different). Part 2, another person and smoother steering (L6.6, ADR-125): predictions N1-N5 written 2026-12-21, waiting for a friend's recordings (smooth steering and a plain-key control, S5c's 22 drives each); 40 runs, `scripts/study_s5i_part2.py` |
| S6 | 7 | How do population size, mutation and fitness design shape evolution? Does GA beat random search? Does evolution discover a racing line (cutting bends where the centreline expert does not)? (S6 done, task 7.9: `docs/studies/S6.md`; the expert turned out to cut every apex by about 0.6 m, so R1 was restated before any run) |
| S6b | L7 | What should evolution be scored on? (Part 1: L7.1, done, `docs/studies/S6b.md`; part 2: L7.2, done, same report.) The GA at 40 M steps with fixed or fresh starts (`fitness.starts`, ADR-123), on one road or the ten training roads, seeds 20–29; S8a's GA reused as one road, fixed; 30 new runs; every second generation's champion validated, the validation pick driven on the 40 test roads. E1–E4 hold, E5 fails: ten roads raise Q by +0.249 [+0.171, +0.422] and cut the late loss by 0.199; fresh starts change nothing on ten roads (+0.020) and lift the pick on one road only just (+0.146 [0.000, +0.239]); 2 of 10 ten-road runs ever finish every training start (predicted 5). Part 2: does hugging the inside matter for the score? The one-road GA with `fitness.formula: true_speed` (ADR-124), 10 new runs of 40 M steps beside S8a's. E6 holds, E7 fails: neither true speed (−0.08 m/s [−0.38, +0.28]), Q (0.000, 8 of 10 picks the same network) nor the distance share (+0.0004 [−0.0018, +0.0081]) changes clearly |
| S6c | L7 | Do S6's comparisons hold with 10 seeds? (L7.3, done, `docs/studies/S6c.md`) Seeds 5–9 for S6's eight Part B and C arms, 40 runs of 40 M steps; S6's 60 runs reproduced exactly first. K1–K4 hold: σ 0.2 and now p 0.1 clearly above the default in best fitness, N 20 and N 100 unclear, the time bonus buys 6.3 s a lap. 4 verdicts became clear, none unclear. Beside S6's rule, the validation pick raises Q on the 40 test roads in every arm (default 0.34 → 0.54) |
| S6d | L7 | How strictly should the GA choose its parents? (L7.5, done, `docs/studies/S6d.md`) The GA on the ten training roads with fixed starts, 40 M steps, seeds 20–29: tournament of 2, rank selection 1.98 (exactly the same chances as the tournament of 2) and tournament of 7, 30 new runs, beside S6b's tournament of 3; every second generation's champion validated, the pick driven on the 40 test roads. P1–P3 hold, P4 fails: diversity halves after 4.5, 7, 12.5 generations for tournaments of 7, 3, 2 (both steps clear), but Q is 0.79–0.82 in every arm with no clear difference; rank 1.98 keeps diversity no longer than the tournament of 2 (+0.5 [−3.5, +3.5]) |
| S6e | L7 | How should the GA nudge its weights? (L7.4, done, `docs/studies/S6e.md`) Relative mutation σ_i = √(σ₀² + (r·g_i)²) (ADR-126). Tuning on the ten training roads, seeds 40–44, 10 M steps: the default, nine fixed settings (p 0.02, 0.05, 0.1 × σ 0.1, 0.2, 0.4) and four relative ones at the winner's p and median nudge, 70 runs, judged by median V\* on the validation roads; the winner into `configs/ga_tuned.yaml`. Confirmation: the best fixed (p 0.05, σ 0.4) and best relative (σ₀ 0.05, r 1.878) settings, seeds 20–29, 40 M steps, beside S6b's default runs. N1–N4 hold: Q on the 40 test roads 0.802 → 0.987 (+0.186 [+0.137, +0.229]); relative not clearly better than fixed (+0.007 [−0.014, +0.022]) |
| S7 | 8 | Imitation vs evolution: which learns more per unit of experience, and which generalises? (S7 done: runs and pre-registered analysis task 8.3, write-up task 8.4: `docs/studies/S7.md`) |
| S7b | L8 | Imitation against evolution again: on the ten training roads, each run's network picked on the validation roads among the same 10 chances (ADR-129), tested on the 40 test roads and the 23 circuits, 20 fresh seeds (50–69) per arm; S7's four arms and budgets otherwise unchanged (limitation L8.1, `docs/studies/S7b.md`; predictions written before the runs). |
| S8c | L9 | S8a and S8b again on the ten training roads at 40 M environment steps, seeds 20–29: ES as shipped and with the rewind (ADR-131), NEAT with and without growth, the GA on [7, 2], and the large GA (S6b's `ten_fixed`, reused); each run's network picked on the validation roads among 10 chances (ADR-129), tested on the 40 test roads and the 23 circuits (limitation L9.1, `docs/studies/S8c.md`; predictions written before the runs). |
| S8d | L9 | Does a network that survives small weight nudges also generalise? The fitness drop under 20 nudges of size 0.02 and 0.05 of every picked layered network of S8a and S8c against its Q on the 40 test roads; nothing trained (limitation L9.5, `docs/studies/S8d.md`; predictions written before any number). |
| S8e | L9 | NEAT's species settings tuned one factor at a time (target species 5 or 20, threshold step 0.1, a fixed threshold, always dividing by genome size, 150 genomes) on the validation roads, ten training roads, 10 M, seeds 40–44; the winner, if it beats the default by 0.03, confirmed at 40 M on seeds 20–29 against S8c's NEAT (limitation L9.2, `docs/studies/S8e.md`; predictions written before the runs). |
| S8f | L9 | ES tuned on the validation roads: noise scale σ 0.02, 0.05, 0.1 × Adam's rate η 0.02, 0.05, 0.1, and weight decay λ 0.1 or 1, ten training roads, 10 M, seeds 40–44; the winner, if it beats the default by 0.03, confirmed at 10 M on seeds 20–29 against S13's ES (limitation L9.3, `docs/studies/S8f.md`; predictions written before the runs). |
| S8a/b | 9 | ES vs GA; fixed vs evolving topology. (S8a done, task 9A.3: `docs/studies/S8a.md`; at 40 M environment steps the GA laps first, ES's networks generalise better at the first lap. S8b done, task 9B.6: `docs/studies/S8b.md`; NEAT laps 5.8× sooner than the GA and grows to about 23 numbers, but growth buys neither lap time nor generality on this task, and every arm ends at held-out P ≈ 0.11 whatever its size) |
| S9 | 10 | RL vs GA vs imitation; how does reward design change behaviour? Does RL discover a racing line? (S9 done, task 10.9: `docs/studies/S9.md`; a centring penalty changes the line, but no run drives a racing line; imitation needs about 1/26 of PPO's experience; PPO against the GA is not settled, as 3 of 10 seeds of each never lap within 10 M steps. The exam drives PPO's mean network; the study also reports the noisy driver, separately) |
| S9b | L10 | Changes to PPO, each paired by seed with S9's stored arm (seeds 10–19, 10 M steps, `train_loop_01`). Part 1 (limitation L10.1a, ADR-133): the noise shrinks from half the budget to σ 0.01 at 90 %; does the exam's mean driver then finish what the noisy driver finishes? Part 2 (limitation L10.6, ADR-135): the noise goes in before the network's tanh, so no action is clipped; does PPO learn to finish its practice drives sooner (E_fin), at no clear cost in lap time? (`docs/studies/S9b.md`; each part's predictions written before its runs.) Part 3 (limitation L10.2, ADR-136): the crash fine grows from 0 to 5 over the first 30 % of the budget; does every seed then get going (paired with S9's `default` and `no_crash_penalty`)? Part 4 (limitation L10.4, ADR-137): a bonus for finishing sooner, with γ 0.999 (paired with S9's `gamma_0999`); does PPO then lap faster, and does it find a racing line? |
| S9c | L10 | PPO tuned on the validation roads, one setting at a time (η, σ floor, entropy, λ, ε, epochs, critic rate, and each S9b change whose main prediction held), ten training roads, 10 M, seeds 40–44; the winner, if 0.03 above the default in median V, confirmed on seeds 20–29 against S13's PPO (limitation L10.5; `docs/studies/S9c.md`; predictions written before the runs; done 2026-12-27: the default stays, 10 of 11 settings at the ceiling V̄ 1.000, K1 fails, no confirmation) |
| S9d | L10 | S9's unsettled verdicts (W2, R2, Y1, L1) judged again on 20 seeds, and two more centring strengths (b 0.003, 0.03) on seeds 10–29; S9's configs with only the seed changed; S10's PPO and the GA of S7 and S8a reused (limitation L10.7; `docs/studies/S9d.md`; predictions written before the runs; done 2026-12-27: W2, R2, Y1 and L1 hold on 20 seeds, B2 holds (16, 13, 1 of 20 seeds learn at b 0.003, 0.01, 0.03), B1 untestable) |
| S10 | 11 | Do hybrids beat their parts? (S10 done, task 11.4: `docs/studies/S10.md`; at 10 M total experience imitation → PPO reaches a 30 s lap with about a quarter of PPO's experience, imitation → GA laps faster than both its parts, GA → PPO and GA → student do not beat theirs, and no hybrid beats both on unseen tracks; S10 alone breaks ties between checkpoints by the fastest training lap, ADR-091) |
| S10b | L11 | Hybrids, continued, one part per limitation task (`docs/studies/S10b.md`; predictions written before each part's runs). Part 1 (L11.1): can imitation → PPO get fast without losing unseen roads? S10's own imitation → PPO runs again with the expert's frames kept in PPO's loss (`ppo.keep_frames`, λ from a pilot on seeds 40–42), and S13's ten-road imitation handed to PPO on the ten roads; seeds 20–29, 10 M total experience; ΔQ on the 40 test roads against the handed-over network at the fast, the validation and the last pick; F1–F4. Part 2 (L11.2): why does PPO keep an imitation network but lose an evolved one? Part A, nothing trained: S10's 20 PPO-hybrid hand-overs driven with practice noise σ 0.5, 0.2, 0.1 and moved by PPO's typical first step in random directions; part B: both PPO hybrids again with σ₀ 0.1 (`low_noise`) and with a 5-update critic warm-up (`ppo.critic_warmup`, ADR-141), seeds 20–29, paired with S10's runs; N1–N5, three explanations E1–E3, the tuned second stage by S9c's validation rule. Part 3 (L11.3, `scripts/study_s10b_part3.py`): does evolving first rescue PPO where PPO alone fails? Both PPO from random weights and S10's GA → PPO again under a reward paid only for finishing sooner (`reward.finish_only`, ADR-142, γ 0.999), the hybrid with σ₀ 0.1 and the 5-update critic warm-up, seeds 20–29, paired with S10's runs; T1–T3. Part 4 (L11.4, `scripts/study_s10b_part4.py`): is the expert hard to copy because it sees more, or because its pedal is sharper? The expert dataset's 39,338 states labelled four ways (the expert, the expert with a soft pedal, S10's GA network of each seed, that network with a sharpened pedal), each cloned by S10's imitation config, seeds 20–29 (40 clones, 100 epochs); the unexplained share U and a nearest-neighbour floor per action; I1–I3 |
| S11 | 12 | Which methods generalise and stay robust, and what does that teach about AI? (Generalisation done, task 12.1: `docs/studies/S11.md`; nine methods and four hybrids on 40 generated roads, `tracks/generated/`, ADR-092. Imitation generalises best; on roads with familiar bends seven of nine methods do worse than one hand-wired neuron, and bends much sharper than in training stop every method. Those roads are no longer unseen. Robustness: S12) |
| S11d | L5 | Do smoothness and steering reversals tell the same story? (Done, limitation L5.4: `docs/studies/S11d.md`, ADR-113; S11's 130 networks at S11b's validation picks took the exam again, nothing trained. Related but not the same, ρ 0.53: 91 of 360 pairs that tie on smoothness differ at least twofold in reversals; PPO moves the wheel clearly more than the GA, on reversals the two are not clearly apart; imitation and DAgger are the calmest. J1 to J3 hold, J4 fails. Post hoc: 70 % of reversals come with a ray reading that jumps by more than 10 m, and students inherit their teacher's chatter) |
| S11b | L5 | Does choosing a run's checkpoint on separate validation roads pick networks that drive unseen roads better? (Done, limitation L5.2: `docs/studies/S11b.md`, ADR-109; S11's 130 runs re-read, nothing trained; every checkpoint driven on the 8 roads of `tracks/validation/`, the picks on the 40 test roads of `tracks/test/` and the 23 circuits. The training rule ties for the top in 110 of 119 lapping runs, the validation rule in 1; within a run V ranks networks as the test roads do, median ρ 0.96; over the 90 runs from scratch the validation pick drives the test roads further, median +0.038, clear; not more so on tight roads, and on the circuits +0.018, not clear; about three times the selection steps) |
| S13 | L5 | Do several training roads change the order of the methods, or teach the general rule? (Done, limitation L5.1c: `docs/studies/S13.md`; the 9 methods from scratch of S11 trained again, seed for seed, on the 10 roads of `tracks/training/`, each pair starting from the same network; validation picks on the 40 test roads of `tracks/test/` and the 23 circuits. 8 of 9 methods drive further (7 clearly), mostly on tight roads, and 8 of 9 are less one-sided; plain imitation alone loses (−0.151, clear), DAgger gains most (+0.341, every test road in 6 of 10 seeds); imitation's lead does not survive: with 10 roads it is clearly behind NEAT and PPO. M1, M3, M4, M5 hold, M2 and M6 fail) |
| S12 | 12 | Which methods still drive when the world changes: noisy distance sensors, another car, odd starts? (S12 done, task 12.2: `docs/studies/S12.md`, ADR-093; S11's networks on the training loop, nothing trained. Imitation copes best with noise and other drag, because it reacts to its speed; its lead with less grip is not clear against random search and ES; PPO, ES and REINFORCE cope best with odd starts; the hand-wired neuron is worst with noise and best from odd starts. Within a method, sturdier networks also generalise better) |
| FINAL | 12 | The central question, from all studies (task 12.5, `docs/studies/FINAL.md`, ADR-096): the feedback, not the network, decided what each car learned. A teacher's labels gave the cheapest and most general drivers within what the teacher showed; scores and rewards found what they paid for on the one training loop; when to stop mattered as much as which method. Only the scorecard of S11's and S12's same networks compares all nine methods; every other number keeps its study's label |

Reports go in `docs/studies/<ID>.md` using the template in `WORKFLOW.md` §4.
