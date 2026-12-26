# Study S8a — Evolution Strategies against the genetic algorithm at an equal budget

> **Repeated (2026-12-26):** [Study S8c](S8c.md) (limitation L9.1) asks this study's ES-against-GA question again on the ten training roads, picked on validation roads; see it for the results.

> **Tested (2026-12-26):** [Study S8d](S8d.md) (limitation L9.5) measures the flatness this study's G1 explanation assumes and tests whether it predicts generalisation.

> **Tuned (2026-12-26):** [Study S8f](S8f.md) (limitation L9.3) tunes the ES settings this study took from a two-seed pilot (σ, η, weight decay) on five seeds and the validation roads.

Task 9A.3 (ADR-075), Phase 9A. The question, the measures, the checkpoint rule, every
hypothesis's pass/fail rule and the rule that picks the failure were written in the task 9A.3
Brief on 2026-12-08, **before any S8a run**. Every number comes from
[`S8a_results.json`](S8a_results.json), written by `scripts/study_s8a.py`; the same bytes come out
on every analysis of the same runs. Two parts of that file were added **after** the verdicts were
known, because the pre-stated failure pick turned out not to fail on the training loop; they are
under keys starting `post_hoc_` and every number from them below is marked *(post hoc)*.

## Question and hypotheses

Both learners see exactly the same feedback: one fitness number per network, the mean over the
Driving Exam's 10 starts on `train_loop_01` of progress plus a time bonus. They differ in **what
they do with it**:

| Method | What it does with the scores | Per generation |
|---|---|---|
| genetic algorithm (GA) | *selects*: keeps the best 2 networks unchanged, breeds 48 children from tournament winners (crossover, mutation) | 50 networks |
| Evolution Strategies (ES) | *estimates a direction*: nudges one network θ (the centre) 50 ways, weights each nudge by its rank, and steps θ up the average with Adam | 50 nudges + the centre = 51 networks |

Symbols (S7's, ADR-070, ADR-071):
- **E**, environment steps: car-steps the learner's own networks drove while training. With no teacher, E is all of the experience.
- **T**: the share of the training loop's 10 exam starts a checkpoint finishes (2 laps).
- **P**: the median progress over the 40 held-out episodes (share of 2 laps). **C**: the held-out completion rate.
- **E_lap**: E at the first examined checkpoint with T = 1 (never: ∞). Compared on log10, a run that never laps counting as 10 × the budget (log10 4 × 10⁸ = 8.602). A difference of −0.301 means "half the steps".
- **The rule** (the checkpoint reported): the highest T, then the highest training median progress, then the earliest. It reads no held-out number. The last checkpoint is the secondary one.
- **F_c(g)**: the fitness of ES's centre in generation g; **the drop**: the best centre's F_c minus the median F_c of the run's last 10 generations.

Method against method is **unpaired**: median(a) − median(b), each arm's 10 seeds resampled on their own. Two checkpoints of one run are **paired** by seed. So are the two ES arms: with the same seed they start from the same θ₀ and draw the same nudges (common random numbers), so only η differs. Bootstrap 95 % intervals, 10,000 resamples, seed 2026. "Supported" needs the expected sign **and** an interval that excludes 0. "ES" in the hypotheses is the shipped arm, η 0.05.

| | Hypothesis, as written before any run | Rule |
|---|---|---|
| L1 | ES laps the training loop with less experience than the GA | median log10 E_lap(ES) − median log10 E_lap(GA) < 0 |
| Q1 | At the end of the budget the GA's network finishes more training starts than ES's centre (nothing keeps ES's best) | median T_last(GA) − median T_last(ES) > 0 |
| G1 | ES generalises better than the GA (its centre is pushed to drive well even when nudged) | median P(ES) − median P(GA) > 0, at the rule's checkpoint |
| R1 | For ES the rule's checkpoint beats the last on held-out tracks | paired P(rule) − P(last) > 0 |
| R2 | … and for the GA (S7's R2 again, on fresh seeds) | the same |
| E1 | The smaller step η 0.02 keeps more of its best centre | paired drop(η 0.05) − drop(η 0.02) > 0 |

The priors, also written before the runs: the 9A.2 pilot's seed 91 lapped at 2.3 M steps (η 0.05) and its seed 90 never did within 10 M; S7's GA (seeds 10–19) had a median E_lap of 6.65 M, P 0.199 at the rule and 0.110 at the last, and T 1.0 at the last. L1 and E1 were expected, Q1 and R2 likely; G1 was a real question.

## What changed versus what was held fixed

The variable is **what the learner does with the scores**, and with it the learner. Each arm is its shipped config with exactly the listed changes (a test checks this):

| Arm | Config | Changes | Budget | Examined |
|---|---|---|---|---|
| `es` | `configs/es.yaml` (N 50, σ 0.05, antithetic pairs, centered ranks, Adam η 0.05) | no generation limit | 40 M E | at every better centre and the log schedule, median 37.5 times |
| `es_lr02` | the same | `optimizer.learning_rate: 0.02` | 40 M E | the same, median 27.5 times |
| `ga` | `configs/ga.yaml` (N 50, elite 2, tournaments of 3, crossover 0.5, mutation p 0.02, σ 0.05) | no generation limit | 40 M E | at every new best and the log schedule, median 26 times |

Held fixed in every arm: the network [7, 16, 16, 2] (tanh/tanh, Xavier initialisation); observation, action and physics v1; exam v1; the training track `train_loop_01` and the exam's own 10 starts as the fitness's starts; the fitness formula (`time_bonus`); fresh seeds 20–29 (S6 used 0–9, S7 10–19, the pilot 90–91).

Not equal, by design: ES spends 51 networks' drives per generation against the GA's 50, which the step budget counts; and the methods' exam schedules differ (every improvement), so their selection steps are reported.

## Setup

- **Code:** `scripts/study_s8a.py` trains the arms and runs the analysis. It reads every checkpoint through `experiment/compare.py`, exactly as Experiment → Compare methods does. It reuses S7's statistics helpers and the S7 follow-up's failure replay (`inspect_failure`), loaded unchanged.
- **Training:** `uv run python scripts/study_s8a.py --train --only-train --workers 11`, 2026-12-08, 01:07–03:20 UTC (**2 h 13 min**). There were 11 processes, each with one BLAS thread, on an i5-13420H, from commit `9ed6bdc` plus the uncommitted study script (`git_dirty: true`; no learner code differed). The 10 GA runs and ES seed 20 ran in the first wave, the other ES runs in the second, and 8 of the η 0.02 runs in a third with only 8 processes, so their training times are shorter (see Budgets).
- **Runs:** 30 runs (10 per arm) and 12 baselines (random networks 0–9, the hand-wired neuron, the scripted expert), every one tagged `"study": "S8a"`. All completed; `nd db check`: "the database matches the folders (505 runs)", and the mirror lists the same 42 S8a runs as the folders.
- **Analysis:** `uv run --with matplotlib python scripts/study_s8a.py --figures`, run twice: byte-identical `S8a_results.json` (SHA-256 `a597e52a…`). Both replayed drives end with the same status and steps as their exam cards.
- **Random search** is shown from S7 (seeds 10–19, the same config, budget and exam), not trained again (ADR-075 D5A).

## Results

### Every arm at the rule's checkpoint and at the last (median [IQR] over seeds 20–29)

| Arm | E_lap (seeds lapping) | Rule's generation | Training lap L, rule → last (s) | P at the rule | C at the rule | P at the last | C at the last | T at the last |
|---|---|---|---|---|---|---|---|---|
| ES (η 0.05) | **7.49 M** (10/10) | 24 [13, 33] | 37.2 → **28.5** | **0.254** [0.230, 0.695] | 0.250 [0.231, 0.250] | 0.237 [0.161, 0.297] | 0.250 [0.013, 0.250] | 1.00 (10/10) |
| ES (η 0.02) | 5.89 M (10/10) | 21 [14, 32] | 40.1 → 32.3 | 0.230 [0.186, 0.369] | 0.037 [0.000, 0.100] | 0.160 [0.135, 0.230] | 0.000 | 1.00 (10/10) |
| GA | **4.26 M** (10/10) | 11 [8, 13] | 37.6 → 31.6 | **0.147** [0.130, 0.193] | 0.225 [0.050, 0.250] | 0.111 [0.105, 0.120] | 0.000 | 1.00 (10/10) |
| random search (S7, seeds 10–19) | 2.33 M (10/10) | – | – | 0.128 [0.111, 0.165] | 0.037 | 0.127 | 0.013 | 1.00 |
| random network (10 seeds) | – | – | – | 0.0001 | 0.00 | – | – | T 0.00 |
| hand-wired neuron | – | – | – | 0.234 | 0.25 | – | – | T 1.00 |
| scripted expert | – | – | – | 1.000 | 1.00 | – | – | T 1.00 |

As in S7, the rule's checkpoint is every run's first lapping checkpoint: once a checkpoint finishes all 10 starts, its training progress is 1 too, and "earliest" breaks the tie.

![E_lap and held-out progress per seed](figures/S8a_seeds.png)

- **Left:** the GA laps first in most seeds (1.1–6.6 M), ES later and more spread out (1.4–16.3 M at η 0.05, 2.4–15.9 M at η 0.02). Every run of every arm lapped well inside the budget.
- **Right:** the GA's seeds sit together at 0.09–0.34, below or near the hand-wired neuron. ES's seeds split: six at 0.11–0.26 and four at 0.67–1.0 (η 0.05), two at 0.75 and 0.91 (η 0.02).

Which held-out tracks the networks finish (seeds with C > 0 on the track, rule's checkpoint → last):

| Arm | `sweeper_01` | `monza_ccw` | `train_loop_01_mirror` | `hairpins_01` |
|---|---|---|---|---|
| ES (η 0.05) | 5 → 3 | 1 → 1 | 5 → 6 | 0 → 0 |
| ES (η 0.02) | 1 → 1 | 0 → 0 | 5 → 4 | 0 → 0 |
| GA | 1 → 0 | 0 → 0 | 7 → 2 | 0 → 0 |

No network finished a hairpin drive, as in S7.

### Budgets (median over seeds)

| Arm | Whole run: E | Generations | Training time | At the rule's checkpoint: E | Training time | Selection steps S | Exams | Exam time |
|---|---|---|---|---|---|---|---|---|
| ES (η 0.05) | 40.5 M | 60 | 2,630 s | 7.49 M | 510 s | 432 k | 37.5 | 284 s |
| ES (η 0.02) | 40.4 M | 58.5 | 1,889 s ¹ | 5.89 M | 361 s | 369 k | 27.5 | 190 s ¹ |
| GA | 40.3 M | 47 | 2,641 s | 4.26 M | 315 s | 538 k | 26 | 318 s |

No arm read demonstration frames or asked teacher queries (D = Q = 0). ¹ Most η 0.02 runs trained in the last wave beside 7 others instead of 10, so their times are not comparable. ES (η 0.05) and the GA trained under the same load and took the same time per step.

**ES fits more generations into the same steps** (60 against 47): 40.5 M / (60 × 510) ≈ 1,320 car-steps per drive against the GA's 40.3 M / (47 × 500) ≈ 1,720. Most of the difference is in the slow start: ES spent a median of 24 generations before its first lap, the GA 11, and before the first lap most drives end early and cost few steps.

### What each seed would score if training stopped there

![T and P against environment steps](figures/S8a_curves.png)

Each line holds a seed's latest examined score (median and IQR band over the seeds).
- **Left, training completion T:** the GA's median reaches 1 at about 4.4 M steps, ES's at about 8–10 M.
- **Right, held-out P:** the GA climbs to about 0.15–0.25 by 1–2 M steps and then drifts down to 0.11. ES stays below the GA until about 5–8 M steps, peaks around 10 M (median near 0.4, IQR up to 0.7) and settles at about 0.2 by 40 M. From about 8.5 M steps to the end of the budget, ES's median is above the GA's. This was observed, not tested.

### Each method's own metric, in its own panel

![ES's centre fitness per generation and the GA's best fitness so far](figures/S8a_native.png)

These are training-track fitness values, each method's own metric. They are not compared across methods (protocol rule 3). The GA's line is the best network so far, which cannot fall (its elite is kept). ES's line is the centre itself, generation by generation, and it can fall:
- Its best centres reach 1.36 [1.35, 1.37] at η 0.05 and 1.30 [1.23, 1.31] at η 0.02, mostly at the very end: the best centre is the last generation's in 8 of 10 runs at η 0.05 and 6 of 10 at η 0.02.
- At η 0.05, |θ| grew from 5.44 to 10.35 (median), at η 0.02 to 6.30.
- *(post hoc, `post_hoc_centre_stability`)* After the first centre that finished all 10 starts, 8.8 % of the later generations' centres did not (η 0.05; 12.5 % at η 0.02). The largest fall of the centre's fitness from one generation to the next has a median of 0.67 [0.44, 0.85] at η 0.05 and 0.21 [0.08, 0.43] at η 0.02, up to 1.05 in one generation.

### The hypotheses, as written

| | Result | Supported? |
|---|---|---|
| L1 | log10 E_lap(ES) − log10 E_lap(GA): **+0.245 [+0.068, +0.548]**. ES needed 10^0.245 = **1.76 times** the GA's steps (interval 1.17 to 3.5 times). | **No** (the opposite sign, interval excludes 0) |
| Q1 | T_last(GA) − T_last(ES): +0.000 [+0.000, +0.000]. Every last checkpoint of both arms finishes all 10 training starts. | **No** |
| G1 | P(ES) − P(GA) at the rule: **+0.107 [+0.034, +0.562]** | **Yes** |
| R1 | ES, P(rule) − P(last): +0.100 [−0.200, +0.440]; positive in 6 of 10 seeds | **No** (expected sign, interval includes 0) |
| R2 | GA, P(rule) − P(last): **+0.036 [+0.005, +0.101]**; positive in 8 of 10 seeds | **Yes** |
| E1 | drop(η 0.05) − drop(η 0.02): **−0.016 [−0.034, −0.002]**; drops 0.009 [0.007, 0.015] and 0.034 [0.019, 0.041] | **No** (the opposite sign, interval excludes 0) |

Two predictions came out the other way round: the GA laps sooner (L1), and the smaller step loses slightly *more* of its best by the end (E1). The pilot's warning, a centre falling far right after its best, did not show up at the end of these longer runs. It shows up in the middle (post hoc, above), where the drop does not look.

## What each method's way of using the score made easy, and what it made hard

**The GA: keep the best, breed from the winners.**
- *Easy: finding the first lap.* A single lucky network that finishes every start is kept by the elite and bred from at once, so the whole population moves to it. The GA lapped first (median 4.26 M steps, every seed by 6.6 M), and its spread was the smallest.
- *Easy: never losing what it found.* Its best network cannot get worse, so its last checkpoint finishes every training start (as does ES's), and its training lap falls steadily to 31.6 s.
- *Hard: generality.* What it keeps is what scored best on the 10 scored starts, and that is what transfers least: P 0.147 at the first lap, the lowest of the three arms, falling to 0.111 at the last (R2: generality is lost late, again). At the last checkpoint only 2 seeds finish any held-out drive, all on the mirror image of the training loop.

**ES: estimate the slope from 50 nudges, step the centre uphill.**
- *Hard: getting started.* While every nudge crashes in nearly the same place, the ranks of their fitness say little, and the estimated slope is mostly noise. The centre's fitness stayed near 0.15 for the first 1–2 M steps in most seeds (figure above), and ES needed 1.76 times the GA's steps to lap (L1, the reverse of the prediction).
- *Hard: holding on.* Nothing keeps the best centre. A step can carry the centre off a good region: its fitness fell by up to 1.05 in one generation, and 9 % of the centres after the first lapping one failed a training start *(post hoc)*. Its held-out P swings both ways between checkpoints (seed 23: 0.25 at the first lap, 1.0 at the last; seed 28: 1.0 → 0.23), so "stop at the first lap" is not reliably better for ES (R1 not supported).
- *Easy: generality, by these numbers.* At its first lap, ES's median held-out P is 0.107 above the GA's (G1, supported). Its networks finish the sweeper in 5 seeds (the GA's in 1) and Monza in 1 (the GA's in none). Its last checkpoints stay above the GA's (0.237 against 0.111, descriptive) while driving the training loop fastest (28.5 s).
- *Why that might be (an explanation, not tested):* ES climbs the *average* fitness of a cloud of networks around θ, so a centre whose small nudges still drive well scores higher than one sitting on a narrow peak. A network that still drives when its weights move a little may also still drive when the road changes a little. The GA rewards one network's score, however narrow its peak.
- *Unclear: the step size.* η 0.02 lapped a little sooner (5.89 M), ended slower (32.3 s) and less general (0.230, then 0.160), and its last-10 drop was slightly larger (E1 reversed). Its biggest single falls were smaller (post hoc). Neither setting was steady: the larger step makes bigger jumps, the smaller one more frequent small slips.

## Failure analysis

### The pre-stated pick: no failure on the training loop

The rule written before the runs picks the ES (η 0.05) run with the largest drop: **seed 28**, run `20261208-015727-es-s8a-es-s28`. It ran 100 generations (40.4 M steps). Its best centre came in generation 94 (F_c 1.291), and generation 100's centre scored 1.206, a drop of 0.050. Its last checkpoint's worst training-loop drive (start 1, index 0, the 0 m mark, centred) **finished**: 2,054 steps, the same as its exam card. The best centre finished the same start in 1,963 steps. The Network view at the drive's last second shows the car on a straight at 24 m/s with no neuron of hidden layer 1 and 2 of 16 in hidden layer 2 saturated. The largest drop of all 10 runs is a 5 % slip in driving time (2,054 against 1,963 steps for two laps), not a failure. That is itself a result: the pilot's "centre collapses after its best" did not happen at the end of any S8a run.

### A real failure in the same run *(post hoc)*

Seed 28 shows the starkest loss of generality in the study (R1's per-seed numbers): its rule checkpoint, **generation 72**, finishes every held-out drive except the hairpins (P = 1.0, Monza and the sweeper complete). Its last checkpoint, **generation 100**, reaches P 0.232. The track whose median progress fell most is **`sweeper_01`** (1.0 → 0.218). Its worst drive at generation 100 is **start 5** (index 4: the 684.5 m mark, centred, at rest). It **crashed after 284 steps (9.5 s)**, having covered 170 m (9.9 % of two laps). The replay matches the exam card exactly.

Where: the drive survives a 30 m left-hander and a straight, then goes off at 854.7 m, at the exit of the next left-hander. Over the 50 m before the end, the tightest radius is **27.4 m** (at 816.7 m). The grip limit (sideways acceleration v²/R ≤ 9 m/s²) allows at most √(9 × 27.4) = **15.7 m/s** there.

| | Rays far-left … far-right (m) | Speed | Heading error | Network steer, throttle | Expert steer, throttle |
|---|---|---|---|---|---|
| 1 s before (step 254) | 5.7, 38.4, 17.4, 10.7, 8.4 | 20.5 m/s | −12.8° (pointing right of the road) | −0.77, +0.41 | −0.23, **−1.00** |
| 0.5 s before (step 269) | 14.3, 40.4, 10.7, 6.5, 5.3 | 21.2 m/s | −20.2° | −0.69, +0.50 | −0.31, **−1.00** |
| last step (283) | 20.4, 50.0, 2.7, 1.4, 1.2 | 22.5 m/s | −25.1° | −0.60, +0.71 | −0.33, **−1.00** |

- **The network steers hard left, but it is going too fast to turn.** At 21 m/s the grip allows a radius of no less than 21.2² / 9 ≈ 50 m, while the road bends at 27–30 m. However hard it steers, the car slides to the outside: the heading error grows from −13° to −25° and the right-hand rays close from 8.4 m to 1.2 m. The expert, asked about the same states, steers less (about a third left) and **brakes fully** from at least 1 s before the end. The network keeps the throttle open (0.41 → 0.71) and speeds up from 20.5 to 22.5 m/s.
- **What the Network view shows at step 269** (`inspect_failure`, the numbers the views draw):
  - *Saturation:* 2 of 16 neurons in hidden layer 1 and 5 of 16 in hidden layer 2 are beyond ±0.95. In the drive the pre-stated pick examined (a straight on the training loop), hidden layer 1 had none and hidden layer 2 two.
  - *The steering output's receipt* (Steer selected): z = −0.851 with a bias of −0.001. Hidden-2 neuron 7 (a = −0.999, weight 1.254) gives **−1.252**, and neuron 15 (a = −0.994, weight 0.859) gives **−0.853**. Neuron 8 pushes back (+0.485). Then tanh(−0.851) = −0.691, the steer in the table. The two largest contributions come from saturated neurons, so the steering here is mostly "both neurons at full lock". The JSON numbers neurons from 0, as the app does.
  - *Sensitivities* (the "s" labels on the rays): d steer / d ray is +0.68 for the −30° ray and −0.16 for the −60° ray, and +0.45 for the speed input. As the right-hand rays shrink, the steering moves only a little, and with saturated neurons there is little room left.
- **Why (an interpretation, not tested):** between generations 72 and 100 the centre learned to drive the training loop faster (lap 43.6 s → 33.2 s) by carrying more speed. The score rewards exactly that, on the 10 scored starts, and the loop has no 27 m bend taken at that speed from that approach. From the same sweeper start, generation 72 finished, never faster than 20.7 m/s and 17.0 m/s on average. What the fitness bought on the loop, a later lift and more throttle, is what crashes it on the sweeper. The weights also grew (|θ| 10.35 at the end for η 0.05), which pushes tanh neurons towards their limits, consistent with the saturated neurons above.

To see it yourself:
1. Start both servers and open Experiment → **Timeline** (the All layout shows all three views).
2. Choose the run `20261208-015727-es-s8a-es-s28` and move the checkpoint slider to unit 100.
3. Choose the track `sweeper_01` and select **Car 5**.
4. Press Step 269 times. The HUD should read steer −0.69, throttle 0.50, about 76 km/h.
5. In the Network view, choose "Lines show: Flow" and click **Steer** to see its receipt. Then move the slider to unit 72 and replay: the same car finishes.

No run of any arm failed to lap the training loop, so there is no "never lapped" case (`never_lapped` is empty).

## Conclusion

Only what the evidence supports:

- **Selection laps first (L1, the reverse of the hypothesis).** At an equal budget of environment steps, the GA found a network that finishes all 10 training starts after a median of 4.26 M steps, and ES after 7.49 M: 1.76 times as many (interval 1.17–3.5 on the ratio of medians). Every run of both lapped.
- **Both end with a network that finishes the training loop (Q1 not supported).** ES's centre is not protected by an elite, yet every last centre finished all 10 starts. It did lose them in about 9 % of generations along the way *(post hoc)*.
- **ES's networks generalise better than the GA's at the first lap (G1, supported):** held-out P 0.254 against 0.147, +0.107 [+0.034, +0.562]. The interval is wide because ES's seeds fall into two groups, four near the expert and six near the GA. At the last checkpoint the difference has the same sign (0.237 against 0.111), not tested.
- **Stopping at the first lap helps the GA (R2, supported again, +0.036) but not clearly ES (R1, +0.100 [−0.200, +0.440]).** ES's held-out score moves both ways after the first lap.
- **The smaller step did not keep more of its best (E1, reversed but small: −0.016).** At the end both step sizes held their best centres within 0.01–0.04. The pilot's dramatic late fall was not repeated over 40 M steps.
- **Uncertainty:** ten seeds per arm, one training track, one budget, the exam's own 10 starts as the fitness starts, and one setting of each method (the GA's shipped defaults; ES's from a weak two-seed pilot). G1 rests on ES's two-group spread, and moving one ES seed between the groups would move its median a lot. The ES arms were examined slightly more often (37.5 against 26 times), which gives the rule more checkpoints to choose from. Random search comes from other seeds (S7). The step-hold curve "ES above the GA from about 8.5 M steps on" was observed, not tested.

### What the next study should change

- **Measure robustness to nudges directly:** score each reported network's mean fitness under small weight noise (the flatness ES is thought to seek) and test whether it predicts held-out P. That would turn G1's explanation into a hypothesis.
- **A hybrid** (Phase 11): the GA's fast first lap and elitism, then ES steps from the GA's champion.
- **Keep the best ES centre** (an elite of one, or evaluate the updated centre), and compare its held-out P with the plain centre's on the same seeds.
- **A non-saturating checkpoint rule** (S7's lesson again): the rule still stops at the first lap, and for ES that is not reliably the best place.

## What this teaches about AI

The same score, one number per drive, can be used in two ways. Keeping the winners finds a working driver fastest, and never loses it, but what it keeps is shaped to the exact test it was scored on. Averaging many small variations into a direction starts slowly, because when every variation fails the same way there is no direction to read, and it can step off what it found. But it moves towards drivers that still work when slightly changed, and on these seeds those drivers also did better on roads they had never seen. Both still learned to go faster on their own track at the cost of other tracks: a score that only measures one track teaches that track.

## Run IDs

All under `runs/` (local, never committed), each with `"study": "S8a"` in `meta.json`.

| Arm | Seed: run ID |
|---|---|
| `es` | 20: `20261208-010855-es-s8a-es-s20`, 21: `20261208-015532-es-s8a-es-s21`, 22: `20261208-015607-es-s8a-es-s22`, 23: `20261208-015638-es-s8a-es-s23`, 24: `20261208-015646-es-s8a-es-s24`, 25: `20261208-015647-es-s8a-es-s25`, 26: `20261208-015702-es-s8a-es-s26`, 27: `20261208-015718-es-s8a-es-s27`, 28: `20261208-015727-es-s8a-es-s28`, 29: `20261208-015811-es-s8a-es-s29` |
| `es_lr02` | 20: `20261208-015815-es-s8a-es_lr02-s20`, 21: `20261208-015919-es-s8a-es_lr02-s21`, 22: `20261208-024324-es-s8a-es_lr02-s22`, 23: `20261208-024353-es-s8a-es_lr02-s23`, 24: `20261208-024455-es-s8a-es_lr02-s24`, 25: `20261208-024500-es-s8a-es_lr02-s25`, 26: `20261208-024508-es-s8a-es_lr02-s26`, 27: `20261208-024605-es-s8a-es_lr02-s27`, 28: `20261208-024646-es-s8a-es_lr02-s28`, 29: `20261208-024713-es-s8a-es_lr02-s29` |
| `ga` | 20–29: `20261208-010747-ga-s8a-ga-s<seed>` (for example seed 20: `20261208-010747-ga-s8a-ga-s20`) |
| baselines | `20261208-010747-random_network-baseline-s0`, `20261208-010820-random_network-baseline-s1`, `20261208-010822-random_network-baseline-s2`, `20261208-010823-random_network-baseline-s3`, `20261208-010824-random_network-baseline-s4`, `20261208-010824-random_network-baseline-s5`, `20261208-010825-random_network-baseline-s6`, `20261208-010826-random_network-baseline-s7`, `20261208-010826-random_network-baseline-s8`, `20261208-010827-random_network-baseline-s9`, `20261208-010827-hand_neuron-baseline`, `20261208-010838-scripted_expert-baseline` |

*2026-12-21 (limitation L7.1):* [S6b](S6b.md) reuses this study's GA runs (seeds 20–29) as its one-road, fixed-start arm, read on a common schedule (every second generation's champion on the validation roads); V computed there for 57 of these checkpoints equals the stored validation exactly.
