# Study S8b — Fixed against evolving topology, including network size

> **Repeated (2026-12-26):** [Study S8c](S8c.md) (limitation L9.1) asks this study's growth question again on the ten training roads, where a minimal network may not lap; see it for the results.

> **Tuned (2026-12-26):** [Study S8e](S8e.md) (limitation L9.2) tunes the species settings this study ran untuned, including 150 genomes.

Task 9B.6 (ADR-082), Phase 9B. The question, the arms, the measures, the checkpoint rules, every
hypothesis's pass/fail rule and the rule that picks the failure were written in the task 9B.6
Brief on 2026-12-08, **before any S8b run**. One probe ran before the Brief: 3 generations of the
reused GA (seed 20), to check that the reuse was valid, and 8 generations of each new arm (seed 20,
no exams, training fitness only), to time the arms; its numbers are stated as priors. Every number
below comes from [`S8b_results.json`](S8b_results.json), written by `scripts/study_s8b.py`, and
the same bytes come out on every analysis of the same runs. Nothing here is post hoc unless it is
marked *(descriptive)*: such numbers were planned as descriptions, with no hypothesis attached.

## Question and hypotheses

NEAT (tasks 9B.1–9B.5) starts every network as small as it can be, 7 inputs wired straight to 2
outputs, and lets mutations add neurons and wires that selection keeps. The GA (task 7.5) fixes
a shape first, [7, 16, 16, 2], and evolves only its weights. A difference between the two could come
from three things at once: the structure grows, the size differs, and the algorithm differs. So
S8b has four arms, each comparison changing one thing:

| Arm | What evolves | Network | Runs |
|---|---|---|---|
| `neat` | weights **and structure** (`configs/neat.yaml`, N 50) | starts 7 → 2, K = 16, may grow | new, seeds 20–29 |
| `neat_fixed` | weights only, with NEAT's machinery (species, crossover, its mutation) | 7 → 2 for ever (add-neuron and add-wire rates 0) | new, seeds 20–29 |
| `ga_small` | weights only, the GA | [7, 2], K = 16; mutation rate 0.5425 | new, seeds 20–29 |
| `ga` | weights only, the GA (`configs/ga.yaml`) | [7, 16, 16, 2], K = 434 | **S8a's runs**, seeds 20–29 |

- `neat` against `neat_fixed`: only whether structure can grow (a *structural control*).
- `ga_small` against `ga`: only the size, under one algorithm. The small GA's mutation rate keeps the
  GA's ≈ 8.7 moved genes per child (0.02 × 434 / 16 = 0.5425). With the shipped 0.02 about 36 % of
  each generation would be exact copies of a parent.
- `neat` against `ga`: the two approaches as shipped.

Symbols (S7's and S8a's, ADR-070, ADR-071, ADR-075):
- **E**, environment steps: the car-steps the learner's own networks drove while training. With no teacher, E is all of the experience.
- **T**: the share of the training loop's 10 exam starts a checkpoint finishes (2 laps). **P**: the median progress over the 40 held-out episodes (share of 2 laps). **C**: the held-out completion rate.
- **E_lap**: E at the first examined checkpoint with T = 1, compared on log10, with a run that never laps counting as 10 × the budget.
- **L**, the training lap: the exam card's median best lap on `train_loop_01`, over its finished drives (92 s, the time limit, if none finished).
- **K**, network size: the weights plus biases of the checkpoint's network (NEAT: enabled wires + hidden neurons + outputs). **H**: its hidden neurons.
- **The rule** (the checkpoint reported, as in S7 and S8a): the highest T, then the highest training median progress, then the earliest. It reads no held-out number. The last checkpoint is the secondary one.

Method against method is **unpaired**, and two checkpoints of one run are **paired** by seed. `neat`
and `neat_fixed` are also **paired** by seed: with the same seed they start from the same 50
genomes and draw the same numbers until the first structural mutation. A test checks that their
generation-1 scores are identical, and in 4 of 10 seeds the two arms' rule checkpoints turned out
to be the very same network. Bootstrap 95 % intervals, 10,000 resamples, seed 2026. "Supported"
needs the expected sign **and** an interval that excludes 0.

| | Hypothesis, as written before any run | Rule |
|---|---|---|
| L1 | NEAT laps the training loop with less experience than the GA | median log10 E_lap(neat) − median log10 E_lap(ga) < 0 |
| C1 | NEAT complexifies: its last champion is larger than its start | median of K_last(neat) − 16 > 0 |
| T1 | Evolving topology ends with a faster training lap than the same algorithm on the fixed minimal network | paired L_last(neat_fixed) − L_last(neat) > 0 |
| G2 | Evolving topology costs generality by the end | paired P_last(neat_fixed) − P_last(neat) > 0 |
| G1 | NEAT's networks generalise better than the GA's | median P_rule(neat) − median P_rule(ga) > 0 |
| Z1 | Size alone: the small GA generalises better than the large | median P_rule(ga_small) − median P_rule(ga) > 0 |
| R3 | NEAT loses generality late | paired P_rule(neat) − P_last(neat) > 0 |

C1, T1 and G2 read the **last** checkpoint, because NEAT's rule checkpoint is its first lap, which
comes before any structure can grow (ADR-082 D4A). The priors were also written before the runs.
9B.4a's NEAT runs lapped at 0.27 M and 0.79 M steps, with champions of K 18 and 23 after
30 generations and held-out P 0.10–0.14. S8a's GA had E_lap 4.26 M and P 0.147 at the rule and
0.111 at the last. The hand-wired neuron has P 0.234. In the probe, NEAT's champion stayed at K 16
for 8 generations. So L1 was expected, R3 likely, C1 uncertain, and T1, G2, G1 and Z1 were real
questions.

## What changed and what was held fixed

Held fixed in every arm: observation, action and physics v1; exam v1; the training track
`train_loop_01`, with the exam's own 10 starts as the fitness's starts; the fitness formula
(`time_bonus`); the budget of **40 M environment steps**, with no generation limit; and seeds 20–29.

| Arm | Config | Changes from the shipped config |
|---|---|---|
| `neat` | `configs/neat.yaml` | no generation limit, 40 M E |
| `neat_fixed` | `configs/neat.yaml` | the same, plus `mutation.add_node_rate: 0`, `mutation.add_connection_rate: 0` |
| `ga_small` | `configs/ga.yaml` | the same, plus `network.layer_sizes: [7, 2]`, `variation.mutation_rate: 0.5425` |
| `ga` | `configs/ga.yaml` | no generation limit, 40 M E (S8a's arm, unchanged) |

**The reused arm.** S8a's GA runs have the same config, seeds, budget, tracks, fitness and exam,
and the GA's code still gives the same numbers: 3 generations of seed 20 trained at this task's
HEAD equal S8a's run in every metric except wall-clock. Their results were known when the
hypotheses were written, which is why they are stated above as priors. Their wall-clock times come
from S8a's session, which had the same machine and the same 11-process load.

## Setup

- **Code:** `scripts/study_s8b.py` trains the new arms and runs the analysis. It reads every
  checkpoint through `experiment/compare.py`, exactly as Experiment → Compare methods does, and
  reads each checkpoint's network file for K and H. It reuses S7's statistics, S8a's E_lap and S7
  follow-up's bend finder, all loaded unchanged. The failure is replayed with `network_policy` and
  read with `explain/dag.py`, which gives the numbers the 9B.5 Network view shows for a DAG.
- **Training:** `uv run python scripts/study_s8b.py --train --only-train --workers 11`, on
  2026-12-08 from 17:09 to 19:26 IST (**2 h 17 min**). There were 11 processes, one BLAS thread
  each, on mains power, at commit `79ff71b` plus the uncommitted study script (`git_dirty: true`;
  no learner code differed).
- **Runs:** 30 new runs and 12 new baselines (random networks 0–9, the hand-wired neuron, the
  scripted expert), every one with `"study": "S8b"`, plus S8a's 10 GA runs. All completed.
  `nd db check`: "the database matches the folders (555 runs)". The mirror lists the same 42 S8b
  runs as the folders, and the 10 GA runs under S8a.
- **Analysis:** `uv run --with matplotlib python scripts/study_s8b.py --figures`, run twice: a
  byte-identical `S8b_results.json` (SHA-256 `6b53ce93…`). The failure's replay ends with the same
  status and steps as its exam card.
- **References:** ES from S8a (η 0.05, the same seeds, budget and exam) and random search from S7
  (seeds 10–19), both read from their results files.

## Results

### Every arm at the rule's checkpoint and at the last (median [IQR] over seeds 20–29)

| Arm | E_lap (seeds lapping) | Rule's generation | K at the rule → last | Hidden H at the last | Training lap L, rule → last (s) | P at the rule | P at the last | T at the last |
|---|---|---|---|---|---|---|---|---|
| NEAT (grows) | **0.74 M** (10/10) | 4 [3, 7] | 16 → **23** [21, 24] | 1.5 [1, 2] (9 seeds ≥ 1) | 37.7 → 29.6 [29.5, 29.8] | 0.143 [0.131, 0.266] | 0.109 [0.109, 0.121] | 1.00 |
| NEAT, structure off | 0.74 M (10/10) | 4 [4, 6] | 16 → 16 | 0 | 38.3 → **29.0** [28.9, 29.3] | 0.225 [0.157, 0.241] | 0.110 [0.107, 0.119] | 1.00 |
| GA [7, 2] | 1.18 M (10/10) | 6 [4, 8] | 16 → 16 | 0 | 39.8 → 30.2 [29.9, 30.6] | 0.146 [0.119, 0.235] | 0.109 [0.107, 0.110] | 1.00 |
| GA [7, 16, 16, 2] (S8a) | 4.26 M (10/10) | 11 [8, 13] | 434 → 434 | 32 | 37.6 → 31.6 [31.5, 33.1] | 0.147 [0.130, 0.193] | 0.111 [0.105, 0.120] | 1.00 |
| ES (S8a, reference) | 7.49 M (10/10) | – | 434 | 32 | – | 0.254 | 0.237 | 1.00 |
| random search (S7, other seeds) | 2.33 M (10/10) | – | 434 | 32 | – | 0.128 | 0.127 | 1.00 |
| hand-wired neuron | – | – | – | – | – | 0.234 | – | T 1.00 |
| scripted expert | – | – | – | – | – | 1.000 | – | T 1.00 |
| random network (10 seeds) | – | – | 434 | 32 | – | 0.0001 | – | T 0.00 |

![E_lap and held-out progress per seed](figures/S8b_seeds.png)

- **Left, steps to the first lap:** both NEAT arms lap at 0.15–3.0 M steps and the small GA at
  0.08–2.4 M. The large GA laps later, at 1.1–6.6 M. Every run of every arm lapped well inside
  the budget.
- **Right, held-out P at the first lap:** every arm's median sits at 0.14–0.15, except NEAT with
  structure off at 0.225 *(descriptive; no hypothesis compared these two at the rule)*. Seeds 25
  and 28 reach 0.754 in both NEAT arms, because in those seeds the two arms' rule checkpoints are
  the same 16-number network.

Which held-out tracks the networks finish (the number of seeds with C > 0 on the track, rule's
checkpoint → last):

| Arm | `sweeper_01` | `monza_ccw` | `train_loop_01_mirror` | `hairpins_01` |
|---|---|---|---|---|
| NEAT (grows) | 3 → 0 | 0 → 0 | 4 → 1 | 0 → 0 |
| NEAT, structure off | 2 → 0 | 0 → 0 | 6 → 2 | 0 → 0 |
| GA [7, 2] | 0 → 0 | 0 → 0 | 7 → 1 | 0 → 0 |
| GA [7, 16, 16, 2] | 1 → 0 | 0 → 0 | 7 → 2 | 0 → 0 |

No network of any arm finished a Monza or hairpin drive. By the last checkpoint, only the mirror
image of the training loop is still finished, in 1–2 seeds per arm.

### Network size

![Generality against size, and NEAT's champion size per generation](figures/S8b_size.png)

- **NEAT grows (C1).** The last champion has K 23 [21, 24]: 7 [5, 8.5] numbers more than its
  start. That is 1.5 [1, 2] hidden neurons, 5 [4, 6.75] new wires, and 0 [0, 0.75] wires switched
  off since the rule's checkpoint. Nine of ten seeds grew at least one neuron; seed 20 ended at 16.
  The right panel shows the growth is slow: the champion first leaves K = 16 between 0.4 M and
  13 M steps (median about 2 M; seed 20 never), mostly after the first lap.
- **How big it gets.** The largest champion of a run reached K 23.5 [22, 25], and the largest
  network in any generation had 4 [4, 5] hidden neurons. The trackers handed out 118.5 [113, 124]
  innovation numbers. The population's mean K at the end was 23.1 [22.6, 25.1]: the population
  grows along with its champion. Species: 5.5 [3, 8.5] at the end (1–15 over the runs), while the
  threshold swung over its whole range (0.3–3.0). NEAT with structure off kept 2 species at the end
  (1–4 over the runs) and its 14 starting innovations.
- **What grew** (seed by seed, the last champion's hidden neurons and what feeds them). Mostly
  single tanh neurons on one to five rays, the speed or the heading error, feeding steer or
  throttle. Seed 25's neuron 17 sits on the old speed → steer wire, which a split switched off.
  Seed 21 chains two neurons (heading error → 10 → 13 → steer, throttle). Every champion stayed at
  most 26 numbers, about 1/17 of the GA's 434.
- **Size against generality** *(descriptive)*: at the last checkpoint every arm sits at P ≈ 0.11
  whatever its size (left panel): 16, 20–26 and 434 numbers alike. Within NEAT, Spearman's rank
  correlation between K and P at the last is +0.47 over 10 seeds; P spans only 0.098–0.234 there.

### Budgets (median over seeds)

| Arm | Whole run: E | Generations | Training time | Training s per M steps | At the rule: E | Training time | Selection steps S | Exams | Exam time |
|---|---|---|---|---|---|---|---|---|---|
| NEAT (grows) | 40.2 M | 83 | 2,719 s | 67.6 | 0.74 M | 63 s | 420 k | 21.5 | 212 s |
| NEAT, structure off | 40.3 M | 79.5 | 2,675 s | 66.6 | 0.74 M | 65 s | 464 k | 24.5 | 230 s |
| GA [7, 2] | 40.4 M | 52 | 2,544 s | 63.1 | 1.18 M | 87 s | 536 k | 27 | 250 s |
| GA [7, 16, 16, 2] (S8a) | 40.3 M | 47 | 2,641 s | 65.3 | 4.26 M | 315 s | 538 k | 26 | 318 s |

No arm read demonstration frames or asked teacher queries (D = Q = 0). The time per environment
step is the same for every arm, within 7 %, under the same 11-process load. A 16-number network is
not cheaper to drive than a 434-number one, because the sensors and the physics, not the network,
dominate each step. NEAT fits more generations into the same steps (83 against 47) because its
drives end sooner: it laps earlier, so fewer early networks drive long crashing drives. The GA's
training time comes from S8a's session.

### What each seed would score if training stopped there

![T and P against environment steps](figures/S8b_curves.png)

- **Left, T:** the two NEAT arms reach T = 1 at about 0.6–0.8 M steps, the small GA at about
  1.3 M and the large GA at about 4.4 M.
- **Right, P:** every arm peaks early, at 0.2–0.3 between 0.3 M and 2 M steps, and then all four
  settle at the same 0.11–0.13 from about 3 M steps on, to the end of the budget.

### Each arm's own metric, in its own panel

![Best fitness so far, per arm](figures/S8b_native.png)

These are training-track fitness values, each arm's own metric, shown in separate panels and
never compared across methods (protocol rule 3). Every arm's best climbs to 1.2–1.35, which means
every start finished and the bonus comes from lap time. The NEAT panels pass 1 within 0.15–3 M
steps. The large GA climbs later and ends lower and more spread out (1.15–1.30).

### The hypotheses, as written

| | Result | Supported? |
|---|---|---|
| L1 | log10 E_lap(neat) − log10 E_lap(ga): **−0.762 [−1.023, −0.457]**. NEAT needed 10^−0.762 = **0.17 times** the GA's steps (5.8× fewer; interval 0.09 to 0.35 times). | **Yes** |
| C1 | K_last(neat) − 16: **+7 [+5, +8.5]**. Per seed: 0, 8, 7, 4, 8, 10, 6, 5, 7, 9. | **Yes** |
| T1 | L_last(neat_fixed) − L_last(neat): **−0.56 s [−0.86, −0.16]**. The fixed network ends **faster** in 9 of 10 seeds (29.0 against 29.6 s). | **No** (the opposite sign, interval excludes 0) |
| G2 | P_last(neat_fixed) − P_last(neat): +0.001 [−0.021, +0.009] | **No** (no clear difference) |
| G1 | P_rule(neat) − P_rule(ga): −0.005 [−0.064, +0.336] | **No** (no clear difference) |
| Z1 | P_rule(ga_small) − P_rule(ga): −0.001 [−0.064, +0.098] | **No** (no clear difference) |
| R3 | NEAT, P(rule) − P(last): **+0.036 [+0.007, +0.322]**; positive in 8 of 10 seeds | **Yes** |

## What each method's feedback made easy, and what it made hard

All four arms get the same feedback: one fitness number per network, the mean over the training
loop's 10 starts. What differs is what each one can change in response.

**NEAT, growing structure.**
- *Easy: the first lap.* Its networks start with 16 numbers, and on this loop a straight 7 → 2
  network can already lap. A population of tiny networks finds one that does in 0.74 M steps, 5.8×
  sooner than the GA (L1).
- *Easy: seeing what was learned.* What grew is a handful of named neurons. Each can be read in the
  Network view (9B.5) with its inputs and the outputs it feeds, which is something a 434-number
  network does not allow.
- *Hard: making growth pay.* Structure did grow (C1), but by the end the same algorithm without
  growth drove the loop 0.56 s faster (T1, reversed), and generalised no differently (G2). A new
  neuron starts as a tanh copy of an old wire. Until its weights are tuned it is a slightly worse
  network that the species mechanism protects. Growing NEAT kept 5.5 species at the end, against 2
  without growth, so more of its 50 seats went to protected newcomers, and fewer went to refining
  the best structure. *(An explanation, not tested.)*

**NEAT with structure off.**
- *Easy: polish.* All of evolution's effort went into 16 numbers. It ended with the fastest
  training lap of the four arms (29.0 s).
- *Hard: nothing it needed.* On this task the fixed linear network had all the capacity the
  fitness asked for.

**The GA, small and large.**
- *Size made the search easy or hard, not the result.* The same GA laps after a median of 1.18 M
  steps with 16 numbers and 4.26 M with 434 *(descriptive)*: there are fewer directions to search.
  Its last lap time and its generality ended about the same (Z1, and P 0.109 against 0.111 at the
  last).

**All four: generality is set by the score, not by the network.** Every arm's held-out P peaks
around the first lap and falls to about 0.11 by 40 M steps, whatever its size or whether it grows.
NEAT loses generality late (R3), as the GA did in S7 and S8a. That is below the hand-wired neuron
(0.234, a single hand-set neuron) and below ES (0.237). A small network is not automatically a general one:
it is general only if what it was pushed to fit generalises.

## Failure analysis

### The pre-stated pick: the most grown network

The rule written before the runs picks the `neat` last checkpoint with the most hidden neurons
(ties: the most parameters, then the lowest seed). That is **seed 25**, run
`20261208-122804-neat-s8b-neat-s25`, **unit 85**: H = 3, K = 26. Its training lap is 29.4 s, and
its rule checkpoint (unit 2, K = 16) lapped in 37.6 s. Between them it grew three neurons:

| Neuron | Fed by | Feeds |
|---|---|---|
| 12 | `ray_left`, `speed` | throttle |
| 16 | `ray_left`, `ray_centre` | steer |
| 17 | `speed` (the old speed → steer wire, now switched off) | steer |

Its worst held-out drive is **`monza_ccw`, start 10** (index 9: the 2,320 m mark, 1.5 m left of
centre, from rest). It **crashed after 135 steps (4.5 s)**, at 0.9 % of two laps, the lowest progress
of its 40 held-out drives. The replay matches the exam card exactly. It went off inside a **23.6 m
left-hand bend** that starts at 2,366 m. The grip limit (v²/R ≤ 9 m/s²) allows √(9 × 23.6) =
**14.6 m/s** there; the car was doing 17–19 m/s.

| | Rays far-left … far-right (m) | Speed | Heading error | Network steer, throttle | Expert steer, throttle |
|---|---|---|---|---|---|
| 1 s before (step 105) | 5.9, 7.6, 12.6, 31.5, 11.2 | 17.1 m/s | +12.3° | +0.12, +0.32 | +0.29, **−1.00** |
| 0.5 s before (step 120) | 3.2, 4.0, 43.1, 22.3, 13.2 | 17.1 m/s | +22.5° | +0.10, +0.84 | +0.22, **−1.00** |
| last step (134) | 1.1, 2.0, 27.8, 16.6, 12.3 | 18.9 m/s | +1.4° | −0.01, +0.54 | +0.01, **−1.00** |

- **It accelerates into a bend that needs full braking.** The expert, asked about the same states,
  brakes fully at all three moments and steers more to the left (+0.29 against +0.12 a second
  before). The network opens the throttle further (0.32 → 0.84) and speeds up from 17.1 to
  18.9 m/s. The left-hand rays close from 5.9 m to 1.1 m, and the car leaves the road on the
  left.

  > **Correction, 2026-12-26 (limitation L9.7).** "Steers more to the left" above is wrong: a
  > positive steer turns **right** (`docs/ARCHITECTURE.md` §6: −1 = full left, +1 = full right).
  > The expert steers more to the **right**, away from the left edge the car is drifting towards
  > (+0.29 against the network's +0.12 a second before). No number in this study changes. The sign
  > was noticed in task 10.9.
- **What the Network view shows at the last step** (`explain/dag.py`, the numbers the 9B.5 views
  draw):
  - *Hidden neurons:* 12 = +0.07, 16 = −0.72, 17 = +0.56. None is saturated.
  - *The steering output's receipt* (Steer selected): z = −0.008, bias −0.533. The largest wire
    contributions are `ray_right` (+0.240, weight 0.72), `ray_far_right` (+0.235, weight 0.96) and
    neuron 17 (+0.100, weight 0.18). The bias and the right-hand rays nearly cancel, so the steer is
    almost 0. Two of the three grown neurons are not among the largest contributions.
  - *Throttle sensitivity:* d throttle / d `ray_centre` = +1.13, d throttle / d `speed` = −0.93.
    The throttle does fall with speed and with a short road ahead, but the centre ray still reads
    27.8 m. The road bends inside that distance, and none of these inputs measures the bend.
- **The same start, driven by other networks:** the run's own rule checkpoint (unit 2, K 16) drove
  4,161 steps, about one full lap of Monza (51 % of two), and crashed in the same bend one lap
  later at up to 24.7 m/s. NEAT with structure off, same seed, last checkpoint (unit 77,
  `20261208-122813-neat-s8b-neat_fixed-s25`) drove 921 steps (14 %) at up to 30 m/s. The grown
  network fails soonest, but all three crash on Monza. As in S8a's failure, it is a car that never
  learned to slow down for a bend the training loop does not have.

To see it yourself:
1. Start both servers and open Experiment → **Timeline** (the All layout shows all three views).
2. Choose the run `20261208-122804-neat-s8b-neat-s25` and move the checkpoint slider to unit 85.
3. Choose the track `monza_ccw`, press Replay and select **Car 10**.
4. Press Step 120 times. The HUD should read steer 0.10, throttle 0.84, about 62 km/h.
5. In the Network view the DAG shows neurons 12, 16 and 17. Choose "Lines show: Flow" and click
   **Steer** to see its receipt. "Change" against an early checkpoint dashes the grown wires.

No run of any arm failed to lap the training loop (`never_lapped` is empty).

## Conclusion

Only what the evidence supports:

- **NEAT laps sooner than the GA (L1, supported):** 0.74 M against 4.26 M environment steps,
  5.8× fewer (interval 2.9–11×). Starting small is most of the reason. The small GA laps after
  1.18 M *(descriptive)*, and NEAT with structure off laps at the same median as NEAT, because
  their first laps come before any structure grows.
- **NEAT does complexify (C1, supported):** +7 numbers and 1.5 hidden neurons by the end, in 9 of
  10 seeds, slowly and well after the first lap.
- **Growth did not pay on this task (T1 reversed, G2 not supported):** the same algorithm on the
  fixed minimal network ended with a slightly faster training lap (0.56 s, 9 of 10 seeds), and
  neither generalised better.
- **Size did not change generality (G1, Z1 not supported):** at the first lap, NEAT, the small GA
  and the large GA all sit at P ≈ 0.14–0.15, and at the end all four arms sit at ≈ 0.11.
- **NEAT loses generality late (R3, supported, +0.036):** like the GA in S7 and S8a, the longer it
  polishes the training loop, the less it drives elsewhere.
- **Uncertainty:** ten seeds per arm, one training track, one budget, and one setting of each
  method. NEAT's are untuned: N 50, a target of 10 species, and a threshold that swings over its
  whole range. The GA arm was reused from S8a, so its results were known when the hypotheses were
  written. The small GA's mutation rate was scaled, a choice made before the runs. A harder
  training task, one that a linear network cannot lap, could reverse T1. This study cannot say.

### What the next study should change

- **A task the minimal network cannot solve** (several training tracks, or a fitness that rewards
  braking before bends), so that structure has something to buy.
- **Score generality during training:** every arm ends at P ≈ 0.11 because the fitness only sees
  one loop. The size of the network was not the bottleneck.
- **Tune NEAT's speciation** (target species, threshold step) and test N 150, which 9B.4a left
  open and S8b did not test.

## What this teaches about AI

Letting a learner grow its own network is an elegant idea, and on this task it worked as designed:
it started tiny, found a lap in a fraction of the experience a large fixed network needed, and
added a few readable neurons over time. But the extra structure was not needed. The simplest
network that can act already held everything the score asked for, so growth only spent effort
protecting newcomers. Size changed how fast a solution was found, not how good it was. Whether a
network drives well on roads it has never seen depended on what it was rewarded for, not on how big
it was or how it was built.

## Run IDs

All under `runs/` (local, never committed). New runs have `"study": "S8b"` in `meta.json`; the GA
runs have `"study": "S8a"`.

| Arm | Seed: run ID |
|---|---|
| `neat` | 20: `20261208-113913-neat-s8b-neat-s20`, 21: `20261208-113913-neat-s8b-neat-s21`, 22: `20261208-113913-neat-s8b-neat-s22`, 23: `20261208-113913-neat-s8b-neat-s23`, 24: `20261208-122607-neat-s8b-neat-s24`, 25: `20261208-122804-neat-s8b-neat-s25`, 26: `20261208-122851-neat-s8b-neat-s26`, 27: `20261208-122934-neat-s8b-neat-s27`, 28: `20261208-131421-neat-s8b-neat-s28`, 29: `20261208-131648-neat-s8b-neat-s29` |
| `neat_fixed` | 20: `20261208-113913-neat-s8b-neat_fixed-s20`, 21: `20261208-113913-neat-s8b-neat_fixed-s21`, 22: `20261208-113913-neat-s8b-neat_fixed-s22`, 23: `20261208-114030-neat-s8b-neat_fixed-s23`, 24: `20261208-122609-neat-s8b-neat_fixed-s24`, 25: `20261208-122813-neat-s8b-neat_fixed-s25`, 26: `20261208-122913-neat-s8b-neat_fixed-s26`, 27: `20261208-131152-neat-s8b-neat_fixed-s27`, 28: `20261208-131509-neat-s8b-neat_fixed-s28`, 29: `20261208-131655-neat-s8b-neat_fixed-s29` |
| `ga_small` | 20: `20261208-113913-ga-s8b-ga_small-s20`, 21: `20261208-113913-ga-s8b-ga_small-s21`, 22: `20261208-113913-ga-s8b-ga_small-s22`, 23: `20261208-122554-ga-s8b-ga_small-s23`, 24: `20261208-122757-ga-s8b-ga_small-s24`, 25: `20261208-122832-ga-s8b-ga_small-s25`, 26: `20261208-122920-ga-s8b-ga_small-s26`, 27: `20261208-131351-ga-s8b-ga_small-s27`, 28: `20261208-131541-ga-s8b-ga_small-s28`, 29: `20261208-131658-ga-s8b-ga_small-s29` |
| `ga` | S8a's: `20261208-010747-ga-s8a-ga-s<seed>`, seeds 20–29 |
| baselines | the 12 runs with `"study": "S8b"` and method `random_network`, `hand_neuron` or `scripted_expert` (listed in `S8b_results.json`, `baselines.run_ids`) |
