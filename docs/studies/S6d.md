# Study S6d — How strictly should the GA choose its parents?

Limitation L7.5 (limitations Phase 7). *Status: done 2026-12-25. Predictions written before any S6d
run (commit ee41a41).* The numbers come from `scripts/study_s6d.py` and are in
[`S6d_results.json`](S6d_results.json).

## Question and predictions

**Question.** The genetic algorithm (GA) picks its parents by tournaments of 3: draw 3 networks at
random and keep the best. Task 7.3 also built rank selection, but the two were never compared at
the same strength, and in task 7.5's run the population's diversity collapsed within 6
generations. Does gentler selection keep the population varied for longer, does stricter selection
get there faster, and does either drive better on roads the GA never saw?

**Settings compared** (N = 50 networks; "copies" is the best network's expected number of
children per 50 picks, the *selection pressure*):

| Arm | Selection | Copies of the best |
|---|---|---|
| t2 | tournament of 2 | 50 × (1 − 0.98²) = 1.98 |
| rank198 | rank selection, pressure 1.98 | 1.98 |
| t3 | tournament of 3 (the default) | 50 × (1 − 0.98³) = 2.94 |
| t7 | tournament of 7 | 50 × (1 − 0.98⁷) = 6.59 |

A tournament of 2 gives the network at place r (0 = best) the chance (2 (N − r) − 1) / N² per
pick; linear ranking with pressure s gives (s − 2 (s − 1) r / (N − 1)) / N. With s = 1 + (N − 1)/N
= 1.98 the two are equal for every place, and tied networks share their places' mean under both.
So t2 and rank198 give every network exactly the same chances. They differ only in how the picks
are drawn: a tournament draws every pick on its own, so a network's number of children scatters
widely around its expectation (with N = 4, the best network gets no child in 4 picks one time in
ten); rank selection uses stochastic universal sampling, which gives every network its expected
number rounded down or up. That scatter is *genetic drift*.

**Measures.**
- **D_g:** the diversity of generation g, the mean Euclidean distance between the genomes of every
  pair of its networks (task 7.5; stored in every run's `metrics.jsonl`).
- **Diversity half-life H:** the first generation g with D_g ≤ D_1 / 2. Example (S6b's seed 20,
  t3): D = 7.64, 7.40, 7.06, 6.14, 3.64, …; half of 7.64 is 3.82, so H = 5. A run that never halves
  gets H = G + 1 (its generations plus one) and is marked. Also reported in environment steps.
- **V_g, validation pick, Q, late loss:** as in [S6b part 1](S6b.md): the champion of generations
  2, 4, 6, … and the last, G, on the 8 validation roads (5 centred starts each); the pick is the
  highest V_g, the earliest among equals; Q is its average share of two laps on the 40 test roads
  of `tracks/test/`; the late loss is max V_g − V_G.

**Predictions** (written before any run; P1–P3 from the phase Brief, where they were named D1–D3).
Each comparison is paired by seed (every arm of a seed starts from the same first generation): the
median of the 10 per-seed differences and its bootstrap 95 % interval (10,000 resamples, seed
2026), as S6 computes it. "Clear" means the interval excludes 0.

| | Prediction | Rule |
|---|---|---|
| P1 | Tournament of 2 and rank 1.98 do not differ clearly in Q | interval of Q(rank198) − Q(t2) holds 0 |
| P2 | Diversity halves earlier the stricter the selection: 7 before 3 before 2 | interval of H(t7) − H(t3) below 0 **and** interval of H(t3) − H(t2) below 0 |
| P3 | No setting has a clearly higher Q than the tournament of 3 | none of the intervals of Q(x) − Q(t3), x = t2, rank198, t7, lies above 0 |
| P4 | At equal chances, rank selection keeps diversity longer than the tournament (less drift) | interval of H(rank198) − H(t2) above 0 |

Why these: equal chances should give equal driving unless drift matters a lot (P1). Stricter
selection copies the best faster, so the population becomes alike sooner (P2). S6b's t3 runs on
ten roads kept improving on the validation roads to about 30 M steps, so the default does not look
starved of variety; S6c found stronger mutation helpful, which leaves room for gentler selection
to help too, but no clear gain is expected (P3). Less scatter in the number of children should
mean fewer lines of descent lost by chance (P4).

**Failure to replay, chosen before the runs:** of the three new arms, the one with the lowest
median Q (ties: the first of t2, rank198, t7); its seed with the lowest Q (ties: the lowest seed);
beside its t3 twin of the same seed: from which read generation its best V so far stays behind
the twin's, its diversity then, and the test road with the largest gap between the two picks.

## Design

- **Arms** (seeds 20–29, 40 M environment steps each): the GA of `configs/ga.yaml` (50 networks,
  elite 2, crossover rate 0.5, p = 0.02, σ = 0.05, the time-bonus score) on the 10 roads of
  `tracks/training/` (start k on road k mod 10), fixed starts. Phase decision D6: fixed starts,
  because S6b found fresh ones no better on ten roads (+0.020 [−0.032, +0.030]).
  - **t3** is Study [S6b](S6b.md)'s `ten_fixed` arm, reused (not trained).
  - **t2, rank198, t7** are new: each is S6b's stored `ten_fixed` config of the same seed with only
    the tag and the selection setting changed (`selection.tournament_size`, or
    `selection.method: rank` with `selection.rank_pressure: 1.98`). 30 runs, tags
    `s6d-<arm>-s<seed>`, `"study": "S6d"`.
- **Checks before any number is judged:** each new config differs from its twin only in the tag and
  the selection keys; every new run's first generation (genomes, first metrics line but the clock,
  first population line) equals its twin's; the elite drift is 0 in every generation of all 40
  runs; on every seed's stored first-generation fitness, t2's and rank198's chances differ by at
  most 10⁻¹²; each twin's validation pick, driven again, gives S6b's cached V exactly.
- **Reading:** as S6b part 1; drives are cached with S6b's in `runs/.s6b_drives/` (by run id, so
  the twins' drives are read, not made again). Test roads are never used for training or choosing.
- **Also reported (exploratory, decides nothing):** every arm against t3, and rank198 against t2,
  in Q, V at the pick and at the end, late loss, H in generations and steps, the diversity of the
  last generation and the best training fitness; the diversity curves per arm.

## Results

30 new runs (85 min of training with 11 workers, 16 to 22 min each), 591 champions validated
(23 min), 30 picks driven on the test roads (12 min). The twins' drives come from S6b's cache. The
analysis gives the same bytes twice.

**Checks, all passed.** Every new config differs from its twin only in the tag and the selection
keys. Every new run's first generation equals its twin's (genomes, first metrics line but the
clock, first population line). The elite drift is 0 in every generation of all 40 runs. On the ten
seeds' stored first-generation fitness, t2's and rank198's chances differ by at most 2.4 × 10⁻¹⁶.
The validation pick of each of the 10 twins, driven again, gives S6b's cached V exactly.

**Per arm** (median over seeds 20–29; bootstrap 95 % interval of the median in brackets):

| Arm | Copies of the best | Q, 40 test roads | Half-life H (generations) | H (M steps) | D, last generation | Late loss | V at the pick | Runs that ever finish every training start |
|---|---|---|---|---|---|---|---|---|
| t2 | 1.98 | 0.807 [0.768, 0.852] | 12.5 [11.0, 15.0] | 3.95 | 0.75 | 0.043 | 0.885 | 1 |
| rank198 | 1.98 | 0.824 [0.772, 0.858] | 11.5 [10.0, 15.0] | 3.59 | 0.71 | 0.008 | 0.892 | 1 |
| t3 | 2.94 | 0.802 [0.761, 0.832] | 7.0 [6.5, 9.5] | 2.13 | 0.58 | 0.032 | 0.897 | 2 |
| t7 | 6.59 | 0.792 [0.736, 0.846] | 4.5 [4.0, 5.5] | 1.42 | 0.39 | 0.068 | 0.888 | 0 |

No run was censored: every one halved its diversity. Generation 1's diversity is 7.64 in every arm
(the same first generation).

![Diversity per generation](figures/S6d_diversity.png)
![Q and H per run](figures/S6d_q.png)

**Predictions** (paired by seed, median difference and its bootstrap 95 % interval):

| | Comparison | Result | Verdict |
|---|---|---|---|
| P1 | Q(rank198) − Q(t2) | −0.012 [−0.038, +0.048] | holds |
| P2 | H(t7) − H(t3); H(t3) − H(t2) | −3.0 [−5.0, −1.5]; −4.5 [−7.5, −1.0] | holds |
| P3 | Q(t2) − Q(t3); Q(rank198) − Q(t3); Q(t7) − Q(t3) | +0.032 [−0.046, +0.066]; +0.008 [−0.031, +0.080]; −0.020 [−0.060, +0.039] | holds |
| P4 | H(rank198) − H(t2) | +0.5 [−3.5, +3.5] | does not hold |

**Exploratory** (decides nothing; paired by seed):
- *Half-life in environment steps.* Early generations are cheap, because most cars crash soon, so
  the gaps shrink when counted in steps: t7 − t3 −0.57 M [−2.47 M, −0.19 M] is clear, t2 − t3
  +1.96 M [−0.92 M, +3.28 M] is not. In every arm the collapse is over within the first 4 M of
  the 40 M steps.
- *The floor.* After the collapse, diversity settles at a level where mutation's spreading and
  selection's copying balance. It is lower the stricter the selection: D in the last generation
  t7 − t3 −0.178 [−0.213, −0.088], t2 − t3 +0.215 [+0.082, +0.381], both clear.
- *Everything the GA is judged by is the same.* V at the pick, V at the end, late loss and the best
  training fitness: no difference against t3 is clear (all within ±0.03 in the median).

**Failure replayed** (rule written before the runs). The new arm with the lowest median Q is t7;
its lowest-Q seed is 23: Q 0.710 against its t3 twin's 0.754. Both runs pick generation 20. On the
validation roads t7 falls behind from the first read generation, 4, and stays behind (V at the
pick 0.846 against 0.882). At generation 4 its diversity is already 0.61, at the floor, while the
twin's is still 6.82. On the test roads it is behind on 16 roads, ahead on 10 and level on 14; the
largest gap is `test_tight_10_mirror`, 0.25 of two laps against 0.90. So the strict run settled on
one line of descent in four generations and could not get back what that line lacked on tight
bends. But this is the worst seed of the worst arm: across all ten seeds t7 is not clearly worse.

**What it means.**
- **Selection strength sets how fast the population becomes alike (P2), not how well it drives
  (P1, P3).** A tournament of 7 makes the networks near-copies within about 5 generations, a
  tournament of 2 within about 12. Every arm reaches about the same V and Q on roads it never saw.
- **The collapse is not what limits this GA.** Whatever the setting, diversity falls to its floor
  in the first tenth of the run. The other nine tenths are spent mutating around one family. The
  stricter arms get there sooner, but gentler selection only delays the same end.
- **Drift is not visible here (P4 fails).** Tournament of 2 and rank 1.98 give every network the
  same chances. The difference in luck between their draws changes neither the half-life (+0.5
  generations, interval ±3.5) nor Q. With 96 picks per generation, the scatter of a tournament
  averages out much better than in the 4-pick example.
- **What sets the floor is mutation.** The floor's height follows selection, but its existence
  comes from p and σ. L7.4 (Study S6e) tunes those next.

**Answer.** How strictly the GA chooses its parents changes how quickly its networks become alike,
by a factor of about three between a tournament of 7 and one of 2. It does not clearly change how
well the chosen network drives on unseen roads (differences within ±0.03 of two laps, all
unclear). Rank selection and the tournament, at equal chances, behave the same. The default
tournament of 3 stays.

**Limits.** One mutation setting (p = 0.02, σ = 0.05): with stronger mutation, selection strength
could matter more (L7.4). Diversity is a distance in weight space, so two networks that drive alike
with different weights count as different. H is counted in whole generations, so P4's interval is
wide. Ten roads and fixed starts only; ten seeds.

## Run IDs

- **t2:** `20261225-100446-ga-s6d-t2-s20`, `20261225-100626-ga-s6d-t2-s21`,
  `20261225-102617-ga-s6d-t2-s22`, `20261225-102737-ga-s6d-t2-s23`,
  `20261225-102835-ga-s6d-t2-s24`, `20261225-102917-ga-s6d-t2-s25`,
  `20261225-103006-ga-s6d-t2-s26`, `20261225-103022-ga-s6d-t2-s27`,
  `20261225-103134-ga-s6d-t2-s28`, `20261225-103320-ga-s6d-t2-s29`
- **rank198:** `20261225-093241-ga-s6d-rank198-s20`, `20261225-095856-ga-s6d-rank198-s21`,
  `20261225-095912-ga-s6d-rank198-s22`, `20261225-100000-ga-s6d-rank198-s23`,
  `20261225-100034-ga-s6d-rank198-s24`, `20261225-100058-ga-s6d-rank198-s25`,
  `20261225-100156-ga-s6d-rank198-s26`, `20261225-100302-ga-s6d-rank198-s27`,
  `20261225-100333-ga-s6d-rank198-s28`, `20261225-100445-ga-s6d-rank198-s29`
- **t7:** `20261225-093241-ga-s6d-t7-s20` to `20261225-093241-ga-s6d-t7-s29` (one id per seed,
  same time stamp)
- **t3:** S6b's `ten_fixed` runs, listed in [S6b_results.json](S6b_results.json).
