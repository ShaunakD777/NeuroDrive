# Study S6d — How strictly should the GA choose its parents?

Limitation L7.5 (limitations Phase 7). *Status: predictions written 2026-12-25, before any S6d
run.* The numbers will come from `scripts/study_s6d.py` and go to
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

*To be filled in after the runs.*
