# Study S6e — How should the GA nudge its weights?

Limitation L7.4 (limitations Phase 7). *Status: done 2026-12-25. Predictions written before any S6e
run (commit 44e406a); the tuned config committed before any confirmation run (commit 2d424a8).* The
numbers come from `scripts/study_s6e.py` and are in [`S6e_tuning.json`](S6e_tuning.json) and
[`S6e_results.json`](S6e_results.json).

## Question and predictions

**Question.** The genetic algorithm (GA) mutates a child by nudging each of its 434 genes (its
weights and biases) with chance p by σ·z, z a standard normal number: one strength σ for every
gene. The defaults, p = 0.02 and σ = 0.05, were set in task 7.4 and never tuned. Studies [S6](S6.md)
and [S6c](S6c.md) found stronger mutation (σ = 0.2 or p = 0.1) clearly better in training fitness,
on one road. On the ten training roads, judged on roads the GA never saw:
1. Which fixed mutation setting is best, and does it beat the default?
2. Does a nudge that grows with each gene's size (*relative mutation*, ADR-126) beat the best
   fixed nudge?

**Relative mutation** (ADR-126). A nudged gene g gets the standard deviation
σ_i = √(σ₀² + (r·g)²): σ₀ is the smallest nudge (a gene at 0, as every bias of a fresh network,
still moves), r the share of the gene's own size. Example (σ₀ = 0.05, r = 0.5): a gene of 0 moves
with standard deviation 0.05, one of 0.2 with 0.112, one of −0.6 with 0.304. With r = 0 it is
today's rule exactly. The random numbers are drawn as before, so for one seed every r nudges the
same genes with the same z.

**Settings.**
- *Stage 1, fixed:* the default (p 0.02, σ 0.05) and the nine settings p = 0.02, 0.05, 0.1 ×
  σ = 0.1, 0.2, 0.4, named `p<100p>_s<100σ>` (`p005_s020` is p = 0.05, σ = 0.2).
- *Stage 2, relative:* four settings at stage 1's winning rate p\* and with its strength σ\* as
  their median nudge: σ₀ = σ\* × 1/8, 1/4, 1/2, 3/4 (`rel_f8`, `rel_f4`, `rel_f2`, `rel_f34`) and
  r = √(σ\*² − σ₀²) / m, where m is the median gene size |g| over the first generations of the
  five tuning seeds (all 5 × 50 × 434 genes, zeros included). Since σ_i grows with |g_i|, the
  median σ_i is then σ\*. Example (σ\* = 0.2, m = 0.217): r = 0.914, 0.892, 0.798, 0.610. So the
  four differ from the fixed winner only in how the nudge is shared out among the genes: from
  nearly pure proportion (σ*/8) to nearly fixed (3σ*/4).

**Measures** (as in [S6b part 1](S6b.md) and [S6d](S6d.md)).
- **V_g:** the champion of generation g on the 8 validation roads (the exam's 5 centred starts on
  each, 2 laps), read for generations 2, 4, 6, … and the last. **V\***: the highest V_g, and the
  **validation pick** is that generation (the earliest among equals).
- **Q:** the pick's average share of two laps on the 40 test roads of `tracks/test/`.
- **Late loss:** max V_g − V of the last generation read.
- **Tuning score** of a setting: the median of V\* over seeds 40–44 at 10 M environment steps. The
  highest wins; an exact tie goes to the setting listed first (default, then the fixed ones by p
  and σ, then the relative ones). Example: V\* = 0.81, 0.86, 0.79, 0.84, 0.83 has the median 0.83.
  The tuning never drives the test roads.
- **Comparisons** in the confirmation: paired by seed (every arm of a seed starts from the same
  first generation), the median of the 10 per-seed differences and its bootstrap 95 % interval
  (10,000 resamples, seed 2026), as S6 computes it. "Clear" means the interval excludes 0.

**Predictions** (written before any run; N1–N3 from the phase Brief, N4 added in the task Brief):

| | Prediction | Rule |
|---|---|---|
| N1 | The best fixed setting is stronger than the default | stage 1's winner is not the default (every other fixed setting has σ ≥ 0.1 and p ≥ 0.02) |
| N2 | It has a clearly higher Q than the default | interval of Q(best fixed) − Q(default) above 0; fails if N1 fails |
| N3 | The relative rule is not clearly better than the best fixed setting | interval of Q(best relative) − Q(best fixed) not above 0 |
| N4 | Tuning at 10 M carries over to 40 M on the validation roads | interval of V\*(best fixed) − V\*(default) above 0; fails if N1 fails |

Why these: S6 and S6c found stronger mutation better on one road (N1). Whether that turns into
better driving on roads never seen is the real question (N2). The relative settings have the same
median nudge as the fixed winner, so they change only how it is shared out, and S6d showed how
hard Q is to move on ten roads: no clear gain expected (N3). N4 tests the risk accepted in
decision D8, that the best setting at 10 M may not be the best at 40 M.

**Failure to replay** (rule fixed now): of the trained confirmation runs, the one with the lowest
Q (ties: best fixed before best relative, then the lowest seed), beside its default twin of the
same seed: from which read generation its best V so far stays behind, and the test road with the
largest gap in mean progress between the two picks.

## Design

- **Roads and starts:** the 10 training roads of `tracks/training/` with fixed starts, the exam's
  10 starts dealt start k to road k mod 10: S6b's `ten_fixed` recipe, which S6d also used.
- **Tuning runs** (70): each S6b `ten_fixed` config of seed 20 with only the seed (40–44), the tag
  (`s6e-tune-<setting>-s<seed>`), the budget (10 M environment steps) and the variation keys
  changed. Stage 2's settings are computed from stage 1's validated runs, then trained.
- **The tuned config:** `configs/ga_tuned.yaml` is `configs/ga_roads.yaml` with the highest-scoring
  of all 14 settings, tag `tuned` and 40 M environment steps, written after tuning together with
  `S6e_tuning.json`, and committed before any confirmation run. `configs/ga.yaml` is not changed.
- **Confirmation runs** (20, or 10 if the default wins stage 1): the best fixed and the best
  relative setting, each S6b's `ten_fixed` config of the same seed (20–29) with only the tag
  (`s6e-<setting>-s<seed>`) and the variation keys changed: 40 M environment steps. The default
  arm is S6b's `ten_fixed` runs, reused, as is the best fixed arm if it is the default.
- **Checks before any number is judged:**
  - with r = 0, S6b's `ten_fixed` seed-20 run trained again for 3 generations with today's code
    gives the stored genomes, population lines and metrics lines (but the clock) exactly;
  - every config differs from its template only in the allowed keys;
  - within a seed, every setting starts from the same first generation;
  - the elite drift is 0 in every generation of every run;
  - the validation pick of every default twin, driven again now, gives S6b's cached V.
- **Drives** are cached with S6b's in `runs/.s6b_drives/`, keyed by run id and generation, so the
  default twins' drives are read, not made again. Nothing is written into a run folder.
- **Exploratory, decides nothing:** the tuning table of all 14 settings; late loss, generations,
  best training fitness and the median gene size |g| of each pick (does relative mutation let the
  weights grow?) per arm.

## Results

**Time.** Tuning: stage 1's 50 runs 45 min with 11 workers, their 586 champions validated in 23 min;
stage 2's 20 runs 28 min, 344 champions 14 min. Confirmation: 20 runs in two waves, 72 min (25 to
28 min a run, against 16 to 22 for the default: strong nudges make more cars drive the whole minute),
786 champions validated in 21 min, the 20 picks driven on the test roads in 6 min. The default twins'
drives come from S6b's cache.

**Checks, all passed.** Before tuning, S6b's `ten_fixed` seed-20 run trained again for 3
generations with r = 0 gives the stored genomes, population lines and metrics lines exactly. Every
config differs from its template only in the allowed keys. Within each seed every setting starts
from the same first generation. The elite drift is 0 in every generation of all 90 new runs and the
10 twins. The validation pick of each of the 10 default twins, driven again, gives S6b's cached V
exactly.

**Tuning** (median V\* over seeds 40–44 at 10 M environment steps; m = 0.2114):

| Setting | p | σ (σ₀ for relative) | r | Median V\* |
|---|---|---|---|---|
| default | 0.02 | 0.05 | 0 | 0.752 |
| p002_s010 | 0.02 | 0.1 | 0 | 0.860 |
| p002_s020 | 0.02 | 0.2 | 0 | 0.924 |
| p002_s040 | 0.02 | 0.4 | 0 | 0.974 |
| p005_s010 | 0.05 | 0.1 | 0 | 0.843 |
| p005_s020 | 0.05 | 0.2 | 0 | 0.982 |
| **p005_s040** | 0.05 | 0.4 | 0 | **1.000** |
| p010_s010 | 0.1 | 0.1 | 0 | 0.908 |
| p010_s020 | 0.1 | 0.2 | 0 | 0.975 |
| p010_s040 | 0.1 | 0.4 | 0 | 1.000 |
| **rel_f8** | 0.05 | 0.05 | 1.878 | **1.000** |
| rel_f4 | 0.05 | 0.1 | 1.832 | 1.000 |
| rel_f2 | 0.05 | 0.2 | 1.639 | 1.000 |
| rel_f34 | 0.05 | 0.3 | 1.252 | 0.953 |

Five settings reach the ceiling, 1.000 (their champions finish all 40 validation drives on at least
three of the five seeds). The tie rule then picks `p005_s040` as the best fixed setting and the
overall winner, written to `configs/ga_tuned.yaml`, and `rel_f8` as the best relative one. So the
ranking at the top is decided by the tie rule, not by a measured difference. The winner's σ = 0.4 is
the largest in the grid. Worked example of `rel_f8`: σ₀ = 0.05 and r = √(0.4² − 0.05²) / 0.2114 =
1.878, so a gene of 0 moves with standard deviation 0.05, a gene of the median size 0.2114 with
√(0.05² + (1.878 × 0.2114)²) = 0.400, and a gene of 0.6 with 1.128.

![Tuning](figures/S6e_tuning.png)

**Confirmation per arm** (seeds 20–29, 40 M environment steps; median, bootstrap 95 % interval of the
median in brackets for Q, quartiles otherwise):

| Arm | Setting | Q, 40 test roads | V\* | Late loss | Pick (M steps) | Runs that ever finish every training start | Median |g| at the pick |
|---|---|---|---|---|---|---|---|
| default (S6b's runs) | p 0.02, σ 0.05 | 0.802 [0.764, 0.832] | 0.897 | 0.032 | 26.6 | 2 of 10 | 0.208 |
| best fixed | p 0.05, σ 0.4 | 0.987 [0.970, 1.000] | 1.000 | 0 | 7.4 | 10 of 10 | 0.265 |
| best relative | p 0.05, σ₀ 0.05, r 1.878 | 0.996 [0.983, 0.999] | 1.000 | 0 | 7.9 | 10 of 10 | 0.220 |

Every one of the 20 new runs reaches V = 1.000 on the validation roads and keeps it to the end. The
first champion to finish all ten training starts comes after a median of 4.2 M steps with the best
fixed setting and 5.7 M with the best relative one; of the default runs only two ever get there,
after 36 M and 39 M.

![Q and V* per run](figures/S6e_q.png)

**Predictions** (paired by seed, median difference and its bootstrap 95 % interval):

| | Comparison | Result | Verdict |
|---|---|---|---|
| N1 | stage 1's winner | `p005_s040`, not the default | holds |
| N2 | Q(best fixed) − Q(default) | +0.186 [+0.137, +0.229] | holds |
| N3 | Q(best relative) − Q(best fixed) | +0.007 [−0.014, +0.022] | holds |
| N4 | V\*(best fixed) − V\*(default) | +0.103 [+0.077, +0.125] | holds |

**Exploratory** (decides nothing; paired by seed):
- *Relative against default* is as clear as fixed against default: Q +0.184 [+0.127, +0.221].
- *Training fitness.* The best relative arm's best fitness is slightly higher than the best fixed
  arm's, +0.013 [+0.002, +0.025], clear but small; on the validation roads both sit at the
  ceiling, and on the test roads the difference is not clear (N3).
- *Do the weights grow?* With σ = 0.4 for every gene the pick's median |g| grows from 0.211 to 0.265;
  the relative rule, whose floor is only 0.05, keeps it at 0.220 (relative − fixed −0.049
  [−0.062, −0.029], clear). The relative rule moves large genes hard and small ones little, so most
  genes, which are small, stay small.
- *When the pick comes.* The tuned arms reach their best validation score about 20 M steps earlier
  than the default (fixed − default −20.0 M [−27.5 M, −7.0 M]); after that they hold it.

**Failure replayed** (rule written before the runs). The trained run with the lowest Q is best
relative seed 26 (`20261225-143106-ga-s6e-rel_f8-s26`): Q 0.867, against 0.758 for its default
twin. It never falls behind the twin on the validation roads (V at the pick 1.000 against 0.880).
On the test roads it is ahead on 15 roads, behind on 8 and level on 17; its largest gap is
`test_tight_03`, 0.31 of two laps against the twin's 0.78. So the worst tuned run still drives the
test roads better than its default twin; what it lacks is one tight road, which the validation roads,
all finished, could not warn about.

**What it means.**
- **The GA's default mutation was far too gentle (N1, N2).** Nudging 5 % of the genes by σ = 0.4,
  eight times the default's size, lifts Q on the 40 unseen roads from 0.80 to 0.99 of two laps,
  on every one of the ten seeds (the smallest gain is +0.09). Every tuned run learns to finish all
  ten training starts within 2 to 14 M steps; the default's runs almost never do.
- **The tuning carried over (N4).** Chosen at 10 M steps on seeds 40–44, the setting is just as good
  at 40 M on seeds 20–29, so the winner's curse is not visible here: the gap to the default is far
  larger than anything picking among the top settings could explain.
- **How the nudge is shared out matters little (N3).** At the same median nudge, giving large genes
  large nudges and small ones small nudges drives as well as one nudge size for all, not clearly
  better. It does keep the weights smaller.
- **S6d's open question.** S6d found the population settles to a floor of diversity set by
  mutation. A stronger mutation raises that floor and, here, the driving with it.

**Answer.** The best fixed setting (p = 0.05, σ = 0.4) and the best relative one (σ₀ = 0.05,
r = 1.878, p = 0.05) both beat the default clearly on roads the GA never saw: Q +0.19 of two laps.
Relative mutation is not clearly better than the best fixed nudge. `configs/ga_tuned.yaml` holds
the fixed setting; `configs/ga.yaml` and every earlier study keep the default.

**Limits.** The winning σ = 0.4 sits at the edge of the grid, and five settings tied at the
validation ceiling, so a still stronger nudge may be as good or better: the validation roads are
now too easy to rank the top settings. Q is near its ceiling too (1.0), which narrows N3's
interval from above. Ten roads and fixed starts, one network size, one selection (tournament of 3);
earlier studies that used the GA (S7, S8a, S10, S11 and on) ran with the default and are not
re-run.

## Run IDs

- **best fixed (`p005_s040`):** `20261225-135428-ga-s6e-p005_s040-s20` to `-s29` (one id per seed,
  same time stamp, except `20261225-135429-ga-s6e-p005_s040-s25`)
- **best relative (`rel_f8`):** `20261225-135428-ga-s6e-rel_f8-s20`,
  `20261225-142723-ga-s6e-rel_f8-s21`, `20261225-142905-ga-s6e-rel_f8-s22`,
  `20261225-142952-ga-s6e-rel_f8-s23`, `20261225-143051-ga-s6e-rel_f8-s24`,
  `20261225-143057-ga-s6e-rel_f8-s25`, `20261225-143106-ga-s6e-rel_f8-s26`,
  `20261225-143139-ga-s6e-rel_f8-s27`, `20261225-143228-ga-s6e-rel_f8-s28`,
  `20261225-143228-ga-s6e-rel_f8-s29`
- **default:** S6b's `ten_fixed` runs, listed in [S6b_results.json](S6b_results.json).
- **tuning:** 70 runs tagged `s6e-tune-<setting>-s<seed>`, listed in
  [S6e_tuning.json](S6e_tuning.json).
