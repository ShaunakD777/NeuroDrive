# Study S6e — How should the GA nudge its weights?

Limitation L7.4 (limitations Phase 7). *Status: predictions and design written 2026-12-25, before
any S6e run.* The numbers will come from `scripts/study_s6e.py` and go to
[`S6e_tuning.json`](S6e_tuning.json) and [`S6e_results.json`](S6e_results.json).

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
