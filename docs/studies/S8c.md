# Study S8c — Growth and ES on ten roads

Limitation L9.1, limitations Phase 9. It repeats [S8a](S8a.md) (ES against the GA) and
[S8b](S8b.md) (fixed against growing topology) on roads where a minimal network might not be
enough. Script: `scripts/study_s8c.py`. Numbers: `S8c_results.json`.

> **Status:** predictions written 2026-12-26, before any S8c run. Results follow below them.

## Why

S8b found that growing a network bought nothing, but on its one training loop a minimal 7 × 2
network already laps, so growth had nothing to buy. S8a found that ES generalised better than the
GA, also on that one loop. [S13](S13.md) trained ES, NEAT and the GA on the ten training roads,
but only to 10 M. There no GA run finished all ten roads, and only 4 NEAT runs did. So the ten
roads are a harder task, and the question is still open.

## Design

- **Arms.** Each arm uses the stored config of S13's ten-road run of its method and seed, with
  only the tag, the budget (40 M environment steps) and the arm's own change:
  - `es`: ES as shipped (Adam, η 0.05).
  - `es_rewind`: the same with `es.rewind_after: 10` (limitation L9.4, ADR-131).
  - `neat`: NEAT as shipped.
  - `neat_fixed`: NEAT with both structural mutation rates 0.
  - `ga_small`: the GA on [7, 2] with S8b's mutation rate 0.5425.
  - `ga`: the GA on [7, 16, 16, 2]. These are S6b's `ten_fixed` runs, made from the same recipe
    and reused, not trained.
- **Seeds** 20–29, the same in every arm. A seed's run starts from the same network as its S13
  twin. The `neat` and `neat_fixed` runs of a seed start from the same 50 genomes, and the `es`
  and `es_rewind` runs from the same θ₀.
- **The pick.** Primary: the validation rule under the equal schedule (the highest V among 10
  log-spaced checkpoints, ADR-129). Secondary: the last checkpoint.
- **Measures.** Q, the average progress on the 40 test roads (a road and its mirror averaged
  first). C, the same on the 23 circuits. V, the same on the 8 validation roads. "Finishes every
  training start": some network the run scored finished all 10 of its training starts, one or two
  on each road (from the run's own metrics). A *fallen* ES generation is one whose centre scores
  below 0.9 × the best centre before it.
- **Statistics.** Paired for `neat` − `neat_fixed` and `es_rewind` − `es`: the median of the
  per-seed differences, with a bootstrap 95 % interval over the seeds. Unpaired between methods:
  S11's contrast, with two intervals (one over the seeds, one over the seeds and roads), called
  clear when both leave out 0 on the same side. 10,000 resamples, seed 2026.

## Predictions (written before any run)

| ID | Prediction | Holds when |
|---|---|---|
| P0 | A minimal network cannot finish all ten roads: no `ga_small` run and no `neat_fixed` run scores a network that finishes every training start | 0 of 10 runs in each of the two arms |
| P1 | Growth pays now: NEAT's Q beats its no-growth twin's | paired median `neat` − `neat_fixed` > 0, interval above 0 |
| P2 | NEAT grows: its last champion has at least one hidden neuron | in at least 7 of 10 seeds |
| P3 | S8a's G1 again: ES generalises better than the large GA | contrast `es` − `ga` clear and positive |
| P4 | The rewind steadies ES at no cost | paired fallen share `es_rewind` − `es` with its interval below 0, and paired Q `es_rewind` − `es` with its interval reaching above 0 |

**Pre-stated failure.** The `es` run whose primary pick has the lowest Q (ties: the lowest seed).
It is replayed from its worst start on its worst test road, with the expert's labels beside it.

**Estimated time.** 50 runs of 40 M, 11 workers: about 2.5–3 h of training. Validation of 10
candidates a run: about 40 min. Test drives: about 30 min.

## Results (2026-12-26)

50 new runs of 40 M environment steps (seeds 20-29), 11 workers, 1 h 31 min of training, plus
S6b's ten-road GA runs; 600 candidates validated, 162 networks driven on the 40 test roads and the
23 circuits. Command: `uv run --with matplotlib python scripts/study_s8c.py --train --validate
--drive --figures --workers 11`. Numbers: [S8c_results.json](S8c_results.json); figure:
[S8c_seeds.png](figures/S8c_seeds.png).

| Arm | Q, validation pick (median, IQR) | Q, last | C (circuits) | Runs finishing all ten training roads |
|---|---|---|---|---|
| `es` | 1.000 (0.964-1.000) | 1.000 | 0.895 | 10/10 |
| `es_rewind` | 1.000 (0.964-1.000) | 1.000 | 0.854 | 10/10 |
| `neat` | 0.949 | 0.927 | 0.459 | 10/10 |
| `neat_fixed` | 0.965 | 0.889 | 0.480 | 10/10 |
| `ga_small` | 0.854 | 0.875 | 0.422 | 7/10 |
| `ga` | 0.814 (0.764-0.824) | 0.787 | 0.337 | 2/10 |

| ID | Verdict | Numbers |
|---|---|---|
| P0 | does not hold | `neat_fixed` 10 of 10 runs and `ga_small` 7 of 10 finish every training start: a network with no hidden neuron can lap all ten roads |
| P1 | does not hold | paired Q `neat` − `neat_fixed` −0.012, interval −0.037 to +0.010 |
| P2 | holds | the last champion has a hidden neuron in 10 of 10 seeds (1 or 2) |
| P3 | holds | Q `es` − `ga` +0.186, interval 0.137 to 0.236 (seeds), 0.130 to 0.262 (seeds and roads) |
| P4 | does not hold | the rewind fired in 1 run of 10 (seed 24); Q identical in every seed, fallen share differs only in seed 24 (+0.12) |

**What it says.**
- The ten roads are still within reach of a minimal network. NEAT grows anyway (P2), but the
  growth buys nothing on the test roads (P1). S8b's answer, "topology search has nothing to buy
  here", is now shown on ten roads, not only on the loop; P0's premise was wrong.
- ES's lead over the GA (S8a's G1) holds on ten roads, and is larger: +0.19 in Q, and ES's median
  run never leaves a test road unfinished. Most of the gap is on the tight roads (GA 0.65 there).
- The small GA beats the large one (+0.04, interval 0.02 to 0.12), as S8b found on the loop.
- With k = 10 the rewind almost never fires: on ten roads ES's centre keeps finding a better
  generation within 10. Its cost is zero and so is its effect at this k.

**Pre-stated failure.** The `es` run with the lowest Q is seed 21 (Q 0.938, unit 45). On
`test_tight_07` (sharpest bend 14.2 m) from start 0 it never moves: it steers full left (−0.99)
from rest and holds the brake, while the expert would steer −0.18 and accelerate. It stalls after
60 steps with no progress. The failure is at the start, not in a bend at speed.
