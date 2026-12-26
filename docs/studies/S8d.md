# Study S8d — Do networks that survive small nudges also generalise?

Limitation L9.5, limitations Phase 9. Script: `scripts/study_s8d.py`. Numbers:
`S8d_results.json`. It reads the runs of [S8a](S8a.md) and [S8c](S8c.md) and trains nothing.

> **Status:** predictions written 2026-12-26, before any S8d number and before S8c's runs
> finished. Results follow below them.

## Why

S8a explained ES's better held-out score with an idea it did not test (S8a, "Why that might be
(an explanation, not tested)"). ES climbs the *average* fitness of a cloud of nudged networks, so
its centre should sit on a wide plateau, not a narrow peak. A network that still drives when its
weights move a little might also still drive when the road changes a little. This study measures
the first part directly and checks whether it predicts the second.

## Design

- **Networks.** The layered networks the two studies picked:
  - S8a's three arms (ES η 0.05, ES η 0.02, the GA; one road; seeds 20–29): the training rule's
    checkpoint (primary) and the last one.
  - S8c's four layered arms (ES, ES with the rewind, the GA on [7, 2], the GA on
    [7, 16, 16, 2]; ten roads; seeds 20–29): the validation rule's pick under the equal schedule
    (primary) and the last checkpoint.

  That makes 70 primary networks and 70 last ones. NEAT is left out: its networks are DAGs, which
  this nudging does not reach.
- **The drop.** For a network θ with P weights and a nudge size s, the drop is
  D_s = F(θ) − (1/20) Σ_j F(θ + s·ε_j). F is the run's own fitness on its own training starts.
  The ε_j are 20 directions of P standard normal numbers, the same 20 for every network of the
  same size (seed 2026). The sizes are s = 0.02 and 0.05 (ES's σ); s = 0.05 is the primary one.
  A small D means a flat network. *Example:* F(θ) = 1.20 with nudged scores 1.10, 1.00 and 1.30
  gives D = 1.20 − 1.133 = 0.067. A network on a needle with the same 1.20 whose nudges score
  0.30, 0.20 and 0.40 has D = 0.90.
- **Generalisation.** Q, the average progress on the 40 test roads (S11's measure).
- **Statistics.** Spearman's ρ (the correlation of the two lists' ranks), with a bootstrap 95 %
  interval that resamples the networks (10,000 draws, seed 2026). Method differences in D are
  unpaired median differences with S7's bootstrap interval.

## Predictions (written before any S8d number)

| ID | Prediction | Holds when |
|---|---|---|
| F1 | Flat networks generalise: across all 70 primary networks, a smaller drop goes with a higher Q | ρ(D_0.05, Q) < 0, interval below 0 |
| F2 | ES finds flatter networks than the GA | median D_0.05 of ES − GA < 0, interval below 0, in S8a and in S8c each |
| F3 | F1 is not just "ES is flat and ES is good": it also holds among the GA's networks alone (S8a's GA, S8c's two GAs, 30 networks) | ρ < 0, interval below 0 |

**Estimated time.** 140 networks, each scored with 40 nudged copies on its own starts: about 15 min
with 11 workers. S8a's 60 picks on the test roads: about 5 min.

## Results (2026-12-26)

140 networks nudged (20 directions × 2 sizes each), S8a's 60 picks driven on the 40 test roads;
about 18 min with 11 workers. Command: `uv run --with matplotlib python scripts/study_s8d.py
--nudge --drive --figures --workers 11`. Numbers: [S8d_results.json](S8d_results.json); figure:
[S8d_flatness.png](figures/S8d_flatness.png).

| Group (primary picks) | median D_0.05 | median Q |
|---|---|---|
| S8a ES (η 0.05) | 0.265 | 0.567 |
| S8a ES (η 0.02) | 0.433 | 0.460 |
| S8a GA | 0.763 | 0.524 |
| S8c ES | 0.138 | 1.000 |
| S8c ES with rewind | 0.138 | 1.000 |
| S8c GA [7, 2] | 0.159 | 0.854 |
| S8c GA [7, 16, 16, 2] | 0.573 | 0.814 |

| ID | Verdict | Numbers |
|---|---|---|
| F1 | holds | ρ(D_0.05, Q) = −0.78, interval −0.85 to −0.67, 70 networks; with s = 0.02 −0.65; for the last checkpoints −0.56 |
| F2 | holds | D_0.05 ES − GA: S8a −0.50 (interval −0.63 to −0.09), S8c −0.43 (−0.56 to −0.30) |
| F3 | holds | GA networks only: ρ = −0.75, interval −0.88 to −0.53, 30 networks |

**Post hoc (not predicted).** The 70 networks mix one road and ten roads, and the ten-road
networks are both flatter and better, so part of F1 is the road set. Within each study the link
remains: ρ −0.53 (S8a, 30 networks, interval −0.74 to −0.23) and −0.65 (S8c, 40, −0.82 to
−0.39). F3's 30 GA networks also mix both road sets and both sizes; within S8c's two GAs ρ is
−0.67 (−0.83 to −0.38), but among S8a's ten GA networks alone it is −0.10 (−0.70 to +0.62),
which says nothing either way. Within one method on one road the question stays open; across
methods and settings, flatter networks drive unseen roads better, and ES finds flatter networks.
