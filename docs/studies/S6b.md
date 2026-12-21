# Study S6b part 1 — What should evolution be scored on?

Limitation L7.1 (limitations Phase 7). *Status: predictions written 2026-12-21, before any S6b
run.* The numbers will come from `scripts/study_s6b.py` and go to
[`S6b_results.json`](S6b_results.json). Part 2 (limitation L7.2, the corrected score) follows in
its own task.

## Question and predictions

**Question.** The genetic algorithm (GA) scores every generation on the same 10 starts of the same
road. Networks can learn those starts by heart, and in Studies [S6](S6.md) and [S7](S7.md) the
validation score V fell late in one-road runs. Study [S13](S13.md) trained the GA on ten roads,
but only for 10 M environment steps, while V was still rising. Two changes are possible: score on
**ten roads** instead of one, and score each generation on **fresh starts**: ten new random starts
every generation, the same for every network of it (`fitness.starts: fresh`, ADR-123). Which of
the four combinations drives best on roads it never saw, and which gives back V at its end?

**Measures.**
- **V_g:** the champion of generation g drives the 8 validation roads from 5 centred starts each
  (ADR-109); V_g is the average share of two laps covered in those 40 drives. Read for
  generations 2, 4, 6, … and the last, G.
- **Validation pick:** the generation with the highest V_g, the earliest among equals.
- **Q:** the pick's average share of two laps covered on the 40 test roads of `tracks/test/`, from
  the exam's 10 starts (as S11b drives them).
- **Late loss:** max_g V_g − V_G, how much V the run gives back by its end.

**Predictions** (from the phase Brief, written before any run). Each comparison is paired by seed
(the same seed gives every arm the same first generation): the median of the 10 per-seed
differences and its bootstrap 95 % interval (10,000 resamples, seed 2026), as S6 computes it.
"Clear" means the interval excludes 0.

| | Prediction | Rule |
|---|---|---|
| E1 | On one road, fresh starts change Q by no clear amount | interval of Q(one, fresh) − Q(one, fixed) holds 0 |
| E2 | Ten roads give a clearly higher Q than one | interval of Q(ten, fixed) − Q(one, fixed) above 0 |
| E3 | The late loss is clearly smaller on ten roads | interval of late loss(ten, fixed) − late loss(one, fixed) below 0 |
| E4 | On ten roads, fresh starts change Q by no clear amount | interval of Q(ten, fresh) − Q(ten, fixed) holds 0 |
| E5 | With ten roads and fixed starts, at least 5 of 10 runs finish all ten training starts at some point | at least 5 runs have a generation with `finishers` > 0 (0 of 10 within S13's 10 M) |

Why these: on one road S8a's champions at 10 M score nearly the same from all ten starts (a spread
of at most about 0.01), so fresh starts there should change little (E1). S13's ten roads raised
the median Q from 0.59 to 0.74 within 10 M and V hardly fell (a median 0.004 from its best to its
last value, against 0.18 on one road) (E2, E3). Ten roads already make the starts varied, so fresh
ones should add little (E4).

## Design

- **Arms** (seeds 20–29, 40 M environment steps each, `configs/ga.yaml`'s GA: 50 networks, elite
  2, tournament of 3, p = 0.02, σ = 0.05, the time-bonus score):

  | Arm | Roads | Starts | Runs |
  |---|---|---|---|
  | one, fixed | `train_loop_01` | the exam's 10, every generation | Study [S8a](S8a.md)'s GA, reused |
  | one, fresh | `train_loop_01` | 10 new ones every generation | new: S8a's config + `fitness.starts: fresh` |
  | ten, fixed | the 10 roads of `tracks/training/` (start k on road k mod 10) | the exam's 10 | new: S13's config with the budget raised from 10 M to 40 M |
  | ten, fresh | the 10 training roads | 10 new ones every generation | new: as ten, fixed + `fitness.starts: fresh` |

  30 new runs, tags `s6b-<arm>-s<seed>`, `"study": "S6b"`. A fresh start is drawn from the run's
  own generator: a place anywhere on the road, up to 1.5 m sideways, up to 0.1 rad turned, start
  speed 0 (phase decision D4).
- **Checks before any number is judged:** each new config differs from its twin only in the tag,
  the budget and the starts; every ten, fixed run's first generations equal S13's run of the same
  seed in every metrics, population and lineage line and every saved generation; the four arms of
  a seed share their first generation; V of S8a's champions computed here equals S8a's own
  validation records of the same checkpoints.
- **Reading:** the champion of generations 2, 4, … and G comes from the saved generations, not
  from checkpoints, so all four arms are read on the same schedule. Drives are cached in
  `runs/.s6b_drives/`; nothing is written into S8a's or S13's run folders. Test roads are never
  used for training or choosing.
- **Also reported (exploratory, decides nothing):** fresh − fixed late loss on each number of
  roads, Q of ten, fresh against one, fixed, V at the pick and at the end, generations, the steps
  at the pick, the steps to the first generation with a network finishing every training start.

## Results

*To be written after the runs.*
