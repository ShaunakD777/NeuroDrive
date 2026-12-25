# Study S6b part 1 — What should evolution be scored on?

Limitation L7.1 (limitations Phase 7). *Status: done 2026-12-21. Predictions written before any S6b
run (commit 6aa5d67).* The numbers will come from `scripts/study_s6b.py` and go to
[`S6b_results.json`](S6b_results.json). Part 2 (limitation L7.2, the corrected score) is
[further down](#part-2--does-hugging-the-inside-matter-for-the-score).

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

30 new runs (about 1 h of training with 11 workers, 11 to 17 min each), 849 champions validated
(20 min), 40 picks driven on the test roads (2 min). The analysis gives the same bytes twice.

**Checks, all passed.** Every new config differs from its twin only where its arm allows. Every
ten, fixed run repeats S13's run of the same seed exactly for S13's 12 to 18 generations (metrics,
population and lineage lines, saved generations). The four arms of a seed share their first
generation. V computed here for 57 of S8a's checkpoints equals S8a's own validation to the last
digit.

**Per arm** (median over seeds 20–29, its bootstrap 95 % interval in brackets):

| Arm | Q, 40 test roads | Late loss | V at the pick | V at the end | Generations | Runs that ever finish every training start |
|---|---|---|---|---|---|---|
| one, fixed | 0.555 [0.440, 0.594] | 0.220 [0.153, 0.333] | 0.547 | 0.249 | 47 | 10 |
| one, fresh | 0.669 [0.599, 0.766] | 0.447 [0.321, 0.624] | 0.694 | 0.224 | 47 | 10 |
| ten, fixed | 0.802 [0.761, 0.832] | 0.032 [0.001, 0.075] | 0.897 | 0.830 | 35.5 | 2 |
| ten, fresh | 0.802 [0.783, 0.831] | 0.048 [0.010, 0.078] | 0.887 | 0.841 | 36 | 1 |

![V curves](figures/S6b_curves.png)
![Q and late loss](figures/S6b_q.png)

**Predictions** (paired by seed, median difference and its bootstrap 95 % interval):

| | Comparison | Result | Verdict |
|---|---|---|---|
| E1 | Q(one, fresh) − Q(one, fixed) | +0.146 [0.000, +0.239] | holds, only just: the interval touches 0 |
| E2 | Q(ten, fixed) − Q(one, fixed) | +0.249 [+0.171, +0.422] | holds |
| E3 | late loss(ten, fixed) − late loss(one, fixed) | −0.199 [−0.280, −0.105] | holds |
| E4 | Q(ten, fresh) − Q(ten, fixed) | +0.020 [−0.032, +0.030] | holds |
| E5 | ten, fixed runs that ever finish all ten training starts | 2 of 10 | does not hold (predicted at least 5) |

**What it means.**
- **Ten roads are what matters.** On one road V peaks within the first few million steps and then
  falls for the rest of the run (median V 0.48 at 2 M, 0.26 at 40 M): the GA specialises on its
  loop and drives other roads worse and worse. On ten roads V keeps rising to about 30 M and then
  holds (0.72 at 4 M, 0.85 at 30 M), so a longer run on ten roads is worth its steps and the late
  loss nearly disappears (E2, E3). Ten roads raise Q by a quarter of two laps on unseen roads.
- **Fresh starts add nothing on ten roads** (E4): the same Q, the same late loss, the same curve.
  Ten roads already give every generation varied questions.
- **On one road, fresh starts probably help the pick, not the run.** Seven of ten seeds have a
  higher Q, none lower; in the other three both runs picked the very same early network (the same
  genome), so the difference is exactly 0, which is why the interval touches 0. Fresh starts give a
  better peak (V at the pick 0.694 against 0.547) but the run still collapses to the same end (V
  0.224 against 0.249), so its late loss is larger (+0.208 [+0.012, +0.344], exploratory). Without
  the validation rule to pick the peak, fresh starts on one road would not help.
- **E5 failed.** Only 2 of 10 ten-road runs (seed 28 after 36 M steps, seed 25 after 39 M) ever had
  a network finish every one of its ten training starts; with fresh starts 1 of 10 (after 14 M).
  Every one-road run did, after a median of about 4 M steps. The tight training roads stay hard for 40 M steps of this GA: the
  networks drive most of every road well (V 0.85) without finishing all of them.

**Answer.** Score evolution on many roads; then fresh starts are not needed. On one road, more
training makes driving elsewhere worse whatever the starts, and only choosing on validation roads
saves it. Phase 8's GA recipe: ten training roads, fixed starts, 40 M steps, the validation pick.

**Limits.** One GA setting (S6's default); one set of ten roads; Q is measured from the exam's
starts at rest; the fresh-start draw (anywhere, ±1.5 m, ±0.1 rad) is one choice among several
(D4).

---

# Part 2 — Does hugging the inside matter for the score?

Limitation L7.2 (limitations Phase 7, ADR-124). *Status: done 2026-12-21. Predictions written before
any of its runs (commit c1e0639).* The numbers come from `scripts/study_s6b_part2.py` and are in [`S6b_part2_results.json`](S6b_part2_results.json).

## Question and predictions

**Question.** The GA's score pays for progress along the centreline. On the anticlockwise training
loop the inside line is shorter, so a car there finishes sooner without driving faster. Study
[S6](S6.md) named this the GA's exploit. If the score takes the shortcut away, does the GA drive
another line, really drive faster, or drive unseen roads better?

**The corrected score** (`fitness.formula: true_speed`). For one start, with p the share of the two
laps covered, c = 1 for a finish and 0 otherwise, t the finishing time, T the time limit, 2L two
laps along the centreline and ℓ the metres really driven, counted as at most 2L:
t' = t · 2L / ℓ and f = p + c · max(0, 1 − t' / T). t' is the time the car would have needed for all
of 2L at the average speed it really drove. Today's score has t in place of t'. On the loop
(2L = 1,462 m, T = 92 s) a car at 20.8 m/s on the inside (1,433 m) scores 1.251 today and 1.236
corrected; one at 21.0 m/s in the middle scores 1.243 under both.

**Measures.**
- **Distance share** δ = ℓ / 2L and **true speed** u = ℓ / t: medians over the finished drives of
  the last generation's champion from the loop's 10 training starts. With fixed starts and an elite
  that champion is the best network the run ever had, by its own score.
- **Q** of the validation pick on the 40 test roads, exactly as in Part 1.

**Predictions.** New score minus today's, paired by seed: the median of the 10 differences and its
bootstrap 95 % interval, as in Part 1.

| | Prediction | Rule |
|---|---|---|
| E6 | The corrected score changes neither true speed nor Q clearly | both intervals hold 0 |
| E7 | The distance share rises clearly | interval above 0 |

Why these: S6's networks, driven again for the phase Brief, showed inside drivers saving about 2 %
of distance but also really driving about 11 % faster, so removing the shortcut should hardly change
which networks win (E6). It does remove a reason to stay inside (E7).

## Design

- **Arms** (one road, the exam's 10 starts, seeds 20–29, 40 M environment steps, `configs/ga.yaml`'s
  GA): `time_bonus`, today's score, is S8a's GA, reused as in Part 1; `true_speed` is the same config
  with only `fitness.formula` changed. 10 new runs, tags `s6b-one_speed-s<seed>`, `"study": "S6b"`.
- **Checks before any number is judged:** each config differs from its twin only in the tag and the
  score. Until some drive finishes the two scores are equal, so each run must equal its twin in every
  line and saved array of the generations before the first finish, and have the same networks in the
  first generation with one. Every stored score must follow from its stored distance. The last
  generation of all 20 runs, driven again, must give its stored outcomes, and the distance must equal
  the length of the recorded path.
- **Also reported (exploratory, decides nothing):** lap time, side of the road, V at the pick and at
  the end, late loss; all 20 champions grouped by side of the road (median offset beyond 1 m); and
  whether the other score would have named the same champion of each run's last generation.
- **Failure to inspect:** the new run whose pick has the lowest Q (ties: the lowest seed), on the test
  road and from the start where it got least far.

## Results of Part 2

10 new runs (`20261221-034639-ga-s6b-one_speed-s20` to `-s29`, 42 to 53 generations, about 13 min
each, side by side), 242 champions validated, 10 picks driven on the test roads. The analysis gives
the same bytes twice.

**Checks, all passed.** Every config differs from its twin only in the tag and the score. Every run
equals its twin exactly until the first generation with a finish (generation 3 to 15). Every stored
score follows from its stored distance. The last generation of all 20 runs, driven again, gives its
stored outcomes, and each distance equals the length of the recorded path.

**Per arm** (median over seeds 20-29, quartiles in brackets; every champion finishes all 10 starts):

| | Today's score | Corrected score |
|---|---|---|
| Distance share δ | 0.998 [0.992, 1.018] | 1.001 [0.992, 1.008] |
| True speed u, m/s | 21.22 [20.53, 21.60] | 21.25 [20.36, 21.70] |
| Lap time, s | 34.9 [33.6, 35.4] | 34.7 [33.6, 36.0] |
| Q, 40 test roads | 0.555 [0.491, 0.581] | 0.555 [0.458, 0.589] |

![Distance share, true speed and Q](figures/S6b_part2.png)

**Predictions** (corrected minus today's, paired by seed):

| | Measure | Difference and 95 % interval | Verdict |
|---|---|---|---|
| E6 | true speed | −0.08 m/s [−0.38, +0.28] | not clear, as predicted |
| E6 | Q | 0.000 [0.000, 0.000] | not clear, as predicted: **E6 holds** |
| E7 | distance share | +0.0004 [−0.0018, +0.0081] | predicted a clear rise: **E7 does not hold** |

**Why the interval of Q is [0, 0]** (post hoc). In 8 of 10 seeds the validation rule picks the very
same network from both runs. The runs share every generation until some finish is scored differently,
and V peaks early on one road: all eight shared picks (generations 2 to 20) come from before their
two runs parted (generations 13 to 25). One pair, seed 22, never parted at all. Beyond two centreline
laps of distance both scores are equal, so runs whose best cars drive a long way round part late or
never. So Q was hardly tested here: the score only starts to matter after the network worth keeping
has been found.

**Exploratory.**
- **The shortcut is small.** Four of the ten new champions drove clearly less than two laps; the
  correction adds 0.25 to 0.66 s to their two laps of 66 to 72 s, which costs them 0.003 to 0.007 of
  score. Over a whole last generation, the two scores rank the networks almost alike (median rank correlation 0.997 and 0.999) and name the same
  champion in 9 of 10 runs of each arm.
- **By side of the road**, all 20 champions:

  | Side (median offset) | Champions | δ | True speed | Lap |
  |---|---|---|---|---|
  | inside, beyond +1 m | 9 | 0.991 | 21.4 m/s | 33.8 s |
  | middle | 6 | 1.001 | 21.4 m/s | 34.2 s |
  | outside, beyond −1 m | 5 | 1.027 | 20.2 m/s | 36.9 s |

  The inside saves about 1 % of distance against the middle, at the same speed. The outside costs
  the time: 2.7 % more metres than two laps, driven more slowly.
- V at the pick, late loss, lap time and side of the road do not differ clearly either; V at the end
  is −0.014 [−0.035, 0.000].

**Failure inspected** (rule written before the runs): seed 25, generation 20, Q 0.338, on
`test_tight_06_mirror` from start 6. The car stalls after 2 s: it starts from rest at or just
before a 24.5 m left bend, steers left (−0.41, the expert −0.28) but gives throttle 0.05 where the
expert gives 1.0, and creeps at 0.7 m/s. Its twin's pick is the same network and fails the same way.
Neither score can see this fault: both only judge drives on the training loop.

**What it means.** The loophole S6 described is real but tiny: about 1 % of the distance. Closing it
changes neither the line, nor the true speed, nor the driving on unseen roads, so the GA did not live
on it. Today's score can stay. S6's sentence that the inside "pays without driving any faster in
metres per second" agrees with this table, but the inside pays only about 0.3 s a lap. In these 20
runs the larger lap-time difference comes from the long, slower outside line.

**Limits.** One road, where the inside pays most, and one GA setting; S6's strong-mutation networks
sat further inside (3 m) and were not trained here. Q was almost untested because of the shared
picks. The correction removes the advantage of a shorter way round; it does not reward a racing line,
which would be a different score.

**What this teaches about AI.** A measure that can be gamed is not always gamed in a way that matters.
Before replacing a score because of a loophole, measure how much the loophole pays: here a second of
arithmetic (1 % of distance) would have predicted what ten training runs confirmed.
