# NeuroDrive — Limitations Checklist

> Planned 2026-12-16 in the local task notes; moved here on 2026-12-17, after Phase 12 was merged.
> Phase 12 added 2026-12-17.
> Phase 0 complete 2026-12-17 (tag `limitations-phase-0`, ADR-098). The next phase is chosen by you.

What every phase's Reports and studies left open, turned into tasks we can clear one phase at a
time. It works like [CHECKLIST.md](CHECKLIST.md).

**Legend:** ☐ planned · ◐ in progress · ☑ implemented (not yet verified) · ✅ cleared · ◑ partly cleared · ✗ tried, not cleared · ⏸ deferred

**Task IDs:** `L<phase>.<number>`. `L7.2` is the second limitation task of Phase 7.

**Effect:** how much a result could change once the limitation is gone.
- **High:** a main conclusion could change.
- **Medium:** numbers, or how sure we are, could change.
- **Low:** no result changes; it makes the tool or the code better.

**Size:** S = small · M = medium · L = large, usually because of long training runs.

## How we clear a phase

Three project commands carry this out (`.claude/commands/`):

1. **`/limitation-brief <N>`** (optional). The phase's list is re-checked against the code and its Brief is written to `task-notes/limitations/phase-<N>-brief.md` (local only, like every task note: ADR-029). No branch, no other file. `/do-limitation` writes this Brief itself when it is missing.
2. **`/do-limitation L<N>.<n>`**, one task at a time, in two parts. First it writes the task's Brief, asks every decision at once (including approval of runs over 30 minutes and the branch) and waits. After your answers it records them and does the rest without stopping: build → verify → verdict → Report → commit. It stops only for the escalations of `CLAUDE.md` §3 (two failed fixes, a task larger than its Brief, a decision nobody foresaw). The first task makes the branch `limitations-phase-<N>` from an up-to-date `main`. Each task gets its verdict here, with the date and the proof, and its Brief and Report in `task-notes/limitations/phase-<N>/`. The next task never starts by itself.
3. **`/finish-limitations-phase <N>`.** When every task has a verdict, `task-notes/limitations/phase-<N>-report.md` sums them up. The branch is merged into `main` and tagged `limitations-phase-<N>`, and pushed only after you confirm. The next phase's branch is not made: you choose the phase.

**Rules that hold for every task**
- **Old studies are never rewritten.** A repeat is a new study with its own name, linked from the old one.
- **Predictions are written before the runs.** Held-out roads are never used for training, tuning or choosing.
- **The study script is committed before its runs start.** Several old studies record `git_dirty: true` because it was not (5.10, 6.4, 8.3, 8.4).
- **A change to a contract needs an ADR and a version bump first.**

## Overview

| Phase | Tasks | High effect | Status |
|---|---|---|---|
| 0 Foundations | 1 | 0 | ✅ 1 · tag `limitations-phase-0` |
| 1 One neuron | 8 | 2 | ✅ 7 (L1.8 deferred, then cleared in limitations Phase 5) · ◑ 1 · tag `limitations-phase-1` |
| 2 Multilayer network | 5 | 1 | ✅ 5 (L2.1 deferred, then cleared in limitations Phase 5) · tag `limitations-phase-2` |
| 3 Backpropagation | 4 | 0 | ✅ 4 · tag `limitations-phase-3` |
| 4 Optimisers | 7 | 1 | ✅ 7 · tag `limitations-phase-4` |
| 5 Exam and training tools | 12 | 4 | ✅ 11 · ◑ 1 (L5.6) · also cleared here: Phase 2's L2.1, Phase 1's L1.8 · tag `limitations-phase-5` |
| 6 Imitation | 10 | 4 | ✅ 4 · ☐ 6 |
| 7 Genetic algorithm | 8 | 2 | ☐ |
| 8 Imitation vs evolution | 3 | 1 | ☐ |
| 9 Advanced evolution | 7 | 1 | ☐ |
| 10 Reinforcement learning | 7 | 4 | ☐ |
| 11 Hybrids | 6 | 1 | ☐ |
| 12 Final study | 13 | 3 | ☐ |
| Visual redesign | 5 | 0 | ☐ |

**Three limitations matter most, because they sit under almost every study:**
1. **Everything was trained on one road** → L5.1
2. **The rule that picks a network stops at the first lap** and cannot tell good drivers from lucky ones → L5.2
3. **Evolution is scored on the same 10 starts every time** → L7.1

L5.1 and L5.2 are tools that later phases need. Working in phase order puts them in place before Phases 6 to 12 use them. Two earlier tasks look ahead: L2.1 is better run after L5.2, and L1.8 is best done with L5.6.

---

## The checklist

"From" names the Reports and studies that stated the limitation. A limitation found in several phases is listed once, where its fix belongs.

### Phase 0 — Foundations

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L0.1 | Make `.env.example` honest | It lists `ND_SERVER_PORT` and `ND_RUNS_DIR`, but no code reads them | 0.5 | Low | S | ✅ | 2026-12-17, commit `limitation L0.1: make .env.example honest` on `limitations-phase-0`. Both names removed (ADR-099); the header now says nothing reads the file and names `serve --port` and `--runs-dir`. New guard `tests/test_env_example.py` failed on the old file (2 names), passes on the new one, and caught a planted `ND_FAKE`. Hooks pass; full suite 2,892 passed, 1 skipped. Workflow recorded in ADR-098 |

### Phase 1 — One neuron can drive

Details, maths and success criteria: the phase's Brief, `task-notes/limitations/phase-1-brief.md`. Proposed study: S1c.

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L1.1 | Add a second neuron that controls the throttle | The neuron cannot brake | 1.3, 1.9, 1.10, 1.12, S1, S1b | High | M | ✅ | 2026-12-17: [S1c part 1](studies/S1c.md). Old numbers reproduced exactly; a hand-wired throttle neuron tanh(16 c − 12 v + 1), chosen on the training tracks, finishes `monza_cw` 10 of 10 in 219 s (limit 363 s) and every exam track (held-out completion 1.00 against 0.25). Baseline `two_neurons` (ADR-100). H2's aim-speed number was wrong (14.5, not below 13 m/s) |
| L1.2 | Stretch sigmoid's output to −1…1 | Sigmoid can never steer left | 1.1, 1.9, 1.10, 1.12, S1, S1b | High | S | ✅ | 2026-12-17: [S1c part 2](studies/S1c.md). The stretched sigmoid 2σ(z) − 1 with S1's settings (±12, bias 0, throttle 0.24) finishes the loop 10 of 10 where the plain sigmoid finishes 0; it is tanh(z/2): 23 of 23 weight pairs match tanh with half the weights (steering within 5.5e-14), the exam cards are identical, and Monza still needs the brake. A study policy, no new activation (D1 A) |
| L1.3 | Test a bias and extra inputs, one at a time | The neuron reads only two side rays | S1b | Medium | S | ✅ | 2026-12-17: [S1c part 3](studies/S1c.md). S1b's fine sweep reproduced exactly; every addition measured on `monza_cw` (fastest safe throttle, 0.19 today): bias 0.1925, centre ray 0.185, speed 0.1975, heading error 0.1925, ±30° rays **0.235** (post hoc extension above the sweep's 0.23 top). The ±30° rays finish all ten starts at a fixed throttle (318 s, limit 363 s) and `monza_ccw` too, so S1b's "it is the brake" was too strong |
| L1.4 | Drive with growing sensor noise | No noise, so "10 of 10" says little | 1.5, 1.10, S1 | Medium | S | ✅ | 2026-12-17: [S1c part 4](studies/S1c.md). S12's numbers reproduced exactly; task 12.2's noise, σ 0.25–8 m, ten seeds a level (100 drives). Largest σ at which ≥ 90 % finish: old neuron 0.25 m on the loop (75 of 100 at 0.5 m, 6 at 1 m; never finishes Monza); braking driver **4 m** on the loop and on `monza_cw`, with the same steering neuron. Not speed margin (it is faster in the old neuron's crash bends) |
| L1.5 | Measure how much results depend on grip, drag and braking | Physics values were never tuned | 1.3 | Medium | S | ◑ | 2026-12-17: [S1c part 5](studies/S1c.md). Known numbers and S12's reproduced; 10 changed cars × 4 conclusions. Throttle 0.24 holds only with v1 drag and ≥ v1 grip; "no fixed throttle finishes Monza" breaks only with grip × 1.25; the braking driver holds except brakes × 0.25; the ±30° rays fail with grip × 0.75 and drag × 0.5 (the stall rule stops any throttle < 0.125 off the line). **Remains:** whether physics v1's values are realistic (D2 A, `future/physics-v2/`), and the engine's 8 m/s², not varied |
| L1.6 | Start at 0 to 30 m/s | Other starting speeds untested | S1 | Low | S | ✅ | 2026-12-17: [S1c part 6](studies/S1c.md). Speed 0 reproduces S1b and part 1. The old neuron finishes the loop 10 of 10 from 0 to 20 m/s and crashes all 10 from 25 and 30 m/s (it needs about 400 m of drag to shed 5 m/s); never finishes `monza_cw`. The braking driver finishes all 140 drives, at most 2.1 s faster from a flying start |
| L1.7 | Measure the radius the car really drove | The bend's grip speed is only an estimate | S1b | Low | S | ✅ | 2026-12-17: [S1c part 7](studies/S1c.md). S1b's 22 baseline crash reports reproduced; both radii reported per crash. Every car was at its grip limit on an arc of v² / 9 (35–41 m, 1.3–2.3 times the centre line). The braking driver's line through the same places is tighter at 10 of 22 (Monza's tight chicanes, taken at S1b's grip speed) and wider at 12 (2–4 m/s faster): the centre-line estimate is right in chicanes, cautious in open bends |
| L1.8 | Save a neuron's drive from the live view (optional) | Only keyboard drives can be saved | 1.7 | Low | M | ✅ | 2026-12-17: deferred by the user's decision. 2026-12-19: cleared in limitations Phase 5, for every driver except the keyboard (which keeps Record). "Save drive" in the Environment view writes the drive the session remembers (L5.6) as a dataset `<time>-live-<tag>` (`save_drive`, teacher kind `live`, ADR-115, API v1.41); cars that share a driver are all saved, with one network per car only the selected one; the file names the driver, and lists every setting of a neuron with the step it drove from. Proof: the saved settings give every saved action again (10 cars on the loop, 25,876 frames), the three experts' live drives equal `nd demo-record`'s datasets in all eight arrays, a saved start and its actions meet the saved observations again, all bit for bit; imitation trains on a saved drive; held-out tracks and six other cases are refused and write nothing; two planted bugs failed 4 and 1 tests. Full suite 3,413 passed, 1 skipped; browser suite 119 passed. Decisions 2026-12-19 (all recommended): save after driving, all cars that share a driver, moved weights listed. Commit `limitation L1.8: ...` |

### Phase 2 — Multilayer network and Network view

Proposed study: S2c (random brains, continued).

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L2.1 | Train with and without the heading-error input | Nobody checked whether being told the road's direction is a fair input, or how much it helps | 2.5 | High | L | ✅ | 2026-12-17: deferred by the user's decision to limitations Phase 5, after L5.2. 2026-12-19: cleared. Study S2e ([S2e.md](studies/S2e.md), ADR-111): `network.blind_inputs` holds the 16 first-layer weights from an input at exactly 0 (imitation, DAgger, GA, REINFORCE, actor-critic, PPO; random search and ES refuse it; tests prove the output never depends on the input). Imitation, the GA and PPO of S11, seeds 20–29, trained again blind to the heading error (30 runs, each from its twin's network minus the 16 weights), validated, both picks driven on the 40 test roads and the 23 circuits. No Δ on the test roads is clear: imitation −0.018, GA +0.006, PPO −0.063; 29 of 30 runs lap (median first lap: imitation epoch 2 → 2, GA 4.26 → 2.97 M, PPO 0.45 → 0.62 M); blind imitation stays clearly ahead of the blind GA (+0.214) and PPO (+0.226). Blind networks are less one-sided (all three) and blind imitation and GA drive the circuits clearly further. Predictions: H1, H2, H4 hold, H3 fails (PPO's loss not clear). Failure replayed: PPO seed 28's blind run never learned to move; it brakes at a standing start where the heading error is 0; 9 of 10 blind clones stall the same way at one gentle road's two starts. Answer: the earlier comparisons measured the methods, not the hint; observation stays v1. Guards 30/30, 1,619 checkpoints all 0; about 1 h 22 min of computing. Decisions 2026-12-19 (all recommended): PPO's critic sees all 7 inputs, H1–H4, the validation rule, six learners accept `blind_inputs`. Study script `e7c47a1`, `2e8a1b1`; commit `limitation L2.1: ...` |
| L2.2 | Add He initialisation | Only Xavier and uniform starting weights exist | 2.4, S2b | Low | S | ✅ | 2026-12-17, commit `limitation L2.2: add He initialisation` on `limitations-phase-2`. Scheme `he` (ADR-101): weights evenly from ±√(6 / n_in), variance 2 / n_in; every config's `init_scheme` accepts it, every default stays `xavier`. Tests: the worked example (a = 0.9258 for 7 inputs), the variance, and a 3-layer ReLU stack whose signal keeps its size under He and falls to 0.25 under Xavier. A planted bug (Xavier's formula under `he`) failed 3 tests. L2.3 and L3.1 can use it |
| L2.3 | Repeat the random-brain study with other activations and starting weights | Only tanh with Xavier was tried | S2a | Medium | M | ✅ | 2026-12-17: [S2c part 1](studies/S2c.md). Tanh/Xavier reproduced S2a's summary exactly; 9 kinds × 2,000 brains (hidden tanh, ReLU, sigmoid × Xavier, He, uniform 0.5). General to all nine: the start's coin flip (48–50 % never move), no circling (≤ 104°), crashers wired like coin flips (1.87–2.02 of 4 signs right). Kind-specific: He doubles tanh's starting steer (0.399 against 0.192) and finishes 7 against 1; sigmoid hidden layers steer hard but 14–19 times less sensitive to the walls, crash soonest (2.5–2.9 s), never last. H3 partly (ReLU/uniform, not ReLU/Xavier, is softest, a near tie), H7 not (ReLU/He: 3 of 5 long drivers well wired) |
| L2.4 | Measure a brain's wiring over its whole drive | Wiring was read at one moment, the last decision | 2.12, S2a | Medium | S | ✅ | 2026-12-17: [S2c part 2](studies/S2c.md). Steer's side-ray signs at every step of S2a's 1,038 moving brains (201,979 steps): 82 % keep all four signs the whole drive; only 5 % of rays change, and those are weak (median \|s\| 0.025 against 0.222). S2a's H4 stands: crashers average 1.957 rays right over the drive, the same as at the last decision; long drivers 13 of 14. The last decision matches the drive for 89 % (H9 predicted ≥ 90 %); all 63 misses are crashers, whose last second holds 40 % of their sign changes |
| L2.5 | Check the straight-line breakdown on many drives | It was checked on four cars only | 2.12, S2a | Medium | S | ✅ | 2026-12-17: [S2c part 3](studies/S2c.md). The breakdown on every window of S2a's 1,038 moving brains (171,000–201,000 windows per length): within 0.06 for 99.9 % of one-step and 97.8 % of one-second windows; where an output moved by ≥ 0.05 in a second, within a quarter of the change 86 % of the time. Misses are mostly ray jumps (78.5 % of steer misses, 82.7 % of throttle, in 19 % of windows; H14 predicted ≥ 80 %); the rest cross tanh's bend. The mean of the slopes at both ends is within 0.06 for 99.7–99.9 %. The what-if panel is unchanged |

### Phase 3 — Loss, derivatives and backpropagation

Proposed study: S2d (activations, continued). These are toy tasks, so training is quick.

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L3.1 | Repeat the activation study with He initialisation for ReLU | ReLU was judged with starting weights meant for tanh | 3.9, S2b | Medium | S | ✅ | 2026-12-17: [S2d part 1](studies/S2d.md), commit `limitation L3.1: ...` on `limitations-phase-3`. ReLU/Xavier reproduced all 240 S2b runs; 300 He runs at 5 rates. He starts as the Xavier network times K = 2.4–17 (same dead neurons, exact) and lowers ρ 2.2–6.4 times. XOR: He as good or better (3 times at depth 3; 4 of 10 solved at rate 3, depth 5, against 0). Sine: He 6.5–29 times worse at its best rate (larger first-layer weights move the kinks slowly; it diverges at 0.1). S2b's "ReLU fits sine best" holds with Xavier only. H5, H7, H8 failed |
| L3.2 | Give sigmoid larger learning rates and more epochs | Its best rate sat at the edge of the grid in 5 of 6 cases; plateaus may end later | 3.9, S2b | Medium | M | ✅ | 2026-12-17: [S2d part 2](studies/S2d.md), commit `limitation L3.2: ...` on `limitations-phase-3`. 420 runs, 7 rates, 30,000 epochs; S2b reproduced at epoch 3,000 (240 runs). The best rate is now inside the grid everywhere: sine 0.1–0.3 (S2b's top was already best; larger rates diverge or saturate), XOR 10–30. With ten times the epochs every depth solves both tasks (XOR depth 5: 10 of 10 at rate 3, median epoch 10,880): deep sigmoid needs 20–120 times tanh's epochs, it is not stuck for good. H11, H14, H15 failed |
| L3.3 | Add widths, minibatches and more seeds | One width per task, full batch, 10 seeds | 3.9, S2b | Medium | M | ✅ | 2026-12-18: [S2d part 3](studies/S2d.md), commit `limitation L3.3: ...` on `limitations-phase-3`. 3,960 runs. 30 fresh seeds at S2b's rates: every solved pattern, ranking and paired verdict as in S2b (ReLU and tanh fail 5 of 30 at XOR depth 5, all-or-nothing). Widths 4–64: sigmoid loses 4.1–5.1 times per layer at every width; deep sigmoid fails at all; at a fixed rate width protects ReLU (rate 1: 8, 2, 0, 0 stuck from width 4 to 32). Minibatches: 4–14 times faster on sine, deep sigmoid escapes there (9 of 10 with B = 8); on XOR single examples stop deep sigmoid even at depth 3. H22, H23, half of H25 failed |
| L3.4 | Find settings that solve two spirals | The default config was never checked to solve it | 3.7 | Low | S | ✅ | 2026-12-18: [S2d part 4](studies/S2d.md), ADR-102, commit `limitation L3.4: ...` on `limitations-phase-3`. Task 3.7's default (SGD 0.5, 5,000 epochs) solves 2 of 10 seeds (median 98 % of points right, worst 52 %); it needs 20,000 epochs. Chosen on seeds 0–4 by a rule fixed beforehand: Adam 0.003, 2,000 epochs; it solves 10 of 10 confirmation seeds (5–14) and every point between the training points. Now the shipped default (`configs/toy_two_spirals.yaml`, `train_toy.py`) |

### Phase 4 — Optimisers and experiment basics

Proposed study: S3b (optimisers, continued).

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L4.1 | Give RMSProp smaller learning rates, down to 0.0001 | Its best rate was the smallest one tried, so the comparison may be unfair | 4.8, S3 | High | S | ✅ | 2026-12-18: [S3b part 1](studies/S3b.md), commit `limitation L4.1: ...` on `limitations-phase-4`. S3 reproduced (80 runs). RMSProp at 0.0001 and 0.0003 on the tuning seeds: medians 0.0073 and 0.0021 against 0.0018 at 0.001, so the best stays 0.001, now inside the grid; S3's test runs were already at it. Ranking unchanged on the test seeds: Adam − RMSProp −2.29, Momentum − RMSProp −1.37, RMSProp − SGD −0.48 (log₁₀, all intervals below 0). H2 failed (predicted 0.0003) |
| L4.2 | Add learning-rate decay and weight decay | Neither exists; a fixed rate hovers around the minimum, and weights can grow freely | 4.4, 4.5, 9A.1, 9A.2 | Medium | M | ✅ | L6.4 and L9.3 need it. 2026-12-18: `lr_half_life` and `weight_decay` for every optimiser and every config section (`core/optim/decay.py`, ADR-103), off by default and left out of resolved configs, so every old config, run and test is unchanged; worked examples in `tests/core/optim/test_decay.py`. [S3b part 2](studies/S3b.md): S3 reproduced (50 runs); with h = 500 the final loss fell 900–5,700 times in RMSProp's four hovering conditions and the tail range fell in all six; RMSProp 0.1 with h = 250 ends at 0.000015 (fixed 0.036); at the best rates decay slows every run. λ shrinks ‖θ‖ in order (27.5 → 5.1); λ 0.1 and 1 cut the final validation loss 0.097 → 0.059 and 0.050. H6, H9, H11, H13 failed as written |
| L4.3 | Repeat S3 on a second task and network, with a larger validation set | One small network on one smooth task; 16 validation points | 4.8, S3 | Medium | M | ✅ | 2026-12-18: [S3b part 3](studies/S3b.md), commits `limitation L4.3: ...` on `limitations-phase-4`. S2d and S3 reproduced (25 checks). Two spirals [2, 16, 16, 1], 10 rates × 4 optimisers: best rates SGD 3, Momentum 3 (both inside a grid extended to 100, post hoc), RMSProp 0.1, Adam 0.1; by final loss RMSProp, Adam, Momentum, SGD, but the top three solve 10 of 10 and the order measures output confidence (post hoc); Adam fastest and usable over 0.001–0.3; SGD solves 5 of 10. 192 fresh validation points: big network ratio ≥ 1.5 in 10 of 10 (16 points: 8), small ≤ 1.2 in 8 of 10; 16 points off by a median 23 %. H17, H18, H20, H21, H22 failed as written |
| L4.4 | Run the PyTorch cross-check automatically on GitHub | It runs only by hand, so a later bug could slip past | 4.9 | Medium | S | ✅ | Adds a CI job; `src/` stays PyTorch-free. 2026-12-18: job `reference` in `.github/workflows/ci.yml` (PyTorch 2.16.0 CPU wheels, fetched for the job only) runs `reference/torch_check.py` and `tests/reference` on every push and fails if the tests skip. Its exact steps passed in a fresh Linux container (`ghcr.io/astral-sh/uv:python3.12-bookworm-slim`, 39 s); with PyTorch missing the step fails, with Adam's bias correction planted off by one the job fails. The whole `python` job in the container found one Windows-only guard (fixed). The first GitHub run comes with the user's push |
| L4.5 | Extend the cross-check to minibatches and the explanation maths | Only full-batch training is compared | 4.9 | Low | S | ✅ | 2026-12-18: `reference/torch_check.py` gains three groups: minibatch training (sine B 16, xor B 1, each optimiser, PyTorch fed our loader's very batches), explanations (sensitivity of the outputs and a hidden layer, receipts, the what-if straight-line prediction, for all 16 activation pairs, and the DAG sensitivity of 20 random DAGs with 813 wires) and decay (L4.2's half-life against `ExponentialLR`, weight decay against SGD's `weight_decay` and `AdamW`); all match to 1.8·10⁻¹⁵ or better (decay 1.2·10⁻¹⁴) in the Linux container; two new controls fail as they must; a planted bug (the DAG backward pass in forward order) fails its group |
| L4.6 | Offer a class-balanced validation split | The split is purely random | 4.1 | Low | S | ✅ | 2026-12-18: `train_val_split(..., balanced=True)` holds back round(f · n_c) of every class, walking the random split's own shuffle; toy configs take `training.val_split: random | balanced` (ADR-104; `balanced` only for xor and two_spirals, with `val_fraction` > 0; stored in the run folder only when balanced). XOR f = 0.5 holds back one 0 and one 1 for seeds 0–99 (random, seed 4: both 0s); two spirals f = 0.25: 25 and 25; the recorded old splits (XOR seeds 0–5, noisy_sine seed 0) are unchanged; a planted bug (one quota for all classes) fails 5 tests |
| L4.7 | Compare runs: show each group's optimiser and rate; speed up large loads; add touch zoom | Groups show only a name; 20 long runs take seconds to load; no pinch zoom on touch screens | 4.7b, 4.8, 4.10 | Low | M | ✅ | 2026-12-18: the legend names each group's optimiser and rate ("sgd η 0.05", from its first run's config); curves thinned to the first, lowest, highest and last point per pixel column and built once per answer; the loss charts' `Math.min(...)` spreads replaced by `extent`; two fingers pinch the track view (`pinchCamera`). S3's 20 runs × 5,000 epochs, median of 7: tick to drawn chart 791 → 728 ms (the browser's part 81 → 28 ms; the server's 1.9 MB answer, about 0.7 s, is unchanged by D8), a run line's path 65,009 → 8,315 characters, a hover update 50 → 31 ms. Vitest 400/400 (worked examples), Playwright 112/112 incl. a real-touch pinch test; planted bugs (inverted pinch ratio, thinning without the extremes) fail 5 tests |

### Phase 5 — The Driving Exam, baselines and training tools

**The most important phase here: later phases build on L5.1 and L5.2.**

> 2026-12-18, by the user's decisions on the phase Brief (local task notes): L5.1 is split into L5.1a, L5.1b and L5.1c; L2.1 (Phase 2) and L1.8 (Phase 1) are done in this phase and keep their IDs and rows. Order: L5.1a → L5.2 → L5.1b → L5.1c → L2.1 → L5.3 → L5.4 → L5.6 → L1.8 → L5.5, L5.7, L5.8, L5.9 (L5.1d, added 2026-12-18, right after L5.1c). A real-circuit test set (23 circuits) is built in L5.1a.

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L5.1a | Generate training, validation and test roads and the real circuits; let the score and reward methods (random search, GA, ES, NEAT, REINFORCE, actor-critic, PPO) train on several roads | One training track: stated in nearly every study | 2.12, 7.9, 9A.3, 9B.6, 10.9, 12.1, 12.2, S2a–S12, FINAL | High | L | ✅ | 2026-12-18: cleared. Track v2 with split `validation` and three road sets (10 training, 8 validation, 40 test roads; ADR-105); a `tracks` list for random search, GA, ES, NEAT, REINFORCE, actor-critic and PPO, start k on road k mod K, car i on road i mod K (ADR-106); 23 real circuits from GPS (MIT), every fix listed (ADR-107). Proof: the 7 shipped configs identical to the old code at 2 units (`compare_runs`); each method on the 10 training roads identical twice; inputs check passed; all 23 circuits pass the four checks, expert 115 of 115 laps; tests in `tests/env/test_road_sets.py`, `test_circuits.py`, `tests/learn/evolution/test_several_roads.py`, `tests/learn/rl/test_multitrack.py`, `tests/experiment/test_several_roads_config.py`; commit `limitation L5.1a: ...`. The training-track rule for multi-road runs moves into L5.2, Race generation of them into L5.1c |
| L5.1b | Let the teacher methods (imitation, DAgger, distillation) learn on several roads | The expert records and DAgger collects on one road | 6.4, 8.4, 11.4, FINAL | High | M | ✅ | 2026-12-18: cleared (done before L5.2 by the user's choice). Dataset v2: a recording on several training roads lists its roads and each road's world rules, every episode names its road, start k on road k mod K; one road still writes v1 byte for byte (ADR-108). `nd demo-record --tracks`, `dagger.tracks` (car c on road c mod K), `demo-merge` across roads, `--starts-from` on v2, a Road picker in the Datasets tab (API v1.36). Proof: an expert dataset over the 10 training roads (45,842 frames, 2 drives a road) recorded twice identical; imitation (2 epochs, 2,881 numbers) and DAgger with the 10 roads (3 rounds, 3,697 numbers) identical twice; a network teacher over the 10 roads taught a student; `imitation.yaml` and `dagger.yaml` identical to the old code at 2 units; `reproduce.py --inputs` passes; all 134 datasets load; `datasets.spec.ts` passes with the road picker; tests in `tests/learn/supervised/test_dataset_v2.py`, `test_dagger_roads.py`; commit `limitation L5.1b: ...`. A teacher run trained on several roads is distilled only with `--unit` until L5.2 |
| L5.1c | Study S13: do several training roads change the order of the methods, or teach the general rule? | Nobody tested it (FINAL, "What to study next" 1) | FINAL, S11, S12 | High | L | ✅ | 2026-12-19: cleared. Study S13 ([S13.md](studies/S13.md)): the 9 methods from scratch, seeds 20–29, trained again on the 10 training roads (90 runs, each starting from its one-road twin's network; the expert's dataset on the 10 roads, 45,842 frames), validated, both picks driven on the 40 test roads and the 23 circuits. On the test roads 8 of 9 methods gain (7 clearly), most on the tight band (median Δ of the 7 score and reward methods +0.267); 8 of 9 less one-sided; imitation alone loses (−0.151, tight −0.301, clear), DAgger gains +0.341 and finishes every test road in 6 of 10 seeds; with 10 roads imitation is clearly behind NEAT and PPO, ahead of none. Predictions: M1, M3, M4, M5 hold (M5 because no GA run laps all 10 roads within 10 M), M2 and M6 fail. Failure replayed: imitation seed 20 brakes for a 13.1 m bend but barely steers. Guards 90/90; about 7 h of computing (the RL methods about 3× slower per run on 10 roads). Decisions 2026-12-18 (all recommended): S11's dataset recipe on the 10 roads, the validation rule for both twins, M1–M6, Race generation moved to L5.1d. Commit `limitation L5.1c: ...` |
| L5.1d | Race a GA generation trained on several roads | "Race generation" refuses a run trained on several roads (ADR-106 promised it with L5.1c) | L5.1a, ADR-106 | Medium | M | ✅ | 2026-12-19: cleared. Start k races on road k mod K, at its fraction of that road's length and against its time limit, as `drive_population` scored it; the run's roads are read from `tracks/` (`RunLibrary.road`, split `train` only); the scenario message carries the road's outline when the server's track list lacks it; `start_roads` names every start's road in the Start note, the Timeline's start picker and the outcome grid; the outcome grid and ancestry of such runs answer too (they were refused); `configs/ga_roads.yaml` (API v1.38, ADR-110; decisions: both recommended). Proof: every start of a 3-road GA run, 2 generations, ghost included, equals `evaluate_genomes` and the saved arrays to the last digit; S13's GA seed 20, generation 16, all 10 starts: 500 drives, 0 differences; planted bugs (every start on road 0; road 0's time limit) fail 6 and 4 tests; `population.spec.ts` races `ga_roads.yaml` and moves to start 8 on `train_tight_01_mirror` without fetching the outline; Python 3,260 passed; Vitest 402; Playwright 112 + 3 timing failures that passed on re-run (L5.5). Commit `limitation L5.1d: ...` |
| L5.2 | A checkpoint rule that does not stop at the first lap, read on separate validation roads | The rule saturates: every network that laps looks equally good | 5.7, 8.1, 8.3, 11.2, S7, S8a, FINAL | High | M | ✅ | 2026-12-18: cleared. Decisions (all recommended): multi-road training rule from the run's own training deal, V2 on 6 checkpoints a run, predictions V1–V5, `training` stays the default (ADR-109). Validation score V: every checkpoint on the 8 roads of `tracks/validation/`, 5 centred starts, 2 laps; `nd validate` writes `validation/unit_<n>.json` (and `training_roads/unit_<n>.json` for runs on several roads, whose training rule now reads them: Compare and distillation no longer refuse them); Compare methods offers "Chosen on validation roads" (API v1.37). Proof, Study S11b (`docs/studies/S11b.md`, S11's 130 runs, nothing trained; script committed first, 2ff6444): ties for the top in 110 of 119 lapping runs under the training rule, 1 of 119 (0.8 %) under the validation rule (V1, criterion ≤ 10 %); median ρ(V, test Q) 0.96 (V2); validation pick better on the 40 test roads, median +0.038 [+0.012, +0.107] over the 90 runs from scratch (V3); not more on tight roads (V4 ✗), circuits +0.018 not clear (V5 ✗); about 3 times the selection steps. A 2-generation GA on the 10 training roads validated, picked by both rules and distilled; tests in `tests/experiment/test_validate.py`, `tests/learn/test_study_s11b.py`, `test_method_compare_api.py`, `compare-methods.spec.ts`; commit `limitation L5.2: ...` |
| L5.3 | A second, faster expert that uses the width of the road | The expert follows the centreline, 4.5–10 % slower than the ideal lap; every teacher result is about this one expert | 5.3, S12, FINAL | Medium | L | ✅ | 2026-12-19: cleared. Two racing experts on the line of least bend (`env/driving_line.py`, ADR-112, API v1.39): `racing_expert` (the first expert's 80 % of the grip and 70 % of the brakes, line within 3.5 m) and, by the user's wish, `racing_expert_full` (all of both, within 4 m); `nd demo-record --teacher`, `dagger.expert`, `nd baseline --name`, the Driver menu. Proof: both finish every start on the 6 exam-folder tracks, the 40 test roads and the 23 circuits; 2 laps of `train_loop_01` in 61.4 s (−6.5 %, target ≤ 62.3 s) and 56.3 s (−14.3 %) against 65.6 s; the first expert unchanged (its datasets recorded again byte for byte, a default DAgger run identical to the old code's). Study S5d ([S5d.md](studies/S5d.md)): imitation and DAgger of S11, seeds 20–29, taught by each (40 runs against their twins). The faster teachers teach worse: Q on the test roads, imitation −0.563 and −0.702, DAgger −0.105 and −0.264, all clear; 1 and 0 of 10 imitation clones ever lap the loop (twins 10), DAgger 10 and 7 of 10, about 2 and 4 s a lap faster than their twins. E1 and E5 hold; E2, E3 and E4 fail. Open, for Phase 6 (S5e): why a racing line is harder to copy |
| L5.4 | A second smoothness measure | One big correction and constant jitter look the same | 5.2 | Medium | S | ✅ | 2026-12-19: cleared. Steering reversals per second (a reversal: the steering has come back by at least 0.05 from its furthest point; ADR-113): `metrics.reversal_steps`, `steering_reversals`, `reversal_rates`, printed by `nd exam` under the card, never stored; exam v1 unchanged. Proof: the worked example ties on smoothness (0.2) and gives 0 against 4 reversals; two planted bugs (steering after the end counted; the phase Brief's neighbour rule) fail 1 and 2 tests; Study S11d ([S11d.md](studies/S11d.md)): the 130 networks of S11's 13 methods took their exams again, all 130 cards equal the stored ones; 91 of 360 pairs that tie on smoothness differ at least twofold in reversals (example: REINFORCE seed 20 and GA → student seed 22, both 0.0105, 0.32 against 2.09 per second). J1, J2, J3 hold (PPO's lower rate than the GA's is not clear), J4 fails (imitation 0.23, DAgger 0.29). Post hoc: 70 % of reversals come with a ray jump, and GA students inherit their teacher's chatter. Decisions 2026-12-19 (both recommended): the rule, and where it is shown. Study script `925d94e`; commit `limitation L5.4: ...` |
| L5.5 | Fix the timing-sensitive browser tests and make their ports adjustable | Some tests fail now and then; they take over your own open server | 5.6, 5.7, 6.2, 7.6, R1, X4 | Low | M | ✅ | 2026-12-20: cleared. Re-check: of the 14 tests ever reported as failing by chance, 3 still did (29 of 700 repeats: GA race 23 of 50, camera 5, neuron 1). Causes: tests acting before the app had answered, now shared waits in `web/e2e/helpers.ts`; two tests counting datasets that other tests were saving; "Could not load" staying in the Timeline and Toy lab after a list had arrived (fixed in the app); the run list reading all 989 folders on every request (now each folder again only when its files changed, 0.25 → 0.03 s); Windows refusing a connection (`net::ERR_NO_BUFFER_SPACE`, 1 of 1,134 openings), which left a page blank: the tests now open the built app, 12 files instead of 134. Own servers on 8001 and 5174, changed with `ND_E2E_API_PORT` and `ND_E2E_WEB_PORT`, never reused (ADR-116). Proof, final code: the 14 tests and 2 more × 50: 800 of 800; camera and neuron × 200: 400 of 400; full suite 3 times in a row 120 of 120 (1.0–1.1 min, was 1.7); 0 connections on 8000 and 5173 meanwhile; other ports pass, a bad or taken port stops with a message; Vitest 408; Python 3,417 passed, 1 skipped. A refused connection or a crashed browser tab can still fail a run, estimated at about 1 run in 100 for the first. Decisions: ports (D12 A), `.env.example`, both app faults, built app (all recommended). Commit `limitation L5.5: ...` |
| L5.6 | Store and scrub a whole drive | Only the last 60 s can be inspected | 2.11, 5.9 | Low | M | ◑ | 2026-12-19: the limitation itself is cleared; the task's speed criterion is missed in one layout, as it was before. The live session keeps the whole drive, or the last part that fits in 100 MB (R = min(L, M // b) steps, b = 121 bytes per car + 8; ADR-114, API v1.40); the look-back strip covers all of it, each column's largest and smallest step drawn; the track shows 60 s, around the step looked at. Proof: a 10-car network replay of Monza, 6,578 steps, equals `run_episode`'s recording in every stored number, bit for bit; in the browser the same replay scrubbed from its end to step 0 and to step 958 shows exactly the sensor, input and output values shown live; no track or circuit with up to 201 cars exceeds 100 MB or keeps less than a minute (longest replay, Spa 872 s: 31.9 MB, whole; 100 cars on Monza: last 275 s); four planted bugs fail 6, 4, 3 and 2 tests; Python 3,393 passed, Vitest 407, 21 Playwright tests. Speed, old and new code in turn: 50 cars 180 s into Monza 30.4 → 30.6 updates a second (6 runs each). **Remains:** in the All layout a 50-car race gets 27.6 frames a second instead of 30 (28.1 with the old code, 4 runs each); taken up in LV.4. `POST replay` stays unbuilt: a drive is forgotten at a reset or a closed tab. Decisions 2026-12-18 and 2026-12-19 (all recommended): D13 A, 60 s on the track, the whole drive on the strip. Commit `limitation L5.6: ...` |
| L5.7 | Make toy runs resumable | A stopped toy run starts over | 5.5, 5.7 | Low | S | ✅ | 2026-12-20: cleared. `ToyLearner` saves and restores its weights, the optimizer's running averages and step count, and the shuffling generator, so `nd resume` accepts every method (ADR-117). The state is saved about once a second and after the last epoch: every epoch would make the two-spirals run take 4.4 s instead of 1.8 s; once a second costs about 1 %. Proof: 4 optimizers × full batch and minibatch × with and without decay continue bit for bit through the state file; a run that failed in epoch 42 and a real `nd train` process killed while training, each finished by `nd resume`, equal the uninterrupted run in every metrics line, checkpoint and final state; leaving out the step count, the generator or the running averages fails 11, 8 and 13 of 19 tests. Suite 3,437 passed, 1 skipped |
| L5.8 | Start sweeps from the app, and remember launched runs after a restart | Only single runs; a restarted server forgets what it launched | 5.8 | Low | M | ✅ | 2026-12-20: cleared. The Seeds field takes one seed or several (`0-4`), which start one `nd sweep` (D14 A); each launch is a line of `runs/.launches/launches.jsonl`, read by the next server; every run's `meta.json` names the process that trains it (pid and start time), so a run killed from outside shows as killed, wherever it was started; Stop on a run of a sweep ends the sweep (ADR-118, API v1.42). Proof: a browser test launches a 2-seed sweep and finds both run folders; a launched sweep's runs equal runs trained directly; in the browser, a server was stopped, one of its runs killed, and a new server showed the sweep completed, one run still training (and stopped it) and one killed; the same tests pass on Linux; comparing pids only, or not reading the log, fails 1 and 3 tests. Suites: Python 3,446 passed, 1 skipped; Vitest 409; Playwright 121 |
| L5.9 | A clean-up command, and a faster database check | Test runs, logs, datasets and `runs/.repro/` (about 70 retrained runs) pile up; `db check` loads every run at once | 5.5b, 5.8, 6.1b, 6.6, 6.7, 12.6 | Low | S | ✅ | 2026-12-20: cleared. `nd clean` (ADR-119, D15 A) lists test runs and datasets except the newest of each kind, runs that ended before their first checkpoint, launch logs older than 7 days and `.repro/`, and deletes them only with `--yes`, their database rows too. Never a study's run, one that may be training, anything a kept run or dataset names (followed to the end) or a study cache. On today's folders it lists 419 items, 357 MB; deleted at the user's request the same day, and `db check` still matched (842 runs). Tests: each rule, a chain of three names, a folder in use left whole, the database still matching; three planted bugs each fail one. `db check` compares one run at a time: 1,037 runs in 59 s and 0.31 GB (before: 132 s, 9.2 GB), the same lines on today's database and on a copy with 12 planted differences. Suite 3,454 passed, 1 skipped |

### Phase 6 — Supervised imitation

Proposed studies: S5e (what the teacher shows) and S5f (when to stop, and DAgger). (Renamed 2026-12-19 from S5d and S5e: limitation L5.3's study took the name S5d.)

> 2026-12-20, by the user's decisions on the phase Brief (local task notes): L6.1 is split into L6.1a (the recorder) and L6.1b (study S5e). Further studies: S5g (L6.4), S5h (L6.5), S5i (L6.7, L6.6). Order: L6.1a → L6.8 → L6.9 → L6.2 → L6.4 → L6.1b → L6.3 → L6.5 → L6.7 → L6.6.

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L6.1a | Short recovery drives for the recorder: wide starts, higher start speeds, a cut after a few seconds | The expert can only be recorded from rest and over whole laps, so its data hardly ever steers beyond 0.29 of full lock | 6.1a, 6.5, S5b | High | M | ✅ | 2026-12-20: cleared. `nd demo-record --start-overspeed X` (random starts up to X m/s above the expert's planned speed, at most 30) and `--cut-after T` (random drives cut after T s, status `truncated`), for the experts and network teachers; the exam-like starts stay whole laps; no dataset version change (ADR-120). Proof: (1) the same command twice gives the same `dataset.npz`, for both recipes; (2) the stored default, wide and S13 datasets recorded again are byte-identical, metadata included apart from name, time and commit; (3) whole laps plus 380 two-second drives from rest (±3 m, ±20°) on the 10 training roads: 5.54 % of the file's frames beyond 0.29, median of seeds 0–4 (4.64–6.09 %; S13's dataset 0.01 %). Starts up to 8 m/s too fast give only 0.75 %, but 3.1 % of their short-drive frames brake harder than any whole lap does; the expert crashes in 13–18 % of them (kept). The cut is 2 s, not the 5 s first approved (at most 2.4 %), by the user's decision. Three planted bugs fail 3, 2 and 2 tests; a 2-epoch imitation run trained on one; the Datasets tab shows both; suite 3,473 passed, 1 skipped. Commit `limitation L6.1a: ...` |
| L6.1b | Study S5e: what should the teacher show? | Nobody tested other demonstrations: tight roads, wide starts, higher speeds | 6.1a, 6.4, 6.5, S5a, S5b, S7, S13, S5d | High | L | ☐ | Needs L6.1a |
| L6.2 | Test "stop a few epochs after the first lap" on fresh seeds | The best stopping point was found after seeing the results | 6.4, 8.4, S7 | High | M | ✅ | 2026-12-20: cleared. Study S5f part 1 ([S5f.md](studies/S5f.md); predictions committed first, `cc108fb`): 20 imitation runs on fresh seeds 30–49, 100 epochs, one road; the rule "first lap + 2 epochs" against three others on the 40 test roads, Q with 95 % intervals over seeds. Clearly better than the first lap (+0.075, +0.029 to +0.123, 17 of 20 seeds) and than epoch 100 (+0.318, +0.181 to +0.507, 20 of 20), clearly worse than the validation rule (−0.130, −0.183 to −0.072). W1 and W2 hold, W3 fails. The median gain over the first lap is 0 on gentle roads and +0.113 on tight ones. Proof of the script: it gives S11b's 20 stored picks and scores exactly; a planted bug fails 3 tests; suite 3,485 passed, 1 skipped. Open *(descriptive)*: V suggests a longer wait, about 8–12 epochs, which would need its own fresh seeds. Commit `limitation L6.2: ...` |
| L6.3 | Compare DAgger with cloning, round by round, at equal training | S7 mostly read DAgger as plain cloning, so it was hardly tested; in S12, 7 of its 10 networks come from round 1 | 6.6, 6.7, 8.2, 12.2, S7, S12 | High | L | ☐ | Includes equal gradient steps |
| L6.4 | Find why driving collapses while the loss falls, in every seed | The cause was shown in one inspected case | 6.4, S5a | Medium | M | ☐ | Also tests weight decay (L4.2) |
| L6.5 | Failures from moving starts, and the unexplained +30° weakness | All starts were from rest; the asymmetry has no explanation | 6.5, S5b | Medium | M | ☐ | |
| L6.6 | Another person, or a smoother session, as the human teacher | One person, one sitting, one keyboard | 6.7, S5c, FINAL | Medium | M | ☐ | **Needs you or a friend to drive** |
| L6.7 | Let the expert relabel your own drives | Only the same starting points were matched, not your own states | 6.7, S5c | Medium | S | ☐ | |
| L6.8 | Keep the database right after a DAgger run | Its last update is written after the database copy, so the row goes stale | 7.9, 8.3, 8.4, 12.1 | Low | S | ✅ | 2026-12-20: cleared. `save_dagger_dataset` copies the run into the database once more after it has written the dataset's name into `meta.json`, as `nd exam` does; every path to a DAgger run goes through it (the three commands and the study scripts). Proof: the new checks failed on the old code for train, sweep and resume and pass now, and fail again when the copy is made before the name is written; from the command line, a trained run, a 3-seed sweep and a run killed after round 4 and resumed to round 12 each pass `nd db check` without a rebuild; about 0.04 s per 10-round run; suite 3,473 passed, 1 skipped. Commit `limitation L6.8: ...` |
| L6.9 | Browser test for an imitation run; let the app use other dataset folders | No browser test covers one, so on CI the tour's stops 7 and 8 find no run; app launches always use `data/demos/` | 6.3, 12.4 | Low | S | ✅ | 2026-12-20: cleared. Runs and sweeps started from the app get the server's datasets folder (`Launcher`, `nd train --datasets-dir`), and a DAgger run saves its collected frames there. The browser tests train a 3-epoch clone and a 2-round DAgger run once (tag `e2e`, about 1 min), tour stops 7 and 8 must find them, and a new test replays the clone's epochs and drives it as its exam card says. Proof: a clone, a sweep and a DAgger run launched on a dataset that exists only in the server's folder learn from it (the test fails on the old code and with two planted bugs); on a fresh clone of the project without runs the tour and Timeline tests pass 8 of 8, and the tour test fails at stop 7 when the two runs are taken away. The row's "on CI" meant any fresh copy: CI runs no browser tests, and stays so (D11 A). Suites: 3,475 passed, 1 skipped; Vitest 409; Playwright 122. Commit `limitation L6.9: ...` |

### Phase 7 — Genetic algorithm

Proposed study: S6b (what evolution is scored on).

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L7.1 | Score each generation on fresh random starts, and on several roads | The same 10 starts can be learned by heart, and driving elsewhere gets worse | 7.2, 7.5, 7.9, S6, S7 | High | L | ☐ | Needs L5.1 |
| L7.2 | A score that pays for real speed, not for hugging the inside | Progress is measured on the centreline, so the inside line is a shortcut; finish-only scores cannot rank finishers | 7.9, S6 | High | L | ☐ | L10.4 is its RL twin |
| L7.3 | Give S6's comparison arms 10 seeds | Those arms had 5, so many verdicts are "unclear" | 7.9, S6 | Medium | L | ☐ | The first S6 took about 4.5 h |
| L7.4 | Nudge each weight in proportion to its size, and re-tune the defaults | One nudge size for all weights; S6 found stronger mutation helped | 7.4, 7.9 | Medium | L | ☐ | |
| L7.5 | Compare selection pressures, and watch diversity | Tournament and rank selection were never matched; diversity collapsed within 6 generations | 7.3, 7.5 | Medium | L | ☐ | |
| L7.6 | Make the world step faster | It is now a quarter of a generation's time | 7.0b, 7.2 | Low | M | ◑ | 2026-12-17, by 12.3: world step 1.7 times faster, worst-case generation 2.15 → 1.24 s; the sensors are now 66 % of a generation |
| L7.7 | Race a generation on any road | Only on the road it was trained on | 7.6 | Low | M | ☐ | |
| L7.8 | Ancestry: load only what is needed; draw mutated biases | It reads every saved generation; changed biases are only counted | 7.8 | Low | S | ☐ | |

### Phase 8 — Imitation vs evolution

Proposed study: S7b.

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L8.1 | Repeat the main comparison with several roads, the new rule and 20 seeds | "Does a teacher make driving more general?" was left unanswered; ten seeds split into two groups | 8.3, 8.4, S7 | High | L | ☐ | Needs L5.1, L5.2, L6.1, L7.1 |
| L8.2 | The same exam schedule for every method | Imitation got about 109 chances to be picked, DAgger 11 | 8.2, 8.3, 9A.3 | Medium | S | ☐ | Decide before L8.1 runs |
| L8.3 | Compare methods: group by study and show uncertainty ranges | Runs are ticked one sweep at a time; differences show no interval | 5.10, 8.1, X3 | Low | M | ☐ | Adds `study` to the API (ADR) |

### Phase 9 — Advanced evolution

Proposed study: S8c.

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L9.1 | Repeat S8a and S8b on roads a minimal network cannot lap | The loop is too easy, so growing a network had nothing to buy | 9B.4a, 9B.6, S8a, S8b | High | L | ☐ | Needs L5.1, L5.2 |
| L9.2 | Tune NEAT's species settings and test 150 genomes | Untuned; the threshold swings over its whole range, and jumps at 20 genes | 9B.4, 9B.4a, 9B.6, S8b | Medium | L | ☐ | |
| L9.3 | Tune ES with more seeds, combined settings and weight decay | Its settings came from a two-seed pilot | 9A.1, 9A.2, S8a | Medium | L | ☐ | Needs L4.2 |
| L9.4 | Keep ES's best centre, and examine the last update | ES can step off its best network; the last update is never examined | 9A.1, 9A.2, S8a | Medium | M | ☐ | |
| L9.5 | Test whether networks that survive small nudges also generalise | ES's advantage has an explanation nobody tested | S8a | Medium | M | ☐ | Works on existing runs |
| L9.6 | Evolution views for ES and NEAT, and what-if for NEAT | Races, charts and ancestry are for the GA only; the server refuses what-if for NEAT | 9A.1, 9A.2, 9B.4a, 9B.5 | Low | L | ☐ | Could be split in two |
| L9.7 | Correct one sentence in S8b | It says "+0.29" is steering left; positive is right | 10.9 | Low | S | ☐ | A dated correction; no number changes |

### Phase 10 — Reinforcement learning

Proposed study: S9b.

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L10.1 | Shrink the driver's noise to zero by the end, and report both drivers | The exam tests a noise-free driver that PPO never practised with; good drivers can fail it | 10.6, 10.7, 10.7b, 10.9, S9, FINAL | High | L | ☐ | Includes a noisy replay (10.8) |
| L10.2 | A crash penalty that starts at 0 and grows | 3 of 10 PPO runs never lapped; the penalty may teach standing still | S9 | High | L | ☐ | Prediction written first |
| L10.3 | Train PPO on several roads | One training track, weak on unseen roads | 10.5, 10.7, 10.9, S9 | High | L | ☐ | Needs L5.1 |
| L10.4 | Reward time instead of centreline progress | No racing line appeared: the reward pays for the inside of the loop | 10.1, 10.9, S9 | High | L | ☐ | New reward version (ADR); pairs with L7.2 |
| L10.5 | Tune PPO and the critic | Mostly textbook defaults; the steering noise sits on its lower limit | 10.6, 10.7, 10.7b | Medium | L | ☐ | Before L10.3 and L10.4 if possible |
| L10.6 | Try a driver whose random actions stay in range | Actions are cut off at ±1, which slows learning near full throttle | 10.3 | Medium | M | ☐ | |
| L10.7 | More seeds and more centring strengths for S9 | Two verdicts rest on 5 pairs; one strength tried; PPO against the GA is unsettled | 10.9, S9 | Medium | L | ☐ | The first S9 took about 5 h |

### Phase 11 — Hybrids

Proposed study: S10b.

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L11.1 | Fine-tune without forgetting: several roads, or the expert's frames kept in training | Fine-tuning made driving on unseen roads worse in 20 of 20 runs | 11.2, 11.4, S10, FINAL | High | L | ☐ | Needs L5.1 |
| L11.2 | Find why PPO keeps an imitation network but loses an evolved one; tune the second stage | Seen twice, never explained; no second stage was tuned | 11.3, 11.4, S10 | Medium | L | ☐ | Start with less noise (L10.1) |
| L11.3 | Evolve-then-refine where PPO fails alone | PPO never failed in those tests, so evolution had nothing to rescue | 11.3, S10 | Medium | L | ☐ | Needs L5.1 |
| L11.4 | Find why the expert is harder to copy than a network | Two possible causes were never separated | 11.1 | Medium | M | ☐ | |
| L11.5 | Compare methods: count both stages' cost | A hybrid looks cheaper there than it is | 11.1, 11.2, 11.4 | Low | M | ☐ | |
| L11.6 | Keep the starting network inside the fine-tuned run | Deleting the first run makes the second impossible to resume | 11.2 | Low | S | ☐ | |

### Phase 12 — Final study and polish

Reviewed 2026-12-17 from the six Reports, S11, S12, the final report and the reproducibility record.
Proposed studies: S11c (L12.1; named S11b until 2026-12-18, when L5.2 took that ID) and S12b (L12.2). Phase 12's limitations that earlier phases already
list (one training road, the checkpoint rule, forgetting while fine-tuning, RL's noise-free exam, one
expert, DAgger as longer cloning, the DAgger database bug, `runs/.repro/` piling up) are not repeated
here: 12.x is added to their "From" instead.

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L12.1 | Study S11c: train on several roads, test on freshly drawn ones | S11's order of methods rests on learners trained on one loop; its 40 roads are no longer unseen | 12.1, S11, FINAL | High | L | ☐ | Needs L5.1, L5.2; a new road seed; predictions written first |
| L12.2 | Study S12b: train under change (a little sensor noise, a slightly different car each drive) | No learner ever practised with change, so S12 measured what transfers by accident; "sturdier is more general" (H5) is a link, not a cause | 12.2, S12, FINAL | High | L | ☐ | A training option for `env/disturb.py` (ADR); run with L12.1 to test H5 as a cause |
| L12.3 | Tune the GA and PPO for generality, choosing their settings on validation roads | Every method ran with one setting, chosen on the training loop or in a small pilot | S11, FINAL | High | L | ☐ | Needs L5.1, L5.2; held-out roads stay untouched |
| L12.4 | More seeds where S11's and S12's verdicts are narrow | DAgger over the neuron on tight roads and the GA's fastest network (H3) are near-ties among about 30 comparisons; S12 counts only 6 ES and 7 REINFORCE and actor-critic networks, and H2 missed by a hair | 12.1, 12.2, S11, S12, FINAL | Medium | L | ☐ | Fresh seeds; reported beside the old verdicts, which stay |
| L12.5 | Find why some drivers do better on right-hand roads | Imitation's fastest network, and imitation then GA, drive better on right-turning roads although the loop turns left | 12.1, S11 | Medium | M | ☐ | Works on existing runs; post hoc |
| L12.6 | Apply S12's changes together, and at other sizes | Changes were tested one at a time, at sizes chosen in a pilot, and the robustness score R depends on them | 12.2, S12 | Medium | M | ☐ | Nothing trained; drives only |
| L12.7 | Replicate a sample of studies on another machine | Reproduction was shown on one machine; elsewhere last bits differ and a GA can amplify them | 12.6, REPRODUCIBILITY | Medium | L | ☐ | Linux in Docker, like CI; judged on the verdicts, not the numbers |
| L12.8 | Replay a changed car in the app | Grip, drag and brakes cannot be set there, so S12's weak-brake failure can be read but not watched | 12.2, S12 | Low | M | ☐ | Like the start shift today; API version bump |
| L12.9 | Record the BLAS thread count in every run folder | Only `scripts/reproduce.py` knows it, study by study, and imitation's diagnostics depend on it | 12.6, REPRODUCIBILITY | Low | S | ☐ | Run-folder contract bump (ADR) |
| L12.10 | Retrain whole runs, and other seeds, for a sample of arms | Only each arm's lowest seed was retrained, and only its first quarter of units | 12.6, REPRODUCIBILITY | Low | L | ☐ | One full run per method is enough |
| L12.11 | Final report check: counts too, and each number at its place | Counts such as "79 of 90" are checked by hand; a decimal is matched by value, so an unrelated second 0.56 passes | 12.5 | Low | S | ☐ | |
| L12.12 | Tour: check its numbers against the study reports, and warn before it replaces what is loaded | The stop text's numbers are hand copies no test checks; only stop 1 says it replaces the loaded drivers and the neuron's settings | 12.4 | Low | S | ☐ | Could reuse `final_report.py`'s quote check |
| L12.13 | Live view: the network drawer under half busy, and evenly spaced frames | 57 % busy against an aim of 50 %; about twice a second a frame takes 62 ms instead of 31, from Windows' 15.6 ms clock | 12.3 | Low | M | ☐ | A finer server tick once overloaded two open sessions: test with two |

### Visual redesign

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| LV.1 | Use the world selector, or remove it | It is built and tested, but only its own test uses it | S2, M1, R2 | Low | S | ☐ | Your choice |
| LV.2 | Say where a random network came from; remember the ray and trail switches | Planned, never built; the switches reset on reload | M1, R2 | Low | S | ☐ | |
| LV.3 | Draw the what-if in the network diagram | Only its numbers are shown | F1 | Low | M | ☐ | |
| LV.4 | Measure drawing speed in a normal browser | Every timing came from a browser without a graphics card | E1, E2, F1 | Low | S | ☐ | From L5.6 (2026-12-19): also find out why the All layout gets only about 28 frames a second from the server in a 50-car race (task 12.3 measured 30) |
| LV.5 | Small display fixes, and put the decision records back in order | Cut-off labels and tooltips; ADR-056 to ADR-062 are in reverse order | E2, E3, S0 | Low | S | ☐ | Re-check each one first |

---

## Already cleared by later work

Checked so they are not listed above. Phase 1's full table is in its Brief.

| Phase | Limitation | Cleared by |
|---|---|---|
| 2 | No ghost car for a what-if | The live view draws one |
| 2 | No view of the strongest routes back to the inputs | Visual step F1 |
| 3 | Full-batch training only; no train command | 4.1, 4.6a, 4.6b |
| 4 | Optimiser state was not saved | 5.5, for every resumable method |
| 5 | Pooled lap times mixed different tracks | ADR-036 |
| 5 | Random search judged on 5 seeds and 4.5 M steps | S4's extension, S6 and S7 (40 M steps) |
| 6 | No keyboard demonstrations; only mild starts | 6.1b, 6.6 |
| 6 | "Stop at the first lap" was found after the results | Confirmed on fresh seeds in S7 |
| 7 | Generations were too slow | 7.0b |
| 7 | No per-start results and no ancestry | 7.7 follow-up, 7.8 |
| 8 | No budget table | 8.2 |
| 9 | No NEAT learner, files or Network view | 9B.4a, 9B.5 |
| 10 | No RL configs or views | 10.7b, 10.8 |
| 10 | REINFORCE and the actor-critic checked on 3 seeds | 12.1, which trained seeds 20–29 of both for S11 |
| 11 | Hybrids tested on 3 to 7 seeds | S10, with 10 seeds |
| Visual | Cramped on small windows and phones | R1 |

## Left as they are, on purpose

| Limitation | From | Why |
|---|---|---|
| The car model is simple (no tyre slip) | 1.3 | A new model is a project of its own (notes in `future/physics-v2/`). Its results could not be compared with S1 to S11 |
| A ray that grazes a corner makes the reading jump | S2a | Needs a new observation version, which would break comparison with every network trained so far |
| Windows blocks some programs | 0.5, 3.1, 7.0 | A security setting on your machine; working alternatives are in place |
| Last-digit differences between machines | 5.4, 5.5 | Normal for this arithmetic; results repeat exactly on one machine |
| Timings belong to one laptop | 7.0, 7.0b | No conclusion rests on them |
| Old runs lack data that later versions save | 5.9, 7.6, 7.7, 7.8 | Training again gives the missing data |
| A few hand-made choices (the 1 % density limit, 0.05 fitness bands) | 6.2, 7.7 | They affect displays only |
| An exam or expert drive (10 cars) got only about 15 % faster; NEAT's drawing was not changed | 12.3 | With few cars the time is spread over many small steps; NEAT networks have far fewer lines |
| The tour's study runs exist only on this machine | 12.4 | Run folders are never committed; each stop falls back to the newest run, or names the command that trains one |
| Prose numbers in the final report trace to a study sentence, not to a results file; "Experience X" is not a cost | 12.5 | Each study's own checks cover the step from results file to sentence; FINAL.md says what X is and keeps costs in their own table |
| The scorecard figure puts 0.94 and 1.00 in one colour step | 12.5 | The numbers in the cells carry the difference |
| Figures were not compared byte for byte; the keyboard dataset cannot be recorded again | 12.6 | matplotlib versions draw the same numbers differently, and the figures' numbers are compared; a person's drive cannot be repeated, so its fingerprint was checked |
| Explanations are readings, not causes | FINAL | Each study inspected one to three failures by a rule fixed in advance; L6.4, L11.2, L11.4 and L12.2 test particular mechanisms |
