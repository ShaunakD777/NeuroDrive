# NeuroDrive — Limitations Checklist

> Planned 2026-12-16 in the local task notes; moved here on 2026-12-17, after Phase 12 was merged.
> **Nothing has been started and no branch exists.**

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

1. You name the phase. Its branch `limitations-phase-<N>` is made from an up-to-date `main`.
2. Before the first task, I re-check the phase's list against the code and write its Brief, `task-notes/limitations/phase-<N>-brief.md` (local only, like every task note: ADR-029).
3. One task at a time, with the usual loop: Brief → build → verify → Report → commit. The next task never starts by itself.
4. Each task gets its verdict here, with the date and the proof.
5. When all tasks have a verdict, `task-notes/limitations/phase-<N>-report.md` sums them up. The branch is merged into `main`, and pushed only after you confirm.

**Rules that hold for every task**
- **Old studies are never rewritten.** A repeat is a new study with its own name, linked from the old one.
- **Predictions are written before the runs.** Held-out roads are never used for training, tuning or choosing.
- **The study script is committed before its runs start.** Several old studies record `git_dirty: true` because it was not (5.10, 6.4, 8.3, 8.4).
- **A change to a contract needs an ADR and a version bump first.**

## Overview

| Phase | Tasks | High effect | Status |
|---|---|---|---|
| 0 Foundations | 1 | 0 | ☐ |
| 1 One neuron | 8 | 2 | ☐ (Brief written) |
| 2 Multilayer network | 5 | 1 | ☐ |
| 3 Backpropagation | 4 | 0 | ☐ |
| 4 Optimisers | 7 | 1 | ☐ |
| 5 Exam and training tools | 9 | 2 | ☐ |
| 6 Imitation | 9 | 3 | ☐ |
| 7 Genetic algorithm | 8 | 2 | ☐ |
| 8 Imitation vs evolution | 3 | 1 | ☐ |
| 9 Advanced evolution | 7 | 1 | ☐ |
| 10 Reinforcement learning | 7 | 4 | ☐ |
| 11 Hybrids | 6 | 1 | ☐ |
| 12 Final study | – | – | Not reviewed yet |
| Visual redesign | 5 | 0 | ☐ |

**Three limitations matter most, because they sit under almost every study:**
1. **Everything was trained on one road** → L5.1
2. **The rule that picks a network stops at the first lap** and cannot tell good drivers from lucky ones → L5.2
3. **Evolution is scored on the same 10 starts every time** → L7.1

L5.1 and L5.2 are tools that later phases need. Working in phase order puts them in place before Phases 6 to 11 use them. Two earlier tasks look ahead: L2.1 is better run after L5.2, and L1.8 is best done with L5.6.

---

## The checklist

"From" names the Reports and studies that stated the limitation. A limitation found in several phases is listed once, where its fix belongs.

### Phase 0 — Foundations

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L0.1 | Make `.env.example` honest | It lists `ND_SERVER_PORT` and `ND_RUNS_DIR`, but no code reads them | 0.5 | Low | S | ☐ | |

### Phase 1 — One neuron can drive

Details, maths and success criteria: the phase's Brief, `task-notes/limitations/phase-1-brief.md`. Proposed study: S1c.

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L1.1 | Add a second neuron that controls the throttle | The neuron cannot brake | 1.3, 1.9, 1.10, 1.12, S1, S1b | High | M | ☐ | |
| L1.2 | Stretch sigmoid's output to −1…1 | Sigmoid can never steer left | 1.1, 1.9, 1.10, 1.12, S1, S1b | High | S | ☐ | |
| L1.3 | Test a bias and extra inputs, one at a time | The neuron reads only two side rays | S1b | Medium | S | ☐ | |
| L1.4 | Drive with growing sensor noise | No noise, so "10 of 10" says little | 1.5, 1.10, S1 | Medium | S | ☐ | Needs task 12.2 |
| L1.5 | Measure how much results depend on grip, drag and braking | Physics values were never tuned | 1.3 | Medium | S | ☐ | Needs task 12.2; partly cleared at best |
| L1.6 | Start at 0 to 30 m/s | Other starting speeds untested | S1 | Low | S | ☐ | |
| L1.7 | Measure the radius the car really drove | The bend's grip speed is only an estimate | S1b | Low | S | ☐ | |
| L1.8 | Save a neuron's drive from the live view (optional) | Only keyboard drives can be saved | 1.7 | Low | M | ☐ | Best done with L5.6 |

### Phase 2 — Multilayer network and Network view

Proposed study: S2c (random brains, continued).

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L2.1 | Train with and without the heading-error input | Nobody checked whether being told the road's direction is a fair input, or how much it helps | 2.5 | High | L | ☐ | The input is set to 0, so the contract stays; better after L5.2 |
| L2.2 | Add He initialisation | Only Xavier and uniform starting weights exist | 2.4, S2b | Low | S | ☐ | L2.3 and L3.1 need it |
| L2.3 | Repeat the random-brain study with other activations and starting weights | Only tanh with Xavier was tried | S2a | Medium | M | ☐ | Needs L2.2 |
| L2.4 | Measure a brain's wiring over its whole drive | Wiring was read at one moment, the last decision | 2.12, S2a | Medium | S | ☐ | |
| L2.5 | Check the straight-line breakdown on many drives | It was checked on four cars only | 2.12, S2a | Medium | S | ☐ | |

### Phase 3 — Loss, derivatives and backpropagation

Proposed study: S2d (activations, continued). These are toy tasks, so training is quick.

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L3.1 | Repeat the activation study with He initialisation for ReLU | ReLU was judged with starting weights meant for tanh | 3.9, S2b | Medium | S | ☐ | Needs L2.2 |
| L3.2 | Give sigmoid larger learning rates and more epochs | Its best rate sat at the edge of the grid in 5 of 6 cases; plateaus may end later | 3.9, S2b | Medium | M | ☐ | |
| L3.3 | Add widths, minibatches and more seeds | One width per task, full batch, 10 seeds | 3.9, S2b | Medium | M | ☐ | |
| L3.4 | Find settings that solve two spirals | The default config was never checked to solve it | 3.7 | Low | S | ☐ | |

### Phase 4 — Optimisers and experiment basics

Proposed study: S3b (optimisers, continued).

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L4.1 | Give RMSProp smaller learning rates, down to 0.0001 | Its best rate was the smallest one tried, so the comparison may be unfair | 4.8, S3 | High | S | ☐ | Could change S3's ranking |
| L4.2 | Add learning-rate decay and weight decay | Neither exists; a fixed rate hovers around the minimum, and weights can grow freely | 4.4, 4.5, 9A.1, 9A.2 | Medium | M | ☐ | L6.4 and L9.3 need it |
| L4.3 | Repeat S3 on a second task and network, with a larger validation set | One small network on one smooth task; 16 validation points | 4.8, S3 | Medium | M | ☐ | |
| L4.4 | Run the PyTorch cross-check automatically on GitHub | It runs only by hand, so a later bug could slip past | 4.9 | Medium | S | ☐ | Adds a CI job; `src/` stays PyTorch-free |
| L4.5 | Extend the cross-check to minibatches and the explanation maths | Only full-batch training is compared | 4.9 | Low | S | ☐ | |
| L4.6 | Offer a class-balanced validation split | The split is purely random | 4.1 | Low | S | ☐ | |
| L4.7 | Compare runs: show each group's optimiser and rate; speed up large loads; add touch zoom | Groups show only a name; 20 long runs take seconds to load; no pinch zoom on touch screens | 4.7b, 4.8, 4.10 | Low | M | ☐ | |

### Phase 5 — The Driving Exam, baselines and training tools

**The most important phase here: later phases build on L5.1 and L5.2.**

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L5.1 | Let every method train on several roads, and generate new training roads | One training track: stated in nearly every study | 2.12, 6.4, 7.9, 8.4, 9A.3, 9B.6, 10.9, 11.4, S2a–S10 | High | L | ☐ | Reuses 12.1's road generator with a new seed; changes the config format (ADR) |
| L5.2 | A checkpoint rule that does not stop at the first lap, read on separate validation roads | The rule saturates: every network that laps looks equally good | 5.7, 8.1, 8.3, 11.2, S7, S8a | High | M | ☐ | Needs L5.1; ADR; the old rule is reported beside it |
| L5.3 | A second, faster expert that uses the width of the road | The expert follows the centreline, 4.5–10 % slower than the ideal lap | 5.3 | Medium | L | ☐ | The old expert stays the reference |
| L5.4 | A second smoothness measure | One big correction and constant jitter look the same | 5.2 | Medium | S | ☐ | Reported beside the exam; exam v1 unchanged |
| L5.5 | Fix the timing-sensitive browser tests and make their ports adjustable | Some tests fail now and then; they take over your own open server | 5.6, 5.7, 6.2, 7.6, R1, X4 | Low | M | ☐ | Re-check first: some were fixed since |
| L5.6 | Store and scrub a whole drive | Only the last 60 s can be inspected | 2.11, 5.9 | Low | M | ☐ | `POST replay` is planned but not built |
| L5.7 | Make toy runs resumable | A stopped toy run starts over | 5.5, 5.7 | Low | S | ☐ | |
| L5.8 | Start sweeps from the app, and remember launched runs after a restart | Only single runs; a restarted server forgets what it launched | 5.8 | Low | M | ☐ | |
| L5.9 | A clean-up command, and a faster database check | Test runs, logs and datasets pile up; `db check` loads every run at once | 5.5b, 5.8, 6.1b, 6.6, 6.7 | Low | S | ☐ | Lists first, deletes only after you confirm |

### Phase 6 — Supervised imitation

Proposed studies: S5d (what the teacher shows) and S5e (when to stop, and DAgger).

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L6.1 | Demonstrations from tight roads, wide starts and higher speeds | The expert's data never steers beyond 0.29 of full lock; one dataset, one track | 6.1a, 6.4, 6.5, S5a, S5b, S7 | High | L | ☐ | Needs L5.1; datasets from different tracks cannot be joined today |
| L6.2 | Test "stop a few epochs after the first lap" on fresh seeds | The best stopping point was found after seeing the results | 6.4, 8.4, S7 | High | M | ☐ | Needs L5.2 |
| L6.3 | Compare DAgger with cloning, round by round, at equal training | S7 mostly read DAgger as plain cloning, so it was hardly tested | 6.6, 6.7, 8.2, S7 | High | L | ☐ | Includes equal gradient steps |
| L6.4 | Find why driving collapses while the loss falls, in every seed | The cause was shown in one inspected case | 6.4, S5a | Medium | M | ☐ | Also tests weight decay (L4.2) |
| L6.5 | Failures from moving starts, and the unexplained +30° weakness | All starts were from rest; the asymmetry has no explanation | 6.5, S5b | Medium | M | ☐ | |
| L6.6 | Another person, or a smoother session, as the human teacher | One person, one sitting, one keyboard | 6.7, S5c | Medium | M | ☐ | **Needs you or a friend to drive** |
| L6.7 | Let the expert relabel your own drives | Only the same starting points were matched, not your own states | 6.7, S5c | Medium | S | ☐ | |
| L6.8 | Keep the database right after a DAgger run | Its last update is written after the database copy, so the row goes stale | 7.9, 8.3, 8.4 | Low | S | ☐ | A bug; the code still shows it |
| L6.9 | Browser test for an imitation run; let the app use other dataset folders | No browser test covers one; app launches always use `data/demos/` | 6.3 | Low | S | ☐ | |

### Phase 7 — Genetic algorithm

Proposed study: S6b (what evolution is scored on).

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| L7.1 | Score each generation on fresh random starts, and on several roads | The same 10 starts can be learned by heart, and driving elsewhere gets worse | 7.2, 7.5, 7.9, S6, S7 | High | L | ☐ | Needs L5.1 |
| L7.2 | A score that pays for real speed, not for hugging the inside | Progress is measured on the centreline, so the inside line is a shortcut; finish-only scores cannot rank finishers | 7.9, S6 | High | L | ☐ | L10.4 is its RL twin |
| L7.3 | Give S6's comparison arms 10 seeds | Those arms had 5, so many verdicts are "unclear" | 7.9, S6 | Medium | L | ☐ | The first S6 took about 4.5 h |
| L7.4 | Nudge each weight in proportion to its size, and re-tune the defaults | One nudge size for all weights; S6 found stronger mutation helped | 7.4, 7.9 | Medium | L | ☐ | |
| L7.5 | Compare selection pressures, and watch diversity | Tournament and rank selection were never matched; diversity collapsed within 6 generations | 7.3, 7.5 | Medium | L | ☐ | |
| L7.6 | Make the world step faster | It is now a quarter of a generation's time | 7.0b, 7.2 | Low | M | ☐ | Task 12.3 may clear it first |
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
| L10.1 | Shrink the driver's noise to zero by the end, and report both drivers | The exam tests a noise-free driver that PPO never practised with; good drivers can fail it | 10.6, 10.7, 10.7b, 10.9, S9 | High | L | ☐ | Includes a noisy replay (10.8) |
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
| L11.1 | Fine-tune without forgetting: several roads, or the expert's frames kept in training | Fine-tuning made driving on unseen roads worse in 20 of 20 runs | 11.2, 11.4, S10 | High | L | ☐ | Needs L5.1 |
| L11.2 | Find why PPO keeps an imitation network but loses an evolved one; tune the second stage | Seen twice, never explained; no second stage was tuned | 11.3, 11.4, S10 | Medium | L | ☐ | Start with less noise (L10.1) |
| L11.3 | Evolve-then-refine where PPO fails alone | PPO never failed in those tests, so evolution had nothing to rescue | 11.3, S10 | Medium | L | ☐ | Needs L5.1 |
| L11.4 | Find why the expert is harder to copy than a network | Two possible causes were never separated | 11.1 | Medium | M | ☐ | |
| L11.5 | Compare methods: count both stages' cost | A hybrid looks cheaper there than it is | 11.1, 11.2, 11.4 | Low | M | ☐ | |
| L11.6 | Keep the starting network inside the fine-tuned run | Deleting the first run makes the second impossible to resume | 11.2 | Low | S | ☐ | |

### Phase 12 — Final study and polish

Merged into `main` and tagged `phase-12`, but its Reports are not reviewed yet. Its tasks are added here after that review, which also checks how much of the following it cleared:
- **12.1** brought the road generator (used by L5.1) and 10 seeds each for REINFORCE and the actor-critic, which had 3.
- **12.2** brought sensor noise and changed physics (used by L1.4 and L1.5).
- **12.3** may clear L7.6.

### Visual redesign

| ID | Task | Limitation it clears | From | Effect | Size | Status | Verified on / notes |
|---|---|---|---|---|---|---|---|
| LV.1 | Use the world selector, or remove it | It is built and tested, but only its own test uses it | S2, M1, R2 | Low | S | ☐ | Your choice |
| LV.2 | Say where a random network came from; remember the ray and trail switches | Planned, never built; the switches reset on reload | M1, R2 | Low | S | ☐ | |
| LV.3 | Draw the what-if in the network diagram | Only its numbers are shown | F1 | Low | M | ☐ | |
| LV.4 | Measure drawing speed in a normal browser | Every timing came from a browser without a graphics card | E1, E2, F1 | Low | S | ☐ | |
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
