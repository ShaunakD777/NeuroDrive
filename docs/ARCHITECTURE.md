# NeuroDrive — Architecture

Status: v1 (planning). Changes to §6 contracts require an ADR in `DECISIONS.md` and a version bump.

## 1. Principles

1. **Python core is the single source of truth** for physics, sensors, network maths, learning and
   explanation maths. The browser only displays and sends commands. (ADR-001, ADR-012)
2. **Learnability over cleverness.** Core algorithms are written from scratch with NumPy array
   arithmetic only. No ML frameworks in `src/`. (ADR-006)
3. **Reproducibility by construction.** Fixed time step, explicitly seeded generators, run folders
   that capture config + seed + code version. A checkpoint + track + seed reproduces a drive exactly.
4. **Separation of responsibilities.** The environment does not know about networks. Learners do
   not know about the UI. Views do not know how a network was trained.
5. **Batched by default.** The environment and the population forward pass operate on N cars at
   once (NumPy vectorisation). (ADR-008)

## 2. Technology stack

| Concern | Choice | From scratch? |
|---|---|---|
| Language (core) | Python 3.12, managed with `uv` | — |
| Array arithmetic | NumPy | Library (arithmetic only) |
| Neural network (forward, backprop, init, save/load) | Our code | **Yes** |
| Losses and optimizers (SGD, Momentum, RMSProp, Adam) | Our code | **Yes** |
| Random search, GA, ES, NEAT | Our code | **Yes** |
| REINFORCE, actor-critic, PPO | Our code | **Yes** |
| Explanations (contributions, sensitivity, response curves) | Our code | **Yes** |
| Car physics, track geometry, raycasts | Our code (simple 2D kinematic model) | Yes (plumbing, written by Claude) |
| Config files | YAML + Pydantic validation | Library |
| CLI | Typer (`nd` command) | Library |
| Backend server | FastAPI + Uvicorn (REST + WebSocket) | Library |
| Run storage (master copy) | Plain files: YAML, JSON, JSON-lines, `.npz` | — |
| Run index for querying | SQLite via Python's built-in `sqlite3` (mirror of run folders, ADR-007) | Our own SQL |
| Version control | Git + GitHub; phase branches and tags (ADR-014) | — |
| Secret and hygiene checks | pre-commit hooks: detect-secrets, private-key detection, large-file check, ruff; gitleaks in CI | Tools |
| Continuous integration | GitHub Actions: lint, tests, secret scan on every push | Tool |
| Python tests | pytest (+ Hypothesis for geometry property tests) | Library |
| Lint/format | ruff | Library |
| Web app | Vite + React + TypeScript | Library (display only) |
| Web state | Zustand | Library |
| Track drawing | HTML Canvas 2D | Our drawing code |
| 3D cameras | Three.js, loaded only when one is chosen (ADR-156) | Library; the road and cars are our own triangles |
| Network diagram | SVG (every neuron/edge clickable) | Our drawing code |
| Charts | SVG with our own helpers (`web/src/views/experiment/charts.ts`, ADR-033) | Our drawing code |
| Web→Python type sharing | Pydantic JSON Schema → `json-schema-to-typescript` | Generated |
| Web tests | Vitest (logic), Playwright (smoke) | Library |
| Optional cross-checks | PyTorch in `reference/` only | Library, never imported by `src/` |

## 3. Processes at runtime

```
┌───────────── Browser (web/) ─────────────┐
│ Environment view │ Network view │ Experiment view
│        └── Selection store + playback ──┘ │
└──────────────▲──────────────┬────────────┘
     frames,    │ REST + WS     │ commands
     recordings │               ▼
┌──────────── Python server process (nd serve) ────────────┐
│ live sessions (World + policies + clock) │ REST handlers  │
│ run watcher (tails runs/*/metrics.jsonl) │ explain calls  │
└──────────────▲───────────────────────────────────────────┘
               │ spawns / reads files
┌──────────── Training worker processes (nd train) ────────┐
│ Learner + Runner → writes runs/<run_id>/...               │
└──────────────────────────────────────────────────────────┘
```

- **Live mode:** the server steps a World in real time (× speed factor) and pushes frames over a
  WebSocket.
- **Replay mode:** the browser requests a full Episode Recording once (re-simulated
  deterministically from checkpoint + track + seed), then scrubs it locally. No per-frame round
  trips.
- **Training** runs in separate processes, launched from the CLI or the UI. They only write files.
  The server watches the files and pushes progress to the browser.
  *As built (task 5.8, ADR-041):* `POST /api/runs` starts `python -m neurodrive train --config
  configs/<name> [overrides] --runs-dir <runs>` in its own process group (stopping the server does
  not stop the training; tested by killing the server mid-run), its printed output going to
  `<runs dir>/.launches/<time>.log`; `nd train` prints `run folder: runs/<id>` as soon as the folder
  exists, which is how the server learns the id. The run watcher (`server/runs_watch.py`) polls the
  run folders every 0.5 s and tails each running run's `metrics.jsonl` by byte offset (complete
  lines only); it follows runs started from a terminal too. Stopping writes a stop request into the
  run folder (§6.13), so the server never needs to signal a process.
  *Since limitation L5.8 (ADR-118, api v1.42):* several seeds start one `nd sweep` process instead
  (one of the 4 places); every launch is a line of `<runs dir>/.launches/launches.jsonl`, which a
  restarted server reads (it lists the last 20 and counts those still training); whether a run
  marked "running" still has its process is read from the `process` its `meta.json` names
  (`experiment/process.py`).

## 4. Repository layout

```
neurodrive/
├─ CLAUDE.md                     instructions for Claude Code
├─ README.md
├─ .gitignore / .gitattributes   what never enters git; consistent line endings
├─ .env.example                  placeholder names for any future secret (real .env is ignored)
├─ .pre-commit-config.yaml       secret scan, key detection, large files, ruff (task 0.6)
├─ .github/workflows/ci.yml      lint + tests + secret scan on every push (task 0.6); the PyTorch
│                                cross-check of reference/ with pinned CPU wheels (limitation L4.4)
├─ .claude/                      project slash commands + settings (committed); settings.local.json ignored
├─ pyproject.toml                Python package + deps (uv)
├─ configs/                      YAML experiment configs (one per method/study)
├─ tracks/                       track definition JSON files (the exam and the app read this folder)
│  └─ generated/                 40 generated held-out roads of Study S11 (`scripts/make_generated_tracks.py`, ADR-092); read by the study, and by the app only with `nd serve --tracks-dir tracks/generated`
├─ runs/                         run folders (git-ignored)
├─ src/neurodrive/
│  ├─ core/                      maths with no knowledge of driving
│  │  ├─ rng.py                  seeded generator creation and child-seed spawning
│  │  ├─ activations.py          tanh, sigmoid, relu, linear (+ derivatives from Phase 3)
│  │  ├─ neuron.py               single neuron (Phase 1 teaching object)
│  │  ├─ nn/
│  │  │  ├─ spec.py              NetworkSpec: layer sizes, activations, versioning
│  │  │  ├─ network.py           parameters, clone, flatten/unflatten (genome), parameter count
│  │  │  ├─ init.py              initialisation schemes
│  │  │  ├─ forward.py           forward pass + ForwardTrace, single & batched
│  │  │  ├─ population.py        forward pass for N different networks at once
│  │  │  ├─ dag.py               feed-forward networks of any shape (DAGs): DagNetwork, depth levels, dag_forward + DagTrace, DagPopulation (task 9B.2)
│  │  │  ├─ backward.py          backpropagation (Phase 3)
│  │  │  ├─ gradcheck.py         finite-difference gradient checking
│  │  │  └─ io.py                save/load .npz network files (network file v2: layered or DAG, task 9B.4a)
│  │  ├─ losses.py               MSE, Huber (+ derivatives)
│  │  └─ optim/                  sgd.py, momentum.py, rmsprop.py, adam.py, base.py
│  ├─ env/                       the driving world (knows nothing about networks)
│  │  ├─ track.py                load/derive track geometry, projection, progress
│  │  ├─ car.py                  batched kinematic car physics
│  │  ├─ sensors.py              batched raycasts + observation builder
│  │  ├─ world.py                World: reset/step for N cars, termination
│  │  ├─ feedback.py             the step-reward tap: reward v1 and the terminated / truncated flags per car per step (task 10.1); the teacher label is `experts.py`, the episode summary `experiment/metrics.py`
│  │  ├─ driving_line.py         the racing experts' line: the path of least bend within ±h of the centreline (limitation L5.3, ADR-112)
│  │  ├─ experts.py              scripted expert drivers (privileged state): centreline, racing line, racing line at full power
│  │  ├─ generate.py             random closed roads sorted by their sharpest bend, each with its mirror image (task 12.1)
│  │  ├─ disturb.py              changed conditions for robustness tests: noisy distance sensors, a car with other grip, drag or brakes (task 12.2, ADR-093)
│  │  ├─ policies.py             Policy protocol + Keyboard/Neuron/MLP/Population/Expert/Stochastic policies; DagPolicy, DagPopulationPolicy, network_policy (9B.4a)
│  │  └─ episode.py              episode runner + EpisodeRecording
│  ├─ learn/
│  │  ├─ base.py                 Learner contract (v0 since task 3.7), budget counters
│  │  ├─ supervised/             toy_tasks.py, train_toy.py, datasets.py, demos.py (dataset v1 and v2, §6.16), imitation.py, dagger.py
│  │  ├─ evolution/              random_search.py, genome.py (gene map, genome matrices), ga.py (evaluation and ranking since 7.2; the generation loop and `GALearner` since 7.5), selection.py (tournament and rank selection, 7.3), variation.py (Gaussian mutation and uniform crossover, 7.4), es.py (Evolution Strategies: the gradient estimated from fitness, antithetic pairs, centered ranks and `ESLearner`, 9A.1), neat/ (innovation.py: the innovation tracker, genome.py: node and connection genes, the feed-forward rules, the starting genome and the alignment by innovation number, 9B.1; phenotype.py: `genome_to_network`, the genome's network as a `core/nn/dag.py` DagNetwork, 9B.2; variation.py: weight mutation (perturb or replace), add node, add connection and crossover by innovation number with the fitter parent's structure, 9B.3; speciation.py: the compatibility distance, species around representatives, the adaptive threshold and explicit fitness sharing, and reproduction.py: seats per species by largest remainder, stagnation, elites, parents inside a species and `next_generation`, 9B.4; learner.py: `NeatSettings`, `evaluate_dag_networks` and `NeatLearner`, the generation loop under the learner contract, resumable, 9B.4a)
│  │  ├─ rl/                     returns.py (returns G_t = r_t + γ G_{t+1} by one backward pass, episode boundaries, bootstrapping at truncations, horizon and half-life of γ, 10.2), gaussian_policy.py (mean from the network, learnable log σ, sampling, log π and its gradient, entropy, 10.3), toy_env.py (the 1-D corridor MDP: N corridors, position in, sideways speed out, reward 1 − (x/W)² and −5 on a crash, terminated / truncated as §6.7, the optimal centring driver and a 9-start mini-exam, 10.4), rollout.py (the corridor and a training track as RL worlds with one interface, `collect`: a stochastic policy drives N episodes, rows car by car with observation, drawn action, log π, reward and flags, 10.5), reinforce.py (REINFORCE: ĝ = (1/M) Σ G_t ∇ log π, the learner, 10.5, ADR-084), actor_critic.py (the critic V_φ(s) as a learned baseline: advantages A_t = G_t − V(s_t) with returns bootstrapped by V at truncations, the critic's MSE regression, the learner, 10.6), ppo.py (GAE advantages from TD errors, the clipped surrogate and its gradient through `log_prob_gradient`, the entropy bonus, approximate KL, the learner: K epochs of minibatch steps per rollout, 10.7)
│  │  └─ hybrid/                 distill.py (a trained network records the demonstrations a student clones, and what teacher and student cost together, 11.1), pretrain_finetune.py (a trained network becomes the GA's first generation; what both stages cost together, 11.2)
│  ├─ experiment/
│  │  ├─ config.py               Pydantic models for every config file (toy: config v1, §6.15)
│  │  ├─ runner.py               training loop orchestration, checkpoint & exam schedules
│  │  ├─ store.py                run folder read/write
│  │  ├─ toy_view.py             toy lab numbers for one checkpoint: predictions, loss, gradients, glow
│  │  ├─ dataset_view.py         dataset inspector numbers: label/observation histograms, covered ranges, map rows
│  │  ├─ rl_view.py              RL view numbers: a drive's returns and advantages, a checkpoint's critic and reward
│  │  ├─ db.py                   SQLite mirror: schema, insert/update, rebuild, check
│  │  ├─ exam.py                 the Driving Exam
│  │  ├─ metrics.py              driving metric definitions
│  │  ├─ stats.py                median, IQR, bootstrap confidence intervals
│  │  ├─ compare.py              aligned comparisons between runs
│  │  └─ reproduce.py            is a run made again the same, unit for unit (task 12.6, ADR-097)
│  ├─ explain/
│  │  ├─ contributions.py        weight × activation breakdowns, top paths
│  │  ├─ sensitivity.py          d(output)/d(input): backprop (finite differences as test oracle)
│  │  ├─ dag.py                  the same for DAG networks: per-wire w × a, receipts, sensitivity, change (9B.5)
│  │  └─ response.py             response curves across checkpoints
│  ├─ server/
│  │  ├─ app.py                  FastAPI app, routes
│  │  ├─ schemas.py              Pydantic message models (source for TS types)
│  │  ├─ live.py                 live sessions over WebSocket
│  │  ├─ runs.py                 run folders as REST answers (read-only, api v1.10)
│  │  ├─ datasets.py             demonstration datasets as REST answers (read-only, api v1.15/v1.16)
│  │  └─ runs_watch.py           launching training processes, watching run folders, /ws/runs
│  └─ cli.py                     `nd serve | train | sweep | exam | demo-record | ...`
├─ tests/                        mirrors src/neurodrive (core/, env/, learn/, experiment/, explain/, server/)
├─ reference/                    optional PyTorch cross-checks (never imported by src)
├─ scripts/                      one-off scripts: schema export for type generation, track generation, study figure export
├─ web/
│  ├─ e2e/                       Playwright smoke tests (playwright.config.ts starts both servers)
│  ├─ scripts/                   gen-types.mjs: Pydantic JSON Schema → TypeScript (`npm run gen:types`); live-fps.mjs: measures the live view in a real browser (task 12.3; the 3D cameras since task 13.8)
│  ├─ src/api/                   REST client, WebSocket client, generated types (committed)
│  ├─ src/nav/                   the views table and hash routing (#/environment, #/network, #/experiment)
│  ├─ src/state/                 selection store, layout store (Page/Split/All, drawers, theme), playback clock, runs watch + `/ws/runs` hook, calm copy of the live store (task 12.3)
│  ├─ src/views/environment/     scene data and its renderers (task 13.1; `three/`: the 3D one, task 13.2), trails, HUD, population mode
│  ├─ src/views/network/         SVG diagram, output inspector, what-if panel, diff
│  ├─ src/views/experiment/      toy lab (ToyLab, LossChart, ...), Compare methods (Compare, ExamStrip, MethodChart; task 8.1), Compare runs (CompareRuns, RunList, CompareChart), Training (TrainingRuns, LiveChart; task 5.8), Timeline (task 5.9), Datasets (DatasetView; task 6.2)
│  ├─ src/components/            shared UI pieces (top bar, breadcrumb, drawer, view panel); `ui/`: the redesign's shared controls (task S0)
│  └─ src/styles/                stylesheets: tokens, base, one per view, imported in order by `index.css` (task S0)
└─ docs/                         concept, architecture, roadmap, checklist, protocol, journal ...
```

## 5. Layering rules

- `core/` imports only NumPy and the standard library.
- `env/` imports `core/rng.py` only (not `core/nn`). Policies are passed in as objects that follow
  the Policy protocol, so the world never needs to know what a network is. `env/policies.py` may
  import `core/nn` because adapters live there.
- `learn/` imports `core` and `env`.
- `experiment/` imports `core`, `env`, `learn`.
- `explain/` imports `core` and `env`.
- `server/` imports everything. No other module imports `server/` or FastAPI.
- `web/` talks to Python only over HTTP/WebSocket.

## 6. Contracts (versioned)

### 6.1 Units and coordinates
World coordinates in metres, x to the right, y up. Heading ψ in radians, 0 = +x, counter-clockwise
positive. The renderer flips y for the screen. Time in seconds. Fixed physics step **dt = 1/30 s**.

### 6.2 Track format (track v1 and v2)
A JSON file in `tracks/` (or a folder under it) with:
- `name`, `version`, `split`: track v1 `"train"` or `"heldout"`; *track v2 (limitation L5.1a,
  ADR-105)* adds `"validation"` (roads to choose with, never trained on and never reported as a
  test). Every file of `tracks/` and `tracks/generated/` stays v1; the road sets
  `tracks/training/` (10 roads, `train`), `tracks/validation/` (8, `validation`), `tracks/test/`
  (40, `heldout`) and the circuits `tracks/circuits/` (23, `heldout`, ADR-107) are v2. A road is
  named by its path under `tracks/` without `.json`, e.g. `training/train_gentle_01`
  (`env/track.load_tracks`).
- `centerline`: list of [x, y] points forming a closed loop (last point not repeated)
- `width` (metres, default 12)
- `start`: arc-length position `s0` and direction (`+1` along the centerline order)

Derived at load time (in `env/track.py`):
- centreline resampled at 1 m spacing and smoothed (Catmull-Rom)
- cumulative arc length, total length `L_track`, unit tangent and tangent angle at each sample
- left and right boundaries offset by ± width/2, stored as line segments for raycasting

### 6.3 Car physics (physics v1)
Per car state: x, y, ψ, speed v ≥ 0, alive flag, cumulative progress P, laps.
Parameters (initial values, tuned in task 1.3 and recorded in config): wheelbase `Lw = 2.5 m`,
max speed `v_max = 30 m/s`, acceleration `a_acc = 8 m/s²`, braking `a_brk = 16 m/s²`, drag
`k = 0.1 /s`, max steering angle `δ_max = 0.5 rad`, car half-width `1.0 m`, maximum sideways
acceleration `a_lat_max = 9 m/s²` (the grip limit, ADR-003).

Each step, in this order (semi-implicit Euler):
1. Longitudinal acceleration: if throttle u ≥ 0 then a = u·a_acc, else a = u·a_brk.
2. Speed: v ← clamp(v + (a − k·v)·dt, 0, v_max). No reversing.
3. Heading with grip limit: requested curvature κ_req = tan(steer·δ_max) / Lw; allowed curvature
   κ_max = a_lat_max / max(v², 1); actual κ = κ_req clamped to [−κ_max, +κ_max]; then
   ψ ← ψ − v·κ·dt. **Positive steer turns right.** (At 30 m/s the tightest possible turn has a
   radius of 100 m; at 10 m/s, about 11 m. Asking for more makes the car run wide.)
4. Position: x ← x + v·cos ψ·dt, y ← y + v·sin ψ·dt.
5. Only cars that are alive update. Dead cars freeze.

*Robustness tests (task 12.2, ADR-093):* `env/disturb.py: changed_car` gives a World other values of grip, drag or brakes, and `NoisySensors` puts errors on the ray readings a policy is shown. Both are test conditions, not a new physics or observation version: training, the exam and the app always use the values above, and a recording stores the car it was driven with. *Practice under change (limitation L12.2, ADR-147):* `env/car.py: CarFactors` gives each car of a world its own grip, drag and brakes factor (`World.reset(..., factors=...)`, joined by a `WorldGroup`; factors of 1 are the normal car bit for bit), and a config's `disturb` section (`fitness.disturb` for the GA and ES, `environment.disturb` for REINFORCE, the actor-critic and PPO) draws every practice drive its own condition with `env/disturb.py: draw_conditions` and puts `noisy_rays` errors on what the learner is shown. Still not a new physics: exams, validation and test drives keep the normal car, and the option is stored in a config only when given.

### 6.4 Sensors and Observation (observation v1, 7 numbers)
- 5 rays at angles relative to heading: +60°, +30°, 0°, −30°, −60° (order: far-left → far-right).
- Ray reading = distance to the first boundary hit, capped at `R = 50 m`, divided by R → [0, 1].
- `o1..o5` = the 5 ray readings (d1 far-left … d5 far-right)
- `o6` = v / v_max  → [0, 1]
- `o7` = heading error / π → (−1, 1], where heading error = wrap(ψ − tangent angle at the car's
  projection onto the centreline). Positive means the car points left of the track direction.

Note: `o7` uses track knowledge (like the reference video's θ). This is documented and identical
for every method.

*Task 7.0b (ADR-053), no version change:* the readings are computed faster, from a wall list per
(10 m cell, 22.5-degree ray-direction bin) instead of per 25 m cell; the lists are conservative,
so every reading is bit-for-bit that of testing every wall.

**Frozen at task 2.5 (ADR-005):** `OBSERVATION_VERSION = "v1"` and the names of the seven inputs
are in `env/sensors.py`; `tests/env/test_contract.py` pins them. Changing §6.4 or §6.5 needs an
ADR and a new version.

### 6.5 Action (action v1, 2 numbers)
- `steer` ∈ [−1, 1]: −1 = full left, +1 = full right
- `throttle` ∈ [−1, 1]: +1 = full acceleration, −1 = full braking
- The environment clips anything outside the range. Networks produce actions with a tanh output layer.

### 6.6 Projection, progress, termination
- **Projection:** the nearest point on the centreline, found by searching a window around the
  previous index (global search at reset). It gives arc length `s` and lateral offset `e`
  (positive = left of centreline).
- **Progress:** Δs wrapped into (−L_track/2, L_track/2]; cumulative progress P += Δs (driving
  backwards reduces P); laps = floor(P / L_track).
- **Distance driven** (limitation L7.2, ADR-124): `World.distance`, the metres a car really covered:
  its speed after each step times Δt, added up while it was running. On an inside line it grows by
  less than P.
- **Crash:** |e| > width/2 − car half-width.
- **Episode ends** for a car when it crashes, reaches the time limit (config; a bare `WorldConfig`
  has 90 s, while the live server and the Driving Exam use the per-track limit
  ceil(target laps × L_track / 16 m/s), ADR-022: 92 s on `train_loop_01`, 363 s on Monza), stalls
  (progress < 2 m over the last 3 s, checked after the first 2 s), or completes the target laps
  (config; default 2).

### 6.7 Feedback taps (feedback v1)
- **Teacher label** `teacher(state) → action`. The scripted expert sees the *privileged full
  state* (position on the centreline, curvature ahead). The student sees only the 7-number
  observation. That gap is itself a lesson.
  - Steering: pure pursuit toward a look-ahead point on the centreline at distance
    ℓ = 8 m + 0.5·v ahead.
  - Throttle: target speed = min(v_max, sqrt(a_lat_max / κ_ahead)), where κ is the curvature and
    a_lat_max = 9 m/s². Accelerate or brake proportionally toward the target.
  - *As built (task 5.3, `env/experts.py`):* "κ ahead" is a speed profile computed once per
    track: bend speed min(v_max, sqrt(0.8 · a_lat_max / κ)) with κ averaged over 9 m, then a
    backward pass so the car brakes in time at 0.7 · a_brk (11.2 m/s²); throttle =
    0.5 · (v_ref(s) − v), clipped. Steering: κ = 2 sin α / d to the look-ahead point,
    steer = −atan(κ·Lw) / δ_max. The settings are `ExpertParams`. `ScriptedExpert(world)` reads
    the privileged state from the world it is bound to: `label()` is the teacher label for the
    current state of every car. It laps all six tracks from all 10 exam starts.
  - *Racing experts (limitation L5.3, ADR-112):* `RacingExpert` has the same steering and speed
    rules, but aims at and plans its speed for the racing line of `env/driving_line.py`:
    q_i = p_i + e_i·n_i with every |e_i| ≤ h and the least Σ|q_{i−1} − 2q_i + q_{i+1}|².
    Two settings (`RacingParams`): `racing_expert` (80 % of the grip, 70 % of the brakes, gain 0.5
    as the first expert; h = 3.5 m, look-ahead 5 m + 0.25 s·v) and `racing_expert_full` (100 %,
    100 %, gain 2.0; h = 4.0 m, look-ahead 4 m + 0.2 s·v). `EXPERTS` maps the three teacher kinds
    to their parameters; `make_expert(world, params)` builds the right driver. The first expert is
    unchanged and stays the reference.
- **Step reward** (reward v1): r_t = 0.1·Δs_t (metres of forward progress this step); add −5 on
  the crash step. Revised in Phase 10 via ADR.
  - *As built (task 10.1, ADR-083: reward v1 confirmed unchanged; the ending flags are an addition
    within feedback v1):* `env/feedback.py`. `RewardParams(progress_scale k = 0.1,
    crash_penalty C = 5)`, `REWARD_V1`; `step_feedback(world, was_running, params)` reads a world
    that has just stepped (`was_running` = `world.running` copied before the step) and returns a
    `StepFeedback` of three arrays, one value per car: `reward` = k·`last_ds` − C for a car that
    crashed in this step (0 for a car that was not running), `terminated` (ended in this step by a
    crash, a finish or a stall: nothing more can be earned, so no bootstrapping) and `truncated`
    (ended in this step by the time limit: the observation has no clock, so a critic may bootstrap
    from the last state). Each flag is raised once per car, never both. `step_with_feedback(world,
    steer, throttle, params)` does the copy, the step and the feedback in one call. Over a drive
    the rewards sum to k·P − C·crashed. Without discounting the reward is blind to speed (on
    `train_loop_01` from the exam's starts, the expert and an expert at half its bend speed both
    earn 146.18 for two laps); speed pays only through the discount γ (γ = 0.99: 4.86 against
    4.12).
  - *Optional centring penalty (task 10.9, ADR-087; off by default, so reward v1 is unchanged):*
    `RewardParams.centre_penalty` b ≥ 0, default 0. A car that was running before the step also
    pays b·|e|, with e its sideways distance from the centreline after the step (metres):
    r = k·Δs − C·crashed − b·|e|. Study S9's `centring` arm uses b = 0.01, the only use so far.
- **Episode summary** (summary v1): total progress P, laps, crashed (yes/no), steps alive, lap
  times, mean speed, steering smoothness (as built: `experiment/metrics.py: EpisodeMetrics`, task 5.2).
  ~~Fitness v1~~ = P + 200·(laps completed) + (time_limit − finish_time) if finished: planned, never
  implemented, replaced at task 7.2 (ADR-055). **Fitness v2** (random search since task 5.7,
  ADR-040; the GA since task 7.2): per start f = p + c·(1 − t/T), with p the progress as a share
  of the target laps in [0, 1], c = 1 for a finish and t its time, T the per-track time limit;
  a network's fitness F is the mean of f over the evaluation starts (the exam's 10 starts on a
  training track), 0 ≤ F < 2. `learn/evolution/ga.py: evaluate_genomes` scores and ranks a
  genome matrix with random search's `evaluate` (best first, ties in index order). Since task 7.9
  (ADR-062) the formula is configurable, `fitness.formula` (§6.15): `time_bonus` (fitness v2, the
  default), `finish_bonus` f = p + c (no time bonus), or `progress` f = p (no reward for finishing);
  the GA, random search and the live race all score with the run's own formula. Fitness compares
  only within one formula. Since limitation L7.2 (ADR-124) there is a fourth, `true_speed`:
  f = p + c·max(0, 1 − t'/T) with t' = t·2L/min(ℓ, 2L), ℓ the distance driven (§6.6) and 2L the
  target laps along the centreline, so a shorter way round earns nothing. Since limitation L7.1 (ADR-123) the GA's starts may be **fresh**
  (`fitness.starts: fresh`): S new starts every generation, the same for every network of it, so
  a network's fitness changes between generations and an elite's drift is no longer 0. The racing line through a track's bends is measured by
  `experiment/racing_line.py` (bends where the centreline radius is under 50 m; at every pass the
  inside offset at the apex e_in = sign(κ)·e and the outside offsets 20 m before and after it).

### 6.8 Network spec and file (network v1)
- `NetworkSpec`: `layer_sizes` (default [7, 16, 16, 2]), `hidden_activation` (default tanh),
  `output_activation` (tanh), `version`.
- Parameters: for each layer l, a weight matrix W_l of shape (n_out, n_in) and a bias vector b_l
  of length n_out.
- **Flat genome order:** W_0 row by row, then b_0, then W_1, b_1, and so on. For [7,16,16,2]:
  128 + 272 + 34 = **434 numbers**.
- *Gene map (task 7.1, ADR-054, `learn/evolution/genome.py`; the order above is unchanged):*
  with s_l the first gene of layer l, W_l[j, m] is gene s_l + j·n_in + m and b_l[j] is gene
  s_l + n_out·n_in + j; `gene_address` / `gene_index` convert both ways (`GeneAddress`, names
  such as `W0[5,2]`), `layer_slices` gives each layer's ranges (default: W0 0–111, b0 112–127,
  W1 128–383, b1 384–399, W2 400–431, b2 432–433). A generation is a plain (N, P) matrix:
  `genomes_of(networks)`, `networks_of(spec, genomes)`, `random_genomes(spec, n, rng)` (equal to
  `init_population(...).genomes()`); `Population.from_genomes` drives it.
- File: `.npz` with arrays `W0, b0, W1, b1, ...` plus a `spec` JSON string.
- *Network file v2 (task 9B.4a, ADR-080, `core/nn/io.py`; `NETWORK_FILE_VERSION = 2`):* the
  layered file above is unchanged (every v1 file is a v2 file). New: a **DAG file** for a network
  of any feed-forward shape (§6.9, a NEAT checkpoint): a `dag` JSON header `{"format": 1,
  "n_inputs", "n_outputs", "activations"}` (one activation name per computing node) and five 1-D
  arrays: `nodes` (int64, the computing nodes' ids in evaluation order), `biases` (float64, one per
  node), `sources`, `targets` (int64) and `weights` (float64), one entry per wire that carries a
  signal, in the order each node adds them up. A reader tells the kinds apart by their entries
  (`spec` or `dag`): `load_any_network` / `save_any_network` handle both, `load_network` refuses a
  DAG file and `load_dag_network` a layered one, in plain words. A DAG file holds no genes (no
  innovation numbers, no switched-off wires): what drives, readable by `core` alone. Example: 9B.2's
  network is nodes (3, 2), biases (0, 0.5), sources (0, 1, 3, 0), targets (3, 3, 2, 2), weights
  (0.5, −1.5, 2, 1) and outputs 0.91794 on (2, 1) before and after a round trip, bit for bit.
- *NEAT genome (task 9B.1, ADR-076, `learn/evolution/neat/`; network v1 above is unchanged):* a NEAT network is not layered, so it is described by genes instead: a `NodeGene` (id, kind `hidden` or `output`, bias, activation name) for every node that computes, and a `ConnectionGene` (innovation number, source, target, weight, enabled) for every wire. Node ids: inputs 0 … n_in − 1 (no gene), outputs n_in … n_in + n_out − 1 (7 and 8 for driving), hidden nodes from n_in + n_out up in order of creation. A `Genome` is immutable, sorted by id and innovation, and valid only if it is feed-forward: inputs are pure sources, outputs pure sinks, one wire per (source, target) pair, unique innovation numbers, finite numbers, and no cycle among *all* wires (disabled ones included); `Genome.order` is its topological order (Kahn, smallest id first). Parameters P = enabled wires + hidden nodes + n_out (16 for the 7 × 2 start). `InnovationTracker` (one per run, `state()` / `from_state()`) gives the same innovation number to the same (source, target) pair for the whole run and reuses the hidden node an earlier split of the same wire made, unless the genome already holds it. `minimal_genome` wires every input to every output (innovation i · n_out + j with a fresh tracker; weights Xavier-uniform, biases 0); `align` lines two genomes up by innovation number (matching, disjoint, excess). `genome_to_dict` / `genome_from_dict` give a JSON-friendly form (genome v1); no file holds a NEAT genome yet — the checkpoint format for NEAT runs is a contract change for a later task, with its own ADR.

### 6.9 Forward pass and ForwardTrace
z_l = W_l · a_{l−1} + b_l, then a_l = f_l(z_l), with a_0 = the observation. The **ForwardTrace**
records every a_l and z_l. It feeds the Network view, the explanations and backprop.

*DAG networks (task 9B.2, ADR-077, `core/nn/dag.py`; ForwardTrace above is unchanged):* a network of
any feed-forward shape (a NEAT genome's phenotype, built by `learn/evolution/neat/phenotype.py:
genome_to_network`) is a `DagNetwork`: n_in inputs (ids 0 … n_in − 1, no bias), computing nodes
in an evaluation order (each after every node feeding it; outputs are ids n_in … n_in + n_out − 1),
a bias and an activation name per computing node, and the wires that carry a signal (a genome's
disabled wires are left out). Each computing node j computes z_j = Σ over its wires k → j of
w_kj · a_k + b_j, adding its wires in their given order (innovation order for a genome), then
a_j = f_j(z_j). The pass runs by **depth** (0 for inputs, 1 + the largest depth of a node's
sources, 1 if none): all nodes of one depth at once, by a gather of the source values, a multiply
and a scatter-add (`np.bincount`). `DagPopulation` lays N networks of any shapes side by side and
runs them in one pass (row i of the observations to network i); `dag_forward(network, obs)` is the
same pass for one network on (n_in,) or (N, n_in) observations. A network gives bit-for-bit the
same numbers alone, in a batch or in a population. Its trace is a `DagTrace`: `node_ids` (inputs,
then computing nodes in evaluation order), `values` (a of every node, the inputs' being the
observation) and `weighted_sums` (z of every computing node), 1-D for one observation or (N, ·),
with `output`, `value(id)` and `weighted_sum(id)`. A `DagPopulation`'s trace gives `output`
(N, n_out) and `car(i)`. `DagTrace` is in memory only; since task 9B.4a a DAG network is saved as a DAG file (§6.8) and
driven by `DagPolicy` / `DagPopulationPolicy` (§6.10); no API message carries a DAG or its trace yet
(9B.5).

### 6.10 Policy protocol
A policy maps observations of shape (N, 7) to actions of shape (N, 2). It may also provide a
ForwardTrace for a chosen car index. Kinds: Keyboard, Neuron (Phase 1), MLP (one network shared
by all cars), Population (a different network per car), Expert, Stochastic (RL: Gaussian noise
around the network output, with a deterministic mode for exams).

*As built (task 2.6, `env/policies.py`):* `MLPPolicy` and `PopulationPolicy` accept only networks
with 7 inputs and 2 outputs. Both keep `last_trace`, the ForwardTrace of the latest `act` call
for every car, and `trace_for(car)` cuts out one car's trace. A population needs exactly one
observation row per network. `env/sensors.py: observe(world, segments)` is the one place that
builds a world's observation; the action contract has `ACTION_VERSION`, `ACTION_NAMES` and
`ACTION_SIZE` in `env/car.py`.

*DAG policies (task 9B.4a, ADR-080):* `DagPolicy(network)` drives every car with one `DagNetwork`
(`dag_forward`, `last_trace` / `trace_for` / `trace_of` give `DagTrace`s), `DagPopulationPolicy`
gives car i network i of a `DagPopulation` (one pass for all cars, whatever each network's shape);
both accept only 7 → 2 networks. A network drives bit for bit the same alone, in a batch or in a
population (ADR-077), so a NEAT checkpoint drives in the exam and the replay exactly as it drove in
training. `network_policy(network)` returns `MLPPolicy` for a layered network and `DagPolicy` for a
DAG; the runner's exams, `nd exam` and the budget audit use it.

*Expert (task 5.3):* `env/experts.py: ScriptedExpert` satisfies the protocol but is bound to one
`World` at construction, because the 7 observations do not hold the privileged state it drives
by. Its `act` checks the observations' shape and ignores their values; build one expert per world.

*Stochastic (task 10.3, `learn/rl/gaussian_policy.py`):* `GaussianPolicy(network, log_std, rng,
deterministic)` takes the network's output as the mean μ of an independent bell curve per action,
with a learnable log σ per action shared by every state (default σ = 0.5). `sample(obs, rng)` draws
a = μ + σ·ε with ε ~ N(0, 1), one draw per action, and returns a `PolicySample` (actions, means,
log π per row, the forward trace); `log_prob`, `log_prob_gradient` (the gradient of Σ w_n log π(a_n | s_n)
over the network's weights and biases, by backpropagation of (a − μ)/σ², and over log σ,
((a − μ)²/σ² − 1)), `entropy`; parameters in the order [W_0, b_0, …, log σ] (`parameters`,
`with_parameters`, `flatten`, `unflatten`). `act` draws from its own generator, or in deterministic
mode returns μ, bit for bit what `MLPPolicy(network)` drives; actions are not clipped (the world
clips, §6.5; log π belongs to the drawn number). Any network shape, not only 7 → 2. Log σ is not in
a network file (task 10.5, ADR-084): an RL checkpoint is the mean network, and σ is kept in the
run's metrics lines and the learner's state.

*Squashed (limitation L10.6, ADR-135):* `GaussianPolicy(..., squash=True)` (a tanh output layer
only) centres the bell curve on the output layer's weighted sum z instead: the draw is
u = z + σ·ε (the same ε), the action a = tanh u, always inside [−1, 1], and
log π(a) = Σ [log N(u; z, σ) − ln(1 − tanh² u)]. `PolicySample.actions` is a (what the world
drives), `PolicySample.draws` is u (what log π belongs to; for a plain policy the same array as
`actions`); `collect` steps the world with the actions and keeps the draws in the rollout, so
`log_prob` and `log_prob_gradient` take u. The z-gradient (u − z)/σ² enters the output layer
directly (`backward(..., grad_is_sum=True)`). `entropy` is the bell curve's of u. Deterministic
mode still returns tanh z = μ, the network's output, so the network file and the exam do not
change. Configs: `policy.squash` (default false, stored only when true).

### 6.11 Episode Recording (recording v1)
Metadata: track, seed, dt, policy reference (run, unit, car indices), physics/observation versions.
Per step, per car: x, y, ψ, v, alive, P, rays(5), observation(7), action(2).
For the **focus car(s)**: the full ForwardTrace at every step.
Population replays may store pose-only (x, y, ψ, alive) to keep size down.
Stored as `.npz`; sent to the browser as JSON with floats rounded to 4 significant digits.

*Layout as built (task 1.6, `env/episode.py`):* for T steps and N cars, state arrays (`x`, `y`,
`psi`, `v`, `alive`, `progress`, `rays`, `observation`) have T + 1 frames (frame t is the state
before action t; frame T is the final state) and `action` has T entries. The start is stored as
`start_s0`, `start_lateral`, `start_heading_offset` and `start_speed` (what `World.reset` needs to
recreate it exactly, random draws included), plus the final `status` of each car. Metadata is JSON
text inside the file and also holds the world rules (`world_config`) and `car_params`, so a replay
rebuilds the same world. Replaying the actions reproduces every array bit for bit.

### 6.12 Learner contract (learner v1)
*Version 0 (task 3.7, ADR-030): `learn/base.py` without save/restore; wall-clock time measured by the runner; `experiment/runner.py` v0 owns a minimal loop.*

*Version 1 (task 5.5, ADR-037):* save/restore is the optional `Resumable` protocol: `state()` → `LearnerState` (named NumPy arrays + a JSON-friendly `info` dict holding counters and every generator's state, `generator_state`), `restore(state)`. A learner without it trains but cannot resume. `experiment/runner.py` v1: `run(learner, store, budget, exams)` and `resume(learner, store)`; `Budget(units, env_steps, wall_clock_s)`, any limit stops the run after the unit that reaches it (overshoot ≤ 1 unit); checkpoint schedule 0, 1, 2, 5, 10, 20, 50, … plus the last unit; at every checkpoint the Driving Exam runs when exams are on and the network drives (7 → 2), its time kept out of the training clock (`exam_wall_clock_s`). Order within a unit: train → metrics line → checkpoint + exam → state (last). Resume cuts the folder back to the state's unit and continues; a killed run (status running) or a failed one can be resumed, identically except for wall-clock times. Since task 5.5b (ADR-038) the wall-clock limit is compared with the training time recorded in the last metrics line, like the step totals, so a run stops after the first unit whose line reaches the limit; the database mirror's time, like exam time, is kept out of the training clock. Since task 5.8 (ADR-041) the runner also stops before the next unit when the run folder holds a stop request (the file `stop_requested`): stop reason `stopped`, status `completed`, the last unit checkpointed and examined like any last unit; the request is removed before the final status is written, and `resume` removes an old one before continuing. `train_toy_run` and `train_random_search_run` take `on_start(store)`, called as soon as the folder exists. Since task 5.9 (ADR-042) `UnitResult` has an optional `new_best` flag: a unit that reports a new best network (`current_networks()[0]`) is checkpointed, and examined, even when it is not on the schedule, so the run timeline shows every improvement; random search sets it when it improves (expected number of such units in n units: the harmonic number H_n, about 5 per 100), the toy learner never does. Since task 6.3 (ADR-047) `run(..., checkpoint_every=k)` also checkpoints (and examines) every unit that is a multiple of k (`runner.checkpoint_due`; k = 5 over 20 units gives 0, 1, 2, 5, 10, 15, 20; None, the default, keeps the schedule alone); k is kept in `meta.json` and `resume` reads it back. The imitation learner (`learn/supervised/imitation.py`, name `imitation`, feedback `labels`, resumable) is behavioural cloning: one unit is one epoch of minibatch gradient descent on the MSE between the network's outputs and the dataset's labels, with whole episodes held back for validation; it reports `demo_frames` = F (every frame of the dataset, validation frames included) in unit 1 only, and 0 environment steps and teacher queries. Since task 6.6 (ADR-049) the DAgger learner (`learn/supervised/dagger.py`, name `dagger`, feedback `labels`, resumable) subclasses it: one unit is one **round**. Round 1 is E epochs of behavioural cloning on the dataset (bit for bit the imitation learner with the same seed: the same "split", "init" and "batches" generators); in every later round the current network drives R cars from fresh seeded random starts (generator "collect"; arc length uniform, ±1 m, ±0.1 rad, at rest) on a training track, the scripted expert labels every running car's state at every step (`ExpertLabelled`; the labels never steer), those frames are **added** to the training frames, and the network, with the optimizer's state, trains E more epochs on all of them. A collected frame (the dataset rule, ADR-044) is one environment step and one **teacher query**: round i reports `env_steps` = `teacher_queries` = M_i, its frames; round 1 reports `demo_frames` = F. The validation set stays the dataset's held-back episodes. Its state adds the collection generator, the round count and every collected frame. If an epoch diverges the network of the last completed round is kept. Since task 7.5 (ADR-056) `UnitResult` has an optional `extra` = `{name: record}`: the runner appends `{"unit": u, **record}` to the run folder's `extra/<name>.jsonl` right after the unit's metrics line (before checkpoint and state), and `resume` cuts those files back with the metrics; learners without it are unchanged. The GA learner (`learn/evolution/ga.py: GALearner`, name `ga`, feedback `episode_score`, resumable) makes one **generation** per unit: it scores the whole current generation, elites included (`evaluate_genomes`, fitness v2 on the configured training-track starts), records the generation's statistics and its best network (the checkpoint; `new_best` when it beats every earlier generation), then breeds the next generation (`next_generation`): rows 0 … E−1 are the best E rows in ranking order, copied exactly; the other N − E rows are children of 2(N − E) parents picked by tournament or rank selection and paired in pick order, crossed (rate c) and mutated (rate p, strength σ). Generators "init" (the first generation: N Xavier genomes), "selection", "crossover" and "mutation" are named children of the seed's generator. An elite scores exactly what it scored before (`elite_drift` = 0), so with E ≥ 1 the generation's best never decreases. Budget: environment steps = car-steps driven, as random search. Before unit 1 the checkpoint is row 0 of the first generation. Its state holds the next generation's genomes, the champion, the elites' fitness, the counters and the three operators' generators. Since task 7.6 (ADR-057) `UnitResult` also has an optional `arrays` = `{name: {key: array}}`: the runner saves each as the run folder's `extra/<name>/unit_<u>.npz` right after the unit's extra lines (before checkpoint and state), and `resume` deletes those of later units; learners without it are unchanged. The GA hands back the genome matrix it has just scored (`generations`: `{genomes}`, shape (N, P)), before breeding the next one. Since task 9A.1 (ADR-073) the ES learner (`learn/evolution/es.py: ESLearner`, name `es`, feedback `episode_score`, resumable) keeps one network, the **centre** θ, and makes one **generation** per unit: it draws N nudges ε_i (generator "noise", a named child of the seed's generator; with antithetic sampling N / 2 draws e_k and their mirrors, rows 2k = +e_k and 2k + 1 = −e_k), drives the centre and the N networks θ + σε_i in one batched world (`random_search.evaluate`, fitness v2 on the configured training-track starts; the centre is row 0), weights the nudges by their **centered ranks** (place r from the worst of N: u = r / (N − 1) − 0.5, ties share their mean place) or their raw fitness, estimates the gradient ĝ = Σ u_i ε_i / (N σ) and moves θ up it with an optimizer of `core/optim` (Adam by default, given −ĝ). θ₀ is a Xavier network from the child generator "init". The checkpoint is the centre the unit scored (θ₀ before unit 1), so units 0 and 1 hold the same network and the last update is not examined; `new_best` when the centre's fitness beats every earlier centre's. A step that is not finite is not taken and the unit reports `diverged`. Budget: environment steps = the car-steps of the centre and of every nudged network, as for the GA. Its state holds θ, the scored centre, the optimizer's moments and step count, the counters and the noise generator. Since task 9A.2 (ADR-074) it is trained from `configs/es.yaml` (§6.15) by `runner.train_es_run`, `nd train`, `nd sweep` and `nd resume`. Since task 10.5 (ADR-084) the REINFORCE learner (`learn/rl/reinforce.py: ReinforceLearner`, name `reinforce`, feedback `step_reward`, resumable) makes one **policy update** per unit: its Gaussian policy (§6.10) drives one rollout of N episodes in an RL world (`learn/rl/rollout.py`: the toy corridor, or N cars on a training track from random starts drawn by DAgger's recipe, ±1 m, ±0.1 rad, at rest, with reward v1 and the flags of §6.7), every row is weighted by its return-to-go G_t / M (`returns_to_go`, Monte Carlo at truncations), and θ (weights, biases and log σ) moves up ĝ = Σ w ∇ log π with an optimizer of `core/optim` (Adam by default, given −ĝ); log σ is kept in [ln σ_min, ln σ_max] (since limitation L10.1a, ADR-133, optionally a range that shrinks over the budget: `policy.shrink`, §6.15; the learner then also counts its environment steps, in its state). Generators "init", "actions", "starts", "noise". The checkpoint is the **mean network** of the policy that drove the unit's rollout (the starting network before unit 1; units 0 and 1 hold the same network, as for ES), so the exam drives μ; σ is not in the network file but in every metrics line (`std`, `next_std`) and in the state. `new_best` when the mean undiscounted return of the rollout beats every earlier unit's. Budget: environment steps = the rollout's rows (car-steps while running). Each unit's episodes (returns, lengths, endings) go to `extra/episodes.jsonl`. No config section or CLI yet: `scripts/check_reinforce.py` runs it through `runner.run`; RL configs and runs are task 10.7b. Since task 10.6 a `Rollout` also holds each episode's **final observation** (the state after its last step; `TrackEnv.observe` refreshes the cars that stopped in the last step), and the actor-critic learner (`learn/rl/actor_critic.py: ActorCriticLearner`, name `actor_critic`, feedback `step_reward`, resumable) subclasses REINFORCE: the same actor, generators, checkpoint (the mean network), metrics and budget, plus a **critic** V_φ, a separate network (default [7, 16, 16, 1], tanh hidden, linear output, Xavier from the named generator "critic", so the actor and the first rollout are REINFORCE's for the same seed). Each unit the critic as it was before the unit guesses V(s_t) for every row and V(s_end) for every final observation; the targets are `returns_to_go` with V(s_end) as the bootstrap at truncated ends (0 after terminated ones, ADR-083); the actor's rows are weighted by the advantage (G_t − V(s_t)) / M; then the critic takes K full-batch steps of its own optimizer (Adam, η 0.003, K = 10 by default) on the mean squared error against those fixed targets. A step in which either network's numbers are not finite changes neither. Its metrics line adds `value_loss`, `value_loss_after`, `explained_variance`, `mean_value`, `mean_target`, `mean_advantage`, `advantage_std` and `bootstrapped` (truncated rows); its state adds the critic and its optimizer's memory; the critic that judged unit u's rollout goes to `extra/critic/unit_<u>.npz` (`theta`, the flattened critic, layer sizes from the settings; ADR-057's mechanism). `scripts/check_actor_critic.py` runs it. Since task 10.7 the PPO learner (`learn/rl/ppo.py: PPOLearner`, name `ppo`, feedback `step_reward`, resumable) subclasses the actor-critic: the same actor, critic, generators, checkpoint (the mean network that drove), budget, metrics and per-unit critic files, plus the named generator "minibatch" (so for the same seed the networks and the first rollout are the actor-critic's). Each unit the critic as it was before the unit gives V(s_t) and V(s_end); the advantages are GAE's, A_t = Σ_k (γλ)^k δ_{t+k} with the TD errors δ_t = r_t + γ V(s_{t+1}) − V(s_t) (V(s_{t+1}) = 0 after a terminated step, V(s_end) after a truncated one; `returns_to_go` over δ with γλ), normalised over the rollout; the critic's targets are A_t + V(s_t). The actor then takes K epochs (default 10) of M minibatch steps (default 32; rows shuffled by "minibatch") on the clipped surrogate (1/B) Σ min(ρÂ, clip(ρ, 1 − ε, 1 + ε)Â) plus c_H times the entropy, ρ = exp(log π_θ − log π_old) with log π_old from the rollout, its gradient `log_prob_gradient` with weights Âρ/B on the active rows (Adam, η 3e-4 by default, given the negated gradient; log σ kept in its range after every step); then the critic takes the actor-critic's full-batch steps on its targets. A unit in which any new number is not finite changes neither network nor either optimizer. Its metrics line adds `minibatch_steps`, `clip_fraction` (mean over the minibatch steps), and, after the epochs, `surrogate`, `final_clip_fraction`, `approx_kl` (mean of (ρ − 1) − log ρ), `ratio_min`, `ratio_max`. `scripts/check_ppo.py` runs it. Since task 10.7b (ADR-085) the three RL learners are trained from `configs/reinforce.yaml`, `configs/actor_critic.yaml` and `configs/ppo.yaml` (§6.15) by `runner.train_reinforce_run`, `train_actor_critic_run`, `train_ppo_run` (`train_rl_run` picks one; `rl_env` builds the config's `TrackEnv`), `nd train`, `nd sweep` and `nd resume`, bit for bit what the check scripts built from the default settings and `TrackEnv(track, 20)`. The exam still drives the mean network deterministically (EXPERIMENT_PROTOCOL: policy mode); the noisy policy's own record stays in the metrics lines (`finished_share`, `crashed_share`, ...). Since limitation L5.7 (ADR-117) the toy learner is resumable too (its state: the weights, the optimizer's running averages and step count, the shuffling generator), so every method is; a learner may set `state_interval_s` (the toys: 1 s), and the runner then saves its state at most once in that many seconds and after the last unit, instead of after every unit.

Every learning method provides:
- `name` and `feedback_kind` ∈ {`labels`, `episode_score`, `step_reward`, `none`}
- set-up from (config, seeded generator)
- `train_unit()` — advance one natural unit (epoch / generation / policy update). Returns its
  native metrics and **budget increments**: env steps, demonstration frames, teacher queries,
  wall-clock seconds
- `current_networks()` — the network(s) to checkpoint (the best one first). *Since task 9B.4a
  (ADR-080), an addition within learner v1:* layered `Network`s or `DagNetwork`s (NEAT); the runner
  saves either kind (network file v2, §6.8) and examines any that drives (`runner.drives`,
  `network_policy`).
- save/restore of its internal state, for resuming

The **Runner** (not the learner) owns the loop, checkpoint schedule, exam schedule, logging and the
stop conditions (max env steps, max wall-clock, max units).

*The budget ledger, as reviewed in task 8.2 (ADR-070; checked per learner by
`tests/experiment/test_budget_audit.py`):* an **environment step** (E) is one step of one car the
learner's *own* network drove while training, counted while the car still runs (a finished or
crashed car standing still is not counted); a **demonstration frame** (D) is one step the *teacher*
drove and labelled, read from a dataset and counted once, when the dataset is first read (unit 1,
validation frames included), however many epochs reuse it; a **teacher query** (Q) is one label
the teacher gave on a state the *learner's* network reached, so it always comes with an
environment step; **training time** (T) is the seconds inside the units, exams and the database
mirror left out. Random search and the GA report E = the car-steps of every network scored (the
GA's re-scored elites included), D = Q = 0; ES (task 9A.2) the same, its centre and its N nudged
networks every generation; REINFORCE (task 10.5) the rows of each unit's rollout, D = Q = 0; NEAT (task 9B.4a) the same, every genome of a generation, the unchanged
copies (elites) included; imitation D = F in unit 1, E = Q = 0; DAgger D = F in
round 1 and E = Q = M_i, the frames collected in round i ≥ 2. Baselines spend nothing. Outside
the ledger: learner set-up (outside the clock), the time to record a dataset, the expert's
discarded labels on finished cars during DAgger collection, and the exams. The comparison adds the
**selection steps** S: the training-track exam car-steps a checkpoint rule read (§7 `POST compare`); since limitation L5.2 (ADR-109) the validation-road drives for the rule `validation`, and the training-road drives for the training rule of a run on several roads; since limitation L11.5 (ADR-139) Compare methods adds a hybrid's first-stage cost (`pretrained.cost` and `selection_steps` in `meta.json`, or a student's teacher in its dataset) to its budgets and S, while its metrics lines keep its own part.

### 6.13 Run folder (run v1)
*Version 0 (task 3.7, ADR-030): a strict subset (no `exams/`, `run_version: 0` in meta.json, `extra/dataset.npz` for toy runs), written by `experiment/store.py`.*

*Task 5.8 (ADR-041), additions without a version change:* the empty file `stop_requested` exists only while another process asks the run to stop; `stop_reason` gains `stopped`. Launched runs leave their printed output in `<runs dir>/.launches/<time>.log` (not a run folder: no `meta.json`, ignored by every reader and by the database). *Limitation L5.8 (ADR-118), an added field:* `process` = `{pid, started, system}`, the process that trains the run, written at the start and again by `nd resume`; absent in older folders.

*Limitation L10.1b (ADR-134), an addition without a version change:* REINFORCE, actor-critic and PPO runs write `noisy_exams/unit_<n>.json` beside every exam card: the same exam driven by the policy with its noise (§6.14). `cut_back` deletes later ones; `reproduce.compare_runs` compares the ones the stored run has. Older runs have none until `nd exam --noisy` makes them.

*Version 1 (task 5.5, ADR-037), as built:* `run_version: 1`; `exams/unit_<n>.json` (exam cards); `state/latest.npz` (the learner's state after the latest unit plus the runner's unit, totals and clocks; replaced atomically: written as `latest.tmp.npz`, then renamed); meta.json adds `budget`, `exams`, `stop_reason` (units, env_steps, wall_clock, diverged, error), `resumed_at` (UTC times) and `exam_wall_clock_s`. Version-0 folders are still read.

*Task 6.3 (ADR-047), additions without a version change:* meta.json gains `checkpoint_every` (k, or null; absent in older folders, read as null), and imitation runs gain `dataset` = `{id, sha256, demo_frames, train_frames, val_episodes}`: the exact dataset learned from, the SHA-256 checksum of its `dataset.npz`, its frame count F, the training frames and the held-back episode numbers. Imitation metrics lines hold `loss`, `loss_steer`, `loss_throttle`, `val_loss`, `val_loss_steer`, `val_loss_throttle` (the last three only with a validation set), `loss_before` and `grad_norm`.

*Task 6.6 (ADR-049), additions without a version change:* DAgger runs (method `dagger`) have imitation's `dataset` in meta.json and, once the run has ended (also after `nd resume`) with at least one collected frame, `dagger_dataset`: the id of the dataset (v1, or v2 for a run with `dagger.tracks`) holding its collected frames (§6.16). Their metrics lines (one per round) hold imitation's fields after the round's last epoch (`loss_before` and `grad_norm` from its first epoch, on the round's aggregated frames), `train_frames`, `epochs` (cumulative) and the collection drive's `onpolicy_loss`, `onpolicy_loss_steer`, `onpolicy_loss_throttle` (the network's squared error against the expert's labels on its own states, before training on them), `collect_frames`, `collect_finished` and `collect_crashed` (shares of the R drives); in round 1 these six are null. `teacher_queries_total` is the first method's non-zero teacher budget.

*Task 7.5 (ADR-056), additions without a version change:* `extra/<name>.jsonl` files hold one JSON line per unit (`{"unit": u, ...}`, written from `UnitResult.extra`), and `cut_back` removes their lines after the resumed unit like metrics lines (`RunStore.append_extra_line`, `read_extra_lines`, `extra_line_names`). GA runs (method `ga`) write `extra/population.jsonl`: per generation `fitness` (every row's F, in row order), `finished` and `crashed` (each row's number of such starts), `elite` (the rows that were elites: [] in generation 1, else 0 … E−1) and `champion` (the best row). Their metrics lines hold `best_fitness` (the best of every generation so far), `generation_best_fitness`, `mean_fitness`, `median_fitness`, `worst_fitness`, `fitness_std`, `zero_fitness` (networks at exactly 0), `finished_share` and `crashed_share` (of the N × S drives), `finishers` (networks that finished every start), `diversity` (mean pairwise Euclidean distance of the generation's genomes), `elite_drift` (null in generation 1 or with E = 0), `improved` and `best_unit`.

*Task 7.6 (ADR-057), additions without a version change:* per-unit arrays `extra/<name>/unit_<u>.npz` (from `UnitResult.arrays`; written under a temporary name and renamed; `RunStore.save_unit_arrays`, `load_unit_arrays`, `unit_array_units`, `unit_array_names`), deleted after the resumed unit by `cut_back`. GA runs write `extra/generations/unit_<g>.npz` = `{genomes}`, the (N, P) float64 matrix generation g was scored with: row i is the network whose fitness is entry i of `extra/population.jsonl` line g (scoring the file again gives that line exactly; tested). About 0.17 MB per generation for N = 50, P = 434 (17 MB per 100 generations). GA runs trained before task 7.6 have no such files: their checkpoints still replay, but their generations cannot race. Since task 10.6 actor-critic runs write `extra/critic/unit_<u>.npz` = `{theta}`, the critic that judged unit u's rollout (the value network that goes with checkpoint u; unit 0's is unit 1's), about 3.5 kB per unit for the [7, 16, 16, 1] critic.
*Task 7.7 follow-up (ADR-059), additions without a version change:* each GA generation file also holds four (N, S) arrays, S the evaluation starts in the order of `RandomSearchSettings.starts` (offsets outer, fractions inner): `start_fitness` f_ik (float64; the mean of row i is entry i of the population line's `fitness`, bit for bit), `status` (int8 `Status` codes: 1 crashed, 2 finished, 3 stalled, 4 timeout), `progress` (float64, share of the target distance) and `finish_time` (float64 seconds, NaN where the car did not finish). About 13 KB per generation for N = 50, S = 10. Generations saved before have only `genomes`; the evolution charts then show F only. Since limitation L7.2 (ADR-124) a run scored with `true_speed` also saves `distance` (float64, (N, S)), the metres every drive covered, from which its scores follow.

*Task 7.8 (ADR-060), additions without a version change:* GA runs also write `extra/lineage.jsonl`, line g = how each row of generation g came about from generation g − 1 (`learn/evolution/ga.py: lineage_record`): `rows`, one record per row in row order, `{"origin": "random"}` in generation 1, `{"origin": "elite", "parents": [r]}` for an exact copy of row r, `{"origin": "child", "parents": [a, b], "crossed": bool, "from_b": [genes from b], "mutated": [mutated genes]}` for a child (gene indices in the 7.1 gene map; every gene not in `from_b` is a's; a child not crossed is a copy of a, so `from_b` is empty), or `"rows": null` when the origins are unknown (a run resumed from a state saved before 7.8). The *main parent* is the parent that gave more genes (a when P − |B| ≥ |B|). Every unmutated gene of a child equals its source parent's gene in `extra/generations/unit_<g−1>.npz` exactly (tested). About 28 KB per generation at the shipped settings. The GA learner's state `info` holds the pending record (`lineage`), so a resumed run writes the same lines.

*Task 11.2 (ADR-089), additions without a version change:* a GA or PPO run that starts from a pretrained network has `pretrained` in meta.json: `{run, unit, method, seed, chosen_by, cost, selection_steps, sha256}`, a teacher's source entry (§6.16, ADR-088) plus the checksum; `cost` is what the pretraining had spent at that unit (environment steps, demonstration frames, teacher queries) and is **not** in the run's own totals (`pretrain_finetune.hybrid_experience` adds them up). Checkpoint 0 is the pretrained network. In a GA run, line 1 of `extra/lineage.jsonl` holds `{"origin": "pretrained", "mutated": [nudged genes]}` per row (row 0: none) instead of `{"origin": "random"}`.

*Limitation L11.6 (ADR-138), an addition without a version change:* such a run also keeps `pretrained.npz`, the exact bytes of the checkpoint file it started from (so its SHA-256 is the config's `pretrained.sha256`), written when the run folder is created, under the temporary name `pretrained.tmp.npz` and then renamed (`RunStore.save_start_network`, `start_network_file`). `nd resume` passes the run folder to `learner_from_config`, and `pin_pretrained` then builds the learner from the copy: its checksum must equal the config's (otherwise "the copy of the start network … has changed"), its shape the config's, and the source entry is `meta.json`'s. The first run need not exist. A run without the copy (made before L11.6, or a caller that passes no run folder, such as the older study scripts) is resumed from the first run in the runs folder, as before. `cut_back`, the database and `reproduce.compare_runs` do not read the copy. `nd clean` still keeps a run another run names.

*Limitation L12.9 (ADR-143), an addition without a version change:* `meta.json` gains `threads` = `{variables, cpu_count, blas, in_use}`: the thread variables `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` as set (null when unset), the logical processors, each BLAS library NumPy loaded (`user_api`, `internal_api`, `prefix`, `version`, `threading_layer`, `architecture`, `num_threads`, read with `threadpoolctl`; no file path) and the largest thread count among them (`experiment/threads.py`). `nd resume` appends the same record to `threads_resumed`. Absent in older folders. `reproduce.py` retrains a run with the setting its record names (`threads_setting`), older runs by its list of studies trained without a limit.

*Task 9A.1 (ADR-073), additions without a version change:* ES runs (method `es`, trainable since task 9A.2) write `extra/population.jsonl`: per generation `fitness` (every nudged network's F in row order, the order of the nudges: +e_1, −e_1, +e_2, …), `finished` and `crashed` (each row's number of such starts), `best` (the best row) and `centre_fitness`. Their metrics lines hold `best_fitness` (the best centre so far), `centre_fitness`, `centre_finished`, `improved`, `best_unit`, the nudged networks' `member_best_fitness`, `mean_fitness`, `median_fitness`, `worst_fitness`, `fitness_std`, `zero_fitness`, `finished_share` and `crashed_share`, and the step's `grad_norm` (|ĝ|), `step_norm` (|θ_new − θ|, null when the step was not taken) and `theta_norm`. No per-generation arrays.

*Task 9B.4a (ADR-080), additions without a version change:* NEAT runs (method `neat`) save every checkpoint as a DAG network file (network file v2, §6.8); `RunStore.save_checkpoint` / `load_checkpoint` take and return either kind, and the database mirror's `checkpoints.layer_sizes` holds `{"dag": [inputs, hidden nodes, outputs], "wires": w}` for a DAG checkpoint (its `n_parameters` = wires + computing nodes; schema unchanged). They write `extra/population.jsonl`: per generation, in row order, `fitness` (F), `finished`, `crashed`, `species` (each genome's species id), `hidden`, `wires` (enabled) and `parameters` (P = wires + hidden + outputs); `elite` (the rows that are unchanged copies of the previous generation, empty in generation 1), `champion` (the best row, lower row on ties) and `champion_genome` (its genome v1 dict, so a checkpoint's genes, innovation numbers and switched-off wires can be looked up: checkpoint g is generation g's champion; checkpoint 0 is generation 1's row 0, the minimal genome with innovations 0–13). And `extra/species.jsonl`: per generation `threshold` (δ_t its speciation used), `next_threshold`, and `species`, one record per species in id order: `{id, created, size, representative, mean_fitness, best_member, best_fitness, best_ever, last_improved, stagnant, protected, quota, seats, elites}` (9B.4's `SpeciesReport`; members are the `species` entries of the population line). Metrics lines: `best_fitness` (the best champion so far), `generation_best_fitness`, `mean_fitness`, `median_fitness`, `worst_fitness`, `fitness_std`, `zero_fitness`, `finished_share`, `crashed_share`, `finishers`, `elite_drift` (the largest change of the unchanged copies' fitness, null in generation 1; must be 0), `improved`, `best_unit`, `species`, `threshold`, `champion_hidden`, `champion_wires`, `champion_parameters`, `mean_hidden`, `max_hidden`, `mean_parameters`, `innovations` (the tracker's count so far). No per-generation genome files (ADR-080, D2A). The state (`state/latest.npz`) holds no arrays: its JSON part has every genome of the next generation, the champion, the tracker's `state()`, the speciation state, the three generators and the elites' rows and fitness (`learn/evolution/neat/learner.py`, `STATE_VERSION` 1).

*Limitation L5.2 (ADR-109), additions without a version change:* `nd validate --run <id>` (`experiment/validate.py`) writes, after training, `validation/unit_<n>.json` for examined checkpoints: `{validation_version: 1, kind: "validation", unit, roads (the 8 names of tracks/validation/), roads_sha256 (their files, line endings unified), spec {start_fractions (the exam's 5), lateral_offsets [0.0], target_laps 2, deal "every start on every road"}, tracks (per road an exam card's track part: track, split, length_m, time_limit_s, episodes with the exam's episode metrics, aggregate), summary {score (V, the mean progress of the 40 drives), completion_rate, progress_frac_median, drives, steps}}`. A run trained on several roads also gets `training_roads/unit_<n>.json`, the same layout with `kind` `training_roads`, its own roads and `deal` "start k on road k mod K" (the exam's 10 starts; each episode's `start_index` is k). Both are replaced atomically; `RunStore.save_selection` / `selection_units` / `load_selection`; `cut_back` deletes later units' records. A record of other roads (another SHA-256) is driven again. Neither is mirrored in the database, nor compared by `reproduce.compare_runs`.

```
runs/<YYYYMMDD-HHMMSS>-<method>-<tag>/
  config.yaml        fully resolved config, including seed
  meta.json          git commit + dirty flag, Python/NumPy versions, start/end, status,
                     sweep (only for runs made by `nd sweep`: the sweep id, ADR-033),
                     study (only for runs made for a study: the study id, ADR-043)
  metrics.jsonl      one JSON object per unit: unit, env_steps_total, demo_frames_total,
                     wall_clock_s, native metrics (loss / fitness stats / return ...)
  checkpoints/       unit_<n>.npz (+ index.json listing units and what each holds)
  exams/             unit_<n>.json (Driving Exam results)
  noisy_exams/       unit_<n>.json (an RL run's exam with its policy's noise, ADR-134)
  validation/        unit_<n>.json (drives on the validation roads, `nd validate`, ADR-109)
  training_roads/    unit_<n>.json (a multi-road run's drives on its own training roads)
  pretrained.npz     a fine-tuned GA or PPO run's copy of its start network (ADR-138)
  extra/             method-specific: population stats, lineage, dataset references
  notes.md           optional human notes
```
Mirror: `runs/neurodrive.db` (ADR-007). Folders are the master copy; the database can always be
rebuilt from them with `nd db rebuild`. All of `runs/` is git-ignored.

*Mirror db v1 (task 5.5b, ADR-038), as built (`experiment/db.py`):* `<runs dir>/neurodrive.db`, SQLite in WAL mode (`synchronous=NORMAL`, 5 s busy timeout), schema version in `PRAGMA user_version` (1). Tables (key columns first): `runs` (run_id; meta fields as columns: run_version, method, tag, status, stop_reason, started_at, ended_at, seed, sweep, git_commit, git_dirty, budget (JSON), exams, exam_wall_clock_s, resumes; plus the whole config and meta as JSON), `metrics` (run_id, unit, name → value; one row per value of a metrics line, booleans 0/1, a list `x` as `x[0]`, `x[1]`, …), `checkpoints` (run_id, unit → layer_sizes, n_parameters, `weights` = the `.npz` file's bytes), `exams` (run_id, unit → exam_version, env_steps, policy, training and held-out completion rate, crash rate and median progress, both summaries as JSON), `exam_episodes` (run_id, unit, track, start_index → split, start and every episode metric). The runner writes the folder first and then, per unit, one transaction with that unit's rows (`Mirror.add_unit`); on start and resume it re-copies the run from its folder (`Mirror.sync_run`), and so does `save_dagger_dataset` after it has named a DAgger run's dataset in `meta.json` (limitation L6.8). A mirror that cannot be written warns once and stops for that run; the run goes on. Mirror time is kept out of the training clock. `nd db check` builds a copy from the folders in memory and lists differences per table and run (exit 1). No `studies` table yet (5.10). Since limitation L5.9 (ADR-119) `check` compares one run folder at a time, and `nd clean` (`experiment/clean.py`) deletes what the browser tests, failed runs, old launch logs and `.repro/` left behind, with the deleted runs' rows; it never touches a study's run, anything a kept run or dataset names, or a study cache, and only lists without `--yes`.

*Studies and mirror db v2 (task 5.10, ADR-043):* a run made for a study has `"study": "<ID>"` in `meta.json` (letters, digits, `_`, `-`; written by `--study` on `nd train`, `nd sweep`, `nd baseline`, or by a study script such as `scripts/study_s4.py`); other runs are unchanged (no field), and the run folder version stays 1. Mirror **db v2** (`PRAGMA user_version` 2): `runs` gains a `study` column (indexed, after `sweep`), and the new table `studies` (study_id → n_runs, methods, sweeps, git_commits as sorted JSON lists, started_at = the earliest start, ended_at = the latest end or NULL while any run of the study has none) is *derived* from `runs`: its row is recomputed whenever a run row of that study is written or deleted, so rebuild, check and incremental mirroring treat it like every other table. `db.runs_of_study(conn, id)` lists a study's runs. A v1 file is refused with the "rebuild" message (a training run warns and goes on, ADR-038); `nd db rebuild` upgrades it.

*Baseline runs (task 5.6, ADR-039, `experiment/baselines.py`):* run folders v1 with methods `random_network`, `hand_neuron`, `scripted_expert` and tag `baseline` (`baseline-s<k>` for the random network's seeds, which share a `sweep` id): budget 0 units, empty `metrics.jsonl`, status completed, stop reason units, one exam card `exams/unit_0.json`. `config.yaml` describes the policy completely (`baseline_policy(config)` rebuilds it): the random network's spec, init scheme and seed; the neuron's weights, bias, activation and throttle; the expert's `ExpertParams`. The random network and, since the 5.6 follow-up, the neuron (written as a 7 → 2 tanh network: steering weights −12 / +12 on observation entries 0 / 4, throttle bias atanh(0.24), `hand_neuron_network`) are saved as `checkpoints/unit_0.npz` and examined from it; the expert is not a network and has no checkpoint. A fourth method, `two_neurons` (limitation L1.1, ADR-100), is made only when named (`nd baseline --name two_neurons`; the default set stays the three): the hand-wired steering neuron plus a hand-wired throttle neuron tanh(w_c · c + w_v · v + b) on the centre ray (entry 2) and the speed (entry 5), from `configs/baselines/two_neurons.yaml`, stored and examined as a 7 → 2 tanh network (`two_neurons_network`). Two more opt-in methods, `racing_expert` and `racing_expert_full` (limitation L5.3, ADR-112; `nd baseline --name racing_expert`), are run folders like `scripted_expert`'s: the config holds their `RacingParams`, and there is no checkpoint.

### 6.14 Exam result (exam v1)
Exam spec version, list of tracks, per-episode metrics (track, start index, progress, laps,
crashed, lap times, mean speed, smoothness, time to crash; since task 5.2 also status, end
position, steps and time: `experiment/metrics.py` `EpisodeMetrics`), and aggregates per track and
overall (median, IQR, completion rate: `Aggregate`). See `EXPERIMENT_PROTOCOL.md`.

*As built (task 5.4, `experiment/exam.py`):* `run_exam(policy_for, policy_ref)` → `ExamResult`,
saved as JSON (`exams/unit_<n>.json` in a run folder, written by `nd exam`): `exam_version` 1,
`spec` (tracks, start fractions, lateral offsets, target laps; `EXAM_V1`), `policy` (what was
examined), `tracks` (per track: split, length, time limit, 10 episodes with `start_index`,
`start_s0_m`, `start_lateral_m` and the `EpisodeMetrics` fields, and its aggregate), `training`
and `heldout` (pooled) aggregates (the held-out one has `median_best_lap_s_by_track` instead of
a pooled `median_best_lap_s`, ADR-036), `env_steps`, `extra`. `policy_for(world)` builds the policy
for each track's world (the expert needs it). `policy` is `{"kind": "checkpoint", "run", "unit"}` for a
network checkpoint, or, since task 5.6 (ADR-039), `{"kind": "baseline", "name", "run"}` for a baseline
that is not a network (the policy is then rebuilt from the run's config). Each track's 10 starts are always driven as one
batch in start order: a network's output differs by about 1e-16 between batch sizes, so a
recording matches a card only when made the same way. Beside the card (limitation L5.4, ADR-113):
`run_exam(..., on_track=)` hands each track's part and recording to a caller, and `nd exam` uses it to
print steering reversals per second (`metrics.reversal_rates`) under the card; they are never stored.

*The noisy card (limitation L10.1b, ADR-134, `experiment/noisy_exam.py`), an addition without a
version change:* an RL checkpoint (REINFORCE, actor-critic, PPO) also gets the same exam v1 driven
by its policy with noise, a = clip(μ + σ·ε, −1, 1): σ is the `std` of metrics line max(1, u), each
track's 10 starts are one batch whose ε come from the child of `make_rng(seed)` named
`s9-noise-<u>-0-<track>` (Study S9's first repeat, bit for bit). Its `policy` is `{kind:
"noisy_checkpoint", run, unit, std, noise: "s9-noise-<u>-0-<track>"}`. Saved as
`noisy_exams/unit_<n>.json` by the runner at every examined RL checkpoint (checkpoint 0's after
metrics line 1) and by `nd exam --noisy`; never in `exams/`, never read by a selection rule, not
mirrored in the database. A run trained with `policy.squash` (ADR-135) is examined with its
squashed noise, a = tanh(z + σ·ε) from the same generators, and its card's `policy` adds
`squash: true` (absent on every other card).

### 6.15 Config file (toy, random_search, imitation, dagger, ga, es, neat, reinforce, actor_critic and ppo: config v1, ADR-032, ADR-040, ADR-047, ADR-049, ADR-056, ADR-062, ADR-074, ADR-080, ADR-085)
A YAML file; `method` picks the model in `experiment/config.py` (`toy`, and since task 5.7
`random_search`; later methods add their own model). Unknown fields, wrong types, unknown names and out-of-range numbers are
refused, every problem listed as `field.path: message`. A toy config:

```yaml
method: toy
task: sine                 # line | sine | xor | two_spirals
seed: 0                    # whole number >= 0 (default 0)
tag: default               # letters, digits, _ or - (default "default")
network:
  layer_sizes: [1, 16, 1]  # inputs first, outputs last; must fit the task
  hidden_activation: tanh  # default tanh
  output_activation: linear  # default linear
  init_scheme: xavier      # xavier | he | uniform | zeros (default xavier; he: L2.2, ADR-101)
training:
  epochs: 3000             # required, >= 1
  loss: mse                # mse | huber (default mse)
  batch_size: null         # null = full batch (default), else >= 1
  val_fraction: 0.0        # in [0, 1) (default 0)
  val_split: random        # random | balanced (xor, two_spirals; val_fraction > 0) (L4.6, ADR-104)
optimizer:                 # required; name and learning_rate (> 0) are required
  name: sgd                # sgd | momentum (beta) | rmsprop (rho, eps) | adam (beta1, beta2, eps)
  learning_rate: 0.05
  lr_half_life: null       # any optimizer: null (constant) or h > 0 steps (L4.2, ADR-103)
  weight_decay: 0.0        # any optimizer: λ >= 0, decoupled (L4.2, ADR-103)
```

Only the named optimizer's own settings are allowed; their defaults are those of `core/optim`
(momentum β 0.9; RMSProp ρ 0.9, ε 1e-8; Adam β₁ 0.9, β₂ 0.999, ε 1e-8). Since limitation L4.2
(ADR-103) every optimizer section, here and in every other method's config (imitation, DAgger, ES,
REINFORCE, actor-critic, PPO and its critic), also takes `lr_half_life` h (the rate of step t is
η · 2^(−(t − 1)/h); null, the default, keeps it constant) and `weight_decay` λ (after the
optimizer's own update every weight and bias also moves by −η_t · λ · θ, θ its value before the
step; 0, the default, is none); `core/optim/decay.py` applies both around any optimizer's step.
Since limitation L4.6 (ADR-104) `training.val_split: balanced` holds back round(f · n_c) examples
of every class c instead of round(f · N) at random (`learn/supervised/datasets.train_val_split`);
it is refused for the regression tasks and with `val_fraction` 0.
A run folder's `config.yaml` holds the *resolved* config (this format, every default written out,
except these three, which are written only when switched on, so a run without them stores what it
stored before them), so
`nd train --config runs/<id>/config.yaml` re-creates the run. Toy run folders written before task
4.6b hold the learner's flat `ToyConfig` dictionary; they are still read (converted on load).
`nd train --config FILE [--seed S] [--tag T] [--epochs E] [--runs-dir D]` overrides `seed`, `tag`
and `training.epochs`; an invalid config exits with status 2 and creates no run folder.

*Random search (task 5.7, ADR-040, `configs/random_search.yaml`):* `method: random_search`, `seed`, `tag`; `network` (a driving network: 7 inputs first, 2 outputs last; default [7, 16, 16, 2], tanh / tanh, xavier); `search.candidates_per_unit` (≥ 1, default 20); `fitness` (`track`, which must have split `train`, default `train_loop_01`; `start_fractions` in [0, 1) and `lateral_offsets`, default the Driving Exam's 5 × 2 starts; `target_laps`, default 2; since task 7.9, ADR-062, `formula`: `time_bonus` (default, fitness v2), `finish_bonus`, `progress` or, since limitation L7.2 (ADR-124), `true_speed`; an added field, so older configs read as `time_bonus`); `budget` (`units`, `env_steps`, `wall_clock_s`: at least one); `exams` (default true). `nd train` and `nd sweep` pick the method from the file; `--units` overrides `budget.units` (`--epochs` is for toy configs only, and the other way round). `nd resume --run <folder>` rebuilds the learner from the run's resolved `config.yaml` (`runner.learner_from_config`) and continues it with `runner.resume`; it refuses runs whose learner saves no state (toy) and finished runs (status 2).

*Imitation (task 6.3, ADR-047, `configs/imitation.yaml`):* `method: imitation`, `seed`, `tag`; `network` (a driving network, as for random search); `data` (`dataset`: a dataset id, or a selector `<teacher>-<tag>` meaning the newest dataset of that teacher and tag, `learn/supervised/demos.find_dataset`; `sha256`: 64 lowercase hexadecimal digits or null, default null; `val_fraction` in [0, 1), default 0.2: the share of whole episodes held back, round(v · E), at least 1); `training` (`epochs` required ≥ 1, `loss` mse | huber, default mse, `batch_size` ≥ 1, default 256); `optimizer` (as for toys); `checkpoint_every` (≥ 1 or null, default null); `exams` (default true). Validation does not look for the dataset. The runner (`runner.pin_dataset`) finds it in `--datasets-dir` (default `<repo>/data/demos`), refuses it when `sha256` is given and differs, and writes the run folder's config with the exact id and the checksum, so `nd train --config runs/<id>/config.yaml` and `nd resume` learn from the very same frames or refuse. `--epochs` overrides `training.epochs`; `--units` is refused. `nd train`, `nd sweep` and `nd resume` take `--datasets-dir`; `nd sweep` pins the dataset once for all seeds and summarises the final validation loss.

*DAgger (task 6.6, ADR-049, `configs/dagger.yaml`):* `method: dagger`, `seed`, `tag`; `network`, `data`, `optimizer`, `checkpoint_every` and `exams` as for imitation; `training` (`epochs_per_round` E ≥ 1, default 30; `loss`; `batch_size`); `dagger` (`rounds` ≥ 1, required: the run's units; `track`, a training track, default `train_loop_01`; `random_starts` R ≥ 1, default 10; `target_laps` ≥ 1, default 2; since the task 6.6 follow-up (ADR-050) `start_lateral_m` a in [0, 4.5], default 1.0, and `start_heading_rad` h in [0, π/4], default 0.1: each collection start is moved sideways uniformly on ±a and turned on ±h; `configs/dagger_wide.yaml` uses 3.0 and 0.35; since limitation L5.1b (ADR-108) `tracks`, a list of training roads instead of `track`, as `fitness.tracks` (ADR-106): never both, no road twice, every road split `train`, at most R roads; collection car c drives road c mod K, each road's starts drawn from the "collect" generator road after road; written into the resolved config only when given). Imitation and DAgger runs on a dataset of several roads also have `dataset.tracks` in meta.json (ADR-108). `--units` overrides `dagger.rounds`, `--epochs` is refused. The dataset is pinned as for imitation (`runner.pin_dataset`). `runner.train_dagger_run` runs it and then saves the collected frames (`runner.save_dagger_dataset`) into `--datasets-dir` (default `<repo>/data/demos`); `nd resume` of a DAgger run saves them when it ends. `nd sweep` summarises the final validation loss and the final on-policy error. The shipped config (10 rounds × 30 epochs = 300, S5a's length; checkpoint and exam every round) took 5.5–6.3 minutes per seed in task 6.6 (5 seeds side by side; about 4 min training and collecting, 1.5 min exams) and collected 149,000–178,000 frames.

*ES (task 9A.2, ADR-074, `configs/es.yaml`):* `method: es`, `seed`, `tag`; `network`, `fitness`, `budget` and `exams` as for random search; `es` (`population` N ≥ 2, default 50, even when `antithetic`; `sigma` σ > 0, default 0.05; `antithetic`, default true; `shaping` `centered_ranks` (default) or `raw`); `optimizer` (as for toys and imitation: any of the four with their own settings; default Adam, η 0.05). The defaults are `ESSettings`'s, and the shipped file uses them; η 0.05 was chosen by the task 9A.2 pilot (five one-factor arms around σ 0.05, η 0.02, seeds 90–91, 10 M environment steps, training-track fitness only). `--units` overrides `budget.units` (generations), `--epochs` is refused. `runner.train_es_run` trains it; `nd sweep` summarises the best centre's fitness; `nd resume` continues it exactly. *Since limitation L9.4 (ADR-131), additions without a version change:* `es.rewind_after` k (whole number ≥ 1, default null = never): after k generations without a better centre (and k more after each rewind) θ and the optimizer's memory (moments and step count) go back to the best centre's, the noise generator not; metrics lines then add `rewound` and `rewinds`, and the state adds `best_theta`, the best centre's optimizer buffers and `info.rewind`. `es.examine_final` (default false): after the last unit of a completed run the runner calls the learner's optional `close_unit()`, which scores the stepped θ alone (its car-steps in the budget), takes no step, and is written as one more metrics line (`closing: true`, no nudge statistics, no `population.jsonl` line) and checkpointed and examined as the last unit; the state adds `info.closed`, so a resume never scores it twice. Learners without `close_unit` are unchanged; with both options off an ES run is bit for bit the old one.

*NEAT (task 9B.4a, ADR-080, `configs/neat.yaml`):* `method: neat`, `seed`, `tag`; `fitness`, `budget` and `exams` as for random search; `network` (only `output_activation`, default tanh: every NEAT network starts as the minimal 7 × 2 one, 14 wires, P = 16, and new hidden nodes are tanh); `population` (`size` N ≥ 2, default 50, the GA's); `speciation` (9B.4: `excess_coefficient` c1, `disjoint_coefficient` c2, `weight_coefficient` c3 ≥ 0, defaults 1, 1, 0.4; `normalise_from` ≥ 0, default 20; `threshold` δ_t > 0, default 3; `target_species` ≥ 1 or null, default 10; `threshold_step` and `threshold_min` > 0, default 0.3 each); `reproduction` (9B.4: `elite` ≥ 0, default 1; `elite_min_size` ≥ 1, default 5; `survival_rate` in (0, 1], default 0.2; `min_parents` ≥ 1, default 2; `crossover_rate` and `disable_rate` in [0, 1], default 0.75 each; `stagnation_limit` ≥ 1, default 15; `protected_species` ≥ 1, default 2); `mutation` (9B.3: `perturb_rate` 0.8 and `replace_rate` 0.1 in [0, 1] with a sum of at most 1; `strength` σ ≥ 0, default 0.1; `weight_limit` ≥ 0 or null for Xavier's 0.8165, also the range of the first generation's weights; `add_node_rate` 0.03 and `add_connection_rate` 0.05 in [0, 1]). The defaults are `NeatSettings`'s (with 9B.4's `SpeciationSettings` and `ReproductionSettings` and 9B.3's `MutationSettings`), and the shipped file uses them. `--units` overrides `budget.units` (generations), `--epochs` is refused. `runner.train_neat_run` trains it; `nd sweep` summarises the best fitness; `nd resume` continues it exactly.

*Genetic algorithm (task 7.5, ADR-056, `configs/ga.yaml`):* `method: ga`, `seed`, `tag`; `network`, `fitness`, `budget` and `exams` as for random search; `population` (`size` N ≥ 2, default 50; `elite` E, 0 ≤ E < N, default 2); `selection` (`method` tournament | rank, default tournament; `tournament_size` k ≥ 1, default 3; `rank_pressure` s in [1, 2], default 1.5); `variation` (`crossover_rate` c in [0, 1], default 0.5; `mutation_rate` p in [0, 1], default 0.02; `mutation_strength` σ ≥ 0, default 0.05; since limitation L7.4 (ADR-126) `mutation_relative` r ≥ 0, default 0: a nudged gene's standard deviation is √(σ² + (r·g)²), σ the smallest nudge, stored in a run's config only when r > 0). The defaults are those of `learn/evolution/ga.py: BreedingSettings` and `GASettings`. One unit is one generation; `--units` overrides `budget.units`, `--epochs` is refused. `nd train` prints the best fitness and the generation that found it; `nd sweep` and `nd resume` summarise it as for random search. Since limitation L7.1 (ADR-123) `fitness.starts`: `fixed` (default: the configured starts every generation) or `fresh` (the GA only: as many new starts every generation, a place uniform on the road, up to 1.5 m sideways, up to 0.1 rad turned, from the run's generator "starts", the same for every network; saved with the generation as `start_fraction`, `start_lateral`, `start_heading`); stored in a run's config only when fresh; random search, ES and NEAT refuse `fresh`. Since limitation L12.2 (ADR-147) `fitness.disturb` (the GA and ES; random search and NEAT refuse it): `noise_m`, `grip`, `drag` and `brakes`, each a [lo, hi] pair (defaults [0, 2] m, [0.7, 1], [0.75, 1.5], [0.5, 1]): every start of every generation drives its own car with its own sensor noise σ, drawn from the run's generator "disturb", the same for every network, which also meet the same sensor errors per start; saved with the generation as `disturb_grip`, `disturb_drag`, `disturb_brakes`, `disturb_sigma`; and a top-level `checkpoint_every` k (the GA and ES) that also checkpoints every k-th generation; both stored only when given.
*Reinforcement learning (task 10.7b, ADR-085, `configs/reinforce.yaml`, `configs/actor_critic.yaml`, `configs/ppo.yaml`):* `method: reinforce | actor_critic | ppo` (the learners' names, so a run folder's method is its config's), `seed`, `tag`; `network` (the policy's mean: a driving network, as for random search); `environment` (`track`, which must have split `train`, default `train_loop_01`; `cars` N ≥ 1 per rollout, default 20; `target_laps` ≥ 1, default 2; `start_lateral` in [0, 2.5) m, default 1; `start_heading` in [0, π] rad, default 0.1: DAgger's random starts, at rest); `reward` (`progress_scale` k > 0, default 0.1; `crash_penalty` C ≥ 0, default 5: reward v1, ADR-083, recorded in every run's resolved config; since task 10.9 (ADR-087) `centre_penalty` b ≥ 0, default 0: −b·|e| per running step, and a config or run folder without the field means 0; since limitation L10.2, ADR-136, `crash_growth`, default null, or a share p_g in (0, 1]: before each update the world's crash fine is set to C·min(1, p/p_g), p the budget share used so far, measured as for `shrink` (a wall-clock-only budget is refused with it), the metrics line gains `crash_penalty`, the fine that update drove with, the live view scores a checkpoint with the fine of the update it drove (update max(1, n)), and the run folder stores `crash_growth` only when it is set; since limitation L10.4, ADR-137, `finish_bonus` β ≥ 0, default 0: a car that finishes its target laps n at t s gets β·k·n·L·(1 − t/T) in that step, L the track's centreline length and T the world's time limit, stored only when above 0; since limitation L11.3, ADR-142, `finish_only`, default false: only that bonus is paid, no progress reward and no fines, so it needs β > 0, C = b = 0 and no `crash_growth`, stored only when true); `policy` (`initial_std` σ₀, default 0.5; `learn_std`, default true; `min_std` and `max_std`, defaults 0.05 and 1, with min ≤ initial ≤ max; since limitation L10.1a, ADR-133, `shrink`, default null, or `start` p₁ (default 0.5), `end` p₂ (0.9) and `final_std` σ_end (0.01, at most `max_std`): from the budget share p₁ the ceiling on σ falls geometrically to σ_end at p₂ and stays there, the floor is min(`min_std`, ceiling), p is measured in `budget.env_steps` or `budget.units` (the larger share), a wall-clock-only budget is refused with it, the metrics line gains `std_range` [floor, ceiling] and the run folder stores `shrink` only when it is set; since limitation L10.6, ADR-135, `squash`, default false: true draws the noise before the output tanh, a = tanh(z + σ·ε), so no action leaves [−1, 1] (§6.10), needs `network.output_activation` tanh, adds `saturated_share` to the metrics line and is stored only when true); `returns` (`gamma` in [0, 1], default 0.99; REINFORCE only: `weighting` `reward_to_go` (default) or `episode`); `optimizer` (the actor's, as for toys: default Adam at η 0.001, PPO 3·10⁻⁴); `budget` (as for random search; `--units` overrides `budget.units`, one unit = one policy update; `--epochs` is refused); `exams` (default true). `actor_critic` and `ppo` add `critic` (`layer_sizes` with 7 inputs first and 1 output last, default [7, 16, 16, 1]; `hidden_activation` tanh, `output_activation` linear, `init_scheme` xavier; `steps` K ≥ 1, default 10; its own `optimizer`, default Adam η 0.003); `ppo` adds `ppo` (`gae_lambda` in [0, 1], default 0.95; `clip_epsilon` > 0, default 0.2; `epochs` ≥ 1, default 10; `minibatches` ≥ 1, default 32; `entropy_coef` ≥ 0, default 0; `normalize_advantages`, default true; since limitation L11.1, ADR-140, `keep_frames`, default null, or `dataset` (an id or `<teacher>-<tag>`, pinned with its `sha256` by the runner as imitation's), `coef` λ ≥ 0 and `batch_size` B ≥ 1 (default 256): every minibatch step also draws B of the dataset's frames with the generator "demos" and the actor climbs L_clip + c_H·H − λ·L_im, L_im imitation's mean squared error on them; the metrics line gains `keep_frames_loss`, the state the generator, the run's budget the dataset's frames once in update 1, all only when it is set, and the run folder stores it only when it is set; since limitation L11.2, ADR-141, `critic_warmup` k ≥ 0, default 0: in updates 1 to k only the critic learns, the actor's network, σ and optimizer staying as they were, and every metrics line gains `actor_frozen`, both stored only when k > 0). A section of another RL method is an unknown field. Every default is the learner's own (`learn/rl/`), the settings the 10.5–10.7 checks ran (ADR-085, D4A); the shipped files hold them with `budget.units: 300`. `experiment/config.py`: `to_reinforce_settings`, `to_actor_critic_settings`, `to_ppo_settings`, `to_reward_params`.

*Blind inputs (limitation L2.1, ADR-111):* the driving network section of imitation, DAgger, the GA, REINFORCE, the actor-critic and PPO takes `network.blind_inputs`, a list of observation names (§6.1: `ray_far_left` … `heading_error`; none twice, not all seven), default empty. The learner zeroes every weight from those inputs into the first hidden layer of its first network (after the same draw, so a blind run starts from its seeing twin's network minus those weights) and keeps them at exactly 0: imitation, DAgger and the RL actors set their gradient to 0 before every optimizer step and the new weights to 0 after it (`core/nn/blind.py: blind_first`); the GA's mutation still draws for every gene, then a blind gene keeps its crossed value (0) and is left out of the mutation record (`next_generation(..., frozen=)`). The critic of the actor-critic and PPO still sees every input. The network file is an ordinary one whose output cannot depend on a blind input, so the exam, replays and every view need no mask. Random search and ES refuse the key; NEAT's network section has no such field. The resolved config writes it only when it names an input, so every older run's stored config is unchanged. Study S2e trains with `blind_inputs: [heading_error]`.

*Pretrain, then fine-tune (task 11.2, ADR-089, `configs/ga_finetune.yaml`, `configs/ppo_finetune.yaml`), an added field without a version change:* `ga` and `ppo` configs may have `pretrained`, default null (a config or run folder without it means null, and nothing changes): `run` (letters, digits, `_`, `-`: a run id, or `<method>-<tag>` meaning the newest **completed** such run, `experiment/teachers.find_run`), `unit` (≥ 0, or null: the training-track rule's checkpoint, as for a teacher) and `sha256` (the checkpoint file's checksum, or null). Validation does not look for the run. The runner (`runner.pin_pretrained`) finds it in the folder the new run goes into, refuses a NEAT (DAG) network, a network whose layer sizes or activations are not the config's `network`, and a checkpoint whose checksum differs, and writes the run folder's config with the exact run id, unit and checksum; `nd resume` therefore needs the pretrained run still there and unchanged. `network.init_scheme` is then unused. GA: generation 1 is the pretrained genome (row 0) and N − 1 copies mutated with the config's own `variation` (generator "pretrained"; `learn/hybrid/pretrain_finetune.py: pretrained_founders`). PPO: the policy's mean network; σ₀, the critic and every generator are as without it. `nd train --pretrained <run>` replaces the section by `{run}`. `nd sweep` pins once, so all seeds start from the same network. The shipped files are `ga.yaml` and `ppo.yaml` with this section (`imitation-default`), seed 200 and tag `finetune`.

*Evolve first, then refine (task 11.3, ADR-090, `configs/ppo_evolved.yaml`)* uses the same section and no new field: `ppo.yaml` with `pretrained.run: ga-default` (seed 300, tag `evolved`). `unit: null` is then the early hand-over, the GA's first checkpoint that finishes all 10 training starts; a later generation is named by `unit`.

*Distillation (task 11.1, ADR-088)* has no method of its own: `configs/distill.yaml` is an `imitation`
config whose `data.dataset` names a dataset with teacher `network`, with seed 100 (a student must not
use its teacher's seed) and `checkpoint_every: 5`.

*Several training roads (limitation L5.1a, ADR-106), an added field without a version change:* the
score methods' `fitness` (random search, GA, ES, NEAT) and the RL methods' `environment`
(REINFORCE, actor-critic, PPO) take either `track` (one road, as before) or `tracks` (a list of
one or more road names, e.g. `training/train_gentle_01`), never both; no road twice; every road's
split must be `train` (a validation road, a test road, a circuit or an exam track is refused);
at most as many roads as starts (`fitness`) or cars (`environment`). Start k drives road k mod K,
car i road i mod K. The resolved config writes `tracks` only when it is given (and then `track:
null`), so a config without it is stored exactly as before.

### 6.16 Demonstration dataset (dataset v1, task 6.1, ADR-044)
A folder `data/demos/<YYYYMMDD-HHMMSS>-<teacher>-<tag>/` (git-ignored; `-2`, `-3`, … when the name
exists), written and read by `learn/supervised/demos.py` (`save_dataset`, `DemoDataset.load`):

```
data/demos/<dataset_id>/
  dataset.npz   observation (F, 7), label (F, 2), episode (F,), step (F,), x, y, psi, v (F,)
  meta.json     dataset_version 1, dataset_id, tag, created_at, teacher {kind, params}, track,
                track_split, starts, episodes [{index, start_kind, start_s0_m, start_lateral_m,
                start_heading_offset_rad, start_speed_mps, status, frames}], demo_frames, env_steps,
                straight_share, observation/action/physics versions and names, dt, world_config,
                car_params, git_commit, git_dirty, neurodrive_version
```

- A **frame** (row) is one car at one step t while it was still driving: car i contributes steps
  0 .. n_i − 1, n_i being the steps it drove before its episode ended (`EpisodeMetrics.steps`).
  Rows are in episode order, then step order. `demo_frames` = F = the number of rows, the
  budget an imitation learner reports; `env_steps` = the car-steps driven while recording (= F).
- `observation` is o_t, exactly what the student sees (observation v1); `label` is the teacher's
  action for that state, clipped to [−1, 1] (for a demonstration, the action it drove with).
  `x, y, psi, v` are kept for drawing only and are never inputs.
- Teachers: `expert` (`nd demo-record`); `racing_expert` and `racing_expert_full` (limitation L5.3, ADR-112: `nd demo-record --teacher racing_expert`, recorded exactly as `expert`, also on several roads and with `--starts-from`; `teacher.params` are their `RacingParams`); `dagger` (task 6.6, ADR-049: the frames a DAgger run collected, saved as `<time>-dagger-<run tag>` when the run ends: the network drove, the expert labelled; `teacher` = `{kind: "dagger", labeller: "expert", params}` (labeller `racing_expert` or `racing_expert_full` for a run with `dagger.expert: racing` or `racing_full`), every episode has `start_kind` `dagger` and its `round`, and the metadata adds `teacher_queries` (= F), `dagger` {base_dataset, epochs_per_round, rounds} and `dagger_run`, the run id); `keyboard` (task 6.1b, ADR-051: a person driving one car in the live session, recorded by `DemoRecorder`; `teacher` = `{kind: "keyboard", params: {}}`, `starts` = `{kind: "live", seed}` (`seed` null for the track's fixed start), every episode has `start_kind` `live` and its start pose, and its `status` is the car's outcome or `stopped` for a drive cut short by Reset or Save; the label is the clipped key input, steer and throttle each in {−1, 0, +1}); since task 6.7 (ADR-052) datasets of one teacher can be merged (`nd demo-merge`: `starts` = `{kind: "merged", sources}`, `merged_from`, every episode keeps `source_dataset` and `source_index`) and the expert can record from another dataset's starts (`nd demo-record --starts-from <dataset> [--match-frames]`: `starts` = `{kind: "from_dataset", source_dataset, match_frames}`, `start_kind` `from_dataset`, status `truncated` for a drive cut at the source's frame count); `network` (task 11.1, ADR-088: a checkpoint of a run drove, `nd demo-record --teacher network --run <run folder> [--unit n]`, recorded by `learn/hybrid/distill.py` from the same starts as the expert; the label is the network's own action; `teacher` = `{kind: "network", params: {run, unit, method, seed, chosen_by, cost {env_steps, demo_frames, teacher_queries}, selection_steps}}`: `chosen_by` is `training` (the training-track rule, `experiment/teachers.py`) or `unit` (named by the caller, selection steps 0), and `cost` is what the teacher's run had spent by that unit). The expert records
  from the Driving Exam's starts on a **training** track (held-out tracks are refused) plus
  `random_starts` seeded random starts (arc length uniform on the lap, ±1 m sideways, ±0.1 rad,
  from the `starts` stream of `make_rng(seed)`; default 10, seed 0; since the task 6.6 follow-up,
  ADR-050, `nd demo-record --start-lateral A --start-heading H` widens the two ranges, recorded in
  `starts.random_lateral_m` and `starts.random_heading_rad`); episodes are numbered exam
  starts first. Since limitation L6.1a (ADR-120) the random starts can begin too fast and their
  drives can be short: `--start-overspeed X` starts each at min(30, v_plan + u·X) m/s (v_plan the
  first expert's planned speed there, whoever drives; u uniform on [0, 1), drawn after the road's
  other draws) and `--cut-after T` keeps at most round(T / dt) steps, status `truncated` for a car
  still driving; recorded in `starts.random_overspeed_mps` and `starts.random_cut_s`, which are
  absent when not used. The same options give an identical dataset apart from `dataset_id`, `created_at`
  and provenance.
- **Teacher `live` (limitation L1.8, ADR-115):** a drive saved from the live view after it was
  driven (`save_drive`, §7), whoever drove; `demos.live_dataset` builds it. Its name stays `live`
  so that a saved drive of the expert never becomes the newest `expert-<tag>`. `teacher.params`
  has `driver` (the scenario's `policy`) and: `neuron` → `settings` [{from_step, weights, bias,
  activation, throttle}], the settings that really drove, each with the first step it decided;
  `constant` → `steer`, `throttle`; an expert → `expert`, its parameters; `checkpoint` → what
  teacher `network` stores (run, unit, method, seed, `cost`, ...); `random_networks` →
  `layer_sizes`, `seed`, `n_cars`, `car`; `population` → `run`, `unit`, `row` (for the ghost its
  own unit and row), `cost`. Every episode has `start_kind` `live`; its status is the car's
  outcome, or `stopped` if it was still driving. `distill.total_experience` counts `cost`.
- **Teacher `relabelled` (limitation L6.7, ADR-121):** another dataset's states with a scripted
  expert's answers (`nd demo-relabel <dataset> [--expert <kind>] [--tag]`, `demos.relabel_dataset`).
  `teacher` = `{kind: "relabelled", labeller, params, driver}`: which expert answered, and the
  teacher who drove. The metadata adds `relabelled_from` (the source's id) and `teacher_queries`
  (= F); every other array and the episodes equal the source's. The readings are computed again
  first and must equal the stored ones within 1e-9. `distill.total_experience` counts the driver's
  cost.
- **Dataset v2 (limitation L5.1b, ADR-108): several training roads.** A recording on K > 1
  roads (`nd demo-record --tracks <road,...>`, a DAgger run with `dagger.tracks`, or `nd
  demo-merge` of datasets on different roads) is written with `dataset_version` 2. Its meta.json
  has `tracks` (the roads' names, in the order given), `world_configs` ({road: world rules}: the
  time limit ⌈L · ℓ / 16⌉ s depends on the road's length ℓ), `track_split` `train`, and `track`
  on every episode, instead of v1's `track` and `world_config`; everything else as v1, and
  `dataset.npz` unchanged (a frame's road is its episode's). Starts are dealt as ADR-106 deals
  the score methods': exam-like start k on road k mod K, at its fraction of that road's length,
  random start j on road j mod K, each road's random starts drawn from the one `starts` stream,
  road after road; episodes keep start order. A road is named by its track name, and its file is
  `tracks/<name>.json` or the one file of that name in a folder under `tracks/`
  (`demos.road_file`). A recording on one road is still written as v1, byte for byte.
  `DemoDataset.load` reads both versions (`demos.dataset_roads`, `episode_roads`,
  `world_configs`); `--starts-from` drives each source episode on its own road.
- Shown by the dataset inspector (task 6.2, ADR-045; dense coverage and the comparator, ADR-046): `GET datasets` and `GET datasets/{id}` (§7).

## 7. Server API (api v1.52, ADR-155, ADR-148, ADR-144, ADR-139, ADR-134, ADR-132, ADR-130, ADR-129, ADR-127, ADR-125, ADR-118, ADR-115, ADR-114, ADR-112, ADR-110, ADR-109, ADR-108, ADR-105, ADR-089, ADR-086, ADR-085, ADR-081, ADR-080, ADR-074, ADR-070, ADR-069, ADR-068, ADR-060, ADR-059, ADR-058, ADR-057, ADR-056, ADR-051, ADR-016, ADR-018, ADR-019, ADR-023, ADR-024, ADR-025, ADR-026, ADR-027, ADR-028, ADR-031, ADR-033, ADR-035, ADR-041, ADR-042, ADR-045, ADR-046, ADR-047, ADR-048, ADR-049)

REST (`/api/...`):
- `GET health` → `{status: "ok", version}` (`version` is the NeuroDrive package version)
- `GET tracks` → `{tracks: [{name, split, group, title}]}` (split `train`, `heldout`, and since api v1.35 `validation`, ADR-105; since api v1.51, limitation LV.9, ADR-148: `group` `usual` or `circuits`, `title` the name to show, and without `--tracks-dir` the 23 files of `tracks/circuits/` follow the usual tracks); `GET tracks/{name}` → geometry for drawing:
  `{name, split, width, length, start_s0, centerline, left, right}` (the last three are lists of
  [x, y] points in metres rounded to 2 decimals; the loops are closed without repeating the first point)
- `GET activations` → `{z, curves}`: z from −5 to 5 and, for each of tanh, sigmoid, relu and linear,
  the function's values on those z (so the browser can draw the curves without computing them)
- `GET runs`, `GET runs/{id}` (config, meta, metrics), `GET runs/{id}/checkpoints`
- `GET runs/{id}/checkpoints/{unit}`: network as JSON
  *As built (task 3.8, ADR-031, api v1.10):* `GET runs` → `{runs: [{run_id, method, tag, status,
  started_at, ended_at, checkpoints, last_unit}]}` newest first; `GET runs/{id}` → `{run_id,
  config, meta}`; `GET runs/{id}/metrics` → metrics as columns `{unit, loss, loss_before,
  grad_norm[layer], diverged}` (6 significant digits); `GET runs/{id}/checkpoints` → `{units}`;
  `GET runs/{id}/checkpoints/{unit}` → `{layer_sizes, activations, weights, biases}` (the live
  `network` layout); `GET runs/{id}/checkpoints/{unit}/toy` (toy runs only) → `{network, loss,
  data_x, data_y, grid_x, grid_y, prediction_curve | prediction_map, weight_gradients,
  bias_gradients, glow, max_gradient}`, glow = |dL/dW| / max|dL/dW| per checkpoint. Read-only;
  run ids must look like folder names (no path escape); unknown → 404, toy view of a non-toy run
  → 400. `nd serve --runs-dir` chooses the folder (default `<repo>/runs`).
  *Added in api v1.11 (task 4.7b, ADR-033):* each `GET runs` entry has `sweep` (the sweep id of a
  run made by `nd sweep`, else null). `GET runs/compare?ids=a,b,...&metric=loss|val_loss` →
  `{metric, groups, runs, skipped}`: the runs grouped by sweep (a run without one is its own group)
  in request order; per group `{group_id, run_ids, unit, median, q1, q3, n_present, n_finite,
  final_median, final_q1, final_q3, n_diverged}` computed by `experiment/stats.py` (a diverged run
  counts as +infinity, sent as null); per run `{run_id, group_id, seed, status, diverged, unit,
  values, final}` (`loss` from epoch 0 = the loss before training, `val_loss` from epoch 1);
  `skipped` = runs without the metric. Unknown or malformed id → 404; no ids, more than 64 or an
  unknown metric → 422. Shown in the Experiment page's "Compare runs" tab.
- `GET runs/{id}/checkpoints/{unit}/diff?from={unit}`: per-weight change
  *As built (task 5.9, ADR-042, api v1.14):* → `{run_id, unit, from_unit, layer_sizes, weight_delta,
  bias_delta, max_abs_delta, weight_change, bias_change}`: delta = w(unit) − w(from) (6 significant
  digits), M = `max_abs_delta` = the largest |delta| over every weight and bias, change = delta / M
  in [−1, 1] (4 decimals; all 0 when M = 0). 400 when the layer sizes differ, 404 for an unknown
  run or checkpoint, 422 without `from`. *Since api v1.30 (task 9B.4a, ADR-080):* both
  `GET runs/{id}/checkpoints/{unit}` and its `diff` answer 400 with a plain message for a NEAT
  checkpoint (a DAG network has no layers to send); the Timeline treats a failed diff as "no diff".
  *Since api v1.31 (task 9B.5, ADR-081):* `GET runs/{id}/checkpoints/{unit}/dag_diff?from={unit}`
  → `{run_id, unit, from_unit, new_nodes, wire_new, weight_delta, weight_change, bias_new,
  bias_delta, bias_change, removed_wires, max_abs_delta}` for two NEAT (DAG) checkpoints
  (`explain/dag.py: dag_change`): a node is matched by its id and a wire by its (source, target)
  pair (in a NEAT run, the same gene); per wire of `unit` in `dag_network` order whether it is new
  and Δw = w(unit) − w(from) (0 when new), per computing node the same for its bias;
  `new_nodes` the ids `from` lacked, `removed_wires` the [source, target] pairs `from` had and
  `unit` does not; M = the largest |Δ| over matching weights and biases, change = Δ / M (deltas
  6 significant digits, changes 4 decimals). 400 for a layered checkpoint (and the layered `diff`
  names `dag_diff` in its 400 for a DAG), 404 for an unknown run or checkpoint, 422 without `from`. `GET runs/{id}/exams/{unit}` → `{run_id, unit, card}`, the
  stored exam card (404 when there is none).
- `POST runs` (launch from a config), `POST runs/{id}/stop`
  *As built (task 5.8, ADR-041, api v1.13):* `GET configs` → `{configs: [{name, method, task,
  seed, tag, length_field, length}]}`: every `*.yaml` directly in `configs/` that `nd train`
  accepts (`length_field` is `epochs` for toy configs, `units` for random search; `length` the
  file's value or null). `POST runs` with body `{config, seed, seeds, tag, epochs, units}` (a listed file
  name and the `nd train` overrides; null keeps the file's value; unknown fields refused) →
  `{run_id}` once the new process has created its folder. 422 (with the config's problems as a
  list) for an unknown config or a config that does not validate with the overrides, and nothing
  is started; 409 when 4 launched runs are already training; 500 when the process ends before
  creating its folder or takes more than 60 s. `POST runs/{id}/stop` → `{run_id, stop_requested:
  true}`: writes the run folder's stop request (any running run, also one started in a terminal);
  404 unknown run; 409 when the run has already ended, or when its
  process has gone (killed: `nd resume` continues it). *Since api v1.42 (ADR-118):* `seeds`
  (`0-4`, `0,2,7`; `seed` then null) starts a sweep and `run_id` is its first run's; stopping one
  run of a sweep ends the sweep. *Since api v1.17 (task 6.3, ADR-047):*
  `method` may also be `imitation` (`length_field` `epochs`, `task` null); a launched imitation run
  finds its dataset in the default `<repo>/data/demos`; since limitation L6.9 in the datasets
  folder the server itself uses (`nd serve --datasets-dir`), where a launched DAgger run also saves
  its collected frames (no message changed). *Since api v1.19 (task 6.6, ADR-049):*
  `method` may also be `dagger` (`length_field` `units`: its rounds, `length` = `dagger.rounds`;
  the launch's `units` override sets the rounds). *Since api v1.21 (task 7.5, ADR-056):* `method`
  may also be `ga` (`length_field` `units`: its generations, `length` = `budget.units`).
  *Since api v1.29 (task 9A.2, ADR-074):* `method` may also be `es` (likewise: `units`, its
  generations). ES runs take part in `POST compare` like the GA's (native panel: the best
  centre's fitness so far); the GA-only endpoints (`generations`, `evolution`, `lineage`, the
  population driver) refuse them. *Since api v1.30 (task 9B.4a, ADR-080):* `method` may also be
  `neat` (likewise: `units`, its generations). NEAT runs take part in `POST compare` like the GA's
  (native panel: the best fitness so far); the GA-only endpoints refuse them too. *Since api
  v1.32 (task 10.7b, ADR-085):* `method` may also be `reinforce`, `actor_critic` or `ppo`
  (likewise: `units`, their policy updates). RL runs take part in `POST compare` (native panel:
  `mean_return`, the mean undiscounted return of each update's rollout, with the new objective
  `return`, higher is better); the GA-only endpoints refuse them too.
- `GET runs/{id}/evolution`: a GA run's evolution charts
  *As built (task 7.7, ADR-058, api v1.23):* → `{run_id, population, elite, unit, best_so_far,
  best, q3, median, mean, q1, worst, zero, diversity, finished_share, finishers, champion,
  band_width, edges, counts}`, computed by `experiment/evolution_view.py` from `metrics.jsonl` and
  `extra/population.jsonl`: entry g of every list is generation `unit[g]`; the six statistics
  summarise its N fitness values (quartiles by linear interpolation); `best_so_far`, `diversity`,
  `finished_share` and `finishers` are the GA's own metrics; `zero` the networks at exactly 0;
  `edges` the B + 1 band edges (w = 0.05 from 0 to 2, extended in whole bands if a fitness lies
  outside; one set per run) and `counts[g][k]` the networks with edges[k] ≤ F < edges[k + 1]
  (adding up to N). 6 significant digits. Unknown or malformed id → 404; not a GA run, or a
  generation without its population line → 400.
- `GET runs/{id}/evolution?start=k` and `GET runs/{id}/generations/{g}/starts`: one start at a time
  *As built (task 7.7 follow-up, ADR-059, api v1.24):* `?start=k` (0-based) computes `best` …
  `worst`, `best_so_far` (the highest best on start k up to g), `zero` and `counts` from f on
  start k instead of F; `start` names it (null: every start). Every answer also has `n_starts`
  (S, or null when a generation has no per-start results), `start_finish_share[g][k]` and
  `start_mean[g][k]` (null without them). A start that does not exist, or a run without per-start
  results, → 400; a negative start → 422. `generations/{g}/starts` → `{run_id, unit, population,
  n_starts, elite, champion, start_fraction, start_lateral_m, fitness, order, start_fitness,
  status, progress, finish_time, finish_share, start_mean}` (`experiment/evolution_view.py:
  generation_starts`): `order` the rows best first by F (the GA's ranking), row i of every (N, S)
  list network i, `status` names (crashed, finished, stalled, timeout), `finish_time` null where
  it did not finish, 6 significant digits; unknown run → 404; not a GA run, no such generation or
  no per-start results → 400. *Since api v1.38 (limitation L5.1d, ADR-110):* a run trained on
  several roads is answered too (it was refused), with `start_roads`, the road name of every start
  (start k on road k mod K); null for a run on one road. Its ancestry is answered too.
- `GET runs/{id}/generations/{g}/ancestry?row=r` and `GET runs/{id}/generations/{g}/rows/{r}/mutation`:
  a GA run's lineage
  *As built (task 7.8, ADR-060, api v1.25):* `ancestry` → `{run_id, unit, row, n_genes, steps}`
  (`experiment/lineage_view.py: ancestry`): the line of descent of row r (default the champion)
  from generation g back to generation 1 through each network's main parent (an elite's copied
  row), each step `{unit, row, fitness, rank, origin, parents, crossed, main_parent, from_main,
  from_other, mutated, distance}` (distance = Euclidean distance of the genome from the main
  parent's). `mutation` → `{run_id, unit, row, origin, parents, parents_fitness, parents_rank,
  crossed, main_parent, other_parent, fitness, rank, n_genes, n_mutated, n_from_other,
  layer_sizes, weight_delta, bias_delta, max_abs_delta, weight_change, bias_change,
  weight_mutated, bias_mutated, weight_from_other, bias_from_other}` (`mutation_change`): the
  nudge of each mutated gene against the parent that gene came from (not the main parent), D the
  largest |nudge|, change = nudge / D, in the checkpoint diff's shapes. 6 significant digits
  (changes 4 decimals). *Since limitation L7.8 (ADR-128), same answers:* both requests read the
  line files from their ends, one line at a time, and the walk holds two generations' genomes at
  most, so a request's memory does not grow with the run's length; the Network view draws
  `bias_change` (and `CheckpointDiff.bias_change` in the Change view) as a ring around each neuron. *Since api v1.34 (task 11.2, ADR-089)* a step's `origin` may be `pretrained`
  (generation 1 of a fine-tuned run), its `mutated` the genes nudged away from the pretrained network;
  the Network view's lineage banner says which row is that network and which are copies of it.
  Unknown run → 404; not a GA run, no lineage (trained before 7.8), no such
  generation or row, generation 1 (random, no parent), unknown origins, or an unmutated gene that
  does not equal its source (damaged) → 400; a negative `row` → 422.
- `GET datasets`, `GET datasets/{id}`: demonstration datasets (dataset v1, §6.16)
  *As built (task 6.2, ADR-045, api v1.15):* the server reads the dataset folders in `nd serve
  --datasets-dir` (default `<repo>/data/demos`). `GET datasets` → `{datasets: [{dataset_id, teacher,
  tag, track, created_at, demo_frames, episodes, finished, straight_share}]}` newest first (a folder
  whose name is not a dataset id or whose `meta.json` cannot be read is left out). `GET
  datasets/{id}` → `{dataset_id, meta, labels, observations, map}`, computed by
  `experiment/dataset_view.py`: `labels` (steer, throttle) and `observations` (the 7 inputs in
  observation v1 order) are histograms `{name, lo, hi, edges, counts, min, max, covered}` over the
  quantity's fixed range (labels [−1, 1], rays and speed [0, 1], heading error [−1, 1]) in 20 equal
  bins, `counts[b]` = frames in [edges[b], edges[b+1]) with the last bin closed, so the counts add up
  to F; `covered` = (max − min) / (hi − lo). *Since api v1.36 (limitation L5.1b, ADR-108):*
  the list's entries add `tracks` (every road; `track` is the first); `GET datasets/{id}?track=<road>`
  puts only that road's frames on the map (the first road without it; a road the dataset does
  not have → 400) and answers `tracks`, `map_track` and `map_geometry` (the road to draw, as
  `GET tracks/{name}` gives it, found under `tracks/` by its name; null when there is no such
  file). The histograms still count every frame. The Datasets tab has a "Road" picker for a
  dataset on several roads; "Compare with" draws B on that road when B was recorded there. *Since api v1.16 (6.2 follow-up, ADR-046):* also
  `dense`, the dense coverage d = (summed length of the bins holding at least `dense_threshold` =
  τ·F frames, τ = 1 %, each clipped to [min, max]) / (hi − lo) ≤ `covered`. `map` = `{stride, x, y, steer, throttle, episode}`:
  every k-th row, k = ⌈F / 4000⌉ (positions to 2 decimals, labels to 4). Unknown or malformed id →
  404; a folder that does not load as dataset v1 → 400 with the reason. Shown in the Experiment
  page's "Datasets" tab, which can compare two datasets ("Compare with": it fetches both details).
- `POST replay` {run, unit, track, seed, focus_cars} → Episode Recording
  *Not built (task 5.9, ADR-042):* a checkpoint is replayed in the live session instead (the
  `"checkpoint"` driver below), so every view and tool works on it; `POST replay` stays planned
  for when a recording is needed as data (for example population replays, Phase 7). Since api v1.40
  (limitation L5.6, ADR-114) the live session remembers the whole drive, so a replay can be scrubbed
  from its first step without it.
- `POST explain/forward` {network ref, observation} → ForwardTrace + contributions + sensitivity
  (deferred to Phase 5, when checkpoints give networks a reference; live what-if uses the
  `what_if` WebSocket command instead, ADR-025)
- `POST explain/response` {run, units, output, input, range} → response curves
- `POST compare` {run_ids} → aligned exam and budget tables
  *As built (task 8.1, ADR-069, api v1.27):* body `{run_ids, metric, budget, selection}` (extra
  fields refused): 1 to 100 run ids; `metric` one of `training_completion`, `training_progress`,
  `heldout_completion`, `heldout_progress` (default), `heldout_crash`; `budget` one of `env_steps`
  (default), `demo_frames`, `teacher_queries`, `wall_clock`, `unit`; `selection` `last` (default)
  or `training`. → `{metric, budget, selection, exam_version, groups, panels, skipped}`
  (`experiment/compare.py`, 6 significant digits): per group (a sweep, or a single run, in request
  order) `{group_id, method, baseline, run_ids, seeds, units, seed_values, table, final_budget,
  curve_x, curve_median, curve_q1, curve_q3, flat}`: `units[i]` the checkpoint run i contributes
  (its last examined one, or the one chosen on the training track: highest training completion
  rate, then training median progress, then the earliest), `seed_values[i]` that checkpoint's
  `metric`, `table` the median, Q1 and Q3 of all five exam numbers across the seeds,
  `final_budget[i]` run i's budget at its last examined checkpoint; the curve is the step-hold
  curve (a seed's value at budget x = the score of its latest examined checkpoint with budget ≤ x;
  points = every checkpoint budget of every seed from the largest first to the smallest final
  budget), empty for a baseline and for seeds never examined at one common budget, `flat` when it
  is the single point 0. A checkpoint's budget is its own unit's metrics line (`env_steps_total`,
  `demo_frames_total`, `teacher_queries_total`, `wall_clock_s`, or the unit), 0 at unit 0.
  `panels`: `{method, metric, objective, formula, groups}` per method, native metric and fitness
  formula, each group `{group_id, run_ids, unit, median, q1, q3, n_present, n_finite,
  n_diverged}` per unit (`stats.curve_bands`, null = +infinity): validation loss (training loss
  without a validation set) for imitation and DAgger, `best_fitness` for the GA and random search
  (and ES and NEAT), `mean_return` per update for REINFORCE, the actor-critic and PPO (objective
  `return`, api v1.32, task 10.7b).
  *Task 8.2 (ADR-070, api v1.28):* each group also has `budget` = `{run, checkpoint,
  selection_steps, unspent}`: `run` and `checkpoint` hold the median, Q1 and Q3 across the seeds of
  every currency (`env_steps`, `demo_frames`, `teacher_queries`, `wall_clock`, `unit`) for the whole
  run (its last metrics line) and at the checkpoint it reports; `selection_steps` summarises each
  run's training-track exam car-steps summed over every examined checkpoint (the `steps` of the
  cards' training-split episodes), null under `last` and for a baseline; `unspent` lists the
  currencies no seed spent at all.
  `skipped`: runs without exam cards. Empty list or more than 100 ids → 422; unknown or malformed
  id → 404; no run with exam cards, mixed exam versions, a card without its metrics line → 400.
  Exam-card numbers are cached by path, modification time and size (`RunLibrary._card`).
  *Limitation L5.2 (ADR-109, api v1.37):* `selection` may also be `validation`: each run's
  checkpoint with the highest V on the validation roads, then the earliest (its `validation/`
  records, `nd validate`); `selection_steps` then sums the validation drives' car-steps. Under
  `training`, a run trained on several roads is ranked by (T, G) from its `training_roads/`
  records (selection steps: their car-steps). A run with one examined checkpoint (a baseline)
  needs neither. A run lacking the records → 400 naming `nd validate --run <id>`.
  *Limitation L8.2 (ADR-129, api v1.45, additive):* the body may give `schedule`, `all` (default:
  every examined checkpoint, as before) or `equal`: each rule picks only among the equal
  schedule's candidates (`compare.equal_schedule`: the K = 10 examined units from 1 on nearest, on
  a log scale, to 10 targets spaced evenly on a log scale from 1 to the run's last unit, each
  taking a different unit; all of them when there are at most 10; unit 0 only for a run examined
  only there), and `selection_steps` counts only their drives. The response echoes `schedule`, and
  each group has `chances[i]`, the number of candidates of run i. `nd validate --schedule equal`
  drives only those candidates.
  *Limitation L8.3 (ADR-130, api v1.46, additive):* each `GET runs` entry has `study` (meta.json's
  study id, else null). The compare body may give `group_by`, `sweep` (default, as before) or
  `arm`: a run of a study joins the group `<study>/<method>/<arm>`, the arm being its tag without
  the `-s<seed>` ending (`compare.arm_of`), any other run keeps its sweep; and `reference`, a group
  id (default: the first learning group; unknown → 400). Each group's runs are listed in seed
  order, then by id. Each group has `ci[metric] = {low, high}`, the 95 % bootstrap interval of the
  median over its seeds (`stats.bootstrap_median_ci`, seed 2026), and the response has
  `group_by`, `reference` and `differences: [{group_id, estimate, low, high, clear}]`, each other
  group's median minus the reference's in the asked metric with its unpaired 95 % interval
  (`stats.bootstrap_median_difference`, seed 2026; `clear` when it leaves out 0).
  *Limitation L9.6 (ADR-132, api v1.47):* `what_if` also answers for a NEAT (DAG) network: the
  `explanation` message's `trace` and `explain` are null for one, and its new `dag_trace` and
  `dag_explain` hold the forward pass and explanation for the tried observation; the new required
  `outputs` is the network's real answer for both kinds. `GET runs/{id}/evolution` also answers
  for ES runs (N = the nudged copies, elite 0, champion the best nudge, best so far the best
  centre's fitness) and NEAT runs (elite = the most genomes passed on unchanged); neither has
  per-start results (`n_starts` null), so `?start=k` and `generations/{g}/starts` stay GA-only.
  *Limitation L10.1b (ADR-134, api v1.48):* `GET runs/{id}/noisy_exams/{unit}` → `{run_id, unit,
  card}`, an RL checkpoint's noisy card as stored (404 without one, naming `nd exam --noisy`).
  `POST /api/compare` answers per group `noisy_units` (each run's chosen unit when that checkpoint
  has a noisy card, else null) and `noisy_table` (the five exam numbers of those noisy cards,
  median and IQR, or null when none has one); no rule reads them. `load_scenario`'s `checkpoint`
  takes `noisy` (default false): for a REINFORCE, actor-critic or PPO run the replay is driven by
  the policy with its noise, exactly the noisy card's drives on that track, and Reset drives the
  same nudges again; another method's run answers `error`. The scenario echoes `checkpoint.noisy`.
  *Limitation L11.5 (ADR-139, api v1.49):* the `POST /api/compare` body takes `stages`, `both`
  (default) or `second`, and the answer echoes it. Under `both` a hybrid's first-stage cost (a
  fine-tuned run's `meta.json` `pretrained.cost`, or the teacher's `cost` in a student's dataset,
  read from the server's datasets folder) is added to every checkpoint's and the whole run's
  environment steps, demonstration frames and teacher queries, and its `selection_steps` to the
  selection steps; training time and units stay the run's own. `second` answers as before. Every
  group's `budget` has `first_stage` (`env_steps`, `demo_frames`, `teacher_queries`,
  `selection_steps`: median, Q1, Q3 over the seeds, 0 for a seed without one; `runs`: how many
  have one), null when no seed has a first stage.

WebSocket `/ws/live` (one independent session per connection):
- `hello` is sent first, on connect: `{type: "hello", version, api}` (`api` is the message-contract
  version, currently `"v1.32"`).
- client → server (each has a `type` field):
  - `load_scenario {track, policy, n_cars, seed}`: `policy` is `"keyboard"`, `"constant"`,
    `"neuron"`, `"random_networks"` (every car is driven by its own random [7,16,16,2] network;
    the seed also picks the networks, seed 0 when null) or, since api v1.12 (ADR-035),
    `"expert"` (the scripted expert of `env/experts.py`, bound to the session's world; it has no
    network, so no network messages, readout or `what_if`) or, since api v1.39 (limitation L5.3,
    ADR-112), `"racing_expert"` or `"racing_expert_full"` (the two racing experts, otherwise as
    `"expert"`, also with `start_shift`); `n_cars`
    1 to 100 (default 1); `seed` is an integer for a seeded random start or null for the track's
    fixed start. Loads paused at step 0. *Since api v1.43 (limitation L6.6, ADR-125):* `steering`,
    `"plain"` (default) or `"smooth"`, for the keyboard driver: smooth moves the wheel toward the
    held key by 0.1 a step (3 a second) and back to centre on release, the browser still sending
    only −1, 0 or +1; the `scenario` message says which is loaded (`"plain"` for every other
    driver), and a keyboard recording made smooth names it in its teacher params
    (`{"steering": "smooth", "rate": 0.1}`, plain ones keep `{}`), so the two are never merged.
    Since api v1.14 (task 5.9, ADR-042) also `"checkpoint"` with `checkpoint {run, unit}` (null for
    every other driver): the saved network replays its Driving Exam drive on `track`. The cars are
    placed at the exam's starts in the exam's order (car k = exam start k, 10 cars; `n_cars` and
    `seed` are ignored), all driven by that one network as one batch (`MLPPolicy`), with the
    exam's 2 target laps, so the session's step loop reproduces the exam drive exactly: every car
    ends with the card's status and progress to the last digit (tested). It sends `network` and
    traces, explanations, `what_if`, trail and `inspect_step` like the random-networks driver. An
    unknown run or unit, a network that is not 7 → 2, or a run without checkpoints (the expert
    baseline) is refused with `error`, and the loaded scenario stays.
    Since api v1.30 (task 9B.4a, ADR-080) a NEAT checkpoint (a DAG file) replays too, driven by
    `DagPolicy` as the exam drove it (every car ends with the card's status and progress to the
    last digit, tested), but sends no `network` message, no trace and no explanation (`what_if`
    is refused like the expert's): the scenario's `network_kind` is `"dag"`. *Since api v1.31
    (task 9B.5, ADR-081)* it sends `dag_network` instead, and its frames and `moment` answers
    carry `selected.dag_trace` and `selected.dag_explain` (see below); `what_if` is still
    refused, with a message that names NEAT.
    Since api v1.18 (task 6.5, ADR-048) also an optional `start_shift {lateral_m, heading_rad}`
    (±5 m, ±π/2; positive = left) for `"checkpoint"` and `"expert"`: every exam start is moved
    sideways by `lateral_m` and turned by `heading_rad`, at rest (`experiment/exam.py:
    shifted_starts`, the function Study S5b drives, so a shifted replay ends car for car as the
    study's drive). With `"expert"` the expert then drives those 10 starts (`n_cars`, `seed`
    ignored). A shift with any other driver is refused with `error`; the scenario stays.
    *Since api v1.50 (limitation L12.8, ADR-144)* also an optional `conditions {grip, drag,
    brakes, noise_m, noise_seed, noise_repeat}`: the car's grip limit, drag and full-brake
    deceleration times a factor (0.1 to 3, default 1; `env/disturb.py: changed_car`), and sensor
    noise σ in metres (0 to 20, default 0): every ray reading r becomes clip(r + (σ/50) z, 0, 1)
    with z drawn from `noise_rng(noise_seed, σ, noise_repeat)`, Study S12's stream (seed default
    122, S12's). A changed car works with every driver but `"population"`; noise only with
    `"neuron"`, `"random_networks"` and `"checkpoint"`; others answer `error` and the scenario
    stays. Conditions that change nothing are echoed as null. With noise every frame's and
    `moment`'s `rays` and `observation`, the trace, the explanations, `what_if` and the critic
    are what the driver was shown; Reset draws the same errors again. Under S12's conditions a
    replayed checkpoint ends every car exactly as S12's stored drive. `record_start` and
    `save_drive` are refused under changed conditions. The scenario echoes `conditions`.
    *Since api v1.52 (limitation LV.10, ADR-155)* also `top_speed` and `engine` (0.1 to 3,
    default 1): the top speed v_max and the full-throttle acceleration a_acc times a factor. The
    scenario's `v_max` is the changed one, and the speed input stays v / `v_max`.
    Since api v1.22 (task 7.6, ADR-057) also `"population"` with `population {run, unit, start,
    ghost_unit}` (null for every other driver, which refuses it): generation `unit` (≥ 1) of a GA
    run races, one car per network (car i = row i of `extra/generations/unit_<unit>.npz`, as one
    `PopulationPolicy`), every car at evaluation start `start` (0-based, the run's fitness layout:
    offsets in the outer loop) of the run's fitness track (it replaces `track`), with the run's
    target laps; `n_cars` and `seed` are ignored. With `ghost_unit` (≥ 1, earlier than `unit`) that
    generation's champion (its `population.jsonl` line's `champion` row) drives as one more car,
    the last. Cars never interact and every per-car calculation uses only that car's numbers, so
    each car drives exactly the drive the GA scored for that network at that start: its end
    status, progress, finish time and per-start fitness equal `evaluate_genomes`' to the last digit
    (tested). It sends `network`, traces, explanations, `what_if`, trail and `inspect_step` like the
    random-networks driver. Refused with `error` (the scenario stays): an unknown run, a run that
    is not a GA run, one without saved generations (trained before task 7.6), an unsaved
    generation, a start outside 0 … S−1, a ghost not earlier than `unit`, more than 200 networks.
    *Since api v1.38 (limitation L5.1d, ADR-110):* a run trained on K roads (`fitness.tracks`)
    races start k on road k mod K, at its fraction of that road's length and against that road's
    time limit, exactly as `drive_population` scored it (tested on every start of a small run and
    all 10 starts of an S13 run). The run's roads are read by `RunLibrary.road` from the folder
    training read them from (the repository's `tracks/`), never from the live track list; a name
    with anything but letters, digits, `_`, `-` and `/` between parts, a missing file or a road
    whose split is not `train` is refused with `error`.
    *Since api v1.44 (limitation L7.7, ADR-127):* `population.track` (optional, null by default)
    races the generation on another road: a name from the server's track list, of any split
    (held-out roads too, for watching only; an unknown name is refused with `error`, the scenario
    stays). Every car starts at the start's share of that road's length (s₀ = φ · L, or the saved
    fraction of a fresh start), with its sideways offset and turn, against that road's time limit,
    and `episode_end.fitness` is the run's formula on that road. Car i drives exactly as network i
    alone there (tested against `evaluate_genomes` on a training road the run never drove, against
    each network alone on a held-out road, and with fresh starts). The colours stay the training
    ranks; `save_drive` still refuses any road that is not a training road.
  - `record_start`, `record_stop {save, tag}` (since api v1.20, task 6.1b, ADR-051): keyboard
    demonstrations. `record_start` is accepted only with the keyboard driver, exactly one car, a
    training track and the session at step 0 (and a server with a datasets folder); otherwise it is
    answered with `error` and nothing is recorded. While recording, every physics step in which the
    car is running becomes a frame (the observation it saw, the clipped action it was given); each
    drive from step 0 is an episode, closed by the car's outcome, by `reset` (status `stopped`) or by
    `record_stop`. `load_scenario` is refused while recording. `record_stop` with `save` true writes
    the dataset `<time>-keyboard-<tag>` (§6.16) into the server's datasets folder and answers
    `dataset_saved` then `recording`; with `save` false it forgets the recording; saving with no
    frames is refused and the recording stays open; `tag` is 1 to 40 letters, digits, `_` or `-`
    (default `default`).
  - `save_drive {tag}` (api v1.41, limitation L1.8, ADR-115): saves what has been driven so far,
    from the session's memory of the drive, as `<time>-live-<tag>` (§6.16); answered with
    `dataset_saved`. For every driver except the keyboard, at any step after the first, playing or
    paused; the drive goes on untouched. Cars that share their driver (neuron, constant, experts,
    checkpoint) are all saved, one episode each; with `random_networks` and `population` only the
    selected car. Answered with `error`, writing nothing, for the keyboard, a track that is not a
    training track, a drive with no steps or whose beginning no longer fits in the memory, a run
    folder that can no longer be read and a server without a datasets folder.
  - `play`, `pause`, `step` (exactly one physics step, even while paused), `reset` (back to
    step 0 with the same scenario and seed; stays paused or playing as before),
    `set_speed {speed}` (0.1 to 8, default 1), `select_car {index}` (default 0),
    `key_state {steer, throttle}` (each −1..1; used by the keyboard policy, ignored otherwise).
  - `what_if {overrides}` (random-networks driver only, paused only; ADR-025, ADR-026):
    `overrides` maps an input index (0 to 6) to the value to try; the other inputs keep the
    selected car's exact current values (`{}` asks about the car exactly as it is). Answered with
    `explanation`; the simulation does not change. Refused with an `error` while playing, or for
    an index outside 0 to 6 or a non-finite value.
  - `inspect_step {step}` (paused only; ADR-027): look at the selected car at an earlier step.
    `step` must be one the session still remembers (the last `trail_seconds` of the drive, and
    before the current step). Answered with `moment`; the simulation does not move. Refused with
    an `error` while playing or for a step not remembered.
  - `set_param {name, value}` (neuron driver only): `name` is `w_left`, `w_right`, `bias`,
    `throttle` (numbers; weights and bias within ±30, throttle within ±1) or `activation` (`tanh`,
    `sigmoid`, `relu` or `linear`). Answered with a frame. The neuron is
    steer = f(w_left·d_left + w_right·d_right + bias) with d_left and d_right the far-left and
    far-right ray readings, at a fixed throttle; it starts with all zeros and throttle 0.15. Its
    settings belong to the session (ADR-020): they survive `reset` and every `load_scenario`
    (another track, more cars, a seed, or a detour through another driver); a new connection
    starts from zeros again, and the browser sends back its last-seen settings after a reconnect.
- server → client:
  - `scenario {track, policy, n_cars, seed, dt, time_limit, target_laps, v_max, wheelbase,
    car_half_width, ray_angles, ray_range, trail_seconds}`: no geometry (use
    `GET tracks/{name}`). `trail_seconds` is how much of this drive the session can remember:
    since api v1.40 (limitation L5.6, ADR-114) its whole time limit, or the last part that fits in
    100 MB (100 cars on Monza: 275.3 of 363 s); until then always 60.
    Since api v1.14 also `checkpoint` (the replayed `{run, unit}`, else null), since api v1.18
    `start_shift` (the shift of the exam starts, else null), since api v1.22 `population` (the raced
    GA generation, else null): `{run, unit, last_unit, start, n_starts, start_s0_m, start_lateral_m,
    size, fitness, ranks, finished, crashed, elite, champion, ghost_unit, ghost_car, ghost_fitness}`,
    per row its generation fitness F (6 significant digits), its place in the GA's ranking (0 =
    best, equal F keeps the lower row first: `learn/evolution/ga.py: ranking`), how many starts it
    finished and crashed on; the elite rows, the champion row; the ghost's generation, car index
    (`size`) and F, or null. Since api v1.30 also `network_kind`: `"layered"` for the random
    networks, a layered checkpoint and a raced generation (their `network` messages follow),
    `"dag"` for a NEAT checkpoint (no `network` message; since api v1.31 a `dag_network` message
    and the DAG fields of `selected` instead, and the Network view draws the DAG), null for
    drivers without a network. Since api v1.33 (task 10.8, ADR-086) also `feedback
    {progress_scale, crash_penalty, gamma, from_run, critic_unit}`: the step reward and discount the
    drive is shown with, a replayed RL run's own (`from_run` true) or reward v1 with γ 0.99, and the
    unit whose critic gives the values (checkpoint u's own unit, 1 for checkpoint 0; null without one).
    Since api v1.38 (limitation L5.1d, ADR-110) also `geometry`: the track's outline (as
    `GET tracks/{name}` gives it) when the server's track list does not offer the scenario's track
    (a raced generation on one of its training roads), else null; and `population.start_roads`,
    the road of every start of a run on several roads (null for one road). Since api v1.44
    (limitation L7.7, ADR-127) also `population.trained_road`, the road the raced start was trained
    on (its file name); the scenario's `track` differs from it when the race was moved.
  - `frame {step, time, playing, speed, cars, selected}`: `cars` holds one array per quantity, one
    entry per car: `x`, `y`, `psi`, `v`, `alive`, `progress`, `status` (0 running, 1 crashed,
    2 finished, 3 stalled, 4 timeout), `action` (a [steer, throttle] pair per car; the last action
    applied, [0, 0] before the first step). `selected` is `{index, rays, observation}` for the
    selected car (rays in metres, five numbers; observation is the 7-number vector; `neuron` is the
    neuron driver's readout, see below, or null; `trace` is the network trace, see below, or
    null; `trail` is the decision trail, see below) or null.
    Numbers are rounded: positions, speed and progress to 3 decimals, angles and the observation
    to 4.
  - `selected.neuron {inputs, input_rays, weights, bias, contributions, z, output, activation,
    throttle}`: `inputs` are the two ray readings (0 to 1) the neuron reads, `input_rays` which of
    the five rays they are (0 and 4), `contributions` the weight times input for each, `z` the
    weighted sum (their total plus the bias) and `output` the activation of `z`, all computed by
    Python.
  - `network {car, layer_sizes, activations, weights, biases}` (random-networks driver only,
    ADR-024): the weights of one car's network. `weights[l]` is the matrix W_l as n_out rows of
    n_in numbers, `biases[l]` the vector b_l, `activations[l]` the activation name of layer `l`;
    rounded to 4 decimals. Sent right after `scenario` and again after every `select_car`, because
    the weights do not change while driving; `frame` messages do not repeat them.
  - `selected.trace {activations, weighted_sums}` (random-networks driver only): every value of
    the selected car's forward pass on its *current* observation. `activations[0]` is the
    observation, `activations[l]` is a_l (the last one is the action), `weighted_sums[l - 1]` is
    z_l; rounded to 4 decimals. The Network view draws it on top of the weights from `network`.
  - `selected.explain {receipts, sensitivity}` (random-networks driver only, ADR-025): for the
    selected car's current observation, `receipts[m]` = `{output, inputs, contributions, bias, z,
    value}` (output m's contributions from the last hidden layer, which add up with the bias to z)
    and `sensitivity[m][k]` = the slope of output m with respect to input k (backprop since task 3.6).
    Computed by `explain/` (task 2.9); rounded to 4 decimals.
    *Since api v1.26 (step F1, ADR-068):* also `contributions[l][j][i]` = W_l[j, i] · a_l[i], what
    connection i → j of weight layer l carries now, for every layer (`layer_contributions`; for
    [7, 16, 16, 2] three matrices of 16 × 7, 16 × 16 and 2 × 16, 400 numbers); row j plus b_l[j] is
    z_l[j], and the last layer's rows are the receipts' `contributions`. In every frame with an
    explanation, and in `moment` and `explanation`, which use the same function.
  - `dag_network {car, n_inputs, n_outputs, node_ids, depths, biases, activations, sources,
    targets, weights}` (api v1.31, task 9B.5, ADR-081; a NEAT checkpoint only, sent where `network`
    is sent for a layered one: after `scenario` and every `select_car`): the selected car's DAG
    network. `node_ids` lists the inputs 0 … n_in − 1, then the computing nodes in evaluation
    order; `depths[k]` is the depth of `node_ids[k]` (`DagNetwork.depths`); `biases[k]` and
    `activations[k]` belong to computing node `node_ids[n_in + k]`; wire e runs from `sources[e]`
    to `targets[e]` with weight `weights[e]`. Rounded to 4 decimals.
  - `selected.dag_trace {node_ids, values, weighted_sums}` and `selected.dag_explain {receipts,
    sensitivity, contributions}` (api v1.31; null for every other driver, whose layered `trace`
    and `explain` are null for a DAG): every node's value a and every computing node's z for the
    selected car's observation now (`dag_forward`); per output `{output, node, sources, inputs,
    contributions, bias, z, value}` (the wires into it: w × a, adding up with the bias to z); the
    exact sensitivity table (`dag_sensitivity`: a backward pass in reverse evaluation order, every
    path from an input to the output counted); `contributions[e]` = w_e · a of wire e's source,
    in `dag_network`'s wire order. Computed by `explain/dag.py`; rounded to 4 decimals. The same
    two fields are in `moment` answers (`dag_trace`, `dag_explain`), computed by the same functions.
  - `selected.trail {replace, steps, x, y, action}` (every driver, ADR-027): the selected car's
    decision trail. Entry i: at step `steps[i]` the car was at (`x[i]`, `y[i]`) and chose
    `action[i]` from there; only steps at which it was still running are listed. `replace` true
    (after a load, a reset or `select_car`) carries every remembered point; otherwise only the
    steps since the previous frame, to be added. The session remembers every car's pose,
    speed, progress, status, observation (full precision), action and reward at each step, for R =
    min(L, M // b) steps (`live.py: remembered_steps`, ADR-114): L the most steps the time limit
    allows, M = 100,000,000 bytes, b = 121 n + 8 bytes for a step of n cars (129 n + 8 with a
    critic). Every replay of 10 cars fits whole, Spa's 872 s (31.9 MB) included; beyond R the oldest
    step is overwritten.
    *Since api v1.33 (task 10.8, ADR-086)* also `reward` (the step reward `action[i]` earned, every
    driver; a crash's penalty falls on the last point) and `value` (the critic's V(s) there, null
    without a critic), 4 decimals.
  - `selected.returns {steps, returns, advantage, tail, provisional_from}` (api v1.33, ADR-086;
    every driver, null while playing because each step changes every earlier return): the real
    return G from each remembered step on and the advantage G − V (null without a critic). `tail`:
    `"ended"` (crash, finish or stall: nothing follows), `"bootstrapped"` (still driving or timed
    out: the critic's V for where the car is now stands in for the rest) or `"cut"` (the same without
    a critic: 0 stands in). `provisional_from` is the first of the last 1 / (1 − γ) steps, whose
    return rests mostly on that guess; null for an ended drive. `experiment/rl_view.py: return_view`,
    through the learner's own `returns_to_go`.
  - `moment {car, step, time, x, y, psi, v, progress, status, rays, observation, action, trace,
    explain}`: the answer to `inspect_step`: the selected car at that step (`progress` and
    `status` as in `frame.cars`, ADR-028; the HUD shows them while looking back), with its
    network's trace and
    explanation recomputed from the stored observation by the same functions a frame uses, so
    they equal what the frame at that step showed (null for drivers without a network).
  - `explanation {car, step, observation, trace, explain, base_outputs, predicted_outputs,
    ghost}`: the answer to `what_if`: the car's network on the tried observation (trace and
    explanation), its real outputs now, and the straight-line prediction base + Σ_k
    sensitivity[m][k] · (tried_k − real_k) from the real observation's sensitivity. `ghost`
    `{seconds, real_action, what_if_action, real, what_if, real_end, what_if_end}` (ADR-026): the
    car physics run for 2 s from the car's pose, once holding the real action and once the
    what-if action; `real` and `what_if` are [x, y] points (one per physics step), the `_end`
    entries [x, y, heading]. The Environment view draws the paths and a see-through ghost car.
  - `recording {on, episodes, frames}` (api v1.20): the keyboard recording's state: the drives with
    at least one frame so far and the frames recorded. Sent after `record_start`, with every frame
    while recording, after a `reset` and, with `on` false, after `record_stop`.
  - `dataset_saved {dataset_id, frames, episodes}` (api v1.20): the answer to a saving
    `record_stop` and, since api v1.41, to `save_drive`; the dataset is listed by `GET datasets`.
  - `episode_end {step, time, status, progress, laps}`: sent once when every car has stopped; the
    session then pauses. `status` holds a name per car (`crashed`, `finished`, `stalled`,
    `timeout`). Since api v1.22 also `fitness`: for the population driver every car's fitness on
    the raced start, f = p + c (1 − t/T) (since task 7.9 with the run's own `fitness.formula`),
    computed by the GA's own `start_fitness` from the step at which the car stopped (6 decimals),
    exactly the GA's per-start fitness; null for other drivers.
  - `error {message}`: a bad message or a command that cannot be run; the connection stays open.
- The world advances in fixed physics steps of 1/30 s. `set_speed` changes how many steps run per
  second of real time (speed 2 = 60 steps per second), never the step size. While playing, one
  frame is sent per max(1, speed) steps, so at most 30 frames per second on average (at speed 2
  each frame covers two steps; at speed 0.5 there are 15 frames per second); `step` and `reset`
  always answer with a frame.
- In development the browser reaches both REST and WebSocket through the Vite dev server, which
  forwards `/api` and `/ws` to the Python server on port 8000 (ADR-015).
  The browser tests build the app and serve it on port 5174, beside a Python server on 8001
  (ADR-116).

WebSocket `/ws/runs`: `metrics`, `checkpoint`, `exam_done`, `run_status` events.
*As built (task 5.8, ADR-041, api v1.13), `server/runs_watch.py`:*
- On connect: `hello` (as on `/ws/live`), then a `run_status` for every running run and every run
  this server launched, or (api v1.42) one of the last 20 launches of the servers before it.
- client → server: `watch {run_id}` (null: none) follows one run. Answer: its history, `metrics`
  with `replace: true` (every line so far), `checkpoint`, one `exam_done` per card; then that run's
  new events. Unknown run or command → `error {message}`.
- server → client: `run_status {run_id, method, tag, status, stop_reason, units_done,
  budget_units, stop_requested, launched, exit_code, alive, sweep}` to every connection when a run appears or
  any field changes (so about every 0.5 s while it trains); `exit_code` is the launched process's
  once it has ended. `alive` (api v1.42): whether the process of a run marked "running" still
  exists (false: it was killed; null: unknown, or the run has ended); `sweep`: its sweep id. For the watched run only:
  `metrics {run_id, replace, records}` (records = metrics lines as stored; `replace` true = the
  whole history again, also when a resumed run was cut back, and its exam rows then follow again),
  `checkpoint {run_id, units}` (all units), `exam_done {run_id, unit, training, heldout}` (each
  `{completion_rate, crash_rate, progress_frac_median}` from the card).
- Every message goes into a per-connection queue on the event loop and one writer sends it, so a
  history is never overtaken by later news. The watcher polls only while a browser is connected; it
  re-reads `meta.json` only when its time or size changes, and reads a half-written file again on
  the next poll. It looks at the folders in pieces of one folder each and lets the event loop send
  live frames in between, every millisecond (limitation LV.4, ADR-154).

All message shapes are Pydantic models in `server/schemas.py`. TypeScript types are generated from
them (`npm run gen:types`), so the two sides cannot drift apart.

## 8. Web app

### 8.0 Navigation and layout (ADR-017, built in task 0.4b)
- **Page layout (default):** one full page per view (Environment, Network, Experiment), each with its
  own address (`#/environment`, `#/network`, `#/experiment`), switched with tabs in the top bar.
- **Companion drawer:** every page has a collapsible side drawer showing a compact version of a
  linked view (for example a mini network beside the track), so cause and effect stay visible.
  The compact network (task 2.8) is a summary built for a narrow column, not a shrunken diagram:
  input bars, one strip of coloured cells per hidden layer, output bars with words, all clickable.
  On the Environment page the drawer has two tabs (task E3): that network, and the **standings**,
  every car in race order (by progress) with its body colour, status and, in a GA race, its F; a
  row click selects the car. The tab is `drawerTab` in the layout store, remembered per browser.
- **Environment page (task E3):** the scenario (track, driver, cars, start, the selected car, a
  race's generation, start and ghost) under the stage, shown before the start and at the end, gone
  while driving, and folded behind one line (`scenario-toggle`) while paused (`drivePhase.ts:
  scenarioFields`, limitation LV.7, ADR-149; in the view header before); on the stage, floating dark bars for
  play, step, reset and speed (top left, with the record bar under it for the keyboard driver;
  since step R2 Step and Reset are icons and the speed is a row of buttons 0.5× to 8×,
  `speed-<factor>` in the group `select-speed`) and for the camera (top right: switches for the
  selected car's rays and trail, `toggle-rays` and `toggle-trail`, `showRays` and `showTrail`
  in the layout store, on at first and remembered per browser since limitation LV.2; Follow
  car, Whole track and zoom; a minimap of the circuit while not showing the whole track); along the
  bottom, the status banner, the legends (the rays' and, while the trail is coloured by an output,
  the trail's, `trail-legend`) and the telemetry strip (`Telemetry.tsx`, the former HUD with the
  same test ids; the speed in km/h with mph under it, step R2, while `data-value` stays m/s; while driving one slim line with the
  car, status, speed, steer, throttle and lap, the legends folded behind their chip beside it, and
  neither Save drive nor, unless a recording runs, the record bar, limitation LV.8, ADR-150); under
  the stage, only while the drive is paused or has ended (`drivePhase.ts`, limitation LV.6, ADR-149;
  while driving the stage takes its place), the look-back strip, the selected car's steer and throttle over the remembered steps
  with the slider laid over them and, in its right column, the readout of the step shown and "Back
  to now" while looking back. Since task 10.8 (ADR-086) the strip has two more rows: the step reward
  (a crash is a full-height mark, its penalty being some 50 times a step's reward) and the return
  row, the critic's value V (`strip-value`) and the real return G (`strip-return`,
  dashed from `provisional_from` on) with the gap between them, the advantage, filled by its sign;
  the readout names all four numbers of the looked-at step (`trail-score`), and "Trail colour"
  (`trail-colour`: decision, reward, or value with a critic) picks what colours the trail on the
  track. Since limitation L5.6 (ADR-114) the strip covers the whole remembered drive: beyond 1,800
  steps each row draws only the steps where its value is largest or smallest in each of at most 900
  columns (`stageLayout.ts: stripSteps`), so a brake of one step stays visible, and
  `trail-forgotten` says when the beginning no longer fitted. The track shows 60 s of the trail
  (`trailLayout.ts: trackWindow`): the last 60 s, or the 60 s around the step looked at; its colours
  keep the whole drive's scale. The strip is 112 px tall, 80 px in windows up to 800 px high. Nothing is written under the strip (step R2: the help line went; a
  control's tooltip says what it does, the keyboard driver's telemetry names its keys). The camera
  glides between targets (`geometry.ts` `easeCamera`, 450 ms, ease-out; none with reduced
  motion, which the browser tests set, nor from one looked-at step to the next, limitation LV.5), looks ahead of a followed car (`lookAhead`), and keeps
  Whole track and the followed point in the area the panels leave free (`fitCamera` margins per
  side, `marginShift`; the bottom margin is the measured height of the bottom panels plus 24 px, at
  least 164 px, or 58 px while driving, and
  `clampMargins` lets the panels take at most half the stage's height and width, so a followed car
  stays on a small stage). A narrow view (under 600 px, a column of All) makes its stage at least
  420 px tall and scrolls instead (a container query on the view).
- **Layout switch:** Page (default), Split (any two views side by side, resizable) and All (the
  three panels). The choice is remembered per browser.
- **Small windows (step R1, ADR-066):** a view adapts to **its own** width (container queries:
  `env-view`, the stage's `stage`, the Network and Experiment views), so the same rules hold in
  Page, Split, All and the drawer; only the top bar and the drawer's place follow the window. The
  rules that change what is rendered are in `nav/narrow.ts` (tested): a window under 860 px wraps
  the top bar into two rows, puts the drawer under the view at full width and shows Split and All
  as one scrolling column of full-width views (`StackLayout` in `App.tsx`; the workspace is a size
  container, so the Environment takes one screen, `100cqh`); wider, Split and All panels have
  minimum sizes of 320 and 280 px. A Network view under 560 px shows the compact summary (its rows
  still select inputs and outputs everywhere) and a note instead of the diagram and "Lines show",
  because the diagram's labels would be drawn under about 7.5 px there (12.5 of its 860 units). An
  Environment view under 600 px folds the scenario fields behind the "Scenario" button naming the
  track and driver at the start and the end too. A stage under 600 px hides the minimap, stacks its top bars and folds its
  legends behind a "Legend" chip (they stay in the page); between 600 and 700 px the camera bar
  shows icons only, so the two top bars keep one row each (step M1); under 1120 px the telemetry
  drops its fitness group, and otherwise wraps rather than hiding a group (the step group's
  "Looking back: now is step n" wraps inside the group). In a drawer the stage fills the drawer's
  height, as in the prototype (step R2; R1 had made it 4 : 3).
  Experiment panels go full width under 860 px of view, the generation bar stops being sticky,
  long buttons wrap and the stats go two by two under 700 px (one per row only under 280 px), and
  wide tables scroll sideways inside their panel. `e2e/small.spec.ts` checks every layout at 390,
  768 and 1440 px: no sideways scroll, no control outside its view, the track on screen.
- **View headers:** the view's title, its question from `nav/views.ts` (`ViewQuestion`, step M1:
  "What does the car do?", "Why did it do that?", "How did it come to do that?"; an Experiment
  header names its tool, such as Timeline, then the question), then the view's controls on the
  right. A view under 600 px drops the question.
- **Top bar (task S1):** dark in both themes; the brand mark, the view tabs (links, each with its
  view's question as a tooltip), the **breadcrumb** and, on the right, the layout switch, the theme
  switch and the connection badge. The breadcrumb (`components/Breadcrumb.tsx`) shows the shared
  selection in the concept's order: where the cars' behaviour comes from (Run › Generation › Start
  for a GA race, Run › Checkpoint › Track for a replay, Driver › Track otherwise), then Car › Neuron
  › Moment. It only reads the live scenario and frame, the selection store and the playback clock;
  each part is a button that opens the view where that part is chosen.
- **Hints (limitation LV.5, ADR-151):** a control names its hint with `data-tip`; one `HintLayer`
  (`components/ui/Hint.tsx`, drawn once by `App`) shows the hint of the control under the mouse above
  every panel, placed inside the window by `placeHint` (`hintPlace.ts`), so no panel cuts it.
  `e2e/hints.spec.ts` points at every one on every page at 1440 and 390 px.
- **Theme (task S1, ADR-063 D4):** a `theme` setting in the layout store, light, dark or follow the
  system (`auto`, the default), remembered per browser. The app always writes the resolved theme
  to `<html data-theme>`; the colour tokens (`styles/tokens.css`) are defined per theme, and the
  canvases read CSS variables on every draw, so everything follows. The track canvas reads its own
  world palette (`--w-*`, task E1, ADR-064): a day version under the light theme and a night
  version under the dark one, the asphalt dark in both.
- **The Environment canvas (task E1):** `views/environment/scene.ts` `drawScene(ctx, theme, scene)`
  draws in layers, bottom to top: the world in metres under one canvas transform built on the
  caller's (`drawWorld.ts`: grass, verge, sand, asphalt, rubber line, kerbs, white edge lines
  exactly on the edges the rays and the crash test use, centre dashes, arrows, chequered start),
  the distance boards in pixels, then the selected car's trail, sensor fan, rays and what-if paths
  in pixels, each cased in dark (`drawOverlays.ts`), the cars in metres under the same world
  transform, and last the labels in pixels: elite rings, status badges, the selection reticle and
  name tags (`drawCars.ts`, task E2). Each car is one sprite drawn in its own frame and placed by
  `cars.ts` `carTransform` (position, heading, the scenario's car size); below 4.2 px per metre it
  is a dart never shorter than 10 px. `cars.ts` also decides each car's body (the GA's rank band in
  a race, otherwise white alone, a livery each up to ten cars, grey in a crowd), whether the cars
  carry their numbers (2–10 liveried cars at ≥ 3.2 px/m, ADR-065), the drawing order,
  the badges from `frame.cars.status` and where ray labels go. Everything on the asphalt uses one
  set of colours in both themes (`--car-*`, `--ray-*`, `--track-*`, `--hud-bg`). The decoration
  (`trackArt.ts`) is worked out
  once per track from the geometry the server sends (curvature → kerbs and sand outside the edges,
  arrows, boards every 100 m) and is not data. The still world is kept as a picture per canvas
  while the camera does not move. Since step X4 the Datasets map draws this same world too (the
  pre-redesign plain road, `drawMap`, is gone).
- **What is shown and how it is drawn (task 13.1, ADR-156):** `views/environment/sceneData.ts`
  `sceneData` collects what to show (road, cars, selected car, rays, trail, what-if paths, the
  earlier step) from the stores in metres and radians, and `cameraSubject` says whom a following
  camera looks at. A `SceneRenderer` (`resize`, `draw(data, view)`) turns that into a picture with a
  camera of its own kind: `topDownRenderer.ts` (the 2D canvas) and `three/chaseRenderer.ts`. The
  mouse, zoom and glide of the top-down camera stay in `EnvironmentView.tsx`. A rule about what is
  shown belongs in `sceneData`, never in a renderer.
- **Chase camera (task 13.2, ADR-156):** the camera bar's third choice (`camera-chase`; not
  remembered, and not in the drawer). Only `three/chaseRenderer.ts` (and `rays.ts`,
  `carLayer.ts`, `carModel.ts`, `paths.ts`, `world.ts` and `light.ts` beside it, which it uses) imports `three`, and `EnvironmentView` loads it with a dynamic `import()` when Chase is chosen, so the top-down view
  never downloads it. It draws into a canvas of its own (`environment-chase`), which goes, with its
  graphics memory, when another camera is chosen. A map point (x, y) at height h is (x, h, −y) in 3D
  and a heading ψ is a turn by ψ about the upright axis (`three/coords.ts`). The road is the surface
  between the server's two edges, with a 0.5 m barrier outside each (`three/trackMesh.ts`); cars stand
  at the server's poses, in the top-down view's colours. The flat ground is painted in order (grass,
  road, lines) without depth, so its layers cannot flicker. If 3D cannot start, or its graphics are
  lost, the view returns to Follow car with a notice (`notice-3d`).
- **Smooth motion (task 13.3, ADR-156):** `three/motion.ts` (pure, no Three.js) is told of every frame
  when it arrives and gives, for any screen refresh, the cars' poses on the way to that frame and the
  heading the Chase camera stands behind. A blend starts from what is drawn when the frame arrives
  and lasts as long as its steps took to drive (steps × dt ÷ speed), so an early frame makes no jump
  and a late one makes the car wait; nothing is guessed ahead. When frames come in a bunch, the blend runs
  through each of their places in turn, so a car never cuts a corner (task 13.8). Paused, after a reset, in a new scenario
  or with another number of cars the frame is shown exactly and at once. The camera's gap to the
  car's heading halves every 0.15 driven seconds; it is fixed behind the car when the system asks for
  reduced motion. Blended poses go only to the renderer: the HUD and every other view show the frame.
- **Driver camera and rays (task 13.4, ADR-156):** the camera bar's fourth choice (`camera-driver`),
  drawn by the same renderer in the same canvas (`data-camera` says which). Since task 13.7 (chosen by
  the user) it stands where a real race car's onboard camera does: over the helmet, 0.8 m behind the car's centre
  and 1.45 m up, looking 16° down along the car's own heading, without Chase's swing. Before, it was level at the
  driver's eyes. The ends of the ±60° rays lie outside its picture on a normal screen. Both 3D cameras draw the selected car's rays (`three/rays.ts`) 0.3 m above
  the road, ending on the barrier, with their distances as labels over the picture; a ray that ends
  outside the picture has its label at that edge with an arrow. Colour, width, dashes and text come from
  `rayLooks.ts`, which the top-down drawing uses too. While driving, a line's length is blended like
  the cars' places; its label only ever says a number the server sent.
- **Looking back, clicking and races in 3D (task 13.5, ADR-156):** while an earlier step is looked at,
  the 3D camera and the rays are exactly where the server says the car was then, without blending or
  swing; a violet see-through car marks the place and every other car stays where it is now, as from
  above. `sceneData.ts: raySource` says whose rays are drawn, for both views. A click takes the first car
  that the line through the clicked pixel hits, and without a hit the car whose middle is nearest on
  screen within 24 px (`three/pick.ts`); the selected car means back to now. `three/carLayer.ts` draws
  the cars in the top-down view's colours, fading (`cars.ts: carAlpha`) and painting order, the race's ghost
  see-through with a dashed outline, and a 2.9 m ring on the road round every elite. Numbers, badges and
  tags lie on a 2D canvas over the picture (`three/carLabels.ts`), drawn by the same functions as from
  above; the selected car has its name tag only while looking back, because in front of the camera it
  would cover the road.
- **Trail and what-if paths in 3D (task 13.6, ADR-156):** `pathLooks.ts` says how the trail and the two
  held-action paths look, for the top-down drawing and the 3D one. `three/ribbons.ts` (pure) turns a path
  into flat strips on the road, 0.1 m wide per pixel of the top-down line (1/6 m until task 13.7), and
  cuts dashes; `three/paths.ts` paints them without depth in the top-down order: trail, rays, what-if
  paths, cars. The what-if car and its tag are in `carLayer.ts` and `carLabels.ts`. While driving,
  `motion.ts` also gives the step being drawn and `sceneData.ts: trailUntil` ends the trail there, so it
  never runs ahead of the blended car. A click while paused (`pick.ts: pickAny`) means a car the line hits;
  else another car's middle within 24 px; else the trail, first the tape under the pixel, then a point
  within 12 px; the selected car's middle wins only when it is nearer than that point. In 3D the legends
  fold behind their chip on a stage under 1,120 px, because the camera cannot move clear of them.
- **The look of the 3D cameras (task 13.7, ADR-156):** everything is built in code. `three/world.ts` draws the
  still track from `trackMesh.ts` and `scenery.ts` (both pure): the flat ground in the top-down view's own
  colours, painted without light; the barrier, which carries the kerbs' red and white exactly where `trackArt`
  has kerbs, because both lie just outside the edge; the distance boards; and trees from a fixed seed, at
  least 10 m clear of every piece of road. `three/light.ts` makes day or night from the page's theme:
  sun or moon from the upper left of the map (a point h m up throws its shadow 0.6·h right and 0.4·h
  down the map), sky, haze and a shadow map of 80 × 80 m around the car, moved in whole pixels. Shade
  on the ground is a layer under the trail; haze never tints cars, rays or paths. `three/carModel.ts` is
  the car. Its front wheels show the bend it really drives, not the steering asked for: from the server's last
  two poses, κ = Δψ / distance and the angle is atan(wheelbase · κ) (`motion.ts: drivenWheelAngle`; under 1 m/s,
  where grip never limits, the asked −steer · 0.5 rad), so they turn less at speed. `motion.ts` therefore
  listens to every frame in the top-down views too, and remembers the angles for looking back. The
  tyres roll by the metres driven over their radius; above 7 m/s on screen they wear a smeared picture, because a
  sharp one would seem to roll backwards at 60 pictures a second, and paused they are sharp. In the Driver camera
  only, `three/drivingHands.ts` shows the steering wheel in the driver's hands, inside the open cockpit, turned 3
  times as far. The slick
  tyres wear a picture painted in code (`three/tyrePicture.ts`). The tail lamps of a running car glow faintly and
  brighten while `isBraking`; headlights shine at night. Another car between the Chase camera and its car is drawn
  almost clear (`coords.ts: solidity`) and is no target for a click. Without a graphics card (`light.ts:
  drawnByProcessor`, which is how the browser tests run) shadows, grain, trees and the sky's shading are left out. A
  change of theme redraws both pictures also while paused.
- The selection store (§8.1) and the live connection belong to the app, not to a page, so they
  survive page changes; the linking rules in §8.2 apply in every layout.
- **Guided tour (task 12.4, ADR-095):** the top bar's **Tour** button (`tour-open`) opens a card
  (`tour/TourCard.tsx`, `tour-card`) that floats over the workspace at the bottom right (docked
  along the bottom under 860 px) and never blocks the app. It walks 12 stops from one neuron to
  PPO (`tour/stops.ts`: chapter, title, text, "Look at", "Try", setup, the control to ring), with
  Back, Next, a stop list, Set up again, fold and close; only the stop number is remembered
  (`neurodrive.tour.v1`). Arriving at a stop (`tour/tour.ts`) sets the layout, the Experiment tool
  (`experimentTab` in the layout store, not saved) and the view, picks the stop's run
  (`tour/pickRun.ts`: the study's run by tag, else the newest completed one of the method not
  made by a browser test, else any, else the command that trains one) into the selection's
  `runId`, loads and plays its driver (the neuron with Study S1's settings, random networks, the
  expert, a replay of the run's newest checkpoint or a race of its newest generation), and once
  the server has answered selects the output and trail colour the stop names (a trail colour also
  switches the trail on, limitation LV.2). A ring
  (`TourSpotlight.tsx`, `tour-spot`, `data-target`) goes round the first visible element with the
  stop's test id (or its narrow-view fallback), is scrolled into view once, and steps aside at the
  first click or changed control outside the card ("Show me where" brings it back).

### 8.1 Selection store (single source of UI truth)
`mode` (live | replay), `runId`, `unit` (checkpoint), `carId`, `neuron` {layer, index},
`connection` {layer, from, to}, `step` (time index), `output` (steer | throttle), `whatIf` (input overrides),
`trailColour` (decision | reward | value, task 10.8; kept when another scenario loads).
Since task 12.4 the Timeline and the Toy lab keep their run in `runId` (each uses it only when it
names one of its own runs, a driving run or a toy run), so the guided tour can open them on a run.

*As built (task 2.11, `web/src/state/playback.ts`):* the time index lives in the playback
store as `viewStep` (null = now). `view(step)` (paused only) sends `inspect_step` and clears the
what-if overrides; any frame at another step, another car, Play or a new scenario sets it back to
null. The live store keeps the trail from the frames (`updateTrail`) and the latest `moment`.
Since limitation LV.5 `shownStep` is the step this look-back last got an answer for: it stays on
screen until the next answer, so the views do not turn back to the present between two steps.

*As built (task 2.8, `web/src/state/selection.ts`):* `selectCar(i)` is the only way to change the
car: it stores `carId` and sends `select_car` (the track click, the car picker and the Network
view's ‹ › stepper all call it). The store follows the server: each frame's `selected.index` is
copied into `carId` (the server resets it to 0 on every scenario load), and a new `scenario` clears
`neuron`, `connection` and `output`. `toggleNeuron` and `toggleConnection` select or clear; a
neuron and a connection replace each other, and an output neuron also sets `output`. Rays to
emphasise come from `raysFor(selection, frame.selected)`: input k < 5 (or a weight leaving it) is
ray k; the neuron driver's selected neuron gives its two rays.

*As built (redesign step N2):* `peek` {layer, index} is a transient pointer, like a hover, set
with `setPeek` by the rows of the Network view's inspector rail (a receipt row peeks at its hidden
neuron, a sensitivity row at its input) and read by the diagram, which emphasises it (hover first,
then peek, then the selection; the read-out line ignores it). It is cleared by `reset`, by a new
scenario and when the rail's rows go away; nothing else reads it and it never reaches the server.

*What is on screen for the selected car (limitation LV.1, ADR-152):* three rules decide it, each
applied by the views from the stores. (1) A look-back replaces the present only through
`activeMoment` (`state/playback.ts`). (2) A what-if answer is shown only through `activeWhatIf`
(`views/network/inspect.ts`): at least one input is changed, and the answer is about the car and
the step on screen. That comparison is `answersNow` in the live store, which also drops an outdated
answer when a frame arrives; the what-if panel uses `activeWhatIf`, the ghost car `activeGhost`,
which takes its ghost from it. (3) The trail and the network weights are drawn only when they are
the selected car's (for the weights `isNetworkOf`, also in `inspect.ts`). The world selector of task
S2 (`state/world.ts`), written to hold all three, was never used by the app and is removed.
*Since limitation LV.3 (ADR-153)* `decisionShown` (`inspect.ts`) combines (1) and (2) for the Network
view: the diagrams and the compact summaries draw the what-if answer while one applies, with marks at
the real car's values; the inspector rail always explains the real car.

### 8.2 Linking behaviour

| User action | Environment view | Network view | Experiment view |
|---|---|---|---|
| Click a car | Highlight it, show its rays | Show its network with live activations | Mark its run/checkpoint |
| Click an input neuron or a weight leaving it (2.8) | Emphasise that ray (the others fade) | Outline it; readout shows its live values | — |
| Click an output neuron | Colour rays by sensitivity; colour trail by that output | Contribution bars; highlight strongest paths to inputs | Show the output's response curve across checkpoints |
| Pause and drag a what-if slider | Ghost car shows the alternative action (built: 2 s of held action, ADR-026) | Recompute activations (server `what_if`, ADR-025) and draw them, with marks at the real values (ADR-153) | — |
| Click a point on the trail | Jump to that step (built: show the car's pose and rays then, the simulation stays put, ADR-027) | Show the trace at that step (server `inspect_step`) | — |
| Select a run and scrub the timeline | Replay that checkpoint's exam drive | Weights at that checkpoint, changes highlighted | Cursor on all charts |

*As built (task 5.9, ADR-042):* the Experiment page's "Timeline" tab (`Timeline.tsx`) picks a driving
run (any run with checkpoints that is not a toy run) and an exam track; its history (metrics,
checkpoints, exam headlines) comes over `/ws/runs` `watch`, so a training run grows there too.
Moving the checkpoint slider (or clicking a ringed dot on the chart) sends `load_scenario` with the
`"checkpoint"` driver, so the replay *is* the live scenario: the selection store's planned
`mode`/`runId`/`unit` are the live store's `scenario.checkpoint`. The Environment view drives the 10
exam starts (the Driver menu shows the checkpoint; cars and random start are fixed); the Network
view shows a replay banner and, by default, colours every line by its change since the previous
checkpoint (`changeStroke` in `views/network/diff.ts`: blue up, orange down, strength |change|,
unchanged lines not drawn; since step N1 drawn faint, and the choice is "Lines show: Change"); the chart has a cursor; the card's 10 per-car results for the track are
listed, the selected car's row highlighted, and clicking a row selects that car.
*Since task 6.5 (ADR-048):* two inputs, sideways shift (m) and heading (°, sent in radians), are
sent with the replay as `start_shift`; with a shift the card is hidden (it describes the unshifted
starts), and "Watch the expert from these starts" loads the expert from the same shifted starts.
*Since task 7.6 (ADR-057), population mode:* for a GA run the Timeline also offers "Race generation
g" (g = the slider's unit, at least 1): `load_scenario` with the `"population"` driver, start 0 and
the previous generation's champion as the ghost. The Environment view then draws every car in its
rank band (`views/environment/population.ts`: q = r/(N − 1), band = min(4, ⌊5q⌋); the CSS tokens
`--rank-1` … `--rank-5`, the dataviz palette's blue ramp checked as an ordinal ramp on both
surfaces), rings the elites, fades stopped cars, outlines the selected car, and draws the ghost
see-through and dashed with a label; a legend explains the colours (clicks pass through it to the
cars). Its controls add a row for the generation (1 … `last_unit`), the start (1 … S) and the
ghost's generation (0 = none); cars, random start and track are fixed. The HUD (since task E3 the telemetry strip) shows the selected
car's role (row, rank, elite or child, champion, or the ghost), F with its finished and crashed
starts, and, after the race, f on this start. Clicking any car selects it and the Network view
shows its network, as for the random-networks driver.

*Since task 7.7 (ADR-058), evolution charts:* for a GA run the Timeline also shows an Evolution
panel (`views/experiment/Evolution.tsx`, pure helpers in `evolutionCharts.ts`) from `GET
runs/{id}/evolution`, fetched again whenever the run's metrics gain a line: the generation's best,
median, mean and worst fitness (`--series-1` … `--series-4`, labelled at the line ends, with a
legend; hover: every statistic, best so far and finishers), the fitness distribution as a heat map
(a column per generation, a cell per filled band of 0.05, shaded by the share of the generation in
5 steps: up to 5, 10, 20, 40 % and more, drawn with the rank ramp `--rank-5` … `--rank-1`; the two
fitness charts share their axis), the chosen generation's histogram (bars per band, the count on
each, the networks at exactly 0 named), the diversity line and a table of every generation. The
panel's generation follows the slider (at least 1); clicking any chart chooses another, and "Race
generation g" races it (the population driver of 7.6).

*Since the 7.7 follow-up (ADR-059), one start at a time:* the panel's start picker ("all starts
(mean F)" or "start k") fetches `?start=k` and the fitness lines, heat map and histogram name f on
that start; the race button races from it. Below, for runs with per-start results: the starts map
(rows = starts, columns = generations, shaded by the share that finished: none, up to 20, 40, 60,
80 % and more, with the rank ramp; hover: where the start is, finishers and mean f; a click
chooses that generation and start) and the chosen generation's outcome grid from `GET
runs/{id}/generations/{g}/starts` (rows = starts, columns = networks by rank of F, cells coloured
`--ok` finished, `--bad` crashed, `--warn` stalled, `--chart-mid` out of time, with a legend, the
drive in words on hover, a table, and each start's finishers at the right; a click races that
generation from that start and selects that car, the raced start is outlined). Runs without
per-start results say they need training again.

*Since task 7.8 (ADR-060), the Ancestry section:* under the charts, the line of descent of the
chosen generation's champion (or any row, from a picker) from `GET .../generations/{g}/ancestry`,
drawn over each generation's best fitness (dashed) as a path with one marker per generation,
shaped by origin (square random, ring elite copy, dot child, diamond crossed child, cross
unknown), a summary (elite copies, children, crossed, mutated genes along the line), hover in
words and a table; a click races that generation with that ancestor selected. In population mode
the Network view shows a banner with the selected car's origin and, for a child, the toggle
"Colour lines by mutation since the parent" (`GET .../rows/{r}/mutation`): mutated weights blue
(raised) or orange (lowered), thickness by |nudge| / D as in the checkpoint diff, genes from the
second parent thin dashed grey, weights inherited unchanged from the main parent not drawn;
mutated biases are counted in the legend. Generation 1, the ghost and elites have no toggle.
The random-networks driver has a line of its own (`random-banner`, `randomOriginText`, limitation
LV.2): the car and the seed its weights were drawn from, 0 when the scenario has none, as
`server/live.py` draws them.

*Since redesign step N1:* the diagram's connections are cubic Bézier curves
(`networkLayout.ts` `layoutDiagram`, `edgePath`); inputs show a value bar, outputs a signed bar
and words; column heads name the activation function and the gaps the weight and bias counts.
The two check boxes are replaced by one choice in the view header, **Lines show: Weights /
Mutation / Change** (`show-weights`, `show-mutation`, `show-change`), kept in one module-level
value in `NetworkView.tsx` (default Change; an unavailable choice draws the weights). In Change and
Mutation, unchanged weights are drawn faint and mutated biases get a dashed ring. Hovering shows a
floating card (`net-tip`) with only numbers Python sent; the read-out line keeps its sentences.
With an output selected, its four strongest contributors (largest |w·a| in Python's receipt,
`strongestInto`) stay lit (`data-path`). The lineage sentence names the parents' ranks
(`originText`).

*Since step F1 (ADR-068, api v1.26):* **Lines show: Weights / Flow / Mutation / Change**
(`show-flow`). Flow draws each line by what it carries now, Python's c = w · a from
`explain.contributions` (`data-carries`), against the largest |c| of its layer (`flowStroke`:
s = |c| / max, width 0.3 + 4.4·s^1.3 px, opacity 0.04 + 0.92·s^1.5; legend `network-flow-legend`);
it follows a look-back. With an output selected, the strongest *routes* back to the inputs stay
lit in every mode (`strongestRoutes`: the 4 largest |c| into the output, then the 2 largest into
each of those neurons, and so on; at most 28 lines for [7, 16, 16, 2]; only ranking happens in the
browser). The hover card shows "carries w × a" for every layer. Flow and the routes follow the
frames at most 15 times a second (`FLOW_INTERVAL_MS`, the newest value always shown); the
visible lines and the transparent hit curves are separate layers (`Edges`, `EdgeHits`), so only
the lines are redrawn, and in Flow the lines skip their opacity fade (`net-edges-live`).

*Since redesign step X2, the Timeline as a dashboard:* `Timeline.tsx` lays the tool out on a
12-column grid (`.dash`, container queries on the view: panels go full width under 860 px). On
top the run (picker, method and status chips, a settings line from `GET runs/{id}` via
`runSummary.ts` `configText`, track, start shift, "Watch the expert") with four headline numbers;
then a sticky bar with the cursor and its buttons. For a GA run the cursor is a **generation**
(slider `timeline-slider` over 1 … n, owned by the Timeline; a click on any chart or on the starts
map sets it too) and nothing is loaded by moving it: **Replay champion** replays the newest
checkpoint u ≤ g, **Race generation g** races it (as in 7.6). `Evolution.tsx` is the GA dashboard
(it fetches the all-starts view always and `?start=k` for "Fitness on"); its charts are one file
each (`FitnessChart`, `DistributionChart`, `Histogram`, `DiversityChart`, `StartsMap`,
`OutcomeGrid`) on `GenerationFrame.tsx` (shared margins, the generation axis with generation 1
added when it fits, the cursor as an accent column). The fitness chart adds the middle-half band
(Q1 to Q3 from the server) and a ring per checkpoint (all-starts view only); the heat map sits
under it with the same margins; outcome cells use `--ok-fill`, `--bad-fill`, `--warn-fill`,
`--idle-fill`, the racing start is outlined dashed and the selected car solid; the ancestry is
drawn in `--accent` over the dashed best. `ExamCard.tsx` shows the Driving Exam card of the newest
examined unit u ≤ g (or of the chosen checkpoint): training and held-out blocks, a row per track
(the chosen track marked), and under it the per-car rows of the chosen track (clicking one selects
the car while that checkpoint is replayed). With no card up to g it offers the first examined
generation. For every other method the cursor stays a checkpoint and every move replays it, as in
5.9; its panels are the metric's `LiveChart` and the exam card.

*Since redesign step X3, Compare runs and Training on the same grid:* the Experiment tools are the
shared `Segmented` with icons (Timeline, Compare runs, Training, Toy lab, Datasets; the Toy lab
still opens first). **Compare runs** (`CompareRuns.tsx`): a note across the top (comparing methods
on the Driving Exam comes with task 8.1), the run list (3 columns) beside the chart and its table
(9). The list holds only runs with a loss (`charts.ts` `hasLoss`: toy tasks, imitation, DAgger),
under one heading per method (`groupsByMethod`), each sweep one row whose seed rows open while one
is ticked; a search box matches run id, tag and sweep id (`matchesQuery`); a line says how many
runs were left out. One task per chart: ticking a group of another task (`taskOf`; imitation and
DAgger are one task) starts a new comparison, with a notice. The run list is kept for the session
(module-level) and fetched again when the tool opens. There is no grouping by study: `GET runs`
has no `study` field. `CompareChart` keeps its end labels inside the plot (`spreadLabels`) and
leaves them out under 420 px of chart width, where the legend names the groups. Since limitation
L4.7 the legend also names each group's optimiser and rate ("adam η 0.01", with the half-life and λ
when on), read from its first run's config (`GET /api/runs/{id}`, once per run and session,
`optimizerLabel`), and every curve is thinned for drawing to the first, lowest, highest and last
point of each pixel column (`thinIndices`), its paths built once per answer, not on every hover.
**Training**
(`TrainingRuns.tsx`): the launch form on `Field` / `Select` and the run cards (4 columns: chip,
progress bar p = min(1, units done / budget) that shimmers while the run trains, units, Stop)
beside the watched run (8: four stats, the `LiveChart`, the exam table). Until a run is picked
the newest one training is watched. `LiveChart` gains, for Training only, the axis not yet reached
shaded (`live-pending`) and a last-point marker that pulses while the run trains (`live-now`).

*Since redesign step X4, the Toy lab and Datasets on the same grid:* every Experiment tool is now
a dashboard. **Toy lab** (`ToyLab.tsx`): the run summary across the top (the run picker grouped
by task in course order, `charts.ts` `runsByTask`; task and status chips; the network and
optimiser in one line; epochs, final loss, checkpoints, network), the sticky checkpoint bar, the
loss curve (7 columns; the chosen checkpoint as the accent column, 8 px, at
x(u) = L + W·log₁₀(u + 1) / log₁₀(E + 1)) beside the prediction (5; data as ringed dots, the curve
2 px in `--series-1`, XOR and spirals on `--pos` / `--mid` / `--neg`), and the gradient glow (12)
in the Network view's look: `edgePath` curves, node radius min(7, max(2.5, 0.4·g)) for row spacing
g (`toyNodeRadius`), column headings in capitals. It stays its own diagram: a fifth "Lines show"
mode of `NetworkDiagram` (recommendation N18) was left out. **Datasets** (`DatasetView.tsx`): the
summary across the top (both pickers, A's and B's summary lines, frames, episodes, share nearly
straight, track), the label histograms (12), the observation histograms (12; the dense stretches
a 3 px rule in `--text`, the reach a 1 px rule in `--text-3`, both in A's and B's series colours
while comparing), then the map (7) beside the episodes (5, scrolling; endings as chips,
`datasetMap.ts` `episodeKind`). The map is the Environment's world (`drawWorld`, `drawBoards`) on
one canvas, redrawn only when the view, size, theme (`<html data-theme>`, watched) or track
changes, with the frames as dots on a second canvas above, redrawn on hover; the dots take the
on-track colours (`--track-neg` / `--track-mid` / `--track-pos` for steer and throttle, the first
two liveries for A and B) with a dark casing. Throttle stays on the diverging pair rather than a
ramp: its zero (coasting) means something. The "Colour by" switch is the shared `Segmented` in
the map's header.

*Since task 8.1 (ADR-069), Compare methods:* a sixth Experiment tool, between Timeline and Compare
runs. **Compare methods** (`Compare.tsx`): a note across the top (the exam is the only yardstick
across methods), the run list (3 columns: `RunList` with every method that takes the exam, toy
runs left out and counted; the newest baseline of each kind ticked on opening) beside the results
(9): the controls (the table's checkpoint, "Last checkpoint" or "Chosen on the training track";
the chart's exam number and budget currency), the **exam strip** (`ExamStrip.tsx`, DESIGN_SPEC
§8.5: one row per group sorted by median, a dot per seed from `seed_values`, the median as a thick
tick, Q1 to Q3 as a grey bar, the median training completion and the seed count at the right;
baselines in the neutral colour), the exam table (all five numbers, median over IQR in each cell,
the charted one shaded; learners first, then baselines), the exam chart (`MethodChart.tsx`:
step-hold median lines in step-hold IQR bands, x at t = log₁₀(1 + x) so 0 stays on the axis,
y the share from 0 to 1, each baseline a dashed line with its name, a marker at each curve's end,
one point for a `flat` group, a note per group without a proper curve, a hover read-out of each
group's held value) and the native panels (one `MethodChart` per panel, plain lines, log y for
losses, x in the method's own unit; titled with the method, the metric and the fitness formula;
never a shared axis; since task 10.7b an RL method's panel is "mean return per update", x in
updates, with the badge "Return ↑"). Every number comes from `POST /api/compare`; `compareMethods.ts` only maps
budgets to pixels (`budgetPosition`, `budgetTicks`), draws step paths (`stepPath`,
`stepBandPath`), finds the held point (`heldIndex`) and words the notes.

### 8.3 Output-neuron inspector (built up over phases)
1. Readout: the value plus its physical meaning ("−0.93 = hard left").
2. Contributions: c_i = W[j, i] · a_i for each incoming connection, sorted; total = Σ c_i + b_j.
3. Sensitivity: ∂output / ∂input_k for each sensor (finite differences in Phase 2, backprop since task 3.6).
4. History: response curve of the output against one input at several checkpoints.

*As built (task 2.10):* clicking an output neuron (or the drawer's output row) selects it; the
Network page then shows `OutputInspector` (value in words, the receipt's six largest rows plus
"the rest" and the bias, the sensitivity of the output to all seven inputs with a sentence for the
strongest) and, while paused, `WhatIfPanel` (a slider per input; each move sends `what_if`; a
table shows now / what-if / predicted).
*Since task 9B.5 (ADR-081):* a NEAT (DAG) checkpoint gets `DagDiagram` (one column per depth,
outputs in the last column, hidden columns ordered by the barycentre of their sources, skip wires
crossing columns; Lines show Weights, Flow or Change, where Change marks the neurons and wires
grown since the previous checkpoint dashed), `DagInspector` (the receipt rows name the source
node, an input or "Neuron 13"; the sensitivity counts every path; what-if since limitation L9.6) and, under 560 px or
in the drawer, `DagCompact`. The layout is presentation only (`dagLayout.ts`), from the depths
Python sends; the selection store's neuron is {layer: column, index: row} for a DAG. The Environment view colours the selected car's rays by
that output's sensitivity (blue positive, orange negative, thicker = stronger) with a legend.
What-if overrides and answers belong to one car at one step and are dropped when either changes.

## 9. Performance plan
- Targets: live view at 30 fps with 50 cars; one GA generation (50 cars × 60 s simulated) in ≤ 5 s
  of wall-clock time.
- Steps, in order, only when profiling shows a need: vectorise everything (default); windowed
  projection search; spatial grid for raycasts; process pool for independent seeds and runs;
  Numba for env hot loops only, via an ADR.

*As measured (task 7.0, `scripts/profile_generation.py`, 2026-11-11):* vectorising, the windowed
projection search (task 1.5) and the wall grid for the rays (task 1.12) are all in place. The
**worst case** (50 cars from seeded random starts on `train_loop_01`, all driving the whole
60 s: the timed pass computes the sensors and 50 different [7, 16, 16, 2] networks but steers
with recorded expert actions) takes **4.9–7.6 s on a performance core and 10.2–10.6 s on an
efficiency core** of the development machine (Intel i5-13420H, 4 + 4 cores, 12 threads; Python
3.12.10, NumPy 2.5.3; 22 runs, 3 under 5 s). So the **target is missed**, by about 1.3× on the
fast cores and 2× on the slow ones. Of the time, the ray sensors take 85–87 %, the world step
(physics, projection, termination) 10–12 % and the 50 networks 2–3 %. The cost grows with the
number of cars: about 65 µs per car-step at 10–50 cars and 85–88 µs at 100–500, of which the
sensors take 67 % at 10 cars and 96 % at 500. A typical early generation (random networks
that crash or stall) takes about 0.8 s; one random-search unit (50 networks × 10 starts =
500 cars, 92 s limit) about 7 s. The live view is far inside its budget (3.7 ms per step for
50 cars against 33 ms per frame). Numba cannot run on the development machine: Windows Smart
App Control blocks its compiled library (`_helperlib`). The options are listed in the task 7.0
Report and ADR-013; none is implemented yet.

*As built (task 7.0b, ADR-053, 2026-11-11):* the wall grid keeps one list per (10 m cell,
22.5-degree ray-direction bin), and each ray tests exactly its own list, all of a step's
(ray, wall) tests in one flat array; every reading is still bit-for-bit the full search's. The
same worst case now takes **1.71 s on a performance core (best 1.67 s) and 3.95 s on an
efficiency core (best 3.86 s)**: the **target is met** on both, at 0.34x and 0.79x the budget
(0.95 ms and 2.20 ms per step). The sensors take 1.19 s (69 %, from 5.88 s), the world step
0.43 s (25 %), the networks 0.08 s (5 %); the cost per car-step is 17-20 us from 50 to 500 cars
(it was 65-88 us). A typical early generation takes 0.49 s, one random-search unit (500 cars)
3.86 s. Each track's lists are built once per process: 1.3 s for the training loop, about 5 s
for Monza (unpinned), then kept (`edge_grid`). Next in line, if needed, is the world step
(projection onto the centreline), now a quarter of the time.

*As built (task 12.3, ADR-094, 2026-12-17):* both targets measured, the live one in a browser for
the first time. **Generation** (pinned, the same day before → after): worst case 2.15 → **1.24 s** on a
performance core, 4.11 → **3.15 s** on an efficiency core. Real generations of 500 cars (S8a's GA,
seed 20): generation 1, 10 and 45 took 1.96, 11.6 and 20.8 s and take 0.70, 5.2 and 9.5 s; the wall
lists of the six tracks in `tracks/` 12.1 → 3.0 s per process. The sensors are still the largest
part (66 %), then the world step (26 %). Every result is bit-identical. **Live view** (51 cars, 30 s
into a race, `web/scripts/live-fps.mjs`, medians of 4-6 runs; this laptop's timings drift by 2x):
30 frames per second arrive from the server, before and after. Screen updates per second and how
busy the browser's drawing thread is: Environment with the network in the drawer 41 at 84 % → 86 at
57 %; with the standings 39 at 85 % → 87 at 45 %; All layout 27 at 86 % (under 30 in 4 of 6 runs)
→ 112 at 58 % (never under 75). What made the difference: components listen only to the values they
show, the look-back strip (until limitation LV.6 hid it while driving) and the standings follow 5 times a second (`web/src/state/calm.ts`), and
the network's lines have a drawing of their own that is not repainted. The server's frames are not
perfectly even: about two waits per second last 62 ms instead of 31, because Windows' clock moves in
15.6 ms steps.

*As built (limitation L7.6, ADR-122, 2026-12-21):* a ray now searches two distance bands (walls it can
meet within 20 m first, the rest only if it met none), and a generation on several roads casts every
car's rays and steps every road's world in one batch instead of one per road. Pinned, median of 5,
before → after: a late ten-road generation of S13's GA (1.5 million car-steps) 19.83 → **12.45 s**, a
late one-road generation of S8a's GA 9.15 → **6.69 s**. Every result is bit-identical; S13's GA
seed 20 trained again matched its stored run in every number. `scripts/time_road_generation.py`
repeats the measurement on any GA run with saved generations.

*As built (limitation L12.13, ADR-145, 2026-12-28):* the live frames are now evenly spaced and the
network drawer costs no more than the standings. The server's ticker slept 20 ms in asyncio, whose
sleeps end only on Windows' 15.6 ms clock steps, and read `time.monotonic()`, which moves in the
same steps; now a thread per live session (`server/clock.py`) sleeps on a 1 ms timer until the
session's next frame is due (`LiveSession.next_frame_at`) and wakes the event loop once, and the
session is ticked with `perf_counter`. In the drawer, the network follows every second frame
(`drawerLive`, `state/calm.ts`) and its bars no longer glide: a 90 ms transition that never ended
had the browser recompute layout and paint at every screen update. Measured with
`web/scripts/live-fps.mjs --cases drawer` on S8a's GA seed 20 (51 cars), medians of 5, old → new:
one session 39 → **27 %** busy, waits over 45 ms 6.7 → **0.0 %**, gap p95 63 → 34 ms, 29.9 → 30.0
frames a second; two sessions 42 → **29 %**, 9.2 → **0.0 %**, 60 → 34 ms, 29.6 → 30.0. In a slower
state of the laptop, where the old code repeats task 12.3's 57 %, the new code was at 48 % with no
late frame. The All layout stays about 72 % busy, and there the browser itself delays some frames
(7.8 % of the waits over 45 ms, 12.4 % before). (Limitation LV.4 found the cause: the server, below.)

*As built (limitation LV.4, ADR-154, 2026-12-29):* the All layout reaches the target. Its missing frames
were never sent: while the Experiment view is open, the run watcher looked at all 2,038 run folders
twice a second in one go, about 90 ms each time, on the event loop that sends the frames. It now does
so in pieces and gives way every millisecond. Same race, All layout with the full network diagram, in a
visible Edge window, medians of 5, old and new server in turn: frames a second 26.1 → **30.1**, steps
without a frame of their own 3.7 → **0.0** a second, waits over 45 ms 6.2 → **0.0 %** (largest of the five
0.3 %), gap p95 111 → 37 ms, drawing thread 46 and 50 % busy. The development app kept the drawing thread
64 to 68 % busy and the built app 43 to 46 %, but both lost the same frames, visible or hidden.

*As built (task 13.8, 2026-12-30):* the 3D cameras reach the target on both of the development laptop's
graphics chips, with shadows on. `live-fps.mjs --cases chase,driver,all-chase`, 1920 × 1080, the development
app, no late frame in any case; pictures of the 3D world drawn a second (30 are asked for):

| | Chase | Driver | All layout with Chase |
|---|---|---|---|
| Race of 51 cars (S8a's GA seed 20), Intel UHD, day | 95 | 99 | 114 |
| The same race, NVIDIA RTX 3050, night (the screen's limit is 144) | 144 | 144 | 138 |
| 50 expert cars in a pack on `monza_cw`, 60 s driven, Intel UHD, night | 86 | **55** (median of 3) | 111 |

The first 3D picture is there 0.35 to 0.65 s after the button is pressed. Without `--graphics` the browser takes the
Intel chip. The Driver camera in a pack is the tightest case: 95 % of its pictures come within 36 ms, and
there the drawing thread is only 39 % busy, so the graphics chip sets the pace. Nothing was cut from the look, and
there is no lower quality level for slower graphics chips; without any, the plain version of task 13.7 is drawn.

## 10. Testing layers
See `EXPERIMENT_PROTOCOL.md` §1 for the component verification table.
- Unit tests for every maths function, against hand-computed values.
- Gradient checks for every differentiable component.
- Determinism tests for the environment, learners and runner.
- Contract tests: generated TS types match the schemas; run folders validate against the config models.
- Web: Vitest for selection/linking logic; one Playwright smoke test (three panels render,
  WebSocket connects, clicking a car switches the network view).

## 11. Repository hygiene and version control (ADR-014)

**What is committed:** source code, tests, docs, configs, track files, `.claude/commands/`,
`.claude/settings.json`, study reports and small figures (< 1 MB each).

**What is never committed:** `.env` and any `.env.*` except the placeholder files `.env.example`
and `.env.local.example`; keys and certificates
(`*.pem`, `*.key`, `*.p12`, `id_rsa*`); tokens or passwords in any form; `runs/` (run folders,
checkpoints, recordings, SQLite database); `data/` (recorded demonstrations); `node_modules/`,
build output and caches; `.claude/settings.local.json`; `task-notes/` (the saved task Briefs and
Reports, kept locally only, ADR-029); editor and OS files.

**Configuration and secrets:** NeuroDrive needs no secrets. If one is ever needed (for example a
token for an optional external service), it is read only from an environment variable prefixed
`ND_`, documented with a placeholder in `.env.example`, and never written into configs, code, docs,
logs, run folders or test fixtures. Config files hold only experiment settings. `.env.example` lists
only variables that code under `src/neurodrive` or a configuration file in `web/` reads; today
these are the two ports of the browser tests. `tests/test_env_example.py` enforces it (ADR-099,
ADR-116).

**Personal data:** no absolute paths containing user names, no e-mail addresses and no machine
names in committed files. `meta.json` records the git commit and library versions, not the user
or host.

**Safety net (layers):** `.gitignore` → pre-commit hooks (detect-secrets, private-key detection,
large-file check) → CI gitleaks scan of the whole history on every push (`.gitleaks.toml` lets through only the hashes detect-secrets writes into `.secrets.baseline`) → GitHub secret scanning and push protection
(enabled in the repository settings where available).

**Branches, commits and versions:**
- `main` always holds the last completed phase, with all tests and CI passing.
- Each phase is developed on `phase-<N>-<short-name>` (e.g. `phase-1-one-neuron`).
- One commit per verified task: `task X.Y: <summary>`. Docs-only changes: `docs: <summary>`.
- Completing a phase: all phase tasks ✅, full test suite green → merge into `main` (no
  fast-forward, so the phase stays visible in history) → annotated tag `phase-<N>` with a one-line
  summary → push `main`, the branch and the tag after the user confirms.
- Limitations are cleared one phase at a time on `limitations-phase-<N>` (ADR-098): one commit per
  task, `limitation L<N>.<n>: <summary>`; merged into `main` with a merge commit and tagged
  `limitations-phase-<N>` when every task has a verdict.
- Never force-push, never rewrite pushed history, never commit directly to `main` during a phase.
