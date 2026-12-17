# NeuroDrive — Instructions for Claude Code

NeuroDrive is a learn-by-building platform: a 2D racing simulator whose cars are driven by neural
networks, plus three linked views (Environment, Neural Network, Experiment) and a set of learning
algorithms implemented from first principles.

**Central question:** *How do different learning algorithms turn the same inputs and driving
environment into better decisions, and what can their successes and failures teach us about AI?*

Read `docs/PROJECT_CONCEPT.md` once per session if you have not seen it. It explains the *why*.

---

## 1. Who you are working with

The user is a final-year Computer Science (AIML) student learning neural networks from first
principles. **You write the code; the user learns from your explanations.** The explanation is
as much a deliverable as the code.

Explanation style (mandatory):
- Plain language, concrete and procedural: "first it does X, then Y, because Z".
- **Do not paste code blocks into explanations.** Refer to files and functions by name and
  describe what they do in words. Quote at most one short line when it is truly unavoidable.
- Mathematics: define every symbol in words, then give a small worked numerical example
  (2–3 inputs, round numbers) and show that the code produces the same number.
- Algorithms: give numbered plain-language pseudocode steps, not code.
- Define ML terms on first use (see `docs/GLOSSARY.md`; add new terms there).

## 2. Map of the docs

| File | Use it for |
|---|---|
| `docs/PROJECT_CONCEPT.md` | Vision, central question, the three views, the three feedback channels |
| `docs/ARCHITECTURE.md` | Stack, module layout, **contracts** (observation, action, network file, run folder, API) |
| `docs/ROADMAP.md` | Every phase and task, in order, with files, concept and verification |
| `docs/CHECKLIST.md` | Status of every task — the single source of truth for progress |
| `docs/LIMITATIONS_CHECKLIST.md` | Limitations the phases' Reports left open, as tasks `L<phase>.<n>`, cleared one phase at a time on branches `limitations-phase-<N>` |
| `docs/WORKFLOW.md` | The per-task loop and the Brief / Report / Experiment templates |
| `docs/EXPERIMENT_PROTOCOL.md` | The Driving Exam, fair-comparison rules, statistics, planned studies |
| `docs/DECISIONS.md` | Architecture Decision Records (ADRs). Add one before any new architectural choice |
| `docs/ARCHITECTURE.md` §11 | What may and may not be committed; branches, commits and versions |
| `docs/LEARNING_JOURNAL.md` | One entry per completed task: what was learned, what was observed |
| `task-notes/` | Every task's Brief and Report, saved as files (local only, git-ignored; ADR-029) |
| `docs/GLOSSARY.md` | Plain-language definitions |

## 3. Working rules (non-negotiable)

1. **One task at a time.** Tasks have IDs like `2.7` in `docs/ROADMAP.md`. Work only on the task
   the user names. **Never start the next task automatically.**
2. **Follow the task loop** in `docs/WORKFLOW.md`: Brief → Implement → Explain → Verify → Report →
   Stop. If the user asks for "brief only", stop after the Brief. Every Brief and Report is also
   saved to `task-notes/` (`docs/WORKFLOW.md` §2a); that folder is never committed.
3. **Stay in scope.** Touch only the files the task lists. If another file must change, say so in
   the Brief with the reason. No unrelated refactors, no silent rewrites of working code.
4. **Never claim something works without running its verification.** Show the command you ran and
   summarise the real output. If it fails, say so plainly.
5. **Checklist discipline.** In `docs/CHECKLIST.md`: mark ◐ when you start, ☑ when implemented,
   ✅ only after verification passed. Never mark ✅ on an unverified task.
6. **Decisions.** If a task needs an architectural choice not covered by `docs/ARCHITECTURE.md` or
   `docs/DECISIONS.md`, stop, present the options with trade-offs and a recommendation, and wait.
   After the user decides, record an ADR.
7. **Journal.** After each verified task, append an entry to `docs/LEARNING_JOURNAL.md`.
8. **Commit** after each verified task on the current phase branch: message
   `task X.Y: <short summary>`. Follow the git rules in §5. Push only as part of
   `/finish-phase`, or when the user asks.
9. **Questions beat progress.** If the user asks a question mid-task, answer it fully first.
10. **Escalate** (stop and report) when: verification fails after two fix attempts; the task turns
    out larger than described (propose a split); or a contract would need to change.

## 4. Architecture rules (non-negotiable)

- **Python is the single source of truth.** All simulation, physics, network maths, learning and
  explanation maths live in Python. The web app only *displays* data and *sends commands*. It
  never simulates or computes network outputs itself.
- **Layering** (arrows = "may import"):
  `core` ← `env` (uses only `core/rng`, except `env/policies.py`, which adapts `core/nn`
  networks into policies) ← `learn` ← `experiment` ← `server`; `explain` may import `core` and `env`.
  Full rules: `docs/ARCHITECTURE.md` §5. Nothing under `src/neurodrive` except `server/` imports
  FastAPI. Nothing imports `server/` except the CLI entry point.
- **From scratch:** no PyTorch, TensorFlow, JAX, scikit-learn or autograd libraries anywhere in
  `src/neurodrive`. **NumPy is allowed** for array arithmetic. `reference/` may use PyTorch *only*
  to cross-check our results, and is never imported by `src/`.
- **Randomness:** every random number comes from an explicit, seeded generator object passed in as
  an argument (see `src/neurodrive/core/rng.py`). Never use `np.random.<function>` globals or the
  `random` module.
- **Determinism:** same config + same seed + same code ⇒ identical results. Tests enforce this.
- **Contracts** in `docs/ARCHITECTURE.md` §6 (observation, action, track, network file, episode
  recording, learner, run folder, exam result) change only through an ADR plus a version bump.
- **Units:** metres, seconds, radians internally. Degrees only in the UI.
- **Batching:** the environment and population forward pass operate on arrays of N cars at once;
  a single car is just N = 1.
- Type hints on all public functions. Docstrings describe the maths in words with symbols defined.

## 5. Git, GitHub and secrets (non-negotiable)

The repository is public-safe at all times (ADR-014, `docs/ARCHITECTURE.md` §11).

- **Branches:** each phase is developed on `phase-<N>-<short-name>`. Never commit directly to `main`
  during a phase. At the start of a phase, create its branch from an up-to-date `main`.
- **Commits:** one commit per verified task. Before committing, run `git status`, check every file
  in the list, and stage files **by name**. Never use `git add -A` or `git add .`. Pre-commit hooks
  must pass; never bypass them with `--no-verify`.
- **Versions:** a completed phase is merged into `main` and tagged `phase-<N>` using `/finish-phase`.
  Ask the user before every push.
- **Never:** force-push, rewrite pushed history, delete tags, or commit `runs/`, `data/`,
  databases, recordings, `node_modules/` or build output.
- **Secrets:** NeuroDrive needs none. Never write a token, password, API key, private key or
  personal data (e-mail, absolute paths with user names) into code, configs, docs, tests, logs or
  run folders. Never read real `.env` files (`.env`, `.env.local`, `.env.production`, ...); the
  placeholder files `.env.example` and `.env.local.example` may be read and edited, and must
  never hold a real value. If a secret is ever needed, read it from an `ND_`-prefixed
  environment variable and add only a placeholder to `.env.example`, after an ADR.
- **If a secret is found in a commit:** stop, tell the user, do not push. A pushed secret must be
  revoked first; history cleaning comes second.
- GitHub sign-in is handled by the user's own git credentials. Never ask for, store or print a token.

## 6. Commands

These are created in Phase 0. If a task changes a command, update this section in that task.

**Prerequisites (once per machine):** `uv` (it fetches Python 3.12 by itself), Node.js with npm
(tested with Node 24), and, for the web smoke test, `cd web && npx playwright install chromium`.

| Purpose | Command |
|---|---|
| Install Python deps | `uv sync` |
| All Python tests (parallel, one worker per core, about 3 min; run once per task, `docs/WORKFLOW.md` §1a) | `uv run pytest` |
| Fast tests only (skips the ~100 `slow` ones, about 40 s; for the work loop) | `uv run pytest -m "not slow"` |
| One area, quiet (add `-m "not slow"` while iterating) | `uv run pytest tests/core -q` |
| Re-run only the tests that failed last time | `uv run pytest --lf` |
| One process, no workers (debugging, breakpoints) | `uv run pytest -n0 tests/core/test_rng.py` |
| Lint and format | `uv run ruff check . && uv run ruff format .` |
| Start backend (port 8000) | `uv run python -m neurodrive serve` (or `uv run nd serve`; add `--runs-dir <folder>` to show other runs, `--datasets-dir <folder>` for other demonstration datasets, `--tracks-dir tracks/generated` to offer Study S11's 40 generated roads instead of the usual tracks) |
| Start web app (port 5173) | `cd web && npm install && npm run dev` |
| Launch, watch and stop training runs from the app (runs `nd train` with a config from `configs/` as a separate process that keeps going if the server stops; at most 4 at once; each process's output in `runs/.launches/`; terminal runs show up too) | start both servers, then Experiment → **Training** (`http://127.0.0.1:5173/#/experiment`) |
| Take the guided tour (task 12.4: 12 stops from one neuron to PPO; each sets the views, layout, driver and run up by itself, rings the control to look at, says what to watch and one thing to try; a stop uses its study's run when `runs/` holds it, else the newest finished run of that method, else names the command that trains one; it replaces what is loaded; Close keeps the stop) | start both servers, then press **Tour** in the top bar |
| Replay a driving run's checkpoints in every view (a dashboard since step X2: run summary, a sticky bar, the run's chart beside its Driving Exam card; for a GA run the bar's slider and every chart choose a generation, and "Replay champion" or "Race generation g" load it; for other methods every slider move replays that checkpoint; the checkpoint drives the Driving Exam's 10 starts on a chosen track; the Network view colours what changed since the previous checkpoint; for a NEAT run (task 9B.5) the Network view draws the evolved network by depth (inputs left, outputs right, skip wires across columns, hidden neurons by their NEAT id), with Weights, Flow and Change (neurons and wires grown since the previous checkpoint dashed) and an inspector whose sensitivity counts every path; for a GA run also the evolution charts, task 7.7: best, median, mean and worst fitness, the fitness distribution as a heat map with one generation's histogram, and the diversity, per generation; since the 7.7 follow-up for one start at a time (the start picker), which starts each generation finishes, and the chosen generation's outcome grid, whose cells race that start with that car selected; GA runs trained before it show the mean over the starts only; since task 7.8 the Ancestry section: the line of descent of a generation's champion, or any row, back to generation 1, each marker racing that ancestor; since task 10.8 (ADR-086), for an RL run (REINFORCE, actor-critic, PPO) also the policy's spread σ per update, and in the Environment view's look-back strip the step reward of every driver, the critic's value (actor-critic, PPO) and, while paused, the real return and the advantage, with "Trail colour" choosing decision, reward or value; the 10.7 check's trained PPO runs: `serve --runs-dir runs/.ppo_check`) | start both servers, then Experiment → **Timeline** |
| Compare methods on the Driving Exam (task 8.1: tick sweeps of any driving method; the newest baselines are ticked for you; the exam strip and a table of all five exam numbers, median and IQR over the seeds, at each run's last checkpoint or the one chosen on the training track; step-hold curves of one exam number against environment steps, demonstration frames, teacher queries, training time or units; each method's own loss or fitness in its own panel; since task 8.2 a budget table: every currency for the whole run with the reported checkpoint's value under it, and with the training-track rule the selection steps, the training-track exam drives it read) | start both servers, then Experiment → **Compare methods** |
| Inspect a demonstration dataset in `data/demos/` (label and observation histograms with the share of each range covered densely, by bins holding at least 1 % of the frames, and reached, the frames on the track map coloured by steer or throttle, the episodes; "Compare with" adds a second dataset to every chart) | start both servers, then Experiment → **Datasets** |
| Regenerate the track files in `tracks/` | `uv run python scripts/make_tracks.py` |
| Regenerate the 40 generated roads of Study S11 in `tracks/generated/` (task 12.1, ADR-092: 10 gentle and 10 tight, each also mirrored, from one fixed seed; never redrawn) | `uv run python scripts/make_generated_tracks.py` |
| Train from a config into `runs/` (toy configs: `configs/toy_line.yaml`, `toy_sine.yaml`, `toy_xor.yaml`, `toy_two_spirals.yaml`; options `--seed`, `--tag`, `--epochs`, `--runs-dir`) | `uv run python -m neurodrive train --config configs/toy_xor.yaml` (or `uv run nd train ...`) |
| Train random search (the first driving learner: fresh random networks, keep the best; option `--units` overrides `budget.units`; exams at every checkpoint) | `uv run python -m neurodrive train --config configs/random_search.yaml` |
| Train the genetic algorithm (task 7.5: one unit = one generation of 50 networks on the exam's 10 starts of `train_loop_01`; the best 2 pass unchanged and are scored again (elite drift must be 0), the other 48 are children by tournaments, crossover and mutation; the checkpoint is the generation's best, examined at every improvement; every network's fitness per generation in `extra/population.jsonl` and every generation's genomes in `extra/generations/unit_<g>.npz` (task 7.6); `--units` sets the generations; resumable; 30 generations took about 16 min, 12.6 of them training) | `uv run python -m neurodrive train --config configs/ga.yaml` |
| Train NEAT (task 9B.4a: one unit = one generation of 50 genomes on the exam's 10 starts of `train_loop_01`, every network starting as the minimal 7 x 2 one and growing neurons and wires; species by the compatibility distance, seats by mean fitness, the champion always kept (elite drift must be 0); the checkpoint is the generation's champion, saved as a DAG network file and examined at every improvement; per generation `extra/population.jsonl` (every genome's fitness, species and size; the champion's genome) and `extra/species.jsonl`; `--units` sets the generations; resumable; the Network view cannot draw a NEAT network yet (9B.5), the Timeline replays it) | `uv run python -m neurodrive train --config configs/neat.yaml` |
| Train Evolution Strategies (task 9A.2: one unit = one generation; the centre network θ and 50 nudged copies θ + σε in mirrored pairs drive the exam's 10 starts of `train_loop_01`, their centered ranks give an estimated gradient, Adam with η 0.05 steps θ up it; the checkpoint is the centre each generation scored (units 0 and 1 hold the same network), examined at every better centre; every nudge's fitness per generation in `extra/population.jsonl`; `--units` sets the generations; resumable, also with `nd sweep`; 10 M environment steps took 5-6 min of training) | `uv run python -m neurodrive train --config configs/es.yaml` |
| Train imitation (behavioural cloning on a demonstration dataset: `data.dataset` is a dataset id or `<teacher>-<tag>` for the newest such dataset, default `expert-default`; the run folder's config pins the exact id and its SHA-256; an exam after every epoch, `checkpoint_every: 1`, about 20 min for 100 epochs; options `--epochs`, `--datasets-dir` (default `data/demos/`, also on `nd sweep` and `nd resume`)) | `uv run python -m neurodrive train --config configs/imitation.yaml` |
| Train DAgger (behavioural cloning, then rounds in which the network drives from 10 fresh random starts on `train_loop_01`, the expert labels every state it reached and the network retrains on everything collected: `configs/dagger.yaml`, 10 rounds x 30 epochs, a checkpoint and exam per round, about 6 min; every labelled frame is one teacher query in the budget; at the end the collected frames are saved as a dataset `<time>-dagger-<tag>` in `data/demos/`, which the Datasets tab shows; `--units` sets the rounds, `--datasets-dir` as for imitation) | `uv run python -m neurodrive train --config configs/dagger.yaml` |
| Check that DAgger is more robust than cloning (task 6.6, about 13 min: seeds 0-4 of `configs/dagger.yaml` on S5a's dataset, tag `check-s<k>`, then S5b's 300 shifted starts for DAgger and S5a's epoch-300 networks; cache and `results.json` in `runs/.dagger_check/`; needs S5a's runs and S5b's cache; without options it only analyses) | `uv run python scripts/check_dagger.py --train --drive` |
| The follow-up check with wide collection starts (`configs/dagger_wide.yaml`: ±3 m, ±0.35 rad) and its control, cloning on an expert dataset from the same wide starts (record it first: `uv run python -m neurodrive demo-record --teacher expert --random-starts 90 --start-lateral 3 --start-heading 0.35 --tag wide`); seeds 0-4, tags `checkwide-s<k>` and `checkwide-bc-s<k>`, results in `runs/.dagger_check/results_wide.json` (ADR-050) | `uv run python scripts/check_dagger.py --wide --train --drive` |
| Train reinforcement learning (task 10.7b, ADR-085: `configs/reinforce.yaml`, `configs/actor_critic.yaml`, `configs/ppo.yaml`; one unit = one policy update: 20 cars drive `train_loop_01` from random starts (±1 m, ±0.1 rad) with reward v1, then the policy learns from their returns; sections `environment`, `reward` (k, C), `policy` (σ), `returns` (γ), `optimizer`, plus `critic` and `ppo`; the checkpoint is the policy's mean network, which the exam drives without noise; every car's return, length and ending per update in `extra/episodes.jsonl`, the critic per update in `extra/critic/`; `--units` sets the updates, default 300; resumable, also with `nd sweep`; the settings and numbers of the 10.5-10.7 checks: 300 updates took about 6 (REINFORCE), 12 (actor-critic) and 20 (PPO) min per seed with 5 at once) | `uv run python -m neurodrive train --config configs/ppo.yaml` |
| Check REINFORCE (task 10.5, ADR-084: the corridor sanity check, seeds 0-4 x 100 updates of 16 corridors, about 15 s; then `train_loop_01`, seeds 0-2 x `--units` updates (default 300) of 20 cars from random starts through the runner with Driving Exams, one process per seed, about 8 min; run folders and `results.json` in `runs/.reinforce_check/`; without options it only analyses; it trains the learner directly with the default settings, as `configs/reinforce.yaml` does) | `uv run python scripts/check_reinforce.py --corridor --track` |
| Check the actor-critic (task 10.6: the variance of the gradient with and without the critic for the untrained corridor policies of seeds 0-4, about 10 s; the corridor seeds 0-4 x 100 updates, about 30 s; then `train_loop_01`, seeds 0-2 x `--units` updates (default 300) of 20 cars through the runner with Driving Exams, one process per seed; each compared with REINFORCE's numbers in `runs/.reinforce_check/results.json`; run folders and `results.json` in `runs/.actor_critic_check/`; without options it only analyses; it trains the learner directly, as `configs/actor_critic.yaml` does) | `uv run python scripts/check_actor_critic.py --variance --corridor --track` |
| Check PPO (task 10.7: the corridor seeds 0-4 x 100 updates of 16 corridors, about 40 s; then `train_loop_01`, seeds 0-4 x `--units` updates (default 300) of 20 cars through the runner with Driving Exams, one process per seed; each compared with REINFORCE's and the actor-critic's run folders in `runs/.reinforce_check/` and `runs/.actor_critic_check/`; run folders and `results.json` in `runs/.ppo_check/`; without options it only analyses; it trains the learner directly, as `configs/ppo.yaml` does) | `uv run python scripts/check_ppo.py --corridor --track` |
| Continue a killed or failed run exactly where it stopped (resumable methods: random search, imitation, DAgger, GA, ES, NEAT, REINFORCE, actor-critic, PPO; toy runs cannot be resumed) | `uv run python -m neurodrive resume --run runs/<run_id>` (or `uv run nd resume ...`) |
| Run several seeds (one run folder per seed, tag `<tag>-s<seed>`, shared `sweep` id; prints median and IQR of the final loss, of the best fitness for random search, or of the final validation loss for imitation; `--units` for random search; `--study <ID>` tags every run for a study, as do `nd train` and `nd baseline`) | `uv run python -m neurodrive sweep --config configs/toy_sine.yaml --seeds 0-4` (or `uv run nd sweep ...`) |
| Record expert demonstrations (dataset folder in `data/demos/`: the exam's 10 starts on a training track plus `--random-starts N` seeded random starts, default 10, `--seed`, moved sideways by up to `--start-lateral` m (default 1) and turned by up to `--start-heading` rad (default 0.1); options `--track`, `--tag`, `--out-dir`; keyboard demos come with task 6.1b) | `uv run python -m neurodrive demo-record --teacher expert` (or `uv run nd demo-record ...`) |
| Record keyboard demonstrations (the Keyboard driver, one car, a training track; Record at step 0, drive, Save with a tag: the server writes `<time>-keyboard-<tag>` into its datasets folder; Reset ends a drive and starts the next; Discard forgets; train on it with `data.dataset: keyboard-<tag>`; ADR-051) | start both servers, then Environment → **Record** (the Datasets tab shows the file) |
| Join keyboard sessions into one dataset (same teacher, track and contract versions; the sources stay; episodes renumbered, each keeps its source; ADR-052) | `uv run python -m neurodrive demo-merge keyboard-s5c-f keyboard-s5c-r1 --tag s5c` (or `uv run nd demo-merge ...`; names are dataset ids or `<teacher>-<tag>`; option `--datasets-dir`) |
| Record the expert from another dataset's starts (the same start poses; with `--match-frames` only as many frames per drive as the source has: same starts, same size; ADR-052) | `uv run python -m neurodrive demo-record --starts-from <dataset> --match-frames --tag <tag>` |
| Distillation: record a trained network as the teacher (task 11.1, ADR-088: the run's best checkpoint on the training track, or `--unit <n>`; the expert's starts; teacher kind `network`, its training cost in the dataset's `meta.json`), then clone it with `configs/distill.yaml` (dataset `network-ga`, 100 epochs, examined every 5th; do not give the student its teacher's seed: both would start from the same network) | `uv run python -m neurodrive demo-record --teacher network --run runs/<ga run id> --tag ga`, then `uv run python -m neurodrive train --config configs/distill.yaml` |
| Check distillation (task 11.1: S7's GA champions of seeds 10-12 each teach one student, seeds 110-112, tags `check111-t<k>-s<seed>`, datasets `network-check111-s<k>`; about 4 min; results in `runs/.distill_check/results.json`; without `--train` it only analyses) | `uv run python scripts/check_distill.py --train` |
| Pretrain, then fine-tune (task 11.2, ADR-089: the GA's first generation, or PPO's policy, is a network another run trained, by default the newest `imitation-default` run at its training-track checkpoint; `--pretrained <run id or method-tag>` names another; the pretraining's cost is in the run's `meta.json`, not in its budget; do not give the second stage the first one's seed; the pretrained run must stay in `runs/` for `nd resume`) | `uv run python -m neurodrive train --config configs/imitation.yaml`, then `uv run python -m neurodrive train --config configs/ga_finetune.yaml` or `configs/ppo_finetune.yaml` |
| Check fine-tuning (task 11.2: S7's imitation networks of seeds 13-15, each trained on by the GA for 10 M car-steps and by PPO for 100 updates, seeds 213-215, tags `check112-t<k>-s<seed>`, six processes at once; results in `runs/.finetune_check/results.json`; without `--train` it only analyses) | `uv run python scripts/check_finetune.py --train` |
| Evolve first, then refine with PPO (task 11.3, ADR-090: PPO's policy starts as the GA's first network that finishes all 10 training starts, by default of the newest `ga-default` run; `--pretrained <GA run id or ga-tag>` names another, `pretrained.unit` a later generation; evolution's cost is in the run's `meta.json`, not in its budget; the GA run must stay in `runs/` for `nd resume`) | `uv run python -m neurodrive train --config configs/ga.yaml`, then `uv run python -m neurodrive train --config configs/ppo_evolved.yaml` |
| Check evolve-then-refine (task 11.3: S7's GA runs of seeds 13-19, each refined by PPO for 4 M car-steps, beside PPO from random weights with the same seeds 313-319, tags `check113-evolved-s<seed>` and `check113-scratch-s<seed>`; 8 processes at once, about 18 min; results in `runs/.evolved_check/results.json`; without `--train` it only analyses) | `uv run python scripts/check_evolved.py --train` |
| Study S5c: teachers and DAgger (6 arms x seeds 0-9 plus the S5c baselines, about 1.5 h with `--workers 8`; resumable, a second `--train` makes only what is missing; then the analysis into `docs/studies/S5c_results.json`; without `--train` it only analyses) | `uv run --with matplotlib python scripts/study_s5c.py --train --figures` |
| Study S6: the GA against random search, its sweeps (N, p, σ), fitness ablations (`fitness.formula`: `finish_bonus`, `progress`) and the racing line (10 arms, 60 runs, each 40 M environment steps; seeds 0-9 for the GA defaults and random search, 0-4 for the rest; 11 workers, one thread each, 4 h 35 min on the development machine; resumable: a second `--train` finishes killed runs and makes only what is missing; `--only-train` skips the analysis; then the analysis into `docs/studies/S6_results.json`, which drives every chosen checkpoint again on the training loop; without `--train` it only analyses) | `uv run --with matplotlib python scripts/study_s6.py --train --figures` |
| Study S7: imitation against evolution (4 arms: imitation 300 epochs, DAgger-wide, the GA and random search at 40 M environment steps, fresh seeds 10-19 each, plus the S7 baselines; 11 workers, one thread each, about 2.5 h; resumable: a second `--train` finishes killed runs and makes only what is missing; `--only-train` skips the analysis; then the analysis into `docs/studies/S7_results.json`: experience X = E + D, X_lap, the checkpoint chosen on the training track and the last, the hypotheses; without `--train` it only analyses) | `uv run --with matplotlib python scripts/study_s7.py --train --figures` |
| Study S7 follow-up, post hoc (task 8.4, ADR-072; reads the S7 runs and `S7_results.json`, trains nothing, about 7 s: the two failures replayed with the expert's labels and the Network view's numbers, DAgger round by round, imitation epoch by epoch, the cost of finding the first lap, where the hairpin drives end; into `docs/studies/S7_followup.json`, figures `S7_failure.png`, `S7_imitation_epochs.png`) | `uv run --with matplotlib python scripts/study_s7_followup.py --figures` |
| Study S8a: ES against the GA at an equal budget (task 9A.3, ADR-075: 3 arms, ES as shipped (η 0.05), ES with η 0.02 and the GA, fresh seeds 20-29, 40 M environment steps each, plus the S8a baselines; 11 workers, one thread each, about 2 h; resumable: a second `--train` finishes killed runs and makes only what is missing; `--only-train` skips the analysis; then the analysis into `docs/studies/S8a_results.json`: steps to the first lap E_lap on log10, the checkpoint chosen on the training track and the last, the ES centre's drop, the hypotheses, the pre-stated failure replayed; without `--train` it only analyses) | `uv run --with matplotlib python scripts/study_s8a.py --train --figures` |
| Study S8b: fixed against evolving topology, including network size (task 9B.6, ADR-082: NEAT as shipped, NEAT with both structural mutations off, the GA on the small network [7, 2] (mutation rate 0.5425) at 40 M environment steps, seeds 20-29, plus the S8b baselines; the large GA is S8a's runs, reused, not trained; 11 workers, one thread each; resumable: a second `--train` finishes killed runs and makes only what is missing; `--only-train` skips the analysis; then the analysis into `docs/studies/S8b_results.json`: E_lap, the rule's and the last checkpoint, the training lap, network size K and hidden neurons, what grew, the hypotheses, the pre-stated failure replayed with the DAG explanations; without `--train` it only analyses) | `uv run --with matplotlib python scripts/study_s8b.py --train --figures` |
| Study S9: reward, discount and entropy ablations of PPO, RL against the GA and imitation, the racing line (task 10.9, ADR-087: 7 PPO arms, each `configs/ppo.yaml` with one change: default, γ 0.95, γ 0.999, c_H 0.003, c_H 0.01, C 0, centring penalty `reward.centre_penalty` 0.01; seeds 10-19, 10 M environment steps each, plus the S9 baselines; imitation, DAgger, the GA and random search are S7's runs, reused; 11 workers, one thread each, about 5 h; resumable: a second `--train` finishes stopped runs and makes only what is missing; `--only-train` skips the analysis, `--arms` limits the arms; then the analysis into `docs/studies/S9_results.json`, about 11 min: the exam's mean driver and the same checkpoint with its learned noise, E_lap, E_fin, the line through the bends, the hypotheses, the pre-stated failure replayed; `--only-figures` redraws from the results file; without `--train` it only analyses) | `uv run --with matplotlib python scripts/study_s9.py --train --figures` |
| Study S10: do hybrids beat their parts (task 11.4, ADR-091: imitation → GA, imitation → PPO, GA → PPO and GA → student, each against its two parts at 10 M total experience over both stages, seeds 20-29; the GA is S8a's runs, reused; 60 runs plus the S10 baselines, 11 workers, about 1 h 40 min; second stages wait for their first stage; resumable: a second `--train` makes only what is missing; `--only-train` skips the analysis, `--arms` limits the arms; then the analysis into `docs/studies/S10_results.json`, about 12 s: X₃₀, the training lap, held-out progress, the 12 verdicts, the pre-stated failure replayed; ties between checkpoints go to the fastest training lap, in this study only; `--only-figures` redraws from the results file; without `--train` it only analyses) | `uv run --with matplotlib python scripts/study_s10.py --train --figures` |
| Study S11: which methods drive roads they have never seen (task 12.1, ADR-092: 9 methods from scratch and 4 hybrids, seeds 20-29, at most 10 M total experience, on 40 generated roads; imitation, PPO and the hybrids are S10's runs, the GA and ES S8a's, NEAT S8b's, reused; DAgger, random search, REINFORCE and the actor-critic are trained: 40 runs plus the S11 baselines, 11 workers; resumable: a second `--train` makes only what is missing; `--only-train` stops there; `--drive` makes the missing test drives, cached in `runs/.s11_drives/`, `--drive-again` all of them; then the analysis into `docs/studies/S11_results.json`: Q per band, the mirror gap M, the five verdicts, the pre-stated failure replayed; `--only-figures` redraws from the results file; without `--train` and `--drive` it only analyses) | `uv run --with matplotlib python scripts/study_s11.py --train --drive --figures` |
| Study S12: which methods still drive when the world changes (task 12.2, ADR-093: S11's normal networks, 9 methods, seeds 20-29, plus S11's baselines and an expert that is not told; on `train_loop_01` with noisy distance sensors, other grip, drag or brakes, and S5b's shifted starts; nothing is trained; needs S11's runs and `S11_results.json`; `--drive` makes the missing test drives, cached in `runs/.s12_drives/`, `--drive-again` all of them, `--only-drive` stops there; then the analysis into `docs/studies/S12_results.json`: R per kind, easing off, the five verdicts, two failures replayed; `--only-figures` redraws from the results file; without `--drive` it only analyses) | `uv run --with matplotlib python scripts/study_s12.py --drive --figures` |
| Final report (task 12.5, ADR-096: reads the studies' results files, trains and drives nothing; writes `docs/studies/FINAL_numbers.json`, every table number with its file and key path; `--write-tables` puts the scorecard and the cost table into `docs/studies/FINAL.md` between their marker comments, `--figures` draws `FINAL_scorecard.png`; `--check` exits 1 if a table differs, a decimal number in the prose has no registered study sentence (`QUOTES` in the script), a registered sentence is not in its study or a link is dead; after a study's results change, run it with `--write-tables` and re-read the prose) | `uv run --with matplotlib python scripts/final_report.py --write-tables --figures` / `uv run python scripts/final_report.py --check` |
| Final validation: can every study be made again from its configs and seeds (task 12.6, ADR-097; `--inputs`: `make_tracks.py` and `make_generated_tracks.py` must leave `tracks/` unchanged, three datasets recorded again must be byte-identical, every pinned dataset must keep its SHA-256, about 15 s; `--analyses`: every study script again without `--train`, S5b, S11 and S12 with their drives made again (the stored caches copied to `runs/.repro/caches/` and compared file by file), then `final_report.py --check`; `git diff` of `docs/studies/` must stay empty, apart from the clock fields of `TIMING_KEYS` (S5b's `drive_s`); `--recompare` judges analyses already run again by the current rules, without running them; `--retrain`: every arm's lowest seed of every study, and each baseline kind, trained again from its run folder's `config.yaml` for the first quarter of its units (`--fraction`), into `runs/.repro/`, and compared number for number and checkpoint for checkpoint with the stored run (`experiment/reproduce.py`); `--studies S6,S9` limits it; without options it only compares what `runs/.repro/` holds; everything goes to `docs/studies/REPRODUCIBILITY_results.json`, the record is `docs/studies/REPRODUCIBILITY.md`; exit code 1 if anything differs; run nothing else beside it) | `uv run python scripts/reproduce.py --inputs --retrain --analyses --workers 11` |
| Driving Exam on a checkpoint (writes `exams/unit_<n>.json` in the run folder, prints the card; needs a 7-input, 2-output network) | `uv run python -m neurodrive exam --run runs/<run_id> --unit <n>` (or `uv run nd exam ...`) |
| Time one GA-sized generation (task 7.0: 50 cars x 60 s on `train_loop_01`; the worst case, every car driving the whole time with recorded expert actions, plus a typical early generation and one random-search unit, each the median and best of `--repeats` runs, default 5; breakdown into sensors, network, world step and rest; `--scaling` 1 to 500 cars, `--profile` the top functions under cProfile, `--out` JSON; options `--cars`, `--seconds`, `--track`, `--seed`; about 1.5 min, 3 min with `--scaling`; timings vary up to 2x between performance and efficiency cores, so pinning helps: `cmd /c start /B /WAIT /AFFINITY 1 uv run python scripts\profile_generation.py`) | `uv run python scripts/profile_generation.py --scaling --profile` |
| Measure the live view against its target, 30 frames per second with 50 cars (task 12.3: opens Chromium without a window, races a GA run's last generation and prints, for the Environment page with each drawer tab and for the All layout, the frames that arrive, the screen updates, how busy the drawing thread is and the longest usual wait; exit code 1 if the target is missed; options `--run`, `--unit`, `--after` seconds of racing before measuring (default 35), `--seconds` (default 10), `--url`; about 2.5 min; start both servers first and close other NeuroDrive tabs; timings drift by up to 2x on a laptop, so repeat it) | `cd web && node scripts/live-fps.mjs` |
| Make the baselines as run folders with exam cards (random network for seeds 0-9, hand-wired neuron, scripted expert; options `--name`, `--seeds`, `--runs-dir`; `--name two_neurons` makes the braking driver of Study S1c, which is not in the default set, ADR-100) | `uv run python -m neurodrive baseline` (or `uv run nd baseline ...`) |
| Study S1c part 1: can a hand-wired driver brake? (limitation L1.1: the old neuron's S1, S1b and exam numbers reproduced first; a grid of 180 throttle neurons tanh(w_c · c + w_v · v + b) beside the S1 steering neuron on the ten exam-like starts of `train_loop_01` and `monza_cw`; the choice, its 10-car confirmation, seeded starts, start-line drive and controls; writes `configs/baselines/two_neurons.yaml` if missing, about 3 min; `--baselines` then makes the `two_neurons` and `hand_neuron` baselines with study tag S1c and their exam cards, judges the hypotheses and replays the first failed exam drive; `--analyse` adds the post-hoc analysis (outcomes by aim speed, a crashing neighbour replayed); results in `docs/studies/S1c_results.json`, one key per part; part 2 (limitation L1.2): `--sigmoid` drives the stretched sigmoid 2σ(z) − 1 beside the plain sigmoid and tanh with half the weights on the loop and Monza and takes four exams, about 3 min; part 3 (limitation L1.3): `--inputs` sweeps one more steering input at a time on `monza_cw`, about 11 min, then `--inputs-ceiling` sweeps on above 0.23 where that sweep's top censored a limit, about 4 min; part 4 (limitation L1.4): `--noise` drives the old neuron and the braking driver behind task 12.2's noisy sensors, σ 0.25 to 8 m, ten seeds a level, on both training tracks, after reproducing S12's numbers, about 15 min, and `--noise-analyse` its post hoc look at the crashes; part 5 (limitation L1.5): `--physics` drives four Phase 1 and S1c conclusions with grip, drag or brakes changed one at a time, about 25 min, and `--physics-extend` sweeps on above throttle 0.40 where only time-outs were left, about 3 min; part 6 (limitation L1.6): `--speeds` starts both drivers at 0 to 30 m/s on both training tracks, about 3 min) | `uv run python scripts/study_s1c.py --drive --baselines --analyse --sigmoid --inputs --inputs-ceiling --noise --noise-analyse --physics --physics-extend --speeds`, then `uv run --with matplotlib python scripts/study_s1c.py --figures` |
| Rebuild / check the SQLite mirror `runs/neurodrive.db` (the runner keeps it up to date by itself; check exits 1 if it differs from the folders; option `--runs-dir`; after a schema change (db v2 in task 5.10) run rebuild once) | `uv run python -m neurodrive db rebuild` / `uv run python -m neurodrive db check` (or `uv run nd db ...`) |
| Study S4: random search vs the baselines (5 seeds x 200 units plus the S4 baselines, about 20 min; then the analysis, results in `docs/studies/S4_results.json`; without `--train` it only analyses; `--train-seeds 5-9` trains more seeds one at a time (about 7 min each) and `--seeds 0-9` analyses them into `S4_results_seeds0-9.json`) | `uv run --with matplotlib python scripts/study_s4.py --train --figures` |
| Study S5a: imitation loss vs driving (10 seeds x 300 epochs of `configs/imitation.yaml` on the dataset `20261104-084617-expert-default`, examined every 3rd epoch, plus the S5a baselines; about 25 min with 6 runs at once, `--workers`; then the analysis into `docs/studies/S5a_results.json`; without `--train` it only analyses) | `uv run --with matplotlib python scripts/study_s5a.py --train --figures` |
| Study S5b: where cloning fails (S5a's early and late networks per seed, the expert, the neuron and the random networks driven from 300 shifted starts on `train_loop_01`: the exam's 10 starts moved −4.5 to +3 m sideways and turned −30° to +30°; about 15 min with 6 workers, cached in `runs/.s5b/`; then the analysis into `docs/studies/S5b_results.json`; without `--drive` it only analyses the cache; needs S5a's runs) | `uv run --with matplotlib python scripts/study_s5b.py --drive --figures` |
| Replay a checkpoint (or watch the expert) from shifted starts | start both servers, then Experiment → **Timeline**: set "Start shift sideways" (m) and "heading" (°), then Replay (or "Watch the expert from these starts") |
| Race a whole GA generation (task 7.6: all N networks from one evaluation start of the run's track, coloured by their fitness rank in 5 bands, elites ringed, an earlier generation's champion as a see-through ghost; click any car for its network (task 7.8: its origin in a banner, and for a child "Colour lines by mutation since the parent"; runs trained before 7.8 have no lineage); generation, start (1-10) and ghost generation (0 = none) in the Environment controls; runs trained before task 7.6 have no saved generations) | start both servers, then Experiment → **Timeline**, a GA run, **Race generation g** |
| Web unit tests / smoke test | `cd web && npm run test` / `npm run e2e` |
| Regenerate TypeScript types from the Python message models | `cd web && npm run gen:types` |
| PyTorch cross-check of our gradients and optimizers (PyTorch fetched for that run only; `reference/` is never imported by `src/`) | `uv run --with torch python reference/torch_check.py` (its tests: `uv run --with torch python -m pytest tests/reference`) |
| Run all pre-commit hooks | `uv run python -m pre_commit run --all-files` |
| Install the git hooks (once per clone) | `uv run python -m pre_commit install` |

The pre-commit commands use `python -m pre_commit` because Windows Smart App Control can block the
generated `pre-commit.exe` launcher; the installed git hook already calls Python this way. For the
same reason the backend is started with `python -m neurodrive` (the `nd.exe` launcher is blocked on
the development machine; the browser tests start it this way too), and `uv run python -m pytest`
works wherever `uv run pytest` does not. If Smart App Control blocks Python's own `asyncio` DLLs in
the Python that uv downloads (seen on 2026-10-25), install Python 3.12 from python.org and run
`uv sync --python <path to its python.exe>`; the browser tests also train two small toy runs into
`runs/` (tag `e2e`) the first time, and every run of them launches two small random-search runs
from the Training tab (tags `e2elaunch`, `e2estop`, task 5.8); the first time they also train a
3-unit random search (tag `e2e`) for the timeline test (task 5.9) and record an expert dataset
from the exam's 10 starts (tag `e2e`, in `data/demos/`) for the dataset inspector test (task 6.2),
and a second one with 2 random starts added (tag `e2ecmp`) for the comparator test; the first time they also train a 2-generation GA run of `configs/ga.yaml` (tag `e2e`, about 1 min) for the population-mode test (task 7.6), and a 9-generation NEAT run of `configs/neat.yaml` with seed 1 (tag `e2e`, about 1.5 min) for the DAG Network view test (task 9B.5), and a 3-update PPO run of `configs/ppo.yaml` (tag `e2e`, under a minute) for the RL views test (task 10.8).

## 7. Project slash commands

- `/brief <task-id>` — produce the task Brief only, no file changes.
- `/do-task <task-id>` — full loop for one task, then stop.
- `/explain <file, function or concept>` — plain-language explanation of existing code or a concept.
- `/experiment <study-id or question>` — run an experiment by the protocol and write the report.
- `/status` — where we are, what is verified, what is next.
- `/finish-phase <N>` — check a phase is complete, merge it into `main`, tag `phase-<N>`, push after confirmation.
- `/limitation-brief <N>` — re-check limitations phase N of `docs/LIMITATIONS_CHECKLIST.md` against the code and write its Brief only, no file changes (optional: `/do-limitation` writes it when it is missing).
- `/do-limitation <L-id>` — one limitation task such as `L1.2`: writes its Brief, asks every decision at once and waits; after the answers it does the whole task on `limitations-phase-<N>` without stopping (except the escalations of §3), ending in a verdict (cleared, partly cleared, not cleared) and a commit, then stops.
- `/finish-limitations-phase <N>` — check every task has a verdict, write the phase Report, merge into `main`, tag `limitations-phase-<N>`, push after confirmation.

## 8. Where we are

See `docs/CHECKLIST.md` for the current task and every task's status. Each phase is built on its own
branch `phase-<N>-<short-name>` (the first is `phase-0-foundations`), as described in §5.
