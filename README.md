# NeuroDrive

An interactive laboratory for understanding how neural networks learn, built around a 2D racing
simulator with three linked views: **Environment**, **Neural Network** and **Experiment**.

> How do different learning algorithms turn the same inputs and driving environment into better
> decisions, and what can their successes and failures teach us about AI?

## Status
The 2D redesign's shell group (S0–S2: the stylesheet split, the new identity with IBM Plex, a dark
top bar, a breadcrumb and a light / dark / system theme setting, and the world selector, removed again in limitation LV.1) is merged,
tagged `phase-visual-shell`, and so is its Environment group (E1–E3: the track as a place with a
day and a night palette, race cars with every car state, ray fans and trails, and the stage with
floating bars, a minimap, a telemetry strip, a look-back strip, a gliding camera and a Standings
tab), tagged `phase-visual-environment`, and its Network group (N1–N3: a diagram of curved
connections with value bars and the four strongest contributors lit, an inspector rail beside it
with output cards, a receipt and the activation curve, and the neuron driver on the same two
columns), tagged `phase-visual-network`, and its Experiment group (X1–X4: a chart kit drawing
every chart at its real size with an objective badge, the Timeline as a dashboard with one
generation cursor for every chart and the Driving Exam card beside it, Compare runs and Training
on the same grid, and the Toy lab and Datasets as dashboards with the dataset map on the
Environment's own track), tagged `phase-visual-experiment`, and its small steps (R1: every view
from 390 to 1920 px wide and in the All layout; M1: the migration's closing checks; R2: a clearer
Environment with speed buttons, km/h and switches for the rays and the trail; F1: every layer's
weight × value from Python, the Network view's "Flow" lines and the strongest routes from an
output back to the inputs, api v1.26), tagged `phase-visual-small`; the migration is complete and
the prototype is kept frozen as the design reference
(`prototypes/2d-redesign/IMPLEMENTATION_ROADMAP.md`). Phase 11 ("Hybrids") complete,
tagged `phase-11`: distillation (a fresh network copies a trained one), pretraining followed by
fine-tuning (imitation, then the GA or PPO), evolution followed by PPO, and Study S10
(`docs/studies/S10.md`: imitation then PPO reaches a 30 s lap with about a quarter of PPO's
experience, and imitation then the GA laps faster than either part, but no hybrid beats both its
parts on unseen tracks). Phase 10 ("Reinforcement learning") is
tagged `phase-10`: a step reward, returns and discounting, a Gaussian policy and a toy
corridor; REINFORCE, the actor-critic and PPO written from first principles, each trained, resumed
and examined like every other method; views of the reward, the critic's value and the advantage
along a drive; and Study S9 (`docs/studies/S9.md`: a small centring penalty changes the line a car
drives, no run finds a racing line, imitation needs about 1/26 of PPO's experience for its first
lap, and PPO against the GA is not settled). Phase 9 ("Advanced evolution") is
tagged `phase-9`: an Evolution Strategies learner (a gradient estimated from fitness alone, mirrored
nudges, centered ranks, Adam) and Study S8a (`docs/studies/S8a.md`: the GA laps sooner, ES
generalises better); NEAT from first principles (genome and innovation numbers, a forward pass for
networks of any shape, structural mutation and crossover, speciation with fitness sharing, a
learner with DAG network files, and a Network view that draws evolved networks by depth) and Study
S8b (`docs/studies/S8b.md`: NEAT laps 5.8 times sooner than the GA with networks of about 23
parameters, but growing structure bought neither lap time nor generality on this loop). Phase 8
("Imitation vs evolution") is tagged `phase-8`: a Compare methods page with the Driving Exam strip, step-hold curves against
every budget currency and a budget table, a review of budget accounting with the cost of choosing a
checkpoint, and Study S7 (`docs/studies/S7.md`), whose pre-registered runs on fresh seeds show
that a teacher laps the training loop with 1/170 to 1/60 of evolution's experience, while better
generalisation by the teacher methods was not shown. Phase 7 ("Genetic algorithm") is tagged `phase-7`: a genome with a named address for every
gene, tournament and rank selection, Gaussian mutation, uniform crossover, elitism, a population mode
that races a whole generation, evolution charts, exact lineage with a mutation diff, and Study S6 on the
GA against random search, its settings, fitness ablations and a documented fitness exploit. Phase 6
("Supervised imitation") is tagged `phase-6`, Phase 5 ("The Driving Exam, baselines and training
infrastructure") `phase-5`, Phase 4 ("Optimisers and experiment basics") `phase-4`, Phase 3
("Backpropagation (toy lab)") `phase-3`, Phase 2 ("Multilayer network and Network view") `phase-2`,
Phase 1 ("One neuron can drive") `phase-1` and Phase 0 (foundations) `phase-0`. Phase 12, "Final
study and polish", is complete, tagged `phase-12`: Studies S11 and S12 (new roads, a changed world), a
performance pass, a guided tour, and the final report (`docs/studies/FINAL.md`), which answers the
central question: the kind of feedback, not the network, decided what each car learned; a teacher's
labels gave the cheapest and most general drivers within what the teacher showed, while scores and
rewards found what they paid for on the one training loop. The final validation
(`docs/studies/REPRODUCIBILITY.md`) made every study's analysis and a sample run from every arm again
from their configs and seeds, and got the same numbers, bit for bit. Phase 13, "3D driving views", is
complete, tagged `phase-13`: two more cameras in the Environment view, Chase (behind the car) and Driver
(over the driver's helmet), drawn with Three.js, with the rays, the trail, looking back and races; the top-down
view stays the default. Every phase of the roadmap is
complete (see `docs/CHECKLIST.md`).

## Prerequisites
- [uv](https://docs.astral.sh/uv/) for Python. It downloads Python 3.12 by itself; your system
  Python is not touched.
- [Node.js](https://nodejs.org/) with npm (tested with Node 24) for the web viewer.
- Git.

## Setup (once per clone)
1. `uv sync`: create `.venv/` and install the Python dependencies exactly as pinned in `uv.lock`.
2. `uv run python -m pre_commit install`: install the git hooks that check every commit.
3. `cd web && npm ci`: install the web dependencies exactly as pinned in `package-lock.json`.
4. `cd web && npx playwright install chromium`: download the browser used by the smoke test
   (only needed for `npm run e2e`).

## Everyday commands
| What | Command |
|---|---|
| Python tests | `uv run pytest` |
| Lint and format | `uv run ruff check . && uv run ruff format .` |
| Start the server (port 8000) | `uv run nd serve` |
| Start the web viewer (port 5173) | `cd web && npm run dev`, then open http://127.0.0.1:5173 |
| Web unit tests / browser smoke test | `cd web && npm run test` / `npm run e2e` |
| Regenerate TypeScript types after changing `server/schemas.py` | `cd web && npm run gen:types` |
| Run every commit check on all files | `uv run python -m pre_commit run --all-files` |

The full list, including commands that later phases add, is in `CLAUDE.md` §6.

## Contribution rules
- Work happens on a phase branch (`phase-<N>-<short-name>`), never directly on `main`.
- One commit per verified task, with the message `task X.Y: <summary>`; documentation-only commits
  use `docs: <summary>`.
- Run `git status` first and stage files **by name**. Never `git add -A` or `git add .`.
- Never bypass a failing hook with `--no-verify`: fix the cause and commit again.
- Never force-push, rewrite pushed history, or move or delete a tag.
- Every random number comes from an explicitly seeded generator (`neurodrive.core.rng`); no ML
  frameworks inside `src/neurodrive` (NumPy only).

## Working with Claude Code
Open the folder in Claude Code; it reads `CLAUDE.md` automatically.
- `/status`: where we are
- `/brief 0.1`: explanation and plan for a task, without changes
- `/do-task 0.1`: build, verify, explain and commit one task, then stop
- `/explain <file or concept>`: plain-language explanation
- `/experiment S4`: run a study by the protocol
- `/finish-phase 0`: merge a completed phase into `main`, tag it, push after confirmation

## Versions
- Each phase is built on its own branch (`phase-<N>-<short-name>`), one commit per verified task.
- A completed phase is merged into `main` and tagged **`phase-<N>`**. Each tag is a saved,
  working version of the project at the end of that stage.
- `main` always contains the last completed phase.

## Keeping the repository safe to publish
- NeuroDrive needs no secrets. If one is ever needed, it lives in a git-ignored `.env`; only
  placeholders go in `.env.example`.
- `.gitignore` keeps out run outputs, databases, recordings, dependencies, keys and local settings.
- Pre-commit hooks run before every commit: detect-secrets (secret scan), private-key detection,
  a 1000 KB large-file check, whitespace fixers, YAML syntax, and ruff. A commit that fails a check
  is refused. Known non-secrets would be listed in `.secrets.baseline` (there are none).
- GitHub Actions (`.github/workflows/ci.yml`) runs on every push: Python lint and tests, the web
  build and unit tests, a check that the generated TypeScript types are up to date, and a gitleaks
  scan of the full history.
- In the repository's **Settings → Code security**, secret scanning and push protection should be
  on (where GitHub offers them).
- **Windows note:** if Smart App Control is on, it may block compiled programs such as the
  `pre-commit.exe` launcher or a hook's own program. Use `uv run python -m pre_commit ...` as shown
  above; the installed git hook already works this way, and the Python-based hooks are started
  through Python for the same reason (ADR-021).

## Documents
- `docs/PROJECT_CONCEPT.md`: vision and the three feedback channels
- `docs/ARCHITECTURE.md`: stack, layout, contracts, API, repository hygiene (§11)
- `docs/ROADMAP.md`: all phases and tasks
- `docs/CHECKLIST.md`: progress
- `docs/EXPERIMENT_PROTOCOL.md`: the Driving Exam and fair-comparison rules
- `docs/WORKFLOW.md`: the per-task loop, templates and version-control steps
- `docs/DECISIONS.md`: architecture decisions
- `docs/LEARNING_JOURNAL.md`, `docs/GLOSSARY.md`

## Stack (summary)
Python 3.12 core (NumPy only, algorithms from scratch) · FastAPI server · React + TypeScript viewer
· SQLite mirror for querying runs · GitHub Actions CI.
