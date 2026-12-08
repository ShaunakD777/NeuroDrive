"""Study S7: imitation against evolution. Which learns more per unit of experience, and which
generalises?

Run from the repository root:

    uv run python scripts/study_s7.py --train --only-train --workers 11   # make the runs (~2.5 h)
    uv run python scripts/study_s7.py                                     # analyse them (numbers)
    uv run --with matplotlib python scripts/study_s7.py --figures         # also draw the figures

Design and hypotheses: the task 8.3 Brief and ADR-071, written before any S7 run; the write-up
is docs/studies/S7.md (task 8.4).

Four arms, the same driving network [7, 16, 16, 2] (tanh/tanh, Xavier), fresh seeds 10-19 each,
every run with ``"study": "S7"`` and tag ``s7-<arm>-s<seed>``:

* ``imitation``: configs/imitation.yaml, 300 epochs on the 6.1a expert dataset, examined every
  3rd epoch and on the log schedule (Study S5a's schedule);
* ``dagger``: configs/dagger_wide.yaml (collection starts +-3 m, +-0.35 rad), round 1 on the same
  dataset, 10 rounds of 30 epochs, examined every round;
* ``ga``: configs/ga.yaml, ``random_search``: configs/random_search.yaml, each on Study S6's
  budget of 40 M environment steps (no unit limit), examined at every new best and the schedule;
* the baselines, made again for S7: random networks seeds 0-9, the hand-wired neuron, the expert.

Per run, read exactly as Compare methods reads it (``experiment/compare.py``): every examined
checkpoint's exam numbers and budgets. Experience X = E + D (environment steps plus
demonstration frames: every car-step the training read, whoever drove it; teacher queries label
steps E already counts). X_lap is X at the first examined checkpoint that finishes all 10
training-loop starts (infinity if none). The checkpoint reported is the one chosen on the
training track (highest training completion, then training median progress, then the earliest;
no held-out number); the last checkpoint is the secondary rule. Method-against-method
differences are unpaired (each method's seeds resampled independently), checkpoints of one run
are paired by seed; bootstrap 95 % intervals, 10 000 resamples, seed 2026. Numbers go to
docs/studies/S7_results.json (the same bytes on every analysis of the same runs); with --figures
the pictures go to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core, so a BLAS library spreading a
# single process over every core would only make them fight. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from contextlib import closing  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from neurodrive.core.rng import make_rng  # noqa: E402
from neurodrive.experiment.baselines import make_baselines  # noqa: E402
from neurodrive.experiment.compare import (  # noqa: E402
    BUDGETS,
    Checkpoint,
    RunSeries,
    budget_table,
    run_series,
    select_checkpoint,
    selection_steps,
    step_hold_curve,
)
from neurodrive.experiment.config import load_config, parse_config, resolved  # noqa: E402
from neurodrive.experiment.db import DB_NAME, connect, run_folders, runs_of_study  # noqa: E402
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    save_dagger_dataset,
    train_dagger_run,
    train_ga_run,
    train_imitation_run,
    train_random_search_run,
)
from neurodrive.experiment.stats import bootstrap_median_difference, summarise  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.supervised.dagger import DaggerLearner  # noqa: E402
from neurodrive.learn.supervised.demos import DEFAULT_DATASETS_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S7_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CONFIGS = ROOT / "configs"

STUDY = "S7"
DATASET = "20261104-084617-expert-default"  # 6.1a: 39,338 expert frames on train_loop_01
SEEDS = tuple(range(10, 20))  # fresh: the training rule was found on seeds 0-9 (S5a, S5c)
RANDOM_SEEDS = tuple(range(10))  # the random-network baseline, as in every study
BUDGET_STEPS = 40_000_000  # Study S6's budget for the GA and random search
BOOTSTRAP_SEED = 2026
INF = math.inf

# name -> how to train it (``changes`` lists every difference from the shipped config).
ARMS: dict[str, dict[str, Any]] = {
    "imitation": dict(
        method="imitation",
        config=CONFIGS / "imitation.yaml",
        changes={"training.epochs": 300, "checkpoint_every": 3, "data.dataset": DATASET},
    ),
    "dagger": dict(
        method="dagger",
        config=CONFIGS / "dagger_wide.yaml",
        changes={"data.dataset": DATASET},
    ),
    "ga": dict(
        method="ga",
        config=CONFIGS / "ga.yaml",
        changes={"budget.units": None, "budget.env_steps": BUDGET_STEPS},
    ),
    "random_search": dict(
        method="random_search",
        config=CONFIGS / "random_search.yaml",
        changes={"budget.units": None, "budget.env_steps": BUDGET_STEPS},
    ),
}
TRAIN_ORDER = ("random_search", "ga", "imitation", "dagger")  # longest first
TEACHER_ARMS = ("imitation", "dagger")
EVOLUTION_ARMS = ("ga", "random_search")
HELDOUT_TRACKS = ("hairpins_01", "monza_ccw", "sweeper_01", "train_loop_01_mirror")
TRAINERS = {
    "imitation": train_imitation_run,
    "dagger": train_dagger_run,
    "ga": train_ga_run,
    "random_search": train_random_search_run,
}


def tag_of(arm: str, seed: int) -> str:
    return f"s7-{arm}-s{seed}"


def arm_of(tag: str) -> str | None:
    """The arm of a run tag ``s7-<arm>-s<seed>`` (None for anything else, e.g. a baseline)."""
    for arm in ARMS:
        prefix = f"s7-{arm}-s"
        if tag.startswith(prefix) and tag[len(prefix) :].isdigit():
            return arm
    return None


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_config(arm: str, seed: int):
    """The config of ``arm`` for ``seed``: the shipped YAML with exactly the arm's ``changes``
    (dotted keys), tag ``s7-<arm>-s<seed>``."""
    spec = ARMS[arm]
    data = resolved(load_config(spec["config"]))
    for key, value in spec["changes"].items():
        *path, last = key.split(".")
        section = data
        for part in path:
            section = section[part]
        section[last] = value
    return parse_config(data, seed=seed, tag=tag_of(arm, seed))


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S7 run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def _train_job(job: tuple[str, int, str, str]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, runs_dir = job
    unfinished = [
        p for s, p in study_runs(Path(runs_dir)).get(tag_of(arm, seed), []) if s != "completed"
    ]
    if unfinished:
        store = RunStore.open(unfinished[0])
        learner = learner_from_config(store.read_config(), datasets_dir=DEFAULT_DATASETS_DIR)
        resume(learner, store)
        if isinstance(learner, DaggerLearner):  # its frames are saved once the run has ended
            save_dagger_dataset(store, learner, DEFAULT_DATASETS_DIR)
    else:
        meta = {"sweep": sweep_id, "study": STUDY}
        kwargs = {"datasets_dir": DEFAULT_DATASETS_DIR} if arm in TEACHER_ARMS else {}
        store = TRAINERS[arm](study_config(arm, seed), runs_dir, extra_meta=meta, **kwargs).store
    metrics = store.read_metrics()
    last = metrics[-1]
    print(
        f"{datetime.now():%H:%M:%S} {arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, D {last['demo_frames_total']:,}, "
        f"{last['wall_clock_s'] / 60:.1f} min training",
        flush=True,
    )
    return store.path.name


def _baselines_job(runs_dir: str) -> list[str]:
    runs = make_baselines(runs_dir, seeds=RANDOM_SEEDS, study=STUDY)
    return [r.store.path.name for r in runs]


def train(runs_dir: Path, workers: int, arms: tuple[str, ...]) -> None:
    """Make the missing runs (and finish killed ones), several processes side by side. Every run
    depends only on its own config and seed, so running them together changes no number, only
    the wall-clock times."""
    found = study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = []
    for arm in (a for a in TRAIN_ORDER if a in arms):
        for seed in SEEDS:
            if any(s == "completed" for s, _ in found.get(tag_of(arm, seed), [])):
                continue
            jobs.append((arm, seed, f"{when}-{arm}-s7-{arm}", str(runs_dir)))
    have_baselines = any(
        s == "completed" and arm_of(tag) is None for tag, runs in found.items() for s, _ in runs
    )
    print(f"{len(jobs)} runs to make with {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        baselines = None if have_baselines else pool.submit(_baselines_job, str(runs_dir))
        list(pool.map(_train_job, jobs))
        if baselines is not None:
            print(f"baselines: {len(baselines.result())} runs", flush=True)


# ── reading the runs ────────────────────────────────────────────────────────────────────────


def find_runs(runs_dir: Path) -> dict[str, Any]:
    """S7's run folders by their ``study`` field: {arm: {seed: path}} and the baselines. Stops
    with a message when a run is missing, unfinished or repeated."""
    arms: dict[str, dict[int, list[Path]]] = {a: {} for a in ARMS}
    baselines: dict[str, dict[Any, list[Path]]] = {}
    for path in run_folders(runs_dir):
        store = RunStore.open(path)
        meta = store.read_meta()
        if meta.get("study") != STUDY:
            continue
        if meta["status"] != "completed":
            raise SystemExit(f"{path.name} is {meta['status']}; finish it (--train) first")
        seed = store.read_config().get("seed")
        arm = arm_of(meta["tag"])
        if arm is not None:
            arms[arm].setdefault(seed, []).append(path)
        else:
            baselines.setdefault(meta["method"], {}).setdefault(seed, []).append(path)
    for arm, by_seed in arms.items():
        if set(by_seed) != set(SEEDS) or any(len(p) > 1 for p in by_seed.values()):
            raise SystemExit(f"S7 needs exactly one {arm} run for each of seeds {list(SEEDS)}")
    wanted = {"random_network": set(RANDOM_SEEDS), "hand_neuron": {None}, "scripted_expert": {None}}
    for method, seeds in wanted.items():
        got = baselines.get(method, {})
        if set(got) != seeds or any(len(p) > 1 for p in got.values()):
            raise SystemExit(
                f"S7 needs exactly one {method} baseline for each of {sorted(seeds, key=str)}"
            )
    return {
        "arms": {a: {s: p[0] for s, p in sorted(by.items())} for a, by in arms.items()},
        "baselines": {m: {s: p[0] for s, p in by.items()} for m, by in baselines.items()},
    }


def experience(checkpoint: Checkpoint) -> float:
    """X = E + D: the car-steps the training had read by this checkpoint, whoever drove them.
    Teacher queries are not added: each labels a step that E already counts."""
    return checkpoint.budget["env_steps"] + checkpoint.budget["demo_frames"]


def x_lap(series: RunSeries) -> float:
    """X at the first examined checkpoint that finishes all 10 training-loop starts (T = 1);
    infinity when no checkpoint does."""
    for c in series.checkpoints:  # in unit order
        if c.exam["training_completion"] >= 1.0:
            return experience(c)
    return INF


def chosen(series: RunSeries) -> Checkpoint:
    """The checkpoint S7 reports (pre-registered, ADR-071 D3A): the one chosen on the training
    track by Compare methods' rule (highest training completion, then training median
    progress, then the earliest). It reads no held-out number."""
    return select_checkpoint(series, "training")


def with_experience(series: RunSeries) -> RunSeries:
    """``series`` with X added to every checkpoint's budgets (and the whole run's), so the
    step-hold curves of ``compare.py`` can be drawn against it."""
    checkpoints = tuple(
        Checkpoint(c.unit, {**c.budget, "experience": experience(c)}, c.exam, c.training_steps)
        for c in series.checkpoints
    )
    return RunSeries(
        series.run_id,
        series.method,
        series.group_id,
        series.seed,
        series.exam_version,
        checkpoints,
        series.native,
        series.total,
    )


def card_details(store: RunStore, unit: int) -> dict[str, Any]:
    """From one exam card: the training loop's median best lap (finished drives) and each
    held-out track's median progress and completion."""
    card = json.loads((store.path / "exams" / f"unit_{unit}.json").read_text(encoding="utf-8"))
    tracks = {
        t["track"]: {
            "progress": t["aggregate"]["progress_frac_median"],
            "completion": t["aggregate"]["completion_rate"],
        }
        for t in card["tracks"]
        if t["split"] == "heldout"
    }
    return {"training_lap_s": card["training"]["median_best_lap_s"], "tracks": tracks}


def checkpoint_record(store: RunStore, c: Checkpoint) -> dict[str, Any]:
    """One reported checkpoint: its unit, exam numbers, budgets, X and card details."""
    return {
        "unit": c.unit,
        "T": c.exam["training_completion"],
        "training_progress": c.exam["training_progress"],
        "P": c.exam["heldout_progress"],
        "C": c.exam["heldout_completion"],
        "crash": c.exam["heldout_crash"],
        "X": experience(c),
        "budget": {b: c.budget[b] for b in BUDGETS},
        **card_details(store, c.unit),
    }


def run_record(path: Path) -> dict[str, Any]:
    """What one run did: every examined checkpoint (budgets, X, exam numbers), the checkpoint
    the training rule chooses and the last one, X_lap, the selection steps and the totals."""
    store = RunStore.open(path)
    series = run_series(store)
    if series is None:
        raise SystemExit(f"{path.name} has no exam card")
    meta = store.read_meta()
    return {
        "run_id": series.run_id,
        "seed": series.seed,
        "series": series,
        "curve": [
            {"unit": c.unit, "X": experience(c), **c.budget, **c.exam} for c in series.checkpoints
        ],
        "rule": checkpoint_record(store, chosen(series)),
        "last": checkpoint_record(store, select_checkpoint(series, "last")),
        "x_lap": x_lap(series),
        "exams": len(series.checkpoints),
        "selection_steps": selection_steps(series, "training"),
        "total": series.run_total(),
        "exam_wall_clock_s": meta.get("exam_wall_clock_s"),
        "git_commit": meta.get("git_commit"),
        "git_dirty": meta.get("git_dirty"),
    }


# ── statistics and the hypotheses ───────────────────────────────────────────────────────────


def median_inf(values: list[float]) -> float:
    """The median of ``values``, where infinity (a run that never lapped) sorts above every
    number: the mean of the two middle values for an even count."""
    v = sorted(values)
    n = len(v)
    if n == 0:
        raise ValueError("no values")
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def band(values: list[float]) -> dict[str, float]:
    s = summarise(values)
    return {"median": s.median, "q1": s.q1, "q3": s.q3, "n": len(values)}


def unpaired(a: list[float], b: list[float], seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    """median(a) − median(b) with a bootstrap 95 % interval that resamples a and b
    independently (two methods' seeds are unrelated)."""
    i = bootstrap_median_difference(a, b, make_rng(seed), paired=False)
    return {
        "estimate": i.estimate,
        "ci": [i.low, i.high],
        "excludes_zero": i.low > 0 or i.high < 0,
    }


def paired(a: list[float], b: list[float], seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    """The median of the per-seed differences a[i] − b[i] (two checkpoints of the same run)
    with a bootstrap 95 % interval that resamples the seeds."""
    if len(a) != len(b):
        raise ValueError("a paired difference needs one value of each per seed")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    i = bootstrap_median_difference(diffs, [0.0] * len(diffs), make_rng(seed), paired=True)
    return {
        "per_seed": diffs,
        "estimate": i.estimate,
        "ci": [i.low, i.high],
        "excludes_zero": i.low > 0 or i.high < 0,
    }


def hypotheses(records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Every pre-registered rule (task 8.3 Brief) on ``records`` = {arm: [run record per seed]}.
    Each entry holds what it compared, the estimate and interval, and ``supported``."""

    def p(arm: str, at: str = "rule") -> list[float]:
        return [r[at]["P"] for r in records[arm]]

    def greater(a: str, b: str) -> dict[str, Any]:
        d = unpaired(p(a), p(b))
        return {"compares": f"median P({a}) - median P({b})", **d, "supported": d["ci"][0] > 0}

    out: dict[str, Any] = {}

    laps = {arm: sum(r["x_lap"] < INF for r in records[arm]) for arm in records}
    medians = {arm: median_inf([r["x_lap"] for r in records[arm]]) for arm in records}
    ratios = {
        f"{t}/{e}": (medians[t] / medians[e] if medians[e] not in (0, INF) else None)
        for t in TEACHER_ARMS
        for e in EVOLUTION_ARMS
    }
    out["X1"] = {
        "compares": "median X_lap of each teacher arm / median X_lap of each evolution arm",
        "seeds_lapping": laps,
        "median_x_lap": {a: (None if m == INF else m) for a, m in medians.items()},
        "ratios": ratios,
        "supported": all(n >= 8 for n in laps.values())
        and all(r is not None and r <= 0.1 for r in ratios.values()),
    }
    out["G1"] = greater("imitation", "ga")
    out["G2"] = greater("dagger", "ga")
    out["G3"] = greater("dagger", "imitation")
    g4 = unpaired(p("ga"), p("random_search"))
    out["G4"] = {
        "compares": "median P(ga) - median P(random_search)",
        **g4,
        "supported": not g4["excludes_zero"],
    }
    finishing = {arm: sum(r["rule"]["C"] > 0 for r in records[arm]) for arm in records}
    out["C1"] = {
        "compares": "seeds with held-out completion C > 0",
        "seeds_finishing": finishing,
        "supported": all(finishing[a] >= 5 for a in TEACHER_ARMS)
        and all(finishing[a] <= 2 for a in EVOLUTION_ARMS),
    }
    for name, arm in (("R1", "imitation"), ("R2", "ga")):
        d = paired(p(arm, "rule"), p(arm, "last"))
        out[name] = {
            "compares": f"paired P(rule) - P(last), {arm}",
            **d,
            "supported": d["ci"][0] > 0,
        }
    return out


# ── summaries, curves, baselines ────────────────────────────────────────────────────────────


def arm_summary(arm_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Median and IQR over the seeds of every reported number, at both checkpoints."""
    out: dict[str, Any] = {}
    for at in ("rule", "last"):
        rows = [r[at] for r in arm_records]
        part = {k: band([row[k] for row in rows]) for k in ("unit", "T", "P", "C", "crash", "X")}
        laps = [row["training_lap_s"] for row in rows if row["training_lap_s"] is not None]
        part["training_lap_s"] = band(laps) if laps else None
        part["tracks"] = {
            t: {
                "progress": band([row["tracks"][t]["progress"] for row in rows]),
                "completion": band([row["tracks"][t]["completion"] for row in rows]),
            }
            for t in HELDOUT_TRACKS
        }
        out[at] = part
    xs = [r["x_lap"] for r in arm_records]
    out["x_lap"] = {
        "median": None if median_inf(xs) == INF else median_inf(xs),
        "per_seed": [None if x == INF else x for x in xs],
        "seeds_lapping": sum(x < INF for x in xs),
    }
    out["exams"] = band([r["exams"] for r in arm_records])
    out["exam_wall_clock_s"] = band([r["exam_wall_clock_s"] or 0.0 for r in arm_records])
    series = [r["series"] for r in arm_records]
    reported = [chosen(s) for s in series]
    table = budget_table(series, reported, "training")
    out["budget"] = {
        "run": {b: _summary(s) for b, s in table.run.items()},
        "checkpoint": {b: _summary(s) for b, s in table.checkpoint.items()},
        "selection_steps": _summary(table.selection_steps),
        "unspent": table.unspent,
    }
    return out


def _summary(s) -> dict[str, float] | None:
    return None if s is None else {"median": s.median, "q1": s.q1, "q3": s.q3}


def curves(arm_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Step-hold curves (compare.step_hold_curve) of P and T against X, E and training time."""
    members = [with_experience(r["series"]) for r in arm_records]
    out: dict[str, Any] = {}
    for budget in ("experience", "env_steps", "wall_clock"):
        for metric in ("heldout_progress", "training_completion"):
            c = step_hold_curve(members, budget, metric)
            out[f"{metric}@{budget}"] = {
                "x": c.x,
                "median": c.median,
                "q1": c.q1,
                "q3": c.q3,
                "flat": c.flat,
            }
    return out


def baseline_values(found: dict[str, Any]) -> dict[str, Any]:
    """The baselines' exam numbers (their only card, unit 0)."""

    def card(path: Path) -> dict[str, float]:
        series = run_series(RunStore.open(path))
        assert series is not None
        e = series.checkpoints[-1].exam
        return {
            "T": e["training_completion"],
            "P": e["heldout_progress"],
            "C": e["heldout_completion"],
        }

    b = found["baselines"]
    random = [card(b["random_network"][s]) for s in RANDOM_SEEDS]
    return {
        "random_network": {k: band([r[k] for r in random]) for k in ("T", "P", "C")},
        "hand_neuron": card(b["hand_neuron"][None]),
        "scripted_expert": card(b["scripted_expert"][None]),
        "run_ids": sorted(p.name for by in b.values() for p in by.values()),
    }


def database_check(runs_dir: Path, ids: list[str]) -> dict[str, Any]:
    """Does the SQLite mirror list exactly the S7 run folders?"""
    with closing(connect(runs_dir / DB_NAME)) as db:
        listed = sorted(runs_of_study(db, STUDY))
    return {"listed": len(listed), "folders": len(ids), "same": listed == sorted(ids)}


def _finite(value: Any) -> Any:
    """JSON has no infinity: a run that never lapped is written as null."""
    if isinstance(value, float) and math.isinf(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Read every S7 run, test the hypotheses and write ``S7_results.json``."""
    found = find_runs(runs_dir)
    records = {arm: [run_record(found["arms"][arm][s]) for s in SEEDS] for arm in ARMS}
    ids = sorted(r["run_id"] for rs in records.values() for r in rs)
    baselines = baseline_values(found)
    commits = sorted({(r["git_commit"], r["git_dirty"]) for rs in records.values() for r in rs})
    made = {
        "study": STUDY,
        "design": {
            "seeds": list(SEEDS),
            "dataset": DATASET,
            "budget_env_steps": BUDGET_STEPS,
            "arms": {
                a: {
                    "method": s["method"],
                    "config": s["config"].relative_to(ROOT).as_posix(),
                    "changes": s["changes"],
                }
                for a, s in ARMS.items()
            },
            "checkpoint_rule": "training: highest T, then training median progress, earliest",
            "bootstrap": {"resamples": 10_000, "seed": BOOTSTRAP_SEED},
        },
        "hypotheses": hypotheses(records),
        "arms": {a: arm_summary(records[a]) for a in ARMS},
        "per_seed": {
            a: [
                {
                    k: r[k]
                    for k in (
                        "run_id",
                        "seed",
                        "rule",
                        "last",
                        "x_lap",
                        "exams",
                        "selection_steps",
                        "total",
                    )
                }
                for r in records[a]
            ]
            for a in ARMS
        },
        "curves": {a: curves(records[a]) for a in ARMS},
        "baselines": baselines,
        "run_ids": ids,
        # the short commit, as S4 and S5a store it: a 40-digit hex string reads as a secret to
        # the detect-secrets hook
        "made_from": [{"git_commit": c and c[:7], "git_dirty": d} for c, d in commits],
        "database": database_check(runs_dir, ids + baselines["run_ids"]),
    }
    made = _finite(made)
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    print(f"S7: {len(made['run_ids'])} runs; written to {RESULTS_FILE.relative_to(ROOT)}")
    for arm, s in made["arms"].items():
        r = s["rule"]
        print(
            f"  {arm:14s} rule: P {r['P']['median']:.3f} [{r['P']['q1']:.3f}, {r['P']['q3']:.3f}]"
            f"  C {r['C']['median']:.3f}  T {r['T']['median']:.2f}  unit {r['unit']['median']:.0f}"
            f" | last: P {s['last']['P']['median']:.3f} | X_lap {s['x_lap']['median']}"
            f" ({s['x_lap']['seeds_lapping']}/10) | exams {s['exams']['median']:.0f}"
        )
    for name, h in made["hypotheses"].items():
        extra = f" {h['estimate']:+.3f} [{h['ci'][0]:+.3f}, {h['ci'][1]:+.3f}]" if "ci" in h else ""
        print(f"  {name}: {'supported' if h['supported'] else 'not supported'}{extra}")


# ── figures ─────────────────────────────────────────────────────────────────────────────────

# The reference categorical palette, slots 1-4 in fixed order (validated: CVD and normal-vision
# separation pass; below 3:1 against white, so every series is also labelled directly).
COLOURS = {"imitation": "#257de0", "dagger": "#f47230", "ga": "#00b894", "random_search": "#f2a600"}
NAMES = {
    "imitation": "imitation",
    "dagger": "DAgger-wide",
    "ga": "GA",
    "random_search": "random search",
}
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def draw_figures(made: dict[str, Any]) -> None:
    """S7_seeds.png (X_lap and held-out P per seed) and S7_curves.png (held-out P against
    experience and training time)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    arms = list(ARMS)
    rows = {a: len(arms) - 1 - i for i, a in enumerate(arms)}

    # 1. Per seed: experience to lap, and held-out progress at the rule's checkpoint.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    finite = [x for a in arms for x in made["arms"][a]["x_lap"]["per_seed"] if x is not None]
    never_at = max(finite) * 3 if finite else 1e8
    for a in arms:
        xs = made["arms"][a]["x_lap"]["per_seed"]
        y = rows[a]
        ax1.scatter(
            [x if x is not None else never_at for x in xs],
            [y] * len(xs),
            s=36,
            color=COLOURS[a],
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
        )
        m = made["arms"][a]["x_lap"]["median"]
        if m is not None:
            ax1.plot([m, m], [y - 0.3, y + 0.3], color=INK, linewidth=2, zorder=4)
        ps = [r["rule"]["P"] for r in made["per_seed"][a]]
        ax2.scatter(
            ps, [y] * len(ps), s=36, color=COLOURS[a], edgecolor="white", linewidth=1.5, zorder=3
        )
        pm = made["arms"][a]["rule"]["P"]["median"]
        ax2.plot([pm, pm], [y - 0.3, y + 0.3], color=INK, linewidth=2, zorder=4)
    ax1.set_xscale("log")
    if any(x is None for a in arms for x in made["arms"][a]["x_lap"]["per_seed"]):
        ax1.axvline(never_at / 1.7, color=GRID, linewidth=1)
        ax1.text(never_at, len(arms) - 0.45, "never", ha="center", color=INK_2)
    ax1.set_xlabel("experience to lap X_lap (car-steps, log scale)")
    ax1.set_title("Experience until all 10 training starts finish", loc="left", color=INK)
    b = made["baselines"]
    refs = [
        ("random network", b["random_network"]["P"]["median"]),
        ("hand neuron", b["hand_neuron"]["P"]),
        ("expert", b["scripted_expert"]["P"]),
    ]
    for name, value in refs:  # the random network's line sits near 0, beside the hand neuron's
        ax2.axvline(value, color=INK_2, linestyle="--", linewidth=1, zorder=1)
        y = -0.45 if name == "random network" else len(arms) - 0.35
        ax2.text(value + 0.008, y, name, va="center", color=INK_2, fontsize=8)
    ax2.set_xlim(0, 1.02)
    ax2.set_xlabel("held-out median progress P (share of 2 laps)")
    ax2.set_title("Held-out progress at the rule's checkpoint", loc="left", color=INK)
    for ax in (ax1, ax2):
        ax.set_yticks([rows[a] for a in arms], [NAMES[a] for a in arms])
        ax.set_ylim(-0.6, len(arms) - 0.15)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.text(0.01, 0.01, "Dots: seeds 10-19. Bars: medians.", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES_DIR / "S7_seeds.png", dpi=150)
    plt.close(fig)

    # 2. Held-out progress (median and IQR over seeds, step-hold) against X and training time.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, budget, label in (
        (axes[0], "experience", "experience X = E + D (car-steps, log scale)"),
        (axes[1], "wall_clock", "training time (s, log scale; exams left out)"),
    ):
        for a in arms:
            c = made["curves"][a][f"heldout_progress@{budget}"]
            pts = [
                (x, m, lo, hi)
                for x, m, lo, hi in zip(c["x"], c["median"], c["q1"], c["q3"], strict=True)
                if x > 0
            ]
            if not pts:
                continue
            if len(pts) == 1 or len({p[0] for p in pts}) == 1:  # all checkpoints at one X
                x, m, lo, hi = pts[-1]
                rule = made["arms"][a]["rule"]["P"]
                ax.errorbar(
                    [x],
                    [rule["median"]],
                    yerr=[[rule["median"] - rule["q1"]], [rule["q3"] - rule["median"]]],
                    fmt="o",
                    color=COLOURS[a],
                    markersize=7,
                    capsize=3,
                    zorder=3,
                )
                ax.annotate(
                    f"{NAMES[a]} (rule's checkpoint)",
                    (x, rule["median"]),
                    xytext=(6, 4),
                    textcoords="offset points",
                    color=INK,
                    fontsize=8,
                )
                continue
            xs, ms, los, his = zip(*pts, strict=True)
            ax.fill_between(xs, los, his, step="post", color=COLOURS[a], alpha=0.15, linewidth=0)
            ax.step(xs, ms, where="post", color=COLOURS[a], linewidth=2, label=NAMES[a])
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("held-out median progress P")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("What each seed would score if training stopped there", loc="left", color=INK)
    handles = [plt.Line2D([], [], color=COLOURS[a], linewidth=2) for a in arms]
    for ax in axes:  # the line ends crowd together near P = 0.12: a legend, not end labels
        ax.legend(handles, [NAMES[a] for a in arms], frameon=False, loc="upper right")
    fig.text(
        0.01,
        0.01,
        "Lines: median of seeds 10-19; bands: IQR. Imitation reads all of its "
        "X in epoch 1, so on X it is one point.",
        color=INK_2,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES_DIR / "S7_curves.png", dpi=150)
    plt.close(fig)
    print(f"figures: {FIGURES_DIR.relative_to(ROOT)}/S7_seeds.png, S7_curves.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the missing runs first")
    parser.add_argument("--only-train", action="store_true", help="skip the analysis")
    parser.add_argument("--workers", type=int, default=11, help="training processes at once")
    parser.add_argument("--arms", default=",".join(ARMS), help="arms to train, comma-separated")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.train:
        train(runs_dir, args.workers, tuple(a for a in args.arms.split(",") if a))
    if args.only_train:
        return
    made = analyse(runs_dir)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
