"""Study S8a: Evolution Strategies against the genetic algorithm at an equal budget of
environment steps.

Run from the repository root:

    uv run python scripts/study_s8a.py --train --only-train --workers 11   # make the runs (~2 h)
    uv run python scripts/study_s8a.py                                     # analyse them (numbers)
    uv run --with matplotlib python scripts/study_s8a.py --figures         # also draw the figures

Design and hypotheses: the task 9A.3 Brief and ADR-075, written before any S8a run; the
write-up is docs/studies/S8a.md.

Three arms, the same driving network [7, 16, 16, 2] (tanh/tanh, Xavier), fresh seeds 20-29
each, every run with ``"study": "S8a"`` and tag ``s8a-<arm>-s<seed>``, each on 40 M
environment steps (no generation limit):

* ``es``: configs/es.yaml as shipped (N 50, sigma 0.05, antithetic pairs, centered ranks,
  Adam eta 0.05);
* ``es_lr02``: the same with Adam's learning rate 0.02 (the 9A.2 pilot's stability warning);
* ``ga``: configs/ga.yaml as shipped (N 50, elite 2, tournaments, crossover, mutation);
* the baselines, made again for S8a: random networks seeds 0-9, the hand-wired neuron, the
  expert. Random search is shown from Study S7 (seeds 10-19, the same config, budget and exam).

Per run, read exactly as Compare methods reads it (``experiment/compare.py``): every examined
checkpoint's exam numbers and budgets. E_lap is the environment steps at the first examined
checkpoint that finishes all 10 training-loop starts (infinity if none); it is compared on
log10, a run that never laps counting as 10 x the budget. The checkpoint reported is the one
chosen on the training track (Study S7's rule: highest training completion, then training
median progress, then the earliest; no held-out number); the last checkpoint is the secondary
rule. For ES also the centre's fitness per generation and its drop: the best centre's fitness
minus the median of the last 10 centres'. Method-against-method differences are unpaired; two
checkpoints of one run, and the two ES arms with the same seed (the same first centre and the
same nudges), are paired by seed; bootstrap 95 % intervals, 10 000 resamples, seed 2026.

The failure (a rule fixed before any run): the ES run with the largest drop (ties: the lowest
seed), its last checkpoint's worst training-loop drive driven again and read the way the
Network view reads it (``inspect_failure`` of scripts/study_s7_followup.py), and the same start
driven by its best centre. Numbers go to docs/studies/S8a_results.json (the same bytes on every
analysis of the same runs); with --figures the pictures go to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core, so a BLAS library spreading a
# single process over every core would only make them fight. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from contextlib import closing  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from statistics import median  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.car import CarParams  # noqa: E402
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
from neurodrive.experiment.racing_line import signed_curvature  # noqa: E402
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    train_es_run,
    train_ga_run,
)
from neurodrive.experiment.stats import summarise  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S8a_results.json"
S7_RESULTS_FILE = ROOT / "docs" / "studies" / "S7_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CONFIGS = ROOT / "configs"

STUDY = "S8a"
SEEDS = tuple(range(20, 30))  # fresh: S6 used 0-9, S7 10-19, the 9A.2 pilot 90-91
RANDOM_SEEDS = tuple(range(10))  # the random-network baseline, as in every study
BUDGET_STEPS = 40_000_000  # Study S6's and S7's budget
NEVER_LOG = math.log10(10 * BUDGET_STEPS)  # log10 E_lap of a run that never laps: 8.602
LAST_GENERATIONS = 10  # the drop: best centre minus the median of the last 10 centres
BOOTSTRAP_SEED = 2026
TRAINING_TRACK = "train_loop_01"
ROAD_BEFORE_END_M = 50.0  # the post hoc failure: the road this far before the end
INF = math.inf

_NO_LIMIT = {"budget.units": None, "budget.env_steps": BUDGET_STEPS}
# name -> how to train it (``changes`` lists every difference from the shipped config).
ARMS: dict[str, dict[str, Any]] = {
    "es": dict(method="es", config=CONFIGS / "es.yaml", changes=dict(_NO_LIMIT)),
    "es_lr02": dict(
        method="es",
        config=CONFIGS / "es.yaml",
        changes={**_NO_LIMIT, "optimizer.learning_rate": 0.02},
    ),
    "ga": dict(method="ga", config=CONFIGS / "ga.yaml", changes=dict(_NO_LIMIT)),
}
TRAIN_ORDER = ("ga", "es", "es_lr02")
ES_ARMS = ("es", "es_lr02")
HELDOUT_TRACKS = ("hairpins_01", "monza_ccw", "sweeper_01", "train_loop_01_mirror")
TRAINERS = {"es": train_es_run, "es_lr02": train_es_run, "ga": train_ga_run}


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path (scripts/ is not a package): S7's
    statistics helpers and its follow-up's failure replay are reused unchanged."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tag_of(arm: str, seed: int) -> str:
    return f"s8a-{arm}-s{seed}"


def arm_of(tag: str) -> str | None:
    """The arm of a run tag ``s8a-<arm>-s<seed>`` (None for anything else, e.g. a baseline)."""
    for arm in ARMS:
        prefix = f"s8a-{arm}-s"
        if tag.startswith(prefix) and tag[len(prefix) :].isdigit():
            return arm
    return None


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_config(arm: str, seed: int):
    """The config of ``arm`` for ``seed``: the shipped YAML with exactly the arm's ``changes``
    (dotted keys), tag ``s8a-<arm>-s<seed>``."""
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
    """Every S8a run folder in ``runs_dir`` by tag: [(status, path), ...]."""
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
        resume(learner_from_config(store.read_config()), store)
    else:
        meta = {"sweep": sweep_id, "study": STUDY}
        store = TRAINERS[arm](study_config(arm, seed), runs_dir, extra_meta=meta).store
    metrics = store.read_metrics()
    last = metrics[-1]
    print(
        f"{datetime.now():%H:%M:%S} {arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, best fitness {last['best_fitness']:.3f}, "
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
            jobs.append((arm, seed, f"{when}-{ARMS[arm]['method']}-s8a-{arm}", str(runs_dir)))
    have_baselines = any(
        s == "completed" and arm_of(tag) is None for tag, runs in found.items() for s, _ in runs
    )
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs to make with {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        baselines = None if have_baselines else pool.submit(_baselines_job, str(runs_dir))
        list(pool.map(_train_job, jobs))
        if baselines is not None:
            print(f"baselines: {len(baselines.result())} runs", flush=True)
    print(f"{datetime.now():%H:%M:%S} training done", flush=True)


# ── reading the runs ────────────────────────────────────────────────────────────────────────


def find_runs(runs_dir: Path) -> dict[str, Any]:
    """S8a's run folders by their ``study`` field: {arm: {seed: path}} and the baselines. Stops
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
            raise SystemExit(f"S8a needs exactly one {arm} run for each of seeds {list(SEEDS)}")
    wanted = {"random_network": set(RANDOM_SEEDS), "hand_neuron": {None}, "scripted_expert": {None}}
    for method, seeds in wanted.items():
        got = baselines.get(method, {})
        if set(got) != seeds or any(len(p) > 1 for p in got.values()):
            raise SystemExit(
                f"S8a needs exactly one {method} baseline for each of {sorted(seeds, key=str)}"
            )
    return {
        "arms": {a: {s: p[0] for s, p in sorted(by.items())} for a, by in arms.items()},
        "baselines": {m: {s: p[0] for s, p in by.items()} for m, by in baselines.items()},
    }


def e_lap(series: RunSeries) -> float:
    """Environment steps at the first examined checkpoint that finishes all 10 training-loop
    starts (T = 1); infinity when no checkpoint does."""
    for c in series.checkpoints:  # in unit order
        if c.exam["training_completion"] >= 1.0:
            return c.budget["env_steps"]
    return INF


def log_e_lap(value: float) -> float:
    """log10 of E_lap; a run that never lapped counts as 10 x the budget (NEVER_LOG), above
    every run that lapped within it. Example: 3 M -> 6.477, never -> 8.602."""
    return NEVER_LOG if math.isinf(value) else math.log10(value)


def chosen(series: RunSeries) -> Checkpoint:
    """The checkpoint S8a reports (pre-registered, ADR-075 D3A, as S7): the one chosen on the
    training track (highest training completion, then training median progress, then the
    earliest). It reads no held-out number."""
    return select_checkpoint(series, "training")


def drop(centre_fitness: list[float], last: int = LAST_GENERATIONS) -> float:
    """How much of its best the ES centre has lost by the end: max F_c minus the median of the
    last ``last`` generations' F_c. Example: best 1.2, last ten with median 0.4 -> 0.8."""
    if not centre_fitness:
        raise ValueError("no generations")
    return max(centre_fitness) - median(centre_fitness[-last:])


def centre_history(store: RunStore) -> dict[str, Any]:
    """An ES run's centre generation by generation (its own metric, fitness): F_c, the best
    centre F* and its generation, the drop, and |theta| at the first and last generation."""
    metrics = store.read_metrics()
    f = [float(m["centre_fitness"]) for m in metrics]
    best = max(f)
    return {
        "unit": [int(m["unit"]) for m in metrics],
        "centre_fitness": f,
        "best": best,
        "best_unit": int(metrics[f.index(best)]["unit"]),
        "last10_median": median(f[-LAST_GENERATIONS:]),
        "drop": drop(f),
        "theta_norm_first": float(metrics[0]["theta_norm"]),
        "theta_norm_last": float(metrics[-1]["theta_norm"]),
        "centre_finished_last": int(metrics[-1]["centre_finished"]),
    }


def native_history(store: RunStore) -> dict[str, Any]:
    """The run's own metric per generation (best fitness so far), for its own panel."""
    metrics = store.read_metrics()
    return {
        "unit": [int(m["unit"]) for m in metrics],
        "env_steps": [int(m["env_steps_total"]) for m in metrics],
        "best_fitness": [float(m["best_fitness"]) for m in metrics],
    }


def checkpoint_record(store: RunStore, c: Checkpoint) -> dict[str, Any]:
    """One reported checkpoint: its unit, exam numbers, budgets and card details."""
    return {
        "unit": c.unit,
        "T": c.exam["training_completion"],
        "training_progress": c.exam["training_progress"],
        "P": c.exam["heldout_progress"],
        "C": c.exam["heldout_completion"],
        "crash": c.exam["heldout_crash"],
        "E": c.budget["env_steps"],
        "budget": {b: c.budget[b] for b in BUDGETS},
        **script("study_s7").card_details(store, c.unit),
    }


def run_record(path: Path) -> dict[str, Any]:
    """What one run did: every examined checkpoint (budgets, exam numbers), the checkpoint the
    training rule chooses and the last one, E_lap, the selection steps, the totals, and for ES
    the centre's history."""
    store = RunStore.open(path)
    series = run_series(store)
    if series is None:
        raise SystemExit(f"{path.name} has no exam card")
    meta = store.read_meta()
    out = {
        "run_id": series.run_id,
        "seed": series.seed,
        "method": series.method,
        "series": series,
        "curve": [{"unit": c.unit, **c.budget, **c.exam} for c in series.checkpoints],
        "rule": checkpoint_record(store, chosen(series)),
        "last": checkpoint_record(store, select_checkpoint(series, "last")),
        "e_lap": e_lap(series),
        "exams": len(series.checkpoints),
        "selection_steps": selection_steps(series, "training"),
        "total": series.run_total(),
        "generations": len(store.read_metrics()),
        "native": native_history(store),
        "exam_wall_clock_s": meta.get("exam_wall_clock_s"),
        "git_commit": meta.get("git_commit"),
        "git_dirty": meta.get("git_dirty"),
    }
    if series.method == "es":
        out["centre"] = centre_history(store)
    return out


# ── the hypotheses ──────────────────────────────────────────────────────────────────────────


def unpaired(a: list[float], b: list[float]) -> dict[str, Any]:
    """median(a) − median(b), each arm's seeds resampled on their own (S7's helper)."""
    return script("study_s7").unpaired(a, b, seed=BOOTSTRAP_SEED)


def paired(a: list[float], b: list[float]) -> dict[str, Any]:
    """The median of the per-seed differences a[i] − b[i], the seeds resampled (S7's helper)."""
    return script("study_s7").paired(a, b, seed=BOOTSTRAP_SEED)


def by_seed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: r["seed"])


def hypotheses(records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Every pre-registered rule (task 9A.3 Brief, ADR-075) on ``records`` = {arm: [run record
    per seed]}. "ES" is the shipped arm ``es``. Each entry holds what it compared, the estimate
    and interval, and ``supported`` (the expected sign and an interval excluding 0)."""

    def at(arm: str, where: str, key: str) -> list[float]:
        return [r[where][key] for r in by_seed(records[arm])]

    out: dict[str, Any] = {}
    lap = {arm: [log_e_lap(r["e_lap"]) for r in records[arm]] for arm in ("es", "ga")}
    d = unpaired(lap["es"], lap["ga"])
    out["L1"] = {
        "compares": "median log10 E_lap(es) - median log10 E_lap(ga) (never = 10 x budget)",
        **d,
        "steps_ratio": 10 ** d["estimate"],
        "supported": d["ci"][1] < 0,
    }
    d = unpaired(at("ga", "last", "T"), at("es", "last", "T"))
    out["Q1"] = {
        "compares": "median T_last(ga) - median T_last(es)",
        **d,
        "supported": d["ci"][0] > 0,
    }
    d = unpaired(at("es", "rule", "P"), at("ga", "rule", "P"))
    out["G1"] = {"compares": "median P(es) - median P(ga), rule", **d, "supported": d["ci"][0] > 0}
    for name, arm in (("R1", "es"), ("R2", "ga")):
        d = paired(at(arm, "rule", "P"), at(arm, "last", "P"))
        out[name] = {
            "compares": f"paired P(rule) - P(last), {arm}",
            **d,
            "supported": d["ci"][0] > 0,
        }
    big, small = by_seed(records["es"]), by_seed(records["es_lr02"])
    if [r["seed"] for r in big] != [r["seed"] for r in small]:
        raise ValueError("E1 pairs the two ES arms by seed: they need the same seeds")
    d = paired([r["centre"]["drop"] for r in big], [r["centre"]["drop"] for r in small])
    out["E1"] = {
        "compares": "paired drop(es) - drop(es_lr02), drop = best centre - median of last 10",
        **d,
        "supported": d["ci"][0] > 0,
    }
    return out


# ── summaries, curves, baselines, the failure ───────────────────────────────────────────────


def band(values: list[float]) -> dict[str, float]:
    s = summarise(values)
    return {"median": s.median, "q1": s.q1, "q3": s.q3, "n": len(values)}


def _summary(s) -> dict[str, float] | None:
    return None if s is None else {"median": s.median, "q1": s.q1, "q3": s.q3}


def arm_summary(arm_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Median and IQR over the seeds of every reported number, at both checkpoints."""
    out: dict[str, Any] = {}
    for where in ("rule", "last"):
        rows = [r[where] for r in arm_records]
        part = {k: band([row[k] for row in rows]) for k in ("unit", "T", "P", "C", "crash", "E")}
        laps = [row["training_lap_s"] for row in rows if row["training_lap_s"] is not None]
        part["training_lap_s"] = band(laps) if laps else None
        part["training_lap_seeds"] = len(laps)
        part["tracks"] = {
            t: {
                "progress": band([row["tracks"][t]["progress"] for row in rows]),
                "completion": band([row["tracks"][t]["completion"] for row in rows]),
            }
            for t in HELDOUT_TRACKS
        }
        out[where] = part
    xs = [r["e_lap"] for r in arm_records]
    median_inf = script("study_s7").median_inf
    out["e_lap"] = {
        "median": None if median_inf(xs) == INF else median_inf(xs),
        "per_seed": [None if x == INF else x for x in xs],
        "seeds_lapping": sum(x < INF for x in xs),
        "log10": band([log_e_lap(x) for x in xs]),
    }
    out["exams"] = band([r["exams"] for r in arm_records])
    out["generations"] = band([r["generations"] for r in arm_records])
    out["exam_wall_clock_s"] = band([r["exam_wall_clock_s"] or 0.0 for r in arm_records])
    out["seeds_T1_at_last"] = sum(r["last"]["T"] >= 1.0 for r in arm_records)
    series = [r["series"] for r in arm_records]
    table = budget_table(series, [chosen(s) for s in series], "training")
    out["budget"] = {
        "run": {b: _summary(s) for b, s in table.run.items()},
        "checkpoint": {b: _summary(s) for b, s in table.checkpoint.items()},
        "selection_steps": _summary(table.selection_steps),
        "unspent": table.unspent,
    }
    if all("centre" in r for r in arm_records):
        c = [r["centre"] for r in arm_records]
        out["centre"] = {
            k: band([x[k] for x in c])
            for k in (
                "best",
                "best_unit",
                "last10_median",
                "drop",
                "theta_norm_first",
                "theta_norm_last",
            )
        }
        out["centre"]["seeds_centre_finishing_all_at_last"] = sum(
            x["centre_finished_last"] >= 10 for x in c
        )
    return out


def curves(arm_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Step-hold curves (compare.step_hold_curve) of P and T against E and training time."""
    members = [r["series"] for r in arm_records]
    out: dict[str, Any] = {}
    for budget in ("env_steps", "wall_clock"):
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


def random_search_reference() -> dict[str, Any]:
    """Random search from Study S7 (seeds 10-19, configs/random_search.yaml, 40 M environment
    steps, exam v1): other seeds, shown as a baseline only (ADR-075 D5A)."""
    s7 = json.loads(S7_RESULTS_FILE.read_text(encoding="utf-8"))
    rs = s7["arms"]["random_search"]
    return {
        "source": "docs/studies/S7_results.json, arm random_search, seeds 10-19",
        "e_lap_median": rs["x_lap"]["median"],  # X = E for random search (no teacher)
        "seeds_lapping": rs["x_lap"]["seeds_lapping"],
        "rule": {k: rs["rule"][k] for k in ("T", "P", "C")},
        "last": {k: rs["last"][k] for k in ("T", "P", "C")},
    }


def pick_failure(es_records: list[dict[str, Any]]) -> dict[str, Any]:
    """The ES run with the largest drop (ties: the lowest seed): the failure rule fixed in the
    task 9A.3 Brief before any run."""
    r = min(es_records, key=lambda r: (-r["centre"]["drop"], r["seed"]))
    return {
        "seed": r["seed"],
        "run_id": r["run_id"],
        "drop": r["centre"]["drop"],
        "last_unit": r["last"]["unit"],
        "best_unit": r["centre"]["best_unit"],
    }


def failure(runs_dir: Path, es_records: list[dict[str, Any]]) -> dict[str, Any]:
    """The picked run's last checkpoint's worst training-loop drive, driven again and read at
    1 s, 0.5 s and 1 step before it ended (S7 follow-up's ``inspect_failure``), and the same
    start driven by its best centre."""
    follow = script("study_s7_followup")
    pick = pick_failure(es_records)
    last = follow.inspect_failure(runs_dir, pick["run_id"], pick["last_unit"], TRAINING_TRACK)
    drive = last.pop("_drive")
    last.pop("series")
    store = RunStore.open(runs_dir / pick["run_id"])
    best = follow.replay(
        store.load_checkpoint(pick["best_unit"]), TRAINING_TRACK, last["start_index"]
    )
    rec = next(r for r in es_records if r["run_id"] == pick["run_id"])
    centre = rec["centre"]
    return {
        "pick": pick,
        "last_checkpoint_drive": last,
        "best_centre_same_start": {
            k: best["episode"][k] for k in ("status", "steps", "progress_frac", "end_s_m")
        },
        "last_drive_end_s_m": float(drive["episode"]["end_s_m"]),
        "centre_fitness_around_best": {
            str(u): f
            for u, f in zip(centre["unit"], centre["centre_fitness"], strict=True)
            if abs(u - centre["best_unit"]) <= 5
        },
        "rule_unit": rec["rule"]["unit"],
        "T_rule": rec["rule"]["T"],
        "T_last": rec["last"]["T"],
    }


def heldout_failure(runs_dir: Path, es_records: list[dict[str, Any]]) -> dict[str, Any]:
    """**Post hoc** (chosen after the results were known, because the pre-stated pick's last
    checkpoint finishes every training start): in the same picked run, the held-out track whose
    median progress fell most from the rule's checkpoint to the last (ties: the track order of
    HELDOUT_TRACKS), its worst drive at the last checkpoint read like the pre-stated one, and
    the rule's checkpoint driven from the same start."""
    follow = script("study_s7_followup")
    pick = pick_failure(es_records)
    rec = next(r for r in es_records if r["run_id"] == pick["run_id"])
    falls = {
        t: rec["rule"]["tracks"][t]["progress"] - rec["last"]["tracks"][t]["progress"]
        for t in HELDOUT_TRACKS
    }
    track = max(HELDOUT_TRACKS, key=lambda t: (falls[t], -HELDOUT_TRACKS.index(t)))
    last = follow.inspect_failure(runs_dir, pick["run_id"], rec["last"]["unit"], track)
    drive = last.pop("_drive")
    last.pop("series")
    store = RunStore.open(runs_dir / pick["run_id"])
    rule = follow.replay(store.load_checkpoint(rec["rule"]["unit"]), track, last["start_index"])
    n = rule["steps"]
    # the road over the last ROAD_BEFORE_END_M before the end: its tightest radius and the
    # grip-limited speed there, sqrt(a_lat_max R) (sideways acceleration v^2 / R <= a_lat_max)
    road = drive["track"]
    kappa = signed_curvature(road)
    behind = (float(drive["episode"]["end_s_m"]) - road.s) % road.length <= ROAD_BEFORE_END_M
    at = int(np.flatnonzero(behind)[np.argmax(np.abs(kappa[behind]))])
    radius = 1.0 / max(abs(float(kappa[at])), 1e-9)
    return {
        "post_hoc": True,
        "run_id": pick["run_id"],
        "seed": pick["seed"],
        "falls": falls,
        "track": track,
        "last_unit": rec["last"]["unit"],
        "rule_unit": rec["rule"]["unit"],
        "last_checkpoint_drive": last,
        "rule_checkpoint_same_start": {
            **{k: rule["episode"][k] for k in ("status", "steps", "progress_frac", "end_s_m")},
            "mean_speed_mps": float(rule["v"][1 : n + 1].mean()),
            "max_speed_mps": float(rule["v"][: n + 1].max()),
        },
        "road_before_end": {
            "metres": ROAD_BEFORE_END_M,
            "tightest_at_s_m": float(road.s[at]),
            "radius_m": radius,
            "turns": "left" if kappa[at] > 0 else "right",
            "grip_speed_mps": math.sqrt(CarParams().a_lat_max * radius),
        },
        "training_lap_s": {
            "rule": rec["rule"]["training_lap_s"],
            "last": rec["last"]["training_lap_s"],
        },
    }


def centre_stability(records: dict[str, list[dict[str, Any]]], runs_dir: Path) -> dict[str, Any]:
    """**Post hoc** (the drop of the last 10 generations turned out small, while the centre's
    fitness swung during the runs): per ES run, the first generation whose centre finished all
    10 starts, how many later generations' centres did not, and the largest fall of the
    centre's fitness from one generation to the next."""
    out: dict[str, Any] = {}
    for arm in ES_ARMS:
        rows = []
        for r in by_seed(records[arm]):
            metrics = RunStore.open(runs_dir / r["run_id"]).read_metrics()
            f = [float(m["centre_fitness"]) for m in metrics]
            done = [int(m["centre_finished"]) >= 10 for m in metrics]
            first = next((i for i, d in enumerate(done) if d), None)
            later = done[first + 1 :] if first is not None else []
            rows.append(
                {
                    "seed": r["seed"],
                    "first_all_finish_unit": None if first is None else int(metrics[first]["unit"]),
                    "later_generations": len(later),
                    "later_not_all_finish": sum(not d for d in later),
                    "largest_fall": max(
                        (a - b for a, b in zip(f, f[1:], strict=False)), default=0.0
                    ),
                }
            )
        later = sum(x["later_generations"] for x in rows)
        out[arm] = {
            "per_seed": rows,
            "share_later_not_all_finish": (
                sum(x["later_not_all_finish"] for x in rows) / later if later else None
            ),
            "largest_fall": band([x["largest_fall"] for x in rows]),
        }
    return out


def never_lapped(records: dict[str, list[dict[str, Any]]], runs_dir: Path) -> list[dict]:
    """Every run whose E_lap is infinite: its generations, steps, best fitness at a few
    generations and the largest share of its scored drives that finished."""
    out = []
    for arm in ARMS:
        for r in by_seed(records[arm]):
            if r["e_lap"] < INF:
                continue
            metrics = RunStore.open(runs_dir / r["run_id"]).read_metrics()
            best = [float(m["best_fitness"]) for m in metrics]
            n = len(metrics)
            out.append(
                {
                    "arm": arm,
                    "seed": r["seed"],
                    "run_id": r["run_id"],
                    "generations": n,
                    "env_steps": int(metrics[-1]["env_steps_total"]),
                    "best_fitness_at": {str(u): best[u - 1] for u in (1, 10, 25, 50, n) if u <= n},
                    "max_finished_share": max(float(m.get("finished_share", 0)) for m in metrics),
                    "rule_unit": r["rule"]["unit"],
                    "T_rule": r["rule"]["T"],
                }
            )
    return out


def database_check(runs_dir: Path, ids: list[str]) -> dict[str, Any]:
    """Does the SQLite mirror list exactly the S8a run folders?"""
    with closing(connect(runs_dir / DB_NAME)) as db:
        listed = sorted(runs_of_study(db, STUDY))
    return {"listed": len(listed), "folders": len(ids), "same": listed == sorted(ids)}


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Read every S8a run, test the hypotheses and write ``S8a_results.json``."""
    found = find_runs(runs_dir)
    records = {arm: [run_record(found["arms"][arm][s]) for s in SEEDS] for arm in ARMS}
    ids = sorted(r["run_id"] for rs in records.values() for r in rs)
    baselines = script("study_s7").baseline_values(found)
    commits = sorted({(r["git_commit"], r["git_dirty"]) for rs in records.values() for r in rs})
    keep = ("run_id", "seed", "rule", "last", "e_lap", "exams", "selection_steps", "total")
    made = {
        "study": STUDY,
        "design": {
            "seeds": list(SEEDS),
            "budget_env_steps": BUDGET_STEPS,
            "never_log10": NEVER_LOG,
            "drop_last_generations": LAST_GENERATIONS,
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
                    **{k: r[k] for k in keep},
                    "generations": r["generations"],
                    **({"centre": r["centre"]} if "centre" in r else {}),
                    "native": r["native"],
                }
                for r in records[a]
            ]
            for a in ARMS
        },
        "curves": {a: curves(records[a]) for a in ARMS},
        "baselines": {**baselines, "random_search_s7": random_search_reference()},
        "failure": failure(runs_dir, records["es"]),
        "post_hoc_heldout_failure": heldout_failure(runs_dir, records["es"]),
        "post_hoc_centre_stability": centre_stability(records, runs_dir),
        "never_lapped": never_lapped(records, runs_dir),
        "run_ids": ids,
        # the short commit, as S4, S5a and S7 store it: a 40-digit hex string reads as a secret
        # to the detect-secrets hook
        "made_from": [{"git_commit": c and c[:7], "git_dirty": d} for c, d in commits],
        "database": database_check(runs_dir, ids + baselines["run_ids"]),
    }
    made = script("study_s7")._finite(made)
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    print(f"S8a: {len(made['run_ids'])} runs; written to {RESULTS_FILE.relative_to(ROOT)}")
    for arm, s in made["arms"].items():
        r, last, lap = s["rule"], s["last"], s["e_lap"]
        print(
            f"  {arm:8s} rule: P {r['P']['median']:.3f} [{r['P']['q1']:.3f}, {r['P']['q3']:.3f}]"
            f"  C {r['C']['median']:.3f}  T {r['T']['median']:.2f}  unit {r['unit']['median']:.0f}"
            f" | last: P {last['P']['median']:.3f} T {last['T']['median']:.2f}"
            f" | E_lap {lap['median']} ({lap['seeds_lapping']}/{lap['log10']['n']})"
            f" | generations {s['generations']['median']:.0f} | exams {s['exams']['median']:.0f}"
        )
        if "centre" in s:
            c = s["centre"]
            print(
                f"           centre: best {c['best']['median']:.3f}, last-10 median "
                f"{c['last10_median']['median']:.3f}, drop {c['drop']['median']:.3f}, |theta| "
                f"{c['theta_norm_first']['median']:.2f} -> {c['theta_norm_last']['median']:.2f}"
            )
    for name, h in made["hypotheses"].items():
        extra = f" {h['estimate']:+.3f} [{h['ci'][0]:+.3f}, {h['ci'][1]:+.3f}]"
        print(f"  {name}: {'supported' if h['supported'] else 'not supported'}{extra}")


# ── figures ─────────────────────────────────────────────────────────────────────────────────

# The reference categorical palette in fixed slot order (S7's: slot 3 for the GA); every series
# is also labelled directly, since the colours sit below 3:1 against white.
COLOURS = {"es": "#257de0", "es_lr02": "#f47230", "ga": "#00b894"}
NAMES = {"es": "ES (η 0.05)", "es_lr02": "ES (η 0.02)", "ga": "GA"}
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def draw_figures(made: dict[str, Any]) -> None:
    """S8a_seeds.png (E_lap and held-out P per seed), S8a_curves.png (T and P against
    environment steps) and S8a_native.png (each method's own fitness in its own panels)."""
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

    # 1. Per seed: steps to lap, and held-out progress at the rule's checkpoint.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.4))
    never_at = 10**NEVER_LOG
    for a in arms:
        xs = made["arms"][a]["e_lap"]["per_seed"]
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
        m = made["arms"][a]["e_lap"]["median"]
        if m is not None:
            ax1.plot([m, m], [y - 0.3, y + 0.3], color=INK, linewidth=2, zorder=4)
        ps = [r["rule"]["P"] for r in made["per_seed"][a]]
        ax2.scatter(
            ps, [y] * len(ps), s=36, color=COLOURS[a], edgecolor="white", linewidth=1.5, zorder=3
        )
        pm = made["arms"][a]["rule"]["P"]["median"]
        ax2.plot([pm, pm], [y - 0.3, y + 0.3], color=INK, linewidth=2, zorder=4)
    ax1.set_xscale("log")
    ax1.axvline(BUDGET_STEPS, color=INK_2, linestyle="--", linewidth=1, zorder=1)
    ax1.text(BUDGET_STEPS / 1.1, len(arms) - 0.4, "budget", ha="right", color=INK_2, fontsize=8)
    if any(x is None for a in arms for x in made["arms"][a]["e_lap"]["per_seed"]):
        ax1.text(never_at, len(arms) - 0.4, "never", ha="center", color=INK_2, fontsize=8)
    else:  # every seed lapped: end the axis just after the budget
        finite = [x for a in arms for x in made["arms"][a]["e_lap"]["per_seed"]]
        ax1.set_xlim(min(finite) / 1.5, BUDGET_STEPS * 1.5)
    ax1.set_xlabel("environment steps to lap, E_lap (log scale)")
    ax1.set_title("Steps until all 10 training starts finish", loc="left", color=INK)
    b = made["baselines"]
    refs = [
        ("hand neuron", b["hand_neuron"]["P"]),
        ("random search (S7)", b["random_search_s7"]["rule"]["P"]["median"]),
    ]
    for i, (name, value) in enumerate(refs):
        ax2.axvline(value, color=INK_2, linestyle="--", linewidth=1, zorder=1)
        ax2.text(
            value + 0.008, len(arms) - 0.35 - 0.3 * i, name, va="center", color=INK_2, fontsize=8
        )
    ax2.set_xlim(0, 1.02)
    ax2.set_xlabel("held-out median progress P (share of 2 laps)")
    ax2.set_title("Held-out progress at the rule's checkpoint", loc="left", color=INK)
    for ax in (ax1, ax2):
        ax.set_yticks([rows[a] for a in arms], [NAMES[a] for a in arms])
        ax.set_ylim(-0.6, len(arms) - 0.15)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.text(0.01, 0.01, "Dots: seeds 20-29. Bars: medians.", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "S8a_seeds.png", dpi=150)
    plt.close(fig)

    # 2. T and P (median and IQR over seeds, step-hold) against environment steps.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for ax, metric, label in (
        (axes[0], "training_completion", "training-loop completion T"),
        (axes[1], "heldout_progress", "held-out median progress P"),
    ):
        for a in arms:
            c = made["curves"][a][f"{metric}@env_steps"]
            pts = [
                (x, m, lo, hi)
                for x, m, lo, hi in zip(c["x"], c["median"], c["q1"], c["q3"], strict=True)
                if x > 0
            ]
            if not pts:
                continue
            xs, ms, los, his = zip(*pts, strict=True)
            ax.fill_between(xs, los, his, step="post", color=COLOURS[a], alpha=0.15, linewidth=0)
            ax.step(xs, ms, where="post", color=COLOURS[a], linewidth=2, label=NAMES[a])
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("environment steps E (log scale)")
        ax.set_ylabel(label)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_title("What each seed would score if training stopped there", loc="left", color=INK)
    fig.text(
        0.01,
        0.01,
        "Lines: median of seeds 20-29 (each seed's latest examined checkpoint); bands: IQR.",
        color=INK_2,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "S8a_curves.png", dpi=150)
    plt.close(fig)

    # 3. Each method's own fitness, in its own panels (never on a shared axis across methods):
    # ES's centre per generation against environment steps, and the GA's best so far.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, a in zip(axes, ("es", "es_lr02", "ga"), strict=True):
        for r in made["per_seed"][a]:
            n = r["native"]
            if a == "ga":
                ax.step(
                    n["env_steps"],
                    n["best_fitness"],
                    where="post",
                    color=COLOURS[a],
                    alpha=0.6,
                    linewidth=1,
                )
            else:
                ax.plot(
                    n["env_steps"],
                    r["centre"]["centre_fitness"],
                    color=COLOURS[a],
                    alpha=0.55,
                    linewidth=1,
                )
        ax.set_xscale("log")
        ax.set_xlabel("environment steps E (log scale)")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        what = "best network so far" if a == "ga" else "the centre, generation by generation"
        ax.set_title(f"{NAMES[a]}: {what}", loc="left", color=INK, fontsize=9)
    axes[0].set_ylabel("fitness on the 10 training starts\n(each method's own metric)")
    fig.text(
        0.01,
        0.01,
        "One line per seed (20-29). Fitness above 1 means every start finished (1 + time bonus).",
        color=INK_2,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "S8a_native.png", dpi=150)
    plt.close(fig)
    print(f"figures: {FIGURES_DIR.relative_to(ROOT)}/S8a_seeds.png, S8a_curves.png, S8a_native.png")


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
