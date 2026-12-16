"""Study S10: do hybrids beat their parts?

Run from the repository root:

    uv run python scripts/study_s10.py --train --only-train --workers 11   # make the runs (hours)
    uv run python scripts/study_s10.py                                     # analyse them (numbers)
    uv run --with matplotlib python scripts/study_s10.py --figures         # also draw the figures
    uv run --with matplotlib python scripts/study_s10.py --only-figures    # redraw from the JSON

Design and hypotheses: the task 11.4 Brief and ADR-091, written before any S10 run; the write-up is
docs/studies/S10.md.

Four hybrids, each a first stage whose network (or whose driving) feeds a second stage:
``imitation_ga``, ``imitation_ppo``, ``ga_ppo`` and ``ga_student`` (a fresh network copies the
GA's best one). Their parts: ``imitation``, ``ppo`` and ``ga``. Ten seeds k = 20-29 per arm; the
GA's runs are Study S8a's, reused. Second stages have seeds of their own (k + 100, 200 or 300), so
the two stages share no random numbers.

**Equal total experience.** X = car-steps driven + demonstration frames read, over *both* stages.
Every arm is read within X <= 10 M, and a second stage's budget is what the first one left.

**The checkpoint that represents a run** (D1): the highest T (share of the training loop's 10 exam
starts finished), then the most training progress, then the **fastest training lap**, then the
earliest. Without the lap a fine-tuned run is always represented by its untouched start, because
that already has the highest T and progress (ADR-089). The protocol's rule ("shipped") and the last
checkpoint are reported beside it.

**The verdict** (:func:`verdicts`): a hybrid beats its parts on a measure only if it beats *each*
of them with a bootstrap 95 % interval that excludes 0 (10 000 resamples, seed 2026). It is paired
by seed with the first stage it grew from, unpaired with the other part. Measures: log10 X30 (X at
the first checkpoint with T = 1 and a lap of at most 30 s; never = 10 x the budget), the training
lap L (92 s if no drive finishes) and the held-out progress P.

Numbers go to docs/studies/S10_results.json (the same bytes on every analysis of the same runs),
pictures to docs/studies/figures/ (``study_s10_figures.py``).
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait  # noqa: E402
from contextlib import closing  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.policies import MLPPolicy  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment.baselines import make_baselines  # noqa: E402
from neurodrive.experiment.compare import run_series  # noqa: E402
from neurodrive.experiment.config import load_config, parse_config, resolved  # noqa: E402
from neurodrive.experiment.db import DB_NAME, connect, run_folders, runs_of_study  # noqa: E402
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, EXAM_V1  # noqa: E402
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    train_ga_run,
    train_imitation_run,
    train_ppo_run,
)
from neurodrive.experiment.store import RunStore, _git_info  # noqa: E402
from neurodrive.experiment.teachers import network_teacher  # noqa: E402
from neurodrive.learn.hybrid.distill import record_network  # noqa: E402
from neurodrive.learn.supervised.demos import (  # noqa: E402
    DEFAULT_DATASETS_DIR,
    DemoDataset,
    find_dataset,
    save_dataset,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S10_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CONFIGS = ROOT / "configs"

STUDY = "S10"
GA_STUDY = "S8a"  # the GA part: its runs, the same seeds
SEEDS = tuple(range(20, 30))  # fresh: the checks behind the design used seeds 10-19
RANDOM_SEEDS = tuple(range(10))  # the random-network baseline, as in every study
BUDGET = 10_000_000  # X, both stages together
BOOTSTRAP_SEED = 2026
INF = math.inf
NEVER_LOG = math.log10(10 * BUDGET)  # log10 X of a run that never gets there: 8.0
FAST_LAP_S = 30.0  # X30: clearly faster than the scripted expert's 32.0 s
NO_LAP_S = 92.0  # L when no drive finished: the 2-lap time limit
LATE = 0.75  # "late" is the last quarter of the budget
FPS = 30  # physics steps per second
MOMENTS = (("one_second_before", FPS), ("half_second_before", FPS // 2), ("last_step", 1))
DATASET = "20261104-084617-expert-default"  # 39,338 expert frames, as in S7

_STEPS = {"budget.units": None}  # budget.env_steps is filled in per run (study_config)
# arm -> the shipped config, its changes, what is added to k for its seed, the arm it starts from.
# The order is the training order: first what others wait for, then the longest.
ARMS: dict[str, dict[str, Any]] = {
    "imitation": {
        "config": "imitation",
        "changes": {"training.epochs": 300, "checkpoint_every": 3, "data.dataset": DATASET},
        "offset": 0,
        "start": None,
    },
    "ppo": {"config": "ppo", "changes": _STEPS, "offset": 0, "start": None},
    "imitation_ppo": {
        "config": "ppo_finetune",
        "changes": _STEPS,
        "offset": 200,
        "start": "imitation",
    },
    "ga_ppo": {"config": "ppo_evolved", "changes": _STEPS, "offset": 300, "start": "ga"},
    "imitation_ga": {
        "config": "ga_finetune",
        "changes": _STEPS,
        "offset": 200,
        "start": "imitation",
    },
    "ga_student": {"config": "distill", "changes": {}, "offset": 100, "start": "ga"},
}
HYBRIDS = {  # hybrid -> (the first stage it grew from, its other part)
    "imitation_ga": ("imitation", "ga"),
    "imitation_ppo": ("imitation", "ppo"),
    "ga_ppo": ("ga", "ppo"),
    "ga_student": ("ga", "imitation"),
}
BY_EPOCH = ("imitation", "ga_student")  # arms whose X stands still while they train
RULES = ("lap", "shipped", "last")


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path (scripts/ is not a package): the
    statistics of S7 and the drive helpers of S9 and the S7 follow-up are reused unchanged."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── training ────────────────────────────────────────────────────────────────────────────────


def tag_of(arm: str, seed: int) -> str:
    """``seed`` is k, the first stage's seed, for a second stage too (whose own is k + 100, 200
    or 300): runs with the same k belong together."""
    return f"s10-{arm}-s{seed}"


def arm_of(tag: str) -> tuple[str, int] | None:
    """(arm, k) of a run tag, or None for anything else (a baseline)."""
    for arm in ARMS:
        prefix = f"s10-{arm}-s"
        if tag.startswith(prefix) and tag[len(prefix) :].isdigit():
            return arm, int(tag[len(prefix) :])
    return None


def study_config(arm: str, seed: int, start: str | None = None, spent: int = 0):
    """The config of ``arm`` for seed k: the shipped YAML with exactly the arm's ``changes``, the
    budget its first stage left (``spent`` of X is gone), and ``start``: the run it continues, or
    for a student the dataset it copies."""
    spec = ARMS[arm]
    data = resolved(load_config(CONFIGS / f"{spec['config']}.yaml"))
    changes = dict(spec["changes"])
    if "budget.units" in changes:
        changes["budget.env_steps"] = BUDGET - spent
    if start is not None:
        changes["data.dataset" if arm == "ga_student" else "pretrained.run"] = start
    for key, value in changes.items():
        *path, last = key.split(".")
        section = data
        for part in path:
            section = section[part]
        section[last] = value
    return parse_config(data, seed=seed + spec["offset"], tag=tag_of(arm, seed))


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S10 run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def ga_runs(runs_dir: Path) -> dict[int, Path]:
    """Study S8a's GA runs, {seed: path}; stops when one is missing, unfinished or repeated."""
    found: dict[int, list[Path]] = {}
    for path in run_folders(runs_dir):
        if "-ga-s8a-ga-s" not in path.name:
            continue
        store = RunStore.open(path)
        meta = store.read_meta()
        if meta.get("study") == GA_STUDY and meta["status"] == "completed":
            found.setdefault(store.read_config()["seed"], []).append(path)
    if set(found) != set(SEEDS) or any(len(p) > 1 for p in found.values()):
        raise SystemExit(f"S10 needs exactly one S8a GA run for each of seeds {list(SEEDS)}")
    return {s: found[s][0] for s in SEEDS}


def teacher_dataset(run: Path, seed: int) -> Path:
    """What the GA network this study reports for ``seed`` saw and did from the expert's starts:
    the recorded dataset, or a new recording if there is none."""
    tag = f"s10-s{seed}"
    try:
        return find_dataset(DEFAULT_DATASETS_DIR, f"network-{tag}")
    except FileNotFoundError:
        unit = pick(read_points(RunStore.open(run)), "lap")["unit"]
        teacher = network_teacher(run, unit)
        data = record_network(
            Track.from_json(DEFAULT_TRACKS_DIR / "train_loop_01.json"),
            teacher.network,
            teacher.source,
            start_fractions=EXAM_V1.start_fractions,
            lateral_offsets=EXAM_V1.lateral_offsets,
            random_starts=10,
            seed=0,
            target_laps=EXAM_V1.target_laps,
        )
        return save_dataset(data, DEFAULT_DATASETS_DIR, tag, provenance=_git_info())


def _train_job(job: tuple[str, int, str, str, str | None]) -> str:
    """Train (arm, k), or finish its killed run exactly where it stopped (``nd resume``).
    ``first`` is the first stage's run folder name."""
    arm, seed, sweep_id, folder, first = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(tag_of(arm, seed), []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config(), runs_dir=runs_dir), store)
    else:
        start, spent = first, 0
        if first is not None and arm == "ga_student":
            start = teacher_dataset(runs_dir / first, seed).name
        elif first is not None:
            spent = cost_of(network_teacher(runs_dir / first).source)
        config = study_config(arm, seed, start, spent)
        trainer = {"imitation": train_imitation_run, "ga": train_ga_run, "ppo": train_ppo_run}
        meta = {"sweep": sweep_id, "study": STUDY}
        store = trainer[config.method](config, runs_dir, extra_meta=meta).store
    metrics = store.read_metrics()
    last = metrics[-1]
    print(
        f"{datetime.now():%H:%M:%S} {arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, {last['wall_clock_s'] / 60:.1f} min training",
        flush=True,
    )
    return store.path.name


def _baselines_job(runs_dir: str) -> str:
    return f"{len(make_baselines(runs_dir, seeds=RANDOM_SEEDS, study=STUDY))} baselines"


def next_job(
    waiting: list[tuple[str, int]], first: dict[tuple[str, int], str]
) -> tuple[str, int] | None:
    """The first waiting (arm, k) whose first stage is there; None when all must still wait."""
    for arm, seed in waiting:
        start = ARMS[arm]["start"]
        if start is None or (start, seed) in first:
            return arm, seed
    return None


def train(runs_dir: Path, workers: int, arms: tuple[str, ...]) -> None:
    """Make the missing runs (and finish killed ones), several processes side by side; a second
    stage starts as soon as its first stage is done. Every run depends only on its own config,
    seed and start, so running them together changes no number, only the wall-clock times. A
    failed run is printed and the others go on."""
    found, when = study_runs(runs_dir), f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    first = {("ga", s): p.name for s, p in ga_runs(runs_dir).items()}  # what can be started from
    waiting: list[tuple[str, int]] = []
    for arm in ARMS:
        for seed in SEEDS:
            done = [p for s, p in found.get(tag_of(arm, seed), []) if s == "completed"]
            if done:
                first[arm, seed] = done[0].name
            elif arm in arms:
                waiting.append((arm, seed))
    have_baselines = any(arm_of(tag) is None for tag in found)
    print(f"{datetime.now():%H:%M:%S} {len(waiting)} runs, {workers} workers", flush=True)
    failed: list[tuple[str, int]] = []
    running: dict[Future[str], tuple[str, int]] = {}
    with ProcessPoolExecutor(workers) as pool:
        if not have_baselines:
            running[pool.submit(_baselines_job, str(runs_dir))] = ("baselines", 0)
        while waiting or running:
            while len(running) < workers and (job := next_job(waiting, first)) is not None:
                waiting.remove(job)
                arm, seed = job
                start = ARMS[arm]["start"]
                name = None if start is None else first[start, seed]
                args = (arm, seed, f"{when}-s10-{arm}", str(runs_dir), name)
                running[pool.submit(_train_job, args)] = job
            if not running:
                failed += waiting  # their first stage failed
                break
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                job = running.pop(future)
                if (error := future.exception()) is not None:
                    print(f"FAILED {job[0]} seed {job[1]}: {error!r}", flush=True)
                    failed.append(job)
                elif job[0] == "baselines":
                    print(future.result(), flush=True)
                else:
                    first[job] = future.result()
    if failed:
        raise SystemExit(f"{len(failed)} runs missing; run --train again to finish them")
    print(f"{datetime.now():%H:%M:%S} training done", flush=True)


# ── reading the runs ────────────────────────────────────────────────────────────────────────


def cost_of(source: dict[str, Any]) -> int:
    """X a first stage had spent when it handed its network over: its car-steps plus the frames
    it was shown (``source`` as ``network_teacher`` writes it)."""
    return int(source["cost"]["env_steps"] + source["cost"]["demo_frames"])


def read_points(store: RunStore, spent: int = 0) -> list[dict[str, Any]]:
    """Every examined checkpoint of one run within the budget, in order. ``spent``: the X its
    first stage had used. L is None when no training drive finished."""
    series = run_series(store)
    if series is None:
        raise SystemExit(f"{store.path.name} has no exam card")
    points: list[dict[str, Any]] = []
    read = 0
    for c in series.checkpoints:
        x = spent + c.budget["env_steps"] + c.budget["demo_frames"]
        if x > BUDGET:
            break
        read += c.training_steps
        points.append(
            {
                "unit": c.unit,
                "X": x,
                "T": c.exam["training_completion"],
                "G": c.exam["training_progress"],
                "L": store.load_exam(c.unit).training["median_best_lap_s"],
                "P": c.exam["heldout_progress"],
                "C": c.exam["heldout_completion"],
                "S": read,
                "wall_s": c.budget["wall_clock"],
            }
        )
    return points


def pick(points: list[dict[str, Any]], rule: str) -> dict[str, Any]:
    """The checkpoint that represents a run (module docstring). ``max`` keeps the first of equal
    keys and the points are in order, so a last tie goes to the earliest."""
    if rule == "last":
        return points[-1]
    if rule == "shipped":
        return max(points, key=lambda p: (p["T"], p["G"]))
    if rule != "lap":
        raise ValueError(f"unknown rule {rule!r}; valid: {', '.join(RULES)}")
    return max(points, key=lambda p: (p["T"], p["G"], -INF if p["L"] is None else -p["L"]))


def x30(points: list[dict[str, Any]]) -> float:
    """X at the first checkpoint that finishes all 10 training starts with a median best lap of
    at most 30 s; infinity if there is none within the budget."""
    for p in points:
        if p["T"] >= 1.0 and p["L"] is not None and p["L"] <= FAST_LAP_S:
            return float(p["X"])
    return INF


def late_t(points: list[dict[str, Any]], key: str = "X", end: float = BUDGET) -> float:
    """How steady a run is: T averaged over the last quarter of the budget, each checkpoint
    counting until the next one. ``key`` "unit" with the last epoch as ``end`` for an arm whose X
    stands still while it trains."""
    begin, total = LATE * end, 0.0
    for i, p in enumerate(points):
        until = points[i + 1][key] if i + 1 < len(points) else end
        total += p["T"] * max(0.0, min(until, end) - max(p[key], begin))
    return total / (end - begin)


def _lap(point: dict[str, Any]) -> dict[str, Any]:
    """``point`` with the 92 s limit as its lap when no drive finished."""
    return {**point, "L": NO_LAP_S if point["L"] is None else float(point["L"])}


def record(
    arm: str, seed: int, store: RunStore, source: dict[str, Any] | None, first: Path | None
) -> dict[str, Any]:
    """Everything the study reads from one run. ``source``: what its first stage handed over and
    what that cost; ``first``: that stage's run folder."""
    spent = 0 if source is None else cost_of(source)
    points = read_points(store, spent)
    meta, last = store.read_meta(), store.read_metrics()[-1]
    by_epoch = {"key": "unit", "end": float(points[-1]["unit"])} if arm in BY_EPOCH else {}
    out = {
        "arm": arm,
        "seed": seed,
        "own_seed": store.read_config()["seed"],
        "run_id": store.path.name,
        "points": points,
        **{rule: _lap(pick(points, rule)) for rule in RULES},
        "x30": x30(points),
        "late_T": late_t(points, **by_epoch),
        "spent_before": spent,
        "exams": len(points),
        "selection_steps": points[-1]["S"],
        "wall_s": points[-1]["wall_s"],
        "env_steps_total": last["env_steps_total"],
        "demo_frames_total": last["demo_frames_total"],
        "git": ((meta.get("git_commit") or "")[:7], meta.get("git_dirty")),
        "handed_over": None,
    }
    if source is not None and first is not None:
        before = read_points(RunStore.open(first))
        given = next(p for p in before if p["unit"] == source["unit"])
        out["handed_over"] = {**_lap(given), "run_id": source["run"]}
        out["first_stage_points"] = [p for p in before if p["unit"] <= source["unit"]]
        # the first stage's exams were read to choose what it hands over, and its time was spent
        out["selection_steps"] += before[-1]["S"]
        out["wall_s"] += given["wall_s"]
    return out


def find_runs(runs_dir: Path) -> dict[str, Any]:
    """S10's runs {arm: {k: path}}, S8a's GA runs as arm ``ga``, and the baselines. Stops with a
    message when one is missing, unfinished or repeated."""
    arms: dict[str, dict[int, list[Path]]] = {a: {} for a in ARMS}
    baselines: dict[str, dict[Any, list[Path]]] = {}
    for tag, runs in study_runs(runs_dir).items():
        for status, path in runs:
            if status != "completed":
                raise SystemExit(f"{path.name} is {status}; finish it (--train) first")
            known = arm_of(tag)
            if known is not None:
                arms[known[0]].setdefault(known[1], []).append(path)
            else:
                store = RunStore.open(path)
                by_seed = baselines.setdefault(store.read_meta()["method"], {})
                by_seed.setdefault(store.read_config().get("seed"), []).append(path)
    for arm, by in arms.items():
        if set(by) != set(SEEDS) or any(len(p) > 1 for p in by.values()):
            raise SystemExit(f"S10 needs exactly one {arm} run for each of seeds {list(SEEDS)}")
    wanted = {"random_network": set(RANDOM_SEEDS), "hand_neuron": {None}, "scripted_expert": {None}}
    for method, seeds in wanted.items():
        got = baselines.get(method, {})
        if set(got) != seeds or any(len(p) > 1 for p in got.values()):
            raise SystemExit(f"S10 needs exactly one {method} baseline for each seed")
    return {
        "arms": {
            "ga": ga_runs(runs_dir),
            **{a: {s: p[0] for s, p in sorted(by.items())} for a, by in arms.items()},
        },
        "baselines": {m: {s: p[0] for s, p in by.items()} for m, by in baselines.items()},
    }


def source_of(store: RunStore) -> dict[str, Any] | None:
    """What a run's first stage handed over: a pretrained network (``meta.json``), or for a
    student the teacher in its dataset; None for a run that starts from scratch."""
    found = store.read_meta().get("pretrained")
    if found is not None:
        return found
    dataset = (store.read_config().get("data") or {}).get("dataset")
    if dataset is None:
        return None
    teacher = DemoDataset.load(DEFAULT_DATASETS_DIR / dataset).meta["teacher"]
    return teacher["params"] if teacher["kind"] == "network" else None


def check_pairing(records: dict[str, list[dict[str, Any]]]) -> None:
    """Every hybrid of seed k must have grown from the first-stage run of the same k."""
    for hybrid, (first, _) in HYBRIDS.items():
        for h, f in zip(records[hybrid], records[first], strict=True):
            if h["seed"] != f["seed"] or h["handed_over"]["run_id"] != f["run_id"]:
                raise SystemExit(f"{h['run_id']} did not start from {f['run_id']}")


# ── the verdicts ────────────────────────────────────────────────────────────────────────────


def log_x(value: float) -> float:
    """log10 of an experience; "never" counts as 10 x the budget (8.0)."""
    return NEVER_LOG if math.isinf(value) else math.log10(value)


# measure -> (its value in a record under a checkpoint rule, +1 if higher is better else -1)
MEASURES = {
    "log10_x30": (lambda r, rule: log_x(r["x30"]), -1),
    "L": (lambda r, rule: r[rule]["L"], -1),
    "P": (lambda r, rule: r[rule]["P"], +1),
}


def values(rows: list[dict[str, Any]], measure: str, rule: str = "lap") -> list[float]:
    return [MEASURES[measure][0](r, rule) for r in rows]


def versus(
    hybrid: list[dict[str, Any]], part: list[dict[str, Any]], measure: str, rule: str, paired: bool
) -> dict[str, Any]:
    """Hybrid - part with its interval; ``better``: the whole interval is on the good side."""
    s7 = script("study_s7")
    compare = s7.paired if paired else s7.unpaired
    d = compare(values(hybrid, measure, rule), values(part, measure, rule), BOOTSTRAP_SEED)
    low, high = (MEASURES[measure][1] * v for v in d["ci"])  # positive = the hybrid is better
    return {"paired": paired, **d, "better": min(low, high) > 0, "worse": max(low, high) < 0}


def verdicts(records: dict[str, list[dict[str, Any]]], rule: str = "lap") -> dict[str, Any]:
    """Every hybrid on every measure: it ``beats_its_parts`` only if it is better than **both**."""
    out: dict[str, Any] = {}
    for hybrid, (first, other) in HYBRIDS.items():
        out[hybrid] = {}
        for measure in MEASURES:
            mine = records[hybrid]
            a = versus(mine, records[first], measure, rule, paired=True)
            b = versus(mine, records[other], measure, rule, paired=False)
            beats = a["better"] and b["better"]
            out[hybrid][measure] = {first: a, other: b, "beats_its_parts": beats}
    return out


def second_stage(records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Descriptive: what the second stage did to the network it was handed (reported checkpoint
    minus the handed-over one, paired by seed)."""
    s7 = script("study_s7")
    return {
        h: {
            m: s7.paired(
                [r["lap"][m] for r in records[h]],
                [r["handed_over"][m] for r in records[h]],
                BOOTSTRAP_SEED,
            )
            for m in ("L", "P")
        }
        for h in HYBRIDS
    }


def post_hoc(records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Looked at after the results were known, to explain them; no verdict rests on it.

    ``own_x30``: the second stage's own car-steps until the 30 s lap, without the first stage's
    (PPO alone: all of them). ``x30_with_exams``: X30 plus every exam drive read until then, the
    first stage's up to the network it handed over (``S`` is a running total). ``lost_all``: the
    seeds whose second stage had a checkpoint that finished none of the 10 training starts
    before its 30 s lap. Differences are log10, against PPO from random weights, unpaired."""
    s7 = script("study_s7")
    out: dict[str, Any] = {}
    for arm in ("ppo", "imitation_ppo", "ga_ppo", "imitation_ga"):
        own, read, lost = [], [], 0
        for r in records[arm]:
            at = r["x30"]
            before = [p for p in r["points"] if p["X"] <= at]
            given = r["handed_over"]
            own.append(at - r["spent_before"])
            read.append(at + before[-1]["S"] + (given["S"] if given else 0))
            lost += given is not None and any(p["T"] == 0.0 for p in before)
        out[arm] = {
            "own_x30": {"median": s7.median_inf(own), "per_seed": own},
            "x30_with_exams": {"median": s7.median_inf(read), "per_seed": read},
            "lost_all": lost,
        }
    for arm in ("imitation_ppo", "ga_ppo"):
        for k in ("own_x30", "x30_with_exams"):
            mine, ppo = (
                [NEVER_LOG if x == INF else math.log10(x) for x in out[a][k]["per_seed"]]
                for a in (arm, "ppo")
            )
            out[arm][k]["log10_vs_ppo"] = s7.unpaired(mine, ppo, BOOTSTRAP_SEED)
    return out


def arm_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Median and IQR over the seeds of every reported number."""
    s7 = script("study_s7")
    out: dict[str, Any] = {
        rule: {k: s7.band([r[rule][k] for r in rows]) for k in ("unit", "X", "T", "L", "P", "C")}
        for rule in RULES
    }
    xs = [r["x30"] for r in rows]
    out["x30"] = {
        "median": s7.median_inf(xs),
        "seeds": sum(x < INF for x in xs),
        "per_seed": xs,
    }
    for name in (
        *("late_T", "exams", "selection_steps", "wall_s"),
        *("spent_before", "env_steps_total", "demo_frames_total"),
    ):
        out[name] = s7.band([r[name] for r in rows])
    return out


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The rule written before the runs: the hybrid run whose reported checkpoint lost the most
    held-out progress against the network its first stage handed over (ties: the lowest seed,
    then the order of HYBRIDS). ``lost`` <= 0 means no run lost any."""
    rows = [r for h in HYBRIDS for r in records[h]]
    worst = max(rows, key=lambda r: (r["handed_over"]["P"] - r["lap"]["P"], -r["seed"]))
    return {
        "arm": worst["arm"],
        "seed": worst["seed"],
        "run_id": worst["run_id"],
        "unit": worst["lap"]["unit"],
        "from_run": worst["handed_over"]["run_id"],
        "from_unit": worst["handed_over"]["unit"],
        "lost": worst["handed_over"]["P"] - worst["lap"]["P"],
    }


def pick_drive(
    before: dict[str, Any], after: dict[str, Any], lost: float
) -> tuple[str, dict[str, Any]]:
    """The held-out drive to look at, from the two exam cards: the start on which the reported
    network got the least far compared with the handed-over one (ties: the exam's order). If
    nothing was lost: the reported network's held-out drive that ended earliest."""
    if lost <= 0:
        return script("study_s9").earliest_heldout(after)
    drives = [
        (b["track"], old["progress_frac"] - new["progress_frac"], new)
        for b, a in zip(before["tracks"], after["tracks"], strict=True)
        if b["split"] == "heldout"
        for old, new in zip(b["episodes"], a["episodes"], strict=True)
    ]
    track, _, drive = max(drives, key=lambda d: d[1])
    return track, drive


def failure_drives(runs_dir: Path, f: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The same held-out start driven by the handed-over network and by the reported one."""
    s9 = script("study_s9")
    track = s9.load_track(f["track"])
    return {
        who: s9.labelled_drive(
            MLPPolicy(RunStore.open(runs_dir / run).load_checkpoint(unit)), track, f["start_index"]
        )
        for who, run, unit in (
            ("before", f["from_run"], f["from_unit"]),
            ("after", f["run_id"], f["unit"]),
        )
    }


def failure(runs_dir: Path, records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The picked failure, both networks from the same start, read at 1 s, 0.5 s and 1 step
    before the reported network's drive ended, as the linked views show it."""
    s9, follow = script("study_s9"), script("study_s7_followup")
    f = pick_failure(records)
    units = {"before": f["from_unit"], "after": f["unit"]}
    stores = {
        "before": RunStore.open(runs_dir / f["from_run"]),
        "after": RunStore.open(runs_dir / f["run_id"]),
    }
    cards = {who: s9.read_exam_card(stores[who], units[who]) for who in stores}
    name, worst = pick_drive(cards["before"], cards["after"], f["lost"])
    f |= {"track": name, "start_index": int(worst["start_index"])}
    drives = failure_drives(runs_dir, f)
    end = drives["after"]["steps"]

    def moment(who: str, t: int) -> dict[str, Any] | None:
        d = drives[who]
        if t >= d["steps"]:
            return None
        obs = d["observation"][t]
        return {
            "step": t,
            "time_s": round(t / FPS, 2),
            "progress_m": round(float(d["progress_m"][t]), 1),
            "rays_m": [round(float(o) * 50.0, 1) for o in obs[:5]],
            "speed_mps": round(float(d["v"][t]), 2),
            "heading_error_deg": round(float(obs[6]) * 180.0, 1),
            "action": [round(float(a), 3) for a in d["action"][t]],
            "expert_label": [round(float(a), 3) for a in d["label"][t]],
            "network_view": follow.network_reading(stores[who].load_checkpoint(units[who]), obs),
        }

    def summary(d: dict[str, Any]) -> dict[str, Any]:
        n = d["steps"]
        return {
            **{k: d["episode"][k] for k in ("status", "steps", "progress_frac", "best_lap_s")},
            "mean_speed": round(float(np.mean(d["v"][1 : n + 1])), 2),
            "mean_abs_steer": round(float(np.mean(np.abs(d["action"][:, 0]))), 3),
            "braking_share": round(float(np.mean(d["action"][:, 1] < 0.0)), 3),
            "expert_would_brake_share": round(float(np.mean(d["label"][:, 1] < 0.0)), 3),
        }

    def on_card(who: str) -> bool:
        part = next(t for t in cards[who]["tracks"] if t["track"] == name)
        seen = part["episodes"][f["start_index"]]
        return all(drives[who]["episode"][k] == seen[k] for k in ("status", "steps"))

    return {
        **f,
        "start_s0_m": round(float(worst["start_s0_m"]), 1),
        "start_lateral_m": worst["start_lateral_m"],
        "same_as_the_cards": {who: on_card(who) for who in drives},
        "end_s_m": round(float(worst["end_s_m"]), 1),
        "end": follow.where_on_track(s9.load_track(name), float(worst["end_s_m"])),
        "drives": {who: summary(d) for who, d in drives.items()},
        "moments": {
            label: {who: moment(who, max(0, end - back)) for who in drives}
            for label, back in MOMENTS
        },
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def database_check(runs_dir: Path, ids: list[str]) -> dict[str, Any]:
    """Does the SQLite mirror list exactly the S10 run folders?"""
    with closing(connect(runs_dir / DB_NAME)) as db:
        listed = sorted(runs_of_study(db, STUDY))
    return {"listed": len(listed), "folders": len(ids), "same": listed == sorted(ids)}


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Read every run, give the verdicts, replay the failure and write ``S10_results.json``."""
    s7 = script("study_s7")
    found = find_runs(runs_dir)
    records: dict[str, list[dict[str, Any]]] = {}
    for arm, by_seed in found["arms"].items():
        records[arm] = []
        for seed in SEEDS:
            store = RunStore.open(by_seed[seed])
            source = source_of(store)
            first = None if source is None else runs_dir / source["run"]
            records[arm].append(record(arm, seed, store, source, first))
    check_pairing(records)
    baselines = s7.baseline_values(found)
    made_here = [r for a, rs in records.items() if a != "ga" for r in rs]
    ids = sorted(r["run_id"] for r in made_here)
    made = {
        "study": STUDY,
        "design": {
            "seeds": list(SEEDS),
            "budget_x": BUDGET,
            "arms": ARMS,
            "hybrids": {h: {"first_stage": a, "other_part": b} for h, (a, b) in HYBRIDS.items()},
            "ga_runs_from": GA_STUDY,
            "checkpoint_rule": "highest T, training progress, fastest training lap, earliest",
            "fast_lap_s": FAST_LAP_S,
            "bootstrap": {"resamples": 10_000, "seed": BOOTSTRAP_SEED},
        },
        "verdicts": verdicts(records),
        "verdicts_by_other_rules": {rule: verdicts(records, rule) for rule in ("shipped", "last")},
        "second_stage": second_stage(records),
        "post_hoc": post_hoc(records),
        "arms": {a: arm_summary(rs) for a, rs in records.items()},
        "per_seed": {
            a: [{k: v for k, v in r.items() if k != "git"} for r in rs] for a, rs in records.items()
        },
        "failure": failure(runs_dir, records),
        "baselines": baselines,
        "run_ids": ids,
        "made_from": [
            {"git_commit": c, "git_dirty": d} for c, d in sorted({r["git"] for r in made_here})
        ],
        "database": database_check(runs_dir, ids + baselines["run_ids"]),
    }
    made = s7._finite(made)
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    f = script("study_s9")._f
    print(f"S10: {len(made['run_ids'])} runs; written to {RESULTS_FILE.relative_to(ROOT)}")
    for arm, s in made["arms"].items():
        print(
            f"  {arm:14s} X30 {s['x30']['median']} ({s['x30']['seeds']}/10)"
            f"  L {f(s['lap']['L'])}  P {f(s['lap']['P'], 3)}"
            f" | shipped L {f(s['shipped']['L'])} P {f(s['shipped']['P'], 3)}"
            f" | last T {f(s['last']['T'])} P {f(s['last']['P'], 3)} | late T {f(s['late_T'])}"
        )
    for hybrid, by in made["verdicts"].items():
        for measure, v in by.items():
            text = "; ".join(
                f"{k} {d['estimate']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
                for k, d in v.items()
                if isinstance(d, dict)
            )
            print(
                f"  {hybrid:14s} {measure:9s} {'BEATS' if v['beats_its_parts'] else '-':5s} {text}"
            )
    print(f"  failure: { ({k: v for k, v in made['failure'].items() if k != 'moments'}) }")
    print(f"  database: {made['database']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the missing runs first")
    parser.add_argument("--only-train", action="store_true", help="skip the analysis")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--arms", default=",".join(ARMS), help="arms to train, comma-separated")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument(
        "--only-figures", action="store_true", help="redraw them from the results file"
    )
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.train:
        train(runs_dir, args.workers, tuple(a for a in args.arms.split(",") if a))
    if args.only_train:
        return
    if args.only_figures:
        made = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    else:
        made = analyse(runs_dir)
    if args.figures or args.only_figures:
        script("study_s10_figures").draw_figures(sys.modules[__name__], made, runs_dir, FIGURES_DIR)


if __name__ == "__main__":
    main()
