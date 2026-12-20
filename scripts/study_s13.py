"""Study S13: do several training roads change the order of the methods, or teach the general rule?

Run from the repository root:

    uv run python scripts/study_s13.py --train --workers 11       # dataset, then the 90 runs
    uv run python scripts/study_s13.py --validate --workers 11    # validation, training-road drives
    uv run python scripts/study_s13.py --drive --workers 11       # test drives, then analyse
    uv run python scripts/study_s13.py                            # only analyse
    uv run --with matplotlib python scripts/study_s13.py --only-figures

Design and predictions: limitation L5.1c's Brief and docs/studies/S13.md, written before any run.

**Arms.** The 9 methods from scratch of Study S11, seeds 20-29, each trained on the 10 roads of
tracks/training/ (3 gentle and 2 tight layouts, each with its mirror image). A run's config is its
one-road *twin*'s own ``config.yaml`` (S11's run of the same method and seed) with only the roads
changed (``fitness.tracks``, ``environment.tracks`` or ``dagger.tracks``), the 10 M budget for the
runs S8a and S8b made with 40 M, and for imitation and DAgger the expert's dataset on the 10 roads
(S11's recipe spread over them: the exam's 10 starts and 10 random starts, seed 0, 1 m, 0.1 rad).
Every learner draws its first network from its own named generator, so the twins start from the
same network (checked: their unit-0 checkpoints are the same file).

**The pick.** The validation rule (ADR-109) for both twins: the one-road twin's pick is S11b's;
the multi-road run's training-deal pick is reported beside it. No checkpoint past 10 M of
experience X = car-steps + demonstration frames is read.

**The tests.** The 40 test roads (S11's Q, a road and its mirror image averaged first), the 23
circuits (5 centred starts, 1 lap) and S11's 40 roads, as in S11b. The gain of seed k is
Delta_k = Q(multi-road run k) - Q(one-road twin k), clear when S11's two bootstrap intervals
(seeds; seeds and roads) exclude 0 on the same side.

Numbers go to docs/studies/S13_results.json, pictures to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import replace  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.generate import tightest_radius  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.compare import RunSeries, run_series, select_checkpoint  # noqa: E402
from neurodrive.experiment.config import (  # noqa: E402
    DaggerRunConfig,
    ESRunConfig,
    GARunConfig,
    ImitationRunConfig,
    NeatRunConfig,
    RLRunConfig,
    parse_config,
)
from neurodrive.experiment.db import run_folders  # noqa: E402
from neurodrive.experiment.exam import exam_track  # noqa: E402
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    save_dagger_dataset,
    train_dagger_run,
    train_es_run,
    train_ga_run,
    train_imitation_run,
    train_neat_run,
    train_random_search_run,
    train_rl_run,
)
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.experiment.teachers import checkpoint_sha256  # noqa: E402
from neurodrive.learn.supervised.demos import DEFAULT_DATASETS_DIR, META_FILE  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = ROOT / "tracks" / "training"
RESULTS_FILE = ROOT / "docs" / "studies" / "S13_results.json"
S11B_RESULTS = ROOT / "docs" / "studies" / "S11b_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CACHE = ".s13_drives"  # under the runs folder
KINDS = ("test", "circuits", "s11_roads")

STUDY = "S13"
BUDGET = 10_000_000  # X, as in S10, S11 and S11b
DATASET_TAG = "s13"
# S11's recipe for the expert's dataset, spread over the 10 roads (demo-record's defaults).
RECIPE = {"random_starts": 10, "seed": 0, "random_lateral_m": 1.0, "random_heading_rad": 0.1}
# The 7 methods that learn from scores or rewards (M1, M2, M6) and the two with a teacher.
SEVEN = ("random_search", "ga", "es", "neat", "reinforce", "actor_critic", "ppo")
TEACHER = ("imitation", "dagger")
M1_AT_LEAST, M4_AT_LEAST, M5_RATIO = 5, 7, 2.0
# What an S13 config may change from its twin's (dotted keys). Anything else is refused.
ALLOWED = frozenset(
    {
        "tag",
        "fitness.track",
        "fitness.tracks",
        "environment.track",
        "environment.tracks",
        "dagger.track",
        "dagger.tracks",
        "data.dataset",
        "data.sha256",
        "budget.env_steps",
    }
)
# The section that names a method's roads (imitation has none: its roads are its dataset's).
ROAD_SECTION = {
    "imitation": None,
    "dagger": "dagger",
    "random_search": "fitness",
    "ga": "fitness",
    "es": "fitness",
    "neat": "fitness",
    "reinforce": "environment",
    "actor_critic": "environment",
    "ppo": "environment",
}


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once: S11b's reader, roads, drives
    and replay, and through it S11's statistics (and S10's, S7's and S9's helpers)."""
    if name not in ("study_s11b", "study_s13_figures"):
        return script("study_s11b").script(name)
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s11() -> ModuleType:
    return script("study_s11")


def s11b() -> ModuleType:
    return script("study_s11b")


def arms() -> tuple[str, ...]:
    return tuple(s11().SCRATCH)


# ── the configs ─────────────────────────────────────────────────────────────────────────────


def training_roads() -> list[str]:
    """The 10 training roads as a config names them, in name order."""
    return [f"training/{p.stem}" for p in sorted(TRAINING_DIR.glob("*.json"))]


def tag_of(arm: str, seed: int) -> str:
    return f"s13-{arm}-s{seed}"


def s13_config(twin: dict[str, Any], arm: str, seed: int, dataset: str | None) -> dict[str, Any]:
    """The multi-road config of ``arm`` and ``seed``: the twin's resolved config with the roads
    (and the dataset, and the 10 M budget) changed, nothing else."""
    data = copy.deepcopy(twin)
    if data.get("seed") != seed or data.get("method") != arm:
        got = f"{data.get('method')} seed {data.get('seed')}"
        raise ValueError(f"the twin of {arm} seed {seed} is {got}")
    data["tag"] = tag_of(arm, seed)
    section = ROAD_SECTION[arm]
    if section is not None:
        data[section]["track"] = None
        data[section]["tracks"] = training_roads()
    if arm in TEACHER:
        if dataset is None:
            raise ValueError(f"{arm} needs the expert's dataset on the 10 roads")
        data["data"]["dataset"] = dataset
        data["data"]["sha256"] = None
    if isinstance(data.get("budget"), dict):
        data["budget"]["env_steps"] = BUDGET
    return data


def changed_keys(a: dict[str, Any], b: dict[str, Any], prefix: str = "") -> set[str]:
    """Dotted keys whose value differs between two configs. A key only one has counts, unless it
    is null there: a field added to the configs later (``pretrained``, task 11.2) is missing from
    an older run's stored config and null in a newer one, and both mean "the default"."""
    out: set[str] = set()
    for key in set(a) | set(b):
        x, y, name = a.get(key), b.get(key), f"{prefix}{key}"
        if isinstance(x, dict) and isinstance(y, dict):
            out |= changed_keys(x, y, f"{name}.")
        elif x != y:
            out.add(name)
    return out


def check_config(twin: dict[str, Any], mine: dict[str, Any]) -> None:
    """Refuse an S13 config that changes anything but the roads, dataset, budget and tag."""
    extra = changed_keys(twin, mine) - ALLOWED
    if extra:
        raise ValueError(f"the S13 config changes more than the roads: {sorted(extra)}")


# ── the dataset ─────────────────────────────────────────────────────────────────────────────


def find_dataset(datasets_dir: Path = DEFAULT_DATASETS_DIR) -> str | None:
    """The id of the expert's dataset on the 10 training roads (tag s13), or None."""
    folder = Path(datasets_dir)
    found = sorted(p.name for p in folder.glob(f"*-expert-{DATASET_TAG}") if p.is_dir())
    if len(found) > 1:
        raise SystemExit(f"several expert-{DATASET_TAG} datasets: {found}; keep one")
    return found[0] if found else None


def check_dataset(meta: dict[str, Any]) -> None:
    """The dataset must be S11's recipe on exactly the 10 training roads."""
    starts = meta.get("starts") or {}
    names = sorted(f"training/{t}" for t in meta.get("tracks") or [])
    if {k: starts.get(k) for k in RECIPE} != RECIPE or names != training_roads():
        raise SystemExit("the s13 dataset is not S11's recipe on the 10 training roads")


def ensure_dataset(datasets_dir: Path = DEFAULT_DATASETS_DIR) -> str:
    """Record the dataset if it is missing (``demo-record --tracks training``, its defaults
    being S11's recipe), then check it."""
    if find_dataset(datasets_dir) is None:
        command = [sys.executable, "-m", "neurodrive", "demo-record", "--teacher", "expert"]
        command += ["--tracks", "training", "--tag", DATASET_TAG, "--out-dir", str(datasets_dir)]
        subprocess.run(command, check=True, cwd=ROOT)
    found = find_dataset(datasets_dir)
    assert found is not None
    check_dataset(json.loads((Path(datasets_dir) / found / META_FILE).read_text(encoding="utf-8")))
    return found


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S13 run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def train_from(data: dict[str, Any], runs_dir: Path, meta: dict[str, Any]) -> RunStore:
    """Train one config as ``nd train`` would (the trainers pin the dataset); its run folder."""
    config = parse_config(data, source=data["tag"])
    if isinstance(config, ImitationRunConfig):
        return train_imitation_run(config, runs_dir, extra_meta=meta).store
    if isinstance(config, DaggerRunConfig):
        return train_dagger_run(config, runs_dir, extra_meta=meta).store
    if isinstance(config, GARunConfig):
        return train_ga_run(config, runs_dir, extra_meta=meta).store
    if isinstance(config, ESRunConfig):
        return train_es_run(config, runs_dir, extra_meta=meta).store
    if isinstance(config, NeatRunConfig):
        return train_neat_run(config, runs_dir, extra_meta=meta).store
    if isinstance(config, RLRunConfig):
        return train_rl_run(config, runs_dir, extra_meta=meta).store
    return train_random_search_run(config, runs_dir, extra_meta=meta).store


def _train_job(job: tuple[str, int, str, str, dict[str, Any]]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(tag_of(arm, seed), []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        learner = learner_from_config(store.read_config(), runs_dir=runs_dir)
        resume(learner, store)
        if arm == "dagger":
            save_dagger_dataset(store, learner)
    else:
        store = train_from(data, runs_dir, {"sweep": sweep_id, "study": STUDY})
    metrics = store.read_metrics()
    last = metrics[-1]
    return (
        f"{arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, {last['wall_clock_s'] / 60:.1f} min training"
    )


LONGEST_FIRST = ("ppo", "actor_critic", "random_search", "reinforce", "neat", "es", "ga")


def train(runs_dir: Path, workers: int) -> None:
    """Record the dataset if missing, then make the missing runs (and finish killed ones), several
    processes side by side, the longest methods first. A run depends only on its config and seed,
    so this changes no number, only wall-clock times. A failed run is printed, the others go on."""
    dataset = ensure_dataset()
    twins, found = s11().find_runs(runs_dir), study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    order = [*LONGEST_FIRST, *(a for a in arms() if a not in LONGEST_FIRST)]
    jobs = []
    for arm in order:
        for seed in s11().SEEDS:
            if any(s == "completed" for s, _ in found.get(tag_of(arm, seed), [])):
                continue
            twin = RunStore.open(twins[arm][seed]).read_config()
            data = s13_config(twin, arm, seed, dataset)
            check_config(twin, data)
            jobs.append((arm, seed, f"{when}-s13-{arm}", str(runs_dir), data))
    print(f"{datetime.now():%H:%M:%S} dataset {dataset}; {len(jobs)} runs, {workers} workers")
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): f"{job[0]} seed {job[1]}" for job in jobs}
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} runs failed; run --train again to finish them")
    print(f"{datetime.now():%H:%M:%S} training done", flush=True)


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run folder}} of the 90 S13 runs; stops when one is missing or unfinished."""
    found: dict[str, dict[int, Path]] = {arm: {} for arm in arms()}
    for tag, runs in study_runs(runs_dir).items():
        for arm in arms():
            prefix = f"s13-{arm}-s"
            if tag.startswith(prefix) and tag[len(prefix) :].isdigit():
                done = [p for s, p in runs if s == "completed"]
                if len(done) != 1:
                    raise SystemExit(f"{tag}: {len(done)} completed runs; finish it (--train)")
                found[arm][int(tag[len(prefix) :])] = done[0]
    missing = [f"{a} seed {s}" for a, by in found.items() for s in s11().SEEDS if s not in by]
    if missing:
        raise SystemExit(f"missing S13 runs: {', '.join(missing)}")
    return found


# ── reading a run ───────────────────────────────────────────────────────────────────────────


def x_of(c: Any) -> float:
    """X of a checkpoint: car-steps plus demonstration frames spent by then."""
    return float(c.budget["env_steps"] + c.budget["demo_frames"])


def within(series: RunSeries) -> RunSeries:
    """The run's examined checkpoints within 10 M of experience (S10's and S11's reading)."""
    kept = []
    for c in series.checkpoints:
        if x_of(c) > BUDGET:
            break
        kept.append(c)
    return replace(series, checkpoints=tuple(kept))


def x_lap(points: list[tuple[float, float]]) -> float:
    """The experience X at the first (X, T) whose share of training starts finished, T, is 1;
    infinity ("more than the budget") when none. Example: (2 M, 0.7), (4 M, 0.9), (6 M, 1.0)
    give 6 M."""
    return next((x for x, t in points if t >= 1.0), math.inf)


def loop_progress(store: RunStore, unit: int) -> float:
    """Average progress of the exam's 10 drives on ``train_loop_01``: the one-road runs'
    training road, a road the multi-road runs never saw."""
    train = [t for t in store.load_exam(unit).tracks if t.split == "train"]
    return s11()._mean_progress(train[0].episodes)


ASLEEP_S = 1800.0  # no unit takes 30 min (the longest, a GA generation, about 30 s)


def asleep_s(store: RunStore, upto: int) -> float:
    """Seconds the training clock counted while the computer slept, up to unit ``upto``: every
    step of the clock between two units longer than ``ASLEEP_S``. The clock (``perf_counter``)
    keeps running through a sleep; 11 runs were mid-unit when the laptop's lid was closed on
    2026-12-19 from 02:15 to 12:10, each with one step of about 596 min. Example: clocks 10 s,
    20 s, 35,780 s, 35,790 s have one step of 35,760 s, so 35,760 s slept and 30 s trained."""
    clocks = [m["wall_clock_s"] for m in store.read_metrics() if m["unit"] <= upto]
    return sum(b - a for a, b in zip([0.0, *clocks], clocks, strict=False) if b - a > ASLEEP_S)


def read_multi(arm: str, seed: int, path: Path) -> dict[str, Any]:
    """One multi-road run's two picks, ties, first lap on its own roads and selection steps.
    Needs every checkpoint's validation and training-road drives (--validate)."""
    store = RunStore.open(path)
    full = run_series(store)
    assert full is not None
    if not full.several_roads:
        raise SystemExit(f"{path.name} was not trained on several roads")
    series = within(full)
    try:
        valid = select_checkpoint(series, "validation")
        train = select_checkpoint(series, "training")
    except ValueError:
        raise SystemExit(f"{path.name} lacks its drives; run --validate first") from None
    cs = series.checkpoints
    t_of = {c.unit: c.roads_training[0] for c in cs}  # type: ignore[index]
    top_t = max(c.roads_training for c in cs)  # type: ignore[type-var]
    top_v = max(c.validation for c in cs)  # type: ignore[type-var]
    return {
        "run_id": path.name,
        "checkpoints": len(cs),
        "valid": {"unit": valid.unit, "V": valid.validation, "T": t_of[valid.unit]},
        "train": {"unit": train.unit, "V": train.validation, "T": t_of[train.unit]},
        "laps": top_t[0] >= 1.0,
        "x_lap": x_lap([(x_of(c), t_of[c.unit]) for c in cs]),
        "tie_training": s11b().tie(path, [c.unit for c in cs if c.roads_training == top_t]),
        "tie_validation": s11b().tie(path, [c.unit for c in cs if c.validation == top_v]),
        "same_pick": valid.unit == train.unit,
        "selection_steps": {
            "training": int(sum(c.roads_training_steps for c in cs)),
            "validation": int(sum(c.validation_steps for c in cs)),
        },
        "Q_loop": loop_progress(store, valid.unit),
        "Q_exam_heldout": s11b()._exam_heldout(store, valid.unit),
        "training_min": (cs[-1].budget["wall_clock"] - asleep_s(store, cs[-1].unit)) / 60,
        "asleep_min": asleep_s(store, cs[-1].unit) / 60,
    }


def read_one(arm: str, seed: int, path: Path) -> dict[str, Any]:
    """The one-road twin as S11b read it: its validation pick, and its first lap on the loop."""
    store = RunStore.open(path)
    r = s11b().read_run(arm, seed, path)
    points = s11b().points_of(store)
    return {
        "run_id": path.name,
        "checkpoints": len(points),
        "valid": {"unit": r["valid"]["unit"], "V": r["valid"]["V"], "T": r["valid"]["T"]},
        "laps": any(p["T"] >= 1.0 for p in points),
        "x_lap": x_lap([(p["X"], p["T"]) for p in points]),
        "Q_loop": loop_progress(store, r["valid"]["unit"]),
        "Q_exam_heldout": r["valid"]["Q_exam_heldout"],
        "training_min": points[-1]["wall_s"] / 60,
    }


def same_start(multi: Path, one: Path) -> bool:
    """Whether two runs start from the same network: their unit-0 checkpoint files are equal."""
    return checkpoint_sha256(multi, 0) == checkpoint_sha256(one, 0)


# ── validation drives ───────────────────────────────────────────────────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    """One checkpoint on the 8 validation roads and on its run's 10 training roads."""
    folder, unit = job
    store = RunStore.open(folder)
    policy_for = val.policy_of(store, unit)
    roads = val.validation_roads()
    if not val.is_current(store.load_selection("validation", unit), roads):
        store.save_selection("validation", unit, val.drive_validation(policy_for, roads, unit))
    mine = val.run_training_roads(store.read_config(), store.read_meta())
    assert mine is not None
    if not val.is_current(store.load_selection("training_roads", unit), mine):
        record = val.drive_training_roads(policy_for, mine, unit)
        store.save_selection("training_roads", unit, record)
    return f"{store.path.name} u{unit}"


def validate(runs_dir: Path, workers: int) -> None:
    """Drive every checkpoint within 10 M of every S13 run on the 8 validation roads and on its
    10 training roads (the training deal), skipping what is done."""
    roads = val.validation_roads()
    jobs = []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            store = RunStore.open(path)
            mine = val.run_training_roads(store.read_config(), store.read_meta())
            series = run_series(store)
            assert series is not None and mine is not None
            for c in within(series).checkpoints:
                done = val.is_current(store.load_selection("validation", c.unit), roads)
                done = done and val.is_current(store.load_selection("training_roads", c.unit), mine)
                if not done:
                    jobs.append((str(path), c.unit))
    s11b()._run(jobs, _validate_job, workers, "checkpoints on validation and training roads")


# ── test drives ─────────────────────────────────────────────────────────────────────────────


def drive_file(runs_dir: Path, kind: str, run_id: str, unit: int) -> Path:
    return runs_dir / CACHE / kind / f"{run_id}-u{unit}.json"


def _drive_job(job: tuple[str, str, str, int]) -> str:
    """Drive one network on every road of one kind and save what S11 keeps of each drive."""
    folder, kind, run_id, unit = job
    store = RunStore.open(Path(folder) / run_id)
    policy_for = val.policy_of(store, unit)
    roads = s11b().road_set(kind)
    drives = {}
    for track in roads.tracks:
        part, _ = exam_track(track, policy_for, s11b().spec_on(kind, track))
        drives[track.name] = [{k: e[k] for k in s11().KEPT} for e in part.episodes]
    path = drive_file(Path(folder), kind, run_id, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"roads": roads.sha256, "drives": drives}, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path.name


def load_drives(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any] | None:
    """An S13 run's saved drives of one kind, or None when there are none for today's roads."""
    path = drive_file(runs_dir, kind, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == s11b().road_set(kind).sha256 else None


def wanted(runs_dir: Path) -> dict[str, list[tuple[str, int]]]:
    """Both picks of every S13 run on the test roads and the circuits, the validation pick on
    S11's roads."""
    out: dict[str, list[tuple[str, int]]] = {kind: [] for kind in KINDS}
    for arm, by in find_runs(runs_dir).items():
        for seed, path in by.items():
            r = read_multi(arm, seed, path)
            picks = [r["valid"]["unit"], r["train"]["unit"]]
            out["test"] += [(path.name, u) for u in picks]
            out["circuits"] += [(path.name, u) for u in picks]
            out["s11_roads"].append((path.name, r["valid"]["unit"]))
    return {kind: list(dict.fromkeys(pairs)) for kind, pairs in out.items()}


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all of them), the circuits first."""
    jobs = [
        (str(runs_dir), kind, run_id, unit)
        for kind, pairs in sorted(wanted(runs_dir).items(), key=lambda kv: kv[0] != "circuits")
        for run_id, unit in pairs
        if again or load_drives(runs_dir, kind, run_id, unit) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "networks to drive (test roads, circuits, S11's roads)")


# ── the scores ──────────────────────────────────────────────────────────────────────────────


def _saved_multi(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any]:
    found = load_drives(runs_dir, kind, run_id, unit)
    if found is None:
        raise SystemExit(f"no {kind} drives for {run_id} unit {unit}; run --drive first")
    return found


def mirror(table: np.ndarray) -> float:
    """S11's mirror gap M of one network: Q on the original layouts minus Q on their mirror
    images, all 40 roads. Example: 0.80 and 0.50 give +0.30."""
    return float(s11().seed_values(s11().mirror_gap(table[None]), s11().BANDS["all"])[0])


def one_sidedness(values: list[float]) -> float:
    """The median size |M| over the seeds: how one-sided a method's networks are, whichever way
    each leans (S11: the sign is mostly the seed's luck). Example: +0.30 and -0.20 give 0.25."""
    return float(np.median(np.abs(values)))


def test_scores(
    test: dict[str, Any], circuits: dict[str, Any]
) -> tuple[dict[str, float], np.ndarray]:
    """One network's Q on all, gentle and tight test roads, its M and its Q on the circuits;
    and its per-road test table (20, 2)."""
    t = s11b().table_of(test, s11b().test_roads())
    out = {
        ("Q_test" if b == "all" else f"Q_test_{b}"): float(
            s11().seed_values(s11().quality(t[None]), w)[0]
        )
        for b, w in s11().BANDS.items()
    }
    out["M_test"] = mirror(t)
    out["Q_circuits"] = s11b().circuit_q(circuits)
    return out, t


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def finite(x: float) -> float | None:
    """JSON has no infinity: a run that never lapped is written as None ("more than 10 M")."""
    return None if math.isinf(x) else x


def judge(stats: dict[str, dict[str, Any]], order: dict[str, Any]) -> dict[str, Any]:
    """M1-M6 of the Brief from each arm's gains, one-sidedness and first laps (``stats``) and
    imitation's unpaired contrasts with the 7 on the test roads (``order``)."""
    tight = {a: stats[a]["delta_test"]["tight"] for a in SEVEN}
    gentle = {a: stats[a]["delta_test"]["gentle"] for a in stats}
    gain = {a: stats[a]["delta_test"]["all"]["estimate"] for a in stats}
    bar = float(np.median([gain[a] for a in SEVEN]))
    m1 = [a for a in SEVEN if tight[a]["sign"] > 0]
    m3 = [a for a in stats if gentle[a]["sign"] < 0]
    m4 = [a for a in stats if stats[a]["abs_M"]["multi"] < stats[a]["abs_M"]["one"]]
    multi, one = (float(np.median(stats["ga"]["x_lap_raw"][s])) for s in ("multi", "one"))
    m6 = {a: order["imitation_vs_multi"][a]["sign"] for a in SEVEN}
    return {
        "M1": {"holds": len(m1) >= M1_AT_LEAST, "clear_tight_gains": m1, "count": len(m1)},
        "M2": {
            "holds": all(gain[a] < bar for a in TEACHER),
            "median_gain_of_the_seven": bar,
            "gains": {a: gain[a] for a in TEACHER},
        },
        "M3": {"holds": not m3, "clear_gentle_losses": m3},
        "M4": {"holds": len(m4) >= M4_AT_LEAST, "less_one_sided": m4, "count": len(m4)},
        "M5": {
            "holds": multi >= M5_RATIO * one,
            "ga_x_lap_median_multi": finite(multi),
            "ga_x_lap_median_one": finite(one),
        },
        "M6": {"holds": all(s > 0 for s in m6.values()), "imitation_clearly_ahead": m6},
    }


def arm_summary(rows: list[dict[str, Any]], t: dict[str, np.ndarray]) -> dict[str, Any]:
    """One arm's numbers. ``t``: (seeds, 20, 2) test tables of the multi-road validation pick
    (``multi``), its training-deal pick (``multi_train``) and the one-road twin (``one``), and
    S11's roads for both validation picks (``multi_s11``, ``one_s11``), all in seed order."""
    s7, band, quality, bands = script("study_s7"), s11().band, s11().quality, s11().BANDS
    seed = s11().BOOTSTRAP_SEED
    d = quality(t["multi"]) - quality(t["one"])
    d11 = quality(t["multi_s11"]) - quality(t["one_s11"])
    rule = quality(t["multi_train"]) - quality(t["multi"])

    def paired(key: str) -> dict[str, Any]:
        return s7.paired([r["multi"][key] for r in rows], [r["one"][key] for r in rows], seed)

    def both(key: str) -> dict[str, Any]:
        return {s: band([r[s][key] for r in rows]) for s in ("multi", "one")}

    raw = {s: [r[s]["x_lap"] for r in rows] for s in ("multi", "one")}
    lapping = [r for r in rows if r["multi"]["laps"]]
    return {
        "delta_test": {b: s11().contrast(d, w) for b, w in bands.items()},
        "delta_s11_roads": s11().contrast(d11, bands["all"]),
        "delta_circuits": paired("Q_circuits"),
        "delta_exam_heldout": paired("Q_exam_heldout"),
        "delta_loop": paired("Q_loop"),
        "training_pick_minus_validation_pick": s11().contrast(rule, bands["all"]),
        **{key: both(key) for key in ("Q_test", "Q_test_gentle", "Q_test_tight", "Q_circuits")},
        "Q_loop": both("Q_loop"),
        "abs_M": {s: one_sidedness([r[s]["M_test"] for r in rows]) for s in ("multi", "one")},
        "laps": {s: sum(r[s]["laps"] for r in rows) for s in ("multi", "one")},
        "x_lap_raw": raw,  # removed before writing (infinities)
        "x_lap": {s: [finite(x) for x in raw[s]] for s in raw},
        "x_lap_median": {s: finite(float(np.median(raw[s]))) for s in raw},
        "multi_lapping_runs": len(lapping),
        "ties_multi": {
            k: sum(r["multi"][f"tie_{k}"] for r in lapping) for k in ("training", "validation")
        },
        "same_pick_multi": sum(r["multi"]["same_pick"] for r in rows),
        "selection_steps_multi": {
            k: band([r["multi"]["selection_steps"][k] for r in rows])
            for k in ("training", "validation")
        },
        "training_min": both("training_min"),
    }


def order_of(
    rows: list[dict[str, Any]], tables: dict[str, dict[str, np.ndarray]]
) -> dict[str, Any]:
    """The methods' order on the 40 test roads with one road and with several: each arm's median
    Q, its place, and imitation's unpaired contrast with each of the 7 (M6 reads ``multi``)."""
    quality, w = s11().quality, s11().BANDS["all"]
    out: dict[str, Any] = {}
    for side in ("multi", "one"):
        med = {
            a: float(np.median([r[side]["Q_test"] for r in rows if r["arm"] == a])) for a in tables
        }
        ranked = sorted(med, key=lambda a: -med[a])
        out[f"median_{side}"] = med
        out[f"place_{side}"] = {a: ranked.index(a) + 1 for a in med}
        out[f"imitation_vs_{side}"] = {
            a: s11().contrast(quality(tables["imitation"][side]), w, quality(tables[a][side]))
            for a in SEVEN
        }
    return out


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rule written before the runs: the multi-road run whose validation pick lost the most
    test Q against its one-road twin (ties: the lowest seed, then S11's arm order); if none lost,
    the multi-road pick with the lowest tight Q."""
    place = {a: i for i, a in enumerate(arms())}
    worst = min(rows, key=lambda r: (-r["lost"], r["seed"], place[r["arm"]]))
    if worst["lost"] <= 0:
        worst = min(rows, key=lambda r: (r["multi"]["Q_test_tight"], r["seed"], place[r["arm"]]))
    return {
        "arm": worst["arm"],
        "seed": worst["seed"],
        "lost": worst["lost"],
        "lost_any": worst["lost"] > 0,
        "multi": {"run_id": worst["multi"]["run_id"], "unit": worst["multi"]["valid"]["unit"]},
        "one": {"run_id": worst["one"]["run_id"], "unit": worst["one"]["valid"]["unit"]},
    }


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Both twins from the start where the multi-road pick got least far, on the test road where
    it got least far (ties: the earliest road, the lowest start)."""
    f = pick_failure(rows)
    m, o = f["multi"], f["one"]
    drives = _saved_multi(runs_dir, "test", m["run_id"], m["unit"])
    names = s11b().test_roads().names
    means = [s11()._mean_progress(drives[n]) for n in names]
    road = int(np.argmin(means))  # argmin keeps the first of equals
    episodes = drives[names[road]]
    start = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    track = s11b().test_roads().tracks[road]
    twin = s11b()._saved(runs_dir, "test", o["run_id"], o["unit"])
    return {
        **f,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "road_progress_multi": means[road],
        "road_progress_one": s11()._mean_progress(twin[names[road]]),
        "start_index": start,
        "multi_replay": s11b().replay(runs_dir / m["run_id"], m["unit"], track, start),
        "one_replay": s11b().replay(runs_dir / o["run_id"], o["unit"], track, start),
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def guards(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Before any new number is trusted: the one-road picks and their test Q are S11b's stored
    ones, every pair of twins starts from the same network, and every S13 run's stored config
    differs from its twin's only in the roads, the dataset, the budget and the tag."""
    stored = json.loads(S11B_RESULTS.read_text(encoding="utf-8"))["per_run"]
    by = {(r["arm"], r["seed"]): r["valid"] for r in stored}
    for r in rows:
        old, one, multi = by[r["arm"], r["seed"]], r["one"], r["multi"]
        if one["valid"]["unit"] != old["unit"] or one["Q_test"] != old["Q_test"]:
            raise SystemExit(f"{one['run_id']}: the one-road pick differs from S11b's")
        a, b = runs_dir / multi["run_id"], runs_dir / one["run_id"]
        if not same_start(a, b):
            raise SystemExit(
                f"{r['arm']} seed {r['seed']}: the twins start from different networks"
            )
        check_config(RunStore.open(b).read_config(), RunStore.open(a).read_config())
    n = len(rows)
    return {"one_road_picks_equal_s11b": n, "twins_start_equal": n, "configs_only_roads": n}


TABLE_KEYS = ("multi", "multi_train", "one", "multi_s11", "one_s11")


def pair_runs(
    multi: dict[int, Path], one: dict[int, Path], seeds: tuple[int, ...]
) -> list[tuple[int, Path, Path]]:
    """(seed k, multi-road run k, one-road run k) for every seed: twins are matched by their
    seed, never by their position in a listing."""
    return [(k, multi[k], one[k]) for k in seeds]


def score_pair(
    runs_dir: Path, arm: str, seed: int, m_path: Path, o_path: Path
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The row of one pair of twins and its five per-road tables (``TABLE_KEYS``)."""
    m, o = read_multi(arm, seed, m_path), read_one(arm, seed, o_path)
    mid, oid = m["run_id"], o["run_id"]
    mu, tu, ou = m["valid"]["unit"], m["train"]["unit"], o["valid"]["unit"]
    m_scores, m_t = test_scores(
        _saved_multi(runs_dir, "test", mid, mu), _saved_multi(runs_dir, "circuits", mid, mu)
    )
    t_scores, t_t = test_scores(
        _saved_multi(runs_dir, "test", mid, tu), _saved_multi(runs_dir, "circuits", mid, tu)
    )
    o_scores, o_t = test_scores(
        s11b()._saved(runs_dir, "test", oid, ou), s11b()._saved(runs_dir, "circuits", oid, ou)
    )
    m11 = s11b().table_of(_saved_multi(runs_dir, "s11_roads", mid, mu), s11b().s11_roads())
    o11 = s11b().table_of(s11b()._saved(runs_dir, "s11_roads", oid, ou), s11b().s11_roads())
    m |= m_scores | {"Q_s11": s11b().q_all(m11)}
    m["train"] |= t_scores
    o |= o_scores | {"Q_s11": s11b().q_all(o11)}
    row = {"arm": arm, "seed": seed, "multi": m, "one": o, "lost": o["Q_test"] - m["Q_test"]}
    return row, dict(zip(TABLE_KEYS, (m_t, t_t, o_t, m11, o11), strict=True))


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Score both twins of every seed, give the verdicts, replay the failure, write the file."""
    multi_runs, twins = find_runs(runs_dir), s11().find_runs(runs_dir)
    rows: list[dict[str, Any]] = []
    tables: dict[str, dict[str, np.ndarray]] = {}
    for arm in arms():
        per: dict[str, list[np.ndarray]] = {k: [] for k in TABLE_KEYS}
        for seed, m_path, o_path in pair_runs(multi_runs[arm], twins[arm], s11().SEEDS):
            row, t = score_pair(runs_dir, arm, seed, m_path, o_path)
            rows.append(row)
            for k in TABLE_KEYS:
                per[k].append(t[k])
        tables[arm] = {k: np.stack(v) for k, v in per.items()}
    guard = guards(runs_dir, rows)
    stats = {a: arm_summary([r for r in rows if r["arm"] == a], tables[a]) for a in arms()}
    order = order_of(rows, tables)
    predictions = judge(stats, order)
    for a in stats.values():
        del a["x_lap_raw"]
    made = {
        "study": STUDY,
        "design": {
            "seeds": list(s11().SEEDS),
            "budget_x": BUDGET,
            "training_roads": training_roads(),
            "dataset": find_dataset(),
            "validation_roads": val.validation_roads().names,
            "test_roads": len(s11b().test_roads().names),
            "circuits": len(s11b().circuits().names),
            "bootstrap": {"resamples": s11().RESAMPLES, "seed": s11().BOOTSTRAP_SEED},
            "checkpoints_read_multi": sum(r["multi"]["checkpoints"] for r in rows),
        },
        "guards": guard,
        "predictions": predictions,
        "arms": stats,
        "order": order,
        "baselines": json.loads(S11B_RESULTS.read_text(encoding="utf-8"))["baselines"],
        "failure": failure(runs_dir, rows),
        "per_run": [
            {
                **r,
                "multi": {**r["multi"], "x_lap": finite(r["multi"]["x_lap"])},
                "one": {**r["one"], "x_lap": finite(r["one"]["x_lap"])},
            }
            for r in rows
        ],
    }
    text = json.dumps(made, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    print(f"S13: written to {RESULTS_FILE.relative_to(ROOT).as_posix()}")
    print(f"  guards: {made['guards']}")
    for name, p in made["predictions"].items():
        shown = {k: v for k, v in p.items() if k != "holds"}
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {shown}")
    for arm, a in made["arms"].items():
        d, q = a["delta_test"], a["Q_test"]
        print(
            f"  {arm:14s} Q one {q['one']['median']:.3f} multi {q['multi']['median']:.3f}"
            f"  delta all {d['all']['estimate']:+.3f} ({d['all']['sign']:+d})"
            f" tight {d['tight']['estimate']:+.3f} ({d['tight']['sign']:+d})"
            f" gentle {d['gentle']['estimate']:+.3f} ({d['gentle']['sign']:+d})"
            f"  |M| {a['abs_M']['one']:.2f} -> {a['abs_M']['multi']:.2f}"
            f"  laps {a['laps']['one']}/{a['laps']['multi']}"
        )
    f = made["failure"]
    print(f"  failure: {f['arm']} seed {f['seed']} lost {f['lost']:+.3f} on {f['road']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="record the dataset, train the runs")
    parser.add_argument("--only-train", action="store_true", help="stop after training")
    parser.add_argument("--validate", action="store_true", help="make the validation drives")
    parser.add_argument("--drive", action="store_true", help="make the missing test drives")
    parser.add_argument("--drive-again", action="store_true", help="make every test drive again")
    parser.add_argument("--only-drive", action="store_true", help="skip the analysis")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument(
        "--only-figures", action="store_true", help="redraw them from the results file"
    )
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.train:
        train(runs_dir, args.workers)
        if args.only_train:
            return
    if args.validate:
        validate(runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.only_drive:
        return
    if args.only_figures:
        made = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    else:
        made = analyse(runs_dir)
    if args.figures or args.only_figures:
        script("study_s13_figures").draw_figures(sys.modules[__name__], made, FIGURES_DIR)


if __name__ == "__main__":
    main()
