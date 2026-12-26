"""Study S7b: imitation against evolution again, on ten roads, picked on validation roads with the
same chances for every method, with 20 seeds. Does a teacher make driving more general?

Run from the repository root:

    uv run python scripts/study_s7b.py --train --workers 11      # the 80 runs and the baselines
    uv run python scripts/study_s7b.py --validate --workers 11   # validation, training-road drives
    uv run python scripts/study_s7b.py --drive --workers 11      # test drives, then analyse
    uv run python scripts/study_s7b.py                           # only analyse
    uv run --with matplotlib python scripts/study_s7b.py --only-figures

Design and predictions: limitation L8.1's Brief and docs/studies/S7b.md, written before any S7b
run.

**Arms.** Study S7's four arms (imitation 300 epochs examined every 3rd, DAgger with wide
collection starts, the GA and random search at 40 M environment steps), each S7's config with
only the roads (the 10 of tracks/training/), the teacher's dataset (the expert on those roads,
``expert-s13``), the seed and the tag changed (checked). Fresh seeds 50-69, 20 per arm.

**The pick.** Primary: the validation rule under the equal schedule (ADR-109, ADR-129): each run's
checkpoint with the highest V among the same 10 log-spaced chances. Secondary: the validation
rule over every examined checkpoint (``all``), and the last checkpoint.

**The tests.** Q on the 40 test roads (S11's: a road and its mirror image averaged first, the two
bands weighted equally) and C on the 23 circuits, as in S11b and S13. A difference between two
arms is median(a) - median(b) over the seeds; it is clear when S11's two bootstrap intervals
(seeds; seeds and roads) exclude 0 on the same side. Two picks of one run are paired.

Numbers go to docs/studies/S7b_results.json (the same bytes on every analysis of the same drives),
pictures to docs/studies/figures/.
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
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.generate import tightest_radius  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.baselines import make_baselines  # noqa: E402
from neurodrive.experiment.compare import (  # noqa: E402
    RunSeries,
    candidates,
    run_series,
    select_checkpoint,
    selection_steps,
)
from neurodrive.experiment.config import load_config, parse_config, resolved  # noqa: E402
from neurodrive.experiment.db import run_folders  # noqa: E402
from neurodrive.experiment.exam import exam_track  # noqa: E402
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    save_dagger_dataset,
    train_dagger_run,
    train_ga_run,
    train_imitation_run,
    train_random_search_run,
)
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.supervised.dagger import DaggerLearner  # noqa: E402
from neurodrive.learn.supervised.demos import DEFAULT_DATASETS_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"
RESULTS_FILE = ROOT / "docs" / "studies" / "S7b_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CACHE = ".s7b_drives"  # under the runs folder
KINDS = ("test", "circuits")

STUDY = "S7b"
SEEDS = tuple(range(50, 70))  # fresh: no study has used them
RANDOM_SEEDS = tuple(range(10))  # the random-network baseline, as in every study
BUDGET_STEPS = 40_000_000  # S7's budget for the GA and random search
ARMS = ("imitation", "dagger", "ga", "random_search")
TEACHER_ARMS = ("imitation", "dagger")
EVOLUTION_ARMS = ("ga", "random_search")
TRAIN_ORDER = ("random_search", "ga", "imitation", "dagger")  # longest first
PICKS = ("equal", "all", "last")  # the primary pick first
LOW_GAP = 0.25  # B1: a seed this far below its arm's median is in a "low group"
B1_AT_MOST = 4  # ... and at most this many of 20 may be
X1_RATIO = 0.1
INF = math.inf
PAIRS = (  # every pair of arms, the teacher methods first
    ("imitation", "ga"),
    ("dagger", "ga"),
    ("dagger", "imitation"),
    ("ga", "random_search"),
    ("imitation", "random_search"),
    ("dagger", "random_search"),
)

# S7's arms (scripts/study_s7.py): the shipped config and S7's changes.
S7_ARMS: dict[str, dict[str, Any]] = {
    "imitation": {
        "config": "imitation.yaml",
        "changes": {"training.epochs": 300, "checkpoint_every": 3},
    },
    "dagger": {"config": "dagger_wide.yaml", "changes": {}},
    "ga": {
        "config": "ga.yaml",
        "changes": {"budget.units": None, "budget.env_steps": BUDGET_STEPS},
    },
    "random_search": {
        "config": "random_search.yaml",
        "changes": {"budget.units": None, "budget.env_steps": BUDGET_STEPS},
    },
}
# The section that names a method's roads (imitation has none: its roads are its dataset's).
ROAD_SECTION = {"imitation": None, "dagger": "dagger", "ga": "fitness", "random_search": "fitness"}
# What an S7b config may change from S7's config of the same arm (dotted keys).
ALLOWED = frozenset(
    {
        "seed",
        "tag",
        "data.dataset",
        "fitness.track",
        "fitness.tracks",
        "dagger.track",
        "dagger.tracks",
    }
)
TRAINERS = {
    "imitation": train_imitation_run,
    "dagger": train_dagger_run,
    "ga": train_ga_run,
    "random_search": train_random_search_run,
}


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once: S13's roads, dataset and
    validation drives; S11b's test roads, circuits and replay; S11's and S7's statistics."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s11() -> ModuleType:
    return script("study_s11")


def s11b() -> ModuleType:
    return script("study_s11b")


def s13() -> ModuleType:
    return script("study_s13")


# ── the configs ─────────────────────────────────────────────────────────────────────────────


def tag_of(arm: str, seed: int) -> str:
    return f"s7b-{arm}-s{seed}"


def _set(data: dict[str, Any], key: str, value: Any) -> None:
    *path, last = key.split(".")
    section = data
    for part in path:
        section = section[part]
    section[last] = value


def s7_config(arm: str, seed: int) -> dict[str, Any]:
    """S7's config of ``arm`` (its shipped YAML with S7's changes), resolved, for ``seed``, with
    S7's dataset."""
    spec = S7_ARMS[arm]
    data = resolved(load_config(CONFIGS / spec["config"], seed=seed))
    for key, value in spec["changes"].items():
        _set(data, key, value)
    if arm in TEACHER_ARMS:
        data["data"]["dataset"] = script("study_s7").DATASET
    data["tag"] = script("study_s7").tag_of(arm, seed)
    return data


def s7b_config(arm: str, seed: int, dataset: str) -> dict[str, Any]:
    """The S7b config: S7's with the ten training roads, the expert's dataset on them, the seed
    and the tag changed, nothing else."""
    data = copy.deepcopy(s7_config(arm, seed))
    data["tag"] = tag_of(arm, seed)
    section = ROAD_SECTION[arm]
    if section is not None:
        data[section]["track"] = None
        data[section]["tracks"] = s13().training_roads()
    if arm in TEACHER_ARMS:
        data["data"]["dataset"] = dataset
    return data


def check_config(arm: str, seed: int, data: dict[str, Any]) -> None:
    """Refuse an S7b config that changes more than ``ALLOWED`` from S7's config of the arm."""
    extra = s13().changed_keys(s7_config(arm, seed), data) - ALLOWED
    if extra:
        raise ValueError(f"the S7b config of {arm} changes more than allowed: {sorted(extra)}")


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S7b run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def _train_job(job: tuple[str, int, str, str, dict[str, Any]]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(tag_of(arm, seed), []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        learner = learner_from_config(store.read_config(), datasets_dir=DEFAULT_DATASETS_DIR)
        resume(learner, store)
        if isinstance(learner, DaggerLearner):  # its frames are saved once the run has ended
            save_dagger_dataset(store, learner, DEFAULT_DATASETS_DIR)
    else:
        config = parse_config(data, source=data["tag"])
        meta = {"sweep": sweep_id, "study": STUDY}
        kwargs = {"datasets_dir": DEFAULT_DATASETS_DIR} if arm in TEACHER_ARMS else {}
        store = TRAINERS[arm](config, runs_dir, extra_meta=meta, **kwargs).store
    metrics = store.read_metrics()
    last = metrics[-1]
    return (
        f"{arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, D {last['demo_frames_total']:,}, "
        f"{last['wall_clock_s'] / 60:.1f} min training"
    )


def _baselines_job(runs_dir: str) -> str:
    runs = make_baselines(runs_dir, seeds=RANDOM_SEEDS, study=STUDY)
    return f"{len(runs)} baselines"


def find_baselines(runs_dir: Path) -> dict[str, dict[int | None, Path]]:
    """{method: {seed: run folder}} of the S7b baselines (the newest of each)."""
    out: dict[str, dict[int | None, Path]] = {}
    for path in run_folders(runs_dir):
        store = RunStore.open(path)
        meta = store.read_meta()
        if meta.get("study") == STUDY and meta["method"] not in ARMS:
            seed = store.read_config().get("seed")
            out.setdefault(meta["method"], {})[seed if isinstance(seed, int) else None] = path
    return out


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs (and finish killed ones) and the baselines, several processes side
    by side, the longest arms first. A run depends only on its config and seed, so this changes
    no number, only wall-clock times. A failed run is printed, the others go on."""
    dataset = s13().ensure_dataset()
    found = study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = []
    for arm in TRAIN_ORDER:
        for seed in SEEDS:
            if any(s == "completed" for s, _ in found.get(tag_of(arm, seed), [])):
                continue
            data = s7b_config(arm, seed, dataset)
            check_config(arm, seed, data)
            jobs.append((arm, seed, f"{when}-s7b-{arm}", str(runs_dir), data))
    print(f"{datetime.now():%H:%M:%S} dataset {dataset}; {len(jobs)} runs, {workers} workers")
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): f"{job[0]} seed {job[1]}" for job in jobs}
        if not find_baselines(runs_dir):
            futures[pool.submit(_baselines_job, str(runs_dir))] = "baselines"
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} jobs failed; run --train again to finish them")
    print(f"{datetime.now():%H:%M:%S} training done", flush=True)


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run folder}} of the 80 S7b runs; stops when one is missing or unfinished."""
    found: dict[str, dict[int, Path]] = {arm: {} for arm in ARMS}
    for tag, runs in study_runs(runs_dir).items():
        for arm in ARMS:
            prefix = f"s7b-{arm}-s"
            if tag.startswith(prefix) and tag[len(prefix) :].isdigit():
                done = [p for s, p in runs if s == "completed"]
                if len(done) != 1:
                    raise SystemExit(f"{tag}: {len(done)} completed runs; finish it (--train)")
                found[arm][int(tag[len(prefix) :])] = done[0]
    missing = [f"{a} seed {s}" for a, by in found.items() for s in SEEDS if s not in by]
    if missing:
        raise SystemExit(f"missing S7b runs: {', '.join(missing)}")
    return found


# ── validation drives ───────────────────────────────────────────────────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    """One checkpoint on the validation and training roads (a module-level function, so a worker
    process can find it by name; S13's own is a function of a module loaded by path)."""
    return s13()._validate_job(job)


def validate(runs_dir: Path, workers: int) -> None:
    """Drive every examined checkpoint of every S7b run on the 8 validation roads and on its 10
    training roads (S13's job), skipping what is done."""
    roads = val.validation_roads()
    jobs = []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            store = RunStore.open(path)
            mine = val.run_training_roads(store.read_config(), store.read_meta())
            assert mine is not None, f"{path.name} is not on several roads"
            for unit in store.exam_units():
                done = val.is_current(store.load_selection("validation", unit), roads)
                done = done and val.is_current(store.load_selection("training_roads", unit), mine)
                if not done:
                    jobs.append((str(path), unit))
    s11b()._run(jobs, _validate_job, workers, "checkpoints on validation and training roads")


# ── reading a run ───────────────────────────────────────────────────────────────────────────


def x_of(c: Any) -> float:
    """Experience X of a checkpoint: car-steps plus demonstration frames spent by then."""
    return float(c.budget["env_steps"] + c.budget["demo_frames"])


def x_lap(points: list[tuple[float, float]]) -> float:
    """X at the first (X, T) whose share of finished training-road starts T is 1; infinity when
    none. Example: (2 M, 0.7), (4 M, 0.9), (6 M, 1.0) give 6 M."""
    return next((x for x, t in points if t >= 1.0), INF)


def picks_of(series: RunSeries) -> dict[str, Any]:
    """The three picks of a run (``PICKS``): the validation rule under the equal schedule and
    over every checkpoint, and the last checkpoint."""
    return {
        "equal": select_checkpoint(series, "validation", "equal"),
        "all": select_checkpoint(series, "validation", "all"),
        "last": select_checkpoint(series, "last"),
    }


def read_run(arm: str, seed: int, path: Path) -> dict[str, Any]:
    """One run's picks, chances, first lap on its own roads and selection steps. Needs every
    checkpoint's validation and training-road drives (--validate)."""
    store = RunStore.open(path)
    series = run_series(store)
    assert series is not None
    if not series.several_roads:
        raise SystemExit(f"{path.name} was not trained on several roads")
    try:
        picks = picks_of(series)
        train_equal = select_checkpoint(series, "training", "equal")
    except ValueError:
        raise SystemExit(f"{path.name} lacks its drives; run --validate first") from None
    cs = series.checkpoints
    t_of = {c.unit: c.roads_training[0] for c in cs}  # type: ignore[index]
    lap = x_lap([(x_of(c), t_of[c.unit]) for c in cs])
    return {
        "arm": arm,
        "seed": seed,
        "run_id": path.name,
        "chances": {s: len(candidates(series, s)) for s in ("equal", "all")},
        "candidates_equal": [c.unit for c in candidates(series, "equal")],
        **{
            p: {"unit": c.unit, "V": c.validation, "T": t_of[c.unit], "X": x_of(c)}
            for p, c in picks.items()
        },
        "train_equal_unit": train_equal.unit,
        "laps": any(t >= 1.0 for t in t_of.values()),
        "x_lap": None if math.isinf(lap) else lap,
        "selection_steps": {s: selection_steps(series, "validation", s) for s in ("equal", "all")},
        "X_total": float(series.run_total()["env_steps"] + series.run_total()["demo_frames"]),
        "training_min": series.run_total()["wall_clock"] / 60,
    }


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
    """Saved drives of one kind, or None when there are none for today's roads."""
    path = drive_file(runs_dir, kind, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == s11b().road_set(kind).sha256 else None


def wanted(runs_dir: Path) -> dict[str, list[tuple[str, int]]]:
    """Every (run, unit) each kind needs: on the test roads all three picks, on the circuits the
    primary pick; the baselines (unit 0) on both."""
    out: dict[str, list[tuple[str, int]]] = {kind: [] for kind in KINDS}
    for arm, by in find_runs(runs_dir).items():
        for seed, path in by.items():
            r = read_run(arm, seed, path)
            out["test"] += [(path.name, r[p]["unit"]) for p in PICKS]
            out["circuits"].append((path.name, r["equal"]["unit"]))
    for by in find_baselines(runs_dir).values():
        for path in by.values():
            out["test"].append((path.name, 0))
            out["circuits"].append((path.name, 0))
    return {kind: list(dict.fromkeys(pairs)) for kind, pairs in out.items()}


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all of them), the circuits first."""
    jobs = [
        (str(runs_dir), kind, run_id, unit)
        for kind, pairs in sorted(wanted(runs_dir).items(), key=lambda kv: kv[0] != "circuits")
        for run_id, unit in pairs
        if again or load_drives(runs_dir, kind, run_id, unit) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "networks to drive (test roads, circuits)")


def _saved(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any]:
    found = load_drives(runs_dir, kind, run_id, unit)
    if found is None:
        raise SystemExit(f"no {kind} drives for {run_id} unit {unit}; run --drive first")
    return found


def test_table(runs_dir: Path, run_id: str, unit: int) -> np.ndarray:
    """A network's average progress per test road, (20, 2): a road and its mirror image."""
    return s11b().table_of(_saved(runs_dir, "test", run_id, unit), s11b().test_roads())


def q_of(table: np.ndarray, band: str = "all") -> float:
    """Q of one network's table on the bands ``all``, ``gentle`` or ``tight``."""
    return float(s11().seed_values(s11().quality(table[None]), s11().BANDS[band])[0])


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def low_group(values: list[float], gap: float = LOW_GAP) -> int:
    """B1: how many seeds lie more than ``gap`` below the median of ``values``. Example: 0.9,
    0.85, 0.8, 0.5, 0.3 have median 0.8; 0.5 and 0.3 are more than 0.25 below it: 2."""
    m = float(np.median(values))
    return sum(v < m - gap for v in values)


def finite_median(values: list[float | None]) -> float:
    """The median with None counted as infinity (a run that never lapped)."""
    return float(np.median([INF if v is None else v for v in values]))


def judge(
    tables: dict[str, np.ndarray],
    circuits: dict[str, list[float]],
    q: dict[str, dict[str, list[float]]],
    laps: dict[str, list[float | None]],
) -> dict[str, Any]:
    """X1, G1-G4, C1, B1, E1, R1 and R2 of the Brief. ``tables[arm]``: the primary picks' test
    tables (seeds, 20, 2); ``circuits[arm]``: their circuit progress per seed; ``q[arm][pick]``:
    Q per seed for every pick; ``laps[arm]``: X_lap per seed (None = never)."""
    s7, w = script("study_s7"), s11().BANDS["all"]

    def per_road(arm: str) -> np.ndarray:
        return s11().quality(tables[arm])  # (seeds, 20)

    def clear(a: str, b: str) -> dict[str, Any]:
        return s11().contrast(per_road(a), w, per_road(b))

    x = {a: finite_median(laps[a]) for a in ARMS}
    x1_ok = all(
        math.isfinite(x["dagger"]) and x["dagger"] <= X1_RATIO * x[b] for b in EVOLUTION_ARMS
    )
    g1, g2 = clear("imitation", "ga"), clear("dagger", "ga")
    g3, g4 = clear("dagger", "imitation"), clear("ga", "random_search")
    c1 = s7.unpaired(circuits["dagger"], circuits["ga"])
    b1 = {a: low_group(q[a]["equal"]) for a in TEACHER_ARMS}
    e1 = {a: s7.paired(q[a]["equal"], q[a]["all"]) for a in ARMS}
    r1 = s7.paired(q["imitation"]["equal"], q["imitation"]["last"])
    r2 = s7.paired(q["ga"]["equal"], q["ga"]["last"])
    return {
        "X1": {
            "median_x_lap": {a: (None if math.isinf(v) else v) for a, v in x.items()},
            "laps": {a: sum(v is not None for v in laps[a]) for a in ARMS},
            "holds": bool(x1_ok),
        },
        "G1": {"Q imitation - Q ga": g1, "holds": g1["sign"] > 0},
        "G2": {"Q dagger - Q ga": g2, "holds": g2["sign"] > 0},
        "G3": {"Q dagger - Q imitation": g3, "holds": g3["sign"] > 0},
        "G4": {"Q ga - Q random_search": g4, "holds": g4["sign"] == 0},
        "C1": {"C dagger - C ga": c1, "holds": bool(c1["ci"][0] > 0)},
        "B1": {"low_group": b1, "holds": all(n <= B1_AT_MOST for n in b1.values())},
        "E1": {"Q equal - Q all": e1, "holds": all(not d["excludes_zero"] for d in e1.values())},
        "R1": {"Q equal - Q last, imitation": r1, "holds": bool(r1["ci"][0] > 0)},
        "R2": {"Q equal - Q last, ga": r2, "holds": bool(r2["ci"][0] > 0)},
    }


# ── the failure, picked by a rule written before the runs ───────────────────────────────────


def pick_failure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The teacher run (imitation or DAgger) whose primary pick has the lowest Q on the test
    roads (ties: the lowest seed, imitation first)."""
    teacher = [r for r in rows if r["arm"] in TEACHER_ARMS]
    worst = min(teacher, key=lambda r: (r["Q"]["equal"], r["seed"], ARMS.index(r["arm"])))
    return {k: worst[k] for k in ("arm", "seed", "run_id")} | {
        "unit": worst["equal"]["unit"],
        "Q": worst["Q"]["equal"],
    }


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The picked network from the start where it got least far, on the test road where it got
    least far (ties: the earliest road, the lowest start), replayed with the expert's labels."""
    f = pick_failure(rows)
    drives = _saved(runs_dir, "test", f["run_id"], f["unit"])
    names = s11b().test_roads().names
    means = [s11()._mean_progress(drives[n]) for n in names]
    road = int(np.argmin(means))  # argmin keeps the first of equals
    episodes = drives[names[road]]
    start = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    track = s11b().test_roads().tracks[road]
    return {
        **f,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "road_progress": means[road],
        "start_index": start,
        "replay": s11b().replay(runs_dir / f["run_id"], f["unit"], track, start),
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def baselines(runs_dir: Path) -> dict[str, Any]:
    """The baselines on the test roads and the circuits, for reference."""
    out: dict[str, Any] = {}
    for method, by in sorted(find_baselines(runs_dir).items()):
        qs = [q_of(test_table(runs_dir, p.name, 0)) for p in by.values()]
        cs = [s11b().circuit_q(_saved(runs_dir, "circuits", p.name, 0)) for p in by.values()]
        out[method] = {"Q_test": s11().band(qs), "Q_circuits": s11().band(cs)}
    return out


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Every number of S7b_results.json."""
    rows, tables, circuits = [], {a: [] for a in ARMS}, {a: [] for a in ARMS}
    q: dict[str, dict[str, list[float]]] = {a: {p: [] for p in PICKS} for a in ARMS}
    laps: dict[str, list[float | None]] = {a: [] for a in ARMS}
    for arm, by in find_runs(runs_dir).items():
        for seed in SEEDS:
            r = read_run(arm, seed, by[seed])
            r["Q"], r["Q_gentle"], r["Q_tight"] = {}, {}, {}
            for p in PICKS:
                t = test_table(runs_dir, r["run_id"], r[p]["unit"])
                r["Q"][p], r["Q_gentle"][p] = q_of(t), q_of(t, "gentle")
                r["Q_tight"][p] = q_of(t, "tight")
                q[arm][p].append(r["Q"][p])
                if p == "equal":
                    tables[arm].append(t)
            r["C"] = s11b().circuit_q(_saved(runs_dir, "circuits", r["run_id"], r["equal"]["unit"]))
            circuits[arm].append(r["C"])
            laps[arm].append(r["x_lap"])
            rows.append(r)
    band = s11().band
    arms = {}
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        arms[arm] = {
            "Q": {p: band(q[arm][p]) for p in PICKS},
            "Q_gentle": band([r["Q_gentle"]["equal"] for r in mine]),
            "Q_tight": band([r["Q_tight"]["equal"] for r in mine]),
            "C": band(circuits[arm]),
            "V": {p: band([r[p]["V"] for r in mine]) for p in PICKS},
            "pick_unit": {p: band([r[p]["unit"] for r in mine]) for p in PICKS},
            "pick_X": {p: band([r[p]["X"] for r in mine]) for p in PICKS},
            "chances": {s: band([r["chances"][s] for r in mine]) for s in ("equal", "all")},
            "same_pick_equal_all": sum(r["equal"]["unit"] == r["all"]["unit"] for r in mine),
            "pick_is_last": sum(r["equal"]["unit"] == r["last"]["unit"] for r in mine),
            "selection_steps": {
                s: band([r["selection_steps"][s] for r in mine]) for s in ("equal", "all")
            },
            "laps": sum(r["laps"] for r in mine),
            "x_lap_median": (None if math.isinf(m := finite_median(laps[arm])) else m),
            "low_group": low_group(q[arm]["equal"]),
            "circuits_all_finished": sum(c >= 1.0 for c in circuits[arm]),
            "training_min": band([r["training_min"] for r in mine]),
            "X_total": band([r["X_total"] for r in mine]),
        }
    stacked = {a: np.stack(tables[a]) for a in ARMS}
    hyp = judge(stacked, circuits, q, laps)
    by_band = {
        name: {
            f"{a} - {b}": s11().contrast(
                s11().quality(stacked[a]), weights, s11().quality(stacked[b])
            )
            for a, b in PAIRS
        }
        for name, weights in s11().BANDS.items()
    }
    return {
        "study": STUDY,
        "design": {
            "seeds": list(SEEDS),
            "budget_env_steps": BUDGET_STEPS,
            "dataset": s13().find_dataset(),
            "primary_pick": "validation rule, equal schedule (10 chances)",
            "picks": list(PICKS),
        },
        "arms": arms,
        "contrasts": by_band,
        "hypotheses": hyp,
        "baselines": baselines(runs_dir),
        "failure": failure(runs_dir, rows),
        "per_run": rows,
    }


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.integer | np.bool_):
        return x.item()
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, float) and math.isinf(x):
        return None
    return x


def print_results(made: dict[str, Any]) -> None:
    for arm, a in made["arms"].items():
        q = a["Q"]
        print(
            f"{arm:14s} Q equal {q['equal']['median']:.3f} all {q['all']['median']:.3f} "
            f"last {q['last']['median']:.3f}  C {a['C']['median']:.3f}  laps {a['laps']}/20  "
            f"low {a['low_group']}"
        )
    for name, h in made["hypotheses"].items():
        print(f"{name}: {'holds' if h['holds'] else 'does not hold'}")


# ── figures ─────────────────────────────────────────────────────────────────────────────────


def figures(made: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    colours = {
        "imitation": "#4c72b0",
        "dagger": "#55a868",
        "ga": "#c44e52",
        "random_search": "#8172b2",
    }
    rows = made["per_run"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, arm in enumerate(ARMS):
        mine = [r for r in rows if r["arm"] == arm]
        q = [r["Q"]["equal"] for r in mine]
        c = [r["C"] for r in mine]
        jitter = np.linspace(-0.18, 0.18, len(q))
        left.scatter(i + jitter, q, s=18, color=colours[arm])
        left.hlines(np.median(q), i - 0.3, i + 0.3, color="black", lw=2)
        right.scatter(i + jitter, c, s=18, color=colours[arm])
        right.hlines(np.median(c), i - 0.3, i + 0.3, color="black", lw=2)
    for ax, title in ((left, "Q on the 40 test roads"), (right, "C on the 23 circuits")):
        ax.set_xticks(range(len(ARMS)), ["imitation", "DAgger", "GA", "random search"])
        ax.set_ylim(0, 1.03)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    left.set_ylabel("average progress (median: black bar)")
    fig.suptitle("S7b: each seed's network picked on validation roads, 10 chances per run")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "S7b_seeds.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        ax.scatter(
            [r["Q"]["all"] for r in mine],
            [r["Q"]["equal"] for r in mine],
            s=18,
            color=colours[arm],
            label=arm.replace("_", " "),
        )
    ax.plot([0, 1], [0, 1], color="grey", lw=1)
    ax.set_xlabel("Q, picked among every examined checkpoint")
    ax.set_ylabel("Q, picked among the same 10 chances")
    ax.set_title("S7b: does the number of chances change the pick?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "S7b_schedule.png", dpi=130)
    plt.close(fig)


# ── the command ─────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--train", action="store_true", help="make the missing runs")
    parser.add_argument("--only-train", action="store_true", help="stop after training")
    parser.add_argument("--validate", action="store_true", help="validation and road drives")
    parser.add_argument("--drive", action="store_true", help="make the missing test drives")
    parser.add_argument("--drive-again", action="store_true", help="make every test drive again")
    parser.add_argument("--only-drive", action="store_true", help="stop after the drives")
    parser.add_argument("--figures", action="store_true", help="also draw the figures")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the results")
    args = parser.parse_args()
    if args.only_figures:
        figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    if args.train or args.only_train:
        train(args.runs_dir, args.workers)
        if args.only_train:
            return
    if args.validate:
        validate(args.runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(args.runs_dir, args.workers, args.drive_again)
        if args.only_drive:
            return
    made = _jsonable(analyse(args.runs_dir))
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    if args.figures:
        figures(made)


if __name__ == "__main__":
    main()
