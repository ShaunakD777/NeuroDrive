"""Study S5e (limitation L6.1b): what should the teacher show? Run from the repository root:

    uv run python scripts/study_s5e.py --train --workers 11       # 5 datasets and the 60 runs
    uv run python scripts/study_s5e.py --validate --workers 11    # their validation drives
    uv run python scripts/study_s5e.py --drive --workers 11       # test drives, then analyse
    uv run python scripts/study_s5e.py                            # only analyse
    uv run --with matplotlib python scripts/study_s5e.py --only-figures

Design and predictions: limitation L6.1b's Brief and docs/studies/S5e.md, written before any run.

**Arms.** Imitation of Study S13 (the expert's dataset on the 10 training roads, 45,842 frames),
seeds 20-29, trained again with one change each:

* ``wide``, ``fast``, ``both``, ``tight``: the second half of the lesson replaced. The first half
  is always S13's first ten drives, one whole drive per road (checked, frame for frame). The second
  half: short rescues from wide starts at rest; short drives that start too fast; half of each;
  whole drives on the four tight roads only (``RECIPES``);
* ``large``: S13's dataset, network [7, 32, 32, 2];
* ``racing``: S13's recipe driven by the racing expert (ADR-112), one random start more.

Every dataset has S13's size within 2 %. A run's config is its *twin*'s own ``config.yaml`` (S13's
imitation run of the same seed) with only the dataset, or only the layer sizes, changed. Twins start
from the same network (checked), except ``large``, whose network has another shape.

**The pick and the tests** are S13's: the validation rule (ADR-109), the training-deal rule beside
it, then the 40 test roads, the 23 circuits and S11's 40 roads. The gain of seed k is
Delta_k = Q(new run k) - Q(twin k), "clear" by S11's two bootstrap intervals.

Numbers go to docs/studies/S5e_results.json, pictures to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from collections.abc import Callable  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.experts import EXPERTS  # noqa: E402
from neurodrive.env.generate import tightest_radius  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.compare import run_series  # noqa: E402
from neurodrive.experiment.exam import EXAM_V1, exam_track  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume  # noqa: E402
from neurodrive.experiment.store import RunStore, _git_info  # noqa: E402
from neurodrive.learn.supervised.demos import (  # noqa: E402
    ARRAY_FIELDS,
    DemoDataset,
    merge_datasets,
    record_expert,
    save_dataset,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S5e_results.json"
S13_RESULTS = ROOT / "docs" / "studies" / "S13_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
DATASETS_DIR = ROOT / "data" / "demos"
SOURCE = "20261218-151336-expert-s13"  # the twins' dataset
CACHE = ".s5e_drives"  # under the runs folder
KINDS = ("circuits", "test", "s11_roads")  # the longest drives first

STUDY = "S5e"
ARMS = ("wide", "fast", "both", "tight", "large", "racing")
WHOLE = 10  # the first ten drives: one whole drive per training road, as in S13's dataset
SIZE_WITHIN = 0.02  # a dataset's frames against S13's
LARGE = [7, 32, 32, 2]
T3_EPOCH = 99
V_FROM = 51  # V_late (S5g): the mean V over the examined epochs from here to 300
HARD_STEER, HARD_BRAKE = 0.29, -0.7
# What an arm may change from its twin's config (dotted keys). Anything else is refused.
NEW_LESSON = frozenset({"tag", "data.dataset", "data.sha256"})
ALLOWED = {a: NEW_LESSON for a in ARMS} | {"large": frozenset({"tag", "network.layer_sizes"})}

# The parts of a lesson: ``record_expert``'s random starts. A part with ``whole`` also drives the
# exam's ten starts, start k on road k.
_RESCUE = {"random_lateral_m": 3.0, "random_heading_rad": 0.349, "random_cut_s": 2.0}
_TOO_FAST = {"random_overspeed_mps": 8.0, "random_cut_s": 2.0}  # from S13's mild 1 m, 0.1 rad
RECIPES: dict[str, list[dict[str, Any]]] = {
    "wide": [{"whole": True, "random_starts": 380, "seed": 0, **_RESCUE}],
    "fast": [{"whole": True, "random_starts": 380, "seed": 0, **_TOO_FAST}],
    "both": [
        {"whole": True, "random_starts": 190, "seed": 0, **_RESCUE},
        {"random_starts": 190, "seed": 1, **_TOO_FAST},  # seed 1: other places than the rescues
    ],
    "tight": [
        {"whole": True, "random_starts": 0, "seed": 0},
        {"roads": "tight", "random_starts": 10, "seed": 0},
    ],
    "racing": [{"whole": True, "random_starts": 11, "seed": 0, "teacher": "racing_expert"}],
}


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once (through S13's own loader)."""
    if name not in ("study_s13", "study_s5d"):
        return script("study_s13").script(name)
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s13() -> ModuleType:
    return script("study_s13")


def s11b() -> ModuleType:
    return script("study_s11b")


def s11() -> ModuleType:
    return script("study_s11")


def seeds() -> tuple[int, ...]:
    return tuple(s11().SEEDS)


# ── the lessons ─────────────────────────────────────────────────────────────────────────────


def teacher_of(arm: str) -> str:
    """The teacher of an arm: a name of ``EXPERTS``, which is also its datasets' teacher kind."""
    return RECIPES.get(arm, [{}])[0].get("teacher", "expert")


@cache
def training_tracks() -> tuple[Track, ...]:
    return tuple(Track.from_json(ROOT / "tracks" / f"{r}.json") for r in s13().training_roads())


def record(arm: str) -> DemoDataset:
    """Drive an arm's recipe: one recording per part, joined in order."""
    parts = []
    for i, part in enumerate(RECIPES[arm], start=1):
        starts = {k: v for k, v in part.items() if k not in ("whole", "roads", "teacher")}
        made = record_expert(
            [t for t in training_tracks() if part.get("roads", "") in t.name],
            start_fractions=EXAM_V1.start_fractions if part.get("whole") else (),
            lateral_offsets=EXAM_V1.lateral_offsets if part.get("whole") else (),
            target_laps=EXAM_V1.target_laps,
            params=EXPERTS[teacher_of(arm)],
            **starts,
        )
        parts.append(made)
        if len(RECIPES[arm]) > 1:  # the name a merged episode keeps of its source
            made.meta["dataset_id"] = f"s5e-{arm}-part-{i}"
    return parts[0] if len(parts) == 1 else merge_datasets(parts)


def shares(label: np.ndarray) -> dict[str, float]:
    """The shares of frames that steer hard and that brake hard. Example: steers 0.5, 0.1, -0.4,
    0.0 give a hard-steering share of 0.5."""
    return {
        "hard_steering": float(np.mean(np.abs(label[:, 0]) > HARD_STEER)),
        "hard_braking": float(np.mean(label[:, 1] < HARD_BRAKE)),
    }


def same_first_half(mine: DemoDataset, source: DemoDataset) -> bool:
    """Whether the first ten drives of two datasets are the same, frame for frame."""
    a, b = mine.episode < WHOLE, source.episode < WHOLE
    return all(
        np.array_equal(getattr(mine, name)[a], getattr(source, name)[b]) for name in ARRAY_FIELDS
    )


def check_dataset(arm: str, data: DemoDataset, source: DemoDataset) -> None:
    """Refuse a lesson with another teacher or other roads, of another size than S13's, or (for
    the first expert's) whose first half is not S13's."""
    if data.meta["teacher"]["kind"] != teacher_of(arm):
        raise SystemExit(f"the {arm} dataset's teacher is {data.meta['teacher']['kind']}")
    if data.roads != source.roads:
        raise SystemExit(f"the {arm} dataset is not on S13's ten roads in S13's order")
    if abs(data.n_frames / source.n_frames - 1.0) > SIZE_WITHIN:
        raise SystemExit(f"the {arm} dataset has {data.n_frames} frames, S13's {source.n_frames}")
    if teacher_of(arm) == "expert" and not same_first_half(data, source):
        raise SystemExit(f"the {arm} dataset's first {WHOLE} drives are not S13's")


def find_dataset(arm: str, folder: Path = DATASETS_DIR) -> str | None:
    """The id of an arm's dataset (``large``: S13's own), or None."""
    if arm not in RECIPES:
        return SOURCE
    name = f"*-{teacher_of(arm)}-s5e-{arm}"
    found = sorted(p.name for p in folder.glob(name) if p.is_dir())
    if len(found) > 1:
        raise SystemExit(f"several s5e-{arm} datasets: {found}; keep one")
    return found[0] if found else None


def ensure_dataset(arm: str, folder: Path = DATASETS_DIR) -> str:
    """Record an arm's dataset if it is missing, then check it against S13's."""
    found = find_dataset(arm, folder)
    if found is None:
        about = {**_git_info(), "recipe": RECIPES[arm]}
        found = save_dataset(record(arm), folder, f"s5e-{arm}", provenance=about).name
    if arm in RECIPES:
        check_dataset(arm, DemoDataset.load(folder / found), DemoDataset.load(folder / SOURCE))
    return found


def lesson_numbers(arm: str) -> dict[str, Any]:
    """What a lesson shows: drives, endings, frames, and how often it steers or brakes hard."""
    name = find_dataset(arm)
    assert name is not None
    data = DemoDataset.load(DATASETS_DIR / name)
    return {
        "dataset": name,
        "frames": data.n_frames,
        "drives": len(data.meta["episodes"]),
        "endings": dict(Counter(e["status"] for e in data.meta["episodes"])),
        **shares(data.label),
    }


# ── the configs and the runs ────────────────────────────────────────────────────────────────


def tag_of(arm: str, seed: int) -> str:
    return f"s5e-{arm}-s{seed}"


def s5e_config(twin: dict[str, Any], arm: str, seed: int, dataset: str) -> dict[str, Any]:
    """The twin's resolved config with the arm's dataset, or the larger network; nothing else."""
    data = copy.deepcopy(twin)
    if data.get("seed") != seed or data.get("method") != "imitation":
        got = f"{data.get('method')} seed {data.get('seed')}"
        raise ValueError(f"the twin of imitation seed {seed} is {got}")
    data["tag"] = tag_of(arm, seed)
    if arm == "large":
        data["network"]["layer_sizes"] = list(LARGE)
    else:
        data["data"]["dataset"] = dataset
        data["data"]["sha256"] = None
    return data


def check_config(twin: dict[str, Any], mine: dict[str, Any], arm: str) -> None:
    """Refuse a config that changes anything but the arm's own thing, or does not change it."""
    changed = s13().changed_keys(twin, mine)
    if extra := changed - ALLOWED[arm]:
        raise ValueError(f"the {arm} config changes more than its lesson: {sorted(extra)}")
    wanted = "network.layer_sizes" if arm == "large" else "data.dataset"
    if wanted not in changed:
        raise ValueError(f"the {arm} config does not change {wanted}")


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S5e run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for meta_path in sorted(runs_dir.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], meta_path.parent))
    return out


def _train_job(job: tuple[str, str, dict[str, Any]]) -> str:
    """Train one config, or finish its killed run exactly where it stopped (``nd resume``)."""
    sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(data["tag"], []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config(), runs_dir=runs_dir), store)
    else:
        store = s13().train_from(data, runs_dir, {"sweep": sweep_id, "study": STUDY})
    last = store.read_metrics()[-1]
    return f"{store.path.name}, {last['unit']} units, {last['wall_clock_s'] / 60:.1f} min training"


def train(runs_dir: Path, workers: int) -> None:
    """Record the missing datasets, then make the missing runs (and finish killed ones)."""
    datasets = {arm: ensure_dataset(arm) for arm in ARMS}
    twins, found = s13().find_runs(runs_dir)["imitation"], study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = []
    for arm in ARMS:
        for seed in seeds():
            if any(s == "completed" for s, _ in found.get(tag_of(arm, seed), [])):
                continue
            twin = RunStore.open(twins[seed]).read_config()
            data = s5e_config(twin, arm, seed, datasets[arm])
            check_config(twin, data, arm)
            jobs.append((f"{when}-s5e-{arm}", str(runs_dir), data))
    print(f"{datetime.now():%H:%M:%S} {datasets}; {len(jobs)} runs, {workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): job[2]["tag"] for job in jobs}
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} runs failed; run --train again to finish them")


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run folder}} of the 60 runs; stops when one is missing."""
    found: dict[str, dict[int, Path]] = {}
    runs, missing = study_runs(runs_dir), []
    for arm in ARMS:
        found[arm] = {}
        for seed in seeds():
            done = [p for s, p in runs.get(tag_of(arm, seed), []) if s == "completed"]
            if len(done) == 1:
                found[arm][seed] = done[0]
            else:
                missing.append(f"{tag_of(arm, seed)} ({len(done)} completed)")
    if missing:
        raise SystemExit(f"missing S5e runs: {', '.join(missing)}")
    return found


# ── validation and test drives ──────────────────────────────────────────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    """One checkpoint on the validation and training roads (here: a worker finds it by name)."""
    return s13()._validate_job(job)


def validate(runs_dir: Path, workers: int) -> None:
    """Every checkpoint of every S5e run on the 8 validation roads and on its training deal."""
    roads, jobs = val.validation_roads(), []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            store = RunStore.open(path)
            mine = val.run_training_roads(store.read_config(), store.read_meta())
            series = run_series(store)
            assert series is not None and mine is not None
            for c in series.checkpoints:
                done = val.is_current(store.load_selection("validation", c.unit), roads)
                done = done and val.is_current(store.load_selection("training_roads", c.unit), mine)
                if not done:
                    jobs.append((str(path), c.unit))
    s11b()._run(jobs, _validate_job, workers, "checkpoints on validation and training roads")


def drive_file(runs_dir: Path, kind: str, run_id: str, unit: int) -> Path:
    return runs_dir / CACHE / kind / f"{run_id}-u{unit}.json"


def _drive_job(job: tuple[str, str, str, int]) -> str:
    """Drive one network on every road of one kind and save what S11 keeps of each drive."""
    folder, kind, run_id, unit = job
    policy_for = val.policy_of(RunStore.open(Path(folder) / run_id), unit)
    roads, drives = s11b().road_set(kind), {}
    for track in roads.tracks:
        part, _ = exam_track(track, policy_for, s11b().spec_on(kind, track))
        drives[track.name] = [{k: e[k] for k in s11().KEPT} for e in part.episodes]
    path = drive_file(Path(folder), kind, run_id, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"roads": roads.sha256, "drives": drives}, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path.name


def load_drives(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any] | None:
    """S5e's saved drives of one kind, or None when there are none for today's roads."""
    path = drive_file(runs_dir, kind, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == s11b().road_set(kind).sha256 else None


def saved(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any]:
    found = load_drives(runs_dir, kind, run_id, unit)
    if found is None:
        raise SystemExit(f"no {kind} drives for {run_id} unit {unit}; run --drive first")
    return found


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all): both picks on the circuits and the test roads,
    the validation pick on S11's roads."""
    picks = []
    for by in find_runs(runs_dir).values():
        for seed, path in by.items():
            r = s13().read_multi("imitation", seed, path)
            picks.append((path.name, r["valid"]["unit"], r["train"]["unit"]))
    jobs = []
    for kind in KINDS:
        for run_id, valid, training in picks:
            units = [valid] if kind == "s11_roads" else dict.fromkeys((valid, training))
            for unit in units:
                if again or load_drives(runs_dir, kind, run_id, unit) is None:
                    jobs.append((str(runs_dir), kind, run_id, unit))
    s11b()._run(jobs, _drive_job, workers, "networks on circuits, test roads and S11's roads")


# ── reading a run ───────────────────────────────────────────────────────────────────────────


def v_late(curve: dict[int, float]) -> float:
    """S5g's measure of the collapse: the mean V over the examined epochs 51 to 300. Example:
    0.9 at epoch 50, 0.3 at 60 and 0.1 at 70 give 0.2."""
    return float(np.mean([v for u, v in curve.items() if u >= V_FROM]))


def whole_drives_kept(held_back: list[int]) -> int:
    """How many of the first ten drives a run learned from (``held_back``: its validation
    episodes). Example: episodes 3, 7 and 250 held back leave 8."""
    return WHOLE - sum(e < WHOLE for e in held_back)


def read_side(seed: int, path: Path) -> dict[str, Any]:
    """One run as S13 reads it, with its V over the epochs and the frames it learned from."""
    r = s13().read_multi("imitation", seed, path)
    store = RunStore.open(path)
    series = run_series(store)
    assert series is not None
    r["V"] = {c.unit: float(c.validation) for c in series.checkpoints}  # type: ignore[arg-type]
    r["V_late"] = v_late(r["V"])
    about = store.read_meta()["dataset"]
    r["train_frames"] = about["train_frames"]
    r["whole_drives_kept"] = whole_drives_kept(about["val_episodes"])
    return r


def _side_job(job: tuple[int, str]) -> dict[str, Any]:
    return read_side(job[0], Path(job[1]))


def endings(drives: dict[str, Any], band: str) -> dict[str, float]:
    """How the drives on one band's roads ended, as shares. Example: 3 finished and 1 crashed
    give {"crashed": 0.25, "finished": 0.75}."""
    ends = Counter(e["status"] for road, eps in drives.items() if band in road for e in eps)
    n = sum(ends.values())
    return {status: count / n for status, count in sorted(ends.items())}


def scored(
    get: Callable[[str, int], dict[str, Any]], r: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """A run with its scores on every test, and its tables: the pick's (``pick``), the training
    rule's (``train``) and on S11's roads (``s11``). ``get(kind, unit)`` gives the drives."""
    r, u, tu = copy.deepcopy(r), r["valid"]["unit"], r["train"]["unit"]
    scores, pick = s13().test_scores(get("test", u), get("circuits", u))
    t_scores, train_table = s13().test_scores(get("test", tu), get("circuits", tu))
    on_s11 = s11b().table_of(get("s11_roads", u), s11b().s11_roads())
    r |= scores | {"Q_s11": s11b().q_all(on_s11), "tight_endings": endings(get("test", u), "tight")}
    r["train"] |= t_scores
    return r, {"pick": pick, "train": train_table, "s11": on_s11}


# ── the summaries ───────────────────────────────────────────────────────────────────────────


def mean_endings(sides: list[dict[str, Any]]) -> dict[str, float]:
    """The mean over the seeds of how the drives on the tight test roads ended."""
    names = sorted({k for s in sides for k in s["tight_endings"]})
    return {k: float(np.mean([s["tight_endings"].get(k, 0.0) for s in sides])) for k in names}


def arm_summary(
    rows: list[dict[str, Any]], new: dict[str, np.ndarray], twin: dict[str, np.ndarray]
) -> dict[str, Any]:
    """One arm's gains and medians. ``new``, ``twin``: {table name: (seeds, 20, 2)}."""
    s7, quality, bands = script("study_s7"), s11().quality, s11().BANDS
    sides = ("new", "twin")

    def paired(key: str) -> dict[str, Any]:
        mine, theirs = ([r[s][key] for r in rows] for s in sides)
        d = s7.paired(mine, theirs, s11().BOOTSTRAP_SEED)
        return {**d, "sign": int(d["ci"][0] > 0) - int(d["ci"][1] < 0)}

    def both(key: str) -> dict[str, Any]:
        return {s: s7.band([r[s][key] for r in rows]) for s in sides}

    gain = quality(new["pick"]) - quality(twin["pick"])
    rule = quality(new["train"]) - quality(new["pick"])
    return {
        "delta_test": {b: s11().contrast(gain, w) for b, w in bands.items()},
        "delta_s11_roads": s11().contrast(quality(new["s11"]) - quality(twin["s11"]), bands["all"]),
        "delta_circuits": paired("Q_circuits"),
        "delta_exam_heldout": paired("Q_exam_heldout"),
        "delta_V_late": paired("V_late"),
        "training_pick_minus_validation_pick": s11().contrast(rule, bands["all"]),
        **{
            k: both(k)
            for k in ("Q_test", "Q_test_gentle", "Q_test_tight", "Q_circuits", "Q_s11", "V_late")
        },
        "abs_M": {s: s13().one_sidedness([r[s]["M_test"] for r in rows]) for s in sides},
        "units": {s: [r[s]["valid"]["unit"] for r in rows] for s in sides},
        "V_picked": {s: s7.band([r[s]["valid"]["V"] for r in rows]) for s in sides},
        "train_frames": [r["new"]["train_frames"] for r in rows],
        "whole_drives_kept": [r["new"]["whole_drives_kept"] for r in rows],
        "tight_endings": {s: mean_endings([r[s] for r in rows]) for s in sides},
    }


def curves(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """The median V over the seeds at every epoch that all ten runs of a side examined."""
    out = {}
    for side in ("new", "twin"):
        runs = [r[side]["V"] for r in rows]
        common = sorted(set.intersection(*(set(v) for v in runs)))
        out[side] = {str(u): float(np.median([v[u] for v in runs])) for u in common}
    return out


def judge(
    stats: dict[str, dict[str, Any]], v_99: dict[str, float], both_minus_dagger: dict[str, Any]
) -> dict[str, Any]:
    """T1-T6 of the Brief. ``v_99``: the median V at epoch 99 of ``both`` and of its twins."""

    def verdict(c: dict[str, Any], holds: bool) -> dict[str, Any]:
        return {"holds": holds, "difference": c["estimate"], "sign": c["sign"]}

    t1, t2 = stats["both"]["delta_test"]["tight"], stats["tight"]["delta_test"]["tight"]
    t5, t6 = stats["large"]["delta_test"]["all"], stats["racing"]["delta_test"]["all"]
    return {
        "T1": verdict(t1, t1["sign"] > 0),
        "T2": verdict(t2, t2["sign"] <= 0),
        "T3": {"holds": v_99["new"] > v_99["twin"], **v_99},
        "T4": verdict(both_minus_dagger, both_minus_dagger["sign"] < 0),
        "T5": verdict(t5, t5["sign"] <= 0),
        "T6": verdict(t6, t6["sign"] < 0),
    }


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rule written before the runs: the run whose validation pick lost the most test Q
    against its twin (ties: the lowest seed, then the arms' order); if none lost, the one with the
    lowest tight Q."""

    def order(r: dict[str, Any]) -> tuple[int, int]:
        return r["seed"], ARMS.index(r["arm"])

    worst = min(rows, key=lambda r: (-r["lost"], *order(r)))
    if worst["lost"] <= 0:
        worst = min(rows, key=lambda r: (r["new"]["Q_test_tight"], *order(r)))
    return {
        "arm": worst["arm"],
        "seed": worst["seed"],
        "lost": worst["lost"],
        "lost_any": worst["lost"] > 0,
        "new": {"run_id": worst["new"]["run_id"], "unit": worst["new"]["valid"]["unit"]},
        "twin": {"run_id": worst["twin"]["run_id"], "unit": worst["twin"]["valid"]["unit"]},
    }


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Both twins from the start where the new pick got least far, on the test road where it got
    least far (ties: the earliest road, the lowest start), each beside its own teacher."""
    f = pick_failure(rows)
    n, w = f["new"], f["twin"]
    drives = saved(runs_dir, "test", n["run_id"], n["unit"])
    names = s11b().test_roads().names
    means = [s11()._mean_progress(drives[name]) for name in names]
    road = int(np.argmin(means))  # argmin keeps the first of equals
    episodes = drives[names[road]]
    start = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    track = s11b().test_roads().tracks[road]
    twin = s13()._saved_multi(runs_dir, "test", w["run_id"], w["unit"])
    replay, mine = script("study_s5d").replay, EXPERTS[teacher_of(f["arm"])]
    return {
        **f,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "road_progress_new": means[road],
        "road_progress_twin": s11()._mean_progress(twin[names[road]]),
        "start_index": start,
        "new_replay": replay(runs_dir / n["run_id"], n["unit"], track, start, mine),
        "twin_replay": replay(runs_dir / w["run_id"], w["unit"], track, start, EXPERTS["expert"]),
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def guards(
    runs_dir: Path, rows: list[dict[str, Any]], dagger: dict[int, dict[str, Any]]
) -> dict[str, int]:
    """Before any new number is trusted: S13's imitation and DAgger runs give S13's stored picks,
    V and Q; twins start from the same network (not ``large``); configs differ only as allowed."""
    stored = json.loads(S13_RESULTS.read_text(encoding="utf-8"))["per_run"]
    by = {(r["arm"], r["seed"]): r["multi"] for r in stored}
    read = {("imitation", r["seed"]): r["twin"] for r in rows}
    read |= {("dagger", k): r for k, r in dagger.items()}
    for key, r in read.items():
        old = by[key]
        same = all(r["valid"][k] == old["valid"][k] for k in ("unit", "V"))
        if not same or r["Q_test"] != old["Q_test"] or r["run_id"] != old["run_id"]:
            raise SystemExit(f"{r['run_id']}: its pick, V or Q differs from S13's")
    same_start = 0
    for r in rows:
        a, b = runs_dir / r["new"]["run_id"], runs_dir / r["twin"]["run_id"]
        check_config(RunStore.open(b).read_config(), RunStore.open(a).read_config(), r["arm"])
        if r["arm"] != "large":
            if not s13().same_start(a, b):
                raise SystemExit(f"{a.name} does not start from its twin's network")
            same_start += 1
    return {
        "s13_runs_equal_stored": len(read),
        "same_first_network": same_start,
        "configs_only_the_lesson": len(rows),
    }


def stacked(tables: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Every seed's tables as one array per name, in the order given."""
    return {name: np.stack([t[name] for t in tables]) for name in tables[0]}


def written(side: dict[str, Any]) -> dict[str, Any]:
    """A run's row as the results file keeps it: without its curve, and no infinity."""
    kept = {k: v for k, v in side.items() if k != "V"}
    return {**kept, "x_lap": s13().finite(side["x_lap"])}


# ── post hoc: asked after the results were seen ─────────────────────────────────────────────

PAIRS = (("both", "wide"), ("both", "fast"), ("wide", "fast"))


def lesson_gaps(quality: dict[str, np.ndarray]) -> dict[str, Any]:
    """How far one lesson's networks get beyond another's, seed by seed. ``quality[arm]`` is
    (seeds, 20 roads); the runs of one seed start from the same network, so they are paired."""
    return {
        f"{a}_minus_{b}": {
            band: s11().contrast(quality[a] - quality[b], w) for band, w in s11().BANDS.items()
        }
        for a, b in PAIRS
    }


def unfinished_roads(quality: np.ndarray, names: list[str]) -> dict[str, dict[str, Any]]:
    """The roads (a road and its mirror image count as one) that some seed does not finish from
    every start: how many seeds, and the mean and lowest progress over the seeds."""
    return {
        name: {
            "seeds_below_1": int(np.sum(q < 1.0)),
            "mean": float(q.mean()),
            "lowest": float(q.min()),
        }
        for name, q in zip(names, quality.T, strict=True)
        if np.any(q < 1.0)
    }


def labels_used(path: Path, unit: int) -> int:
    """Frames a DAgger run had the expert label up to ``unit``, the recorded dataset included."""
    row = next(r for r in RunStore.open(path).read_metrics() if r["unit"] == unit)
    return int(row["demo_frames_total"] + row["teacher_queries_total"])


def post_hoc(
    runs_dir: Path,
    quality: dict[str, np.ndarray],
    dagger_quality: np.ndarray,
    dagger: list[dict[str, Any]],
) -> dict[str, Any]:
    roads = s11b().test_roads()
    names = [n for n in roads.names if not n.endswith("_mirror")]
    sharpest = {t.name: round(tightest_radius(t), 1) for t in roads.tracks}
    missed = {
        "both": unfinished_roads(quality["both"], names),
        "dagger": unfinished_roads(dagger_quality, names),
    }
    labels = [labels_used(runs_dir / r["run_id"], r["valid"]["unit"]) for r in dagger]
    return {
        "lesson_gaps": lesson_gaps(quality),
        "unfinished_roads": missed,
        "sharpest_bend_m": {n: sharpest[n] for n in names},
        "dagger_labels_at_pick": script("study_s7").band(labels),
    }


def analyse(runs_dir: Path, workers: int) -> dict[str, Any]:
    """Score every pair of twins, give the verdicts, replay the failure, write the file."""
    for arm in RECIPES:
        if find_dataset(arm) is None:
            raise SystemExit(f"no s5e-{arm} dataset; run --train first")
        ensure_dataset(arm)
    runs, s13_runs = find_runs(runs_dir), s13().find_runs(runs_dir)
    jobs = {(arm, k): (k, str(p)) for arm, by in runs.items() for k, p in by.items()}
    jobs |= {("twin", k): (k, str(s13_runs["imitation"][k])) for k in seeds()}
    with ProcessPoolExecutor(workers) as pool:
        sides = dict(zip(jobs, pool.map(_side_job, jobs.values()), strict=True))

    def score(r: dict[str, Any], load: Any) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        return scored(lambda kind, unit: load(runs_dir, kind, r["run_id"], unit), r)

    theirs = s13()._saved_multi
    twins = {k: score(sides["twin", k], theirs) for k in seeds()}
    dagger = {
        k: score(s13().read_multi("dagger", k, s13_runs["dagger"][k]), theirs) for k in seeds()
    }
    twin_tables = stacked([twins[k][1] for k in seeds()])
    dagger_quality = s11().quality(stacked([dagger[k][1] for k in seeds()])["pick"])
    rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}
    shown: dict[str, Any] = {}
    against: dict[str, Any] = {}
    quality: dict[str, np.ndarray] = {}
    for arm in ARMS:
        group, made = [], []
        for k in seeds():  # twins matched by their seed, never by position
            new, tables = score(sides[arm, k], saved)
            twin = twins[k][0]
            lost = twin["Q_test"] - new["Q_test"]
            group.append({"arm": arm, "seed": k, "new": new, "twin": twin, "lost": lost})
            made.append(tables)
        mine = stacked(made)
        stats[arm], shown[arm] = arm_summary(group, mine, twin_tables), curves(group)
        quality[arm] = s11().quality(mine["pick"])
        against[arm] = {
            b: s11().contrast(quality[arm], w, dagger_quality) for b, w in s11().BANDS.items()
        }
        rows += group
    guard = guards(runs_dir, rows, {k: r for k, (r, _) in dagger.items()})
    v_99 = {s: shown["both"][s][str(T3_EPOCH)] for s in ("new", "twin")}
    result = {
        "study": STUDY,
        "design": {
            "seeds": list(seeds()),
            "source_dataset": SOURCE,
            "recipes": RECIPES,
            "large": LARGE,
            "training_roads": s13().training_roads(),
            "validation_roads": val.validation_roads().names,
            "test_roads": len(s11b().test_roads().names),
            "circuits": len(s11b().circuits().names),
            "bootstrap": {"resamples": s11().RESAMPLES, "seed": s11().BOOTSTRAP_SEED},
        },
        "guards": guard,
        "lessons": {("s13" if a == "large" else a): lesson_numbers(a) for a in ARMS},
        "predictions": judge(stats, v_99, against["both"]["all"]),
        "arms": stats,
        "minus_dagger": against,
        "dagger": {
            k: script("study_s7").band([r[k] for r, _ in dagger.values()])
            for k in ("Q_test", "Q_test_gentle", "Q_test_tight", "Q_circuits")
        },
        "curves": shown,
        "failure": failure(runs_dir, rows),
        "post_hoc": post_hoc(runs_dir, quality, dagger_quality, [r for r, _ in dagger.values()]),
        "per_run": [{**r, "new": written(r["new"]), "twin": written(r["twin"])} for r in rows],
    }
    text = json.dumps(result, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print_results(result)
    return result


def print_results(made: dict[str, Any]) -> None:
    print(f"S5e: written to {RESULTS_FILE.relative_to(ROOT).as_posix()}")
    print(f"  guards: {made['guards']}")
    for name, p in made["predictions"].items():
        shown = {k: v for k, v in p.items() if k != "holds"}
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {shown}")
    for arm, a in made["arms"].items():
        d, q = a["delta_test"], a["Q_test"]
        print(
            f"  {arm:7s} Q {q['twin']['median']:.3f} -> {q['new']['median']:.3f}"
            + "".join(f"  {b} {d[b]['estimate']:+.3f} ({d[b]['sign']:+d})" for b in d)
            + f"  circuits {a['delta_circuits']['estimate']:+.3f}"
            + f"  V_late {a['delta_V_late']['estimate']:+.3f}"
        )
    f = made["failure"]
    print(f"  failure: {f['arm']} seed {f['seed']} lost {f['lost']:+.3f} on {f['road']}")


# ── the figures ─────────────────────────────────────────────────────────────────────────────

NEW, TWIN = "#2a78d6", "#9a9a9a"  # one hue for the new runs; the twins are context
NAMES = {
    "wide": "wide: rescues from rest",
    "fast": "fast: starts too fast",
    "both": "both: half of each",
    "tight": "tight: laps on tight roads",
    "large": "large: bigger network",
    "racing": "racing: racing expert",
}


def _delta_figure(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    """Every seed's gain on the tight and on all test roads, per lesson."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), sharey=True)
    panels = (
        ("tight", "The 20 tight test roads", "Q_test_tight"),
        ("all", "All 40 test roads", "Q_test"),
    )
    for ax, (band, title, key) in zip(axes, panels, strict=True):
        for i, arm in enumerate(ARMS):
            y, c = len(ARMS) - 1 - i, made["arms"][arm]["delta_test"][band]
            values = [r["new"][key] - r["twin"][key] for r in made["per_run"] if r["arm"] == arm]
            spread = 0.4 * (np.arange(len(values)) / max(len(values) - 1, 1) - 0.5)
            ax.scatter(values, y + spread, s=46, color=NEW, edgecolor="white", linewidth=1.2,
                       zorder=3)  # fmt: skip
            ax.plot([c["estimate"]] * 2, [y - 0.36, y + 0.36], color=f.INK, lw=2.2, zorder=4)
            mark = {1: "▲", -1: "▼", 0: "·"}[c["sign"]]
            ax.text(1.01, y, f"{c['estimate']:+.2f} {mark}", va="center", color=f.INK,
                    transform=ax.get_yaxis_transform(), fontsize=9)  # fmt: skip
        ax.axvline(0.0, color=f.INK_2, linewidth=1.0)
        ax.set_yticks(range(len(ARMS)), [NAMES[a] for a in reversed(ARMS)])
        ax.set_ylim(-0.6, len(ARMS) - 0.4)
        ax.set_xlabel("Δ Q, new lesson − S13's lesson (above 0: further)")
        ax.set_title(title, fontsize=11, loc="left", color=f.INK)
        ax.grid(axis="x", color=f.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Each dot is one seed against its twin; black tick and number: median;"
        " ▲/▼: clearly above/below 0",
        fontsize=11, x=0.01, ha="left", color=f.INK,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "S5e_delta.png", dpi=150)
    plt.close(fig)


def _curve_figure(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    """The median V over the epochs, one panel per lesson, its twins in grey."""
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.0), sharex=True, sharey=True)
    for ax, arm in zip(axes.flat, ARMS, strict=True):
        for side, colour, name in (("twin", TWIN, "S13's lesson"), ("new", NEW, "new lesson")):
            c = made["curves"][arm][side]
            ax.plot([int(u) for u in c], list(c.values()), color=colour, linewidth=2, label=name)
        ax.set_title(NAMES[arm], fontsize=10.5, loc="left", color=f.INK)
        ax.set_ylim(0.0, 1.0)
        ax.grid(axis="y", color=f.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("median V, 8 validation roads")
    axes[0, 0].legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "S5e_curves.png", dpi=150)
    plt.close(fig)


def draw_figures(made: dict[str, Any], out: Path = FIGURES_DIR) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    f = script("study_s11_figures")
    out.mkdir(parents=True, exist_ok=True)
    _delta_figure(plt, f, made, out)
    _curve_figure(plt, f, made, out)
    print(f"figures: {', '.join(p.name for p in sorted(out.glob('S5e_*.png')))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the datasets and the runs")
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
    if args.only_figures:
        draw_figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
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
    made = analyse(runs_dir, args.workers)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
