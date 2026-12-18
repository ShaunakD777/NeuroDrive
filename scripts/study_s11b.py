"""Study S11b: does choosing on validation roads pick networks that drive unseen roads better?

Run from the repository root:

    uv run python scripts/study_s11b.py --validate --workers 11     # the validation drives
    uv run python scripts/study_s11b.py --drive --workers 11        # test drives, then analyse
    uv run python scripts/study_s11b.py                             # only analyse
    uv run --with matplotlib python scripts/study_s11b.py --only-figures

Design and predictions: the L5.2 Brief and docs/studies/S11b.md, written before any S11b drive
(ADR-109). Nothing is trained: S11's 130 runs (13 arms x seeds 20-29) are re-read as S11 read
them, no checkpoint past 10 M of total experience.

**Two rules per run.** The *training pick* is S11's first rule for the arm (the protocol's rule,
or S10's fastest-lap rule for the hybrids that continue a network). The *validation pick* is
``compare.select_checkpoint(series, "validation")`` over the same checkpoints: the highest V, the
average progress of 40 drives on the 8 validation roads (``experiment/validate.py``), then the
earliest.

**The tests.** The 40 fresh test roads of tracks/test/ (10 gentle and 10 tight layouts with their
mirror images; the exam's 10 starts, mirrored on a mirrored road, 2 laps), and the 23 circuits of
tracks/circuits/ (the exam's 5 start positions centred, 1 lap). Q is S11's: a road's average
progress, a road and its mirror image averaged first. Delta = Q(validation pick) - Q(training
pick). S11's own roads and the exam's held-out tracks are read too, without a verdict.

**Clear** (S11's ``contrast``): two bootstrap 95 % intervals exclude 0 on the same side (10,000
resamples, seed 2026), one over the runs, one over runs and roads together.

Numbers go to docs/studies/S11b_results.json (the same bytes on every analysis of the same
drives), pictures to docs/studies/figures/ (``study_s11b_figures.py``).
"""

import os

# One thread per process: the drives go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from datetime import datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.generate import tightest_radius  # noqa: E402
from neurodrive.env.policies import network_policy  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.compare import (  # noqa: E402
    RunSeries,
    run_series,
    select_checkpoint,
)
from neurodrive.experiment.exam import EXAM_V1, ExamSpec, exam_track  # noqa: E402
from neurodrive.experiment.racing_line import bends  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.experiment.teachers import checkpoint_sha256  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "tracks" / "test"
CIRCUITS_DIR = ROOT / "tracks" / "circuits"
RESULTS_FILE = ROOT / "docs" / "studies" / "S11b_results.json"
S11_RESULTS = ROOT / "docs" / "studies" / "S11_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CACHE = ".s11b_drives"  # under the runs folder

STUDY = "S11b"
SAMPLE = 6  # V2: at most this many checkpoints a run, evenly spread, plus both picks
MIN_RHO = 4  # V2: runs with fewer distinct networks sampled have no rho
V1_LIMIT = 0.10
V2_LIMIT = 0.6
CIRCUIT_SPEC = replace(EXAM_V1, lateral_offsets=(0.0,), target_laps=1)
KINDS = ("test", "circuits", "s11_roads")
FPS = 30


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once: S11's reader, roads and
    statistics are reused unchanged (and through it S10's rules, S7's and S9's helpers)."""
    if name != "study_s11":
        return script("study_s11").script(name)
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s11() -> ModuleType:
    return script("study_s11")


# ── the roads ───────────────────────────────────────────────────────────────────────────────


def _test_files() -> list[Path]:
    """The 40 test roads in S11's order: gentle_01, gentle_01_mirror, ..., tight_10_mirror."""
    return [
        TEST_DIR / f"test_{band}_{i:02d}{end}.json"
        for band in ("gentle", "tight")
        for i in range(1, 11)
        for end in ("", "_mirror")
    ]


@cache
def test_roads() -> val.RoadSet:
    return val.RoadSet.from_files(_test_files())


@cache
def circuits() -> val.RoadSet:
    return val.RoadSet.from_files(sorted(CIRCUITS_DIR.glob("circuit_*.json")))


@cache
def s11_roads() -> val.RoadSet:
    return val.RoadSet.from_files([s11().ROADS_DIR / f"{t.name}.json" for t in s11().roads()])


def road_set(kind: str) -> val.RoadSet:
    return {"test": test_roads, "circuits": circuits, "s11_roads": s11_roads}[kind]()


def spec_on(kind: str, track: Track) -> ExamSpec:
    """The starts a road is driven from: the exam's 10 (mirrored on a mirrored road) on the test
    roads and S11's, the 5 centred and one lap on a circuit."""
    return CIRCUIT_SPEC if kind == "circuits" else s11().starts_on(track)


# ── reading S11's runs ──────────────────────────────────────────────────────────────────────


def points_of(store: RunStore) -> list[dict[str, Any]]:
    """S11's checkpoints of a run: every examined one within 10 M, all stages counted."""
    s10 = script("study_s10")
    source = s10.source_of(store)
    return s10.read_points(store, 0 if source is None else s10.cost_of(source))


def sample_units(units: list[int]) -> list[int]:
    """V2's sample: at most SAMPLE units, at positions floor(i (n - 1) / (SAMPLE - 1) + 1/2),
    i = 0 .. SAMPLE - 1. Example: n = 11 gives positions 0, 2, 4, 6, 8, 10."""
    n = len(units)
    if n <= SAMPLE:
        return list(units)
    at = sorted({int(i * (n - 1) / (SAMPLE - 1) + 0.5) for i in range(SAMPLE)})
    return [units[i] for i in at]


def within(store: RunStore, points: list[dict[str, Any]]) -> RunSeries:
    """The run's series cut to S11's checkpoints (those within 10 M)."""
    series = run_series(store)
    assert series is not None
    kept = series.checkpoints[: len(points)]
    if [c.unit for c in kept] != [p["unit"] for p in points]:
        raise SystemExit(f"{store.path.name}: the exam cards and S11's checkpoints differ")
    return replace(series, checkpoints=kept)


def tie(path: Path, units: list[int]) -> bool:
    """Whether the units sharing the top key are two or more different networks."""
    return len({checkpoint_sha256(path, u) for u in units}) >= 2


def read_run(arm: str, seed: int, path: Path) -> dict[str, Any]:
    """One run's two picks, its ties under both rules and its selection steps. Needs every
    checkpoint's validation drives (--validate)."""
    store = RunStore.open(path)
    points = points_of(store)
    old = s11().read_run(arm, seed, path)
    rule = s11().rules_of(arm)[0]
    series = within(store, points)
    try:
        chosen = select_checkpoint(series, "validation")
    except ValueError:
        raise SystemExit(f"{path.name} lacks validation drives; run --validate first") from None
    top_train = max((p["T"], p["G"]) for p in points)
    top_v = max(c.validation for c in series.checkpoints)  # type: ignore[type-var]
    v_of = {c.unit: c.validation for c in series.checkpoints}
    point = {p["unit"]: p for p in points}
    units = [p["unit"] for p in points]
    return {
        "arm": arm,
        "seed": seed,
        "run_id": path.name,
        "checkpoints": len(points),
        "rule": rule,
        "train": {"unit": old[rule]["unit"], "T": old[rule]["T"], "V": v_of[old[rule]["unit"]]},
        "valid": {
            "unit": chosen.unit,
            "T": point[chosen.unit]["T"],
            "V": chosen.validation,
            "Q_exam_heldout": _exam_heldout(store, chosen.unit),
        },
        "train_exam_heldout": old[rule]["Q_exam_heldout"],
        "laps": old[rule]["T"] >= 1.0,
        "tie_training": tie(path, [p["unit"] for p in points if (p["T"], p["G"]) == top_train]),
        "tie_validation": tie(path, [u for u in units if v_of[u] == top_v]),
        "same_pick": chosen.unit == old[rule]["unit"],
        "selection_steps": {
            "training": int(points[-1]["S"]),
            "validation": int(sum(c.validation_steps for c in series.checkpoints)),
        },
        "sample": sample_units(units),
        "V_of": {str(u): v_of[u] for u in units},
    }


def _exam_heldout(store: RunStore, unit: int) -> float:
    """S11's reading of the exam's held-out tracks: the mean of each track's average progress."""
    card = store.load_exam(unit)
    held = [t for t in card.tracks if t.split == "heldout"]
    return float(np.mean([s11()._mean_progress(t.episodes) for t in held]))


# ── validation drives ───────────────────────────────────────────────────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    folder, unit = job
    store = RunStore.open(folder)
    roads = val.validation_roads()
    if not val.is_current(store.load_selection("validation", unit), roads):
        store.save_selection(
            "validation", unit, val.drive_validation(val.policy_of(store, unit), roads, unit)
        )
    return f"{store.path.name} u{unit}"


def validate(runs_dir: Path, workers: int) -> None:
    """Drive every checkpoint S11 reads on the validation roads (skipping what is done)."""
    roads = val.validation_roads()
    jobs = []
    for by in s11().find_runs(runs_dir).values():
        for path in by.values():
            store = RunStore.open(path)
            for p in points_of(store):
                if not val.is_current(store.load_selection("validation", p["unit"]), roads):
                    jobs.append((str(path), p["unit"]))
    _run(jobs, _validate_job, workers, "checkpoints on 8 validation roads")


def _run(jobs: list[Any], fn: Any, workers: int, what: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} {what}", flush=True)
    if not jobs:
        return
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(fn, jobs, chunksize=1), start=1):
            if i % 50 == 0 or i == len(jobs):
                print(f"{datetime.now():%H:%M:%S} {i} of {len(jobs)}", flush=True)


# ── test drives ─────────────────────────────────────────────────────────────────────────────


def drive_file(runs_dir: Path, kind: str, run_id: str, unit: int) -> Path:
    return runs_dir / CACHE / kind / f"{run_id}-u{unit}.json"


def _drive_job(job: tuple[str, str, str, int]) -> str:
    """Drive one network on every road of one kind and save what S11 keeps of each drive."""
    folder, kind, run_id, unit = job
    store = RunStore.open(Path(folder) / run_id)
    policy_for = val.policy_of(store, unit)
    roads = road_set(kind)
    drives = {}
    for track in roads.tracks:
        part, _ = exam_track(track, policy_for, spec_on(kind, track))
        drives[track.name] = [{k: e[k] for k in s11().KEPT} for e in part.episodes]
    path = drive_file(Path(folder), kind, run_id, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"roads": roads.sha256, "drives": drives}, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path.name


def load_drives(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any] | None:
    """Saved drives of one kind, or None when there are none for today's roads. On S11's roads,
    S11's own cache is read first."""
    if kind == "s11_roads":
        found = s11().load_drives(runs_dir, run_id, unit)
        if found is not None:
            return found
    path = drive_file(runs_dir, kind, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == road_set(kind).sha256 else None


def wanted(runs_dir: Path) -> dict[str, list[tuple[str, int]]]:
    """Every (run, unit) each kind of drive needs: on the test roads both picks and the V2
    sample, on the circuits both picks, on S11's roads the validation pick; the baselines (unit
    0) on the test roads and the circuits."""
    out: dict[str, list[tuple[str, int]]] = {kind: [] for kind in KINDS}
    for arm, by in s11().find_runs(runs_dir).items():
        for seed, path in by.items():
            r = read_run(arm, seed, path)
            picks = [r["train"]["unit"], r["valid"]["unit"]]
            out["test"] += [(path.name, u) for u in picks + r["sample"]]
            out["circuits"] += [(path.name, u) for u in picks]
            out["s11_roads"].append((path.name, r["valid"]["unit"]))
    for by in s11().find_baselines(runs_dir).values():
        for path in by.values():
            out["test"].append((path.name, 0))
            out["circuits"].append((path.name, 0))
    return {kind: list(dict.fromkeys(pairs)) for kind, pairs in out.items()}


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all of S11b's own), several processes side by side;
    the longest kinds first."""
    jobs = [
        (str(runs_dir), kind, run_id, unit)
        for kind, pairs in sorted(wanted(runs_dir).items(), key=lambda kv: kv[0] != "circuits")
        for run_id, unit in pairs
        if (again and not (kind == "s11_roads" and s11().load_drives(runs_dir, run_id, unit)))
        or load_drives(runs_dir, kind, run_id, unit) is None
    ]
    _run(jobs, _drive_job, workers, "networks to drive (test roads, circuits, S11's roads)")


# ── the scores ──────────────────────────────────────────────────────────────────────────────


def _saved(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any]:
    found = load_drives(runs_dir, kind, run_id, unit)
    if found is None:
        raise SystemExit(f"no {kind} drives for {run_id} unit {unit}; run --drive first")
    return found


def table_of(drives: dict[str, Any], roads: val.RoadSet) -> np.ndarray:
    """Average progress per road, (20, 2): column 0 a road, column 1 its mirror image."""
    return np.array([s11()._mean_progress(drives[n]) for n in roads.names]).reshape(-1, 2)


def circuit_q(drives: dict[str, Any]) -> float:
    """A driver's mean over the 23 circuits of each circuit's average progress."""
    return float(np.mean([s11()._mean_progress(drives[n]) for n in circuits().names]))


def q_all(table: np.ndarray) -> float:
    return float(s11().seed_values(s11().quality(table[None]), s11().BANDS["all"])[0])


def spearman(x: list[float], y: list[float]) -> float | None:
    """Spearman's rho with average ranks for ties: 1 - 6 sum d^2 / (m (m^2 - 1)) when there are
    no ties, in general the correlation of the two rank lists. None when x or y is constant.
    Example: V = 0.62, 0.81, 0.74, 0.50 and Q = 0.55, 0.70, 0.72, 0.40 give 0.8."""
    a, b = _ranks(x), _ranks(y)
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _ranks(values: list[float]) -> np.ndarray:
    """Ranks 1 .. m, the average rank for equal values."""
    v = np.asarray(values, dtype=float)
    order = np.argsort(v, kind="stable")
    ranks = np.empty(len(v))
    ranks[order] = np.arange(1, len(v) + 1)
    for value in np.unique(v):
        same = v == value
        ranks[same] = ranks[same].mean()
    return ranks


def rho_of(runs_dir: Path, r: dict[str, Any]) -> dict[str, Any]:
    """V2 for one run: V and test Q of the distinct networks among the sample and both picks."""
    path = runs_dir / r["run_id"]
    seen: dict[str, int] = {}
    for u in dict.fromkeys(r["sample"] + [r["train"]["unit"], r["valid"]["unit"]]):
        seen.setdefault(checkpoint_sha256(path, u), u)
    units = sorted(seen.values())
    vs = [r["V_of"][str(u)] for u in units]
    qs = [q_all(table_of(_saved(runs_dir, "test", r["run_id"], u), test_roads())) for u in units]
    rho = spearman(vs, qs) if len(units) >= MIN_RHO else None
    return {"units": units, "V": vs, "Q": qs, "rho": rho}


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def judge(
    rows: list[dict[str, Any]], delta: np.ndarray, circuit_delta: list[float]
) -> dict[str, Any]:
    """V1-V5 of the Brief. ``rows``: every run; ``delta``: (90, 20) per-road Delta of the runs
    from scratch; ``circuit_delta``: their Delta on the circuits."""
    s7, bands = script("study_s7"), s11().BANDS
    lapping = [r for r in rows if r["laps"]]
    v1_share = float(np.mean([r["tie_validation"] for r in lapping]))
    rhos = [r["rho"]["rho"] for r in rows if r["rho"]["rho"] is not None]
    v3 = s11().contrast(delta, bands["all"])
    v4 = s11().contrast(delta, (-1.0, 1.0))
    v5 = s7.paired(circuit_delta, [0.0] * len(circuit_delta), s11().BOOTSTRAP_SEED)
    return {
        "V1": {
            "holds": v1_share <= V1_LIMIT,
            "runs_that_lap": len(lapping),
            "tie_share_validation": v1_share,
            "ties_validation": sum(r["tie_validation"] for r in lapping),
            "tie_share_training": float(np.mean([r["tie_training"] for r in lapping])),
            "ties_training": sum(r["tie_training"] for r in lapping),
        },
        "V2": {
            "holds": bool(rhos) and float(np.median(rhos)) >= V2_LIMIT,
            "median_rho": float(np.median(rhos)) if rhos else None,
            "runs_with_rho": len(rhos),
            "runs_without_rho": len(rows) - len(rhos),
            "rho_quartiles": [float(np.percentile(rhos, q)) for q in (25, 75)] if rhos else None,
        },
        "V3": {"holds": v3["sign"] > 0 and v3["estimate"] > 0, "delta": v3},
        "V4": {"holds": v4["sign"] > 0, "tight_minus_gentle": v4},
        "V5": {
            "holds": v5["estimate"] > 0 and v5["ci"][0] > 0,
            "delta": {"estimate": v5["estimate"], "ci_seeds": v5["ci"]},
        },
    }


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rule written before the runs: the run from scratch whose validation pick lost the most
    test Q against its training pick (ties: the lowest seed, then S11's arm order); if none lost,
    the one whose validation pick has the lowest test Q."""
    order = {a: i for i, a in enumerate(s11().ARMS)}
    scratch = [r for r in rows if r["arm"] in s11().SCRATCH]
    worst = min(scratch, key=lambda r: (-r["lost"], r["seed"], order[r["arm"]]))
    if worst["lost"] <= 0:
        worst = min(scratch, key=lambda r: (r["valid"]["Q_test"], r["seed"], order[r["arm"]]))
    return {k: worst[k] for k in ("arm", "seed", "run_id", "lost")} | {
        "train_unit": worst["train"]["unit"],
        "valid_unit": worst["valid"]["unit"],
        "lost_any": worst["lost"] > 0,
    }


def bend_at(track: Track, s_m: float) -> dict[str, Any] | None:
    """The bend (radius under 50 m) arc length ``s_m`` lies in, or the next one ahead."""
    found = bends(track)
    if not found:
        return None
    s, length = s_m % track.length, track.length
    inside = [b for b in found if (s - b.start_s) % length <= (b.end_s - b.start_s) % length]
    b = inside[0] if inside else min(found, key=lambda b: (b.start_s - s) % length)
    return {"radius_m": round(b.radius_m, 1), "side": "left" if b.sign > 0 else "right"}


def replay(path: Path, unit: int, track: Track, start: int) -> dict[str, Any]:
    """One network from one start of a test road, the expert's label at every step: where it
    ended and what it did in its last second."""
    network = RunStore.open(path).load_checkpoint(unit)
    d = script("study_s9").labelled_drive(
        network_policy(network), track, start, s11().starts_on(track)
    )
    n, e = d["steps"], d["episode"]
    last = slice(max(0, n - FPS), n)
    act, lab = d["action"][last], d["label"][last]
    return {
        "unit": unit,
        "status": e["status"],
        "progress_frac": e["progress_frac"],
        "steps": n,
        "end_s_m": round(float(e["end_s_m"]), 1),
        "bend_at_end": bend_at(track, float(e["end_s_m"])),
        "last_second": {
            "speed_mps": round(float(np.mean(d["v"][max(1, n - FPS + 1) : n + 1])), 2),
            "steer_mean": round(float(np.mean(act[:, 0])), 3),
            "steer_min_max": [round(float(act[:, 0].min()), 3), round(float(act[:, 0].max()), 3)],
            "throttle_mean": round(float(np.mean(act[:, 1])), 3),
            "braking_share": round(float(np.mean(act[:, 1] < 0.0)), 3),
            "expert_steer_mean": round(float(np.mean(lab[:, 0])), 3),
            "expert_would_brake_share": round(float(np.mean(lab[:, 1] < 0.0)), 3),
        },
    }


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The picked run: both networks from the start where the validation pick got least far, on
    the test road where it got least far (ties: the earliest road, the lowest start)."""
    f = pick_failure(rows)
    drives = _saved(runs_dir, "test", f["run_id"], f["valid_unit"])
    names = test_roads().names
    means = [s11()._mean_progress(drives[n]) for n in names]
    road = int(np.argmin(means))  # argmin keeps the first of equals
    episodes = drives[names[road]]
    start = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    track = test_roads().tracks[road]
    path = runs_dir / f["run_id"]
    return {
        **f,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "road_progress_valid": means[road],
        "start_index": start,
        "valid": replay(path, f["valid_unit"], track, start),
        "train": replay(path, f["train_unit"], track, start),
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def guards(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """S11's numbers reproduced before any new one is trusted: the training picks are S11's
    stored units, and their Q on S11's roads, from S11's cache, the stored Q."""
    stored = json.loads(S11_RESULTS.read_text(encoding="utf-8"))["per_seed"]
    by = {(r["arm"], r["seed"]): r for rs in stored.values() for r in rs}
    checked = 0
    for r in rows:
        old = by[r["arm"], r["seed"]][r["rule"]]
        if old["unit"] != r["train"]["unit"]:
            raise SystemExit(f"{r['run_id']}: training pick {r['train']['unit']} != S11's")
        drives = _saved(runs_dir, "s11_roads", r["run_id"], r["train"]["unit"])
        mine = s11().scores(table_of(drives, s11_roads()), drives)
        for key in ("Q_all", "Q_gentle", "Q_tight"):
            if mine[key] != old[key]:
                raise SystemExit(f"{r['run_id']}: {key} {mine[key]} != S11's {old[key]}")
            checked += 1
    return {"training_picks_equal_s11": len(rows), "s11_q_values_equal": checked}


def score_rows(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Add every pick's test, circuit and S11-road scores to its row; return the per-road test
    tables {"train": (n, 20, 2), "valid": (n, 20, 2)} in row order."""
    bands = s11().BANDS
    tables: dict[str, list[np.ndarray]] = {"train": [], "valid": []}
    for r in rows:
        for pick in ("train", "valid"):
            unit = r[pick]["unit"]
            t = table_of(_saved(runs_dir, "test", r["run_id"], unit), test_roads())
            tables[pick].append(t)
            for b, w in bands.items():
                r[pick][f"Q_test_{b}" if b != "all" else "Q_test"] = float(
                    s11().seed_values(s11().quality(t[None]), w)[0]
                )
            r[pick]["M_test"] = float(s11().seed_values(s11().mirror_gap(t[None]), bands["all"])[0])
            r[pick]["Q_circuits"] = circuit_q(_saved(runs_dir, "circuits", r["run_id"], unit))
            s11d = _saved(runs_dir, "s11_roads", r["run_id"], unit)
            r[pick]["Q_s11"] = q_all(table_of(s11d, s11_roads()))
        r["lost"] = r["train"]["Q_test"] - r["valid"]["Q_test"]
        r["rho"] = rho_of(runs_dir, r)
    return {k: np.stack(v) for k, v in tables.items()}


def arm_summary(rows: list[dict[str, Any]], d: np.ndarray, d_s11: np.ndarray) -> dict[str, Any]:
    """One arm's numbers (descriptive): Delta by band with S11's two intervals, ties, picks."""
    s7, bands = script("study_s7"), s11().BANDS
    band = s11().band
    return {
        "delta_test": {b: s11().contrast(d, w) for b, w in bands.items()},
        "delta_s11_roads": s11().contrast(d_s11, bands["all"]),
        "delta_circuits": s7.paired(
            [r["valid"]["Q_circuits"] for r in rows],
            [r["train"]["Q_circuits"] for r in rows],
            s11().BOOTSTRAP_SEED,
        ),
        "delta_exam_heldout": s7.paired(
            [r["valid"]["Q_exam_heldout"] for r in rows],
            [r["train_exam_heldout"] for r in rows],
            s11().BOOTSTRAP_SEED,
        ),
        "Q_test": {p: band([r[p]["Q_test"] for r in rows]) for p in ("train", "valid")},
        "V": {p: band([r[p]["V"] for r in rows]) for p in ("train", "valid")},
        "valid_V_is_1": sum(r["valid"]["V"] >= 1.0 for r in rows),
        "same_pick": sum(r["same_pick"] for r in rows),
        "laps": sum(r["laps"] for r in rows),
        "ties": {
            "training": sum(r["tie_training"] for r in rows if r["laps"]),
            "validation": sum(r["tie_validation"] for r in rows if r["laps"]),
        },
        "selection_steps": {
            k: band([r["selection_steps"][k] for r in rows]) for k in ("training", "validation")
        },
        "rho": band([r["rho"]["rho"] for r in rows if r["rho"]["rho"] is not None]),
    }


def baselines(runs_dir: Path) -> dict[str, Any]:
    """The baselines on the test roads and the circuits, for reference."""
    out: dict[str, Any] = {}
    for method, by in s11().find_baselines(runs_dir).items():
        q, c = [], []
        for path in by.values():
            q.append(q_all(table_of(_saved(runs_dir, "test", path.name, 0), test_roads())))
            c.append(circuit_q(_saved(runs_dir, "circuits", path.name, 0)))
        out[method] = {"Q_test": s11().band(q), "Q_circuits": s11().band(c)}
    return out


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Score both picks of every run, give the verdicts, replay the failure, write the file."""
    rows = [
        read_run(arm, seed, by[seed])
        for arm, by in s11().find_runs(runs_dir).items()
        for seed in s11().SEEDS
    ]
    guard = guards(runs_dir, rows)
    tables = score_rows(runs_dir, rows)
    quality = s11().quality
    delta = quality(tables["valid"]) - quality(tables["train"])  # (130, 20)
    s11_tables = {
        p: np.stack(
            [
                table_of(_saved(runs_dir, "s11_roads", r["run_id"], r[p]["unit"]), s11_roads())
                for r in rows
            ]
        )
        for p in ("train", "valid")
    }
    delta_s11 = quality(s11_tables["valid"]) - quality(s11_tables["train"])
    scratch = [i for i, r in enumerate(rows) if r["arm"] in s11().SCRATCH]
    circuit_delta = [
        rows[i]["valid"]["Q_circuits"] - rows[i]["train"]["Q_circuits"] for i in scratch
    ]
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    made = {
        "study": STUDY,
        "design": {
            "seeds": list(s11().SEEDS),
            "budget_x": s11().BUDGET,
            "validation_roads": val.validation_roads().names,
            "validation_roads_sha256_prefix": val.validation_roads().sha256[:12],
            "test_roads_sha256_prefix": test_roads().sha256[:12],
            "circuits": circuits().names,
            "circuits_sha256_prefix": circuits().sha256[:12],
            "sample": SAMPLE,
            "bootstrap": {"resamples": s11().RESAMPLES, "seed": s11().BOOTSTRAP_SEED},
            "checkpoints_validated": sum(r["checkpoints"] for r in rows),
        },
        "guards": guard,
        "predictions": judge(rows, delta[scratch], circuit_delta),
        "scratch_delta_s11_roads": s11().contrast(delta_s11[scratch], s11().BANDS["all"]),
        "arms": {
            a: arm_summary(
                [r for r in rows if r["arm"] == a],
                delta[[i for i, r in enumerate(rows) if r["arm"] == a]],
                delta_s11[[i for i, r in enumerate(rows) if r["arm"] == a]],
            )
            for a in arms
        },
        "baselines": baselines(runs_dir),
        "failure": failure(runs_dir, rows),
        "per_run": [{k: v for k, v in r.items() if k != "V_of"} for r in rows],
    }
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    print(f"S11b: written to {RESULTS_FILE.relative_to(ROOT).as_posix()}")
    print(f"  guards: {made['guards']}")
    for name, p in made["predictions"].items():
        shown = {k: v for k, v in p.items() if k != "holds"}
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {shown}")
    for arm, a in made["arms"].items():
        d, q = a["delta_test"]["all"], a["Q_test"]
        print(
            f"  {arm:14s} ties train {a['ties']['training']:2d} valid {a['ties']['validation']:2d}"
            f"  same {a['same_pick']:2d}  Q train {q['train']['median']:.3f}"
            f" valid {q['valid']['median']:.3f}  delta {d['estimate']:+.3f} sign {d['sign']:+d}"
        )
    f = made["failure"]
    print(f"  failure: {f['arm']} seed {f['seed']} lost {f['lost']:+.3f} on {f['road']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
        script_path = Path(__file__).with_name("study_s11b_figures.py")
        spec = importlib.util.spec_from_file_location("study_s11b_figures", script_path)
        assert spec is not None and spec.loader is not None
        figures = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(figures)
        figures.draw_figures(sys.modules[__name__], made, FIGURES_DIR)


if __name__ == "__main__":
    main()
