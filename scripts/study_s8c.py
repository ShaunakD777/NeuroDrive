"""Study S8c: S8a and S8b again on the ten training roads, where a minimal network may not lap.
Does growing a network pay there, and does ES still generalise better than the GA?

Run from the repository root:

    uv run python scripts/study_s8c.py --train --workers 11      # the 50 runs
    uv run python scripts/study_s8c.py --validate --workers 11   # validation of the candidates
    uv run python scripts/study_s8c.py --drive --workers 11      # test drives, then analyse
    uv run python scripts/study_s8c.py                           # only analyse
    uv run --with matplotlib python scripts/study_s8c.py --only-figures

Design and predictions: limitation L9.1's Brief and docs/studies/S8c.md, written before any S8c
run.

**Arms.** Each is the stored config of S13's ten-road run of its method and seed (S13: the ten
roads of tracks/training/, S11's configs otherwise, 10 M) with only the tag, the budget (40 M
environment steps) and the arm's own changes:

* ``es``: S8a's ES (Adam, eta 0.05) as shipped;
* ``es_rewind``: the same with ``es.rewind_after: 10`` (limitation L9.4, ADR-131);
* ``neat``: S8b's NEAT as shipped;
* ``neat_fixed``: the same with both structural mutation rates 0 (S8b's arm);
* ``ga_small``: the GA on [7, 2] with S8b's mutation rate 0.5425;
* ``ga``: the GA on [7, 16, 16, 2], which is S6b's ``ten_fixed`` (the same recipe), reused.

Seeds 20-29, S8a's, S8b's, S13's and S6b's, so every arm's run of a seed starts from the same
network as its S13 twin and, for ``neat``/``neat_fixed`` and ``es``/``es_rewind``, as each other.

**The pick.** The validation rule under the equal schedule (ADR-109, ADR-129; primary) and the
last checkpoint. Only the equal schedule's candidates and the last checkpoint are validated.

**The tests.** Q on the 40 test roads and C on the 23 circuits (S11's and S13's measures). Paired
differences for the pairs that share a seed's first network (``neat`` - ``neat_fixed``,
``es_rewind`` - ``es``); S11's unpaired contrast (seeds; seeds and roads) for the rest.

Numbers go to docs/studies/S8c_results.json, pictures to docs/studies/figures/.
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
from neurodrive.experiment.compare import candidates, run_series, select_checkpoint  # noqa: E402
from neurodrive.experiment.config import parse_config  # noqa: E402
from neurodrive.experiment.db import run_folders  # noqa: E402
from neurodrive.experiment.exam import exam_track  # noqa: E402
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    train_es_run,
    train_ga_run,
    train_neat_run,
)
from neurodrive.experiment.store import RunStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S8c_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CACHE = ".s8c_drives"  # under the runs folder
KINDS = ("test", "circuits")

STUDY = "S8c"
GA_STUDY = "S6b"  # the reused large GA
SEEDS = tuple(range(20, 30))
BUDGET_STEPS = 40_000_000
REWIND_AFTER = 10
GA_SMALL_MUTATION_RATE = 0.02 * 434 / 16  # S8b's 0.5425
FALLEN = 0.9  # a centre below 0.9 x the best before it has fallen
NEAT_HIDDEN_SEEDS = 7  # P2: at least this many of 10 seeds grow a hidden neuron
ARMS = ("es", "es_rewind", "neat", "neat_fixed", "ga_small", "ga")
NEW_ARMS = ("neat", "neat_fixed", "es", "es_rewind", "ga_small")  # trained here
ES_ARMS = ("es", "es_rewind")
NEAT_ARMS = ("neat", "neat_fixed")
PICKS = ("equal", "last")  # the primary pick first
BASE_METHOD = {
    "es": "es",
    "es_rewind": "es",
    "neat": "neat",
    "neat_fixed": "neat",
    "ga_small": "ga",
}
CHANGES: dict[str, dict[str, Any]] = {  # every difference from the S13 twin, beside tag and budget
    "es": {},
    "es_rewind": {"es.rewind_after": REWIND_AFTER},
    "neat": {},
    "neat_fixed": {"mutation.add_node_rate": 0.0, "mutation.add_connection_rate": 0.0},
    "ga_small": {
        "network.layer_sizes": [7, 2],
        "variation.mutation_rate": GA_SMALL_MUTATION_RATE,
    },
}
TRAINERS = {"es": train_es_run, "neat": train_neat_run, "ga": train_ga_run}
PAIRS = (  # unpaired method contrasts on Q
    ("es", "ga"),
    ("neat", "ga"),
    ("neat", "es"),
    ("ga_small", "ga"),
    ("neat_fixed", "ga_small"),
    ("neat", "ga_small"),
)
INF = math.inf


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once: S13's twins and validation,
    S11b's test roads, circuits and replay, S11's and S7's statistics."""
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
    return f"s6b-ten_fixed-s{seed}" if arm == "ga" else f"s8c-{arm}-s{seed}"


def _set(data: dict[str, Any], key: str, value: Any) -> None:
    *path, last = key.split(".")
    section = data
    for part in path:
        section = section.setdefault(part, {})
    section[last] = value


def arm_config(twin: dict[str, Any], arm: str, seed: int) -> dict[str, Any]:
    """The S13 twin's stored config with only the tag, the 40 M budget and ``CHANGES[arm]``."""
    if twin.get("seed") != seed:
        raise ValueError(f"the twin has seed {twin.get('seed')}, not {seed}")
    if twin.get("method") != BASE_METHOD[arm]:
        raise ValueError(f"the twin is a {twin.get('method')} run, not {BASE_METHOD[arm]}")
    data = copy.deepcopy(twin)
    data["tag"] = tag_of(arm, seed)
    data["budget"] = {"units": None, "env_steps": BUDGET_STEPS, "wall_clock_s": None}
    for key, value in CHANGES[arm].items():
        _set(data, key, value)
    extra = s13().changed_keys(twin, data) - {"tag", "budget.env_steps"} - set(CHANGES[arm])
    if extra:
        raise ValueError(f"the {arm} config changes more than it may: {sorted(extra)}")
    return data


def twins(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{method: {seed: S13's ten-road run}} for ES, NEAT and the GA."""
    found = s13().find_runs(runs_dir)
    return {m: dict(found[m]) for m in ("es", "neat", "ga")}


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_runs(runs_dir: Path, study: str = STUDY) -> dict[str, list[tuple[str, Path]]]:
    """Every run folder of ``study`` in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == study:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def _train_job(job: tuple[str, int, str, str, dict[str, Any]]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(tag_of(arm, seed), []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config()), store)
    else:
        config = parse_config(data, source=data["tag"])
        meta = {"sweep": sweep_id, "study": STUDY}
        store = TRAINERS[BASE_METHOD[arm]](config, runs_dir, extra_meta=meta).store
    metrics = store.read_metrics()
    last = metrics[-1]
    return (
        f"{arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, {last['wall_clock_s'] / 60:.1f} min training"
    )


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs (and finish killed ones), several processes side by side. A run
    depends only on its config and seed, so this changes no number, only wall-clock times."""
    twin = twins(runs_dir)
    found = study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = []
    for arm in NEW_ARMS:
        for seed in SEEDS:
            if any(s == "completed" for s, _ in found.get(tag_of(arm, seed), [])):
                continue
            source = RunStore.open(twin[BASE_METHOD[arm]][seed]).read_config()
            data = arm_config(source, arm, seed)
            jobs.append((arm, seed, f"{when}-s8c-{arm}", str(runs_dir), data))
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs, {workers} workers", flush=True)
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
        raise SystemExit(f"{failed} jobs failed; run --train again to finish them")
    print(f"{datetime.now():%H:%M:%S} training done", flush=True)


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run folder}} of the 60 runs (``ga``: S6b's); stops if one is missing."""
    found: dict[str, dict[int, Path]] = {arm: {} for arm in ARMS}
    mine, theirs = study_runs(runs_dir), study_runs(runs_dir, GA_STUDY)
    for arm in ARMS:
        runs = theirs if arm == "ga" else mine
        for seed in SEEDS:
            done = [p for s, p in runs.get(tag_of(arm, seed), []) if s == "completed"]
            if len(done) != 1:
                raise SystemExit(f"{tag_of(arm, seed)}: {len(done)} completed runs; run --train")
            found[arm][seed] = done[0]
    return found


# ── validation ──────────────────────────────────────────────────────────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    """One checkpoint on the 8 validation roads."""
    folder, unit = job
    store = RunStore.open(folder)
    roads = val.validation_roads()
    if not val.is_current(store.load_selection("validation", unit), roads):
        record = val.drive_validation(val.policy_of(store, unit), roads, unit)
        store.save_selection("validation", unit, record)
    return f"{store.path.name} u{unit}"


def to_validate(path: Path) -> list[int]:
    """The units a run needs on the validation roads: the equal schedule's candidates."""
    series = run_series(RunStore.open(path))
    assert series is not None
    return [c.unit for c in candidates(series, "equal")]


def validate(runs_dir: Path, workers: int) -> None:
    """Drive every equal-schedule candidate of every run on the validation roads."""
    roads = val.validation_roads()
    jobs = []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            store = RunStore.open(path)
            for unit in to_validate(path):
                if not val.is_current(store.load_selection("validation", unit), roads):
                    jobs.append((str(path), unit))
    s11b()._run(jobs, _validate_job, workers, "candidates on the validation roads")


# ── reading a run ───────────────────────────────────────────────────────────────────────────


def starts_of(config: dict[str, Any]) -> int:
    """S, the evaluation starts every network drives (dealt over the ten roads)."""
    f = config["fitness"]
    return len(f["start_fractions"]) * len(f["lateral_offsets"])


def ever_all(store: RunStore, method: str, starts: int) -> bool:
    """P0: did any network the run scored finish every one of its training starts?"""
    if method == "es":
        lines = store.read_extra_lines("population")
        metrics = store.read_metrics()
        return any(max(line["finished"]) >= starts for line in lines) or any(
            m.get("centre_finished", 0) >= starts for m in metrics
        )
    return any((m.get("finishers") or 0) > 0 for m in store.read_metrics())


def fallen_share(metrics: list[dict[str, Any]]) -> float:
    """The share of generations g >= 2 whose centre scores below FALLEN x the best centre of
    generations 1 .. g-1. Example: centres 0.4, 0.9, 0.85, 0.7, 0.9: generation 4 (0.7 < 0.81)
    has fallen, the others not: 1 of 4, 0.25."""
    centres = [m["centre_fitness"] for m in metrics if not m.get("closing")]
    fallen = [centres[g] < FALLEN * max(centres[:g]) for g in range(1, len(centres))]
    return float(np.mean(fallen)) if fallen else 0.0


def read_run(arm: str, seed: int, path: Path) -> dict[str, Any]:
    """One run's picks, premise, size and steadiness. Needs the candidates' validation drives."""
    store = RunStore.open(path)
    series = run_series(store)
    assert series is not None
    config, metrics = store.read_config(), store.read_metrics()
    try:
        picks = {
            "equal": select_checkpoint(series, "validation", "equal"),
            "last": select_checkpoint(series, "last"),
        }
    except (ValueError, TypeError):
        raise SystemExit(f"{path.name} lacks its validation drives; run --validate") from None
    by_unit = {m["unit"]: m for m in metrics}
    row: dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "run_id": path.name,
        "units": len(metrics),
        "X_total": float(metrics[-1]["env_steps_total"]),
        "training_min": metrics[-1]["wall_clock_s"] / 60,
        "ever_all_training_starts": ever_all(store, BASE_METHOD.get(arm, "ga"), starts_of(config)),
        "candidates_equal": [c.unit for c in candidates(series, "equal")],
        **{p: {"unit": c.unit, "V": c.validation} for p, c in picks.items()},
    }
    if arm in NEAT_ARMS:
        row["hidden"] = {p: by_unit[c.unit]["champion_hidden"] for p, c in picks.items() if c.unit}
        row["hidden_last_generation"] = metrics[-1]["champion_hidden"]
        row["parameters_last_generation"] = metrics[-1]["champion_parameters"]
    if arm in ES_ARMS:
        row["fallen_share"] = fallen_share(metrics)
        row["rewinds"] = metrics[-1].get("rewinds", 0)
    return row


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
    """Every (run, unit) each kind needs: both picks on the test roads, the primary pick on the
    circuits."""
    out: dict[str, list[tuple[str, int]]] = {kind: [] for kind in KINDS}
    for arm, by in find_runs(runs_dir).items():
        for seed, path in by.items():
            r = read_run(arm, seed, path)
            out["test"] += [(path.name, r[p]["unit"]) for p in PICKS]
            out["circuits"].append((path.name, r["equal"]["unit"]))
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


def judge(rows: list[dict[str, Any]], tables: dict[str, np.ndarray]) -> dict[str, Any]:
    """P0-P4 of the Brief, on the primary pick."""
    s7 = script("study_s7")

    def col(arm: str, key: str, pick: str | None = "equal") -> list[Any]:
        mine = sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["seed"])
        return [r[key][pick] if pick else r[key] for r in mine]

    minimal = {a: sum(col(a, "ever_all_training_starts", None)) for a in ("ga_small", "neat_fixed")}
    p1 = s7.paired(col("neat", "Q"), col("neat_fixed", "Q"))
    hidden = sum(h >= 1 for h in col("neat", "hidden_last_generation", None))
    quality = s11().quality
    p3 = s11().contrast(quality(tables["es"]), s11().BANDS["all"], quality(tables["ga"]))
    p4_fall = s7.paired(col("es_rewind", "fallen_share", None), col("es", "fallen_share", None))
    p4_q = s7.paired(col("es_rewind", "Q"), col("es", "Q"))
    return {
        "P0": {
            "runs_finishing_every_training_start": minimal,
            "holds": all(n == 0 for n in minimal.values()),
        },
        "P1": {"Q neat - Q neat_fixed (paired)": p1, "holds": bool(p1["ci"][0] > 0)},
        "P2": {"seeds_with_hidden_neuron": hidden, "holds": hidden >= NEAT_HIDDEN_SEEDS},
        "P3": {"Q es - Q ga": p3, "holds": p3["sign"] > 0},
        "P4": {
            "fallen es_rewind - es (paired)": p4_fall,
            "Q es_rewind - Q es (paired)": p4_q,
            "holds": bool(p4_fall["ci"][1] < 0 and p4_q["ci"][1] > 0),
        },
    }


# ── the failure, picked by a rule written before the runs ───────────────────────────────────


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The shipped ES run whose primary pick has the lowest Q (ties: the lowest seed), from the
    start where it got least far on the test road where it got least far (ties: the earliest
    road, the lowest start), replayed with the expert's labels."""
    worst = min((r for r in rows if r["arm"] == "es"), key=lambda r: (r["Q"]["equal"], r["seed"]))
    unit = worst["equal"]["unit"]
    drives = _saved(runs_dir, "test", worst["run_id"], unit)
    names = s11b().test_roads().names
    means = [s11()._mean_progress(drives[n]) for n in names]
    road = int(np.argmin(means))
    episodes = drives[names[road]]
    start = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    track = s11b().test_roads().tracks[road]
    return {
        "arm": "es",
        "seed": worst["seed"],
        "run_id": worst["run_id"],
        "unit": unit,
        "Q": worst["Q"]["equal"],
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "road_progress": means[road],
        "start_index": start,
        "replay": s11b().replay(runs_dir / worst["run_id"], unit, track, start),
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Every number of S8c_results.json."""
    rows, tables = [], {a: [] for a in ARMS}
    for arm, by in find_runs(runs_dir).items():
        for seed in SEEDS:
            r = read_run(arm, seed, by[seed])
            r["Q"], r["Q_gentle"], r["Q_tight"] = {}, {}, {}
            for p in PICKS:
                t = test_table(runs_dir, r["run_id"], r[p]["unit"])
                r["Q"][p], r["Q_gentle"][p] = q_of(t), q_of(t, "gentle")
                r["Q_tight"][p] = q_of(t, "tight")
                if p == "equal":
                    tables[arm].append(t)
            r["C"] = s11b().circuit_q(_saved(runs_dir, "circuits", r["run_id"], r["equal"]["unit"]))
            rows.append(r)
    band = s11().band
    arms = {}
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        a: dict[str, Any] = {
            "Q": {p: band([r["Q"][p] for r in mine]) for p in PICKS},
            "Q_gentle": band([r["Q_gentle"]["equal"] for r in mine]),
            "Q_tight": band([r["Q_tight"]["equal"] for r in mine]),
            "C": band([r["C"] for r in mine]),
            "V": band([r["equal"]["V"] for r in mine]),
            "pick_unit": band([r["equal"]["unit"] for r in mine]),
            "pick_is_last": sum(r["equal"]["unit"] == r["last"]["unit"] for r in mine),
            "runs_finishing_every_training_start": sum(r["ever_all_training_starts"] for r in mine),
            "units": band([r["units"] for r in mine]),
            "training_min": band([r["training_min"] for r in mine]),
        }
        if arm in NEAT_ARMS:
            a["hidden_last_generation"] = band([r["hidden_last_generation"] for r in mine])
            a["parameters_last_generation"] = band([r["parameters_last_generation"] for r in mine])
        if arm in ES_ARMS:
            a["fallen_share"] = band([r["fallen_share"] for r in mine])
            a["rewinds"] = band([r["rewinds"] for r in mine])
        arms[arm] = a
    stacked = {a: np.stack(tables[a]) for a in ARMS}
    contrasts = {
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
            "rewind_after": REWIND_AFTER,
            "primary_pick": "validation rule, equal schedule (10 chances)",
            "picks": list(PICKS),
            "reused": {"ga": "S6b ten_fixed"},
        },
        "arms": arms,
        "contrasts": contrasts,
        "hypotheses": judge(rows, stacked),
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
            f"{arm:11s} Q equal {q['equal']['median']:.3f} last {q['last']['median']:.3f}  "
            f"C {a['C']['median']:.3f}  all ten {a['runs_finishing_every_training_start']}/10"
        )
    for name, h in made["hypotheses"].items():
        print(f"{name}: {'holds' if h['holds'] else 'does not hold'}")


def figures(made: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rows = made["per_run"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, arm in enumerate(ARMS):
        mine = [r for r in rows if r["arm"] == arm]
        q, c = [r["Q"]["equal"] for r in mine], [r["C"] for r in mine]
        jitter = np.linspace(-0.18, 0.18, len(q))
        left.scatter(i + jitter, q, s=18)
        left.hlines(np.median(q), i - 0.3, i + 0.3, color="black", lw=2)
        right.scatter(i + jitter, c, s=18)
        right.hlines(np.median(c), i - 0.3, i + 0.3, color="black", lw=2)
    for ax, title in ((left, "Q on the 40 test roads"), (right, "C on the 23 circuits")):
        ax.set_xticks(range(len(ARMS)), [a.replace("_", " ") for a in ARMS])
        ax.set_ylim(0, 1.03)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    left.set_ylabel("average progress (median: black bar)")
    fig.suptitle("S8c: ten training roads, 40 M steps, picked on validation roads (10 chances)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "S8c_seeds.png", dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--train", action="store_true", help="make the missing runs")
    parser.add_argument("--only-train", action="store_true", help="stop after training")
    parser.add_argument("--validate", action="store_true", help="validate the candidates")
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
