"""Study S6b part 1: what should evolution be scored on? (limitation L7.1)

Run from the repository root:

    uv run python scripts/study_s6b.py --train --only-train --workers 11   # the 30 runs (~1 h)
    uv run python scripts/study_s6b.py --validate --drive --workers 11     # the drives
    uv run --with matplotlib python scripts/study_s6b.py --figures         # analyse and draw

Design and predictions: docs/studies/S6b.md (written before any S6b run).

The GA (configs/ga.yaml) trained for 40 M environment steps in four ways, seeds 20-29:

* ``one_fixed``: one road (``train_loop_01``), the exam's 10 starts every generation. This is
  Study S8a's GA, reused (not trained).
* ``one_fresh``: the same config with ``fitness.starts: fresh`` (ADR-123): ten new starts every
  generation, the same for every network.
* ``ten_fixed``: Study S13's GA config of the same seed (the 10 roads of ``tracks/training/``,
  start k on road k mod 10) with only the budget raised from 10 M to 40 M. Its first generations
  must equal S13's run exactly (a reproduction check).
* ``ten_fresh``: ``ten_fixed`` with ``fitness.starts: fresh``.

Every run is read on the same schedule: the champion of generations 2, 4, 6, ... and of the last
generation G, taken from the saved generations (``extra/generations/unit_<g>.npz`` and the
champion row of ``extra/population.jsonl``), drives the 8 validation roads (ADR-109: 5 centred
starts each), giving V_g. The validation pick is the highest V_g, the earliest among equals. Its
quality Q is the average share of two laps covered on the 40 test roads of ``tracks/test/`` from
the exam's 10 starts (S11b's drive). The late loss is max V_g - V_G.

Drives are cached in ``runs/.s6b_drives/`` (``validation/`` and ``test/``); nothing is written
into S8a's or S13's run folders. Numbers go to docs/studies/S6b_results.json (the same bytes on
every analysis of the same runs and drives); with --figures the pictures go to
docs/studies/figures/S6b_*.png.
"""

import os

# One thread per process, as S6, S8a and S13 trained (set before NumPy is imported).
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.nn.network import Network  # noqa: E402
from neurodrive.core.rng import make_rng  # noqa: E402
from neurodrive.env.policies import network_policy  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.config import parse_config, to_ga_settings  # noqa: E402
from neurodrive.experiment.db import run_folders  # noqa: E402
from neurodrive.experiment.exam import exam_track  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume, train_ga_run  # noqa: E402
from neurodrive.experiment.stats import bootstrap_median_ci  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S6b_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CACHE = ".s6b_drives"  # under the runs folder

STUDY = "S6b"
SEEDS = tuple(range(20, 30))
BUDGET = 40_000_000  # environment steps per run, as S8a
ARMS = ("one_fixed", "one_fresh", "ten_fixed", "ten_fresh")
NEW_ARMS = ("ten_fresh", "ten_fixed", "one_fresh")  # trained here, the longest first
ALLOWED = {
    "one_fresh": {"tag", "fitness.starts"},
    "ten_fixed": {"tag", "budget.env_steps"},
    "ten_fresh": {"tag", "budget.env_steps", "fitness.starts"},
}


def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once, and registered under its name
    so that worker processes find its functions."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def s6() -> ModuleType:  # S6's statistics: band, paired_by_seed
    return script("study_s6")


def s8a() -> ModuleType:  # the one_fixed runs
    return script("study_s8a")


def s13() -> ModuleType:  # the ten_fixed twins (10 M)
    return script("study_s13")


def s11b() -> ModuleType:  # the test roads and Q
    return script("study_s11b")


# ── configs ─────────────────────────────────────────────────────────────────────────────────


def tag_of(arm: str, seed: int) -> str:
    return f"s6b-{arm}-s{seed}"


def twin_kind(arm: str) -> str:
    """Whose stored run a new arm copies its config from: S8a's (one road) or S13's (ten)."""
    return "s8a" if arm.startswith("one") else "s13"


def arm_config(twin: dict[str, Any], arm: str, seed: int) -> dict[str, Any]:
    """The twin's stored config with only the tag, the budget (40 M) and the starts changed."""
    if arm not in ALLOWED:
        raise ValueError(f"{arm!r} is not an arm S6b trains")
    data = copy.deepcopy(twin)
    if data.get("seed") != seed:
        raise ValueError(f"the twin has seed {data.get('seed')}, not {seed}")
    data["tag"] = tag_of(arm, seed)
    data["budget"] = {"units": None, "env_steps": BUDGET, "wall_clock_s": None}
    if arm.endswith("fresh"):
        data["fitness"]["starts"] = "fresh"
    check_config(twin, data, arm)
    return data


def check_config(twin: dict[str, Any], mine: dict[str, Any], arm: str) -> None:
    """Refuse a config that changes anything its arm may not change."""
    extra = s13().changed_keys(twin, mine) - ALLOWED[arm]
    if extra:
        raise ValueError(f"the {arm} config changes more than it may: {sorted(extra)}")


def twins(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{"s8a": {seed: run}, "s13": {seed: run}}: S8a's and S13's GA runs of seeds 20-29."""
    return {
        "s8a": dict(s8a().find_runs(runs_dir)["arms"]["ga"]),
        "s13": dict(s13().find_runs(runs_dir)["ga"]),
    }


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S6b run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def wanted() -> list[tuple[str, int]]:
    """The 30 runs: the three new arms with seeds 20-29, ten-road arms first."""
    return [(arm, seed) for arm in NEW_ARMS for seed in SEEDS]


def _train_job(job: tuple[str, int, str, str, dict[str, Any]]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(tag_of(arm, seed), []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config(), runs_dir=runs_dir), store)
    else:
        config = parse_config(data, source=data["tag"])
        store = train_ga_run(config, runs_dir, extra_meta={"sweep": sweep_id, "study": STUDY}).store
    metrics = store.read_metrics()
    last = metrics[-1]
    return (
        f"{arm} seed {seed}: {store.path.name}, {len(metrics)} generations, "
        f"{last['env_steps_total']:,} steps, {last['wall_clock_s'] / 60:.1f} min training"
    )


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs and finish killed ones, several processes side by side (a run
    depends only on its config and seed, so this changes no number, only the clock)."""
    found, pairs = study_runs(runs_dir), twins(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = []
    for arm, seed in wanted():
        if any(s == "completed" for s, _ in found.get(tag_of(arm, seed), [])):
            continue
        twin = RunStore.open(pairs[twin_kind(arm)][seed]).read_config()
        jobs.append((arm, seed, f"{when}-s6b-{arm}", str(runs_dir), arm_config(twin, arm, seed)))
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs to make with {workers} workers", flush=True)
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


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run folder}} of all 40 runs (one_fixed: S8a's); stops if one is missing."""
    found: dict[str, dict[int, Path]] = {"one_fixed": twins(runs_dir)["s8a"]}
    runs = study_runs(runs_dir)
    for arm in NEW_ARMS:
        found[arm] = {}
        for seed in SEEDS:
            done = [p for s, p in runs.get(tag_of(arm, seed), []) if s == "completed"]
            if len(done) != 1:
                raise SystemExit(f"{tag_of(arm, seed)}: {len(done)} completed runs; run --train")
            found[arm][seed] = done[0]
    return {arm: found[arm] for arm in ARMS}


# ── reading a run ───────────────────────────────────────────────────────────────────────────


def schedule(last: int) -> list[int]:
    """The generations read: every second one, 2, 4, ..., and always the last. Example: 7
    generations give [2, 4, 6, 7]; 6 give [2, 4, 6]; 1 gives [1]."""
    if last < 1:
        raise ValueError("a run needs at least one generation")
    units = list(range(2, last + 1, 2))
    return units if units and units[-1] == last else [*units, last]


def champion_network(store: RunStore, unit: int) -> Network:
    """Generation ``unit``'s champion: the row ``extra/population.jsonl`` names in its genomes."""
    lines = {r["unit"]: r for r in store.read_extra_lines("population")}
    genomes = store.load_unit_arrays("generations", unit)["genomes"]
    spec = to_ga_settings(parse_config(store.read_config())).spec
    return Network.unflatten(spec, np.asarray(genomes[int(lines[unit]["champion"])]))


def last_unit(store: RunStore) -> int:
    return int(store.read_metrics()[-1]["unit"])


# ── validation and test drives (cached) ─────────────────────────────────────────────────────


def cache_file(runs_dir: Path, kind: str, run_id: str, unit: int) -> Path:
    return runs_dir / CACHE / kind / f"{run_id}-g{unit}.json"


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _validate_job(job: tuple[str, str, int]) -> str:
    """One champion on the 8 validation roads (defined here: a worker finds it by name)."""
    runs_dir, folder, unit = job
    store = RunStore.open(folder)
    network = champion_network(store, unit)
    record = val.drive_validation(
        lambda world: network_policy(network), val.validation_roads(), unit
    )
    scores = {
        t["track"]: float(np.mean([e["progress_frac"] for e in t["episodes"]]))
        for t in record["tracks"]
    }
    data = {"roads": record["roads_sha256"], "summary": record["summary"], "per_road": scores}
    _write(cache_file(Path(runs_dir), "validation", store.path.name, unit), data)
    return f"{store.path.name} g{unit}"


def load_v(runs_dir: Path, run_id: str, unit: int) -> float | None:
    path = cache_file(runs_dir, "validation", run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return (
        float(data["summary"]["score"]) if data["roads"] == val.validation_roads().sha256 else None
    )


def validate(runs_dir: Path, workers: int) -> None:
    """Every scheduled champion of all 40 runs on the validation roads (skipping what is done)."""
    jobs = []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            for unit in schedule(last_unit(RunStore.open(path))):
                if load_v(runs_dir, path.name, unit) is None:
                    jobs.append((str(runs_dir), str(path), unit))
    s11b()._run(jobs, _validate_job, workers, "champions on 8 validation roads")


def validation_pick(v_of: dict[int, float]) -> int:
    """The highest V, among equals the earliest generation (ADR-109). Example: V = {2: 0.2,
    4: 0.7, 6: 0.7, 7: 0.5} picks generation 4."""
    if not v_of:
        raise ValueError("no validated generation")
    top = max(v_of.values())
    return min(u for u, v in v_of.items() if v == top)


def late_loss(v_of: dict[int, float]) -> float:
    """max_g V_g - V_G, G the last generation read. Example: V = 0.40, 0.62, 0.70, 0.58 gives
    0.12."""
    return max(v_of.values()) - v_of[max(v_of)]


def _drive_job(job: tuple[str, str, int]) -> str:
    """One champion on the 40 test roads from the exam's 10 starts; keep what S11 keeps."""
    runs_dir, folder, unit = job
    store = RunStore.open(folder)
    network = champion_network(store, unit)
    roads, drives = s11b().test_roads(), {}
    kept = s11b().s11().KEPT
    for track in roads.tracks:
        part, _ = exam_track(
            track, lambda world: network_policy(network), s11b().spec_on("test", track)
        )
        drives[track.name] = [{k: e[k] for k in kept} for e in part.episodes]
    _write(
        cache_file(Path(runs_dir), "test", store.path.name, unit),
        {"roads": roads.sha256, "drives": drives},
    )
    return f"{store.path.name} g{unit}"


def load_q(runs_dir: Path, run_id: str, unit: int) -> float | None:
    path = cache_file(runs_dir, "test", run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    roads = s11b().test_roads()
    if data["roads"] != roads.sha256:
        return None
    return s11b().q_all(s11b().table_of(data["drives"], roads))


def v_of_run(runs_dir: Path, path: Path) -> dict[int, float]:
    """V_g of every scheduled generation of a run; stops if one is not validated yet."""
    out = {}
    for unit in schedule(last_unit(RunStore.open(path))):
        v = load_v(runs_dir, path.name, unit)
        if v is None:
            raise SystemExit(f"{path.name} generation {unit} is not validated; run --validate")
        out[unit] = v
    return out


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Every run's validation pick on the 40 test roads."""
    jobs = []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            unit = validation_pick(v_of_run(runs_dir, path))
            if again or load_q(runs_dir, path.name, unit) is None:
                jobs.append((str(runs_dir), str(path), unit))
    s11b()._run(jobs, _drive_job, workers, "picks to drive on the 40 test roads")


# ── checks ──────────────────────────────────────────────────────────────────────────────────


def _no_clock(line: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in line.items() if k != "wall_clock_s"}


def same_prefix(twin: Path, mine: Path) -> dict[str, Any]:
    """Whether the run ``mine`` begins exactly as ``twin`` ran: every metrics line (but the
    clock), population and lineage line, and saved generation of the twin's units."""
    a, b = RunStore.open(twin), RunStore.open(mine)
    ma, mb = a.read_metrics(), b.read_metrics()
    n = len(ma)
    out = {"units": n, "metrics": [_no_clock(x) for x in ma] == [_no_clock(x) for x in mb[:n]]}
    for name in ("population", "lineage"):
        la, lb = a.read_extra_lines(name), b.read_extra_lines(name)
        out[name] = la == lb[:n]
    arrays = True
    for unit in range(1, n + 1):
        x, y = a.load_unit_arrays("generations", unit), b.load_unit_arrays("generations", unit)
        arrays &= all(np.array_equal(x[k], y[k], equal_nan=True) for k in x)
    out["generations"] = arrays
    out["same"] = all(out[k] for k in ("metrics", "population", "lineage", "generations"))
    return out


def checks(runs_dir: Path, found: dict[str, dict[int, Path]]) -> dict[str, Any]:
    """Configs, S13's first 10 M reproduced, the same first generation in every arm of a seed,
    and our V of S8a's champions equal to S8a's own validation of the same checkpoints."""
    pairs = twins(runs_dir)
    configs, prefix, first, v_same = [], {}, {}, []
    for arm in NEW_ARMS:
        for seed in SEEDS:
            twin = RunStore.open(pairs[twin_kind(arm)][seed]).read_config()
            mine = RunStore.open(found[arm][seed]).read_config()
            configs.append(sorted(s13().changed_keys(twin, mine)))
            check_config(twin, mine, arm)
    for seed in SEEDS:
        prefix[seed] = same_prefix(pairs["s13"][seed], found["ten_fixed"][seed])
        g1 = [
            RunStore.open(found[a][seed]).load_unit_arrays("generations", 1)["genomes"]
            for a in ARMS
        ]
        first[seed] = all(np.array_equal(g1[0], g) for g in g1[1:])
        store = RunStore.open(found["one_fixed"][seed])
        for unit in store.checkpoint_units():
            record = store.load_selection("validation", unit)
            mine = load_v(runs_dir, store.path.name, unit)
            if mine is not None and val.is_current(record, val.validation_roads()):
                v_same.append(mine == float(record["summary"]["score"]))
    out = {
        "config_changes": sorted({tuple(c) for c in configs}),
        "s13_prefix": {s: prefix[s] for s in SEEDS},
        "s13_prefix_same": all(p["same"] for p in prefix.values()),
        "same_first_generation": all(first.values()),
        "s8a_v_compared": len(v_same),
        "s8a_v_same": bool(v_same) and all(v_same),
    }
    out["passed"] = out["s13_prefix_same"] and out["same_first_generation"] and out["s8a_v_same"]
    return out


# ── analysis ────────────────────────────────────────────────────────────────────────────────


def read_run(runs_dir: Path, path: Path) -> dict[str, Any]:
    """One run's numbers: its V curve, pick, late loss, Q and whether it ever finished every
    training start."""
    store = RunStore.open(path)
    metrics = {m["unit"]: m for m in store.read_metrics()}
    v = v_of_run(runs_dir, path)
    pick = validation_pick(v)
    q = load_q(runs_dir, path.name, pick)
    if q is None:
        raise SystemExit(f"{path.name} generation {pick} has no test drives; run --drive")
    finishers = [int(m["finishers"]) for m in metrics.values()]
    first_all = next((u for u, m in sorted(metrics.items()) if m["finishers"] > 0), None)
    return {
        "run_id": path.name,
        "generations": max(metrics),
        "env_steps": int(metrics[max(metrics)]["env_steps_total"]),
        "curve": [[u, int(metrics[u]["env_steps_total"]), v[u]] for u in sorted(v)],
        "pick": pick,
        "pick_steps": int(metrics[pick]["env_steps_total"]),
        "V_pick": v[pick],
        "V_last": v[max(v)],
        "late_loss": late_loss(v),
        "Q": q,
        "finished_all": max(finishers) > 0,
        "first_finish_unit": first_all,
        "first_finish_steps": None
        if first_all is None
        else int(metrics[first_all]["env_steps_total"]),
    }


def per_seed(records: dict[str, dict[int, dict[str, Any]]], arm: str, key: str) -> dict[int, Any]:
    return {s: r[key] for s, r in records[arm].items()}


def clear(c: dict[str, Any]) -> bool:
    return bool(c.get("testable", True)) and (c["ci"][0] > 0 or c["ci"][1] < 0)


def predictions(records: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """E1-E5 (docs/studies/S6b.md)."""
    pair = s6().paired_by_seed

    def q(arm: str) -> dict[int, Any]:
        return per_seed(records, arm, "Q")

    def loss(arm: str) -> dict[int, Any]:
        return per_seed(records, arm, "late_loss")

    e1 = pair(q("one_fresh"), q("one_fixed"))
    e2 = pair(q("ten_fixed"), q("one_fixed"), direction=1)
    e3 = pair(loss("ten_fixed"), loss("one_fixed"), direction=-1)
    e4 = pair(q("ten_fresh"), q("ten_fixed"))
    finished = sum(per_seed(records, "ten_fixed", "finished_all").values())
    return {
        "E1": {"Q one_fresh - one_fixed": e1, "holds": not clear(e1)},
        "E2": {"Q ten_fixed - one_fixed": e2, "holds": bool(e2["supported"])},
        "E3": {"late loss ten_fixed - one_fixed": e3, "holds": bool(e3["supported"])},
        "E4": {"Q ten_fresh - ten_fixed": e4, "holds": not clear(e4)},
        "E5": {
            "ten_fixed runs that finished every training start": finished,
            "holds": finished >= 5,
        },
    }


def exploratory(records: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """Comparisons the predictions do not cover, marked exploratory in the report."""
    pair = s6().paired_by_seed
    out = {}
    for key in ("Q", "late_loss", "V_pick", "V_last"):
        out[key] = {
            "one_fresh - one_fixed": pair(
                per_seed(records, "one_fresh", key), per_seed(records, "one_fixed", key)
            ),
            "ten_fresh - ten_fixed": pair(
                per_seed(records, "ten_fresh", key), per_seed(records, "ten_fixed", key)
            ),
            "ten_fixed - one_fixed": pair(
                per_seed(records, "ten_fixed", key), per_seed(records, "one_fixed", key)
            ),
            "ten_fresh - one_fixed": pair(
                per_seed(records, "ten_fresh", key), per_seed(records, "one_fixed", key)
            ),
        }
    return out


def arm_summary(records: dict[int, dict[str, Any]]) -> dict[str, Any]:
    band = s6().band
    keys = ("Q", "V_pick", "V_last", "late_loss", "generations", "pick_steps")
    out: dict[str, Any] = {k: band([r[k] for r in records.values()]) for k in keys}
    for k in ("Q", "late_loss"):  # the interval of each arm's median over the seeds
        ci = bootstrap_median_ci([r[k] for r in records.values()], make_rng(s6().BOOTSTRAP_SEED))
        out[k]["ci"] = [ci.low, ci.high]
    out["finished_all"] = sum(r["finished_all"] for r in records.values())
    out["pick_is_last"] = sum(r["pick"] == r["generations"] for r in records.values())
    steps = [
        r["first_finish_steps"] for r in records.values() if r["first_finish_steps"] is not None
    ]
    out["first_finish_steps"] = band(steps)
    return out


def curves(records: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """Per arm, the median and IQR of V over the seeds at 2 M-step marks (each run's V held from
    its last read generation at or before the mark)."""
    marks = list(range(2_000_000, BUDGET + 1, 2_000_000))
    out = {}
    for arm, by in records.items():
        rows = []
        for mark in marks:
            vals = []
            for r in by.values():
                before = [v for _, steps, v in r["curve"] if steps <= mark]
                if before:
                    vals.append(before[-1])
            rows.append({"steps": mark, **s6().band(vals)})
        out[arm] = rows
    return out


def plain(value: Any) -> Any:
    """JSON-ready: numpy numbers become Python numbers, keys strings."""
    return json.loads(
        json.dumps(value, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    )


def analyse(runs_dir: Path) -> dict[str, Any]:
    found = find_runs(runs_dir)
    guard = checks(runs_dir, found)
    if not guard["passed"]:
        print(json.dumps(plain(guard), indent=2))
        raise SystemExit("a check failed (S13 not reproduced, different first generations, or V)")
    records = {
        arm: {s: read_run(runs_dir, p) for s, p in sorted(by.items())} for arm, by in found.items()
    }
    made = {
        "study": STUDY,
        "seeds": list(SEEDS),
        "budget_env_steps": BUDGET,
        "checks": guard,
        "arms": {arm: arm_summary(by) for arm, by in records.items()},
        "predictions": predictions(records),
        "exploratory": exploratory(records),
        "curves": curves(records),
        "runs": records,
    }
    return plain(made)


def print_results(made: dict[str, Any]) -> None:
    for arm, a in made["arms"].items():
        print(
            f"{arm:10s} Q {a['Q']['median']:.3f} (95 % {a['Q']['ci'][0]:.3f}"
            f"-{a['Q']['ci'][1]:.3f})  "
            f"late loss {a['late_loss']['median']:.3f}  V_pick {a['V_pick']['median']:.3f}  "
            f"finished all {a['finished_all']} of 10"
        )
    for name, p in made["predictions"].items():
        comparison = next(v for k, v in p.items() if k != "holds")
        if isinstance(comparison, dict):
            low, high = comparison["ci"]
            text = f"{comparison['estimate']:+.3f} [{low:+.3f}, {high:+.3f}]"
        else:
            text = str(comparison)
        print(f"{name}: {text} -> {'holds' if p['holds'] else 'does not hold'}")


def draw_figures(made: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {
        "one_fixed": "#4c72b0",
        "one_fresh": "#8fb0e0",
        "ten_fixed": "#c44e52",
        "ten_fresh": "#e8a0a2",
    }
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for arm, rows in made["curves"].items():
        x = [r["steps"] / 1e6 for r in rows if r["n"]]
        med = [r["median"] for r in rows if r["n"]]
        lo = [r["q1"] for r in rows if r["n"]]
        hi = [r["q3"] for r in rows if r["n"]]
        ax.plot(x, med, color=colours[arm], label=arm.replace("_", ", "))
        ax.fill_between(x, lo, hi, color=colours[arm], alpha=0.15)
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("V, validation roads (median, IQR)")
    ax.set_title("S6b: V of the champion of every second generation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "S6b_curves.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, label in ((axes[0], "Q", "Q, 40 test roads"), (axes[1], "late_loss", "late loss")):
        for i, arm in enumerate(ARMS):
            values = [r[key] for r in made["runs"][arm].values()]
            ax.scatter([i] * len(values), values, color=colours[arm], alpha=0.7)
            ax.hlines(float(np.median(values)), i - 0.3, i + 0.3, color="black")
        ax.set_xticks(range(len(ARMS)), [a.replace("_", "\n") for a in ARMS])
        ax.set_ylabel(label)
    fig.suptitle("S6b: the validation pick on unseen roads, and V given back at the end")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "S6b_q.png", dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the missing runs")
    parser.add_argument("--only-train", action="store_true", help="stop after training")
    parser.add_argument("--validate", action="store_true", help="validate the scheduled champions")
    parser.add_argument("--drive", action="store_true", help="drive the picks on the test roads")
    parser.add_argument("--drive-again", action="store_true", help="drive every pick again")
    parser.add_argument("--only-drive", action="store_true", help="stop after the drives")
    parser.add_argument("--figures", action="store_true", help="draw the figures")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the results")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.only_figures:
        draw_figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    if args.train:
        train(args.runs_dir, args.workers)
        if args.only_train:
            return
    if args.validate:
        validate(args.runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(args.runs_dir, args.workers, args.drive_again)
    if args.only_drive:
        return
    made = analyse(args.runs_dir)
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
