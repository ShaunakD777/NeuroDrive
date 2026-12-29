"""Study S12b part 2: practising under change (limitation L12.2, ADR-147).

Run from the repository root:

    uv run python scripts/study_s12b_part2.py --dry-check                  # the checks, ~5 min
    uv run python scripts/study_s12b_part2.py --train --validate --drive --workers 11
    uv run python scripts/study_s12b_part2.py                              # only analyse
    uv run --with matplotlib python scripts/study_s12b_part2.py --figures  # analyse and draw
    uv run --with matplotlib python scripts/study_s12b_part2.py --only-figures

Design and predictions: limitation L12.2's Brief and docs/studies/S12b.md (part 2), written before
any run.

**Arms.** The GA, ES and PPO on the ten training roads, seeds 20-29, 10 M environment steps: each
S13's run of its seed (its *twin*) trained again from the twin's stored config with only
``disturb`` added (``fitness.disturb`` or ``environment.disturb``, the default ranges: noise sigma
0-2 m, grip x 0.7-1.0, drag x 0.75-1.5, brakes x 0.5-1.0) and, for the GA and ES, a checkpoint
every generation (``checkpoint_every: 1``); tags ``s12b-<arm>-s<seed>``. The twins are reused.

**Picks.** S13's validation rule within 10 M (``study_s13.read_multi``), on the same validation
records ``nd validate`` makes.

**Drives.** Every pick under S12's 67 conditions on ``train_loop_01`` (part 1's world and noise
streams; the twins' drives are part 1's), on the 23 circuits and the 40 test roads (S13's way;
the twins' are S13's) and on the 60 fresh roads of ``tracks/final/`` (S11c's way; the twins' are
S11c's). This study's drives go to ``runs/.s12b_drives/part2/``.

**Scores.** B, easing off (S12's); R per kind (S12's), R3 the mean of R over noise, grip and drag;
R3 / P(nothing) (U2b); Q on the circuits, the test roads and the fresh roads by band; the lap on
the training deal. Each method's new runs against their twins by seed: the median of the 10
differences and its 95 % bootstrap interval ("clearly" when it leaves out 0).

Numbers go to docs/studies/S12b_part2_results.json (part 1's file is near the hooks' 1,000 KB
limit), pictures to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import asdict  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.disturb import DisturbRanges  # noqa: E402
from neurodrive.env.episode import run_episode  # noqa: E402
from neurodrive.env.policies import network_policy  # noqa: E402
from neurodrive.experiment.compare import run_series  # noqa: E402
from neurodrive.experiment.db import run_folders  # noqa: E402
from neurodrive.experiment.exam import exam_starts, exam_track  # noqa: E402
from neurodrive.experiment.reproduce import compare_runs  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.experiment.teachers import checkpoint_sha256  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STUDIES = ROOT / "docs" / "studies"
S13_RESULTS = STUDIES / "S13_results.json"
RESULTS_FILE = STUDIES / "S12b_part2_results.json"
FIGURES_DIR = STUDIES / "figures"
CACHE = ".s12b_drives/part2"  # under the runs folder
DRY = ".s12b_dry"  # under the runs folder: the dry check's runs
DRY_FILE = "dry_check.json"  # under the dry folder

STUDY = "S12b"
ARMS = ("ga", "es", "ppo")
SEEDS = tuple(range(20, 30))
BUDGET = 10_000_000
SECTION = {"ga": "fitness", "es": "fitness", "ppo": "environment"}
LONGEST_FIRST = ("ppo", "es", "ga")
KINDS = ("final", "circuits", "test")  # the longest drives first
R3_KINDS = ("noise", "grip", "drag")
U3_AT_LEAST = 2  # of the three methods
U4_MAX_S = 1.0  # seconds a lap may be slower
U4_MIN_PAIRS = 5
# What a config may change from its twin's (dotted keys). Anything else is refused.
ALLOWED = frozenset(
    {
        "tag",
        "checkpoint_every",
        *(f"{s}.disturb" for s in ("fitness", "environment")),
        *(f"{s}.disturb.{k}" for s in ("fitness", "environment") for k in asdict(DisturbRanges())),
    }
)


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def p1() -> ModuleType:
    return script("study_s12b")


def s12() -> ModuleType:
    return p1().s12()


def s13() -> ModuleType:
    return script("study_s13")


def s11c() -> ModuleType:
    return script("study_s11c")


def tag_of(arm: str, seed: int) -> str:
    return f"s12b-{arm}-s{seed}"


# ── the configs ─────────────────────────────────────────────────────────────────────────────


@cache
def twins() -> dict[str, dict[int, str]]:
    """{arm: {seed: S13 run id}} of the GA's, ES's and PPO's ten-road runs."""
    out: dict[str, dict[int, str]] = {arm: {} for arm in ARMS}
    for r in json.loads(S13_RESULTS.read_text(encoding="utf-8"))["per_run"]:
        if r["arm"] in ARMS:
            out[r["arm"]][r["seed"]] = r["multi"]["run_id"]
    if any(sorted(by) != list(SEEDS) for by in out.values()):
        raise SystemExit("S13_results.json lacks a GA, ES or PPO run of seeds 20-29")
    return out


def study_config(twin: dict[str, Any], arm: str, seed: int) -> dict[str, Any]:
    """The twin's stored config with only the practice under change added (and, for the GA and
    ES, a checkpoint every generation), tagged ``s12b-<arm>-s<seed>``."""
    data = copy.deepcopy(twin)
    data["tag"] = tag_of(arm, seed)
    data[SECTION[arm]]["disturb"] = {k: list(v) for k, v in asdict(DisturbRanges()).items()}
    if arm in ("ga", "es"):
        data["checkpoint_every"] = 1
    return data


def check_config(twin: dict[str, Any], mine: dict[str, Any]) -> None:
    """Refuse a config that changes anything but the tag, the practice and the checkpoints."""
    extra = s13().changed_keys(twin, mine) - ALLOWED
    if extra:
        raise ValueError(f"the S12b config changes more than the practice: {sorted(extra)}")


def configs(runs_dir: Path) -> list[tuple[str, int, dict[str, Any]]]:
    out = []
    for arm in LONGEST_FIRST:
        for seed in SEEDS:
            twin = RunStore.open(runs_dir / twins()[arm][seed]).read_config()
            data = study_config(twin, arm, seed)
            check_config(twin, data)
            out.append((arm, seed, data))
    return out


# ── the dry check ───────────────────────────────────────────────────────────────────────────


def _dry_job(job: tuple[str, str, str, str, dict[str, Any]]) -> dict[str, Any]:
    """Train one config for 2 units into ``folder`` and compare it with the twin."""
    kind, arm, folder, twin_path, data = job
    data = copy.deepcopy(data)
    data["budget"] = {"units": 2, "env_steps": None, "wall_clock_s": None}
    runs_dir = Path(folder)
    store = s13().train_from(data, runs_dir, {"purpose": f"S12b part 2 dry check ({kind})"})
    twin = Path(twin_path)
    if kind == "off":
        found = compare_runs(twin, store.path)
        return {
            "kind": kind,
            "arm": arm,
            "units": found.units,
            "same": not found.differences,
            "differences": [str(d) for d in found.differences[:5]],
        }
    mine, theirs = store.read_metrics(), RunStore.open(twin).read_metrics()
    first = {k: v for k, v in mine[0].items() if "wall" not in k}
    return {
        "kind": kind,
        "arm": arm,
        "first_network_equal": checkpoint_sha256(store.path, 0) == checkpoint_sha256(twin, 0),
        "unit_1_differs": first != {k: v for k, v in theirs[0].items() if "wall" not in k},
    }


def dry_check(runs_dir: Path, workers: int) -> dict[str, Any]:
    """Every option off: the twins of seed 20 retrained for 2 units equal the stored runs file for
    file. On: the first network is the twin's and the first unit's numbers are not."""
    folder = runs_dir / DRY
    if folder.exists():
        shutil.rmtree(folder)
    jobs = []
    for arm in ARMS:
        path = runs_dir / twins()[arm][SEEDS[0]]
        twin = RunStore.open(path).read_config()
        jobs.append(("off", arm, str(folder / "off"), str(path), twin))
        jobs.append(("on", arm, str(folder / "on"), str(path), study_config(twin, arm, SEEDS[0])))
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        found = list(pool.map(_dry_job, jobs))
    ok = all(r.get("same", True) for r in found) and all(
        r.get("first_network_equal", True) and r.get("unit_1_differs", True) for r in found
    )
    made = {"passed": ok, "checks": found}
    (folder / DRY_FILE).write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
    for r in found:
        print(json.dumps(r))
    if not ok:
        raise SystemExit("the dry check failed")
    print(f"{datetime.now():%H:%M:%S} dry check passed", flush=True)
    return made


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every run folder of this part by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY and str(meta.get("tag", "")).startswith("s12b-"):
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def _train_job(job: tuple[str, int, str, str, dict[str, Any]]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(tag_of(arm, seed), []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config(), runs_dir=runs_dir), store)
    else:
        store = s13().train_from(data, runs_dir, {"sweep": sweep_id, "study": STUDY})
    metrics = store.read_metrics()
    last = metrics[-1]
    return (
        f"{arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, {last['wall_clock_s'] / 60:.1f} min training"
    )


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs (and finish killed ones), PPO first, several side by side."""
    found = study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = [
        (arm, seed, f"{when}-s12b-{arm}", str(runs_dir), data)
        for arm, seed, data in configs(runs_dir)
        if not any(s == "completed" for s, _ in found.get(tag_of(arm, seed), []))
    ]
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
        raise SystemExit(f"{failed} runs failed; run --train again to finish them")
    print(f"{datetime.now():%H:%M:%S} training done", flush=True)


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run folder}} of the 30 runs; stops when one is missing or unfinished."""
    found: dict[str, dict[int, Path]] = {arm: {} for arm in ARMS}
    by_tag = study_runs(runs_dir)
    for arm in ARMS:
        for seed in SEEDS:
            done = [p for s, p in by_tag.get(tag_of(arm, seed), []) if s == "completed"]
            if len(done) != 1:
                raise SystemExit(f"{tag_of(arm, seed)}: {len(done)} completed runs; run --train")
            found[arm][seed] = done[0]
    return found


# ── validation ──────────────────────────────────────────────────────────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    """S13's validation job, called from this module so the worker pool can pickle it."""
    result: str = s13()._validate_job(job)
    return result


def validate(runs_dir: Path, workers: int) -> None:
    """Every checkpoint within 10 M of every run on the 8 validation roads and its training deal
    (S13's ``_validate_job``), skipping what is done."""
    val = s13().val
    roads = val.validation_roads()
    jobs = []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            store = RunStore.open(path)
            mine = val.run_training_roads(store.read_config(), store.read_meta())
            series = run_series(store)
            assert series is not None and mine is not None
            for c in s13().within(series).checkpoints:
                done = val.is_current(store.load_selection("validation", c.unit), roads)
                done = done and val.is_current(store.load_selection("training_roads", c.unit), mine)
                if not done:
                    jobs.append((str(path), c.unit))
    s13().s11b()._run(jobs, _validate_job, workers, "checkpoints on validation roads")


@cache
def _picks(runs_dir: str) -> dict[tuple[str, int], dict[str, Any]]:
    root = Path(runs_dir)
    return {
        (arm, seed): s13().read_multi(arm, seed, path)
        for arm, by in find_runs(root).items()
        for seed, path in by.items()
    }


def picks(runs_dir: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Every new run's validation pick, as S13 read its own (``read_multi``)."""
    return _picks(str(runs_dir))


def twin_picks() -> dict[tuple[str, int], dict[str, Any]]:
    """Every twin's pick and readings, from S13_results.json."""
    rows = json.loads(S13_RESULTS.read_text(encoding="utf-8"))["per_run"]
    return {(r["arm"], r["seed"]): r["multi"] for r in rows if r["arm"] in ARMS}


# ── the drives ──────────────────────────────────────────────────────────────────────────────


def loop_digest() -> str:
    """A short fingerprint of S12's conditions as part 1 drives them."""
    every = [asdict(c) for c in p1().first_set()]
    text = json.dumps([every, p1().NOISE_SEED, p1().NOISE_REPEATS], sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def loop_file(runs_dir: Path, run_id: str, unit: int) -> Path:
    return runs_dir / CACHE / "loop" / f"{run_id}-u{unit}.json"


def _loop_job(job: tuple[str, str, int]) -> str:
    """One network under S12's 67 conditions on the loop (part 1's worlds and noise streams);
    what S12 keeps of each drive, and B and the steering shake on the unchanged drives."""
    folder, run_id, unit = job
    runs_dir = Path(folder)
    network = RunStore.open(runs_dir / run_id).load_checkpoint(unit)
    drives: dict[str, list[dict[str, Any]]] = {}
    easing = shake = None
    for c in p1().first_set():
        world = p1().world_for(c)
        policy = network_policy(network)
        rec = run_episode(world, p1().sensing(policy, c))
        drives[c.key] = s12().kept_episodes(rec)
        if c == p1().NOTHING:
            views = rec.observation[: rec.n_steps][rec.alive[: rec.n_steps]]
            easing = s12().easing_off(policy, views)
            shake = s12().steering_shake(policy, views)
    path = loop_file(runs_dir, run_id, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    made = {
        "design": loop_digest(),
        "drives": drives,
        "easing_off": easing,
        "steering_shake": shake,
    }
    path.write_text(json.dumps(made, sort_keys=True) + "\n", encoding="utf-8")
    return path.name


def load_loop(runs_dir: Path, run_id: str, unit: int) -> dict[str, Any] | None:
    path = loop_file(runs_dir, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if data["design"] == loop_digest() else None


def road_set(kind: str) -> Any:
    return s11c().road_set("final") if kind == "final" else s13().s11b().road_set(kind)


def roads_file(runs_dir: Path, kind: str, run_id: str, unit: int) -> Path:
    return runs_dir / CACHE / kind / f"{run_id}-u{unit}.json"


def _roads_job(job: tuple[str, str, str, int]) -> str:
    """One network on every road of a set, as S13 (test roads, circuits) and S11c (fresh roads)
    drove them; what S11 keeps of each drive."""
    folder, kind, run_id, unit = job
    runs_dir = Path(folder)
    if kind == "final":
        drives = s11c().drive_roads(runs_dir, run_id, unit, kind)
    else:
        policy_for = s13().val.policy_of(RunStore.open(runs_dir / run_id), unit)
        drives = {}
        for track in road_set(kind).tracks:
            part, _ = exam_track(track, policy_for, s13().s11b().spec_on(kind, track))
            drives[track.name] = [{k: e[k] for k in s13().s11().KEPT} for e in part.episodes]
    path = roads_file(runs_dir, kind, run_id, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"roads": road_set(kind).sha256, "drives": drives}, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path.name


def load_roads(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any] | None:
    path = roads_file(runs_dir, kind, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == road_set(kind).sha256 else None


def twin_roads(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any]:
    """A twin's stored drives: S11c's fresh roads, S13's test roads and circuits."""
    if kind == "final":
        found = s11c().load_drives(runs_dir, "final", run_id, unit)
    else:
        found = s13().load_drives(runs_dir, kind, run_id, unit)
    if found is None:
        raise SystemExit(f"no stored {kind} drives of the twin {run_id} unit {unit}")
    return found


@cache
def _s13_jobs(runs_dir: str) -> tuple[dict[str, Any], ...]:
    return tuple(p1().s13_jobs(Path(runs_dir)))


def twin_loop(runs_dir: Path, arm: str, seed: int) -> dict[str, Any]:
    """A twin's drives under S12's 67 conditions: part 1's, only S12's conditions kept."""
    job = next(j for j in _s13_jobs(str(runs_dir)) if j["arm"] == arm and j["seed"] == seed)
    data = p1().load_drives(runs_dir, job)
    if data is None:
        raise SystemExit(f"part 1 has no drives of S13's {arm} seed {seed}; run study_s12b.py")
    keys = [c.key for c in p1().first_set()]
    return {**data, "drives": {k: data["drives"][k] for k in keys}}


GUARD_SEED = SEEDS[0]  # the twins driven again against the stored drives


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all of them): every pick under S12's conditions and on
    the three road sets, and the seed-20 twins again (the guards), the longest first."""
    chosen = picks(runs_dir)
    twin = twin_picks()
    loop_jobs = [(str(runs_dir), p["run_id"], p["valid"]["unit"]) for p in chosen.values()]
    loop_jobs += [
        (str(runs_dir), twin[(a, GUARD_SEED)]["run_id"], twin[(a, GUARD_SEED)]["valid"]["unit"])
        for a in ARMS
    ]
    road_jobs = [
        (str(runs_dir), kind, run_id, unit) for kind in KINDS for _, run_id, unit in loop_jobs
    ]
    todo_loop = [j for j in loop_jobs if again or load_loop(runs_dir, j[1], j[2]) is None]
    todo_roads = [j for j in road_jobs if again or load_roads(runs_dir, *j[1:]) is None]
    s13().s11b()._run(todo_roads, _roads_job, workers, "networks on the road sets")
    s13().s11b()._run(todo_loop, _loop_job, workers, "networks under S12's conditions")


# ── the scores ──────────────────────────────────────────────────────────────────────────────


def lap_times(record: dict[str, Any]) -> dict[str, float]:
    """The time per lap of every finished start of a training-deal record, by road."""
    out = {}
    for t in record["tracks"]:
        for e in t["episodes"]:
            if e["status"] == "finished":
                out[f"{t['track']}#{e['start_index']}"] = e["time_s"] / e["laps"]
    return out


def lap_difference(new: dict[str, float], old: dict[str, float]) -> float | None:
    """The mean of (new - twin) over the starts both finish; None when there are none.
    Example: 36.0 and 37.0 s against 35.5 and 36.0 s give +0.75 s."""
    both = sorted(set(new) & set(old))
    if not both:
        return None
    return float(np.mean([new[k] - old[k] for k in both]))


def network_row(
    runs_dir: Path,
    arm: str,
    seed: int,
    run_id: str,
    unit: int,
    loop: dict[str, Any],
    roads: dict[str, dict[str, Any]],
    places: list[tuple[str, int]],
) -> dict[str, Any]:
    """One network's numbers: S12's on the loop, R3 and its share, Q on the road sets."""
    row: dict[str, Any] = {"arm": arm, "seed": seed, "run_id": run_id, "unit": unit}
    got = s12().scores(loop, places)
    row.update({k: got[k] for k in ("Q_nothing", "T", "B", "shake", "by_size")})
    row.update({k: got[k] for k in got if k.startswith("R_")})
    row["R3"] = float(np.mean([got[f"R_{k}"] for k in R3_KINDS]))
    row["R3_share"] = row["R3"] / row["Q_nothing"] if row["Q_nothing"] > 0 else None
    test, t_table = s13().test_scores(roads["test"], roads["circuits"])
    row.update(test)
    fresh = s11c().scores_of(
        s11c().pair_table(roads["final"], "final"), s11c().pair_table(roads["test"], "test")
    )
    row.update({k: fresh[k] for k in ("Q_fresh", "Q_fresh_gentle", "Q_fresh_tight", "Q_hairpin")})
    store = RunStore.open(runs_dir / run_id)
    row["laps"] = lap_times(store.load_selection("training_roads", unit))
    return row


def paired(a: list[float], b: list[float]) -> dict[str, Any]:
    return p1().paired(a, b)


def judge(rows: dict[str, dict[str, dict[int, dict[str, Any]]]]) -> dict[str, Any]:
    """U1-U4 of the Brief, each per method on the 10 seed pairs (new minus twin)."""

    def diff(name: str) -> dict[str, dict[str, Any]]:
        return {
            a: paired(
                [rows["new"][a][s][name] for s in SEEDS], [rows["twin"][a][s][name] for s in SEEDS]
            )
            for a in ARMS
        }

    u1, u2, u3 = diff("B"), diff("R3"), diff("Q_circuits")
    share = {
        a: paired(
            *(
                [rows[g][a][s]["R3_share"] for s in SEEDS if rows["twin"][a][s]["R3_share"]]
                for g in ("new", "twin")
            )
        )
        for a in ARMS
    }
    u4 = {}
    for a in ARMS:
        d = [lap_difference(rows["new"][a][s]["laps"], rows["twin"][a][s]["laps"]) for s in SEEDS]
        known = [x for x in d if x is not None]
        judged = len(known) >= U4_MIN_PAIRS
        median = float(np.median(known)) if known else None
        u4[a] = {
            "per_seed_s": d,
            "pairs": len(known),
            "median_s": median,
            "judged": judged,
            # fewer than U4_MIN_PAIRS pairs: that method's U4 is not judgeable (None)
            "holds": bool(median is not None and median <= U4_MAX_S) if judged else None,
        }
    u4_failed = any(v["holds"] is False for v in u4.values())
    u4_open = any(v["holds"] is None for v in u4.values())
    clearly_up = {
        name: {a: v[a]["sign"] == 1 for a in ARMS}
        for name, v in (("U1", u1), ("U2", u2), ("U3", u3))
    }
    return {
        "U1": {"by_method": u1, "holds": all(clearly_up["U1"].values())},
        "U2": {"by_method": u2, "holds": all(clearly_up["U2"].values())},
        "U2b_descriptive": {"by_method": share},
        "U3": {
            "by_method": u3,
            "clearly_higher": sum(clearly_up["U3"].values()),
            "holds": sum(clearly_up["U3"].values()) >= U3_AT_LEAST,
        },
        "U4": {
            "by_method": u4,
            "judged": all(v["judged"] for v in u4.values()),
            # fails if a judged method fails; else not judgeable (None) if a method is not
            "holds": False if u4_failed else (None if u4_open else True),
        },
    }


DESCRIBED = (
    "Q_nothing",
    "R_noise",
    "R_grip",
    "R_drag",
    "R_brakes",
    "R_starts",
    "R_all",
    "Q_test",
    "Q_test_gentle",
    "Q_test_tight",
    "Q_fresh",
    "Q_fresh_gentle",
    "Q_fresh_tight",
    "Q_hairpin",
    "shake",
)


def described(rows: dict[str, dict[str, dict[int, dict[str, Any]]]]) -> dict[str, Any]:
    """Every other number: medians per group and the paired difference, per method."""
    out: dict[str, Any] = {}
    for name in (*DESCRIBED, "B", "R3", "Q_circuits"):
        out[name] = {
            a: {
                "new": p1().band([rows["new"][a][s][name] for s in SEEDS]),
                "twin": p1().band([rows["twin"][a][s][name] for s in SEEDS]),
                "new_minus_twin": paired(
                    [rows["new"][a][s][name] for s in SEEDS],
                    [rows["twin"][a][s][name] for s in SEEDS],
                ),
            }
            for a in ARMS
        }
    return out


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(rows: dict[str, dict[str, dict[int, dict[str, Any]]]]) -> dict[str, Any]:
    """The Brief's rule: the method and seed whose R3 falls furthest below its twin's (the
    smallest difference; ties: the order of the methods, then the lowest seed), and the size of
    noise, grip or drag where its P falls most below the twin's (ties: that order, then size)."""
    _, i, seed = min(
        (rows["new"][a][s]["R3"] - rows["twin"][a][s]["R3"], i, s)
        for i, a in enumerate(ARMS)
        for s in SEEDS
    )
    arm = ARMS[i]
    new, twin = rows["new"][arm][seed], rows["twin"][arm][seed]
    sizes = s12().SIZES
    _, j, k = min(
        (new["by_size"][kind][k] - twin["by_size"][kind][k], j, k)
        for j, kind in enumerate(R3_KINDS)
        for k in range(len(sizes[kind]))
    )
    kind = R3_KINDS[j]
    return {
        "arm": arm,
        "seed": seed,
        "run_id": new["run_id"],
        "unit": new["unit"],
        "twin_run_id": twin["run_id"],
        "twin_unit": twin["unit"],
        "R3_new_minus_twin": new["R3"] - twin["R3"],
        "kind": kind,
        "size": sizes[kind][k],
        "P_new": new["by_size"][kind][k],
        "P_twin": twin["by_size"][kind][k],
    }


def moment(rec: Any, view: np.ndarray, policy: Any, car: int, t: int, fps: int) -> dict[str, Any]:
    """What car ``car`` saw and did at step ``t``: speed, actions, the nearest wall as it was and
    as it was shown, and its easing off B at that moment."""
    return {
        "time_s": round(t / fps, 2),
        "speed_mps": round(float(rec.v[t, car]), 2),
        "throttle": round(float(rec.action[t, car, 1]), 3),
        "steer": round(float(rec.action[t, car, 0]), 3),
        "nearest_ray_m": round(float(np.min(rec.observation[t, car][:5])) * 50.0, 1),
        "nearest_ray_shown_m": round(float(np.min(view[t, car][:5])) * 50.0, 1),
        "B_here": round(s12().easing_off(policy, view[t, car][None]), 3),
    }


def failure(runs_dir: Path, f: dict[str, Any]) -> dict[str, Any]:
    """The picked network's worst drive at the picked size driven again, read 1 s, 0.5 s and 1
    step before it ended; the twin's drive of the same start and errors beside it."""
    kind, size = f["kind"], f["size"]
    keys = [
        c
        for c in p1().first_set()
        if not c.shifted
        and (
            c.noise == size and not c.car
            if kind == "noise"
            else c.noise == 0 and c.car == {kind: size}
        )
    ]
    loop = load_loop(runs_dir, f["run_id"], f["unit"])
    assert loop is not None
    _, n, car = min(
        (e["progress_frac"], n, i)
        for n, c in enumerate(keys)
        for i, e in enumerate(loop["drives"][c.key])
    )
    c = keys[n]
    out: dict[str, Any] = {**f, "condition": c.key, "car_index": car}
    track = s12().loop()
    out["start_s0_m"] = round(float(exam_starts(track.length)[0][car]), 1)
    fps = s12().FPS
    for who, run_id, unit in (
        ("new", f["run_id"], f["unit"]),
        ("twin", f["twin_run_id"], f["twin_unit"]),
    ):
        network = RunStore.open(runs_dir / run_id).load_checkpoint(unit)
        world = p1().world_for(c)
        sensed = p1().sensing(network_policy(network), c, keep=True)
        rec = run_episode(world, sensed)
        episode = s12().kept_episodes(rec)[car]
        steps = int(episode["steps"])
        view = np.stack(sensed.seen) if hasattr(sensed, "seen") else rec.observation
        policy = network_policy(network)
        backs = (("one_second_before", fps), ("half_second_before", fps // 2), ("last_step", 1))
        out[who] = {
            **{k: episode[k] for k in ("status", "steps", "progress_frac")},
            "end": script("study_s7_followup").where_on_track(track, float(episode["end_s_m"])),
            "top_speed": round(float(np.max(rec.v[: steps + 1, car])), 2),
            "moments": {
                name: moment(rec, view, policy, car, max(0, steps - back), fps)
                for name, back in backs
            },
        }
        if who == "new":
            out["same_as_the_saved_drive"] = episode == loop["drives"][c.key][car]
    return out


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def guards(runs_dir: Path, chosen: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    """G1: every pick's unchanged drives are its exam card's. G2: the seed-20 twins driven again
    under S12's conditions equal part 1's drives, and on the three road sets equal S13's and
    S11c's stored drives. G3: part 1's twins' scores are recomputed as part 1 stored them."""
    for p in chosen.values():
        loop = load_loop(runs_dir, p["run_id"], p["valid"]["unit"])
        assert loop is not None
        s12().check_unchanged(
            runs_dir, {"run_id": p["run_id"], "unit": p["valid"]["unit"]}, loop["drives"]
        )
    twin = twin_picks()
    for arm in ARMS:
        t = twin[(arm, GUARD_SEED)]
        mine, theirs = (
            load_loop(runs_dir, t["run_id"], t["valid"]["unit"]),
            twin_loop(runs_dir, arm, GUARD_SEED),
        )
        if mine is None or any(
            mine[k] != theirs[k] for k in ("drives", "easing_off", "steering_shake")
        ):
            raise SystemExit(
                f"G2: the {arm} twin under S12's conditions differs from part 1's drives"
            )
        for kind in KINDS:
            again = load_roads(runs_dir, kind, t["run_id"], t["valid"]["unit"])
            if again != twin_roads(runs_dir, kind, t["run_id"], t["valid"]["unit"]):
                raise SystemExit(
                    f"G2: the {arm} twin on the {kind} roads differs from the stored drives"
                )
    stored = json.loads(p1().RESULTS_FILE.read_text(encoding="utf-8"))["part1"]["per_network"][
        "s13"
    ]
    places = s12().counted_places(s12().load_drives(runs_dir, p1().expert_job())["drives"])
    checked = 0
    for arm in ARMS:
        for row in stored[arm]:
            again = s12().scores(twin_loop(runs_dir, arm, row["seed"]), places)
            if any(
                again[k] != row[k]
                for k in ("B", "R_noise", "R_grip", "R_drag", "R_brakes", "Q_nothing")
            ):
                raise SystemExit(f"G3: part 1's scores of S13's {arm} seed {row['seed']} differ")
            checked += 1
    return {
        "G1_unchanged_drives_are_exam_cards": len(chosen),
        "G2_twins_driven_again": len(ARMS),
        "G2_conditions_and_road_sets": [len(p1().first_set()), *KINDS],
        "G3_part1_scores_recomputed": checked,
    }


def run_facts(path: Path) -> dict[str, Any]:
    """How a run trained: checkpoints, the GA's elite drift, the best fitness's ups and downs."""
    store = RunStore.open(path)
    metrics = store.read_metrics()
    out: dict[str, Any] = {"units": len(metrics), "checkpoints": len(store.checkpoint_units())}
    drift = [m.get("elite_drift") for m in metrics if m.get("elite_drift") is not None]
    if drift:
        out["elite_drift_median"] = float(np.median(drift))
    return out


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Read every pick's drives, run the guards, score, judge U1-U4, replay the failure, write
    S12b_part2_results.json."""
    chosen = picks(runs_dir)
    twin = twin_picks()
    checks = guards(runs_dir, chosen)
    places = s12().counted_places(s12().load_drives(runs_dir, p1().expert_job())["drives"])
    rows: dict[str, dict[str, dict[int, dict[str, Any]]]] = {"new": {}, "twin": {}}
    for (arm, seed), p in sorted(chosen.items(), key=lambda kv: (ARMS.index(kv[0][0]), kv[0][1])):
        unit = p["valid"]["unit"]
        loop = load_loop(runs_dir, p["run_id"], unit)
        roads = {k: load_roads(runs_dir, k, p["run_id"], unit) for k in KINDS}
        if loop is None or any(v is None for v in roads.values()):
            raise SystemExit(f"no drives for {p['run_id']} unit {unit}; run --drive")
        row = network_row(runs_dir, arm, seed, p["run_id"], unit, loop, roads, places)
        row.update(
            {
                "V": p["valid"]["V"],
                "T_training": p["valid"]["T"],
                "x_lap": s13().finite(p["x_lap"]),
                "training_min": p["training_min"],
                **run_facts(runs_dir / p["run_id"]),
            }
        )
        rows["new"].setdefault(arm, {})[seed] = row
        t = twin[(arm, seed)]
        t_unit = t["valid"]["unit"]
        t_roads = {k: twin_roads(runs_dir, k, t["run_id"], t_unit) for k in KINDS}
        t_row = network_row(
            runs_dir,
            arm,
            seed,
            t["run_id"],
            t_unit,
            twin_loop(runs_dir, arm, seed),
            t_roads,
            places,
        )
        t_row.update({"V": t["valid"]["V"], "x_lap": t["x_lap"], "checkpoints": t["checkpoints"]})
        rows["twin"].setdefault(arm, {})[seed] = t_row
    picked = pick_failure(rows)
    made = {
        "study": STUDY,
        "part": 2,
        "design": {
            "arms": list(ARMS),
            "seeds": list(SEEDS),
            "budget_env_steps": BUDGET,
            "disturb": {k: list(v) for k, v in asdict(DisturbRanges()).items()},
            "checkpoint_every": {"ga": 1, "es": 1, "ppo": None},
            "twins": "S13's ten-road runs of the same seeds",
            "loop_conditions": len(p1().first_set()),
            "road_sets": list(KINDS),
            "loop_fingerprint_prefix": loop_digest()[:8],
            "bootstrap": {"resamples": p1().RESAMPLES, "seed": p1().BOOTSTRAP_SEED},
        },
        "dry_check": json.loads((runs_dir / DRY / DRY_FILE).read_text(encoding="utf-8"))
        if (runs_dir / DRY / DRY_FILE).is_file()
        else None,
        "guards": checks,
        "predictions": judge(rows),
        "descriptive": described(rows),
        "failure": failure(runs_dir, picked),
        "per_network": {
            g: {
                a: [
                    {k: v for k, v in r.items() if k not in ("by_size", "laps")}
                    for r in by.values()
                ]
                for a, by in rows[g].items()
            }
            for g in rows
        },
        "laps": {
            g: {a: {s: r["laps"] for s, r in by.items()} for a, by in rows[g].items()} for g in rows
        },
    }
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    p = made["predictions"]
    for name in ("U1", "U2", "U3"):
        parts = []
        for a in ARMS:
            d = p[name]["by_method"][a]
            parts.append(f"{a} {d['estimate']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
        print(f"{name} {'holds' if p[name]['holds'] else 'fails'}: " + "; ".join(parts))
    u4 = p["U4"]["by_method"]
    word = {True: "holds", False: "fails", None: "not judgeable"}
    print(
        f"U4 {word[p['U4']['holds']]}: "
        + "; ".join(
            f"{a} {word[u4[a]['holds']]}, median {u4[a]['median_s']:+.2f} s over "
            f"{u4[a]['pairs']} pairs"
            for a in ARMS
        )
    )
    f = made["failure"]
    print(
        f"failure: {f['arm']} seed {f['seed']}, {f['condition']}, car {f['car_index']}: "
        f"{f['new']['status']} at {f['new']['progress_frac']:.2f}, twin {f['twin']['status']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-check", action="store_true", help="the checks before training")
    parser.add_argument("--train", action="store_true", help="make the missing runs")
    parser.add_argument("--validate", action="store_true", help="validate every checkpoint")
    parser.add_argument("--drive", action="store_true", help="make the missing drives")
    parser.add_argument("--drive-again", action="store_true", help="make every drive again")
    parser.add_argument("--skip-analysis", action="store_true", help="stop after the steps asked")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the results file")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.dry_check:
        dry_check(runs_dir, args.workers)
    if args.train:
        train(runs_dir, args.workers)
    if args.validate:
        validate(runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.skip_analysis:
        return
    if args.only_figures:
        made = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    else:
        made = analyse(runs_dir)
    if args.figures or args.only_figures:
        draw_figures(made)


# ── the figures ─────────────────────────────────────────────────────────────────────────────


def draw_figures(made: dict[str, Any]) -> None:
    """One panel per prediction's number: each seed's new-minus-twin difference per method,
    with the median and its interval."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = (
        ("B", "U1: easing off B"),
        ("R3", "U2: robustness R3"),
        ("Q_circuits", "U3: Q on the circuits"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    per = {
        g: {a: {r["seed"]: r for r in rs} for a, rs in by.items()}
        for g, by in made["per_network"].items()
    }
    for ax, (name, title) in zip(axes[:3], names, strict=True):
        for i, a in enumerate(ARMS):
            d = [per["new"][a][s][name] - per["twin"][a][s][name] for s in SEEDS]
            ax.scatter([i] * len(d), d, s=14, alpha=0.6, color=f"C{i}")
            est = made["predictions"]["U1" if name == "B" else "U2" if name == "R3" else "U3"][
                "by_method"
            ][a]
            ax.errorbar(
                [i + 0.25],
                [est["estimate"]],
                yerr=[[est["estimate"] - est["ci"][0]], [est["ci"][1] - est["estimate"]]],
                fmt="o",
                color="black",
                capsize=3,
            )
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(len(ARMS)), [a.upper() for a in ARMS])
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("practised minus twin")
    ax = axes[3]
    for i, a in enumerate(ARMS):
        d = [x for x in made["predictions"]["U4"]["by_method"][a]["per_seed_s"] if x is not None]
        ax.scatter([i] * len(d), d, s=14, alpha=0.6, color=f"C{i}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.axhline(U4_MAX_S, color="grey", lw=0.8, ls="--")
    ax.set_xticks(range(len(ARMS)), [a.upper() for a in ARMS])
    ax.set_title("U4: lap on the training roads", fontsize=10)
    ax.set_ylabel("seconds slower")
    fig.suptitle(
        "S12b part 2: practising under change, each seed against its S13 twin", fontsize=11
    )
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "S12b_part2.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
