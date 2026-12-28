"""Study S11e: ten more seeds for S11's and S12's narrow verdicts (limitation L12.4).

Run from the repository root:

    uv run python scripts/study_s11e.py --dry-check                        # the twins, ~5 min
    uv run python scripts/study_s11e.py --train --only-train --workers 11  # the 70 runs
    uv run python scripts/study_s11e.py --drive --workers 11               # drive, then analyse
    uv run python scripts/study_s11e.py                                    # only analyse
    uv run --with matplotlib python scripts/study_s11e.py --only-figures   # redraw from the JSON

Design and predictions: L12.4's Brief, copied into docs/studies/S11e.md before any run.

**What is trained.** Seven methods on ``train_loop_01`` from scratch, seeds 30-39: imitation,
DAgger, random search, the GA, ES, REINFORCE and the actor-critic. Each run's config is the stored
config of S11's run of seed 20 of its method (its *twin*: S10's imitation, S8a's GA and ES, S11's
others), read again by today's code, with only the seed, the tag and, for the GA and ES, the budget
changed (:func:`s11e_config`). The twins of the GA and ES ran 40 M environment steps, of which S11
read only the checkpoints within 10 M; a 10 M run has exactly those checkpoints, because its last
unit ends past 10 M and is not read (guard G1 checks that it does).

**What is driven.** S11's reader (``study_s11.read_run``) picks each run's *normal* and *fastest*
network within 10 M. Both drive S11's 40 generated roads from the exam's 10 starts; the normal one
also drives S12's 67 conditions on ``train_loop_01``. The drives are cached in
``runs/.s11e_drives/`` (``roads/`` and ``changes/``); S11's and S12's caches are only read.

**What is judged.** Every measure three times: seeds 20-29 (S11's and S12's own numbers, recomputed
from their caches and checked against their results files), 30-39 alone and all 20. E1-E4 are
judged on all 20 (:func:`predictions`):

* E1: DAgger's Q on tight roads clearly above the hand-wired neuron's (S11 H5, S11's two
  intervals);
* E2: the GA's fastest network clearly below its normal one over all 40 roads (S11 H3);
* E3: among the networks that count, imitation's R(grip) clearly above random search's and ES's
  (S12 H2, S12's unpaired interval);
* E4: at least 12 of 20 ES networks, 14 of 20 REINFORCE and 14 of 20 actor-critic networks finish
  all 10 starts of the unchanged loop.

Numbers go to docs/studies/S11e_results.json (the same bytes on every analysis of the same drives),
the picture to docs/studies/figures/S11e_narrow.png.
"""

import os

# One thread per process, as S8a, S10 and S11 trained. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.episode import run_episode  # noqa: E402
from neurodrive.env.generate import tightest_radius  # noqa: E402
from neurodrive.env.policies import network_policy  # noqa: E402
from neurodrive.experiment.config import parse_config, resolved  # noqa: E402
from neurodrive.experiment.db import run_folders  # noqa: E402
from neurodrive.experiment.exam import exam_track  # noqa: E402
from neurodrive.experiment.reproduce import compare_runs  # noqa: E402
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    save_dagger_dataset,
)
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.supervised.demos import DEFAULT_DATASETS_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STUDIES = ROOT / "docs" / "studies"
S11_RESULTS = STUDIES / "S11_results.json"
S12_RESULTS = STUDIES / "S12_results.json"
RESULTS_FILE = STUDIES / "S11e_results.json"
FIGURES_DIR = STUDIES / "figures"
CACHE = ".s11e_drives"  # under the runs folder: roads/ and changes/
DRY = ".s11e_dry"  # under the runs folder: the dry check's runs
DRY_FILE = "dry_check.json"  # under the dry folder

STUDY = "S11e"
OLD_SEEDS = tuple(range(20, 30))  # S11's and S12's
NEW_SEEDS = tuple(range(30, 40))
TWIN_SEED = 20
GROUPS = {"s20_29": OLD_SEEDS, "s30_39": NEW_SEEDS, "all": (*OLD_SEEDS, *NEW_SEEDS)}
BUDGET = 10_000_000  # X, as in S11
ARMS = ("imitation", "dagger", "random_search", "ga", "es", "reinforce", "actor_critic")
FORTY_M = ("ga", "es")  # their twins (S8a) ran 40 M; here 10 M
STEP_BUDGET = ("random_search", "ga", "es", "reinforce", "actor_critic")  # stop at 10 M steps
# What an S11e config may change from its twin's (dotted keys). Anything else is refused.
ALLOWED = frozenset({"seed", "tag", "budget.env_steps"})
LONGEST_FIRST = ("actor_critic", "random_search", "reinforce", "es", "ga", "imitation", "dagger")
RULES = ("normal", "fast")
E3_RIVALS = ("random_search", "es")
E4_AT_LEAST = {"es": 12, "reinforce": 14, "actor_critic": 14}
S12_SCORES = (
    *("T", "B", "shake", "Q_nothing", "C_starts"),
    *("R_noise", "R_grip", "R_drag", "R_brakes", "R_starts", "R_all"),
)


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once: S11's reader, roads and
    scores, S12's conditions and scores, S13's config check and trainer."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s11() -> ModuleType:
    return script("study_s11")


def s12() -> ModuleType:
    return script("study_s12")


def s13() -> ModuleType:
    return script("study_s13")


@cache
def s11_results() -> dict[str, Any]:
    return json.loads(S11_RESULTS.read_text(encoding="utf-8"))


@cache
def s12_results() -> dict[str, Any]:
    return json.loads(S12_RESULTS.read_text(encoding="utf-8"))


# ── the configs ─────────────────────────────────────────────────────────────────────────────


def twin_ids() -> dict[str, str]:
    """{arm: run id} of S11's run of seed 20 of each method (S11_results.json)."""
    rows = s11_results()["per_seed"]
    return {arm: next(r["run_id"] for r in rows[arm] if r["seed"] == TWIN_SEED) for arm in ARMS}


def twin_config(runs_dir: Path, arm: str) -> dict[str, Any]:
    """The twin's stored config, read again by today's code: fields added since (such as ES's
    ``examine_final``, off by default) get their defaults, which are what the twin ran with."""
    stored = RunStore.open(runs_dir / twin_ids()[arm]).read_config()
    return resolved(parse_config(stored, source=stored["tag"]))


def tag_of(arm: str, seed: int) -> str:
    return f"s11e-{arm}-s{seed}"


def s11e_config(twin: dict[str, Any], arm: str, seed: int) -> dict[str, Any]:
    """The config of ``arm`` and ``seed``: the twin's with the seed and the tag changed, and for
    the GA and ES the budget cut from 40 M to 10 M environment steps; nothing else."""
    if twin.get("method") != arm or twin.get("seed") != TWIN_SEED:
        got = f"{twin.get('method')} seed {twin.get('seed')}"
        raise ValueError(f"the twin of {arm} must be its seed {TWIN_SEED}, got {got}")
    data = copy.deepcopy(twin)
    data["seed"], data["tag"] = seed, tag_of(arm, seed)
    if arm in FORTY_M:
        data["budget"]["env_steps"] = BUDGET
    return data


def check_config(twin: dict[str, Any], mine: dict[str, Any]) -> None:
    """Refuse a config that changes anything but the seed, the tag and the budget (G1)."""
    extra = s13().changed_keys(twin, mine) - ALLOWED
    if extra:
        raise ValueError(f"the S11e config changes more than its seed: {sorted(extra)}")


# ── the dry check ───────────────────────────────────────────────────────────────────────────


def shortened(data: dict[str, Any], arm: str) -> dict[str, Any]:
    """The same config, stopped after a few units: 3 epochs of imitation (one examined
    checkpoint, every third), 2 rounds of DAgger, 2 units of the others."""
    data = copy.deepcopy(data)
    if arm == "imitation":
        data["training"]["epochs"] = 3
    elif arm == "dagger":
        data["dagger"]["rounds"] = 2
    else:
        data["budget"] = {"units": 2, "env_steps": None, "wall_clock_s": None}
    return data


def _dry_job(job: tuple[str, str, str, dict[str, Any]]) -> dict[str, Any]:
    """Train one shortened seed-20 config into ``folder`` and compare it with its twin."""
    arm, folder, twin_path, data = job
    store = s13().train_from(data, Path(folder), {"purpose": f"S11e dry check ({arm})"})
    made = store.read_meta().get("dagger_dataset")
    if made:  # a DAgger run saves its collected frames as a dataset; this one is not wanted
        shutil.rmtree(Path(DEFAULT_DATASETS_DIR) / made)
    found = compare_runs(twin_path, store.path)
    return {
        "arm": arm,
        "units": found.units,
        "same": not found.differences,
        "differences": [str(d) for d in found.differences[:5]],
    }


def dry_check(runs_dir: Path, workers: int) -> dict[str, Any]:
    """G2: each twin's config rebuilt by :func:`s11e_config` with its own seed 20, shortened,
    must equal the stored twin file for file (``reproduce.compare_runs``)."""
    folder = runs_dir / DRY
    if folder.exists():
        shutil.rmtree(folder)
    jobs = []
    for arm in ARMS:
        twin = twin_config(runs_dir, arm)
        data = shortened(s11e_config(twin, arm, TWIN_SEED), arm)
        jobs.append((arm, str(folder), str(runs_dir / twin_ids()[arm]), data))
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        found = list(pool.map(_dry_job, jobs))
    made = {"passed": all(r["same"] for r in found), "checks": found}
    (folder / DRY_FILE).write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
    for r in found:
        print(json.dumps(r), flush=True)
    if not made["passed"]:
        raise SystemExit("the dry check failed")
    print(f"{datetime.now():%H:%M:%S} dry check passed", flush=True)
    return made


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S11e run folder in ``runs_dir`` by tag: [(status, path), ...]."""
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
        learner = learner_from_config(store.read_config(), runs_dir=runs_dir)
        resume(learner, store)
        if arm == "dagger":
            save_dagger_dataset(store, learner)
    else:
        store = s13().train_from(data, runs_dir, {"sweep": sweep_id, "study": STUDY})
    metrics = store.read_metrics()
    last = metrics[-1]
    return (
        f"{arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, {last['wall_clock_s'] / 60:.1f} min training"
    )


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs (and finish killed ones), several processes side by side, the
    longest methods first. A run depends only on its config and seed, so this changes no number,
    only wall-clock times. A failed run is printed and the others go on."""
    found, when = study_runs(runs_dir), f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = []
    for arm in LONGEST_FIRST:
        twin = twin_config(runs_dir, arm)
        for seed in NEW_SEEDS:
            if any(s == "completed" for s, _ in found.get(tag_of(arm, seed), [])):
                continue
            data = s11e_config(twin, arm, seed)
            check_config(twin, data)
            jobs.append((arm, seed, f"{when}-s11e-{arm}", str(runs_dir), data))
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
    """{arm: {seed: run folder}} of the 70 S11e runs; stops when one is missing, unfinished or
    repeated."""
    found: dict[str, dict[int, Path]] = {arm: {} for arm in ARMS}
    for tag, runs in study_runs(runs_dir).items():
        for arm in ARMS:
            for seed in NEW_SEEDS:
                if tag != tag_of(arm, seed):
                    continue
                if len(runs) > 1:
                    raise SystemExit(f"two runs for {arm} seed {seed}")
                status, path = runs[0]
                if status != "completed":
                    raise SystemExit(f"{path.name} is {status}; finish it (--train) first")
                found[arm][seed] = path
    missing = [f"{a} seed {s}" for a in ARMS for s in NEW_SEEDS if s not in found[a]]
    if missing:
        raise SystemExit(f"missing runs: {', '.join(missing)}")
    return found


def guard_configs(runs_dir: Path, found: dict[str, dict[int, Path]]) -> dict[str, Any]:
    """G1: every run's stored config is its twin's but for the seed, the tag and the budget,
    and a run with a budget of environment steps ended past 10 M, so the checkpoint of its last
    unit is never read (a 40 M twin has every checkpoint within 10 M that this run has)."""
    ended = {}
    for arm in ARMS:
        twin = twin_config(runs_dir, arm)
        for seed, path in found[arm].items():
            store = RunStore.open(path)
            check_config(twin, store.read_config())
            last = store.read_metrics()[-1]["env_steps_total"]
            if arm in STEP_BUDGET and last <= BUDGET:
                raise SystemExit(f"{path.name} ended at {last:,} steps, not past 10 M")
            ended[f"{arm} {seed}"] = int(last)
    return {"configs_checked": sum(len(by) for by in found.values()), "ended_steps": ended}


# ── driving ─────────────────────────────────────────────────────────────────────────────────


def roads_file(runs_dir: Path, run_id: str, unit: int) -> Path:
    return runs_dir / CACHE / "roads" / f"{run_id}-u{unit}.json"


def changes_file(runs_dir: Path, run_id: str, unit: int) -> Path:
    return runs_dir / CACHE / "changes" / f"{run_id}-u{unit}.json"


def drive_roads(network: Any, tracks: tuple[Any, ...]) -> dict[str, list[dict[str, Any]]]:
    """``network`` from the exam's 10 starts on each of ``tracks``, as ``study_s11`` drives
    them (mirrored starts on a mirrored road); S11's kept fields of every drive."""

    def policy_for(world):
        return network_policy(network)

    drives = {}
    for track in tracks:
        part, _ = exam_track(track, policy_for, s11().starts_on(track))
        drives[track.name] = [{k: e[k] for k in s11().KEPT} for e in part.episodes]
    return drives


def drive_changes(make_policy: Any, conditions: tuple[Any, ...]) -> dict[str, Any]:
    """A driver (world -> policy) under each of S12's ``conditions``, as ``study_s12`` drives it,
    with easing off and the steering shake from its unchanged drives."""
    m = s12()
    drives: dict[str, list[dict[str, Any]]] = {}
    easing = shake = None
    for c in conditions:
        world = m.world_for(c)
        policy = make_policy(world)
        rec = run_episode(world, m.sensing(policy, c))
        drives[c.key] = m.kept_episodes(rec)
        if c.kind == "nothing":
            driving = rec.alive[: rec.n_steps]
            views = rec.observation[: rec.n_steps][driving]
            easing, shake = m.easing_off(policy, views), m.steering_shake(policy, views)
    return {"drives": drives, "easing_off": easing, "steering_shake": shake}


def _roads_job(job: tuple[str, str, int]) -> str:
    """One checkpoint on S11's 40 roads, saved in this study's cache."""
    folder, run_id, unit = job
    network = RunStore.open(Path(folder) / run_id).load_checkpoint(unit)
    drives = drive_roads(network, s11().roads())
    path = roads_file(Path(folder), run_id, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"roads": s11().roads_digest(), "drives": drives}, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path.name


def _changes_job(job: tuple[str, dict[str, Any]]) -> str:
    """One normal network under S12's 67 conditions, saved in this study's cache."""
    runs_dir, one = Path(job[0]), job[1]
    made = drive_changes(s12().driver_for(runs_dir, one), s12().conditions())
    path = changes_file(runs_dir, one["run_id"], one["unit"])
    path.parent.mkdir(parents=True, exist_ok=True)
    made = {"conditions": s12().conditions_digest(), **made}
    path.write_text(json.dumps(made, sort_keys=True) + "\n", encoding="utf-8")
    return path.name


def load_roads(runs_dir: Path, run_id: str, unit: int) -> dict[str, Any] | None:
    """The saved road drives, or None when there are none for S11's roads."""
    path = roads_file(runs_dir, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == s11().roads_digest() else None


def load_changes(runs_dir: Path, run_id: str, unit: int) -> dict[str, Any] | None:
    """The saved drives under S12's conditions, or None when there are none for them."""
    path = changes_file(runs_dir, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if data["conditions"] == s12().conditions_digest() else None


@cache
def _read_run(arm: str, seed: int, path: Path) -> dict[str, Any]:
    return s11().read_run(arm, seed, path)


def new_rows(runs_dir: Path) -> dict[str, dict[int, dict[str, Any]]]:
    """{arm: {seed: S11's record of the run}}: both networks, their training-track and exam
    numbers (a fresh copy, so that scores can be added)."""
    return {
        arm: {seed: copy.deepcopy(_read_run(arm, seed, path)) for seed, path in by.items()}
        for arm, by in find_runs(runs_dir).items()
    }


def guard_rows() -> dict[str, dict[str, Any]]:
    """{arm: S11's row of its seed-20 run}: the networks G3 drives again."""
    rows = s11_results()["per_seed"]
    return {arm: next(r for r in rows[arm] if r["seed"] == TWIN_SEED) for arm in ARMS}


def change_job(arm: str, row: dict[str, Any]) -> dict[str, Any]:
    return {"arm": arm, "seed": row["seed"], "run_id": row["run_id"], "unit": row["normal"]["unit"]}


def wanted(runs_dir: Path) -> tuple[list[tuple[str, int]], list[dict[str, Any]]]:
    """Every (run, unit) for the roads, once when both rules pick the same checkpoint, and every
    normal network for the conditions; the seed-20 networks of G3 first."""
    rows = new_rows(runs_dir)
    guard = guard_rows()
    roads = [(guard[a]["run_id"], guard[a]["normal"]["unit"]) for a in ARMS]
    roads += [
        (r["run_id"], r[rule]["unit"]) for a in ARMS for r in rows[a].values() for rule in RULES
    ]
    changes = [change_job(a, guard[a]) for a in ARMS]
    changes += [change_job(a, r) for a in ARMS for r in rows[a].values()]
    return list(dict.fromkeys(roads)), changes


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all of them), several processes side by side."""
    roads, changes = wanted(runs_dir)
    roads = [j for j in roads if again or load_roads(runs_dir, *j) is None]
    changes = [
        j for j in changes if again or load_changes(runs_dir, j["run_id"], j["unit"]) is None
    ]
    print(
        f"{datetime.now():%H:%M:%S} {len(roads)} networks on 40 roads, "
        f"{len(changes)} under {len(s12().conditions())} conditions",
        flush=True,
    )
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_changes_job, (str(runs_dir), j)) for j in changes]
        futures += [pool.submit(_roads_job, (str(runs_dir), *j)) for j in roads]
        for i, future in enumerate(as_completed(futures), start=1):
            future.result()  # a failed drive stops the study here
            if i % 20 == 0 or i == len(futures):
                print(f"{datetime.now():%H:%M:%S} {i} of {len(futures)}", flush=True)


# ── S11's measures ──────────────────────────────────────────────────────────────────────────


def stack(by_seed: dict[int, np.ndarray], seeds: tuple[int, ...]) -> np.ndarray:
    """The (seeds, 20, 2) progress tables of ``seeds``, in that order."""
    return np.stack([by_seed[s] for s in seeds])


def s11_tables(
    runs_dir: Path, rows: dict[str, dict[int, dict[str, Any]]]
) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, dict[str, dict[int, np.ndarray]]]]:
    """Every seed's S11 record with its road scores, and its progress table per rule.

    Seeds 20-29 come from S11's results file and S11's cache: their scores, recomputed with
    S11's own functions, must equal the stored ones (G4). Seeds 30-39 come from this study's
    cache."""
    m = s11()
    records: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in ARMS}
    tables: dict[str, dict[str, dict[int, np.ndarray]]] = {a: {r: {} for r in RULES} for a in ARMS}
    for arm in ARMS:
        for row in s11_results()["per_seed"][arm]:
            for rule in RULES:
                drives = m.load_drives(runs_dir, row["run_id"], row[rule]["unit"])
                if drives is None:
                    raise SystemExit(f"S11's cache lacks {row['run_id']}; S11e only reads it")
                table = m.progress_table(drives)
                again = m.scores(table, drives)
                if any(again[k] != row[rule][k] for k in again):
                    raise SystemExit(f"G4: S11's scores of {row['run_id']} ({rule}) differ")
                tables[arm][rule][row["seed"]] = table
            records[arm][row["seed"]] = row
        for seed, row in rows[arm].items():
            for rule in RULES:
                drives = load_roads(runs_dir, row["run_id"], row[rule]["unit"])
                if drives is None:
                    raise SystemExit(f"no road drives for {row['run_id']}; run --drive first")
                table = m.progress_table(drives)
                row[rule] |= m.scores(table, drives)
                tables[arm][rule][seed] = table
            records[arm][seed] = row
    return records, tables


def neuron_table(runs_dir: Path) -> np.ndarray:
    """The hand-wired neuron's progress per road (20, 2), from S11's cache; it must equal the
    one in S11's results file (G4)."""
    m = s11()
    run_id = next(r for r in s11_results()["baselines"]["run_ids"] if "hand_neuron" in r)
    drives = m.load_drives(runs_dir, run_id, 0)
    if drives is None:
        raise SystemExit("S11's cache lacks the hand-wired neuron")
    table = m.progress_table(drives)
    if table.tolist() != s11_results()["baselines"]["hand_neuron_per_road"]:
        raise SystemExit("G4: the neuron's road drives differ from S11's results")
    return table


def s11_contrasts(
    tables: dict[str, dict[str, dict[int, np.ndarray]]], neuron: np.ndarray, seeds: tuple[int, ...]
) -> dict[str, dict[str, Any]]:
    """S11's five families of contrasts among the seven methods, by S11's own rule, on ``seeds``
    (named as in S11's results file)."""
    m = s11()
    normal = {a: stack(tables[a]["normal"], seeds) for a in ARMS}
    q = {a: m.quality(t) for a, t in normal.items()}
    fast = {a: m.quality(stack(tables[a]["fast"], seeds)) for a in ARMS}
    return {
        "imitation_minus": {
            a: m.contrast(q["imitation"], m.BANDS["all"], q[a]) for a in ARMS if a != "imitation"
        },
        "gentle_minus_tight": {a: m.contrast(q[a], m.GENTLE_MINUS_TIGHT) for a in ARMS},
        "fast_minus_normal": {a: m.contrast(fast[a] - q[a], m.BANDS["all"]) for a in ARMS},
        "original_minus_mirror": {
            a: m.contrast(m.mirror_gap(t), m.BANDS["all"]) for a, t in normal.items()
        },
        "tight_minus_neuron": {
            a: m.contrast(q[a] - m.quality(neuron), m.BANDS["tight"]) for a in ARMS
        },
    }


S11_FAMILIES = {  # our family -> S11's hypothesis that holds it
    "imitation_minus": "H1",
    "gentle_minus_tight": "H2",
    "fast_minus_normal": "H3",
    "original_minus_mirror": "H4",
    "tight_minus_neuron": "H5",
}


def check_s11_contrasts(mine: dict[str, dict[str, Any]]) -> None:
    """G4: seeds 20-29 give S11's stored contrasts exactly."""
    stored = s11_results()["hypotheses"]
    for family, by in mine.items():
        theirs = stored[S11_FAMILIES[family]][family]
        for arm, c in by.items():
            if json.loads(json.dumps(c)) != theirs[arm]:
                raise SystemExit(f"G4: S11's {family} for {arm} differs")


# ── S12's measures ──────────────────────────────────────────────────────────────────────────


@cache
def s12_places(runs_dir: Path) -> list[tuple[str, int]]:
    """S12's 155 shifted starts that count, from the scripted expert's drives in S12's cache."""
    m = s12()
    expert = next(j for j in m.jobs_of(m.read_s11()) if j["arm"] == "scripted_expert")
    found = m.load_drives(runs_dir, expert)
    if found is None:
        raise SystemExit("S12's cache lacks the scripted expert")
    return m.counted_places(found["drives"])


def s12_rows(
    runs_dir: Path, rows: dict[str, dict[int, dict[str, Any]]]
) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, Any]]:
    """Every seed's S12 scores, and the neuron's. Seeds 20-29 come from S12's cache and must
    equal S12's results file (G4); seeds 30-39 from this study's cache, their unchanged drives
    checked against their exam cards (G5)."""
    m, places = s12(), s12_places(runs_dir)
    stored = s12_results()["per_network"]
    out: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in ARMS}
    neuron: dict[str, Any] = {}
    for job in m.jobs_of(m.read_s11()):
        if job["arm"] not in (*ARMS, "hand_neuron"):
            continue
        data = m.load_drives(runs_dir, job)
        if data is None:
            raise SystemExit(f"S12's cache lacks {job['run_id']}; S11e only reads it")
        again = {**job, **m.scores(data, places)}
        theirs = next(r for r in stored[job["arm"]] if r["run_id"] == job["run_id"])
        if any(again[k] != theirs[k] for k in S12_SCORES):
            raise SystemExit(f"G4: S12's scores of {job['run_id']} differ")
        if job["arm"] == "hand_neuron":
            neuron = again
        else:
            out[job["arm"]][job["seed"]] = again
    for arm in ARMS:
        for seed, row in rows[arm].items():
            job = change_job(arm, row)
            data = load_changes(runs_dir, job["run_id"], job["unit"])
            if data is None:
                raise SystemExit(f"no changed drives for {job['run_id']}; run --drive first")
            m.check_unchanged(runs_dir, job, data["drives"])  # G5
            out[arm][seed] = {**job, **m.scores(data, places)}
    return out, neuron


def counted(rows: dict[int, dict[str, Any]], seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    """The networks of ``seeds`` that finish all 10 starts of the unchanged loop (S12's rule)."""
    return [rows[s] for s in seeds if rows[s]["T"] >= 1.0]


def s12_contrasts(
    rows: dict[str, dict[int, dict[str, Any]]], neuron: dict[str, Any], seeds: tuple[int, ...]
) -> dict[str, dict[str, Any]]:
    """S12's H1-H3 contrasts among the seven methods, by S12's own rule, on the networks of
    ``seeds`` that count (named as in S12's results file)."""
    m = s12()

    def r(arm: str, kind: str) -> list[float]:
        return [x[f"R_{kind}"] for x in counted(rows[arm], seeds)]

    def versus(a: list[float], b: list[float] | float) -> dict[str, Any] | None:
        return m.contrast(a, b) if a and (isinstance(b, float) or b) else None

    out = {
        "noise_minus_neuron": {a: versus(r(a, "noise"), float(neuron["R_noise"])) for a in ARMS},
        "grip_imitation_minus": {
            a: versus(r("imitation", "grip"), r(a, "grip")) for a in ARMS if a != "imitation"
        },
    }
    for mine in m.FROM_EXPERT:
        out[f"drag_{mine}_minus"] = {
            a: versus(r(mine, "drag"), r(a, "drag")) for a in ARMS if a not in m.FROM_EXPERT
        }
    return out


S12_FAMILIES = {
    "noise_minus_neuron": "H1",
    "grip_imitation_minus": "H2",
    "drag_imitation_minus": "H3",
    "drag_dagger_minus": "H3",
}


def check_s12_contrasts(mine: dict[str, dict[str, Any]]) -> None:
    """G4: seeds 20-29 give S12's stored contrasts exactly."""
    stored = s12_results()["hypotheses"]
    for family, by in mine.items():
        theirs = stored[S12_FAMILIES[family]][family]
        for arm, c in by.items():
            if json.loads(json.dumps(c)) != theirs[arm]:
                raise SystemExit(f"G4: S12's {family} for {arm} differs")


# ── the guards on the drives ────────────────────────────────────────────────────────────────


def guard_drives(runs_dir: Path) -> dict[str, Any]:
    """G3: this study's drives of the seven seed-20 normal networks equal S11's and S12's."""
    out = {}
    for arm, row in guard_rows().items():
        job = change_job(arm, row)
        mine_roads = load_roads(runs_dir, job["run_id"], job["unit"])
        mine_changes = load_changes(runs_dir, job["run_id"], job["unit"])
        theirs = s12().load_drives(runs_dir, job)
        if mine_roads is None or mine_changes is None or theirs is None:
            raise SystemExit(f"G3: drives of {job['run_id']} missing; run --drive first")
        same_roads = mine_roads == s11().load_drives(runs_dir, job["run_id"], job["unit"])
        same_changes = all(
            mine_changes[k] == theirs[k] for k in ("drives", "easing_off", "steering_shake")
        )
        if not (same_roads and same_changes):
            raise SystemExit(f"G3: {job['run_id']} drives differently from S11's or S12's cache")
        out[arm] = job["run_id"]
    return {"networks": out, "same": True}


def guard_dry(runs_dir: Path) -> dict[str, Any]:
    """G2: the dry check's record, which must have passed."""
    path = runs_dir / DRY / DRY_FILE
    if not path.is_file():
        raise SystemExit("G2: no dry check; run --dry-check first")
    made = json.loads(path.read_text(encoding="utf-8"))
    if not made["passed"] or sorted(r["arm"] for r in made["checks"]) != sorted(ARMS):
        raise SystemExit("G2: the dry check did not pass for all seven methods")
    return {"passed": True, "units": {r["arm"]: r["units"] for r in made["checks"]}}


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def predictions(
    s11c: dict[str, dict[str, dict[str, Any]]],
    s12c: dict[str, dict[str, dict[str, Any]]],
    counts: dict[str, dict[str, int]],
) -> dict[str, Any]:
    """E1-E4, judged on all 20 seeds; each also says what 30-39 alone gives."""

    def sign(c: dict[str, Any] | None) -> int:
        return 0 if c is None else int(c["sign"])

    def judged(holds: Any) -> dict[str, bool]:
        return {g: bool(holds(g)) for g in ("all", "s30_39")}

    e1 = judged(lambda g: sign(s11c[g]["tight_minus_neuron"]["dagger"]) > 0)
    e2 = judged(lambda g: sign(s11c[g]["fast_minus_normal"]["ga"]) < 0)
    e3 = judged(lambda g: all(sign(s12c[g]["grip_imitation_minus"][a]) > 0 for a in E3_RIVALS))
    e4_all = {a: counts["all"][a] >= n for a, n in E4_AT_LEAST.items()}
    e4_new = {a: 2 * counts["s30_39"][a] >= n for a, n in E4_AT_LEAST.items()}  # half the seeds
    return {
        "E1": {
            "holds": e1["all"],
            "holds_on_30_39": e1["s30_39"],
            "tight_minus_neuron": {g: s11c[g]["tight_minus_neuron"]["dagger"] for g in GROUPS},
        },
        "E2": {
            "holds": e2["all"],
            "holds_on_30_39": e2["s30_39"],
            "fast_minus_normal": {g: s11c[g]["fast_minus_normal"]["ga"] for g in GROUPS},
        },
        "E3": {
            "holds": e3["all"],
            "holds_on_30_39": e3["s30_39"],
            "grip_imitation_minus": {
                a: {g: s12c[g]["grip_imitation_minus"][a] for g in GROUPS} for a in E3_RIVALS
            },
        },
        "E4": {
            "holds": all(e4_all.values()),
            "holds_on_30_39": all(e4_new.values()),
            "at_least": E4_AT_LEAST,
            "counted": {a: {g: counts[g][a] for g in GROUPS} for a in E4_AT_LEAST},
            "by_arm": e4_all,
        },
    }


def agreement(by_group: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """How often seeds 30-39 alone give the same sign (clearly up, clearly down, or not clear) as
    seeds 20-29 alone, per family and in all."""
    out: dict[str, Any] = {}
    same = total = 0
    for family, old in by_group["s20_29"].items():
        new = by_group["s30_39"][family]
        pairs = [
            (arm, (c or {}).get("sign", 0), (new[arm] or {}).get("sign", 0))
            for arm, c in old.items()
        ]
        out[family] = {arm: {"s20_29": a, "s30_39": b} for arm, a, b in pairs}
        same += sum(a == b for _, a, b in pairs)
        total += len(pairs)
    return {"same": same, "of": total, "by_family": out}


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(
    tables: dict[int, np.ndarray], records: dict[int, dict[str, Any]], neuron: np.ndarray
) -> dict[str, Any]:
    """The rule written before the runs: among the new DAgger normal networks, the lowest Q on
    tight roads (ties: the lowest seed); on it, the tight road, original or mirror, where it falls
    furthest below the neuron (ties: the first in S11's order). ``tables`` and ``records`` are
    keyed by seed (seeds 30-39 only)."""
    m = s11()
    q, seed = min(
        (float(m.seed_values(m.quality(tables[s][None]), m.BANDS["tight"])[0]), s)
        for s in sorted(tables)
    )
    table = tables[seed]
    half = len(table) // 2  # the first half of the roads is gentle
    gap = (table[half:] - neuron[half:]).reshape(-1)
    i = int(np.argmin(gap))
    return {
        "arm": "dagger",
        "seed": seed,
        "run_id": records[seed]["run_id"],
        "unit": records[seed]["normal"]["unit"],
        "Q_tight": q,
        "road_index": 2 * half + i,  # roads(): index 2r is road r, 2r + 1 its mirror image
        "road_progress": float(table[half:].reshape(-1)[i]),
        "neuron_progress": float(neuron[half:].reshape(-1)[i]),
    }


def failure(runs_dir: Path, f: dict[str, Any]) -> dict[str, Any]:
    """The picked failure read 1 s, 0.5 s and 1 step before it ended, as S11 reads its failure:
    on its road, the start that gets least far (ties: the lowest index)."""
    m = s11()
    track = m.roads()[f["road_index"]]
    episodes = load_roads(runs_dir, f["run_id"], f["unit"])[track.name]
    f = {**f, "start_index": min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])}
    d, seen = m.failure_drive(runs_dir, f), episodes[f["start_index"]]
    network = RunStore.open(runs_dir / f["run_id"]).load_checkpoint(f["unit"])
    fps = m.FPS

    def moment(t: int) -> dict[str, Any]:
        obs = d["observation"][t]
        return {
            "step": t,
            "time_s": round(t / fps, 2),
            "progress_m": round(float(d["progress_m"][t]), 1),
            "rays_m": [round(float(o) * 50.0, 1) for o in obs[:5]],
            "speed_mps": round(float(d["v"][t]), 2),
            "heading_error_deg": round(float(obs[6]) * 180.0, 1),
            "action": [round(float(a), 3) for a in d["action"][t]],
            "expert_label": [round(float(a), 3) for a in d["label"][t]],
            "network_view": m.network_reading(network, obs),
        }

    n, backs = d["steps"], (("one_second_before", fps), ("half_second_before", fps // 2))
    return {
        **f,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "start_s0_m": round(float(d["episode"]["start_s0_m"]), 1),
        "start_lateral_m": d["episode"]["start_lateral_m"],
        "status": d["episode"]["status"],
        "steps": n,
        "progress_frac": d["episode"]["progress_frac"],
        "same_as_the_saved_drive": all(d["episode"][k] == seen[k] for k in m.KEPT),
        "end_s_m": round(float(d["episode"]["end_s_m"]), 1),
        "end": script("study_s7_followup").where_on_track(track, float(d["episode"]["end_s_m"])),
        "bend_at_end": m.bend_at(f["road_index"], float(d["episode"]["end_s_m"])),
        "mean_speed": round(float(np.mean(d["v"][1 : n + 1])), 2),
        "braking_share": round(float(np.mean(d["action"][:, 1] < 0.0)), 3),
        "expert_would_brake_share": round(float(np.mean(d["label"][:, 1] < 0.0)), 3),
        "moments": {name: moment(max(0, n - back)) for name, back in (*backs, ("last_step", 1))},
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def s11_summary(records: dict[int, dict[str, Any]], seeds: tuple[int, ...]) -> dict[str, Any]:
    """S11's per-arm numbers of both networks, median and IQR over ``seeds``."""
    rows = [records[s] for s in seeds]
    return {rule: s11().arm_summary(rows, rule) for rule in RULES}


def slim(row: dict[str, Any]) -> dict[str, Any]:
    """What the results file keeps of a new run: both networks' S11 numbers, without the exam's
    per-track table."""
    return {
        **{k: row[k] for k in ("arm", "seed", "run_id")},
        **{rule: {k: v for k, v in row[rule].items() if k != "Q_exam_tracks"} for rule in RULES},
    }


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Check the guards, score every seed, judge E1-E4, replay the failure, write the results."""
    found = find_runs(runs_dir)
    configs = guard_configs(runs_dir, found)  # G1
    dry = guard_dry(runs_dir)  # G2
    drives = guard_drives(runs_dir)  # G3
    rows = new_rows(runs_dir)
    records, tables = s11_tables(runs_dir, rows)  # G4 for S11's scores
    neuron = neuron_table(runs_dir)
    s12rows, neuron12 = s12_rows(runs_dir, rows)  # G4 for S12's scores, G5
    s11c = {g: s11_contrasts(tables, neuron, seeds) for g, seeds in GROUPS.items()}
    s12c = {g: s12_contrasts(s12rows, neuron12, seeds) for g, seeds in GROUPS.items()}
    check_s11_contrasts(s11c["s20_29"])  # G4: S11's verdicts again, exactly
    check_s12_contrasts(s12c["s20_29"])  # G4: S12's verdicts again, exactly
    counts = {g: {a: len(counted(s12rows[a], seeds)) for a in ARMS} for g, seeds in GROUPS.items()}
    band = script("study_s7").band
    f = pick_failure(
        {s: tables["dagger"]["normal"][s] for s in NEW_SEEDS},
        {s: records["dagger"][s] for s in NEW_SEEDS},
        neuron,
    )
    made = {
        "study": STUDY,
        "design": {
            "arms": list(ARMS),
            "seeds_new": list(NEW_SEEDS),
            "seeds_old": list(OLD_SEEDS),
            "budget_x": BUDGET,
            "twins": twin_ids(),
            "allowed_changes": sorted(ALLOWED),
            "rules": {"normal": "highest T, progress, earliest", "fast": "then the fastest lap"},
            "roads_sha256_prefix": s11().roads_digest()[:12],
            "conditions": len(s12().conditions()),
            "conditions_fingerprint_prefix": s12().conditions_digest()[:8],
            "places_that_count": len(s12_places(runs_dir)),
            "bootstrap": {"resamples": s11().RESAMPLES, "seed": s11().BOOTSTRAP_SEED},
        },
        "guards": {
            "G1_configs": configs,
            "G2_dry_check": dry,
            "G3_drives": drives,
            "G4_old_numbers_recomputed": True,
            "G5_unchanged_drives_are_exam_cards": True,
        },
        "predictions": predictions(s11c, s12c, counts),
        "s11": {
            "contrasts": s11c,
            "agreement": agreement(s11c),
            "arms": {
                g: {a: s11_summary(records[a], seeds) for a in ARMS} for g, seeds in GROUPS.items()
            },
        },
        "s12": {
            "contrasts": s12c,
            "agreement": agreement(s12c),
            "counted": counts,
            "arms": {
                g: {a: s12().arm_summary(counted(s12rows[a], seeds)) for a in ARMS}
                for g, seeds in GROUPS.items()
            },
            "easing_off_every_network": {
                g: {a: band([s12rows[a][s]["B"] for s in seeds]) for a in ARMS}
                for g, seeds in GROUPS.items()
            },
        },
        "per_run": {
            a: [
                {**slim(records[a][s]), "s12": {k: s12rows[a][s][k] for k in S12_SCORES}}
                for s in NEW_SEEDS
            ]
            for a in ARMS
        },  # fmt: skip
        "failure": failure(runs_dir, f),
    }
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    p = made["predictions"]

    def show(c: dict[str, Any] | None) -> str:
        if c is None:
            return "none"
        if "ci_seeds" in c:
            a, b = c["ci_seeds"], c["ci_seeds_and_roads"]
            return f"{c['estimate']:+.3f} [{a[0]:+.3f}, {a[1]:+.3f}] [{b[0]:+.3f}, {b[1]:+.3f}]"
        return f"{c['estimate']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]"

    for name in ("E1", "E2", "E3", "E4"):
        print(f"{name}: holds {p[name]['holds']} (on 30-39 alone {p[name]['holds_on_30_39']})")
    for g in GROUPS:
        print(f"  {g}: E1 {show(p['E1']['tight_minus_neuron'][g])}")
        print(f"  {g}: E2 {show(p['E2']['fast_minus_normal'][g])}")
        for a in E3_RIVALS:
            print(f"  {g}: E3 {a} {show(p['E3']['grip_imitation_minus'][a][g])}")
        print(f"  {g}: E4 {', '.join(f'{a} {c[g]}' for a, c in p['E4']['counted'].items())}")
    for part in ("s11", "s12"):
        a = made[part]["agreement"]
        print(f"{part}: 30-39 alone agrees with 20-29 alone in {a['same']} of {a['of']}")
    f = made["failure"]
    print(
        f"failure: dagger seed {f['seed']} unit {f['unit']} on {f['road']} start "
        f"{f['start_index']}: {f['status']} at {f['progress_frac']:.3f} "
        f"(neuron {f['neuron_progress']:.3f} on that road)"
    )


# ── the figure ──────────────────────────────────────────────────────────────────────────────


def draw_figures(made: dict[str, Any]) -> None:
    """S11e_narrow.png: each narrow comparison's estimate and intervals on seeds 20-29, 30-39 and
    all 20; the thick bar is the seeds' interval, the thin one S11's seeds-and-roads interval."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    look = script("study_s12_figures")
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": look.INK_2, "axes.labelcolor": look.INK})
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    p = made["predictions"]
    panels = [
        ("E1: DAgger − neuron, tight roads", p["E1"]["tight_minus_neuron"]),
        ("E2: GA fastest − normal, all roads", p["E2"]["fast_minus_normal"]),
        (
            "E3: imitation − random search, R(grip)",
            p["E3"]["grip_imitation_minus"]["random_search"],
        ),
        ("E3: imitation − ES, R(grip)", p["E3"]["grip_imitation_minus"]["es"]),
    ]
    names = {"s20_29": "seeds 20–29 (old)", "s30_39": "seeds 30–39 (new)", "all": "all 20"}
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.0), sharey=True)
    for ax, (title, by) in zip(axes, panels, strict=True):
        ax.axvline(0.0, color=look.INK_2, linewidth=0.8, linestyle="--")
        for y, g in enumerate(reversed(GROUPS)):
            c = by[g]
            if c is None:
                continue
            colour = look.INK if g == "all" else look.INK_2
            lo, hi = c["ci_seeds"] if "ci_seeds" in c else c["ci"]
            ax.plot([lo, hi], [y, y], color=colour, linewidth=3.0, solid_capstyle="butt")
            if "ci_seeds_and_roads" in c:
                lo, hi = c["ci_seeds_and_roads"]
                ax.plot([lo, hi], [y - 0.18, y - 0.18], color=colour, linewidth=1.0)
            ax.scatter([c["estimate"]], [y], s=22, color=colour, zorder=3)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", color=look.GRID, linewidth=0.6)
    axes[0].set_yticks(range(len(GROUPS)))
    axes[0].set_yticklabels([names[g] for g in reversed(GROUPS)])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "S11e_narrow.png", dpi=150)
    plt.close(fig)
    print("figure S11e_narrow.png", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--dry-check", action="store_true", help="the twins again, 2 units each")
    parser.add_argument("--train", action="store_true", help="make the missing runs")
    parser.add_argument("--only-train", action="store_true", help="stop after training")
    parser.add_argument("--drive", action="store_true", help="make the missing drives")
    parser.add_argument("--drive-again", action="store_true", help="make every drive again")
    parser.add_argument("--only-drive", action="store_true", help="stop after driving")
    parser.add_argument("--figures", action="store_true", help="draw the figure (matplotlib)")
    parser.add_argument("--only-figures", action="store_true", help="redraw it from the JSON")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.only_figures:
        draw_figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    if args.dry_check:
        dry_check(runs_dir, args.workers)
    if args.train:
        train(runs_dir, args.workers)
    if args.only_train:
        return
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.only_drive:
        return
    made = analyse(runs_dir)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
