"""Study S10b: hybrids, continued (limitations Phase 11). One part per task: part 1 is L11.1,
part 2 is L11.2.

Run from the repository root:

    uv run python scripts/study_s10b.py --dry-check                     # lambda 0 against S10
    uv run python scripts/study_s10b.py --pilot --workers 11            # choose lambda (~30 min)
    uv run python scripts/study_s10b.py --train --workers 11            # the 20 runs (~1.6 h)
    uv run python scripts/study_s10b.py --validate --drive --workers 11 # their drives, analyse
    uv run python scripts/study_s10b.py                                 # only analyse

    uv run python scripts/study_s10b.py --part part2 --dry-check        # warm-up against S10
    uv run python scripts/study_s10b.py --part part2 --explain          # part A (~15 min)
    uv run python scripts/study_s10b.py --part part2 --train            # the 40 runs (~1.5 h)
    uv run python scripts/study_s10b.py --part part2 --validate --drive # their drives, analyse

Design and predictions: limitation L11.1's Brief and docs/studies/S10b.md, written before any run.

**Part 1: keeping generality while getting fast.** Two remedies for S10's imitation -> PPO, whose
fastest checkpoint drove unseen roads worse than the network it was handed:

* ``keep_frames``: each S10 ``imitation_ppo`` run's own stored config (its *twin*) with only
  ``ppo.keep_frames`` added (ADR-140): the expert's frames imitation learned from stay in PPO's
  actor loss with weight lambda, chosen by a pilot on seeds 40-42 (rule in S10b.md);
* ``ten_roads``: S13's ten-road imitation run of seed k handed to PPO on the ten training roads
  (S13's ten-road PPO config of seed k with seed k + 200, a ``pretrained`` section and the budget
  10 M minus what imitation read).

Seeds k = 20-29. Experience X = car-steps + demonstration frames over both stages, a distinct frame
counted once (the kept frames are the ones imitation read). Three picks per run: S10's fastest-lap
rule (on the ten roads: the training deal with its total time to the finish), the validation rule
and the last checkpoint within 10 M. Q on the 40 test roads and the 23 circuits, as S11b and S13.

**Part 2: why PPO loses an evolved driver, and a gentler second stage** (L11.2's Brief). Part A,
nothing trained: S10's 20 PPO-hybrid hand-overs (imitation -> PPO and GA -> PPO, seeds 20-29)
driven on the training loop's 10 exam starts with practice noise sigma 0.5, 0.2 and 0.1 (5
repeats, S9's noise streams of the twin's seed at unit 0), and moved by 0.5 r, r and 2 r in 20
random directions, r being the median relative change of PPO's first 10 updates in S10's runs.
Part B: for both hybrids, ``low_noise`` (sigma_0 0.1) and ``warm_critic`` (``ppo.critic_warmup``
5, ADR-141), each the twin's stored config with only that changed; 40 runs. S10's measures (lost
every start first, PPO's own steps to a 30 s lap, the fast lap), V at the validation pick for
the tuning (S9c's rule), Q at both picks *(descriptive)*.

Numbers go to docs/studies/S10b_results.json under the part's key.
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
from contextlib import closing  # noqa: E402
from dataclasses import replace  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.nn.network import Network  # noqa: E402
from neurodrive.core.rng import child_rng, make_rng  # noqa: E402
from neurodrive.env.policies import MLPPolicy  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.compare import RunSeries, run_series, select_checkpoint  # noqa: E402
from neurodrive.experiment.config import parse_config, resolved  # noqa: E402
from neurodrive.experiment.db import DB_NAME, connect, run_folders, runs_of_study  # noqa: E402
from neurodrive.experiment.exam import (  # noqa: E402
    DEFAULT_TRACKS_DIR,
    EXAM_V1,
    TRAINING_TRACK,
    exam_track,
)
from neurodrive.experiment.noisy_exam import NoisyDriver, noise_rng  # noqa: E402
from neurodrive.experiment.reproduce import first_difference  # noqa: E402
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    pin_pretrained,
    resume,
)
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.experiment.teachers import checkpoint_sha256, network_teacher  # noqa: E402
from neurodrive.learn.supervised.demos import DEFAULT_DATASETS_DIR, DemoDataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S10b_results.json"
S10_RESULTS = ROOT / "docs" / "studies" / "S10_results.json"
S11B_RESULTS = ROOT / "docs" / "studies" / "S11b_results.json"
S13_RESULTS = ROOT / "docs" / "studies" / "S13_results.json"
CACHE = ".s10b_drives"  # under the runs folder
KINDS = ("test", "circuits")

STUDY = "S10b"
PARTS = ("part1", "part2")
SEEDS = tuple(range(20, 30))  # S10's
PILOT_SEEDS = (40, 41, 42)
PILOT_LAMBDAS = (0.0, 0.1, 1.0, 10.0)
PILOT_STEPS = 3_000_000
PILOT_EPOCHS = 30  # imitation's first lap comes within them (checked)
LAP_MARGIN_S = 0.5  # the pilot's eligibility, and F2
BATCH = 256  # kept frames per minibatch step: imitation's batch size
BUDGET = 10_000_000  # X, both stages, as S10
SECOND_OFFSET = 200  # a second stage's seed is k + 200, as S10's imitation_ppo
NO_LAP_S = 92.0  # S10's L when no drive finished
NEVER_LOG = math.log10(10 * BUDGET)  # log10 X of a run that never laps: 8.0
ARMS = ("keep_frames", "ten_roads")
PICKS = ("fast", "valid", "last")
# What a new config may change from its twin's (dotted keys); anything else is refused.
ALLOWED = {
    "keep_frames": frozenset({"tag", "ppo.keep_frames"}),
    "ten_roads": frozenset({"tag", "seed", "pretrained", "budget.env_steps"}),
}


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s7() -> ModuleType:
    return script("study_s7")


def s10() -> ModuleType:
    return script("study_s10")


def s11() -> ModuleType:
    return script("study_s11")


def s11b() -> ModuleType:
    return script("study_s11b")


def s13() -> ModuleType:
    return script("study_s13")


# ── names and configs ───────────────────────────────────────────────────────────────────────


def tag_of(arm: str, seed: int) -> str:
    return f"s10b-{arm}-s{seed}"


def lam_label(coef: float) -> str:
    """lambda in a tag: 0.1 -> 0p1, 1.0 -> 1, 10.0 -> 10."""
    return f"{coef:g}".replace(".", "p")


def pilot_arm(coef: float) -> str:
    return f"pilot_l{lam_label(coef)}"


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S10b run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def done(found: dict[str, list[tuple[str, Path]]], tag: str) -> Path | None:
    """The completed run of ``tag``; SystemExit when there are several."""
    runs = [p for s, p in found.get(tag, []) if s == "completed"]
    if len(runs) > 1:
        raise SystemExit(f"{tag}: {len(runs)} completed runs; keep one")
    return runs[0] if runs else None


def keep_frames_section(coef: float) -> dict[str, Any]:
    return {"dataset": s10().DATASET, "sha256": None, "coef": coef, "batch_size": BATCH}


def keep_frames_config(twin: dict[str, Any], seed: int, coef: float) -> dict[str, Any]:
    """The twin's stored config with only the kept frames added (and the tag)."""
    data = copy.deepcopy(twin)
    data["tag"] = tag_of("keep_frames", seed)
    data["ppo"]["keep_frames"] = keep_frames_section(coef)
    return data


def ten_roads_config(ppo: dict[str, Any], seed: int, first: str, spent: int) -> dict[str, Any]:
    """S13's ten-road PPO config of seed k with seed k + 200, the tag, the pretrained imitation
    run (its checkpoint chosen by the training-deal rule) and the budget it left."""
    data = copy.deepcopy(ppo)
    if data.get("seed") != seed or data.get("method") != "ppo":
        raise ValueError(f"S13's ppo run of seed {seed} has config seed {data.get('seed')}")
    data["seed"] = seed + SECOND_OFFSET
    data["tag"] = tag_of("ten_roads", seed)
    data["pretrained"] = {"run": first, "unit": None, "sha256": None}
    data["budget"]["env_steps"] = BUDGET - spent
    return data


def check_config(arm: str, twin: dict[str, Any], mine: dict[str, Any]) -> None:
    """Refuse a config that changes more than its arm may (S13's comparison of dotted keys)."""
    extra = s13().changed_keys(twin, mine) - ALLOWED[arm]
    if extra:
        raise ValueError(f"the {arm} config changes more than it may: {sorted(extra)}")


def pilot_imitation_config(seed: int) -> dict[str, Any]:
    """S10's imitation config with seed k and 30 epochs."""
    data = resolved(s10().study_config("imitation", seed))
    data["tag"] = tag_of("pilot_imitation", seed)
    data["training"]["epochs"] = PILOT_EPOCHS
    return data


def pilot_ppo_config(seed: int, first: str, spent: int, coef: float) -> dict[str, Any]:
    """S10's imitation_ppo config of seed k from the pilot's imitation run, 3 M car-steps, with
    the kept frames at ``coef``."""
    data = resolved(s10().study_config("imitation_ppo", seed, first, spent))
    data["tag"] = tag_of(pilot_arm(coef), seed)
    data["budget"]["env_steps"] = PILOT_STEPS
    data["ppo"]["keep_frames"] = keep_frames_section(coef)
    return data


def spent_of(first: Path) -> int:
    """X a first stage had used when it handed its network over (S10's ``cost_of``)."""
    return s10().cost_of(network_teacher(first).source)


# ── training ────────────────────────────────────────────────────────────────────────────────


def _train_job(job: tuple[str, str, str, dict[str, Any]]) -> str:
    """Train one config, or finish its killed run exactly where it stopped (``nd resume``)."""
    tag, sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(tag, []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        learner = learner_from_config(store.read_config(), runs_dir=runs_dir, run=store.path)
        resume(learner, store)
    else:
        store = s13().train_from(data, runs_dir, {"sweep": sweep_id, "study": STUDY})
    metrics = store.read_metrics()
    last = metrics[-1]
    return (
        f"{tag}: {store.path.name}, {len(metrics)} units, E {last['env_steps_total']:,}, "
        f"{last['wall_clock_s'] / 60:.1f} min training"
    )


def run_jobs(jobs: list[tuple[str, str, str, dict[str, Any]]], workers: int) -> None:
    """Train ``jobs`` side by side; each depends only on its config, so the order changes no
    number. A failed run is printed and the others go on."""
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs, {workers} workers", flush=True)
    if not jobs:
        return
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): job[0] for job in jobs}
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} runs failed; run the same command again to finish them")


def twins(runs_dir: Path) -> tuple[dict[int, Path], dict[int, Path]]:
    """S10's imitation_ppo runs (the twins) and imitation runs (their first stages), by seed."""
    arms = s10().find_runs(runs_dir)["arms"]
    return arms["imitation_ppo"], arms["imitation"]


def stamp() -> str:
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}"


# ── the pilot ───────────────────────────────────────────────────────────────────────────────


def check_handover(path: Path) -> int:
    """The unit a pilot imitation run hands over; it must finish all 10 training starts with full
    progress (T = G = 1), so 30 epochs choose what 300 would."""
    source = network_teacher(path).source
    point = next(p for p in s10().read_points(RunStore.open(path)) if p["unit"] == source["unit"])
    if point["T"] < 1.0 or point["G"] < 1.0:
        raise SystemExit(f"{path.name}: no first lap within {PILOT_EPOCHS} epochs")
    return int(source["unit"])


def pilot(runs_dir: Path, workers: int) -> None:
    """Train the pilot's imitation runs, then its 12 PPO runs, then validate their fast picks."""
    when = stamp()
    found = study_runs(runs_dir)
    jobs = [
        (
            tag_of("pilot_imitation", k),
            f"{when}-s10b-pilot",
            str(runs_dir),
            pilot_imitation_config(k),
        )
        for k in PILOT_SEEDS
        if done(found, tag_of("pilot_imitation", k)) is None
    ]
    run_jobs(jobs, workers)
    found = study_runs(runs_dir)
    jobs = []
    for k in PILOT_SEEDS:
        first = done(found, tag_of("pilot_imitation", k))
        assert first is not None
        check_handover(first)
        for coef in PILOT_LAMBDAS:
            if done(found, tag_of(pilot_arm(coef), k)) is None:
                data = pilot_ppo_config(k, first.name, spent_of(first), coef)
                jobs.append((data["tag"], f"{when}-s10b-pilot", str(runs_dir), data))
    run_jobs(jobs, workers)
    found = study_runs(runs_dir)
    picks = []
    for k in PILOT_SEEDS:
        for coef in PILOT_LAMBDAS:
            path = done(found, tag_of(pilot_arm(coef), k))
            assert path is not None
            first = RunStore.open(path).read_meta()["pretrained"]["run"]
            points = read_points(RunStore.open(path), spent_of(runs_dir / first))
            picks.append((str(path), s10().pick(points, "lap")["unit"]))
    s11b()._run(picks, _validate_one, workers, "pilot fast picks on 8 validation roads")
    print(json.dumps(pilot_result(runs_dir), indent=1))


def _validate_one(job: tuple[str, int]) -> str:
    """S11b's validation of one checkpoint, as a function of this script so a worker can find it."""
    return s11b()._validate_job(job)


def _validate_ten(job: tuple[str, int]) -> str:
    """S13's validation (validation and training roads), as a function of this script."""
    return s13()._validate_job(job)


def pilot_result(runs_dir: Path) -> dict[str, Any]:
    """Each pilot run's fast pick (lap L, validation V), each lambda's medians and the rule's
    choice (S10b.md: eligible if its median L is at most 0.5 s above lambda 0's; the highest
    median V; ties to the smaller lambda; none eligible: 0.1)."""
    found = study_runs(runs_dir)
    roads = val.validation_roads()
    rows: dict[str, Any] = {}
    for coef in PILOT_LAMBDAS:
        per = []
        for k in PILOT_SEEDS:
            path = done(found, tag_of(pilot_arm(coef), k))
            if path is None:
                raise SystemExit(f"the pilot is not complete: {tag_of(pilot_arm(coef), k)}")
            store = RunStore.open(path)
            first = runs_dir / store.read_meta()["pretrained"]["run"]
            fast = s10()._lap(s10().pick(read_points(store, spent_of(first)), "lap"))
            record = store.load_selection("validation", fast["unit"])
            if not val.is_current(record, roads):
                raise SystemExit(f"{path.name} unit {fast['unit']} lacks validation; --pilot again")
            v = float(record["summary"]["score"])  # type: ignore[index]
            per.append(
                {"seed": k, "run_id": path.name, "unit": fast["unit"], "L": fast["L"], "V": v}
            )
        rows[lam_label(coef)] = {
            "coef": coef,
            "runs": per,
            "median_L": float(np.median([r["L"] for r in per])),
            "median_V": float(np.median([r["V"] for r in per])),
        }
    bar = rows[lam_label(0.0)]["median_L"] + LAP_MARGIN_S
    eligible = [c for c in PILOT_LAMBDAS[1:] if rows[lam_label(c)]["median_L"] <= bar]
    # max() keeps the first of equal keys and the lambdas rise: a tie goes to the smaller one
    chosen = max(eligible, key=lambda c: rows[lam_label(c)]["median_V"]) if eligible else 0.1
    return {"lambdas": rows, "lap_bar_s": bar, "eligible": eligible, "chosen": chosen}


# ── the main runs ───────────────────────────────────────────────────────────────────────────


def main_configs(runs_dir: Path, coef: float) -> list[tuple[str, dict[str, Any]]]:
    """(arm, config) of every new run, checked against its twin; ``keep_frames`` first."""
    imitation_ppo, _ = twins(runs_dir)
    multi = s13().find_runs(runs_dir)
    out = []
    for k in SEEDS:
        twin = RunStore.open(imitation_ppo[k]).read_config()
        data = keep_frames_config(twin, k, coef)
        check_config("keep_frames", twin, data)
        out.append(("keep_frames", data))
    for k in SEEDS:
        ppo = RunStore.open(multi["ppo"][k]).read_config()
        first = multi["imitation"][k]
        data = ten_roads_config(ppo, k, first.name, spent_of(first))
        check_config("ten_roads", ppo, data)
        out.append(("ten_roads", data))
    return out


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs (and finish killed ones) at the pilot's lambda."""
    coef = pilot_result(runs_dir)["chosen"]
    found, when = study_runs(runs_dir), stamp()
    jobs = [
        (data["tag"], f"{when}-s10b-{arm}", str(runs_dir), data)
        for arm, data in main_configs(runs_dir, coef)
        if done(found, data["tag"]) is None
    ]
    print(f"{datetime.now():%H:%M:%S} lambda {coef}", flush=True)
    run_jobs(jobs, workers)


def find_main(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """The 20 new runs {arm: {seed: path}}; SystemExit when one is missing or unfinished."""
    found = study_runs(runs_dir)
    out: dict[str, dict[int, Path]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for k in SEEDS:
            path = done(found, tag_of(arm, k))
            if path is None:
                raise SystemExit(f"missing or unfinished: {tag_of(arm, k)}; run --train")
            out[arm][k] = path
    return out


# ── the dry check ───────────────────────────────────────────────────────────────────────────


def dry_check(runs_dir: Path, updates: int = 3) -> dict[str, Any]:
    """Before any run: ``keep_frames`` with lambda 0 for seed 20 against its twin, ``updates``
    updates, every key the twin's metrics lines have; its checkpoint 0 is the twin's; the
    ``ten_roads`` config of seed 20 pins S13's stored training-deal pick."""
    k = SEEDS[0]
    imitation_ppo, _ = twins(runs_dir)
    store = RunStore.open(imitation_ppo[k])
    twin = store.read_config()
    data = keep_frames_config(twin, k, 0.0)
    check_config("keep_frames", twin, data)
    learner = learner_from_config(resolved(parse_config(data)), runs_dir=runs_dir)
    same_start = learner.current_networks()[0].equals(store.load_checkpoint(0))
    if not same_start:
        raise SystemExit("keep_frames does not start from its twin's network")
    for line in store.read_metrics()[:updates]:
        got = learner.train_unit().metrics
        got.pop("keep_frames_loss")
        shared = {key: line[key] for key in got if key in line}
        found = first_difference(shared, got)
        if found is not None or set(got) - set(line):
            raise SystemExit(f"update {line['unit']} differs from the twin: {found}")
        print(f"update {line['unit']}: equal to the twin ({len(shared)} numbers)", flush=True)
    multi = s13().find_runs(runs_dir)
    ppo = RunStore.open(multi["ppo"][k]).read_config()
    first = multi["imitation"][k]
    ten = ten_roads_config(ppo, k, first.name, spent_of(first))
    check_config("ten_roads", ppo, ten)
    pinned, _ = pin_pretrained(parse_config(ten), runs_dir)
    stored = s13_stored("imitation", k)["train"]["unit"]
    assert pinned.pretrained is not None
    if pinned.pretrained.unit != stored:
        raise SystemExit(f"ten_roads pins unit {pinned.pretrained.unit}, S13's pick is {stored}")
    out = {"updates_equal": updates, "same_start": True, "ten_roads_unit": stored}
    print(f"dry check passed: {out}", flush=True)
    return out


# ── reading a run ───────────────────────────────────────────────────────────────────────────


def shared_frames(store: RunStore) -> int:
    """The frames in a run's own budget that its first stage had already read (counted once in
    X): a ``keep_frames`` dataset that is the first stage's own; 0 otherwise."""
    keep = (store.read_config().get("ppo") or {}).get("keep_frames")
    source = store.read_meta().get("pretrained")
    if keep is None or source is None:
        return 0
    first = RunStore.open(store.path.parent / source["run"]).read_config()
    if (first.get("data") or {}).get("dataset") != keep["dataset"]:
        return 0
    return DemoDataset.load(DEFAULT_DATASETS_DIR / keep["dataset"]).n_frames


def roads_time(store: RunStore, unit: int) -> float:
    """The total time of the 10 training-deal drives to their finish; a drive that does not
    finish counts its road's time limit. Example: 61.2 s and 58.0 s finished, 8 drives that
    did not on 121 s roads: 61.2 + 58.0 + 8 x 121 = 1087.2 s."""
    record = store.load_selection("training_roads", unit)
    assert record is not None
    return float(
        sum(
            e["time_s"] if e["completed"] else part["time_limit_s"]
            for part in record["tracks"]
            for e in part["episodes"]
        )
    )


def read_points(store: RunStore, spent: int, roads: bool = False) -> list[dict[str, Any]]:
    """S10's checkpoints of a run (``study_s10.read_points``) with X counting a distinct frame
    once over both stages; ``roads``: also T, G and the total time on its training roads."""
    shared = shared_frames(store)
    series = run_series(store)
    if series is None:
        raise SystemExit(f"{store.path.name} has no exam card")
    points: list[dict[str, Any]] = []
    read = 0
    for c in series.checkpoints:
        x = spent + c.budget["env_steps"] + max(0, c.budget["demo_frames"] - shared)
        if x > BUDGET:
            break
        read += c.training_steps
        point = {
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
        if roads:
            if c.roads_training is None:
                raise SystemExit(f"{store.path.name} unit {c.unit} lacks its road drives")
            t, g = c.roads_training
            point |= {"T_roads": t, "G_roads": g, "time_roads": roads_time(store, c.unit)}
        points.append(point)
    return points


def fast_pick(points: list[dict[str, Any]], roads: bool) -> dict[str, Any]:
    """S10's fastest-lap rule; on the ten roads T, G and the total time of the training deal."""
    if not roads:
        return s10().pick(points, "lap")
    return max(points, key=lambda p: (p["T_roads"], p["G_roads"], -p["time_roads"]))


def within(store: RunStore, points: list[dict[str, Any]]) -> RunSeries:
    """The run's series cut to the checkpoints read (those within 10 M)."""
    series = run_series(store)
    assert series is not None
    kept = series.checkpoints[: len(points)]
    if [c.unit for c in kept] != [p["unit"] for p in points]:
        raise SystemExit(f"{store.path.name}: the exam cards and the points differ")
    return replace(series, checkpoints=kept)


def read_run(path: Path, roads: bool = False) -> dict[str, Any]:
    """One second-stage run: its three picks with their exam numbers and V, what it was handed,
    its first ten-road lap (``roads``) and its training time."""
    store = RunStore.open(path)
    source = store.read_meta()["pretrained"]
    first = path.parent / source["run"]
    spent = spent_of(first)
    points = read_points(store, spent, roads)
    try:
        valid = select_checkpoint(within(store, points), "validation")
    except ValueError:
        raise SystemExit(f"{path.name} lacks validation drives; run --validate first") from None
    v_of = {c.unit: c.validation for c in within(store, points).checkpoints}
    by_unit = {p["unit"]: p for p in points}
    chosen = {
        "fast": fast_pick(points, roads)["unit"],
        "valid": valid.unit,
        "last": points[-1]["unit"],
    }
    picks = {name: {**s10()._lap(by_unit[u]), "V": v_of[u]} for name, u in chosen.items()}
    x_lap = next((p["X"] for p in points if p["T_roads"] >= 1.0), math.inf) if roads else math.inf
    return {
        "run_id": path.name,
        "own_seed": store.read_config()["seed"],
        "handed": {"run_id": source["run"], "unit": int(source["unit"])},
        "spent_before": spent,
        "checkpoints": len(points),
        "picks": picks,
        "x_lap": x_lap,
        "training_min": points[-1]["wall_s"] / 60,
    }


# ── validation and test drives ──────────────────────────────────────────────────────────────


def validate(runs_dir: Path, workers: int) -> None:
    """Every checkpoint within 10 M of the 20 new runs on the 8 validation roads, and the
    ten-road runs' also on their 10 training roads, skipping what is done."""
    roads = val.validation_roads()
    one, ten = [], []
    for arm, by in find_main(runs_dir).items():
        for path in by.values():
            store = RunStore.open(path)
            spent = spent_of(path.parent / store.read_meta()["pretrained"]["run"])
            for p in read_points(store, spent):
                current = val.is_current(store.load_selection("validation", p["unit"]), roads)
                if arm == "keep_frames" and not current:
                    one.append((str(path), p["unit"]))
                elif arm == "ten_roads":
                    mine = val.run_training_roads(store.read_config(), store.read_meta())
                    assert mine is not None
                    deal = store.load_selection("training_roads", p["unit"])
                    if not (current and val.is_current(deal, mine)):
                        ten.append((str(path), p["unit"]))
    s11b()._run(one, _validate_one, workers, "checkpoints on 8 validation roads")
    s11b()._run(ten, _validate_ten, workers, "checkpoints on validation and training roads")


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


def own_drives(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any] | None:
    path = drive_file(runs_dir, kind, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == s11b().road_set(kind).sha256 else None


def stored_drives(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any] | None:
    """A network's drives of one kind: S11b's or S13's (only read), else this study's own."""
    for load in (s11b().load_drives, s13().load_drives, own_drives):
        found = load(runs_dir, kind, run_id, unit)
        if found is not None:
            return found
    return None


def networks(runs_dir: Path) -> list[tuple[str, int]]:
    """(run, unit) of every network part 1 scores: each new run's and each twin's three picks,
    each handed-over network, and S13's ten-road PPO at its validation pick."""
    imitation_ppo, _ = twins(runs_dir)
    multi = s13().find_runs(runs_dir)
    out: list[tuple[str, int]] = []
    for arm, by in find_main(runs_dir).items():
        for k, path in by.items():
            r = read_run(path, roads=arm == "ten_roads")
            out += [(path.name, r["picks"][p]["unit"]) for p in PICKS]
            out.append((r["handed"]["run_id"], r["handed"]["unit"]))
            if arm == "keep_frames":
                t = read_run(imitation_ppo[k])
                out += [(imitation_ppo[k].name, t["picks"][p]["unit"]) for p in PICKS]
            else:
                out.append((multi["ppo"][k].name, s13_stored("ppo", k)["valid"]["unit"]))
    return list(dict.fromkeys(out))


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all of this study's own), the circuits first."""
    jobs = [
        (str(runs_dir), kind, run_id, unit)
        for kind in sorted(KINDS, key=lambda k: k != "circuits")
        for run_id, unit in networks(runs_dir)
        if (again and own_drives(runs_dir, kind, run_id, unit) is not None)
        or stored_drives(runs_dir, kind, run_id, unit) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "networks to drive (test roads, circuits)")


# ── the scores ──────────────────────────────────────────────────────────────────────────────


def score(runs_dir: Path, run_id: str, unit: int) -> tuple[dict[str, float], np.ndarray]:
    """Q (all, gentle, tight), M and C of one network, and its test table (20, 2)."""
    found = {k: stored_drives(runs_dir, k, run_id, unit) for k in KINDS}
    for kind, drives in found.items():
        if drives is None:
            raise SystemExit(f"no {kind} drives for {run_id} unit {unit}; run --drive first")
    return s13().test_scores(found["test"], found["circuits"])


@cache
def _stored(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def s13_stored(arm: str, seed: int) -> dict[str, Any]:
    """S13's stored row of a ten-road run (its ``multi`` side)."""
    rows = _stored(S13_RESULTS)["per_run"]
    return next(r["multi"] for r in rows if r["arm"] == arm and r["seed"] == seed)


def s11b_stored(arm: str, seed: int) -> dict[str, Any]:
    rows = _stored(S11B_RESULTS)["per_run"]
    return next(r for r in rows if r["arm"] == arm and r["seed"] == seed)


def s10_points(arm: str, seed: int) -> list[dict[str, Any]]:
    rows = _stored(S10_RESULTS)["per_seed"][arm]
    return next(r["points"] for r in rows if r["seed"] == seed)


def scored_run(runs_dir: Path, r: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """A run's row with every pick's scores and its handed-over network's, and their tables."""
    tables: dict[str, np.ndarray] = {}
    for name in PICKS:
        s, tables[name] = score(runs_dir, r["run_id"], r["picks"][name]["unit"])
        r["picks"][name] |= s
    s, tables["handed"] = score(runs_dir, r["handed"]["run_id"], r["handed"]["unit"])
    r["handed"] |= s
    for name in PICKS:
        r["picks"][name]["dQ"] = r["picks"][name]["Q_test"] - r["handed"]["Q_test"]
    return r, tables


def contrast_q(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Paired Q difference a - b per band (S11's two intervals; ``sign`` +1, -1 or 0)."""
    q = s11().quality
    return {band: s11().contrast(q(a) - q(b), w) for band, w in s11().BANDS.items()}


def paired_of(a: list[dict[str, Any]], b: list[dict[str, Any]], key: str) -> dict[str, Any]:
    return s7().paired([x[key] for x in a], [y[key] for y in b], s11().BOOTSTRAP_SEED)


def log_x(x: float) -> float:
    return NEVER_LOG if math.isinf(x) else math.log10(x)


def finite(x: float) -> float | None:
    return None if math.isinf(x) else x


def guards(
    runs_dir: Path, rows: dict[str, list[dict[str, Any]]], twins_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Before any number is trusted (S10b.md's built-in checks, except the dry check, which is
    its own command and recorded with the results)."""
    imitation_ppo, _ = twins(runs_dir)
    multi = s13().find_runs(runs_dir)
    for k, kf, tw in zip(SEEDS, rows["keep_frames"], twins_rows, strict=True):
        path, twin_path = runs_dir / kf["run_id"], imitation_ppo[k]
        twin_cfg = RunStore.open(twin_path).read_config()
        check_config("keep_frames", twin_cfg, RunStore.open(path).read_config())
        if checkpoint_sha256(path, 0) != checkpoint_sha256(twin_path, 0):
            raise SystemExit(f"keep_frames seed {k} does not start from its twin's network")
        stored = s11b_stored("imitation_ppo", k)
        if read_points(RunStore.open(twin_path), tw["spent_before"]) != s10_points(
            "imitation_ppo", k
        ):
            raise SystemExit(f"seed {k}: the twin's checkpoints differ from S10's")
        if (tw["picks"]["fast"]["unit"], tw["picks"]["valid"]["unit"]) != (
            stored["train"]["unit"],
            stored["valid"]["unit"],
        ):
            raise SystemExit(f"seed {k}: the twin's picks differ from S11b's")
        if (tw["picks"]["fast"]["Q_test"], tw["picks"]["valid"]["Q_test"]) != (
            stored["train"]["Q_test"],
            stored["valid"]["Q_test"],
        ):
            raise SystemExit(f"seed {k}: the twin's test scores differ from S11b's")
    for k, tr in zip(SEEDS, rows["ten_roads"], strict=True):
        ppo_cfg = RunStore.open(multi["ppo"][k]).read_config()
        check_config("ten_roads", ppo_cfg, RunStore.open(runs_dir / tr["run_id"]).read_config())
        if tr["handed"] != {
            **tr["handed"],
            "run_id": multi["imitation"][k].name,
            "unit": s13_stored("imitation", k)["train"]["unit"],
        }:
            raise SystemExit(f"ten_roads seed {k} did not start from S13's training-deal pick")
    n = len(SEEDS)
    return {
        "keep_frames_configs_only_the_frames": n,
        "keep_frames_start_equal": n,
        "twins_equal_s10_and_s11b": n,
        "ten_roads_configs_only_allowed": n,
        "ten_roads_start_is_s13s_pick": n,
    }


def judge(stats: dict[str, Any]) -> dict[str, Any]:
    """F1-F4 by the rules of S10b.md."""
    f1 = stats["keep_frames"]["vs_twin"]["fast"]["Q"]["all"]
    f2 = stats["keep_frames"]["vs_twin"]["fast"]["L"]
    f3 = stats["ten_roads"]["dQ"]["fast"]["all"]
    f4 = stats["ten_roads"]["log10_x_lap_vs_s13_ppo"]
    return {
        "F1": {"holds": f1["sign"] > 0, **f1},
        "F2": {"holds": f2["ci"][1] < LAP_MARGIN_S, **f2},
        "F3": {"holds": f3["sign"] >= 0, **f3},
        "F4": {"holds": f4["ci"][1] < 0.0, **f4},
    }


def arm_stats(rows: list[dict[str, Any]], tables: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    """One arm: ΔQ per pick and band against the handed-over network, ΔC, the picks' medians."""
    band = s11().band
    stack = {k: np.stack([t[k] for t in tables]) for k in (*PICKS, "handed")}
    return {
        "dQ": {p: contrast_q(stack[p], stack["handed"]) for p in PICKS},
        "dC": {
            p: s7().paired(
                [r["picks"][p]["Q_circuits"] for r in rows],
                [r["handed"]["Q_circuits"] for r in rows],
                s11().BOOTSTRAP_SEED,
            )
            for p in PICKS
        },
        "picks": {
            p: {
                key: band([r["picks"][p][key] for r in rows])
                for key in ("unit", "X", "T", "L", "P", "V", "Q_test", "Q_circuits", "dQ")
            }
            for p in PICKS
        },
        "handed": {key: band([r["handed"][key] for r in rows]) for key in ("Q_test", "Q_circuits")},
        "training_min": band([r["training_min"] for r in rows]),
    }


def pick_failure(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The new run whose fast pick has the lowest ΔQ (ties: the lowest seed, keep_frames first)."""
    order = {a: i for i, a in enumerate(ARMS)}
    candidates = [(arm, k, r) for arm in ARMS for k, r in zip(SEEDS, rows[arm], strict=True)]
    arm, k, r = min(candidates, key=lambda c: (c[2]["picks"]["fast"]["dQ"], c[1], order[c[0]]))
    return {"arm": arm, "seed": k, "run": r}


def failure(runs_dir: Path, rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """S10b.md's failure: the road and start where the fast pick lost most against its
    handed-over network, both replayed."""
    f = pick_failure(rows)
    r = f["run"]
    unit, handed = r["picks"]["fast"]["unit"], r["handed"]
    mine = stored_drives(runs_dir, "test", r["run_id"], unit)
    theirs = stored_drives(runs_dir, "test", handed["run_id"], handed["unit"])
    assert mine is not None and theirs is not None
    roads = s11b().test_roads()
    lost = [s11()._mean_progress(theirs[n]) - s11()._mean_progress(mine[n]) for n in roads.names]
    road = int(np.argmax(lost))  # argmax keeps the first of equals
    name = roads.names[road]
    per_start = [
        a["progress_frac"] - b["progress_frac"]
        for a, b in zip(theirs[name], mine[name], strict=True)
    ]
    start = int(np.argmax(per_start))
    track = roads.tracks[road]
    return {
        "arm": f["arm"],
        "seed": f["seed"],
        "run_id": r["run_id"],
        "unit": unit,
        "dQ": r["picks"]["fast"]["dQ"],
        "road": name,
        "road_lost": lost[road],
        "start_index": start,
        "start_lost": per_start[start],
        "fast_replay": s11b().replay(runs_dir / r["run_id"], unit, track, start),
        "handed_replay": s11b().replay(runs_dir / handed["run_id"], handed["unit"], track, start),
    }


PART1_TAGS = ("s10b-keep_frames-", "s10b-ten_roads-", "s10b-pilot_")
PART2_TAGS = ("s10b-imitation_ppo-", "s10b-ga_ppo-")


def in_part(run_id: str, tags: tuple[str, ...]) -> bool:
    """Whether a run belongs to a part: its id ends in ``<method>-<tag>``."""
    return any(f"-{t}" in run_id for t in tags)


def database_check(runs_dir: Path, tags: tuple[str, ...] = PART1_TAGS) -> dict[str, Any]:
    """Does the SQLite mirror list exactly the S10b run folders of one part (``tags``: its tag
    prefixes, so that a later part's runs change none of an earlier part's numbers)?"""
    ids = sorted(
        p.name for runs in study_runs(runs_dir).values() for _, p in runs if in_part(p.name, tags)
    )
    with closing(connect(runs_dir / DB_NAME)) as db:
        listed = sorted(i for i in runs_of_study(db, STUDY) if in_part(i, tags))
    return {"listed": len(listed), "folders": len(ids), "same": listed == ids}


def analyse(runs_dir: Path, dry: dict[str, Any] | None) -> dict[str, Any]:
    """Part 1: read and score every run, check, judge F1-F4, replay the failure, and write the
    part's key of the results file (the other parts' keys are kept)."""
    imitation_ppo, _ = twins(runs_dir)
    main = find_main(runs_dir)
    rows: dict[str, list[dict[str, Any]]] = {}
    tables: dict[str, list[dict[str, np.ndarray]]] = {}
    for arm, by in main.items():
        rows[arm], tables[arm] = [], []
        for k in SEEDS:
            row, t = scored_run(runs_dir, read_run(by[k], roads=arm == "ten_roads"))
            rows[arm].append({"seed": k, **row})
            tables[arm].append(t)
    twin_rows, twin_tables = [], []
    for k in SEEDS:
        row, t = scored_run(runs_dir, read_run(imitation_ppo[k]))
        twin_rows.append({"seed": k, **row})
        twin_tables.append(t)
    guard = guards(runs_dir, rows, twin_rows)
    stats = {arm: arm_stats(rows[arm], tables[arm]) for arm in ARMS}
    stats["twin"] = arm_stats(twin_rows, twin_tables)
    kf = rows["keep_frames"]
    stats["keep_frames"]["vs_twin"] = {
        p: {
            "Q": contrast_q(
                np.stack([t[p] for t in tables["keep_frames"]]),
                np.stack([t[p] for t in twin_tables]),
            ),
            "L": s7().paired(
                [r["picks"][p]["L"] for r in kf],
                [r["picks"][p]["L"] for r in twin_rows],
                s11().BOOTSTRAP_SEED,
            ),
            "C": s7().paired(
                [r["picks"][p]["Q_circuits"] for r in kf],
                [r["picks"][p]["Q_circuits"] for r in twin_rows],
                s11().BOOTSTRAP_SEED,
            ),
        }
        for p in PICKS
    }
    multi = s13().find_runs(runs_dir)
    s13_ppo = []
    for k in SEEDS:
        unit = s13_stored("ppo", k)["valid"]["unit"]
        s, t = score(runs_dir, multi["ppo"][k].name, unit)
        if s["Q_test"] != s13_stored("ppo", k)["Q_test"]:
            raise SystemExit(f"S13's ppo seed {k}: the test score differs from S13's")
        s13_ppo.append(t)
    ten = rows["ten_roads"]
    x_ten = [r["x_lap"] for r in ten]
    x_s13 = [math.inf if (x := s13_stored("ppo", k)["x_lap"]) is None else x for k in SEEDS]
    stats["ten_roads"] |= {
        "laps": sum(not math.isinf(x) for x in x_ten),
        "x_lap": [finite(x) for x in x_ten],
        "x_lap_median": finite(s7().median_inf(x_ten)),
        "s13_ppo_x_lap_median": finite(s7().median_inf(x_s13)),
        "log10_x_lap_vs_s13_ppo": s7().unpaired(
            [log_x(x) for x in x_ten], [log_x(x) for x in x_s13], s11().BOOTSTRAP_SEED
        ),
        "valid_vs_s13_ppo_valid": s11().contrast(
            s11().quality(np.stack([t["valid"] for t in tables["ten_roads"]])),
            s11().BANDS["all"],
            s11().quality(np.stack(s13_ppo)),
        ),
    }
    for r in ten:
        r["x_lap"] = finite(r["x_lap"])
    for group in (kf, twin_rows):
        for r in group:
            r["x_lap"] = None
    made = {
        "design": {
            "seeds": list(SEEDS),
            "budget_x": BUDGET,
            "dataset": s10().DATASET,
            "batch": BATCH,
            "pilot_seeds": list(PILOT_SEEDS),
            "pilot_steps": PILOT_STEPS,
            "test_roads": len(s11b().test_roads().names),
            "circuits": len(s11b().circuits().names),
            "bootstrap": {"resamples": s11().RESAMPLES, "seed": s11().BOOTSTRAP_SEED},
        },
        "dry_check": dry,
        "pilot": pilot_result(runs_dir),
        "guards": guard,
        "predictions": judge(stats),
        "arms": stats,
        "failure": failure(runs_dir, rows),
        "per_run": {**rows, "twin": twin_rows},
        "database": database_check(runs_dir),
    }
    old = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.is_file() else {}
    if dry is None:
        made["dry_check"] = (old.get("part1") or {}).get("dry_check")
    data = {**old, "study": STUDY, "part1": made}
    text = json.dumps(data, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    print(f"S10b part 1: written to {RESULTS_FILE.relative_to(ROOT).as_posix()}")
    print(f"  pilot: lambda {made['pilot']['chosen']} (eligible {made['pilot']['eligible']})")
    print(f"  guards: {made['guards']}  database: {made['database']}")
    for name, p in made["predictions"].items():
        ci = p.get("ci") or p.get("ci_seeds")
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {p['estimate']:+.3f} {ci}")
    for arm in (*ARMS, "twin"):
        a = made["arms"][arm]
        line = "  ".join(
            f"{p} Q {a['picks'][p]['Q_test']['median']:.3f} dQ {a['dQ'][p]['all']['estimate']:+.3f}"
            f" ({a['dQ'][p]['all']['sign']:+d}) L {a['picks'][p]['L']['median']:.2f}"
            for p in PICKS
        )
        print(f"  {arm:11s} handed Q {a['handed']['Q_test']['median']:.3f}  {line}")
    f = made["failure"]
    print(f"  failure: {f['arm']} seed {f['seed']} dQ {f['dQ']:+.3f} on {f['road']}")


# ════════════════════════════════════════════════════════════════════════════════════════════
# Part 2 (limitation L11.2): why PPO loses an evolved driver, and a gentler second stage
# ════════════════════════════════════════════════════════════════════════════════════════════

HYBRIDS2 = ("imitation_ppo", "ga_ppo")  # S10's two PPO hybrids
ARMS2 = ("low_noise", "warm_critic")  # the order is the tie order of the tuning
LOW_STD = 0.1  # sigma_0 of low_noise (S10: 0.5)
WARMUP = 5  # k of warm_critic (ADR-141)
SIGMAS = (0.5, 0.2, 0.1)  # part A's practice noise
REPEATS = 5  # seeded repeats of each noisy drive (S9's streams 0-4)
SIZES = (0.5, 1.0, 2.0)  # part A's step sizes, in units of r
DIRECTIONS = 20  # random directions per network and size
STEP_UNIT = 10  # r compares checkpoint 0 with this update's (or the last stored before it)
DIRECTION_SEED = 2026
TUNE_MARGIN = 0.03  # S9c's (and S8f's) margin over the default
FEW_LOST = 5  # N3, N4: at most this many GA -> PPO seeds lose every start first
TRACE_UNITS = 10  # part A's trace: updates 1-10 of each twin
ALLOWED2 = {
    "low_noise": frozenset({"tag", "policy.initial_std"}),
    "warm_critic": frozenset({"tag", "ppo.critic_warmup"}),
}
TUNED_FILE = {"imitation_ppo": "ppo_finetune", "ga_ppo": "ppo_evolved"}  # shipped -> _tuned


def tag2(hybrid: str, arm: str, seed: int) -> str:
    return tag_of(f"{hybrid}-{arm}", seed)


def twins2(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """S10's imitation_ppo and ga_ppo runs by seed: the twins of part 2."""
    arms = s10().find_runs(runs_dir)["arms"]
    return {h: arms[h] for h in HYBRIDS2}


def arm_config(twin: dict[str, Any], hybrid: str, arm: str, seed: int) -> dict[str, Any]:
    """The twin's stored config with only the arm's change (and the tag)."""
    data = copy.deepcopy(twin)
    data["tag"] = tag2(hybrid, arm, seed)
    if arm == "low_noise":
        data["policy"]["initial_std"] = LOW_STD
    elif arm == "warm_critic":
        data["ppo"]["critic_warmup"] = WARMUP
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return data


def check_config2(arm: str, twin: dict[str, Any], mine: dict[str, Any]) -> None:
    extra = s13().changed_keys(twin, mine) - ALLOWED2[arm]
    if extra:
        raise ValueError(f"the {arm} config changes more than it may: {sorted(extra)}")


def spent_meta(store: RunStore) -> int:
    """X the first stage had used when it handed over (S10's ``cost_of`` of ``pretrained``)."""
    return s10().cost_of(store.read_meta()["pretrained"])


def main_configs2(runs_dir: Path) -> list[tuple[str, str, dict[str, Any]]]:
    """(hybrid, arm, config) of the 40 runs, checked; imitation -> PPO first (its runs are the
    longest)."""
    found = twins2(runs_dir)
    out = []
    for hybrid in HYBRIDS2:
        for arm in ARMS2:
            for k in SEEDS:
                twin = RunStore.open(found[hybrid][k]).read_config()
                data = arm_config(twin, hybrid, arm, k)
                check_config2(arm, twin, data)
                out.append((hybrid, arm, data))
    return out


def train2(runs_dir: Path, workers: int) -> None:
    found, when = study_runs(runs_dir), stamp()
    jobs = [
        (data["tag"], f"{when}-s10b-{hybrid}-{arm}", str(runs_dir), data)
        for hybrid, arm, data in main_configs2(runs_dir)
        if done(found, data["tag"]) is None
    ]
    run_jobs(jobs, workers)


def find_main2(runs_dir: Path) -> dict[str, dict[str, dict[int, Path]]]:
    """The 40 runs {hybrid: {arm: {seed: path}}}; SystemExit when one is missing."""
    found = study_runs(runs_dir)
    out: dict[str, dict[str, dict[int, Path]]] = {}
    for hybrid in HYBRIDS2:
        out[hybrid] = {}
        for arm in ARMS2:
            out[hybrid][arm] = {}
            for k in SEEDS:
                path = done(found, tag2(hybrid, arm, k))
                if path is None:
                    raise SystemExit(f"missing or unfinished: {tag2(hybrid, arm, k)}; --train")
                out[hybrid][arm][k] = path
    return out


# ── part 2's dry check ──────────────────────────────────────────────────────────────────────

ROLLOUT_KEYS = (  # numbers of update 1 that depend only on its rollout and the fresh critic
    "mean_return",
    "median_return",
    "min_return",
    "max_return",
    "mean_discounted_return",
    "mean_length",
    "crashed_share",
    "finished_share",
    "stalled_share",
    "timeout_share",
    "std",
    "value_loss",
    "explained_variance",
    "mean_value",
    "mean_target",
    "mean_advantage",
    "advantage_std",
    "bootstrapped",
)


def dry_check2(runs_dir: Path, updates: int = 3) -> dict[str, Any]:
    """Before any run, against GA -> PPO seed 20's twin: the learner with ``critic_warmup`` 0
    repeats the twin for ``updates`` updates; with 5, update 1's rollout and the critic after it
    are the twin's and the actor stays unchanged for 5 updates, then moves; ``low_noise`` starts
    from the twin's network with sigma 0.1."""
    k = SEEDS[0]
    store = RunStore.open(twins2(runs_dir)["ga_ppo"][k])
    twin = store.read_config()
    lines = store.read_metrics()
    zero = copy.deepcopy(twin)
    zero["tag"] = tag2("ga_ppo", "warm_critic", k)
    zero["ppo"]["critic_warmup"] = 0
    learner = learner_from_config(resolved(parse_config(zero)), runs_dir=runs_dir)
    for line in lines[:updates]:
        got = learner.train_unit().metrics
        found = first_difference({key: line[key] for key in got if key in line}, got)
        if found is not None or set(got) - set(line):
            raise SystemExit(f"k 0, update {line['unit']} differs from the twin: {found}")
    data = arm_config(twin, "ga_ppo", "warm_critic", k)
    check_config2("warm_critic", twin, data)
    warm = learner_from_config(resolved(parse_config(data)), runs_dir=runs_dir)
    start = warm.policy.flatten()
    if not warm.current_networks()[0].equals(store.load_checkpoint(0)):
        raise SystemExit("warm_critic does not start from its twin's network")
    first = warm.train_unit().metrics
    for key in ROLLOUT_KEYS:
        if first[key] != lines[0][key]:
            raise SystemExit(f"warm_critic update 1: {key} {first[key]} != {lines[0][key]}")
    judged = np.load(store.path / "extra" / "critic" / "unit_2.npz")["theta"]
    if not np.array_equal(warm.critic.flatten(), judged):
        raise SystemExit("warm_critic's critic after update 1 is not the twin's")
    frozen = [first["actor_frozen"]]
    for _ in range(WARMUP - 1):
        frozen.append(warm.train_unit().metrics["actor_frozen"])
        if not np.array_equal(warm.policy.flatten(), start):
            raise SystemExit("the actor moved during the warm-up")
    moved = warm.train_unit().metrics
    if (
        frozen != [True] * WARMUP
        or moved["actor_frozen"]
        or np.array_equal(warm.policy.flatten(), start)
    ):
        raise SystemExit(f"the warm-up did not end after update {WARMUP}: {frozen}")
    low = arm_config(twin, "ga_ppo", "low_noise", k)
    check_config2("low_noise", twin, low)
    quiet = learner_from_config(resolved(parse_config(low)), runs_dir=runs_dir)
    if not quiet.current_networks()[0].equals(store.load_checkpoint(0)):
        raise SystemExit("low_noise does not start from its twin's network")
    if not np.allclose(quiet.policy.std, LOW_STD, rtol=0.0, atol=1e-15):
        raise SystemExit(f"low_noise starts with sigma {quiet.policy.std}")
    out = {
        "twin": store.path.name,
        "k0_updates_equal": updates,
        "update1_rollout_and_critic_equal": True,
        "actor_unchanged_updates": WARMUP,
        "actor_moves_at": WARMUP + 1,
        "low_noise_start_equal": True,
    }
    print(f"part 2 dry check passed: {out}", flush=True)
    return out


# ── part A: noise, flatness and the trace (nothing trained) ─────────────────────────────────


def explain_file(runs_dir: Path, name: str) -> Path:
    return runs_dir / CACHE / "part2" / f"{name}.json"


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def training_track() -> Track:
    return Track.from_json(Path(DEFAULT_TRACKS_DIR) / f"{TRAINING_TRACK}.json")


def _summary(part: Any) -> dict[str, Any]:
    """T (share of the 10 starts finished) and G (median progress) of one drive of the loop."""
    return {
        "T": float(part.aggregate["completion_rate"]),
        "G": float(part.aggregate["progress_frac_median"]),
    }


def noisy_name(run_id: str, sigma: float, repeat: int) -> str:
    return f"noisy/{run_id}-s{lam_label(sigma)}-r{repeat}"


def _noisy_job(job: tuple[str, str, float, int]) -> str:
    """The hand-over (checkpoint 0 of the twin) on the loop's 10 starts, every action
    clip(mu + sigma eps), eps from S9's stream of the twin's seed at unit 0, ``repeat``."""
    folder, run_id, sigma, repeat = job
    store = RunStore.open(Path(folder) / run_id)
    network = store.load_checkpoint(0)
    assert isinstance(network, Network)
    seed = store.read_config()["seed"]
    track = training_track()

    def driver(world: Any) -> NoisyDriver:
        return NoisyDriver(network, [sigma, sigma], noise_rng(seed, 0, repeat, track.name))

    part, _ = exam_track(track, driver, EXAM_V1)
    name = noisy_name(run_id, sigma, repeat)
    _write(explain_file(Path(folder), name), {**_summary(part), "episodes": part.episodes})
    return name


def step_name(run_id: str, size: float, direction: int) -> str:
    return f"step/{run_id}-x{lam_label(size)}-d{direction}"


def direction_of(hybrid: str, seed: int, j: int, n: int) -> np.ndarray:
    """Random direction j (length 1) of one hand-over: the same for every size."""
    rng = child_rng(make_rng(DIRECTION_SEED), f"s10b-part2-direction-{hybrid}-s{seed}-{j}")
    d = rng.standard_normal(n)
    return d / float(np.linalg.norm(d))


def _step_job(job: tuple[str, str, str, int, float, int, float]) -> str:
    """The hand-over moved by size x r x |theta| along direction j, driven without noise."""
    folder, run_id, hybrid, seed, size, j, r = job
    network = RunStore.open(Path(folder) / run_id).load_checkpoint(0)
    assert isinstance(network, Network)
    theta = network.flatten()
    d = direction_of(hybrid, seed, j, len(theta))
    moved = Network.unflatten(network.spec, theta + size * r * float(np.linalg.norm(theta)) * d)
    part, _ = exam_track(training_track(), lambda world: MLPPolicy(moved), EXAM_V1)
    name = step_name(run_id, size, j)
    _write(explain_file(Path(folder), name), {**_summary(part), "r": r, "size": size})
    return name


def relative_step(path: Path) -> dict[str, Any]:
    """r = |theta_u - theta_0| / |theta_0| of a twin, u its stored checkpoint at update 10 (or
    the last stored before it). Example: |theta_0| 20 and a change of size 1 give r 0.05."""
    store = RunStore.open(path)
    unit = max(u for u in store.checkpoint_units() if u <= STEP_UNIT)
    a, b = store.load_checkpoint(0).flatten(), store.load_checkpoint(unit).flatten()
    return {
        "unit": unit,
        "norm0": float(np.linalg.norm(a)),
        "change": float(np.linalg.norm(b - a)),
        "r": float(np.linalg.norm(b - a) / np.linalg.norm(a)),
    }


def common_r(runs_dir: Path) -> float:
    found = twins2(runs_dir)
    return float(np.median([relative_step(found[h][k])["r"] for h in HYBRIDS2 for k in SEEDS]))


def noisy_card_check(runs_dir: Path) -> dict[str, Any]:
    """Part A's sigma 0.5, repeat 0 drive of imitation -> PPO seed 20's hand-over must equal the
    stored noisy card of checkpoint 0 of S10b part 1's keep_frames seed 20: the same network,
    the same seed (k + 200) and sigma 0.5, so the same drives (ADR-134)."""
    k = SEEDS[0]
    twin = twins2(runs_dir)["imitation_ppo"][k]
    kept = find_main(runs_dir)["keep_frames"][k]
    if checkpoint_sha256(twin, 0) != checkpoint_sha256(kept, 0):
        raise SystemExit("keep_frames seed 20 does not start from the twin's network")
    if RunStore.open(twin).read_config()["seed"] != RunStore.open(kept).read_config()["seed"]:
        raise SystemExit("keep_frames seed 20 and its twin have different seeds")
    card = json.loads((kept / "noisy_exams" / "unit_0.json").read_text(encoding="utf-8"))
    if card["policy"]["std"] != [0.5, 0.5]:
        raise SystemExit(f"the stored card drove with sigma {card['policy']['std']}")
    stored = next(p for p in card["tracks"] if p["track"] == TRAINING_TRACK)["episodes"]
    mine = json.loads(
        explain_file(runs_dir, noisy_name(twin.name, 0.5, 0)).read_text(encoding="utf-8")
    )["episodes"]
    if mine != stored:
        raise SystemExit("part A's noisy drive differs from the stored noisy card")
    return {"card": f"{kept.name}/noisy_exams/unit_0.json", "episodes_equal": len(stored)}


def explain(runs_dir: Path, workers: int) -> None:
    """Part A's drives (only the missing ones), then the noisy-card check."""
    found = twins2(runs_dir)
    r = common_r(runs_dir)
    noisy, steps = [], []
    for hybrid in HYBRIDS2:
        for k in SEEDS:
            run_id = found[hybrid][k].name
            for sigma in SIGMAS:
                for repeat in range(REPEATS):
                    if not explain_file(runs_dir, noisy_name(run_id, sigma, repeat)).is_file():
                        noisy.append((str(runs_dir), run_id, sigma, repeat))
            for size in SIZES:
                for j in range(DIRECTIONS):
                    path = explain_file(runs_dir, step_name(run_id, size, j))
                    if not path.is_file() or json.loads(path.read_text())["r"] != r:
                        steps.append((str(runs_dir), run_id, hybrid, k, size, j, r))
    s11b()._run(noisy, _noisy_job, workers, "noisy drives of the hand-overs")
    s11b()._run(steps, _step_job, workers, "moved hand-overs")
    print(f"noisy card check: {noisy_card_check(runs_dir)}", flush=True)


def _read(runs_dir: Path, name: str) -> dict[str, Any]:
    path = explain_file(runs_dir, name)
    if not path.is_file():
        raise SystemExit(f"{path.name} is missing; run --part part2 --explain")
    return json.loads(path.read_text(encoding="utf-8"))


def trace(path: Path) -> dict[str, Any]:
    """Updates 1-10 of a twin: the share of practice cars that finished, sigma, and the exam's
    T at the checkpoints stored up to update 10 *(descriptive)*."""
    store = RunStore.open(path)
    lines = [m for m in store.read_metrics() if m["unit"] <= TRACE_UNITS]
    points = read_points(store, spent_meta(store))
    return {
        "finished_share": [m["finished_share"] for m in lines],
        "std": [m["std"] for m in lines],
        "exam_T": {str(p["unit"]): p["T"] for p in points if p["unit"] <= TRACE_UNITS},
    }


def part_a(runs_dir: Path) -> dict[str, Any]:
    """Part A's numbers per hand-over and N1, N2 (unpaired, imitation against GA)."""
    found = twins2(runs_dir)
    r = common_r(runs_dir)
    per: dict[str, list[dict[str, Any]]] = {}
    for hybrid in HYBRIDS2:
        per[hybrid] = []
        for k in SEEDS:
            run_id = found[hybrid][k].name
            noisy = {
                lam_label(s): [_read(runs_dir, noisy_name(run_id, s, i)) for i in range(REPEATS)]
                for s in SIGMAS
            }
            base = s10_points(hybrid, k)[0]  # checkpoint 0: the hand-over, without noise
            moved = {}
            for size in SIZES:
                drives = [_read(runs_dir, step_name(run_id, size, j)) for j in range(DIRECTIONS)]
                if any(d["r"] != r for d in drives):
                    raise SystemExit(f"{run_id}: a moved drive used another r; --explain again")
                moved[lam_label(size)] = {
                    "T": float(np.mean([d["T"] for d in drives])),
                    "dT": float(np.mean([base["T"] - d["T"] for d in drives])),
                    "all_lost": sum(d["T"] == 0.0 for d in drives),
                }
            per[hybrid].append(
                {
                    "seed": k,
                    "run_id": run_id,
                    "T0": base["T"],
                    "T_sigma": {s: float(np.mean([d["T"] for d in v])) for s, v in noisy.items()},
                    "G_sigma": {s: float(np.mean([d["G"] for d in v])) for s, v in noisy.items()},
                    "step": relative_step(found[hybrid][k]),
                    "moved": moved,
                    "trace": trace(found[hybrid][k]),
                }
            )
    band = s11().band
    seed = s11().BOOTSTRAP_SEED
    imi, ga = per["imitation_ppo"], per["ga_ppo"]
    n1 = s7().unpaired([x["T_sigma"]["0p5"] for x in imi], [x["T_sigma"]["0p5"] for x in ga], seed)
    n2 = s7().unpaired(
        [x["moved"]["1"]["dT"] for x in ga], [x["moved"]["1"]["dT"] for x in imi], seed
    )
    summary = {
        hybrid: {
            "T_sigma": {
                lam_label(s): band([x["T_sigma"][lam_label(s)] for x in per[hybrid]])
                for s in SIGMAS
            },
            "dT": {
                lam_label(z): band([x["moved"][lam_label(z)]["dT"] for x in per[hybrid]])
                for z in SIZES
            },
            "own_r": band([x["step"]["r"] for x in per[hybrid]]),
            "norm0": band([x["step"]["norm0"] for x in per[hybrid]]),
            "change": band([x["step"]["change"] for x in per[hybrid]]),
            "first_update_finished": band([x["trace"]["finished_share"][0] for x in per[hybrid]]),
        }
        for hybrid in HYBRIDS2
    }
    return {
        "r": r,
        "per_network": per,
        "summary": summary,
        "N1": {"holds": n1["ci"][0] > 0.0, **n1},
        "N2": {"holds": n2["ci"][0] > 0.0, **n2},
        "noisy_card": noisy_card_check(runs_dir),
    }


# ── part B: reading, validating and driving the runs ────────────────────────────────────────


def read_run2(path: Path) -> dict[str, Any]:
    """One second-stage run: S10's measures (lost every start first, own X30), its fast and
    validation picks with V, and the lowest T before its 30 s lap (the failure rule)."""
    store = RunStore.open(path)
    spent = spent_meta(store)
    points = read_points(store, spent)
    try:
        valid = select_checkpoint(within(store, points), "validation")
    except ValueError:
        raise SystemExit(f"{path.name} lacks validation drives; run --validate first") from None
    v_of = {c.unit: c.validation for c in within(store, points).checkpoints}
    by_unit = {p["unit"]: p for p in points}
    chosen = {"fast": s10().pick(points, "lap")["unit"], "valid": valid.unit}
    picks = {name: {**s10()._lap(by_unit[u]), "V": v_of[u]} for name, u in chosen.items()}
    at = s10().x30(points)
    before = [p for p in points if p["X"] <= at]
    low = min(p["T"] for p in before)
    lowest = next(p for p in before if p["T"] == low)
    source = store.read_meta()["pretrained"]
    return {
        "run_id": path.name,
        "own_seed": store.read_config()["seed"],
        "handed": {"run_id": source["run"], "unit": int(source["unit"])},
        "spent_before": spent,
        "checkpoints": len(points),
        "picks": picks,
        "x30": finite(at),
        "own_x30": finite(at - spent),
        "log10_own_x30": log_x(at - spent),
        "lost_all": low == 0.0,
        "lowest_T": {"T": low, "unit": lowest["unit"], "X": lowest["X"]},
        "training_min": points[-1]["wall_s"] / 60,
    }


def validate2(runs_dir: Path, workers: int) -> None:
    roads = val.validation_roads()
    jobs = []
    for by_arm in find_main2(runs_dir).values():
        for by in by_arm.values():
            for path in by.values():
                store = RunStore.open(path)
                for p in read_points(store, spent_meta(store)):
                    if not val.is_current(store.load_selection("validation", p["unit"]), roads):
                        jobs.append((str(path), p["unit"]))
    s11b()._run(jobs, _validate_one, workers, "checkpoints on 8 validation roads")


def networks2(runs_dir: Path) -> list[tuple[str, int]]:
    """(run, unit) of the fast and validation picks of the 40 runs and of the 20 twins."""
    out: list[tuple[str, int]] = []
    found = twins2(runs_dir)
    for hybrid, by_arm in find_main2(runs_dir).items():
        for by in by_arm.values():
            for path in by.values():
                r = read_run2(path)
                out += [(path.name, r["picks"][p]["unit"]) for p in ("fast", "valid")]
        for k in SEEDS:
            r = read_run2(found[hybrid][k])
            out += [(found[hybrid][k].name, r["picks"][p]["unit"]) for p in ("fast", "valid")]
    return list(dict.fromkeys(out))


def drive2(runs_dir: Path, workers: int, again: bool) -> None:
    jobs = [
        (str(runs_dir), kind, run_id, unit)
        for kind in sorted(KINDS, key=lambda k: k != "circuits")
        for run_id, unit in networks2(runs_dir)
        if (again and own_drives(runs_dir, kind, run_id, unit) is not None)
        or stored_drives(runs_dir, kind, run_id, unit) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "networks to drive (test roads, circuits)")


# ── part B: the analysis ────────────────────────────────────────────────────────────────────


def scored2(runs_dir: Path, r: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    tables: dict[str, np.ndarray] = {}
    for name in ("fast", "valid"):
        s, tables[name] = score(runs_dir, r["run_id"], r["picks"][name]["unit"])
        r["picks"][name] |= s
    return r, tables


def guards2(
    runs_dir: Path,
    rows: dict[str, dict[str, list[dict[str, Any]]]],
    twin_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Before any number is trusted: every config differs from its twin's only in its arm's
    key, every run starts from its twin's network, and the twins give S10's stored checkpoints
    and post hoc numbers and S11b's stored picks and test scores."""
    found = twins2(runs_dir)
    post = _stored(S10_RESULTS)["post_hoc"]
    for hybrid in HYBRIDS2:
        own = []
        for i, k in enumerate(SEEDS):
            tw = twin_rows[hybrid][i]
            twin_path = found[hybrid][k]
            twin_cfg = RunStore.open(twin_path).read_config()
            for arm in ARMS2:
                mine = runs_dir / rows[hybrid][arm][i]["run_id"]
                check_config2(arm, twin_cfg, RunStore.open(mine).read_config())
                if checkpoint_sha256(mine, 0) != checkpoint_sha256(twin_path, 0):
                    raise SystemExit(f"{hybrid} {arm} seed {k} does not start from its twin")
            store = RunStore.open(twin_path)
            if read_points(store, tw["spent_before"]) != s10_points(hybrid, k):
                raise SystemExit(f"{hybrid} seed {k}: the twin's checkpoints differ from S10's")
            stored = s11b_stored(hybrid, k)
            picks = (tw["picks"]["fast"]["unit"], tw["picks"]["valid"]["unit"])
            if picks != (stored["train"]["unit"], stored["valid"]["unit"]):
                raise SystemExit(f"{hybrid} seed {k}: the twin's picks differ from S11b's")
            scores = (tw["picks"]["fast"]["Q_test"], tw["picks"]["valid"]["Q_test"])
            if scores != (stored["train"]["Q_test"], stored["valid"]["Q_test"]):
                raise SystemExit(f"{hybrid} seed {k}: the twin's test scores differ from S11b's")
            own.append(math.inf if tw["own_x30"] is None else tw["own_x30"])
        if own != post[hybrid]["own_x30"]["per_seed"]:
            raise SystemExit(f"{hybrid}: the twins' own X30 differ from S10's")
        if sum(r["lost_all"] for r in twin_rows[hybrid]) != post[hybrid]["lost_all"]:
            raise SystemExit(f"{hybrid}: the twins' 'lost every start' differ from S10's")
    n = len(SEEDS) * len(HYBRIDS2)
    return {
        "configs_only_the_arm": n * len(ARMS2),
        "start_equal": n * len(ARMS2),
        "twins_equal_s10_and_s11b": n,
    }


def _own(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [math.inf if r["own_x30"] is None else r["own_x30"] for r in rows]
    return {
        "median": finite(s7().median_inf(values)),
        "reached": sum(r["own_x30"] is not None for r in rows),
    }


def _picks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    band = s11().band
    return {
        pick: {
            key: band([r["picks"][pick][key] for r in rows])
            for key in ("unit", "X", "T", "L", "V", "Q_test", "Q_circuits")
        }
        for pick in ("fast", "valid")
    }


def twin_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "lost_all": sum(r["lost_all"] for r in rows),
        "own_x30": _own(rows),
        "V_bar": float(np.median([r["picks"]["valid"]["V"] for r in rows])),
        **_picks(rows),
    }


def compare_arm(
    rows: list[dict[str, Any]],
    twin_rows: list[dict[str, Any]],
    tables: list[dict[str, np.ndarray]],
    twin_tables: list[dict[str, np.ndarray]],
) -> dict[str, Any]:
    """One arm of one hybrid against its twins, paired by seed."""
    seed = s11().BOOTSTRAP_SEED
    out = twin_summary(rows)
    out["log10_own_x30_vs_twin"] = s7().paired(
        [r["log10_own_x30"] for r in rows], [r["log10_own_x30"] for r in twin_rows], seed
    )
    out["training_min"] = s11().band([r["training_min"] for r in rows])
    for pick in ("fast", "valid"):
        out[pick]["L_vs_twin"] = s7().paired(
            [r["picks"][pick]["L"] for r in rows],
            [r["picks"][pick]["L"] for r in twin_rows],
            seed,
        )
        out[pick]["Q_vs_twin"] = contrast_q(
            np.stack([t[pick] for t in tables]), np.stack([t[pick] for t in twin_tables])
        )
    return out


def tuning(stats: dict[str, Any]) -> dict[str, Any]:
    """S9c's rule per hybrid: the arm with the highest V-bar, if at least 0.03 above the twin's;
    ties to the earlier arm; else the default stays. Example: twin 0.87, arms 0.88 and 0.91: only
    0.91 passes 0.90, so warm_critic wins."""
    out = {}
    for hybrid in HYBRIDS2:
        bars = {arm: stats[hybrid][arm]["V_bar"] for arm in ARMS2}
        best = max(ARMS2, key=lambda a: bars[a])  # max keeps the first of equals
        bar = stats[hybrid]["twin"]["V_bar"] + TUNE_MARGIN
        out[hybrid] = {
            "twin_V_bar": stats[hybrid]["twin"]["V_bar"],
            "arms_V_bar": bars,
            "bar": bar,
            "winner": best if bars[best] >= bar else "default",
        }
    return out


def judge2(a: dict[str, Any], stats: dict[str, Any]) -> dict[str, Any]:
    """N1-N5 and E1-E3 by the rules of S10b.md part 2."""
    out: dict[str, Any] = {"N1": a["N1"], "N2": a["N2"]}
    for name, arm in (("N3", "low_noise"), ("N4", "warm_critic")):
        s = stats["ga_ppo"][arm]
        x = s["log10_own_x30_vs_twin"]
        few = s["lost_all"] <= FEW_LOST
        out[name] = {
            "holds": few and x["ci"][1] < 0.0,
            "lost_all": s["lost_all"],
            "few_lost": few,
            "own_x30_faster": x["ci"][1] < 0.0,
            **x,
        }
    n5 = {arm: stats["imitation_ppo"][arm]["fast"]["L_vs_twin"] for arm in ARMS2}
    out["N5"] = {"holds": all(v["ci"][0] <= 0.0 for v in n5.values()), **n5}
    out["E1"] = {"supported": out["N1"]["holds"] and out["N3"]["holds"], "test": "N1 and N3"}
    out["E2"] = {"supported": out["N2"]["holds"], "test": "N2"}
    out["E3"] = {"supported": out["N4"]["holds"], "test": "N4"}
    return out


def pick_failure2(rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
    """The new GA -> PPO run with the lowest T at or before its 30 s lap (ties: the earliest X
    with that T, the lowest seed, low_noise first)."""
    order = {a: i for i, a in enumerate(ARMS2)}
    candidates = [
        (arm, k, r) for arm in ARMS2 for k, r in zip(SEEDS, rows["ga_ppo"][arm], strict=True)
    ]
    arm, k, r = min(
        candidates,
        key=lambda c: (c[2]["lowest_T"]["T"], c[2]["lowest_T"]["X"], c[1], order[c[0]]),
    )
    return {"arm": arm, "seed": k, "run": r}


def failure2(runs_dir: Path, rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
    """The failure of S10b.md part 2: the start of the training loop whose drive got least far
    at the run's lowest-T checkpoint, that checkpoint and the hand-over replayed from it."""
    f = pick_failure2(rows)
    r = f["run"]
    unit = r["lowest_T"]["unit"]
    path = runs_dir / r["run_id"]
    card = RunStore.open(path).load_exam(unit)
    part = next(p for p in card.tracks if p.track == TRAINING_TRACK)
    start = min(range(len(part.episodes)), key=lambda i: part.episodes[i]["progress_frac"])
    track = training_track()
    return {
        "arm": f["arm"],
        "seed": f["seed"],
        "run_id": r["run_id"],
        "unit": unit,
        "T": r["lowest_T"]["T"],
        "X": r["lowest_T"]["X"],
        "start_index": start,
        "lowest_replay": s11b().replay(path, unit, track, start),
        "handed_replay": s11b().replay(path, 0, track, start),
    }


def write_tuned(tune: dict[str, Any]) -> list[str]:
    """For a winning arm, the shipped config with that one change, as S9c and S8f did."""
    written = []
    for hybrid, t in tune.items():
        if t["winner"] == "default":
            continue
        shipped = ROOT / "configs" / f"{TUNED_FILE[hybrid]}.yaml"
        text = shipped.read_text(encoding="utf-8")
        old, new = {
            "low_noise": ("  initial_std: 0.5 ", f"  initial_std: {LOW_STD} "),
            "warm_critic": ("  critic_warmup: 0 ", f"  critic_warmup: {WARMUP} "),
        }[t["winner"]]
        if text.count(old) != 1:
            raise SystemExit(f"{shipped.name}: cannot find {old.strip()!r}")
        head = (
            f"# Tuned by Study S10b part 2 (limitation L11.2): {shipped.name} with only the "
            f"{t['winner']} change; median V {t['arms_V_bar'][t['winner']]:.3f} against the "
            f"default's {t['twin_V_bar']:.3f}.\n"
        )
        out = ROOT / "configs" / f"{TUNED_FILE[hybrid]}_tuned.yaml"
        out.write_text(head + text.replace(old, new), encoding="utf-8", newline="\n")
        written.append(out.name)
    return written


def analyse2(runs_dir: Path, dry: dict[str, Any] | None) -> dict[str, Any]:
    """Part 2: part A's numbers, every run read and checked, N1-N5, E1-E3, the tuning, the
    failure; written under the key ``part2`` (the other parts' keys are kept)."""
    a = part_a(runs_dir)
    found = twins2(runs_dir)
    main = find_main2(runs_dir)
    rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    tables: dict[str, dict[str, list[dict[str, np.ndarray]]]] = {}
    twin_rows: dict[str, list[dict[str, Any]]] = {}
    twin_tables: dict[str, list[dict[str, np.ndarray]]] = {}
    for hybrid in HYBRIDS2:
        rows[hybrid], tables[hybrid] = {}, {}
        for arm in ARMS2:
            rows[hybrid][arm], tables[hybrid][arm] = [], []
            for k in SEEDS:
                row, t = scored2(runs_dir, read_run2(main[hybrid][arm][k]))
                rows[hybrid][arm].append({"seed": k, **row})
                tables[hybrid][arm].append(t)
        twin_rows[hybrid], twin_tables[hybrid] = [], []
        for k in SEEDS:
            row, t = scored2(runs_dir, read_run2(found[hybrid][k]))
            twin_rows[hybrid].append({"seed": k, **row})
            twin_tables[hybrid].append(t)
    guard = guards2(runs_dir, rows, twin_rows)
    stats: dict[str, Any] = {}
    for hybrid in HYBRIDS2:
        stats[hybrid] = {"twin": twin_summary(twin_rows[hybrid])}
        for arm in ARMS2:
            stats[hybrid][arm] = compare_arm(
                rows[hybrid][arm], twin_rows[hybrid], tables[hybrid][arm], twin_tables[hybrid]
            )
    tune = tuning(stats)
    made = {
        "design": {
            "seeds": list(SEEDS),
            "budget_x": BUDGET,
            "low_std": LOW_STD,
            "warmup": WARMUP,
            "sigmas": list(SIGMAS),
            "repeats": REPEATS,
            "sizes": list(SIZES),
            "directions": DIRECTIONS,
            "step_unit": STEP_UNIT,
            "tune_margin": TUNE_MARGIN,
            "bootstrap": {"resamples": s11().RESAMPLES, "seed": s11().BOOTSTRAP_SEED},
        },
        "dry_check": dry,
        "guards": guard,
        "part_a": a,
        "predictions": judge2(a, stats),
        "arms": stats,
        "tuning": tune,
        "tuned_configs": write_tuned(tune),
        "failure": failure2(runs_dir, rows),
        "per_run": {h: {**rows[h], "twin": twin_rows[h]} for h in HYBRIDS2},
        "database": database_check(runs_dir, PART2_TAGS),
    }
    old = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.is_file() else {}
    if dry is None:
        made["dry_check"] = (old.get("part2") or {}).get("dry_check")
    data = {**old, "study": STUDY, "part2": made}
    text = json.dumps(data, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print_results2(made)
    return made


def print_results2(made: dict[str, Any]) -> None:
    print(f"S10b part 2: written to {RESULTS_FILE.relative_to(ROOT).as_posix()}")
    print(f"  guards: {made['guards']}  database: {made['database']}")
    a = made["part_a"]
    print(f"  r {a['r']:.4f}  noisy card: {a['noisy_card']}")
    for hybrid, s in a["summary"].items():
        t = "  ".join(f"T_{k} {v['median']:.2f}" for k, v in s["T_sigma"].items())
        d = "  ".join(f"dT_{k} {v['median']:.2f}" for k, v in s["dT"].items())
        print(f"  {hybrid:13s} {t}  {d}  |theta| {s['norm0']['median']:.1f}")
    for name, p in made["predictions"].items():
        if name.startswith("E"):
            print(f"  {name}: {'SUPPORTED' if p['supported'] else 'not supported'} ({p['test']})")
        else:
            est = p.get("estimate")
            more = f"{est:+.3f} {p.get('ci')}" if est is not None else ""
            print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {more}")
    for hybrid in HYBRIDS2:
        for arm in ("twin", *ARMS2):
            s = made["arms"][hybrid][arm]
            print(
                f"  {hybrid:13s} {arm:11s} lost {s['lost_all']:2d}  own X30 "
                f"{s['own_x30']['median']}  L {s['fast']['L']['median']:.2f}  "
                f"V {s['V_bar']:.3f}  Q fast {s['fast']['Q_test']['median']:.3f} "
                f"valid {s['valid']['Q_test']['median']:.3f}"
            )
        print(f"  tuned {hybrid}: {made['tuning'][hybrid]['winner']}")
    f = made["failure"]
    print(f"  failure: {f['arm']} seed {f['seed']} unit {f['unit']} T {f['T']}")


def save_dry(dry: dict[str, Any], part: str) -> None:
    """Keep a dry check with the results without analysing."""
    old = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.is_file() else {}
    data = {**old, "study": STUDY, part: {**(old.get(part) or {}), "dry_check": dry}}
    text = json.dumps(data, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")


def main2(args: argparse.Namespace, runs_dir: Path) -> None:
    """Part 2's commands, in order: dry check, part A, training, validation, drives, analysis."""
    dry = dry_check2(runs_dir) if args.dry_check else None
    if args.explain:
        explain(runs_dir, args.workers)
    if args.train:
        train2(runs_dir, args.workers)
    if args.validate:
        validate2(runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive2(runs_dir, args.workers, args.drive_again)
    if args.skip_analysis or (dry is not None and not (args.train or args.validate)):
        if dry is not None:
            save_dry(dry, "part2")
        return
    analyse2(runs_dir, dry)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", default="part1", choices=PARTS)
    parser.add_argument("--dry-check", action="store_true", help="lambda 0 against S10's twin")
    parser.add_argument("--pilot", action="store_true", help="train and validate the pilot")
    parser.add_argument("--explain", action="store_true", help="part 2's part A drives")
    parser.add_argument("--train", action="store_true", help="make the missing runs")
    parser.add_argument("--validate", action="store_true", help="make the validation drives")
    parser.add_argument("--drive", action="store_true", help="make the missing test drives")
    parser.add_argument("--drive-again", action="store_true", help="make this study's drives again")
    parser.add_argument("--skip-analysis", action="store_true", help="stop after the steps asked")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.part == "part2":
        main2(args, runs_dir)
        return
    dry = dry_check(runs_dir) if args.dry_check else None
    if args.pilot:
        pilot(runs_dir, args.workers)
    if args.train:
        train(runs_dir, args.workers)
    if args.validate:
        validate(runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.skip_analysis or (dry is not None and not (args.train or args.validate)):
        if dry is not None:  # keep the dry check with the results
            old = (
                json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
                if RESULTS_FILE.is_file()
                else {}
            )
            part = {**(old.get("part1") or {}), "dry_check": dry}
            data = {**old, "study": STUDY, "part1": part}
            text = json.dumps(data, indent=1, sort_keys=True, allow_nan=False)
            RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
        return
    analyse(runs_dir, dry)


if __name__ == "__main__":
    main()
