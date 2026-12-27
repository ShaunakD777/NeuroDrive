"""Study S9b: changes to PPO, each tested against Study S9's stored runs with the same seeds.

Part 1 (limitation L10.1a, ADR-133): does shrinking the policy's noise toward the end of training
make the Driving Exam's noise-free driver the driver PPO practised with?

Part 2 (limitation L10.6, ADR-135): does noise added before the network's tanh (``policy.squash``,
every action inside [-1, 1], nothing clipped) let PPO learn to finish its practice drives sooner?

Run from the repository root:

    uv run python scripts/study_s9b.py --dry-check                    # 3 updates against S9
    uv run python scripts/study_s9b.py --train --only-train --workers 10   # make the runs (~1 h)
    uv run python scripts/study_s9b.py                                # analyse them (numbers)
    uv run --with matplotlib python scripts/study_s9b.py --figures    # also draw the figures
    uv run --with matplotlib python scripts/study_s9b.py --only-figures   # redraw from the JSON

Parts 2, 3 and 4 (limitations L10.6, L10.2 and L10.4) the same way with ``--part part2``,
``--part part3`` or ``--part part4`` on every line.

Design and predictions: the L10.1a and L10.6 Briefs and docs/studies/S9b.md, each part's written
and committed with this script before any run of that part.

Part 1 has one arm, ``shrink``: S9's ``default`` config (configs/ppo.yaml, 10 M environment steps,
seeds 10-19) with ``policy.shrink`` = {start 0.5, end 0.9, final_std 0.01}, so the ceiling on each
learned sigma is 1 until half the budget, falls geometrically to 0.01 at 90 % and stays there. Runs
carry ``"study": "S9b"`` and the tag ``s9b-shrink-s<seed>``. Each is paired with S9's stored
``default`` run of the same seed (its **twin**): the same first network and generators, so every
update before the shrink starts must equal the twin's, bit for bit (checked).

Per run, at the last checkpoint and at the checkpoint S9's rule picks (highest T, then training
progress, then the earliest): the exam's numbers, and the checkpoint driven again **with its own
sigma**, the exam's 50 starts, 5 seeded repeats, by S9's own ``NoisyDriver`` and generator rule
(``scripts/study_s9.py``, reused unchanged), so the twins' noisy numbers are S9's stored ones (one
twin is driven again to check that). Paired differences: median and bootstrap 95 % interval,
10 000 resamples, seed 2026, as S9. Numbers go to docs/studies/S9b_results.json under ``part1``
(the same bytes on every analysis of the same runs), pictures to docs/studies/figures/.

Part 2 has one arm, ``squash``: S9's ``default`` config with ``policy.squash: true``, tag
``s9b-squash-s<seed>``, seeds 10-19, each paired with S9's ``default`` run of the same seed. The
twins share the first networks (checkpoint 0 and the critic that judged update 1, checked byte
for byte) and the same random numbers, but their actions differ from the first step, so nothing
later can be equal. Per run: E_fin (S9's rule), the exam at the last and the rule's checkpoint,
and the noisy driver of those checkpoints, 5 repeats by S9's own ``_drive_job`` with the
*squashed* noisy driver, tanh(z + sigma * eps), for the squash runs. Also: how often the twins'
draws left [-1, 1] (their update 1 collected again, and one practice rollout of their last
checkpoint), and ``saturated_share`` of the squash runs. Numbers under ``part2``.

Part 3 (limitation L10.2, ADR-136) has one arm, ``grow_crash``: S9's ``default`` config with
``reward.crash_growth: 0.3``, so the crash fine grows from 0 at the start to S9's 5 at 30 % of the
budget, tag ``s9b-grow_crash-s<seed>``, seeds 10-19. It is paired with two S9 arms of the same
seed: ``default`` (the fine 5 from the start) and ``no_crash_penalty`` (no fine at all). Its first
update drives with fine 0, so that update must equal the ``no_crash_penalty`` run's update 1 in
every number (checked), and its practice drives the ``default`` run's. Per run: E_fin, the
updates in which every car stood still (S9's ``standing_still``), the exam and the noisy driver at
the last and the rule's checkpoint (S9's own drives, as part 1). Numbers under ``part3``.

Part 4 (limitation L10.4, ADR-137) has one arm, ``finish_bonus``: S9's ``gamma_0999`` config
(gamma 0.999, so a reward 30 s ahead still counts) with ``reward.finish_bonus: 1.0``: a car that
finishes at t s gets 146.2 * (1 - t / 92) in its finishing step on ``train_loop_01``. Tag
``s9b-finish_bonus-s<seed>``, seeds 10-19, paired with S9's ``gamma_0999`` run of the same seed.
Until a practice drive first finishes the rewards are the same, so every update before the twin's
first finish must equal the twin's, bit for bit (checked). Per run: the noisy driver's lap time,
its line through the bends (S9's measures), the exam's numbers. Numbers under ``part4``.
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
from concurrent.futures import Future, ProcessPoolExecutor  # noqa: E402
from contextlib import closing, contextmanager  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.rng import child_rng, make_rng  # noqa: E402
from neurodrive.env.world import Status  # noqa: E402
from neurodrive.experiment.config import parse_config, resolved  # noqa: E402
from neurodrive.experiment.db import DB_NAME, connect, run_folders, runs_of_study  # noqa: E402
from neurodrive.experiment.noisy_exam import NoisyDriver, checkpoint_std  # noqa: E402
from neurodrive.experiment.reproduce import (  # noqa: E402
    EXAM_IGNORED,
    TIMING_KEYS,
    first_difference,
)
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    train_ppo_run,
)
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy  # noqa: E402
from neurodrive.learn.rl.reinforce import saturated_share, std_range  # noqa: E402
from neurodrive.learn.rl.rollout import collect  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S9b_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"

STUDY = "S9b"
TWIN_STUDY = "S9"
SEEDS = tuple(range(10, 20))  # S9's
SHRINK = {"start": 0.5, "end": 0.9, "final_std": 0.01}
# part -> arm -> its one change from its S9 twin arm (dotted keys) and the twin arm
PARTS: dict[str, dict[str, dict[str, Any]]] = {
    "part1": {"shrink": {"changes": {"policy.shrink": SHRINK}, "twin": "default"}},
    "part2": {"squash": {"changes": {"policy.squash": True}, "twin": "default"}},
    "part3": {"grow_crash": {"changes": {"reward.crash_growth": 0.3}, "twin": "default"}},
    "part4": {"finish_bonus": {"changes": {"reward.finish_bonus": 1.0}, "twin": "gamma_0999"}},
}
NO_FINE = "no_crash_penalty"  # part 3's second S9 arm
W6_SEED, W6_UNIT = 12, 12  # S9's worked example: every car of the default run stood still
ARMS = {arm: spec for part in PARTS.values() for arm, spec in part.items()}
ALLOWED_CONFIG_DIFFERENCES = {"tag"}  # besides each arm's own changes
S1_GAP = 0.1  # S1: |T exam - T noisy| at most this ...
S1_SEEDS = 9  # ... in at least this many of the 10 seeds
RECHECK_SEED = 10  # the twin driven again with noise, to check S9's stored numbers

PREDICTIONS = {
    "part1": {
        "S1": "At the last checkpoint the exam's T and the noisy driver's T differ by at most 0.1 "
        "in at least 9 of 10 seeds (S9 default: median 0.00 against 0.89).",
        "S2": "The exam's T at the last checkpoint is higher than the twin's: median paired "
        "difference above 0, interval above 0.",
        "S3": "The noisy driver's T at the last checkpoint is not clearly lower than the twin's "
        "(the interval reaches 0 or above): shrinking costs the practised driver nothing.",
        "failure": "The seed whose shrink run has the lowest exam T at the last checkpoint (ties: "
        "the lowest training progress, then the lowest seed): its first failed exam drive on the "
        "training loop, beside the twin's mean driver and the noisy driver from the same start.",
    },
    "part2": {
        "Q1": "With in-range noise PPO learns to finish its practice drives sooner: paired log10 "
        "E_fin, squash - twin, median below 0 and interval below 0 (never = 10 x the budget).",
        "Q2": "Its practised driver's lap is not clearly slower: paired noisy lap time L at the "
        "last checkpoint, squash - twin, the interval reaches 0 or below.",
        "check": "No action the world receives from a squash run is outside [-1, 1] (a check, not "
        "a prediction); the twins' share of draws outside [-1, 1] in update 1 and in one practice "
        "rollout at the last checkpoint is reported.",
        "failure": "The seed with the largest paired log10 E_fin difference, squash - twin (ties: "
        "the lowest seed); if no squash run reaches E_fin, the lowest exam T at the last "
        "checkpoint (ties: the lowest seed). Its last checkpoint's first failed exam drive on the "
        "training loop (none: its held-out drive that ended soonest), beside the twin's exam "
        "drive and the squashed noisy driver (repeat 0) from the same start.",
    },
    "part3": {
        "explanation": "S9 (post hoc): a fine that comes before a beginner can drive teaches it "
        "to stand still, because a few metres earn a few tenths and a crash costs 5, while "
        "standing still costs nothing. If that is the cause, a fine that starts at 0 lets every "
        "seed get going before the fine bites, and W4 and W6 hold; if W4 or W6 fails, the "
        "explanation is refuted for this fine.",
        "W4": "All 10 seeds learn to finish (E_fin reached), and none has all 20 cars standing "
        "still (S9's rule) in more than half its updates (S9 default: 8 of 10 learned; two stood "
        "still for most of the run).",
        "W5": "At the last checkpoint the exam's T and the held-out progress P are not clearly "
        "below the no-crash-penalty arm's: paired grow_crash - no_crash_penalty, each interval "
        "reaches 0 or above.",
        "W6": "In seed 12 fewer than half of the cars stand still (stalled share < 0.5) in "
        "update 12 (S9 default: 100 %).",
        "failure": "The seed whose grow_crash run has the lowest exam T at the last checkpoint "
        "(ties: the lowest training progress, then the lowest seed): its first failed exam drive "
        "on the training loop, beside the default twin's mean driver and the noisy driver from "
        "the same start (part 1's rule).",
    },
    "part4": {
        "R3": "The noisy driver's lap at the last checkpoint is faster than the twin's: paired "
        "L, finish_bonus - twin, over the seeds where both finish, interval below 0 (S9: gamma "
        "0.999 lapped 1.56 s slower than the default).",
        "R4": "Still no finishing run drives a racing line (wide at entry, deeper inside than the "
        "expert at the apex, wide at exit; S9's definition), because on this loop the inside line "
        "is about as fast as the full-power expert.",
        "R5": "The noisy driver cuts the apex deeper than the twin: paired e_in at the last "
        "checkpoint, finish_bonus - twin, interval above 0.",
        "failure": "The seed whose finish_bonus run has the lowest exam T at the last checkpoint "
        "(ties: the lowest training progress, then the lowest seed): its first failed exam drive "
        "on the training loop, beside the twin's mean driver and the noisy driver from the same "
        "start (part 1's rule).",
    },
}


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path (scripts/ is not a package): S9's
    records, noisy driver and statistics, and S7's helpers, reused unchanged."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered under its own name, so worker processes can unpickle its functions (S9's noisy
    # drive job) by importing it from this folder, which is on their path too.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def tag_of(arm: str, seed: int) -> str:
    return f"s9b-{arm}-s{seed}"


def arm_of(tag: str) -> str | None:
    for arm in ARMS:
        prefix = f"s9b-{arm}-s"
        if tag.startswith(prefix) and tag[len(prefix) :].isdigit():
            return arm
    return None


def study_config(arm: str, seed: int):
    """``arm``'s config for ``seed``: its S9 twin arm's config (S9's own ``study_config``) with
    exactly the arm's changes, tagged as :func:`tag_of` says."""
    data = resolved(script("study_s9").study_config(ARMS[arm]["twin"], seed))
    for key, value in ARMS[arm]["changes"].items():
        section, last = key.split(".")
        data[section][last] = value
    return parse_config(data, seed=seed, tag=tag_of(arm, seed))


def _flat(data: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(data, dict):
        out: dict[str, Any] = {}
        for k, v in data.items():
            out.update(_flat(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: data}


def config_differences(ours: dict[str, Any], twin: dict[str, Any]) -> list[str]:
    """The dotted keys where two configs differ; a key one side lacks counts as null there, as
    the config reads it (S9's folders predate ``pretrained``, task 11.2, which defaults to null)."""
    a, b = _flat(ours), _flat(twin)
    keys = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    return sorted({k if not k.startswith("policy.shrink.") else "policy.shrink" for k in keys})


# ── finding the runs ────────────────────────────────────────────────────────────────────────


def study_runs(runs_dir: Path, study: str) -> dict[str, list[tuple[str, Path]]]:
    """Every run folder of ``study`` in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == study:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def twins(runs_dir: Path, arm: str, s9_arm: str | None = None) -> dict[int, Path]:
    """S9's completed runs of ``arm``'s twin arm (or of the S9 arm ``s9_arm``), one per seed."""
    found = study_runs(runs_dir, TWIN_STUDY)
    s9 = script("study_s9")
    twin = s9_arm or ARMS[arm]["twin"]
    out = {}
    for seed in SEEDS:
        done = [p for s, p in found.get(s9.tag_of(twin, seed), []) if s == "completed"]
        if len(done) != 1:
            raise SystemExit(f"S9b needs exactly one completed S9 twin for {arm}, seed {seed}")
        out[seed] = done[0]
    return out


def ours(runs_dir: Path, arm: str) -> dict[int, Path]:
    """S9b's completed runs of ``arm``, one per seed."""
    found = study_runs(runs_dir, STUDY)
    out = {}
    for seed in SEEDS:
        runs = found.get(tag_of(arm, seed), [])
        if len(runs) != 1 or runs[0][0] != "completed":
            raise SystemExit(f"S9b needs exactly one completed {arm} run for seed {seed} (--train)")
        out[seed] = runs[0][1]
    return out


def check_configs(runs_dir: Path, arms: tuple[str, ...]) -> dict[str, Any]:
    """Each arm's config against its twin's stored config.yaml: only the allowed keys differ."""
    out = {}
    for arm in arms:
        allowed = ALLOWED_CONFIG_DIFFERENCES | set(ARMS[arm]["changes"])
        for seed, path in twins(runs_dir, arm).items():
            got = config_differences(
                resolved(study_config(arm, seed)), RunStore.open(path).read_config()
            )
            if not set(got) <= allowed:
                raise SystemExit(f"{arm} seed {seed} differs from its twin in {got}")
            out[f"{arm}-s{seed}"] = got
    return out


# ── training ────────────────────────────────────────────────────────────────────────────────


def _train_job(job: tuple[str, int, str, str]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, runs_dir = job
    runs = study_runs(Path(runs_dir), STUDY).get(tag_of(arm, seed), [])
    unfinished = [p for s, p in runs if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config()), store)
    else:
        meta = {"sweep": sweep_id, "study": STUDY}
        store = train_ppo_run(study_config(arm, seed), runs_dir, extra_meta=meta).store
    metrics = store.read_metrics()
    last = metrics[-1]
    print(
        f"{datetime.now():%H:%M:%S} {arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, finished {last['finished_share']:.2f}, "
        f"sigma {last['std']}, {last['wall_clock_s'] / 60:.1f} min training",
        flush=True,
    )
    return store.path.name


def _failed(job: tuple[str, int, str, str], future: Future[str]) -> bool:
    error = future.exception()
    if error is not None:
        print(f"FAILED {job[0]} seed {job[1]}: {error!r}", flush=True)
    return error is not None


def train(runs_dir: Path, workers: int, arms: tuple[str, ...]) -> None:
    """Make the missing runs (and finish killed ones), several processes side by side."""
    check_configs(runs_dir, arms)
    found = study_runs(runs_dir, STUDY)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = [
        (arm, seed, f"{when}-ppo-s9b-{arm}", str(runs_dir))
        for seed in SEEDS
        for arm in arms
        if not any(s == "completed" for s, _ in found.get(tag_of(arm, seed), []))
    ]
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs to make with {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        trained = [(job, pool.submit(_train_job, job)) for job in jobs]
        failed = [job for job, future in trained if _failed(job, future)]
    if failed:
        raise SystemExit(f"{len(failed)} runs failed; run --train again to finish them")
    print(f"{datetime.now():%H:%M:%S} training done", flush=True)


def dry_check(runs_dir: Path, part: str = "part1", updates: int = 3) -> None:
    """Before any run: the part's learner for seed 10, ``updates`` updates, against its twin.

    Part 1: the first lines of the twin's metrics (every key the learner writes, sigma's range
    left out). Part 2: the same first networks as the twin (checkpoint 0, the critic that judged
    update 1), and every action the world receives inside [-1, 1]."""
    if part == "part2":
        dry_check_squash(runs_dir, updates)
        return
    if part == "part3":
        dry_check_grow(runs_dir, updates)
        return
    if part == "part4":
        dry_check_bonus(runs_dir, updates)
        return
    seed = SEEDS[0]
    twin = RunStore.open(twins(runs_dir, "shrink")[seed]).read_metrics()[:updates]
    learner = learner_from_config(resolved(study_config("shrink", seed)))
    for line in twin:
        got = learner.train_unit().metrics
        rng = got.pop("std_range")
        shared = {k: line[k] for k in got if k in line}
        found = first_difference(shared, got)
        if found is not None or set(got) - set(line):
            raise SystemExit(f"update {line['unit']} differs from the twin: {found}")
        print(f"update {line['unit']}: equal to the twin ({len(shared)} numbers), range {rng}")


def first_networks(learner: Any, twin: Path) -> dict[str, bool]:
    """Whether a fresh learner starts from its twin's checkpoint 0 and first critic, exactly."""
    store = RunStore.open(twin)
    critic = np.load(twin / "extra" / "critic" / "unit_1.npz")["theta"]
    return {
        "checkpoint_0": learner.current_networks()[0].equals(store.load_checkpoint(0)),
        "critic_1": bool(np.array_equal(learner.critic.flatten(), critic)),
    }


def dry_check_squash(runs_dir: Path, updates: int) -> None:
    seed = SEEDS[0]
    twin = twins(runs_dir, "squash")[seed]
    learner = learner_from_config(resolved(study_config("squash", seed)))
    same = first_networks(learner, twin)
    if not all(same.values()):
        raise SystemExit(f"the squash learner does not start as its twin: {same}")
    seen: list[np.ndarray] = []
    step = learner.env.step
    learner.env.step = lambda a, rng=None: (seen.append(np.asarray(a)), step(a, rng))[1]
    twin_lines = RunStore.open(twin).read_metrics()
    for k in range(updates):
        m = learner.train_unit().metrics
        world = np.concatenate(seen)
        seen.clear()
        if np.abs(world).max() > 1.0:
            raise SystemExit(f"update {k + 1}: an action outside [-1, 1] reached the world")
        print(
            f"update {k + 1}: largest |action| {np.abs(world).max():.6f}, saturated share "
            f"{m['saturated_share']:.4f}, mean return {m['mean_return']:.2f} (twin "
            f"{twin_lines[k]['mean_return']:.2f}), finished {m['finished_share']:.2f}"
        )
    print(f"seed {seed}: same first networks as the twin {same}")


# ── the twin check ──────────────────────────────────────────────────────────────────────────


def _lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _unit_of(path: Path) -> int:
    return int(path.stem.split("_")[1])


def shrink_start_unit(metrics: list[dict[str, Any]], budget: int, start: float) -> int:
    """K: the last update whose range was the fixed one, p = E before it / budget <= start."""
    before = 0
    k = 0
    for line in metrics:
        if before / budget > start:
            break
        k = line["unit"]
        before = line["env_steps_total"]
    return k


def twin_check(
    path: Path, twin: Path, budget: int, start: float, k: int | None = None
) -> dict[str, Any]:
    """Every file of updates 1..K (K from :func:`shrink_start_unit`, or ``k``) of the run against
    its twin:
    metrics lines (clock fields and ``std_range`` left out), checkpoints and critic arrays
    byte for byte, exam cards (the run's own id left out), episode lines."""
    mine, other = RunStore.open(path), RunStore.open(twin)
    metrics = mine.read_metrics()
    if k is None:
        k = shrink_start_unit(metrics, budget, start)
    drop = TIMING_KEYS | {"std_range"}
    differences: list[str] = []
    a = [{x: v for x, v in m.items() if x not in drop} for m in metrics if m["unit"] <= k]
    b = [
        {x: v for x, v in m.items() if x not in drop}
        for m in other.read_metrics()
        if m["unit"] <= k
    ]
    if len(a) != len(b):
        differences.append(f"metrics lines {len(a)} against {len(b)}")
    for x, y in zip(a, b, strict=False):
        found = first_difference(y, x)
        if found is not None:
            differences.append(f"metrics unit {y['unit']} {found}")
    counted = {"metrics": len(a), "checkpoints": 0, "exams": 0, "critic": 0}
    for folder, key in (
        ("checkpoints", "checkpoints"),
        ("exams", "exams"),
        ("extra/critic", "critic"),
    ):
        files = {_unit_of(p): p for p in (path / folder).glob("unit_*") if _unit_of(p) <= k}
        theirs = {_unit_of(p): p for p in (twin / folder).glob("unit_*") if _unit_of(p) <= k}
        if set(files) != set(theirs):
            differences.append(f"{folder}: units {sorted(set(files) ^ set(theirs))} in one only")
        for unit in sorted(set(files) & set(theirs)):
            counted[key] += 1
            if files[unit].suffix == ".json":
                x = json.loads(files[unit].read_text(encoding="utf-8"))
                y = json.loads(theirs[unit].read_text(encoding="utf-8"))
                for steps in EXAM_IGNORED:
                    x[steps[0]].pop(steps[1], None)
                    y[steps[0]].pop(steps[1], None)
                found = first_difference(y, x)
                if found is not None:
                    differences.append(f"{folder} unit {unit} {found}")
            elif files[unit].read_bytes() != theirs[unit].read_bytes():
                differences.append(f"{folder} unit {unit}: bytes differ")
    episodes = [e for e in _lines(path / "extra" / "episodes.jsonl") if e["unit"] <= k]
    their_episodes = [e for e in _lines(twin / "extra" / "episodes.jsonl") if e["unit"] <= k]
    if episodes != their_episodes:
        differences.append("extra/episodes.jsonl differs")
    after = [m for m in metrics if m["unit"] == k + 1]
    return {
        "twin": twin.name,
        "last_equal_unit": k,
        "E_at_last_equal_unit": next((m["env_steps_total"] for m in metrics if m["unit"] == k), 0),
        "first_shrunk_range": after[0].get("std_range") if after else None,
        "compared": counted,
        "same": not differences,
        "differences": differences[:5],
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def twin_records(runs_dir: Path, arm: str, s9_arm: str | None = None) -> list[dict[str, Any]]:
    """The twins' S9 records (per_seed of S9_results.json), as S9 stored them (of the S9 arm
    ``s9_arm`` if given)."""
    stored = json.loads((ROOT / "docs" / "studies" / "S9_results.json").read_text("utf-8"))
    rows = {r["seed"]: r for r in stored["per_seed"][s9_arm or ARMS[arm]["twin"]]}
    by_seed = twins(runs_dir, arm, s9_arm)
    out = []
    for seed in SEEDS:
        row = rows[seed]
        if row["run_id"] != by_seed[seed].name:
            raise SystemExit(f"S9_results.json names {row['run_id']} for seed {seed}")
        for key in ("x_lap", "e_fin"):  # JSON wrote "never" as null
            row[key] = math.inf if row[key] is None else row[key]
        out.append(row)
    return out


def twin_summary(twin_arm: str) -> dict[str, Any]:
    """The twin arm's medians and IQRs as S9 stored them (its per-seed rows leave out the
    clock fields ``arm_summary`` also reads)."""
    stored = json.loads((ROOT / "docs" / "studies" / "S9_results.json").read_text("utf-8"))
    return stored["arms"][twin_arm]


def recheck_twin(runs_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    """Drive one twin's last checkpoint with its noise again: it must give S9's stored numbers."""
    s9 = script("study_s9")
    job = (str(runs_dir), row["run_id"], row["seed"], row["last"]["unit"], row["last"]["std"])
    again = s9._drive_job(job)["noisy"]
    stored = row["last"]["noisy"]
    keys = ("T", "P", "C", "L", "repeats")
    found = first_difference({k: stored[k] for k in keys}, {k: again[k] for k in keys})
    return {"run_id": row["run_id"], "unit": row["last"]["unit"], "same": found is None}


def failure(runs_dir: Path, rows: list[dict[str, Any]], twin_rows: list[dict]) -> dict[str, Any]:
    """The pre-stated failure: the seed with the lowest exam T at the last checkpoint (ties: the
    lowest training progress, then the lowest seed), its first failed drive on the training
    loop, and the twin's and the noisy driver's drives from that start."""
    s9, follow = script("study_s9"), script("study_s7_followup")
    pick = min(rows, key=lambda r: (r["last"]["T"], r["last"]["training_progress"], r["seed"]))
    twin = next(t for t in twin_rows if t["seed"] == pick["seed"])
    unit, name = pick["last"]["unit"], s9.TRAINING_TRACK
    card = s9.read_exam_card(RunStore.open(runs_dir / pick["run_id"]), unit)
    episodes = next(t for t in card["tracks"] if t["track"] == name)["episodes"]
    failed = [e for e in episodes if not e["completed"]]
    out: dict[str, Any] = {
        "rule": "lowest exam T at the last checkpoint, then training progress, then seed",
        "seed": pick["seed"],
        "run_id": pick["run_id"],
        "unit": unit,
        "T": pick["last"]["T"],
        "T_noisy": pick["last"]["noisy"]["T"],
        "std": pick["last"]["std"],
    }
    if not failed:
        return {**out, "failed_drive": None}
    first = failed[0]
    car = first["start_index"]
    twin_card = s9.read_exam_card(RunStore.open(runs_dir / twin["run_id"]), twin["last"]["unit"])
    twin_ep = next(t for t in twin_card["tracks"] if t["track"] == name)["episodes"][car]
    drives = s9.failure_drives(
        runs_dir, pick["run_id"], unit, pick["last"]["std"], pick["seed"], name, car
    )

    def short(e: dict[str, Any]) -> dict[str, Any]:
        return {k: e[k] for k in ("status", "steps", "progress_frac", "end_s_m")}

    return {
        **out,
        "failed_drive": {
            "start_index": car,
            "start_s0_m": round(float(first["start_s0_m"]), 1),
            "start_lateral_m": first["start_lateral_m"],
            "exam": short(first),
            "where": follow.where_on_track(s9.load_track(name), float(first["end_s_m"])),
            "same_as_the_card": drives["mean"]["episode"]["status"] == first["status"]
            and drives["mean"]["episode"]["steps"] == first["steps"],
            "noisy_repeat_0": {
                k: drives["noisy"]["episode"][k] for k in ("status", "steps", "progress_frac")
            },
            "twin_exam": short(twin_ep),
        },
    }


def judge(rows: list[dict[str, Any]], twin_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """S1-S3, and the descriptive paired differences, shrink - twin."""
    s9 = script("study_s9")
    gaps = [abs(r["last"]["T"] - r["last"]["noisy"]["T"]) for r in rows]
    close = sum(g <= S1_GAP + 1e-12 for g in gaps)
    t_exam = s9.paired(s9.measure(rows, "T_exam"), s9.measure(twin_rows, "T_exam"))
    t_noisy = s9.paired(s9.measure(rows, "T_noisy"), s9.measure(twin_rows, "T_noisy"))
    hypotheses = {
        "S1": {
            "compares": "|T exam - T noisy| at the last checkpoint, per seed",
            "per_seed": gaps,
            "seeds_within": close,
            "needed": S1_SEEDS,
            "supported": close >= S1_SEEDS,
        },
        "S2": {
            "compares": "paired T_exam: shrink - twin",
            **t_exam,
            "supported": t_exam["ci"] is not None and t_exam["ci"][0] > 0,
        },
        "S3": {
            "compares": "paired T_noisy: shrink - twin; holds unless the interval is below 0",
            **t_noisy,
            "supported": t_noisy["ci"] is not None and t_noisy["ci"][1] >= 0,
        },
    }
    descriptive = {
        name: s9.paired(s9.measure(rows, name), s9.measure(twin_rows, name))
        for name in ("P_exam", "P_noisy", "P_rule", "L_noisy", "log10_e_lap", "log10_e_fin")
    }
    rule_t = [r["rule"]["T"] for r in rows], [r["rule"]["T"] for r in twin_rows]
    descriptive["T_rule"] = s9.paired(*rule_t)
    return {"hypotheses": hypotheses, "descriptive": descriptive}


def database_check(runs_dir: Path, ids: list[str], arm: str = "shrink") -> dict[str, Any]:
    """The database mirror lists exactly this arm's run folders among the study's runs."""
    with closing(connect(runs_dir / DB_NAME)) as db:
        listed = sorted(i for i in runs_of_study(db, STUDY) if f"-s9b-{arm}-s" in i)
    return {"listed": len(listed), "folders": len(ids), "same": listed == sorted(ids)}


def analyse_part1(runs_dir: Path, workers: int) -> dict[str, Any]:
    s7, s9 = script("study_s7"), script("study_s9")
    arm = "shrink"
    budget = s9.BUDGET_STEPS
    paths, twin_paths = ours(runs_dir, arm), twins(runs_dir, arm)
    configs = check_configs(runs_dir, (arm,))
    checks = {
        seed: twin_check(paths[seed], twin_paths[seed], budget, SHRINK["start"]) for seed in SEEDS
    }
    rows = [s9.run_record(paths[s]) for s in SEEDS]
    s9.add_drives(runs_dir, {arm: rows}, workers)
    twin_rows = twin_records(runs_dir, arm)
    recheck = recheck_twin(runs_dir, next(r for r in twin_rows if r["seed"] == RECHECK_SEED))
    for r in rows:
        metrics = RunStore.open(paths[r["seed"]]).read_metrics()
        r["sigma_path"] = [
            {"unit": m["unit"], "E": m["env_steps_total"], "std": m["std"], "range": m["std_range"]}
            for m in metrics[:: max(1, len(metrics) // 40)] + metrics[-1:]
        ]
    hidden = ("series", "git_commit", "git_dirty", "exam_wall_clock_s")
    judged = judge(rows, twin_rows)
    commits = sorted({(r["git_commit"], r["git_dirty"]) for r in rows})
    ids = sorted(r["run_id"] for r in rows)
    return s7._finite(
        {
            "design": {
                "arm": arm,
                "changes": ARMS[arm]["changes"],
                "twin": {"study": TWIN_STUDY, "arm": ARMS[arm]["twin"]},
                "seeds": list(SEEDS),
                "budget_env_steps": budget,
                "ceiling_at": {
                    str(p): std_range(0.05, 1.0, _shrink_settings(), p)[1]
                    for p in (0.5, 0.6, 0.7, 0.8, 0.9)
                },
                "noise": {"repeats": s9.NOISE_REPEATS, "starts": 50, "sigma": "the checkpoint's"},
                "bootstrap": {"resamples": 10_000, "seed": s9.BOOTSTRAP_SEED},
            },
            "predictions": PREDICTIONS["part1"],
            "checks": {
                "configs": configs,
                "twins_equal_before_the_shrink": {str(s): c for s, c in checks.items()},
                "all_twins_equal": all(c["same"] for c in checks.values()),
                "twin_noisy_drives_again": recheck,
                "database": database_check(runs_dir, ids, arm),
            },
            **judged,
            "arms": {arm: s9.arm_summary(rows), "twin": twin_summary(ARMS[arm]["twin"])},
            "per_seed": {
                arm: [{k: v for k, v in r.items() if k not in hidden} for r in rows],
            },
            "failure": failure(runs_dir, rows, twin_rows),
            "run_ids": ids,
            "twin_run_ids": sorted(r["run_id"] for r in twin_rows),
            "made_from": [{"git_commit": c and c[:7], "git_dirty": d} for c, d in commits],
        }
    )


# ── part 2: squashed noise (L10.6) ──────────────────────────────────────────────────────────


class SquashedNoisyDriver(NoisyDriver):
    """S9's noisy driver as a squashed run practised: tanh(z + sigma * eps), the same eps."""

    def __init__(self, network: Any, std: Any, rng: Any) -> None:
        super().__init__(network, std, rng, squash=True)


@contextmanager
def squashed_noise():
    """While inside, S9's own drive functions build the squashed noisy driver."""
    s9 = script("study_s9")
    plain = s9.NoisyDriver
    s9.NoisyDriver = SquashedNoisyDriver
    try:
        yield s9
    finally:
        s9.NoisyDriver = plain


def _squash_drive_job(job: tuple[str, str, int, int, list[float]]) -> dict[str, Any]:
    """S9's ``_drive_job`` (5 noisy repeats of the exam's 50 starts, the mean line) with the
    squashed noisy driver."""
    with squashed_noise() as s9:
        return s9._drive_job(job)


def add_squash_drives(runs_dir: Path, rows: list[dict[str, Any]], workers: int) -> None:
    """Put the mean line and the squashed noisy numbers beside each row's rule and last
    checkpoint, as S9's ``add_drives`` does for its arms."""
    jobs = {
        (r["run_id"], r[at]["unit"]): (
            str(runs_dir),
            r["run_id"],
            r["seed"],
            r[at]["unit"],
            r[at]["std"],
        )
        for r in rows
        for at in ("rule", "last")
    }
    with ProcessPoolExecutor(workers) as pool:
        done = {o["key"]: o for o in pool.map(_squash_drive_job, list(jobs.values()))}
    for r in rows:
        for at in ("rule", "last"):
            found = done[(r["run_id"], r[at]["unit"])]
            r[at]["mean"], r[at]["noisy"] = found["mean"], found["noisy"]


def _outside(draws: np.ndarray, squash: bool) -> dict[str, Any]:
    """How many drawn numbers the world would clip (plain: |a| > 1) and, for a squashed policy,
    how many it drives at exactly +-1 (``saturated_share``), per action and in all."""
    beyond = np.abs(np.tanh(draws) if squash else draws) > 1.0
    return {
        "rows": int(len(draws)),
        "outside": float(beyond.mean()),
        "outside_steer": float(beyond[:, 0].mean()),
        "outside_throttle": float(beyond[:, 1].mean()),
        "saturated": saturated_share(draws) if squash else None,
    }


def _clip_job(job: tuple[str, str]) -> dict[str, Any]:
    """One run: its update 1 collected again with the learner's own generators (it must have
    as many rows as metrics line 1 says), and one practice rollout of its last checkpoint with
    that checkpoint's sigma from fresh seeded starts (the run's seed, stream ``s9b-clip``)."""
    runs_dir, run_id = job
    store = RunStore.open(Path(runs_dir) / run_id)
    config = store.read_config()
    squash = bool(config["policy"].get("squash", False))
    metrics = store.read_metrics()
    learner = learner_from_config(config)
    first = collect(
        learner.policy, learner.env, learner.action_rng, learner.start_rng, learner.step_rng
    )
    unit = store.checkpoint_units()[-1]
    std = checkpoint_std(metrics, unit)
    policy = GaussianPolicy(store.load_checkpoint(unit), np.log(std), squash=squash)
    rng = child_rng(make_rng(int(config["seed"])), f"s9b-clip-{unit}")
    late = collect(
        policy,
        learner_from_config(config).env,
        child_rng(rng, "actions"),
        child_rng(rng, "starts"),
        child_rng(rng, "noise"),
    )
    return {
        "run_id": run_id,
        "update_1": {
            **_outside(first.actions, squash),
            "same_rows_as_stored": first.n_rows == metrics[0]["env_steps_total"],
        },
        "last_checkpoint": {
            "unit": unit,
            "std": std,
            **_outside(late.actions, squash),
            "finished": float(np.mean(late.status == Status.FINISHED)),
        },
    }


def clipped_shares(runs_dir: Path, ids: list[str], workers: int) -> dict[str, dict[str, Any]]:
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(_clip_job, [(str(runs_dir), i) for i in ids]))
    return {d["run_id"]: d for d in done}


def start_check(path: Path, twin: Path) -> dict[str, Any]:
    """The run's checkpoint 0 and first critic are its twin's, byte for byte."""
    files = ("checkpoints/unit_0", "extra/critic/unit_1.npz")
    out: dict[str, Any] = {"twin": twin.name}
    for name in files:
        mine = sorted(path.glob(name + "*"))
        theirs = sorted(twin.glob(name + "*"))
        out[name] = (
            len(mine) == 1 and len(theirs) == 1 and mine[0].read_bytes() == theirs[0].read_bytes()
        )
    out["same"] = all(out[n] for n in files)
    return out


def failure_part2(
    runs_dir: Path, rows: list[dict[str, Any]], twin_rows: list[dict]
) -> dict[str, Any]:
    """The pre-stated failure of part 2 (PREDICTIONS["part2"]["failure"])."""
    s9, follow = script("study_s9"), script("study_s7_followup")
    twin_by = {t["seed"]: t for t in twin_rows}
    if any(math.isfinite(r["e_fin"]) for r in rows):
        rule = "largest log10 E_fin difference, squash - twin, then the lowest seed"

        def gap(r: dict[str, Any]) -> float:
            return s9.log_steps(r["e_fin"]) - s9.log_steps(twin_by[r["seed"]]["e_fin"])

        pick = max(rows, key=lambda r: (gap(r), -r["seed"]))
        picked_by: dict[str, Any] = {"log10_e_fin_difference": gap(pick)}
    else:
        rule = "no squash run reached E_fin: lowest exam T at the last checkpoint, then seed"
        pick = min(rows, key=lambda r: (r["last"]["T"], r["seed"]))
        picked_by = {"T": pick["last"]["T"]}
    twin = twin_by[pick["seed"]]
    unit = pick["last"]["unit"]
    card = s9.read_exam_card(RunStore.open(runs_dir / pick["run_id"]), unit)
    loop = next(t for t in card["tracks"] if t["track"] == s9.TRAINING_TRACK)["episodes"]
    failed = [e for e in loop if not e["completed"]]
    if failed:
        name, first = s9.TRAINING_TRACK, failed[0]
    else:
        name, first = s9.earliest_heldout(card)
    car = int(first["start_index"])
    twin_card = s9.read_exam_card(RunStore.open(runs_dir / twin["run_id"]), twin["last"]["unit"])
    twin_ep = next(t for t in twin_card["tracks"] if t["track"] == name)["episodes"][car]
    with squashed_noise():
        drives = s9.failure_drives(
            runs_dir, pick["run_id"], unit, pick["last"]["std"], pick["seed"], name, car
        )

    def short(e: dict[str, Any]) -> dict[str, Any]:
        return {k: e[k] for k in ("status", "steps", "progress_frac", "end_s_m")}

    mean = drives["mean"]
    return {
        "rule": rule,
        **picked_by,
        "seed": pick["seed"],
        "run_id": pick["run_id"],
        "unit": unit,
        "T": pick["last"]["T"],
        "T_noisy": pick["last"]["noisy"]["T"],
        "std": pick["last"]["std"],
        "track": name,
        "start_index": car,
        "start_s0_m": round(float(first["start_s0_m"]), 1),
        "start_lateral_m": first["start_lateral_m"],
        "exam": short(first),
        "where": follow.where_on_track(s9.load_track(name), float(first["end_s_m"])),
        "same_as_the_card": mean["episode"]["status"] == first["status"]
        and mean["episode"]["steps"] == first["steps"],
        "mean_speed": round(float(np.mean(mean["v"][1 : mean["steps"] + 1])), 2),
        "throttle_full_share": round(float(np.mean(mean["action"][:, 1] >= 0.99)), 3),
        "noisy_repeat_0": {
            k: drives["noisy"]["episode"][k] for k in ("status", "steps", "progress_frac")
        },
        "twin_exam": short(twin_ep),
    }


def judge_part2(rows: list[dict[str, Any]], twin_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Q1-Q2, and the descriptive paired differences, squash - twin."""
    s9 = script("study_s9")
    e_fin = s9.paired(s9.measure(rows, "log10_e_fin"), s9.measure(twin_rows, "log10_e_fin"))
    lap = s9.paired(s9.measure(rows, "L_noisy"), s9.measure(twin_rows, "L_noisy"))
    hypotheses = {
        "Q1": {
            "compares": "paired log10 E_fin: squash - twin",
            **e_fin,
            "supported": e_fin["ci"] is not None and e_fin["ci"][1] < 0,
        },
        "Q2": {
            "compares": "paired noisy L at the last checkpoint: squash - twin; holds unless the "
            "interval is above 0",
            **lap,
            "supported": lap["ci"] is not None and lap["ci"][0] <= 0,
        },
    }
    descriptive = {
        name: s9.paired(s9.measure(rows, name), s9.measure(twin_rows, name))
        for name in ("T_exam", "T_noisy", "P_exam", "P_noisy", "P_rule", "log10_e_lap")
    }
    descriptive["T_rule"] = s9.paired(
        [r["rule"]["T"] for r in rows], [r["rule"]["T"] for r in twin_rows]
    )
    descriptive["L_exam"] = s9.paired(
        [r["last"]["L"] for r in rows], [r["last"]["L"] for r in twin_rows]
    )
    return {"hypotheses": hypotheses, "descriptive": descriptive}


def analyse_part2(runs_dir: Path, workers: int) -> dict[str, Any]:
    s7, s9 = script("study_s7"), script("study_s9")
    arm = "squash"
    paths, twin_paths = ours(runs_dir, arm), twins(runs_dir, arm)
    configs = check_configs(runs_dir, (arm,))
    starts = {seed: start_check(paths[seed], twin_paths[seed]) for seed in SEEDS}
    rows = [s9.run_record(paths[s]) for s in SEEDS]
    add_squash_drives(runs_dir, rows, workers)
    twin_rows = twin_records(runs_dir, arm)
    recheck = recheck_twin(runs_dir, next(r for r in twin_rows if r["seed"] == RECHECK_SEED))
    clips = clipped_shares(
        runs_dir, [p.name for p in paths.values()] + [p.name for p in twin_paths.values()], workers
    )
    for r in rows:
        metrics = RunStore.open(paths[r["seed"]]).read_metrics()
        shares = [m["saturated_share"] for m in metrics]
        r["saturated"] = {
            "median": float(np.median(shares)),
            "max": float(max(shares)),
            "last": shares[-1],
        }
        r["clip"] = clips[r["run_id"]]
        r["twin_clip"] = clips[twin_paths[r["seed"]].name]
    in_range = all(
        r["clip"][k]["outside"] == 0.0 for r in rows for k in ("update_1", "last_checkpoint")
    )
    twin_first = [r["twin_clip"]["update_1"] for r in rows]
    twin_last = [r["twin_clip"]["last_checkpoint"] for r in rows]
    band = s9.band
    hidden = ("series", "git_commit", "git_dirty", "exam_wall_clock_s")
    judged = judge_part2(rows, twin_rows)
    commits = sorted({(r["git_commit"], r["git_dirty"]) for r in rows})
    ids = sorted(r["run_id"] for r in rows)
    return s7._finite(
        {
            "design": {
                "arm": arm,
                "changes": ARMS[arm]["changes"],
                "twin": {"study": TWIN_STUDY, "arm": ARMS[arm]["twin"]},
                "seeds": list(SEEDS),
                "budget_env_steps": s9.BUDGET_STEPS,
                "noise": {
                    "repeats": s9.NOISE_REPEATS,
                    "starts": 50,
                    "sigma": "the checkpoint's",
                    "squash run": "tanh(z + sigma * eps)",
                },
                "bootstrap": {"resamples": 10_000, "seed": s9.BOOTSTRAP_SEED},
            },
            "predictions": PREDICTIONS["part2"],
            "checks": {
                "configs": configs,
                "same_first_networks": {str(s): c for s, c in starts.items()},
                "all_start_as_their_twins": all(c["same"] for c in starts.values()),
                "no_squash_action_outside": in_range,
                "update_1_rows_as_stored": all(
                    c["update_1"]["same_rows_as_stored"] for c in clips.values()
                ),
                "twin_noisy_drives_again": recheck,
                "database": database_check(runs_dir, ids, arm),
            },
            **judged,
            "clipping": {
                "twin_update_1": {
                    k: band([c[k] for c in twin_first])
                    for k in ("outside", "outside_steer", "outside_throttle")
                },
                "twin_last_checkpoint": {
                    k: band([c[k] for c in twin_last])
                    for k in ("outside", "outside_steer", "outside_throttle")
                },
                "squash_saturated_over_the_run": {
                    k: band([r["saturated"][k] for r in rows]) for k in ("median", "max", "last")
                },
            },
            "arms": {arm: s9.arm_summary(rows), "twin": twin_summary(ARMS[arm]["twin"])},
            "per_seed": {
                arm: [{k: v for k, v in r.items() if k not in hidden} for r in rows],
            },
            "failure": failure_part2(runs_dir, rows, twin_rows),
            "run_ids": ids,
            "twin_run_ids": sorted(r["run_id"] for r in twin_rows),
            "made_from": [{"git_commit": c and c[:7], "git_dirty": d} for c, d in commits],
        }
    )


def print_part2(numbers: dict[str, Any]) -> None:
    checks = numbers["checks"]
    print(f"start as their twins: {checks['all_start_as_their_twins']}")
    print(f"no squash action outside [-1, 1]: {checks['no_squash_action_outside']}")
    print(f"update 1 rows as stored: {checks['update_1_rows_as_stored']}")
    print(f"twin's noisy drives again: {checks['twin_noisy_drives_again']}")
    print(f"database: {checks['database']}")
    for name, h in numbers["hypotheses"].items():
        print(f"{name}: {h['compares']}: {h['estimate']} {h['ci']} -> supported {h['supported']}")
    for name, d in numbers["descriptive"].items():
        print(f"  {name}: {d['estimate']} {d['ci']} ({d['pairs']} pairs)")
    print(f"clipping: {numbers['clipping']}")
    f = numbers["failure"]
    print(f"failure: seed {f['seed']} unit {f['unit']} {f['track']} {f['exam']}")


# ── part 3: a crash fine that grows (L10.2) ─────────────────────────────────────────────────

FIRST_UPDATE_IGNORED = TIMING_KEYS | {"crash_penalty"}


def first_update_check(path: Path, no_fine: Path, default: Path) -> dict[str, Any]:
    """Update 1 drove with fine 0: its metrics line, episodes line and checkpoint 0 equal the
    no-crash-penalty run's; its practice drives (lengths and endings) equal the default run's."""
    mine, free = RunStore.open(path), RunStore.open(no_fine)

    def line_1(store: RunStore) -> dict[str, Any]:
        first = store.read_metrics()[0]
        return {k: v for k, v in first.items() if k not in FIRST_UPDATE_IGNORED}

    def episodes_1(p: Path) -> dict[str, Any]:
        return next(e for e in _lines(p / "extra" / "episodes.jsonl") if e["unit"] == 1)

    found = first_difference(line_1(free), line_1(mine))
    ours_ep, full_ep = episodes_1(path), episodes_1(default)
    out: dict[str, Any] = {
        "no_fine_twin": no_fine.name,
        "fine_of_update_1": mine.read_metrics()[0]["crash_penalty"],
        "metrics_1_as_no_fine": found is None,
        "difference": found,
        "episodes_1_as_no_fine": episodes_1(no_fine) == ours_ep,
        "checkpoint_0_as_no_fine": mine.load_checkpoint(0).equals(free.load_checkpoint(0)),
        "drives_1_as_default": ours_ep["lengths"] == full_ep["lengths"]
        and ours_ep["status"] == full_ep["status"],
    }
    keys = (
        "metrics_1_as_no_fine",
        "episodes_1_as_no_fine",
        "checkpoint_0_as_no_fine",
        "drives_1_as_default",
    )
    out["same"] = all(out[k] for k in keys) and out["fine_of_update_1"] == 0.0
    return out


def dry_check_grow(runs_dir: Path, updates: int) -> None:
    """Seed 10's grow_crash learner: update 1 against both S9 runs, then the fines it grows to."""
    seed = SEEDS[0]
    free = RunStore.open(twins(runs_dir, "grow_crash", NO_FINE)[seed]).read_metrics()
    full = RunStore.open(twins(runs_dir, "grow_crash")[seed]).read_metrics()
    learner = learner_from_config(resolved(study_config("grow_crash", seed)))
    for k in range(updates):
        got = learner.train_unit().metrics
        if k == 0:
            mine = {x: v for x, v in got.items() if x not in FIRST_UPDATE_IGNORED}
            theirs = {x: free[0][x] for x in mine if x in free[0]}  # the learner's own keys
            found = first_difference(theirs, mine)
            if found is not None or got["crash_penalty"] != 0.0:
                raise SystemExit(f"update 1 differs from the no-fine twin: {found}")
            same_drive = got["mean_length"] == full[0]["mean_length"]
            print(
                f"update 1: equal to the no-fine twin ({len(mine)} numbers); "
                f"same drives as the default twin: {same_drive}"
            )
        else:
            print(
                f"update {k + 1}: fine {got['crash_penalty']:.4f}, mean return "
                f"{got['mean_return']:.2f} (no fine {free[k]['mean_return']:.2f}, default "
                f"{full[k]['mean_return']:.2f}), stalled {got['stalled_share']:.2f}"
            )


def judge_part3(
    rows: list[dict[str, Any]], default_rows: list[dict[str, Any]], free_rows: list[dict]
) -> dict[str, Any]:
    """W4-W6, and the descriptive paired differences against both S9 arms."""
    s9 = script("study_s9")
    learned = [math.isfinite(r["e_fin"]) for r in rows]
    mostly_still = [r["still"]["share"] > 0.5 for r in rows]
    t = s9.paired(s9.measure(rows, "T_exam"), s9.measure(free_rows, "T_exam"))
    p = s9.paired(s9.measure(rows, "P_exam"), s9.measure(free_rows, "P_exam"))
    w6_share = next(r for r in rows if r["seed"] == W6_SEED)["stalled_at_w6"]
    hypotheses = {
        "W4": {
            "compares": "per seed: E_fin reached, and the share of updates with every car "
            "standing still at most 0.5",
            "learned": sum(learned),
            "mostly_still": sum(mostly_still),
            "per_seed": {
                str(r["seed"]): {"e_fin": r["e_fin"], "still_share": r["still"]["share"]}
                for r in rows
            },
            "supported": all(learned) and not any(mostly_still),
        },
        "W5": {
            "compares": "paired T_exam and P_exam at the last checkpoint: grow_crash - "
            "no_crash_penalty; holds unless an interval is below 0",
            "T_exam": t,
            "P_exam": p,
            "supported": t["ci"] is not None
            and p["ci"] is not None
            and t["ci"][1] >= 0
            and p["ci"][1] >= 0,
        },
        "W6": {
            "compares": f"stalled share of seed {W6_SEED}'s update {W6_UNIT}",
            "stalled_share": w6_share,
            "default": 1.0,
            "supported": w6_share is not None and w6_share < 0.5,
        },
    }
    names = ("T_exam", "T_noisy", "P_exam", "P_noisy", "P_rule", "log10_e_fin", "log10_e_lap")
    descriptive = {
        f"{name} vs {arm}": s9.paired(s9.measure(rows, name), s9.measure(other, name))
        for arm, other in (("default", default_rows), (NO_FINE, free_rows))
        for name in names
    }
    return {"hypotheses": hypotheses, "descriptive": descriptive}


def fine_path(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """About 40 points of (unit, E, fine, mean return, stalled share), and the last."""
    keep = metrics[:: max(1, len(metrics) // 40)] + metrics[-1:]
    return [
        {
            "unit": m["unit"],
            "E": m["env_steps_total"],
            "fine": m["crash_penalty"],
            "mean_return": round(m["mean_return"], 4),
            "stalled": m["stalled_share"],
        }
        for m in keep
    ]


def early_updates(path: Path, units: tuple[int, ...] = (1, 3, 6, 12, 60)) -> list[dict]:
    """S9's seed-12 table for one run: mean return, crashed and stalled share at these updates."""
    lines = {m["unit"]: m for m in RunStore.open(path).read_metrics()}
    return [
        {
            "unit": u,
            "fine": lines[u].get("crash_penalty"),
            "mean_return": round(lines[u]["mean_return"], 2),
            "crashed": lines[u]["crashed_share"],
            "stalled": lines[u]["stalled_share"],
        }
        for u in units
        if u in lines
    ]


def analyse_part3(runs_dir: Path, workers: int) -> dict[str, Any]:
    s7, s9 = script("study_s7"), script("study_s9")
    arm = "grow_crash"
    paths = ours(runs_dir, arm)
    default_paths, free_paths = twins(runs_dir, arm), twins(runs_dir, arm, NO_FINE)
    configs = check_configs(runs_dir, (arm,))
    firsts = {
        seed: first_update_check(paths[seed], free_paths[seed], default_paths[seed])
        for seed in SEEDS
    }
    rows = [s9.run_record(paths[s]) for s in SEEDS]
    s9.add_drives(runs_dir, {arm: rows}, workers)
    default_rows = twin_records(runs_dir, arm)
    free_rows = twin_records(runs_dir, arm, NO_FINE)
    recheck = recheck_twin(runs_dir, next(r for r in default_rows if r["seed"] == RECHECK_SEED))
    for r in rows:
        metrics = RunStore.open(paths[r["seed"]]).read_metrics()
        r["fine_path"] = fine_path(metrics)
        at = [m["stalled_share"] for m in metrics if m["unit"] == W6_UNIT]
        r["stalled_at_w6"] = at[0] if at else None
        full = next((m for m in metrics if m["crash_penalty"] >= 5.0), None)
        r["full_fine_from"] = (
            None
            if full is None
            else {
                "unit": full["unit"],
                "E_after": full["env_steps_total"],
            }
        )
    seed12 = {
        arm: early_updates(paths[W6_SEED]),
        "default": early_updates(default_paths[W6_SEED]),
        NO_FINE: early_updates(free_paths[W6_SEED]),
    }
    hidden = ("series", "git_commit", "git_dirty", "exam_wall_clock_s")
    judged = judge_part3(rows, default_rows, free_rows)
    commits = sorted({(r["git_commit"], r["git_dirty"]) for r in rows})
    ids = sorted(r["run_id"] for r in rows)
    still = {
        name: {k: [r["still"][k] for r in group] for k in ("updates", "share")}
        for name, group in ((arm, rows), ("default", default_rows), (NO_FINE, free_rows))
    }
    return s7._finite(
        {
            "design": {
                "arm": arm,
                "changes": ARMS[arm]["changes"],
                "twins": {"study": TWIN_STUDY, "arms": ["default", NO_FINE]},
                "seeds": list(SEEDS),
                "budget_env_steps": s9.BUDGET_STEPS,
                "fine": "C(p) = 5 * min(1, p / 0.3), p = E before the update / 10 M",
                "noise": {"repeats": s9.NOISE_REPEATS, "starts": 50, "sigma": "the checkpoint's"},
                "bootstrap": {"resamples": 10_000, "seed": s9.BOOTSTRAP_SEED},
            },
            "predictions": PREDICTIONS["part3"],
            "checks": {
                "configs": configs,
                "first_update": {str(s): c for s, c in firsts.items()},
                "all_first_updates_as_no_fine": all(c["same"] for c in firsts.values()),
                "twin_noisy_drives_again": recheck,
                "database": database_check(runs_dir, ids, arm),
            },
            **judged,
            "standing_still": still,
            "seed_12": seed12,
            "arms": {
                arm: s9.arm_summary(rows),
                "default": twin_summary("default"),
                NO_FINE: twin_summary(NO_FINE),
            },
            "per_seed": {
                arm: [{k: v for k, v in r.items() if k not in hidden} for r in rows],
            },
            "failure": failure(runs_dir, rows, default_rows),
            "run_ids": ids,
            "twin_run_ids": sorted(r["run_id"] for r in default_rows + free_rows),
            "made_from": [{"git_commit": c and c[:7], "git_dirty": d} for c, d in commits],
        }
    )


def print_part3(numbers: dict[str, Any]) -> None:
    checks = numbers["checks"]
    print(f"first updates as the no-fine twin: {checks['all_first_updates_as_no_fine']}")
    print(f"twin's noisy drives again: {checks['twin_noisy_drives_again']}")
    print(f"database: {checks['database']}")
    for name, h in numbers["hypotheses"].items():
        shown = {k: v for k, v in h.items() if k not in ("per_seed", "compares")}
        print(f"{name}: {h['compares']}: {shown}")
    for name, d in numbers["descriptive"].items():
        print(f"  {name}: {d['estimate']} {d['ci']} ({d['pairs']} pairs)")
    print(f"standing still: {numbers['standing_still']}")
    for name, table in numbers["seed_12"].items():
        print(f"  seed 12 {name}: {table}")
    f = numbers["failure"]
    print(f"failure: seed {f['seed']} unit {f['unit']} T {f['T']} noisy {f['T_noisy']}")


def draw_part3(made: dict[str, Any], out: Path) -> None:
    """Left: the share of updates with every car standing still, per seed and arm. Right: the
    exam's T at the last checkpoint, per seed and arm."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    numbers = made["part3"]
    arms = ("default", "grow_crash", NO_FINE)
    labels = ("fine 5 (S9 default)", "fine grows 0 -> 5", "no fine (S9)")
    stored = json.loads((ROOT / "docs" / "studies" / "S9_results.json").read_text("utf-8"))
    t_of = {
        "grow_crash": [r["last"]["T"] for r in numbers["per_seed"]["grow_crash"]],
        "default": [r["last"]["T"] for r in stored["per_seed"]["default"]],
        NO_FINE: [r["last"]["T"] for r in stored["per_seed"][NO_FINE]],
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for i, arm in enumerate(arms):
        x = np.full(len(SEEDS), i) + np.linspace(-0.2, 0.2, len(SEEDS))
        left.scatter(x, numbers["standing_still"][arm]["share"], s=18)
        right.scatter(x, t_of[arm], s=18)
    for ax, title in (
        (left, "share of updates with every car standing still"),
        (right, "exam T at the last checkpoint"),
    ):
        ax.set_xticks(range(len(arms)), labels, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(-0.05, 1.05)
    fig.suptitle("S9b part 3: a crash fine that grows (seeds 10-19, 10 M steps)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "S9b_part3.png", dpi=120)
    plt.close(fig)


# ── part 4: a bonus for finishing sooner (L10.4) ────────────────────────────────────────────


def last_unit_before_finish(metrics: list[dict[str, Any]]) -> int:
    """K: the last update in which no practice drive finished (0 if update 1 had a finish)."""
    k = 0
    for line in metrics:
        if line["finished_share"] > 0:
            break
        k = line["unit"]
    return k


def dry_check_bonus(runs_dir: Path, updates: int) -> None:
    """Seed 10's finish_bonus learner: its first updates equal the gamma_0999 twin's (no car of
    seed 10's twin finishes that early)."""
    seed = SEEDS[0]
    twin = RunStore.open(twins(runs_dir, "finish_bonus")[seed]).read_metrics()
    k = last_unit_before_finish(twin)
    learner = learner_from_config(resolved(study_config("finish_bonus", seed)))
    for line in twin[: min(updates, k)]:
        got = learner.train_unit().metrics
        shared = {x: line[x] for x in got if x in line}
        found = first_difference(shared, got)
        if found is not None or set(got) - set(line):
            raise SystemExit(f"update {line['unit']} differs from the twin: {found}")
        print(f"update {line['unit']}: equal to the twin ({len(shared)} numbers)")
    print(f"the twin's first finish is in update {k + 1}")


def judge_part4(
    rows: list[dict[str, Any]], twin_rows: list[dict[str, Any]], expert_e_in: float
) -> dict[str, Any]:
    """R3-R5, and the descriptive paired differences, finish_bonus - twin."""
    s9 = script("study_s9")
    mine, base = s9.measure(rows, "L_noisy"), s9.measure(twin_rows, "L_noisy")
    both = [m < s9.NO_LAP_S and b < s9.NO_LAP_S for m, b in zip(mine, base, strict=True)]
    lap = s9.paired(
        [m if d else None for m, d in zip(mine, both, strict=True)],
        [b if d else None for b, d in zip(base, both, strict=True)],
    )
    noisy = [r["last"]["noisy"] for r in rows if r["last"]["noisy"]["e_in"] is not None]
    out_in_out = [
        r["seed"]
        for r in rows
        if r["last"]["noisy"]["e_in"] is not None
        and r["last"]["noisy"]["e_wide"] > 0
        and r["last"]["noisy"]["e_exit"] > 0
        and r["last"]["noisy"]["e_in"] > expert_e_in
    ]
    e_in = s9.paired(s9.measure(rows, "e_in"), s9.measure(twin_rows, "e_in"))
    hypotheses = {
        "R3": {
            "compares": "paired noisy lap time L at the last checkpoint, finish_bonus - twin, "
            "over the seeds where both finish (S9's rule)",
            **lap,
            "supported": lap["ci"] is not None and lap["ci"][1] < 0,
        },
        "R4": {
            "compares": "finishing runs whose noisy driver drives wide, inside (deeper than the "
            "expert), wide at the last checkpoint",
            "finishing_seeds": len(noisy),
            "out_in_out_seeds": out_in_out,
            "expert_e_in": expert_e_in,
            "supported": not out_in_out,
        },
        "R5": {
            "compares": "paired e_in of the noisy driver at the last checkpoint: finish_bonus - "
            "twin",
            **e_in,
            "supported": e_in["ci"] is not None and e_in["ci"][0] > 0,
        },
    }
    names = (
        "T_exam",
        "T_noisy",
        "P_exam",
        "P_noisy",
        "P_rule",
        "L_noisy",
        "log10_e_fin",
        "log10_e_lap",
        "off_centre",
    )
    descriptive = {
        name: s9.paired(s9.measure(rows, name), s9.measure(twin_rows, name)) for name in names
    }
    descriptive["L_exam"] = s9.paired(
        [r["last"]["L"] for r in rows], [r["last"]["L"] for r in twin_rows]
    )
    side = {
        "left": sum(n["side"] > 1 for n in noisy),
        "right": sum(n["side"] < -1 for n in noisy),
    }
    return {"hypotheses": hypotheses, "descriptive": descriptive, "sides": side}


def analyse_part4(runs_dir: Path, workers: int) -> dict[str, Any]:
    s7, s9 = script("study_s7"), script("study_s9")
    arm = "finish_bonus"
    paths, twin_paths = ours(runs_dir, arm), twins(runs_dir, arm)
    configs = check_configs(runs_dir, (arm,))
    checks = {}
    for seed in SEEDS:
        k = last_unit_before_finish(RunStore.open(twin_paths[seed]).read_metrics())
        checks[seed] = twin_check(paths[seed], twin_paths[seed], 0, 0.0, k)
    rows = [s9.run_record(paths[s]) for s in SEEDS]
    s9.add_drives(runs_dir, {arm: rows}, workers)
    twin_rows = twin_records(runs_dir, arm)
    recheck = recheck_twin(runs_dir, next(r for r in twin_rows if r["seed"] == RECHECK_SEED))
    stored = json.loads((ROOT / "docs" / "studies" / "S9_results.json").read_text("utf-8"))
    expert_e_in = float(stored["expert_line"]["e_in"])
    for r in rows:
        metrics = RunStore.open(paths[r["seed"]]).read_metrics()
        first = next((m for m in metrics if m["finished_share"] > 0), None)
        r["first_finish"] = (
            None
            if first is None
            else {
                "unit": first["unit"],
                "E": first["env_steps_total"],
            }
        )
    hidden = ("series", "git_commit", "git_dirty", "exam_wall_clock_s")
    judged = judge_part4(rows, twin_rows, expert_e_in)
    commits = sorted({(r["git_commit"], r["git_dirty"]) for r in rows})
    ids = sorted(r["run_id"] for r in rows)
    return s7._finite(
        {
            "design": {
                "arm": arm,
                "changes": ARMS[arm]["changes"],
                "twin": {"study": TWIN_STUDY, "arm": ARMS[arm]["twin"]},
                "seeds": list(SEEDS),
                "budget_env_steps": s9.BUDGET_STEPS,
                "bonus": "beta k n L (1 - t / T) = 146.2 (1 - t / 92) on train_loop_01",
                "noise": {"repeats": s9.NOISE_REPEATS, "starts": 50, "sigma": "the checkpoint's"},
                "bootstrap": {"resamples": 10_000, "seed": s9.BOOTSTRAP_SEED},
            },
            "predictions": PREDICTIONS["part4"],
            "checks": {
                "configs": configs,
                "twins_equal_before_the_first_finish": {str(s): c for s, c in checks.items()},
                "all_twins_equal": all(c["same"] for c in checks.values()),
                "twin_noisy_drives_again": recheck,
                "database": database_check(runs_dir, ids, arm),
            },
            **judged,
            "arms": {arm: s9.arm_summary(rows), "twin": twin_summary(ARMS[arm]["twin"])},
            "per_seed": {
                arm: [{k: v for k, v in r.items() if k not in hidden} for r in rows],
            },
            "failure": failure(runs_dir, rows, twin_rows),
            "run_ids": ids,
            "twin_run_ids": sorted(r["run_id"] for r in twin_rows),
            "made_from": [{"git_commit": c and c[:7], "git_dirty": d} for c, d in commits],
        }
    )


def print_part4(numbers: dict[str, Any]) -> None:
    checks = numbers["checks"]
    print(f"twins equal before the first finish: {checks['all_twins_equal']}")
    print(f"twin's noisy drives again: {checks['twin_noisy_drives_again']}")
    print(f"database: {checks['database']}")
    for name, h in numbers["hypotheses"].items():
        shown = {k: v for k, v in h.items() if k != "compares"}
        print(f"{name}: {h['compares']}: {shown}")
    for name, d in numbers["descriptive"].items():
        print(f"  {name}: {d['estimate']} {d['ci']} ({d['pairs']} pairs)")
    print(f"sides: {numbers['sides']}")
    f = numbers["failure"]
    print(f"failure: seed {f['seed']} unit {f['unit']} T {f['T']} noisy {f['T_noisy']}")


def draw_part4(made: dict[str, Any], out: Path) -> None:
    """The noisy driver's lap time and its inside offset e_in at the last checkpoint, each seed
    with its twin (gamma 0.999 without the bonus)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    numbers = made["part4"]
    stored = json.loads((ROOT / "docs" / "studies" / "S9_results.json").read_text("utf-8"))
    twin = {r["seed"]: r for r in stored["per_seed"]["gamma_0999"]}
    rows = numbers["per_seed"]["finish_bonus"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for r in rows:
        t = twin[r["seed"]]
        left.plot([0, 1], [t["last"]["noisy"]["L"], r["last"]["noisy"]["L"]], "o-", ms=4)
        if r["last"]["noisy"]["e_in"] is not None and t["last"]["noisy"]["e_in"] is not None:
            right.plot([0, 1], [t["last"]["noisy"]["e_in"], r["last"]["noisy"]["e_in"]], "o-")
    right.axhline(numbers["hypotheses"]["R4"]["expert_e_in"], color="grey", ls="--", lw=1)
    for ax, title in (
        (left, "noisy lap time L, s (92 = no finish)"),
        (right, "inside offset at the apex e_in, m (dashed: expert)"),
    ):
        ax.set_xticks([0, 1], ["gamma 0.999 (S9)", "+ finish bonus"], fontsize=8)
        ax.set_title(title, fontsize=9)
    fig.suptitle("S9b part 4: a bonus for finishing sooner (seeds 10-19, 10 M steps)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "S9b_part4.png", dpi=120)
    plt.close(fig)


def _shrink_settings():
    from neurodrive.learn.rl.reinforce import NoiseShrink

    return NoiseShrink(**SHRINK, budget_env_steps=script("study_s9").BUDGET_STEPS)


def write_results(part: str, numbers: dict[str, Any]) -> dict[str, Any]:
    """Put ``part``'s numbers into S9b_results.json, keeping the other parts."""
    made = json.loads(RESULTS_FILE.read_text("utf-8")) if RESULTS_FILE.exists() else {}
    made = {**made, "study": STUDY, part: numbers}
    text = json.dumps(made, indent=1, sort_keys=True) + "\n"
    RESULTS_FILE.write_text(text, encoding="utf-8", newline="\n")  # the committed bytes
    return made


def print_part1(numbers: dict[str, Any]) -> None:
    checks = numbers["checks"]
    print(f"twins equal before the shrink: {checks['all_twins_equal']}")
    for seed, c in checks["twins_equal_before_the_shrink"].items():
        print(
            f"  seed {seed}: up to unit {c['last_equal_unit']} ({c['compared']}) same {c['same']}"
        )
    print(f"twin's noisy drives again: {checks['twin_noisy_drives_again']}")
    for name, h in numbers["hypotheses"].items():
        est = h.get("estimate", h.get("seeds_within"))
        print(f"{name}: {h['compares']}: {est} {h.get('ci', '')} -> supported {h['supported']}")
    for name, d in numbers["descriptive"].items():
        print(f"  {name}: {d['estimate']} {d['ci']} ({d['pairs']} pairs)")
    f = numbers["failure"]
    print(f"failure: seed {f['seed']} unit {f['unit']} T {f['T']} noisy {f['T_noisy']}")


# ── figures ─────────────────────────────────────────────────────────────────────────────────


def draw_part1(made: dict[str, Any], out: Path) -> None:
    """S9b_shrink.png: every seed's exam T and noisy T, twin and shrink; S9b_sigma.png: sigma
    against the ceiling over the run, one line per seed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_style = script("study_s9_figures")
    ink, ink_2, muted, ppo = fig_style.INK, fig_style.INK_2, fig_style.MUTED, fig_style.PPO
    numbers = made["part1"]
    s9 = json.loads((ROOT / "docs" / "studies" / "S9_results.json").read_text("utf-8"))
    twin_rows = {r["seed"]: r for r in s9["per_seed"]["default"]}
    rows = numbers["per_seed"]["shrink"]
    names = [f"seed {r['seed']}" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (title, which) in zip(
        axes, (("S9 default (twin)", "twin"), ("with the shrinking noise", "shrink")), strict=True
    ):
        for i, r in enumerate(rows):
            row = twin_rows[r["seed"]] if which == "twin" else r
            y = len(rows) - 1 - i
            exam, noisy = row["last"]["T"], row["last"]["noisy"]["T"]
            ax.plot([exam, noisy], [y, y], color=muted, linewidth=2, zorder=2)
            ax.scatter(
                noisy, y, s=46, color=ppo, edgecolor="white", linewidth=1.2, zorder=3,
                label="with its own noise" if i == 0 else None,
            )  # fmt: skip
            ax.scatter(
                exam, y, s=46, color="white", edgecolor=ink, linewidth=1.5, zorder=4,
                label="Driving Exam (no noise)" if i == 0 else None,
            )  # fmt: skip
        ax.set_xlim(-0.04, 1.04)
        fig_style._rows(ax, names, title, "share of training-loop drives finished, T")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower right", ncols=2, fontsize=8)
    note = "Last checkpoint. Noise: 5 seeded repeats. A ring alone: both drivers have the same T."
    fig.text(0.01, 0.02, note, color=ink_2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "S9b_shrink.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for r in rows:
        path = r["sigma_path"]
        e = [p["E"] / 1e6 for p in path]
        ax.plot(e, [p["std"][1] for p in path], color=ppo, linewidth=1, alpha=0.6)
        ax.plot(e, [p["std"][0] for p in path], color=muted, linewidth=1, alpha=0.8)
    path = rows[0]["sigma_path"]
    ax.plot(
        [p["E"] / 1e6 for p in path], [p["range"][1] for p in path], color=ink, linewidth=1.6,
        linestyle="--", label="ceiling",
    )  # fmt: skip
    ax.plot([], [], color=ppo, label="throttle σ, per seed")
    ax.plot([], [], color=muted, label="steering σ, per seed")
    ax.set_yscale("log")
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("σ")
    ax.grid(color=fig_style.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("The learned noise under the shrinking ceiling", loc="left", color=ink)
    fig.tight_layout()
    fig.savefig(out / "S9b_sigma.png", dpi=150)
    plt.close(fig)


def draw_part2(made: dict[str, Any], out: Path) -> None:
    """S9b_squash.png: per seed, E_fin on log10 and the noisy lap time, twin and squash."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_style = script("study_s9_figures")
    ink, ink_2, muted, ppo = fig_style.INK, fig_style.INK_2, fig_style.MUTED, fig_style.PPO
    numbers = made["part2"]
    s9 = json.loads((ROOT / "docs" / "studies" / "S9_results.json").read_text("utf-8"))
    twin_rows = {r["seed"]: r for r in s9["per_seed"]["default"]}
    rows = numbers["per_seed"]["squash"]
    names = [f"seed {r['seed']}" for r in rows]
    never = math.log10(10 * script("study_s9").BUDGET_STEPS)

    def log_e(value: Any) -> float:
        return never if value is None or not math.isfinite(value) else math.log10(value)

    panels = (
        ("first update where 90 % of practice drives finish", "log10 environment steps (8 = never)",
         lambda r: log_e(r["e_fin"])),
        ("noisy lap time, last checkpoint", "seconds (92 = no lap)",
         lambda r: r["last"]["noisy"]["L"]),
    )  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (title, xlabel, value) in zip(axes, panels, strict=True):
        for i, r in enumerate(rows):
            y = len(rows) - 1 - i
            twin, mine = value(twin_rows[r["seed"]]), value(r)
            ax.plot([twin, mine], [y, y], color=muted, linewidth=2, zorder=2)
            ax.scatter(
                twin, y, s=46, color="white", edgecolor=ink, linewidth=1.5, zorder=3,
                label="S9 default (twin)" if i == 0 else None,
            )  # fmt: skip
            ax.scatter(
                mine, y, s=46, color=ppo, edgecolor="white", linewidth=1.2, zorder=4,
                label="squashed noise" if i == 0 else None,
            )  # fmt: skip
        fig_style._rows(ax, names, title, xlabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower right", ncols=2, fontsize=8)
    note = "Same seed, same first network. Noisy laps: 5 seeded repeats of the exam's starts."
    fig.text(0.01, 0.02, note, color=ink_2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "S9b_squash.png", dpi=150)
    plt.close(fig)


ANALYSES = {f"part{k}": f"analyse_part{k}" for k in (1, 2, 3, 4)}
PRINTS = {f"part{k}": f"print_part{k}" for k in (1, 2, 3, 4)}
DRAWS = {f"part{k}": f"draw_part{k}" for k in (1, 2, 3, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", default="part1", choices=sorted(PARTS))
    parser.add_argument("--dry-check", action="store_true", help="3 updates against the twin")
    parser.add_argument("--train", action="store_true", help="make the missing runs first")
    parser.add_argument("--only-train", action="store_true", help="skip the analysis")
    parser.add_argument("--workers", type=int, default=10, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the JSON")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.dry_check:
        dry_check(runs_dir, args.part)
        return
    if args.train:
        train(runs_dir, args.workers, tuple(PARTS[args.part]))
    if args.only_train:
        return
    if args.only_figures:
        made = json.loads(RESULTS_FILE.read_text("utf-8"))
    else:
        numbers = globals()[ANALYSES[args.part]](runs_dir, args.workers)
        made = write_results(args.part, numbers)
        globals()[PRINTS[args.part]](numbers)
    if args.figures or args.only_figures:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        globals()[DRAWS[args.part]](made, FIGURES_DIR)


if __name__ == "__main__":
    main()
