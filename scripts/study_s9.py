"""Study S9: reward, discount and entropy in PPO; RL against evolution and imitation; the racing
line.

Run from the repository root:

    uv run python scripts/study_s9.py --train --only-train --workers 11   # make the runs (hours)
    uv run python scripts/study_s9.py                                     # analyse them (numbers)
    uv run --with matplotlib python scripts/study_s9.py --figures         # also draw the figures
    uv run --with matplotlib python scripts/study_s9.py --only-figures    # redraw from the JSON

Design and hypotheses: the task 10.9 Brief and ADR-087, written before any S9 run; the write-up is
docs/studies/S9.md.

Seven PPO arms, each configs/ppo.yaml with exactly one setting changed, 10 M environment steps,
seeds 10-19: ``default``; the discount (``gamma_095``, ``gamma_0999``); the entropy bonus
(``entropy_0003``, ``entropy_001``); the reward (``no_crash_penalty``: C = 0; ``centring``:
b = 0.01 per metre off the centreline per step). Runs carry ``"study": "S9"`` and the tag
``s9-<arm>-s<seed>``. The baselines are made again for S9. The other methods are **Study S7's
runs**, the same seeds, reused: imitation and DAgger whole, the GA and random search read at
10 M steps (beside PPO) and at their full 40 M (for reference).

Per run: every examined checkpoint as Compare methods reads it; E_lap (environment steps at the
first checkpoint that finishes all 10 training starts, never = 10 x the budget); the checkpoint
chosen on the training track and the last one. For PPO also E_fin (environment steps at the first
update in which at least 90 % of the noisy training drives finish; it does not depend on the
reward) and both checkpoints driven again **with their learned noise**: the exam's 50 starts, 5
seeded repeats. That is not the Driving Exam: the exam drives the mean action (exam v1) and stays
the only cross-method yardstick; the noisy numbers stand in their own columns. On the training
loop the finished drives' line is measured (``experiment/racing_line.py``).

PPO arms are paired by seed with ``default`` (the same initial networks); methods are unpaired;
bootstrap 95 % intervals, 10 000 resamples, seed 2026. The failure is picked by a rule written
before the runs (:func:`pick_failure`). Numbers go to docs/studies/S9_results.json (the same bytes
on every analysis of the same runs), pictures to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core, so a BLAS library spreading a
# single process over every core would only make them fight. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import Future, ProcessPoolExecutor  # noqa: E402
from contextlib import closing  # noqa: E402
from dataclasses import replace  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from numpy.typing import ArrayLike  # noqa: E402

from neurodrive.core.nn.network import Network  # noqa: E402
from neurodrive.core.rng import Rng, child_rng, make_rng  # noqa: E402
from neurodrive.env.experts import ScriptedExpert  # noqa: E402
from neurodrive.env.policies import MLPPolicy, Policy  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment.baselines import make_baselines  # noqa: E402
from neurodrive.experiment.compare import (  # noqa: E402
    BUDGETS,
    Checkpoint,
    RunSeries,
    run_series,
    select_checkpoint,
    selection_steps,
    step_hold_curve,
)
from neurodrive.experiment.config import load_config, parse_config, resolved  # noqa: E402
from neurodrive.experiment.db import DB_NAME, connect, run_folders, runs_of_study  # noqa: E402
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, EXAM_V1, ExamSpec, exam_track  # noqa: E402
from neurodrive.experiment.racing_line import (  # noqa: E402
    bend_offsets,
    bends,
    drive_offsets,
    racing_line_summary,
)
from neurodrive.experiment.rl_view import checkpoint_critic  # noqa: E402
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    train_ppo_run,
)
from neurodrive.experiment.stats import summarise  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.rl.actor_critic import critic_values  # noqa: E402
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy  # noqa: E402
from neurodrive.learn.supervised.dagger import ExpertLabelled  # noqa: E402
from neurodrive.learn.supervised.demos import driven_steps  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S9_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
PPO_YAML = ROOT / "configs" / "ppo.yaml"

STUDY = "S9"
REFERENCE_STUDY = "S7"
SEEDS = tuple(range(10, 20))  # S7's seeds; fresh for PPO (the 10.7 check used 0-4, its pilot 91-92)
RANDOM_SEEDS = tuple(range(10))  # the random-network baseline, as in every study
BUDGET_STEPS = 10_000_000
REFERENCE_BUDGET_STEPS = 40_000_000  # S7's budget for the GA and random search
BOOTSTRAP_SEED = 2026
INF = math.inf
NEVER_LOG = math.log10(10 * BUDGET_STEPS)  # log10 steps of a run that never gets there: 8.0
FINISHING = 0.9  # E_fin: the share of an update's noisy training drives that must finish
NO_LAP_S = 92.0  # L when no drive finished: the 2-lap time limit
NOISE_REPEATS = 5  # seeded noisy repeats of the exam's 50 starts
LAST_UPDATES = 20  # how training ended: shares over the last 20 updates
EARLY_UPDATES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 20, 40, 60)  # kept, to see how runs get stuck
STALL_STEPS = 60  # the stall rule is first checked after 2 s at 30 steps a second
MIN_PAIRS = 3  # fewer pairs than this: not testable
FPS = 30  # physics steps per second
MOMENTS = (("one_second_before", FPS), ("half_second_before", FPS // 2), ("last_step", 1))
TRAINING_TRACK = EXAM_V1.tracks[0]

# arm -> its one difference from configs/ppo.yaml (dotted keys)
ARMS: dict[str, dict[str, Any]] = {
    "default": {},
    "gamma_095": {"returns.gamma": 0.95},
    "gamma_0999": {"returns.gamma": 0.999},
    "entropy_0003": {"ppo.entropy_coef": 0.003},
    "entropy_001": {"ppo.entropy_coef": 0.01},
    "no_crash_penalty": {"reward.crash_penalty": 0.0},
    "centring": {"reward.centre_penalty": 0.01},
}
BUDGET_CHANGES = {"budget.units": None, "budget.env_steps": BUDGET_STEPS}
REFERENCE_ARMS = ("imitation", "dagger", "ga", "random_search")


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path (scripts/ is not a package): S7's
    statistics helpers and S7 follow-up's drive helpers are reused unchanged."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tag_of(arm: str, seed: int) -> str:
    return f"s9-{arm}-s{seed}"


def arm_of(tag: str, study: str | None) -> str | None:
    """The PPO arm of a run with ``tag`` made for ``study`` (None for anything else)."""
    if study != STUDY:
        return None
    for arm in ARMS:
        prefix = f"s9-{arm}-s"
        if tag.startswith(prefix) and tag[len(prefix) :].isdigit():
            return arm
    return None


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_config(arm: str, seed: int):
    """The config of ``arm`` for ``seed``: configs/ppo.yaml with the study's budget and exactly
    the arm's change, tagged as :func:`tag_of` says."""
    data = resolved(load_config(PPO_YAML))
    for key, value in {**BUDGET_CHANGES, **ARMS[arm]}.items():
        section, last = key.split(".")
        data[section][last] = value
    return parse_config(data, seed=seed, tag=tag_of(arm, seed))


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S9 run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def _train_job(job: tuple[str, int, str, str]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, runs_dir = job
    unfinished = [
        p for s, p in study_runs(Path(runs_dir)).get(tag_of(arm, seed), []) if s != "completed"
    ]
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
        f"{last['wall_clock_s'] / 60:.1f} min training",
        flush=True,
    )
    return store.path.name


def _baselines_job(runs_dir: str) -> list[str]:
    runs = make_baselines(runs_dir, seeds=RANDOM_SEEDS, study=STUDY)
    return [r.store.path.name for r in runs]


def _failed(job: tuple[str, int, str, str], future: Future[str]) -> bool:
    """Wait for ``job``; print its error if it failed."""
    error = future.exception()
    if error is not None:
        print(f"FAILED {job[0]} seed {job[1]}: {error!r}", flush=True)
    return error is not None


def train(runs_dir: Path, workers: int, arms: tuple[str, ...]) -> None:
    """Make the missing runs (and finish killed ones), several processes side by side. Every run
    depends only on its own config and seed, so running them together changes no number, only the
    wall-clock times."""
    found = study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = [
        (arm, seed, f"{when}-ppo-s9-{arm}", str(runs_dir))
        for seed in SEEDS  # seed-major: the arms of a seed run under the same load
        for arm in ARMS
        if arm in arms and not any(s == "completed" for s, _ in found.get(tag_of(arm, seed), []))
    ]
    have_baselines = any(
        s == "completed" and arm_of(tag, STUDY) is None
        for tag, runs in found.items()
        for s, _ in runs
    )
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs to make with {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        baselines = None if have_baselines else pool.submit(_baselines_job, str(runs_dir))
        trained = [(job, pool.submit(_train_job, job)) for job in jobs]
        # One failed run must not cancel the runs still waiting (``pool.map`` would): note it,
        # let the others finish, and stop at the end.
        failed = [job for job, future in trained if _failed(job, future)]
        if baselines is not None:
            print(f"baselines: {len(baselines.result())} runs", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} runs failed; run --train again to finish them")
    print(f"{datetime.now():%H:%M:%S} training done", flush=True)


# ── reading the runs ────────────────────────────────────────────────────────────────────────


def find_runs(runs_dir: Path) -> dict[str, Any]:
    """S9's PPO runs and baselines. Stops with a message when one is missing, unfinished or
    repeated. Any other run is ignored."""
    arms: dict[str, dict[int, list[Path]]] = {a: {} for a in ARMS}
    baselines: dict[str, dict[Any, list[Path]]] = {}
    for path in run_folders(runs_dir):
        store = RunStore.open(path)
        meta = store.read_meta()
        if meta.get("study") != STUDY:
            continue
        if meta["status"] != "completed":
            raise SystemExit(f"{path.name} is {meta['status']}; finish it (--train) first")
        seed = store.read_config().get("seed")
        arm = arm_of(meta.get("tag", ""), STUDY)
        if arm is not None:
            arms[arm].setdefault(seed, []).append(path)
        else:
            baselines.setdefault(meta["method"], {}).setdefault(seed, []).append(path)
    for arm, by_seed in arms.items():
        if set(by_seed) != set(SEEDS) or any(len(p) > 1 for p in by_seed.values()):
            raise SystemExit(f"S9 needs exactly one {arm} run for each of seeds {list(SEEDS)}")
    wanted = {"random_network": set(RANDOM_SEEDS), "hand_neuron": {None}, "scripted_expert": {None}}
    for method, seeds in wanted.items():
        got = baselines.get(method, {})
        if set(got) != seeds or any(len(p) > 1 for p in got.values()):
            raise SystemExit(f"S9 needs exactly one {method} baseline for each seed")
    return {
        "arms": {a: {s: p[0] for s, p in sorted(by.items())} for a, by in arms.items()},
        "baselines": {m: {s: p[0] for s, p in by.items()} for m, by in baselines.items()},
    }


def up_to(series: RunSeries, env_steps: float) -> RunSeries:
    """``series`` as if its run had been stopped after ``env_steps``: only the checkpoints saved
    by then. (The GA and random search save and examine every new best, so the last of these is
    the best network they had at that moment.)"""
    kept = tuple(c for c in series.checkpoints if c.budget["env_steps"] <= env_steps)
    return replace(series, checkpoints=kept)


def experience(c: Checkpoint) -> float:
    """X = E + D (S7): every car-step the training had read by this checkpoint."""
    return c.budget["env_steps"] + c.budget["demo_frames"]


def x_lap(series: RunSeries) -> float:
    """X at the first examined checkpoint with T = 1, or infinity. For PPO, the GA and random
    search, which use no demonstrations, this is E_lap."""
    for c in series.checkpoints:  # in unit order
        if c.exam["training_completion"] >= 1.0:
            return experience(c)
    return INF


def e_fin(metrics: list[dict[str, Any]], share: float = FINISHING) -> float:
    """E at the first update in which at least ``share`` of the noisy training drives finished
    both laps, or infinity. Finishing does not depend on the reward, so arms with different
    rewards can be compared on it."""
    for line in metrics:
        if line["finished_share"] >= share:
            return float(line["env_steps_total"])
    return INF


def log_steps(value: float) -> float:
    """log10 of a step count; "never" counts as 10 x the budget (8.0)."""
    return NEVER_LOG if math.isinf(value) else math.log10(value)


def checkpoint_std(metrics: list[dict[str, Any]], unit: int) -> list[float]:
    """The policy's spread [steer, throttle] that goes with checkpoint ``unit``: the sigma that
    drove update ``unit`` (checkpoint 0 is the network that also drove update 1)."""
    line = next(m for m in metrics if m["unit"] == max(1, unit))
    return [float(s) for s in line["std"]]


def checkpoint_record(store: RunStore, c: Checkpoint) -> dict[str, Any]:
    """One examined checkpoint: its unit, budgets and exam numbers."""
    details = script("study_s7").card_details(store, c.unit)
    lap = details["training_lap_s"]
    return {
        "unit": c.unit,
        "T": c.exam["training_completion"],
        "training_progress": c.exam["training_progress"],
        "P": c.exam["heldout_progress"],
        "C": c.exam["heldout_completion"],
        "E": c.budget["env_steps"],
        "X": experience(c),
        "L": NO_LAP_S if lap is None else float(lap),
        "tracks": details["tracks"],
    }


def run_record(path: Path, budget: float = INF) -> dict[str, Any]:
    """What one run did within ``budget`` environment steps: the rule's and the last checkpoint,
    X_lap, the selection steps; for PPO also E_fin, the sigmas and how training ended."""
    store = RunStore.open(path)
    whole = run_series(store)
    if whole is None:
        raise SystemExit(f"{path.name} has no exam card")
    series = up_to(whole, budget)
    meta = store.read_meta()
    out = {
        "run_id": series.run_id,
        "seed": series.seed,
        "series": series,
        "rule": checkpoint_record(store, select_checkpoint(series, "training")),
        "last": checkpoint_record(store, select_checkpoint(series, "last")),
        "x_lap": x_lap(series),
        "exams": len(series.checkpoints),
        "selection_steps": selection_steps(series, "training"),
        "exam_wall_clock_s": meta.get("exam_wall_clock_s"),
        "git_commit": meta.get("git_commit"),
        "git_dirty": meta.get("git_dirty"),
    }
    if series.method == "ppo":
        metrics = store.read_metrics()
        end = metrics[-LAST_UPDATES:]
        out["e_fin"] = e_fin(metrics)
        out["units"] = len(metrics)
        out["total"] = {b: float(whole.run_total()[b]) for b in BUDGETS}
        out["end"] = {
            k: float(np.mean([m[k] for m in end]))
            for k in ("finished_share", "crashed_share", "stalled_share", "mean_length")
        }
        out["still"] = standing_still(metrics)
        out["early_updates"] = [
            {k: m[k] for k in ("unit", "mean_return", "crashed_share", "stalled_share")}
            for m in metrics
            if m["unit"] in EARLY_UPDATES
        ]
        for at in ("rule", "last"):
            out[at]["std"] = checkpoint_std(metrics, out[at]["unit"])
    return out


def standing_still(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """The updates in which no car got going: every practice drive was ended as stalled at the
    first moment the stall rule is checked (2 s). How many there were, their share of all the
    updates, and E at the last of them (0 if there were none)."""
    still = [m for m in metrics if m["stalled_share"] == 1 and m["mean_length"] == STALL_STEPS]
    return {
        "updates": len(still),
        "share": len(still) / len(metrics),
        "last_E": still[-1]["env_steps_total"] if still else 0,
    }


# ── driving with and without the noise ──────────────────────────────────────────────────────


class NoisyDriver:
    """The policy as it trained: the checkpoint's network gives the mean action, each action
    gets sigma times a seeded draw from N(0, 1) on top and is clipped to [-1, 1]. This is not the
    Driving Exam's driver, which is the mean alone (EXPERIMENT_PROTOCOL section 3)."""

    def __init__(self, network: Network, std: ArrayLike, rng: Rng) -> None:
        self.policy = GaussianPolicy(network, np.log(np.asarray(std, dtype=np.float64)), rng=rng)

    def act(self, observations: np.ndarray) -> np.ndarray:
        return np.clip(self.policy.act(observations), -1.0, 1.0)


def noise_rng(seed: int, unit: int, repeat: int, track: str) -> Rng:
    """The generator of one noisy drive: fixed by the run's seed, the unit, repeat and track."""
    return child_rng(make_rng(seed), f"s9-noise-{unit}-{repeat}-{track}")


def load_track(name: str) -> Track:
    return Track.from_json(DEFAULT_TRACKS_DIR / f"{name}.json")


def line_of(track: Track, episodes: list[dict[str, Any]], rec: Any) -> dict[str, Any]:
    """The line of the finished drives of one recording: every bend pass and every |e|."""
    found = bends(track)
    passes: list[dict[str, Any]] = []
    offsets = []
    for car, episode in enumerate(episodes):
        if not episode["completed"]:
            continue
        n = int(rec.alive[:, car].sum()) + 1
        d, e = drive_offsets(
            track, rec.x[:n, car], rec.y[:n, car], rec.progress[:n, car], rec.start_s0[car]
        )
        passes += bend_offsets(d, e, track.length, found)
        offsets.append(e)
    return {"passes": passes, "offsets": offsets, "n_bends": len(found)}


def line_numbers(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """Medians over every pass, and the mean |e| over every frame, of several recordings' lines;
    None when no drive finished."""
    passes = [p for line in lines for p in line["passes"]]
    offsets = [e for line in lines for e in line["offsets"]]
    if not offsets or not passes:
        return {"e_in": None, "e_wide": None, "e_exit": None, "off_centre": None, "side": None}
    summary = racing_line_summary(passes, lines[0]["n_bends"])
    every = np.concatenate(offsets)
    return {
        "e_in": summary["e_in"],
        "e_wide": summary["e_wide"],
        "e_exit": summary["e_exit"],
        "off_centre": float(np.mean(np.abs(every))),
        "side": float(np.median(every)),  # signed: > 0 keeps to the left of the road
    }


def drive_numbers(training: list[dict], heldout: list[dict]) -> dict[str, Any]:
    """T, P, C and L of a set of drives, with the exam card's definitions."""
    laps = [e["best_lap_s"] for e in training if e["completed"] and e["best_lap_s"] is not None]
    return {
        "T": float(np.mean([e["completed"] for e in training])),
        "P": float(np.median([e["progress_frac"] for e in heldout])),
        "C": float(np.mean([e["completed"] for e in heldout])),
        "L": float(np.median(laps)) if laps else NO_LAP_S,
    }


def _drive_job(job: tuple[str, str, int, int, list[float]]) -> dict[str, Any]:
    """Checkpoint ``unit`` of one PPO run: the noisy driver from the exam's 50 starts, 5 times,
    and the mean driver's line on the training loop. ``run_id`` "expert": the expert's line."""
    runs_dir, run_id, seed, unit, std = job
    loop = load_track(TRAINING_TRACK)
    if run_id == "expert":
        part, rec = exam_track(loop, ScriptedExpert)
        return {"key": (run_id, unit), "mean": line_numbers([line_of(loop, part.episodes, rec)])}
    network = RunStore.open(Path(runs_dir) / run_id).load_checkpoint(unit)
    part, rec = exam_track(loop, lambda world: MLPPolicy(network))
    mean = line_numbers([line_of(loop, part.episodes, rec)])
    tracks = {name: load_track(name) for name in EXAM_V1.tracks}
    training, heldout, lines, repeats = [], [], [], []
    for k in range(NOISE_REPEATS):
        mine: dict[bool, list] = {True: [], False: []}
        for name, track in tracks.items():
            driver = NoisyDriver(network, std, noise_rng(seed, unit, k, name))
            part, rec = exam_track(track, lambda world, d=driver: d)
            mine[name == TRAINING_TRACK] += part.episodes
            if name == TRAINING_TRACK:
                lines.append(line_of(track, part.episodes, rec))
        training += mine[True]
        heldout += mine[False]
        repeats.append(drive_numbers(mine[True], mine[False]))
    noisy = {**drive_numbers(training, heldout), **line_numbers(lines), "repeats": repeats}
    return {"key": (run_id, unit), "mean": mean, "noisy": noisy}


def add_drives(runs_dir: Path, records: dict[str, list[dict]], workers: int) -> dict[str, Any]:
    """Drive every PPO arm's rule and last checkpoint again and put the numbers beside their exam
    numbers (``mean`` = the line of the exam's own drives, ``noisy``). Returns the expert's line."""
    jobs = {
        (r["run_id"], r[at]["unit"]): (
            str(runs_dir),
            r["run_id"],
            r["seed"],
            r[at]["unit"],
            r[at]["std"],
        )
        for rs in records.values()
        for r in rs
        for at in ("rule", "last")
    }
    expert = (str(runs_dir), "expert", 0, 0, [])
    with ProcessPoolExecutor(workers) as pool:
        done = {o["key"]: o for o in pool.map(_drive_job, [expert, *jobs.values()])}
    for rs in records.values():
        for r in rs:
            for at in ("rule", "last"):
                found = done[(r["run_id"], r[at]["unit"])]
                r[at]["mean"], r[at]["noisy"] = found["mean"], found["noisy"]
    return done[("expert", 0)]["mean"]


# ── statistics and the hypotheses ───────────────────────────────────────────────────────────


def paired(a: list[float | None], b: list[float | None]) -> dict[str, Any]:
    """S7's paired difference a - b over the seeds where both exist (a checkpoint with no
    finished drive has no line); under ``MIN_PAIRS`` pairs it is not testable."""
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
    if len(pairs) < MIN_PAIRS:
        return {"pairs": len(pairs), "estimate": None, "ci": None, "excludes_zero": False}
    d = script("study_s7").paired([x for x, _ in pairs], [y for _, y in pairs], BOOTSTRAP_SEED)
    return {"pairs": len(pairs), **d}


# measure -> its value in one PPO run record (last checkpoint unless it says otherwise)
MEASURES = {
    "log10_e_fin": lambda r: log_steps(r["e_fin"]),
    "log10_e_lap": lambda r: log_steps(r["x_lap"]),
    "T_exam": lambda r: r["last"]["T"],
    "T_noisy": lambda r: r["last"]["noisy"]["T"],
    "P_exam": lambda r: r["last"]["P"],
    "P_noisy": lambda r: r["last"]["noisy"]["P"],
    "P_rule": lambda r: r["rule"]["P"],
    "L_noisy": lambda r: r["last"]["noisy"]["L"],
    "std_steer": lambda r: r["last"]["std"][0],
    "std_throttle": lambda r: r["last"]["std"][1],
    "off_centre": lambda r: r["last"]["noisy"]["off_centre"],
    "e_in": lambda r: r["last"]["noisy"]["e_in"],
}


def measure(rows: list[dict[str, Any]], name: str) -> list[float | None]:
    return [MEASURES[name](r) for r in rows]


def hypotheses(
    ppo: dict[str, list[dict[str, Any]]], reference: dict[str, list[dict[str, Any]]], e_in: float
) -> dict[str, Any]:
    """Every pre-registered rule (task 10.9 Brief). ``ppo``: the S9 arms' records; ``reference``:
    S7's, with the GA cut at PPO's budget; ``e_in``: the expert's inside offset."""
    s7 = script("study_s7")
    base = ppo["default"]

    def versus(arm: str, name: str, sign: int) -> dict[str, Any]:
        """Supported when sign x (arm - default) is above 0 with an interval above 0."""
        a, b = measure(ppo[arm], name), measure(base, name)
        d = paired(a, b) if sign > 0 else paired(b, a)
        text = f"{arm} - default" if sign > 0 else f"default - {arm}"
        return {
            "compares": f"paired {name}: {text}",
            **d,
            "supported": d["ci"] is not None and d["ci"][0] > 0,
        }

    out: dict[str, Any] = {}
    d = s7.unpaired(
        [log_steps(r["x_lap"]) for r in base],
        [log_steps(r["x_lap"]) for r in reference["ga"]],
        BOOTSTRAP_SEED,
    )
    out["L1"] = {
        "compares": "median log10 E_lap(PPO) - median log10 E_lap(GA), both within 10 M steps",
        **d,
        "supported": d["ci"][1] < 0,
    }
    medians = {
        "imitation": s7.median_inf([r["x_lap"] for r in reference["imitation"]]),
        "ppo": s7.median_inf([r["x_lap"] for r in base]),
    }
    never = math.isinf(medians["imitation"])
    ratio = None if never else medians["imitation"] / min(medians["ppo"], 10 * BUDGET_STEPS)
    out["L2"] = {
        "compares": "median X_lap(imitation) / median X_lap(PPO), at most 0.1",
        "median_x_lap": medians,
        "ratio": ratio,
        "supported": ratio is not None and ratio <= 0.1,
    }
    d = s7.unpaired(
        [r["rule"]["P"] for r in reference["imitation"]],
        [r["rule"]["P"] for r in base],
        BOOTSTRAP_SEED,
    )
    out["G1"] = {
        "compares": "median P_rule(imitation) - median P_rule(PPO), both by the exam",
        **d,
        "supported": d["ci"][0] > 0,
    }
    d = paired(measure(base, "P_noisy"), measure(base, "P_exam"))
    out["N1"] = {
        "compares": "paired P with noise - P in the exam, default, last checkpoint",
        **d,
        "supported": d["ci"] is not None and d["ci"][0] > 0,
    }
    out["Y1"] = versus("gamma_095", "log10_e_fin", +1)
    out["Y2"] = versus("gamma_0999", "log10_e_fin", +1)
    out["H1"] = versus("entropy_001", "std_steer", +1)
    out["H2"] = versus("entropy_001", "L_noisy", +1)
    out["W1"] = versus("no_crash_penalty", "log10_e_fin", +1)
    out["W2"] = versus("centring", "off_centre", -1)
    out["W3"] = versus("centring", "L_noisy", +1)
    mine = measure(base, "e_in")
    d = paired(mine, [e_in] * len(mine))
    out["R1"] = {
        "compares": f"default e_in with noise - the expert's {e_in:.3f} m",
        **d,
        "supported": d["ci"] is not None and d["ci"][0] > 0,
    }
    out["R2"] = versus("centring", "e_in", -1)
    return out


def ablation_table(ppo: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Descriptive: every ablation minus ``default``, paired by seed, on every measure."""
    return {
        arm: {m: paired(measure(rows, m), measure(ppo["default"], m)) for m in MEASURES}
        for arm, rows in ppo.items()
        if arm != "default"
    }


# ── summaries ───────────────────────────────────────────────────────────────────────────────


def band(values: list[float | None]) -> dict[str, Any] | None:
    """Median and quartiles over the seeds that have a value, and how many those are."""
    kept = [v for v in values if v is not None]
    if not kept:
        return None
    s = summarise(kept)
    return {"median": s.median, "q1": s.q1, "q3": s.q3, "n": len(kept)}


def post_hoc(ppo: dict[str, list[dict[str, Any]]], expert_e_in: float) -> dict[str, Any]:
    """Looked at after the results were known, to explain them; no hypothesis rests on these.

    * ``standing_still``: per arm, each seed's updates in which no car got going.
    * ``lap_time_both_finish``: the noisy driver's lap time, arm - default, over the seeds where
      both finish a drive (H2 and W3 count a driver that never finishes as 92 s).
    * ``line``: per arm, how many finishing seeds keep to the left or the right of the road
      (median offset beyond 1 m, as in S6) and how many drive out-in-out: wide at entry and exit
      and further inside than the expert at the apex.
    """
    still, laps, line = {}, {}, {}
    for arm, rows in ppo.items():
        still[arm] = {k: [r["still"][k] for r in rows] for k in ("updates", "share", "last_E")}
        mine, base = measure(rows, "L_noisy"), measure(ppo["default"], "L_noisy")
        done = [m < NO_LAP_S and b < NO_LAP_S for m, b in zip(mine, base, strict=True)]
        if arm != "default":
            laps[arm] = paired(
                [m if d else None for m, d in zip(mine, done, strict=True)],
                [b if d else None for b, d in zip(base, done, strict=True)],
            )
        noisy = [r["last"]["noisy"] for r in rows if r["last"]["noisy"]["e_in"] is not None]
        line[arm] = {
            "finishing_seeds": len(noisy),
            "left": sum(n["side"] > 1 for n in noisy),
            "right": sum(n["side"] < -1 for n in noisy),
            "out_in_out": sum(
                n["e_wide"] > 0 and n["e_exit"] > 0 and n["e_in"] > expert_e_in for n in noisy
            ),
        }
    return {"standing_still": still, "lap_time_both_finish": laps, "line": line}


def arm_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Median and IQR over the seeds, at both checkpoints, by the exam and (PPO) with noise."""
    s7 = script("study_s7")
    out: dict[str, Any] = {}
    for at in ("rule", "last"):
        part = {k: band([r[at][k] for r in rows]) for k in ("unit", "T", "P", "C", "E", "X", "L")}
        part["tracks"] = {
            t: band([r[at]["tracks"][t]["progress"] for r in rows]) for t in rows[0][at]["tracks"]
        }
        if "noisy" in rows[0][at]:
            part["std_steer"] = band([r[at]["std"][0] for r in rows])
            part["std_throttle"] = band([r[at]["std"][1] for r in rows])
            keys = ("e_in", "e_wide", "e_exit", "off_centre", "side")
            part["noisy"] = {
                k: band([r[at]["noisy"][k] for r in rows]) for k in ("T", "P", "C", "L", *keys)
            }
            part["mean"] = {k: band([r[at]["mean"][k] for r in rows]) for k in keys}
        out[at] = part
    for name in ("x_lap", "e_fin"):
        if name in rows[0]:
            xs = [r[name] for r in rows]
            out[name] = {
                "median": s7.median_inf(xs),
                "per_seed": xs,
                "seeds": sum(x < INF for x in xs),
            }
    for name in ("exams", "selection_steps", "exam_wall_clock_s"):
        out[name] = band([r[name] for r in rows])
    if "end" in rows[0]:
        out["units"] = band([r["units"] for r in rows])
        out["total"] = {b: band([r["total"][b] for r in rows]) for b in BUDGETS}
        out["end"] = {k: band([r["end"][k] for r in rows]) for k in rows[0]["end"]}
    return out


def curves(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Step-hold curves of T and P (the exam) against environment steps."""
    out = {}
    for metric in ("training_completion", "heldout_progress"):
        c = step_hold_curve([r["series"] for r in rows], "env_steps", metric)
        out[metric] = {"x": c.x, "median": c.median, "q1": c.q1, "q3": c.q3}
    return out


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rule written before the runs: among the default arm's last checkpoints, the largest
    gap between T with noise and T in the exam (ties: the lowest seed). When no seed has a gap
    above 0: the seed whose held-out exam drive ended after the fewest steps (ties: the lowest
    seed)."""
    best = max(rows, key=lambda r: (r["last"]["noisy"]["T"] - r["last"]["T"], -r["seed"]))
    gap = best["last"]["noisy"]["T"] - best["last"]["T"]
    if gap > 0:
        return {"rule": "noise gap", "seed": best["seed"], "gap": gap, "run_id": best["run_id"]}
    worst = min(rows, key=lambda r: (r["last"]["earliest_heldout_end"], r["seed"]))
    return {"rule": "held-out", "seed": worst["seed"], "gap": gap, "run_id": worst["run_id"]}


def labelled_drive(
    policy: Policy, track: Track, car: int, spec: ExamSpec = EXAM_V1
) -> dict[str, Any]:
    """Drive the exam's starts on ``track`` with ``policy``, the expert's label recorded at every
    step (it never steers), and return car ``car``'s drive. ``spec``: other starts (S11)."""
    made: list[ExpertLabelled] = []

    def policy_for(world):
        made.append(ExpertLabelled(policy, ScriptedExpert(world)))
        return made[0]

    part, rec = exam_track(track, policy_for, spec)
    n = int(driven_steps(rec)[car])
    return {
        "episode": part.episodes[car],
        "steps": n,
        "observation": rec.observation[:n, car],
        "action": rec.action[:n, car],
        "label": np.array(made[0].labels)[:n, car],
        "x": rec.x[: n + 1, car],
        "y": rec.y[: n + 1, car],
        "v": rec.v[: n + 1, car],
        "progress_m": rec.progress[: n + 1, car],
    }


def earliest_heldout(card: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The held-out track and drive of an exam card that ended after the fewest steps (ties:
    the exam's order)."""
    drives = [
        (t["track"], e) for t in card["tracks"] if t["split"] == "heldout" for e in t["episodes"]
    ]
    return min(drives, key=lambda pair: pair[1]["steps"])


def read_exam_card(store: RunStore, unit: int) -> dict[str, Any]:
    return json.loads((store.path / "exams" / f"unit_{unit}.json").read_text(encoding="utf-8"))


def failure_drives(
    runs_dir: Path, run_id: str, unit: int, std: list[float], seed: int, name: str, car: int
) -> dict[str, dict[str, Any]]:
    """The same start driven by the checkpoint's mean network and with its noise (repeat 0)."""
    network, track = RunStore.open(runs_dir / run_id).load_checkpoint(unit), load_track(name)
    noisy = NoisyDriver(network, std, noise_rng(seed, unit, 0, name))
    return {
        "mean": labelled_drive(MLPPolicy(network), track, car),
        "noisy": labelled_drive(noisy, track, car),
    }


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The picked failure: the exam's worst drive of the picked checkpoint, driven again by the
    mean network and, from the same start, with the learned noise (repeat 0); both read at 1 s,
    0.5 s and 1 step before the mean network's drive ended."""
    follow = script("study_s7_followup")
    pick = pick_failure(rows)
    row = next(r for r in rows if r["seed"] == pick["seed"])
    store = RunStore.open(runs_dir / row["run_id"])
    unit, std = row["last"]["unit"], row["last"]["std"]
    card = read_exam_card(store, unit)
    if pick["rule"] == "noise gap":
        name, worst = TRAINING_TRACK, follow.worst_episode(card, TRAINING_TRACK)
    else:
        name, worst = earliest_heldout(card)
    car = int(worst["start_index"])
    network, critic = store.load_checkpoint(unit), checkpoint_critic(store, unit)
    drives = failure_drives(runs_dir, row["run_id"], unit, std, row["seed"], name, car)
    end = drives["mean"]["steps"]

    def moment(drive: dict[str, Any], t: int) -> dict[str, Any] | None:
        if t >= drive["steps"]:
            return None
        obs = drive["observation"][t]
        return {
            "step": t,
            "time_s": round(t / FPS, 2),
            "progress_m": round(float(drive["progress_m"][t]), 1),
            "rays_m": [round(float(o) * 50.0, 1) for o in obs[:5]],
            "speed_mps": round(float(drive["v"][t]), 2),
            "heading_error_deg": round(float(obs[6]) * 180.0, 1),
            "action": [round(float(a), 3) for a in drive["action"][t]],
            "expert_label": [round(float(a), 3) for a in drive["label"][t]],
            "critic_value": round(float(critic_values(critic, obs[None, :])[0]), 2),
            "network_view": follow.network_reading(network, obs),
        }

    def summary(drive: dict[str, Any]) -> dict[str, Any]:
        n, a, label = drive["steps"], drive["action"], drive["label"]
        return {
            **{k: drive["episode"][k] for k in ("status", "steps", "progress_frac", "best_lap_s")},
            "mean_speed": round(float(np.mean(drive["v"][1 : n + 1])), 2),
            "mean_abs_steer": round(float(np.mean(np.abs(a[:, 0]))), 3),
            "braking_share": round(float(np.mean(a[:, 1] < 0.0)), 3),
            "expert_would_brake_share": round(float(np.mean(label[:, 1] < 0.0)), 3),
        }

    return {
        **pick,
        "unit": unit,
        "std": std,
        "track": name,
        "start_index": car,
        "start_s0_m": round(float(worst["start_s0_m"]), 1),
        "start_lateral_m": worst["start_lateral_m"],
        "card": {k: worst[k] for k in ("status", "steps", "progress_frac", "end_s_m")},
        "same_as_the_card": drives["mean"]["episode"]["status"] == worst["status"]
        and drives["mean"]["episode"]["steps"] == worst["steps"],
        "end": follow.where_on_track(load_track(name), float(worst["end_s_m"])),
        "drives": {k: summary(d) for k, d in drives.items()},
        "moments": {
            label: {k: moment(d, max(0, end - back)) for k, d in drives.items()}
            for label, back in MOMENTS
        },
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def database_check(runs_dir: Path, ids: list[str]) -> dict[str, Any]:
    """Does the SQLite mirror list exactly the S9 run folders?"""
    with closing(connect(runs_dir / DB_NAME)) as db:
        listed = sorted(runs_of_study(db, STUDY))
    return {"listed": len(listed), "folders": len(ids), "same": listed == sorted(ids)}


def analyse(runs_dir: Path, workers: int) -> dict[str, Any]:
    """Read every run, drive the PPO checkpoints again, test the hypotheses and write
    ``S9_results.json``."""
    s7 = script("study_s7")
    found, s7_found = find_runs(runs_dir), s7.find_runs(runs_dir)
    ppo = {arm: [run_record(found["arms"][arm][s]) for s in SEEDS] for arm in ARMS}
    for r in ppo["default"]:
        card = read_exam_card(RunStore.open(runs_dir / r["run_id"]), r["last"]["unit"])
        r["last"]["earliest_heldout_end"] = earliest_heldout(card)[1]["steps"]
    expert = add_drives(runs_dir, ppo, workers)
    reference = {  # S7's runs, cut at PPO's budget (imitation and DAgger never get near it)
        a: [run_record(s7_found["arms"][a][s], BUDGET_STEPS) for s in SEEDS] for a in REFERENCE_ARMS
    }
    full = {a: [run_record(s7_found["arms"][a][s]) for s in SEEDS] for a in ("ga", "random_search")}
    baselines = s7.baseline_values(found)
    ids = sorted(r["run_id"] for rs in ppo.values() for r in rs)
    commits = sorted({(r["git_commit"], r["git_dirty"]) for rs in ppo.values() for r in rs})
    hidden = ("series", "git_commit", "git_dirty", "exam_wall_clock_s")
    made = {
        "study": STUDY,
        "design": {
            "seeds": list(SEEDS),
            "config": PPO_YAML.relative_to(ROOT).as_posix(),
            "budget_env_steps": BUDGET_STEPS,
            "arms": ARMS,
            "reference": {a: s7.ARMS[a]["changes"] for a in REFERENCE_ARMS},
            "checkpoint_rule": "training: highest T, then training median progress, earliest",
            "noise": {"repeats": NOISE_REPEATS, "starts": 50, "sigma": "the checkpoint's own"},
            "bootstrap": {"resamples": 10_000, "seed": BOOTSTRAP_SEED},
        },
        "hypotheses": hypotheses(ppo, reference, float(expert["e_in"])),
        "expert_line": expert,
        "post_hoc": post_hoc(ppo, float(expert["e_in"])),
        "arms": {a: arm_summary(rs) for a, rs in ppo.items()},
        "ablations_minus_default": ablation_table(ppo),
        "reference_at_10M": {a: arm_summary(rs) for a, rs in reference.items()},
        "reference_at_40M": {a: arm_summary(rs) for a, rs in full.items()},
        "curves": {"ppo": curves(ppo["default"]), **{a: curves(full[a]) for a in full}},
        "per_seed": {
            a: [{k: v for k, v in r.items() if k not in hidden} for r in rs]
            for a, rs in {**ppo, **reference}.items()
        },
        "failure": failure(runs_dir, ppo["default"]),
        "baselines": baselines,
        "run_ids": ids,
        "reference_run_ids": sorted(r["run_id"] for rs in reference.values() for r in rs),
        # the short commit: a 40-digit hex string reads as a secret to the detect-secrets hook
        "made_from": [{"git_commit": c and c[:7], "git_dirty": d} for c, d in commits],
        "database": database_check(runs_dir, ids + baselines["run_ids"]),
    }
    made = s7._finite(made)
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    return made


def _f(b: dict[str, Any] | None, digits: int = 2) -> str:
    if b is None:
        return "-"
    return f"{b['median']:.{digits}f} [{b['q1']:.{digits}f}, {b['q3']:.{digits}f}]"


def print_results(made: dict[str, Any]) -> None:
    print(f"S9: {len(made['run_ids'])} runs; written to {RESULTS_FILE.relative_to(ROOT)}")
    for arm, s in made["arms"].items():
        last = s["last"]
        print(
            f"  {arm:17s} E_lap {s['x_lap']['median']} ({s['x_lap']['seeds']}/10)"
            f"  E_fin {s['e_fin']['median']} ({s['e_fin']['seeds']}/10)"
            f"  last: T {_f(last['T'])} noisy {_f(last['noisy']['T'])}"
            f"  P {_f(last['P'])} noisy {_f(last['noisy']['P'])}  L noisy {_f(last['noisy']['L'])}"
            f"  |e| {_f(last['noisy']['off_centre'])}  e_in {_f(last['noisy']['e_in'])}"
        )
    for when in ("reference_at_10M", "reference_at_40M"):
        for arm, s in made[when].items():
            print(
                f"  {arm:14s} {when[-3:]}: X_lap {s['x_lap']['median']} ({s['x_lap']['seeds']}/10)"
                f"  P rule {_f(s['rule']['P'], 3)}  P last {_f(s['last']['P'], 3)}"
                f"  L last {_f(s['last']['L'])}"
            )
    for name, h in made["hypotheses"].items():
        extra = (
            f" {h['estimate']:+.3f} [{h['ci'][0]:+.3f}, {h['ci'][1]:+.3f}]"
            if h.get("ci")
            else f" ratio {h.get('ratio')}"
        )
        print(f"  {name}: {'supported' if h['supported'] else 'not supported'}{extra}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the missing runs first")
    parser.add_argument("--only-train", action="store_true", help="skip the analysis")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--arms", default=",".join(ARMS), help="arms to train, comma-separated")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument(
        "--only-figures", action="store_true", help="redraw them from the results file"
    )
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.train:
        train(runs_dir, args.workers, tuple(a for a in args.arms.split(",") if a))
    if args.only_train:
        return
    if args.only_figures:
        made = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    else:
        made = analyse(runs_dir, args.workers)
    if args.figures or args.only_figures:
        script("study_s9_figures").draw_figures(sys.modules[__name__], made, runs_dir, FIGURES_DIR)


if __name__ == "__main__":
    main()
