"""Runner v1 (ADR-030, ADR-037): the loop that trains a learner and fills its run folder.

The learner decides *how* to learn; the runner decides *how long*, *what to record* and *when
to stop* (docs/ARCHITECTURE.md §6.12). Each unit, in this order:

1. ``learner.train_unit()``; add its budget increments (environment steps, demonstration
   frames, teacher queries) to the running totals;
2. append one metrics line (unit, totals, training wall-clock seconds, the learner's metrics),
   then the unit's lines for ``extra/<name>.jsonl`` if the learner gave any
   (``UnitResult.extra``, task 7.5, ADR-056: the GA's population statistics); stop with status
   "diverged" if the unit diverged;
3. if the unit is on the checkpoint schedule (0, 1, 2, 5, 10, 20, 50, ...), or the learner
   reports a new best network in it (``UnitResult.new_best``, task 5.9, ADR-042), or it is a
   multiple of ``checkpoint_every`` k when one is set (task 6.3, ADR-047; k = 5 adds 15, 25,
   ...): save a checkpoint and, when exams are on and the network drives (7 inputs, 2 outputs),
   take the Driving Exam and save the card;
4. save the learner's state (a :class:`~neurodrive.learn.base.Resumable` learner), last in
   the folder; a learner with ``state_interval_s`` (the toys, limitation L5.7, ADR-117) has it
   saved at most once in that many seconds, and after the last unit;
5. copy the unit into the database mirror ``<runs dir>/neurodrive.db`` (task 5.5b, ADR-038):
   one transaction with its metrics rows and any checkpoint and exam card just saved. The
   folder is written first and is the master copy; a mirror that cannot be written only warns;
6. stop as soon as any :class:`Budget` limit is reached, or when another process asked the run
   to stop (the file ``stop_requested`` in the run folder, task 5.8, ADR-041: stop reason
   "stopped", status "completed"). A unit is never cut in half, so a run can overshoot by at
   most one unit: 300 steps per unit and a 1,000-step limit stop after unit 4, at 1,200 steps.

The last completed unit always gets a checkpoint (and an exam). Exam time and the mirror's
time are measured separately and kept out of the training clock and the budget.

**Noisy cards** (limitation L10.1b, ADR-134): a REINFORCE, actor-critic or PPO run also takes the
exam with its policy's noise at every examined checkpoint (``experiment/noisy_exam.py``) and
saves it as ``noisy_exams/unit_<n>.json``. Checkpoint u drives with the sigma of metrics line
max(1, u), so checkpoint 0's noisy card is taken right after line 1 is written. Its time counts
as exam time. The mean card is taken exactly as before.

**Resuming** (:func:`resume`): the saved state says which unit U it belongs to; everything later
(metrics lines, extra lines, checkpoints, exam cards) is cut away, the learner is restored,
random generators included, and the loop continues with unit U + 1. Because the state is saved
last, a kill at any point loses at most the unit in progress, and that unit is recomputed with
the same random numbers: the run continues exactly as if it had never stopped, except for
wall-clock times. The mirror's rows of that run are then copied again from the cut-back folder.

``train_toy_run`` starts a whole toy run from a validated config (``nd train``, task 4.6b),
``train_random_search_run`` a random-search run (task 5.7), ``train_imitation_run`` a
behavioural-cloning run (task 6.3), ``train_dagger_run`` a DAgger run (task 6.6; it also saves
the frames it collected as a dataset, :func:`save_dagger_dataset`), ``train_ga_run`` a
genetic-algorithm run (task 7.5), ``train_es_run`` an Evolution Strategies run (task 9A.2),
``train_neat_run`` a NEAT run (task 9B.4a; its checkpoints are DAG network files, ADR-080),
``train_reinforce_run``, ``train_actor_critic_run`` and ``train_ppo_run`` reinforcement-learning
runs (task 10.7b, ADR-085: one unit is one policy update; the checkpoint is the policy's mean
network, which the exam drives deterministically);
``sweep_seeds`` runs one
config once per seed (``nd sweep``, task 4.7a, ADR-033); ``learner_from_config`` rebuilds the
learner a run folder's config describes, for ``nd resume`` (task 5.7).

An imitation config names its dataset by id or by a ``<teacher>-<tag>`` selector
(:func:`pin_dataset`, ADR-047). The run folder's config names the exact dataset found and its
SHA-256 checksum, so training again from that file, or resuming, uses the very same frames or
refuses to start.

A GA or PPO config may name a pretrained run to start from (:func:`pin_pretrained`, task 11.2,
ADR-089), looked up in the folder the new run goes into and pinned in the same way: run id,
checkpoint and checksum. ``meta.json`` gets ``pretrained``: where the network came from and what
its training cost. Since limitation L11.6 (ADR-138) the run also keeps the exact bytes of that
checkpoint file as ``pretrained.npz``, and a resume given the run folder reads that copy, so the
first run may be deleted; a run without the copy is resumed from the first run as before.
"""

import hashlib
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from neurodrive.core.nn.dag import DagNetwork
from neurodrive.core.nn.io import AnyNetwork, load_any_network
from neurodrive.core.nn.network import Network
from neurodrive.core.rng import make_rng
from neurodrive.env.car import ACTION_SIZE
from neurodrive.env.policies import network_policy
from neurodrive.env.sensors import OBSERVATION_SIZE
from neurodrive.env.track import load_tracks
from neurodrive.experiment.config import (
    ActorCriticRunConfig,
    DaggerRunConfig,
    ESRunConfig,
    GARunConfig,
    ImitationRunConfig,
    NeatRunConfig,
    PPORunConfig,
    RandomSearchRunConfig,
    ReinforceRunConfig,
    RLRunConfig,
    RunConfig,
    ToyRunConfig,
    parse_config,
    resolved,
    to_actor_critic_settings,
    to_dagger_settings,
    to_es_settings,
    to_ga_settings,
    to_imitation_settings,
    to_neat_settings,
    to_ppo_settings,
    to_random_search_settings,
    to_reinforce_settings,
    to_reward_params,
    to_toy_config,
)
from neurodrive.experiment.db import DB_NAME, Mirror
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, ExamResult, run_exam
from neurodrive.experiment.noisy_exam import checkpoint_std, run_noisy_exam, run_squashes
from neurodrive.experiment.process import this_process
from neurodrive.experiment.store import RunStore, _git_info
from neurodrive.experiment.teachers import checkpoint_sha256, find_run, network_teacher
from neurodrive.experiment.threads import this_threads
from neurodrive.learn.base import Learner, Resumable
from neurodrive.learn.evolution.es import ESLearner
from neurodrive.learn.evolution.ga import GALearner
from neurodrive.learn.evolution.neat.learner import NeatLearner
from neurodrive.learn.evolution.random_search import RandomSearchLearner
from neurodrive.learn.hybrid.pretrain_finetune import pretrained_founders
from neurodrive.learn.rl.actor_critic import ActorCriticLearner
from neurodrive.learn.rl.ppo import PPOLearner
from neurodrive.learn.rl.reinforce import ReinforceLearner
from neurodrive.learn.rl.rollout import MultiTrackEnv, TrackEnv
from neurodrive.learn.supervised.dagger import DaggerLearner, collected_dataset
from neurodrive.learn.supervised.demos import (
    DEFAULT_DATASETS_DIR,
    DemoDataset,
    dataset_sha256,
    find_dataset,
    save_dataset,
)
from neurodrive.learn.supervised.imitation import ImitationLearner
from neurodrive.learn.supervised.train_toy import ToyLearner

_TOTALS = ("env_steps_total", "demo_frames_total", "teacher_queries_total")


def checkpoint_schedule(units: int) -> list[int]:
    """Units to checkpoint: 0, then 1, 2, 5, 10, 20, 50, 100, ... up to ``units``, plus ``units``.

    Dense at the start, where learning changes the network fastest, sparse later; about
    3 checkpoints per factor of 10. E.g. 3000 units → 0, 1, 2, 5, 10, 20, 50, 100, 200, 500,
    1000, 2000, 3000.
    """
    if units < 0:
        raise ValueError(f"units must be >= 0, got {units}")
    return sorted({u for u in range(units + 1) if on_checkpoint_schedule(u)} | {units})


def on_checkpoint_schedule(unit: int) -> bool:
    """True for 0 and for 1, 2, 5 times a power of 10 (the schedule without a known end)."""
    if unit == 0:
        return True
    while unit % 10 == 0:
        unit //= 10
    return unit in (1, 2, 5)


def checkpoint_due(unit: int, every: int | None = None) -> bool:
    """True when ``unit`` is on the schedule or, with ``every`` = k, a multiple of k.

    k = 1 gives every unit; k = 5 over 20 units gives 0, 1, 2, 5, 10, 15, 20.
    """
    return on_checkpoint_schedule(unit) or (every is not None and unit % every == 0)


@dataclass(frozen=True)
class Budget:
    """When a run stops: after this many units, environment steps or training seconds, whichever
    comes first. None means no limit on that currency; at least one limit is needed."""

    units: int | None = None
    env_steps: int | None = None
    wall_clock_s: float | None = None

    def __post_init__(self) -> None:
        limits = (self.units, self.env_steps, self.wall_clock_s)
        if all(limit is None for limit in limits):
            raise ValueError("a budget needs at least one limit")
        if any(limit is not None and limit < 0 for limit in limits):
            raise ValueError("budget limits must not be negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def reached(self, unit: int, totals: dict[str, int], wall_clock_s: float) -> str | None:
        """The first limit reached ("units", "env_steps" or "wall_clock"), or None."""
        if self.units is not None and unit >= self.units:
            return "units"
        if self.env_steps is not None and totals["env_steps_total"] >= self.env_steps:
            return "env_steps"
        if self.wall_clock_s is not None and wall_clock_s >= self.wall_clock_s:
            return "wall_clock"
        return None


def drives(network: AnyNetwork) -> bool:
    """True when ``network`` (layered or DAG) can drive: 7 observation inputs and 2 action
    outputs."""
    if isinstance(network, DagNetwork):
        n_in, n_out = network.n_inputs, network.n_outputs
    else:
        n_in, n_out = network.spec.n_inputs, network.spec.n_outputs
    return n_in == OBSERVATION_SIZE and n_out == ACTION_SIZE


def run(
    learner: Learner,
    store: RunStore,
    budget: Budget | int,
    exams: bool = True,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    mirror: bool = True,
    checkpoint_every: int | None = None,
) -> str:
    """Train ``learner`` until ``budget`` is used up, writing everything to ``store``.

    ``budget`` may be a plain number of units. ``exams`` turns the Driving Exam at checkpoints on
    or off (it only ever runs for networks that drive). ``mirror`` keeps the database
    ``<runs dir>/neurodrive.db`` up to date as the run goes (ADR-038). ``checkpoint_every`` k
    also checkpoints every k-th unit (None: the schedule alone); it is kept in ``meta.json``, so
    a resumed run keeps it. Returns the final status: "completed", or "diverged" when a unit
    reports divergence (the last finite network is then checkpointed at the last completed unit).
    """
    budget = Budget(units=budget) if isinstance(budget, int) else budget
    if checkpoint_every is not None and checkpoint_every < 1:
        raise ValueError(f"checkpoint_every must be at least 1, got {checkpoint_every}")
    store.update_meta(
        budget=budget.to_dict(),
        exams=exams,
        checkpoint_every=checkpoint_every,
        stop_reason=None,
        resumed_at=[],
        exam_wall_clock_s=0.0,
    )
    totals = dict.fromkeys(_TOTALS, 0)
    db = _mirror_of(store) if mirror else None
    if db is not None:
        db.sync_run(store)
    return _loop(
        learner, store, budget, exams, tracks_dir, 0, totals, 0.0, 0.0, db, checkpoint_every
    )


def _mirror_of(store: RunStore) -> Mirror:
    """The database mirror next to the run folder: ``<runs dir>/neurodrive.db``."""
    return Mirror(store.path.parent / DB_NAME)


def resume(
    learner: Learner,
    store: RunStore,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    mirror: bool = True,
) -> str:
    """Continue a killed (status "running") or failed run of ``store`` exactly where it stopped.

    ``learner`` must be built exactly as for the original run (same config and seed): with no
    saved state yet it *is* the unit-0 learner; otherwise its ``restore`` replaces its state with
    the saved one. The budget, the exams setting and ``checkpoint_every`` come from
    ``meta.json``. With ``mirror``,
    the database's rows of this run are replaced by the cut-back folder's before continuing.
    """
    meta = store.read_meta()
    if meta.get("run_version", 0) < 1:
        raise ValueError("only run folders of version 1 can be resumed")
    if meta["status"] not in ("running", "failed"):
        raise ValueError(f"the run is already {meta['status']}; nothing to resume")
    if not isinstance(learner, Resumable):
        raise ValueError(f"learner {learner.name!r} cannot save its state, so it cannot resume")
    saved = store.load_state()
    if saved is None:
        unit, totals, clock, exam_clock = 0, dict.fromkeys(_TOTALS, 0), 0.0, 0.0
    else:
        state, info = saved
        learner.restore(state)
        unit, totals = info["unit"], info["totals"]
        clock, exam_clock = info["wall_clock_s"], info["exam_wall_clock_s"]
    store.cut_back(unit)
    store.clear_stop_request()  # resuming is a new decision to train; an old request is void
    store.update_meta(
        status="running",
        ended_at=None,
        resumed_at=[*meta["resumed_at"], datetime.now(UTC).isoformat(timespec="seconds")],
        process=this_process(),
        # the threads of this resumption (limitation L12.9, ADR-143): one record per resumption
        # since L12.9, so they match the last entries of resumed_at
        threads_resumed=[*meta.get("threads_resumed", []), this_threads()],
    )
    budget = Budget(**meta["budget"])
    db = _mirror_of(store) if mirror else None
    if db is not None:
        db.sync_run(store)
    return _loop(
        learner,
        store,
        budget,
        meta["exams"],
        tracks_dir,
        unit,
        totals,
        clock,
        exam_clock,
        db,
        meta.get("checkpoint_every"),  # absent in runs made before task 6.3
    )


def _stop_reason(
    budget: Budget, store: RunStore, unit: int, totals: dict[str, int], wall_clock_s: float
) -> str | None:
    """Why the run stops before the next unit: a budget limit, a stop request, or None."""
    reason = budget.reached(unit, totals, wall_clock_s)
    if reason is None and store.stop_requested():
        reason = "stopped"
    return reason


def _loop(
    learner: Learner,
    store: RunStore,
    budget: Budget,
    exams: bool,
    tracks_dir: str | Path,
    unit: int,
    totals: dict[str, int],
    clock_offset: float,
    exam_clock: float,
    db: Mirror | None,
    checkpoint_every: int | None = None,
) -> str:
    """The unit loop shared by :func:`run` (from unit 0) and :func:`resume` (from unit U)."""
    started = time.perf_counter()
    exam_here = 0.0  # exam seconds spent in this session (kept out of the training clock)
    mirror_here = 0.0  # database seconds in this session (also kept out, ADR-038)
    saved: list[int] = []  # checkpoints and exam cards saved since the mirror last copied
    cards: list[tuple[int, ExamResult]] = []
    # An RL policy also has a noisy driver (limitation L10.1b, ADR-134); its card needs the run's
    # seed and the sigma of metrics line max(1, u), kept here as the lines are written.
    seed = store.read_config().get("seed") if isinstance(learner, ReinforceLearner) else None
    noisy = exams and seed is not None
    squash = noisy and run_squashes(store.read_config())  # its noisy cards squash too (ADR-135)
    stds: dict[int, list[float]] = {}

    def mirror(record: dict[str, Any] | None) -> None:
        nonlocal mirror_here
        if db is not None:
            t0 = time.perf_counter()
            db.add_unit(store, record, saved, cards)
            mirror_here += time.perf_counter() - t0
        saved.clear()
        cards.clear()

    def wall_clock() -> float:
        return clock_offset + time.perf_counter() - started - exam_here - mirror_here

    def noisy_card(at: int, network: AnyNetwork) -> None:
        """The noisy card of checkpoint ``at``, once its sigma is known (ADR-134)."""
        nonlocal exam_here
        if not noisy or not isinstance(network, Network) or not drives(network):
            return
        line = max(1, at)
        if line not in stds:
            try:
                stds[line] = checkpoint_std(store.read_metrics(), at)
            except ValueError:
                return  # metrics line 1 is not written yet: checkpoint 0 waits for it
        t0 = time.perf_counter()
        card = run_noisy_exam(
            network, stds[line], int(seed), at, store.path.name, tracks_dir, squash=squash
        )
        store.save_noisy_exam(at, card)
        exam_here += time.perf_counter() - t0

    def checkpoint(at: int) -> None:
        nonlocal exam_here
        network = learner.current_networks()[0]
        store.save_checkpoint(at, network)
        saved.append(at)
        if exams and drives(network):
            t0 = time.perf_counter()
            ref = {"kind": "checkpoint", "run": store.path.name, "unit": at}
            card = run_exam(lambda world: network_policy(network), ref, tracks_dir)
            store.save_exam(at, card)
            cards.append((at, card))
            exam_here += time.perf_counter() - t0
            if at > 0:
                noisy_card(at, network)

    state_interval = getattr(learner, "state_interval_s", 0.0)
    state_at, state_time = unit, time.perf_counter()  # the unit and moment of the last save

    def save_state(at: int, now: bool = False) -> None:
        nonlocal state_at, state_time
        if not now and time.perf_counter() - state_time < state_interval:
            return
        if isinstance(learner, Resumable):
            runner = {
                "unit": at,
                "totals": totals,
                "wall_clock_s": wall_clock(),
                "exam_wall_clock_s": exam_clock + exam_here,
            }
            store.save_state(learner.state(), runner)
            state_at, state_time = at, time.perf_counter()

    status, reason = "completed", None
    last_done = unit
    last_saved = max((u for u in store.checkpoint_units() if u <= unit), default=-1)
    # The stop rule reads the clock as recorded in the last metrics line, like the step totals,
    # so whether a run stopped at the right unit can be checked from its folder alone.
    recorded = clock_offset
    try:
        if unit == 0:
            checkpoint(0)  # the network before any learning (again, after a very early kill)
            last_saved = 0
            mirror(None)
        while (reason := _stop_reason(budget, store, unit, totals, recorded)) is None:
            unit += 1
            result = learner.train_unit()
            totals["env_steps_total"] += result.env_steps
            totals["demo_frames_total"] += result.demo_frames
            totals["teacher_queries_total"] += result.teacher_queries
            recorded = wall_clock()
            record = {"unit": unit, **totals, "wall_clock_s": recorded}
            record = {**record, **result.metrics, "diverged": result.diverged}
            store.append_metrics(record)
            if noisy and "std" in record:
                stds[unit] = [float(x) for x in record["std"]]
                if unit == 1 and 0 in store.exam_units() and 0 not in store.noisy_exam_units():
                    noisy_card(0, store.load_checkpoint(0))  # now checkpoint 0's sigma is known
            for name, line in result.extra.items():
                store.append_extra_line(name, {"unit": unit, **line})
            for name, arrays in result.arrays.items():
                store.save_unit_arrays(name, unit, arrays)
            if result.diverged:
                status, reason = "diverged", "diverged"
                mirror(record)
                break
            last_done = unit
            if checkpoint_due(unit, checkpoint_every) or result.new_best:
                checkpoint(unit)
                last_saved = unit
            save_state(unit)
            mirror(record)
        closing = getattr(learner, "close_unit", None)
        result = closing() if status == "completed" and closing is not None else None
        if result is not None:
            # A closing unit (limitation L9.4, ADR-131): one last scoring of the network the run
            # ended with, no learning; it gets a metrics line and becomes the last checkpoint.
            unit += 1
            totals["env_steps_total"] += result.env_steps
            recorded = wall_clock()
            record = {"unit": unit, **totals, "wall_clock_s": recorded}
            record = {**record, **result.metrics, "diverged": False}
            store.append_metrics(record)
            last_done = unit
            checkpoint(unit)
            last_saved = unit
            mirror(record)
        if last_saved != last_done:
            checkpoint(last_done)
            mirror(None)
        if state_at != last_done and status == "completed":
            save_state(last_done, now=True)
    except BaseException:
        store.update_meta(exam_wall_clock_s=exam_clock + exam_here)
        store.finish("failed", "error")
        if db is not None:
            db.update_run(store)
            db.close()
        raise
    store.update_meta(exam_wall_clock_s=exam_clock + exam_here)
    store.clear_stop_request()  # answered (or the budget ended the run first), before the status
    store.finish(status, reason)
    if db is not None:
        db.update_run(store)
        db.close()
    return status


@dataclass(frozen=True)
class ToyRunResult:
    """What ``train_toy_run`` reports: the run folder, its final status, the first and last loss."""

    store: RunStore
    status: str
    epochs_done: int
    start_loss: float
    end_loss: float | None  # the last finite loss; None if the first epoch already diverged


def train_toy_run(
    config: ToyRunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None = None,
    on_start: Callable[[RunStore], None] | None = None,
) -> ToyRunResult:
    """Train one toy run described by ``config`` and write its run folder under ``runs_dir``.

    Steps: convert the config to the learner's ``ToyConfig``; build the learner from
    ``make_rng(seed)``; create the run folder with the *resolved* config (every default written
    out, ADR-032), ``extra_meta`` in its ``meta.json``, and the dataset; then :func:`run` for
    ``training.epochs`` units. ``on_start(store)`` is called as soon as the folder exists (``nd
    train`` prints its name then, which is how the server learns the id of a run it launched).
    """
    toy = to_toy_config(config)
    learner = ToyLearner(toy, make_rng(toy.seed))
    store = RunStore.create(
        runs_dir, learner.name, toy.tag, resolved(config), extra_meta=extra_meta
    )
    store.save_extra("dataset", x=learner.dataset.x, y=learner.dataset.y)
    if on_start is not None:
        on_start(store)
    start_loss = learner.loss()
    status = run(learner, store, Budget(units=toy.epochs), exams=False)
    metrics = store.read_metrics()
    finite = [m["loss"] for m in metrics if m["loss"] is not None]
    return ToyRunResult(store, status, len(metrics), start_loss, finite[-1] if finite else None)


@dataclass(frozen=True)
class RandomSearchRunResult:
    """What ``train_random_search_run``, ``train_ga_run``, ``train_es_run`` and
    ``train_neat_run`` report: the folder, the status, units (generations for the GA, ES and
    NEAT), the best fitness (ES: the best
    centre's) and the unit that found it."""

    store: RunStore
    status: str
    units_done: int
    best_fitness: float | None  # None if no unit finished
    best_unit: int


@dataclass(frozen=True)
class ImitationRunResult:
    """What ``train_imitation_run`` reports: the folder, the status, epochs, the last losses."""

    store: RunStore
    status: str
    epochs_done: int
    end_loss: float | None  # training loss after the last finite epoch; None if none finished
    end_val_loss: float | None  # validation loss then; None without a validation set


def pin_dataset(
    config: ImitationRunConfig | DaggerRunConfig, datasets_dir: str | Path = DEFAULT_DATASETS_DIR
) -> tuple[Any, DemoDataset]:
    """Find and load the dataset an imitation or DAgger config names; return the config naming
    it exactly (of the same kind as ``config``).

    1. :func:`find_dataset` turns ``data.dataset`` (an id or a ``<teacher>-<tag>`` selector) into
       one folder of ``datasets_dir``.
    2. Its ``dataset.npz`` checksum must equal ``data.sha256`` when the config gives one (a run
       folder's config always does); otherwise the frames changed and the run is refused.
    3. The dataset is loaded (``DemoDataset.load`` checks it), and the config is returned with
       ``data.dataset`` set to the folder name and ``data.sha256`` to the checksum.
    """
    folder = find_dataset(datasets_dir, config.data.dataset)
    checksum = dataset_sha256(folder)
    if config.data.sha256 is not None and checksum != config.data.sha256:
        raise ValueError(
            f"dataset {folder.name} has changed: its checksum is {checksum[:12]}..., the config "
            f"expects {config.data.sha256[:12]}...; a run must learn from the same frames"
        )
    data = {**config.data.model_dump(), "dataset": folder.name, "sha256": checksum}
    pinned = config.model_copy(update={"data": type(config.data).model_validate(data)})
    return pinned, DemoDataset.load(folder)


def pin_keep_frames[C](
    config: C, datasets_dir: str | Path = DEFAULT_DATASETS_DIR
) -> tuple[C, tuple[np.ndarray, np.ndarray] | None]:
    """For a PPO config with ``ppo.keep_frames`` (limitation L11.1, ADR-140): find its dataset as
    :func:`pin_dataset` does (an id or ``<teacher>-<tag>``; its checksum must equal ``sha256``
    when given), and return the config naming it exactly and its (observations, labels). Any
    other config is returned unchanged, with None."""
    if not isinstance(config, PPORunConfig) or config.ppo.keep_frames is None:
        return config, None
    keep = config.ppo.keep_frames
    folder = find_dataset(datasets_dir, keep.dataset)
    checksum = dataset_sha256(folder)
    if keep.sha256 is not None and checksum != keep.sha256:
        raise ValueError(
            f"dataset {folder.name} has changed: its checksum is {checksum[:12]}..., the config "
            f"expects {keep.sha256[:12]}...; a run must keep the same frames"
        )
    pinned_keep = keep.model_copy(update={"dataset": folder.name, "sha256": checksum})
    ppo = config.ppo.model_copy(update={"keep_frames": pinned_keep})
    dataset = DemoDataset.load(folder)
    return config.model_copy(update={"ppo": ppo}), (dataset.observation, dataset.label)  # type: ignore[return-value]


@dataclass(frozen=True)
class PretrainedStart:
    """The network a run starts from and its ``meta.json`` entry: ``source`` as for a teacher
    (run, unit, method, seed, how it was chosen, cost, selection steps) plus ``sha256``."""

    network: Network
    source: dict[str, Any]


def _file_sha256(path: str | Path) -> str:
    """The SHA-256 checksum of the file at ``path``, as 64 hexadecimal digits."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_start_shape(
    config: GARunConfig | PPORunConfig, network: AnyNetwork, holder: str
) -> Network:
    """``network`` if it is a layered network of exactly the config's shape and activations;
    ``ValueError`` otherwise. ``holder`` names where it was found, for the message."""
    net = config.network
    want = (tuple(net.layer_sizes), net.hidden_activation, net.output_activation)
    if not isinstance(network, Network):
        raise ValueError(f"{holder} holds a NEAT network, which has no layers to train on")
    spec = network.spec
    if (spec.layer_sizes, spec.hidden_activation, spec.output_activation) != want:
        raise ValueError(
            f"{holder} holds a {list(spec.layer_sizes)} {spec.hidden_activation} / "
            f"{spec.output_activation} network, the config asks for {list(want[0])} {want[1]} / "
            f"{want[2]}"
        )
    return network


def _start_from_copy(config: GARunConfig | PPORunConfig, store: RunStore) -> PretrainedStart:
    """The start network from a run folder's own copy (``pretrained.npz``, limitation L11.6,
    ADR-138): its checksum must equal the config's ``pretrained.sha256`` and its shape the
    config's; the source entry is the run's ``meta.json`` one."""
    section, path, name = config.pretrained, store.start_network_file(), store.path.name
    assert section is not None and path is not None
    checksum = _file_sha256(path)
    if section.sha256 != checksum:
        raise ValueError(
            f"the copy of the start network in run {name} has changed: its checksum is "
            f"{checksum[:12]}..., the config says {(section.sha256 or 'nothing')[:12]}..."
        )
    network = _check_start_shape(config, load_any_network(path), f"the copy in run {name}")
    source = store.read_meta().get("pretrained") or {
        "run": section.run,
        "unit": section.unit,
        "sha256": checksum,
    }
    return PretrainedStart(network, source)


def pin_pretrained[C: (GARunConfig, PPORunConfig)](
    config: C, runs_dir: str | Path, run: str | Path | None = None
) -> tuple[C, PretrainedStart | None]:
    """Find and load the network a config's ``pretrained`` section names; return the config naming
    it exactly, and the network (None without that section).

    When ``run`` is the run folder of this config and holds a copy of its start network
    (``pretrained.npz``, limitation L11.6, ADR-138), that copy is used and ``runs_dir`` is not
    searched: the config already names it exactly, and its checksum must match. Otherwise:

    1. :func:`find_run` turns ``run`` (an id or ``<method>-<tag>``) into one folder of
       ``runs_dir``.
    2. :func:`network_teacher` picks the checkpoint: ``unit``, or the training-track rule's.
    3. Its file's checksum must equal ``sha256`` when the config gives one.
    4. It must be a layered network of exactly the config's shape and activations.
    5. The config is returned with the run id, the unit and the checksum written out.
    """
    section = config.pretrained
    if section is None:
        return config, None
    if run is not None and RunStore.open(run).start_network_file() is not None:
        return config, _start_from_copy(config, RunStore.open(run))
    folder = find_run(runs_dir, section.run)
    teacher = network_teacher(folder, section.unit)
    unit = teacher.source["unit"]
    checksum = checkpoint_sha256(folder, unit)
    if section.sha256 is not None and section.sha256 != checksum:
        raise ValueError(
            f"checkpoint {unit} of run {folder.name} has changed: its checksum is "
            f"{checksum[:12]}..., the config says {section.sha256[:12]}..."
        )
    network = _check_start_shape(config, teacher.network, f"run {folder.name}")
    pinned = section.model_copy(update={"run": folder.name, "unit": unit, "sha256": checksum})
    return (
        config.model_copy(update={"pretrained": pinned}),
        PretrainedStart(network, {**teacher.source, "sha256": checksum}),
    )


def keep_start_network(store: RunStore, config: Any, runs_dir: str | Path) -> None:
    """Copy the checkpoint file a pinned GA or PPO config starts from into the new run folder
    ``store`` as ``pretrained.npz`` (limitation L11.6, ADR-138); nothing for any other config.
    The copy's checksum must be the pinned one, else the first run's file changed meanwhile."""
    if not isinstance(config, GARunConfig | PPORunConfig) or config.pretrained is None:
        return
    section = config.pretrained
    source = Path(runs_dir) / section.run / "checkpoints" / f"unit_{section.unit}.npz"
    store.save_start_network(source)
    copy = store.start_network_file()
    assert copy is not None
    if _file_sha256(copy) != section.sha256:
        raise ValueError(
            f"checkpoint {section.unit} of run {section.run} changed while run "
            f"{store.path.name} started: its copy does not have the pinned checksum"
        )


def learner_from_config(
    data: dict[str, Any],
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    datasets_dir: str | Path = DEFAULT_DATASETS_DIR,
    runs_dir: str | Path = "runs",
    run: str | Path | None = None,
) -> Learner:
    """The learner a (resolved) config describes, freshly built from its seed.

    For a run folder's ``config.yaml`` this is the learner exactly as the run started, which is
    what :func:`resume` needs (it then restores the saved state into it). An imitation config's
    dataset is looked up in ``datasets_dir`` (:func:`pin_dataset`), as is a PPO config's kept frames
    (:func:`pin_keep_frames`, L11.1), a GA or PPO config's pretrained
    run in ``runs_dir`` (:func:`pin_pretrained`), unless ``run``, the config's own run folder,
    holds a copy of the start network (limitation L11.6, ADR-138): ``nd resume`` passes it.
    """
    config = parse_config(data, source="run config")
    if isinstance(config, RandomSearchRunConfig):
        track = load_tracks(config.fitness.roads, tracks_dir)
        return RandomSearchLearner(to_random_search_settings(config), track, make_rng(config.seed))
    if isinstance(config, GARunConfig):
        track = load_tracks(config.fitness.roads, tracks_dir)
        _, start = pin_pretrained(config, runs_dir, run)
        settings, rng = to_ga_settings(config), make_rng(config.seed)
        founders = None if start is None else pretrained_founders(start.network, settings, rng)
        return GALearner(settings, track, rng, founders)
    if isinstance(config, ESRunConfig):
        track = load_tracks(config.fitness.roads, tracks_dir)
        return ESLearner(to_es_settings(config), track, make_rng(config.seed))
    if isinstance(config, NeatRunConfig):
        track = load_tracks(config.fitness.roads, tracks_dir)
        return NeatLearner(to_neat_settings(config), track, make_rng(config.seed))
    if isinstance(config, ReinforceRunConfig | ActorCriticRunConfig | PPORunConfig):
        return _rl_learner(config, tracks_dir, runs_dir, run, datasets_dir)
    if isinstance(config, ImitationRunConfig):
        _, dataset = pin_dataset(config, datasets_dir)
        return ImitationLearner(to_imitation_settings(config), dataset, make_rng(config.seed))
    if isinstance(config, DaggerRunConfig):
        _, dataset = pin_dataset(config, datasets_dir)
        roads = load_tracks(config.dagger.roads, tracks_dir)
        return DaggerLearner(to_dagger_settings(config), dataset, roads, make_rng(config.seed))
    toy = to_toy_config(config)
    return ToyLearner(toy, make_rng(toy.seed))


def dataset_roads_meta(dataset: DemoDataset) -> dict[str, Any]:
    """``{"tracks": [...]}`` for a dataset on several roads (v2, limitation L5.1b, ADR-108), to go
    into a run's ``meta.json`` beside the dataset's id; nothing for a dataset on one road, so such
    a run's ``meta.json`` stays as before."""
    roads = dataset.roads
    return {"tracks": roads} if len(roads) > 1 else {}


def rl_env(
    config: RLRunConfig, tracks_dir: str | Path = DEFAULT_TRACKS_DIR
) -> TrackEnv | MultiTrackEnv:
    """The training world an RL config describes: N cars on its training track (or spread over
    its training roads, car i on road i mod K: ``MultiTrackEnv``, limitation L5.1a), its start
    ranges and its reward (both refuse a road that is not a training road as well)."""
    env = config.environment
    roads = load_tracks(env.roads, tracks_dir)
    settings = {
        "target_laps": env.target_laps,
        "lateral_m": env.start_lateral,
        "heading_rad": env.start_heading,
        "reward": to_reward_params(config),
    }
    if env.tracks is None:
        return TrackEnv(roads[0], env.cars, **settings)
    return MultiTrackEnv(roads, env.cars, **settings)


def _rl_learner(
    config: RLRunConfig,
    tracks_dir: str | Path,
    runs_dir: str | Path,
    run: str | Path | None,
    datasets_dir: str | Path = DEFAULT_DATASETS_DIR,
) -> Learner:
    """REINFORCE, the actor-critic or PPO for ``config``, from ``make_rng(seed)``."""
    env, rng = rl_env(config, tracks_dir), make_rng(config.seed)
    if isinstance(config, PPORunConfig):
        _, start = pin_pretrained(config, runs_dir, run)
        _, demos = pin_keep_frames(config, datasets_dir)
        network = None if start is None else start.network
        return PPOLearner(to_ppo_settings(config), env, rng, network, demos)
    if isinstance(config, ActorCriticRunConfig):
        return ActorCriticLearner(to_actor_critic_settings(config), env, rng)
    return ReinforceLearner(to_reinforce_settings(config), env, rng)


def train_imitation_run(
    config: ImitationRunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None = None,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    on_start: Callable[[RunStore], None] | None = None,
    datasets_dir: str | Path = DEFAULT_DATASETS_DIR,
) -> ImitationRunResult:
    """Train one behavioural-cloning run described by ``config`` under ``runs_dir``.

    Steps: pin the dataset (:func:`pin_dataset`); build the learner from ``make_rng(seed)``;
    create the run folder with the pinned, resolved config, and in ``meta.json`` the dataset's
    id, checksum and frame count and the held-back episodes (``on_start(store)`` is called then);
    then :func:`run` for ``training.epochs`` units with the config's exams and
    ``checkpoint_every`` settings.
    """
    pinned, dataset = pin_dataset(config, datasets_dir)
    learner = ImitationLearner(to_imitation_settings(pinned), dataset, make_rng(pinned.seed))
    meta = {
        **(extra_meta or {}),
        "dataset": {
            "id": pinned.data.dataset,
            "sha256": pinned.data.sha256,
            "demo_frames": dataset.n_frames,
            "train_frames": int(learner.x_train.shape[0]),
            "val_episodes": learner.val_episodes,
            **dataset_roads_meta(dataset),
        },
    }
    store = RunStore.create(runs_dir, learner.name, pinned.tag, resolved(pinned), extra_meta=meta)
    if on_start is not None:
        on_start(store)
    status = run(
        learner,
        store,
        Budget(units=pinned.training.epochs),
        exams=pinned.exams,
        tracks_dir=tracks_dir,
        checkpoint_every=pinned.checkpoint_every,
    )
    metrics = store.read_metrics()
    finite = [m for m in metrics if m["loss"] is not None]
    last = finite[-1] if finite else {}
    return ImitationRunResult(store, status, len(metrics), last.get("loss"), last.get("val_loss"))


@dataclass(frozen=True)
class DaggerRunResult:
    """What ``train_dagger_run`` reports: the folder, the status, rounds, the last losses, the
    teacher queries spent and the id of the dataset of collected frames (None if none)."""

    store: RunStore
    status: str
    rounds_done: int
    end_loss: float | None  # training loss after the last finite round; None if none finished
    end_val_loss: float | None  # validation loss then; None without a validation set
    end_onpolicy_loss: float | None  # the last collection drive's on-policy error
    teacher_queries: int
    dagger_dataset: str | None


def save_dagger_dataset(
    store: RunStore, learner: DaggerLearner, datasets_dir: str | Path = DEFAULT_DATASETS_DIR
) -> str | None:
    """Save the frames a DAgger run collected as a dataset v1 (teacher kind ``dagger``) in
    ``datasets_dir``, tagged with the run's tag, and name it in ``meta.json`` as
    ``dagger_dataset`` (ADR-049, D4A). Returns its id, or None when nothing was collected.

    The name is written after the run has ended, so after :func:`run`'s or :func:`resume`'s last
    database write; the run is therefore copied into the database mirror once more, as after
    ``nd exam`` (limitation L6.8).
    """
    dataset = collected_dataset(learner)
    if dataset is None:
        return None
    provenance = {**_git_info(), "dagger_run": store.path.name}
    folder = save_dataset(dataset, datasets_dir, store.read_config()["tag"], provenance)
    store.update_meta(dagger_dataset=folder.name)
    mirror = _mirror_of(store)
    mirror.sync_run(store)
    mirror.close()
    return folder.name


def dagger_result(store: RunStore, status: str, saved: str | None) -> DaggerRunResult:
    """The :class:`DaggerRunResult` of a finished run, read from its folder (also after
    ``nd resume``)."""
    metrics = store.read_metrics()
    finite = [m for m in metrics if m["loss"] is not None]
    last = finite[-1] if finite else {}
    drives = [m["onpolicy_loss"] for m in metrics if m.get("onpolicy_loss") is not None]
    return DaggerRunResult(
        store,
        status,
        len(metrics),
        last.get("loss"),
        last.get("val_loss"),
        drives[-1] if drives else None,
        metrics[-1]["teacher_queries_total"] if metrics else 0,
        saved,
    )


def train_dagger_run(
    config: DaggerRunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None = None,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    on_start: Callable[[RunStore], None] | None = None,
    datasets_dir: str | Path = DEFAULT_DATASETS_DIR,
) -> DaggerRunResult:
    """Train one DAgger run described by ``config`` under ``runs_dir`` (task 6.6).

    Steps: pin the dataset (:func:`pin_dataset`); build the learner from ``make_rng(seed)``;
    create the run folder with the pinned, resolved config and, in ``meta.json``, the dataset as
    for imitation (``on_start(store)`` is called then); :func:`run` for ``dagger.rounds`` units
    with the config's exams and ``checkpoint_every``; then save the collected frames
    (:func:`save_dagger_dataset`).
    """
    pinned, dataset = pin_dataset(config, datasets_dir)
    roads = load_tracks(pinned.dagger.roads, tracks_dir)
    learner = DaggerLearner(to_dagger_settings(pinned), dataset, roads, make_rng(pinned.seed))
    meta = {
        **(extra_meta or {}),
        "dataset": {
            "id": pinned.data.dataset,
            "sha256": pinned.data.sha256,
            "demo_frames": dataset.n_frames,
            "train_frames": int(learner.x_train.shape[0]),
            "val_episodes": learner.val_episodes,
            **dataset_roads_meta(dataset),
        },
    }
    store = RunStore.create(runs_dir, learner.name, pinned.tag, resolved(pinned), extra_meta=meta)
    if on_start is not None:
        on_start(store)
    status = run(
        learner,
        store,
        Budget(units=pinned.dagger.rounds),
        exams=pinned.exams,
        tracks_dir=tracks_dir,
        checkpoint_every=pinned.checkpoint_every,
    )
    saved = save_dagger_dataset(store, learner, datasets_dir)
    return dagger_result(store, status, saved)


def train_random_search_run(
    config: RandomSearchRunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None = None,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    on_start: Callable[[RunStore], None] | None = None,
) -> RandomSearchRunResult:
    """Train one random-search run described by ``config`` under ``runs_dir``.

    Steps: build the learner from ``make_rng(seed)``; create the run folder with the resolved
    config (``on_start(store)`` is called then, as in :func:`train_toy_run`); then :func:`run`
    with the config's budget and exams setting.
    """
    return _train_search_run(config, runs_dir, extra_meta, tracks_dir, on_start)


def _pin_start(config: Any, runs_dir: str | Path, extra_meta: dict | None) -> tuple[Any, Any]:
    """Pin a GA or PPO config's pretrained run and note it in the run's extra meta fields. A
    ``pretrained`` entry the caller already has (a sweep pins once) is kept."""
    if not isinstance(config, GARunConfig | PPORunConfig) or config.pretrained is None:
        return config, extra_meta
    pinned, start = pin_pretrained(config, runs_dir)
    assert start is not None
    return pinned, {"pretrained": start.source, **(extra_meta or {})}


def _train_search_run(
    config: RandomSearchRunConfig | GARunConfig | ESRunConfig | NeatRunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None,
    tracks_dir: str | Path,
    on_start: Callable[[RunStore], None] | None,
) -> RandomSearchRunResult:
    """The steps of :func:`train_random_search_run`, for random search, the GA, ES and NEAT."""
    config, extra_meta = _pin_start(config, runs_dir, extra_meta)
    data = resolved(config)
    learner = learner_from_config(data, tracks_dir, runs_dir=runs_dir)
    store = RunStore.create(runs_dir, learner.name, config.tag, data, extra_meta=extra_meta)
    keep_start_network(store, config, runs_dir)
    if on_start is not None:
        on_start(store)
    budget = Budget(**config.budget.model_dump())
    every = getattr(config, "checkpoint_every", None)  # the GA's and ES's (L12.2, ADR-147)
    status = run(
        learner, store, budget, exams=config.exams, tracks_dir=tracks_dir, checkpoint_every=every
    )
    metrics = store.read_metrics()
    last = metrics[-1] if metrics else {}
    return RandomSearchRunResult(
        store, status, len(metrics), last.get("best_fitness"), last.get("best_unit", 0)
    )


def train_ga_run(
    config: GARunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None = None,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    on_start: Callable[[RunStore], None] | None = None,
) -> RandomSearchRunResult:
    """Train one genetic-algorithm run described by ``config`` under ``runs_dir`` (task 7.5).

    The same steps as :func:`train_random_search_run`: the learner from ``make_rng(seed)``, the
    run folder with the resolved config, then :func:`run` with the budget and exams setting.
    One unit is one generation; each adds a line to ``extra/population.jsonl``.
    """
    return _train_search_run(config, runs_dir, extra_meta, tracks_dir, on_start)


def train_es_run(
    config: ESRunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None = None,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    on_start: Callable[[RunStore], None] | None = None,
) -> RandomSearchRunResult:
    """Train one Evolution Strategies run described by ``config`` under ``runs_dir`` (task 9A.2).

    The same steps as :func:`train_ga_run`: the learner from ``make_rng(seed)``, the run folder
    with the resolved config, then :func:`run` with the budget and exams setting. One unit is one
    generation; each adds a line to ``extra/population.jsonl``. The reported best fitness is the
    best centre's (ADR-073).
    """
    return _train_search_run(config, runs_dir, extra_meta, tracks_dir, on_start)


def train_neat_run(
    config: NeatRunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None = None,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    on_start: Callable[[RunStore], None] | None = None,
) -> RandomSearchRunResult:
    """Train one NEAT run described by ``config`` under ``runs_dir`` (task 9B.4a, ADR-080).

    The same steps as :func:`train_ga_run`: the learner from ``make_rng(seed)``, the run folder
    with the resolved config, then :func:`run` with the budget and exams setting. One unit is one
    generation; each adds a line to ``extra/population.jsonl`` and ``extra/species.jsonl``, and
    every checkpoint is a DAG network file.
    """
    return _train_search_run(config, runs_dir, extra_meta, tracks_dir, on_start)


@dataclass(frozen=True)
class RLRunResult:
    """What ``train_reinforce_run``, ``train_actor_critic_run`` and ``train_ppo_run`` report:
    the folder, the status, the policy updates done, the best mean (undiscounted) return of a
    rollout and the update that drove it, and the last update's mean return."""

    store: RunStore
    status: str
    units_done: int
    best_return: float | None  # None if no update finished
    best_unit: int
    last_return: float | None


def _train_rl_run(
    config: RLRunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None,
    tracks_dir: str | Path,
    on_start: Callable[[RunStore], None] | None,
    datasets_dir: str | Path = DEFAULT_DATASETS_DIR,
) -> RLRunResult:
    """The steps of every RL ``train_*_run``: the learner from ``make_rng(seed)``, the run folder
    with the resolved config (``on_start(store)`` then), :func:`run` with the budget and exams.
    A PPO config's kept frames are pinned in ``datasets_dir`` first (L11.1, ADR-140)."""
    config, extra_meta = _pin_start(config, runs_dir, extra_meta)
    config, _ = pin_keep_frames(config, datasets_dir)
    data = resolved(config)
    learner = learner_from_config(data, tracks_dir, datasets_dir, runs_dir=runs_dir)
    store = RunStore.create(runs_dir, learner.name, config.tag, data, extra_meta=extra_meta)
    keep_start_network(store, config, runs_dir)
    if on_start is not None:
        on_start(store)
    budget = Budget(**config.budget.model_dump())
    status = run(learner, store, budget, exams=config.exams, tracks_dir=tracks_dir)
    metrics = store.read_metrics()
    last = metrics[-1] if metrics else {}
    return RLRunResult(
        store,
        status,
        len(metrics),
        last.get("best_return"),
        last.get("best_unit", 0),
        last.get("mean_return"),
    )


def train_reinforce_run(
    config: ReinforceRunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None = None,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    on_start: Callable[[RunStore], None] | None = None,
    datasets_dir: str | Path = DEFAULT_DATASETS_DIR,
) -> RLRunResult:
    """Train one REINFORCE run described by ``config`` under ``runs_dir`` (task 10.7b).

    The learner and its world from ``make_rng(seed)``, the run folder with the resolved config,
    then :func:`run` with the budget and exams setting. One unit is one policy update; each adds
    a line to ``extra/episodes.jsonl``.
    """
    return _train_rl_run(config, runs_dir, extra_meta, tracks_dir, on_start, datasets_dir)


def train_actor_critic_run(
    config: ActorCriticRunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None = None,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    on_start: Callable[[RunStore], None] | None = None,
    datasets_dir: str | Path = DEFAULT_DATASETS_DIR,
) -> RLRunResult:
    """Train one actor-critic run described by ``config`` under ``runs_dir`` (task 10.7b).

    As :func:`train_reinforce_run`; each update also saves the critic that judged it in
    ``extra/critic/unit_<u>.npz``.
    """
    return _train_rl_run(config, runs_dir, extra_meta, tracks_dir, on_start, datasets_dir)


def train_ppo_run(
    config: PPORunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None = None,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    on_start: Callable[[RunStore], None] | None = None,
    datasets_dir: str | Path = DEFAULT_DATASETS_DIR,
) -> RLRunResult:
    """Train one PPO run described by ``config`` under ``runs_dir`` (task 10.7b).

    As :func:`train_actor_critic_run`.
    """
    return _train_rl_run(config, runs_dir, extra_meta, tracks_dir, on_start, datasets_dir)


_RL_TRAINERS: dict[type, Callable[..., RLRunResult]] = {
    ReinforceRunConfig: train_reinforce_run,
    ActorCriticRunConfig: train_actor_critic_run,
    PPORunConfig: train_ppo_run,
}


def train_rl_run(
    config: RLRunConfig,
    runs_dir: str | Path,
    extra_meta: dict | None = None,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    on_start: Callable[[RunStore], None] | None = None,
    datasets_dir: str | Path = DEFAULT_DATASETS_DIR,
) -> RLRunResult:
    """The ``train_*_run`` of ``config``'s RL method (for ``nd train`` and ``nd sweep``)."""
    return _RL_TRAINERS[type(config)](
        config, runs_dir, extra_meta, tracks_dir, on_start, datasets_dir
    )


_SEED_PART = re.compile(r"^(\d+)(?:-(\d+))?$")


def parse_seeds(spec: str) -> list[int]:
    """Seeds from a list such as ``0-4``, ``0,2,7`` or ``0-2,5`` (ranges include both ends).

    Raises ``ValueError`` for an empty list, a reversed range, a repeated seed or anything that
    is not whole numbers >= 0.
    """
    seeds: list[int] = []
    for part in spec.replace(" ", "").split(","):
        match = _SEED_PART.match(part)
        if not match:
            raise ValueError(f"bad seed list {spec!r}: use e.g. 0-4 or 0,2,7")
        first = int(match.group(1))
        last = int(match.group(2)) if match.group(2) is not None else first
        if last < first:
            raise ValueError(f"bad seed range {part!r}: the end is before the start")
        seeds.extend(range(first, last + 1))
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seed list {spec!r} repeats a seed")
    return seeds


def sweep_seeds(
    config: RunConfig,
    seeds: list[int],
    runs_dir: str | Path,
    when: datetime | None = None,
    study: str | None = None,
    datasets_dir: str | Path = DEFAULT_DATASETS_DIR,
    on_start: Callable[[RunStore], None] | None = None,
) -> tuple[str, list[Any]]:
    """Train ``config`` once per seed; returns the sweep id and one result per trained seed.

    The sweep id is ``<YYYYMMDD-HHMMSS>-<method>-<tag>`` (formed like a run id; the method is
    ``toy_<task>``, ``random_search``, ``imitation``, ``dagger``, ``ga``, ``es``, ``neat``,
    ``reinforce``, ``actor_critic`` or ``ppo``).
    Run k gets seed k, tag ``<tag>-s<k>`` (so its resolved config re-creates it on its own) and
    ``"sweep": <id>`` in its ``meta.json``, plus ``"study": <study>`` when ``study`` is given
    (ADR-043). Runs are trained one after another. An imitation or DAgger config's dataset is
    pinned once, before the first run, so every seed learns from the same frames even if a newer
    dataset is recorded meanwhile; a GA or PPO config's pretrained run likewise (every seed then
    starts from the same network). ``on_start(store)`` is called as each run's folder exists.

    A sweep ends early when one of its runs was asked to stop (stop reason "stopped", limitation
    L5.8, ADR-118): whoever stops it wants the training to end, not the next seed to start. The
    results are then shorter than ``seeds``.
    """
    if not seeds:
        raise ValueError("need at least one seed")
    when = when or datetime.now(UTC)
    label = f"toy_{config.task}" if isinstance(config, ToyRunConfig) else config.method
    sweep_id = f"{when:%Y%m%d-%H%M%S}-{label}-{config.tag}"
    if isinstance(config, ImitationRunConfig | DaggerRunConfig):
        config, _ = pin_dataset(config, datasets_dir)
    config, _ = pin_keep_frames(config, datasets_dir)  # every seed keeps the same frames (L11.1)
    config, start_meta = _pin_start(config, runs_dir, None)
    results = []
    for seed in seeds:
        one = parse_config(resolved(config), seed=seed, tag=f"{config.tag}-s{seed}")
        meta = {"sweep": sweep_id} if study is None else {"sweep": sweep_id, "study": study}
        meta |= start_meta or {}
        if isinstance(one, ToyRunConfig):
            results.append(train_toy_run(one, runs_dir, extra_meta=meta, on_start=on_start))
        elif isinstance(one, ImitationRunConfig):
            results.append(
                train_imitation_run(
                    one, runs_dir, extra_meta=meta, datasets_dir=datasets_dir, on_start=on_start
                )
            )
        elif isinstance(one, DaggerRunConfig):
            results.append(
                train_dagger_run(
                    one, runs_dir, extra_meta=meta, datasets_dir=datasets_dir, on_start=on_start
                )
            )
        elif isinstance(one, GARunConfig):
            results.append(train_ga_run(one, runs_dir, extra_meta=meta, on_start=on_start))
        elif isinstance(one, ESRunConfig):
            results.append(train_es_run(one, runs_dir, extra_meta=meta, on_start=on_start))
        elif isinstance(one, NeatRunConfig):
            results.append(train_neat_run(one, runs_dir, extra_meta=meta, on_start=on_start))
        elif isinstance(one, ReinforceRunConfig | ActorCriticRunConfig | PPORunConfig):
            results.append(
                train_rl_run(
                    one, runs_dir, extra_meta=meta, on_start=on_start, datasets_dir=datasets_dir
                )
            )
        else:
            results.append(
                train_random_search_run(one, runs_dir, extra_meta=meta, on_start=on_start)
            )
        if results[-1].store.read_meta().get("stop_reason") == "stopped":
            break
    return sweep_id, results
