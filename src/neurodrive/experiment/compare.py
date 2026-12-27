"""Comparing methods on the Driving Exam (task 8.1, ADR-069).

Loss, fitness and reward are each method's own objective; the Driving Exam is the one yardstick
every network takes (docs/EXPERIMENT_PROTOCOL.md §2.3). This module gathers, for runs of any
method that takes the exam, what each examined checkpoint scored and what the run had spent by
then, and summarises the seeds of each group (a sweep, or a single run):

* **Budget currencies.** b_s(u) is what seed s had spent when it saved checkpoint u, read from
  the metrics line of unit u: environment steps (``env_steps_total``), demonstration frames
  (``demo_frames_total``), teacher queries (``teacher_queries_total``), training time
  (``wall_clock_s``, exams left out) or the unit u itself. At u = 0 every budget is 0.
* **Step-hold value.** y_s(x), a seed's score after spending x, is the score of its latest
  examined checkpoint u with b_s(u) ≤ x: "what you would have if training stopped at x".
* **Group curve.** The x positions are every b_s(u) of every seed from the largest first budget
  to X = min_s B_s, the smallest final budget, so every seed has a value at every point. At each x
  the curve is the median, Q1 and Q3 of the seeds' step-hold values (``stats.summarise``).
  Example: seeds A (0, 100, 300 → 0, 0.4, 0.6), B (0, 200, 250 → 0, 0.2, 0.8) and C (0, 150, 260
  → 0, 0.5, 0.5) give X = 250, points 0, 100, 150, 200, 250 and medians 0, 0, 0.4, 0.4, 0.5. A
  group whose budgets are all 0 in a currency (imitation on environment steps) has the single
  point 0 and is *flat*.
* **Checkpoint selection** for the table: the ``last`` examined checkpoint, the one chosen on
  the ``training`` track (highest training completion rate, then highest training median
  progress, then the earliest), or the one chosen on the ``validation`` roads (highest
  validation score V, then the earliest; limitation L5.2, ADR-109). A run trained on several
  roads reads its training rule from drives on its own training roads instead of the exam's
  training track. No rule reads a held-out number (protocol §2.8). A run with one examined
  checkpoint (a baseline) has nothing to choose: every rule returns it.
* **Native panels.** Each method's own metric (validation loss for imitation and DAgger, best
  fitness so far for the GA and random search) per unit, median and IQR across seeds
  (``stats.curve_bands``), one panel per method, metric and fitness formula: never a shared axis.
* **Budget table** (task 8.2, ADR-070). Every currency for every group at once, median [Q1, Q3]
  over the seeds, twice: for the **whole run** (its last metrics line, so a unit that diverged
  after the last checkpoint counts) and at the **reported checkpoint**. With the ``training``
  rule it adds the **selection steps** S: the car-steps of the training-track exam drives of
  *every* examined checkpoint, unit 0 included, since the rule compares them all (the
  training-road drives for a run on several roads, the validation drives for ``validation``);
  the ``last`` rule compares nothing and has none. Three seeds' whole-run steps 100, 200, 400 read
  200 [150, 300]; checkpoints whose training drives took 300, 250, 400 steps give S = 950.
* **The schedule of chances** (limitation L8.2, ADR-129). Under ``schedule="all"`` (the default)
  a rule compares every examined checkpoint, so a method examined more often has more chances to
  be picked (S7: imitation 109, DAgger 11). Under ``"equal"`` every run is read at the same
  number K = ``EQUAL_CHANCES`` = 10 of its checkpoints (``equal_schedule``): with u_1 < ... < u_n
  its examined units from 1 on (unit 0, the untrained network, is never a candidate) and U = u_n,
  the targets are t_j = U^(j / (K - 1)), j = 0 .. K - 1, evenly spaced on a log scale from 1 to
  U, and each target in turn takes the free unit nearest to it on that scale (the smaller one on
  a tie). A run with n <= K keeps all n. Imitation examined every epoch to 300 keeps epochs 1, 2,
  4, 7, 13, 24, 45, 84, 159 and 300. The candidates depend only on the units, never on a score;
  every rule, and the selection steps, read only them.
* **Groups and intervals** (limitation L8.3, ADR-130). Groups are sweeps (``group_by="sweep"``,
  the default) or a study's arms (``"arm"``): every run with a ``study`` in its ``meta.json``
  joins the group ``<study>/<method>/<arm>``, where the arm is its tag without the trailing
  ``-s<seed>`` (``s7b-ga-s50`` -> ``s7b-ga``); a run without a study keeps its sweep. Every group
  gets a 95 % bootstrap interval of each exam number's median over its seeds
  (``stats.bootstrap_median_ci``, 10,000 draws, seed 2026, a fresh generator for every number),
  and every group but the reference (the first learning group, or the one named) its difference
  from the reference in the asked number: median(group) - median(reference), with the unpaired
  interval of ``stats.bootstrap_median_difference``; it is *clear* when the interval excludes 0.
  Example: seeds 0.7, 0.8, 0.9 against 0.6, 0.7, 0.8 give +0.10.
* **Both stages of a hybrid** (limitation L11.5, ADR-139). A run whose network came from a first
  stage keeps only its own part in its metrics lines (ADR-089): a fine-tuned GA or PPO run
  (``meta.json``'s ``pretrained``) and a student whose dataset a trained network recorded (the
  dataset's teacher, ``distill.paying_teacher``). Under ``stages="both"`` (the default) the first
  stage's cost c, what it had spent when it handed its network over, is added to every
  checkpoint's and to the whole run's budget: B(u) = c + b(u) for environment steps, demonstration
  frames and teacher queries (training time and the unit stay the run's own: the first stage's
  time is not recorded with the run), and the first stage's selection steps S_first, the exam
  drives its rule read to choose the network, to S. Example (Study S10, imitation -> PPO, seed
  20): c = 39,338 frames; PPO's unit 1 drove 4,472 car-steps, so B = 4,472 + 39,338 = 43,810, S10's
  X; S = 313,547 + 898,875 = 1,212,422. ``stages="second"`` shows the run's own part, as before;
  a run without a first stage is the same either way. The budget table shows the first stage's
  cost on its own line in both modes.
"""

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from neurodrive.core.rng import make_rng
from neurodrive.experiment.stats import (
    Summary,
    bootstrap_median_ci,
    bootstrap_median_difference,
    curve_bands,
    summarise,
)
from neurodrive.experiment.store import NOISY_EXAMS, RunStore
from neurodrive.learn.hybrid.distill import paying_teacher
from neurodrive.learn.supervised.demos import META_FILE

BUDGETS = ("env_steps", "demo_frames", "teacher_queries", "wall_clock", "unit")
BUDGET_FIELDS = {
    "env_steps": "env_steps_total",
    "demo_frames": "demo_frames_total",
    "teacher_queries": "teacher_queries_total",
    "wall_clock": "wall_clock_s",
}
EXAM_METRICS = {
    "training_completion": ("training", "completion_rate"),
    "training_progress": ("training", "progress_frac_median"),
    "heldout_completion": ("heldout", "completion_rate"),
    "heldout_progress": ("heldout", "progress_frac_median"),
    "heldout_crash": ("heldout", "crash_rate"),
}
SELECTIONS = ("last", "training", "validation")
SCHEDULES = ("all", "equal")  # limitation L8.2, ADR-129
EQUAL_CHANCES = 10
GROUPINGS = ("sweep", "arm")  # limitation L8.3, ADR-130
STAGES = ("both", "second")  # limitation L11.5, ADR-139
FIRST_STAGE_COSTS = ("env_steps", "demo_frames", "teacher_queries")  # what a first stage records
INTERVAL_SEED = 2026  # the studies' bootstrap seed
# Made only when named: two_neurons, the braking driver of study S1c (ADR-100), and the racing
# experts (ADR-112).
BASELINE_METHODS = frozenset(
    {
        "random_network",
        "hand_neuron",
        "scripted_expert",
        "two_neurons",
        "racing_expert",
        "racing_expert_full",
    }
)
FITNESS_METHODS = frozenset({"ga", "random_search", "es", "neat"})
LOSS_METHODS = frozenset({"imitation", "dagger"})
RETURN_METHODS = frozenset({"reinforce", "actor_critic", "ppo"})  # task 10.7b, ADR-085


@dataclass(frozen=True)
class CardNumbers:
    """What the comparison reads from one exam card: its version and the five exam numbers."""

    exam_version: int
    exam: dict[str, float]
    training_steps: int = 0  # car-steps of the card's training-track drives (task 8.2)


def card_numbers(card: dict[str, Any]) -> CardNumbers:
    """The exam version, the numbers of ``EXAM_METRICS`` and the training-track car-steps (the sum
    of ``steps`` over the training tracks' episodes) from an exam card (exam v1 JSON)."""
    exam = {name: float(card[part][field]) for name, (part, field) in EXAM_METRICS.items()}
    steps = sum(
        int(e["steps"]) for t in card["tracks"] if t["split"] == "train" for e in t["episodes"]
    )
    return CardNumbers(int(card["exam_version"]), exam, steps)


def read_card(path: Path) -> CardNumbers:
    """Read the exam card at ``path`` (the default reader; the server passes a cached one)."""
    return card_numbers(json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Checkpoint:
    """One examined checkpoint: its unit, the budgets spent by then and its exam numbers."""

    unit: int
    budget: dict[str, float]
    exam: dict[str, float]
    training_steps: int = 0  # car-steps of this checkpoint's training-track exam drives
    # limitation L5.2, ADR-109 (None where ``nd validate`` has not driven this checkpoint):
    validation: float | None = None  # V, average progress on the validation roads
    validation_steps: int = 0  # car-steps of those drives
    roads_training: tuple[float, float] | None = None  # (T, G) on a multi-road run's own roads
    roads_training_steps: int = 0
    # limitation L10.1b, ADR-134: the noisy card's exam numbers (an RL run's checkpoint driven
    # with its policy's noise), None without one; no selection rule reads them
    noisy: dict[str, float] | None = None


@dataclass(frozen=True)
class NativeSeries:
    """A run's own training metric per unit (``None`` where it diverged)."""

    metric: str
    objective: str  # "loss" (lower is better), "fitness" or "return" (higher is better)
    formula: str | None  # the fitness formula, for fitness only
    unit: list[int]
    values: list[float | None]
    diverged: bool


@dataclass(frozen=True)
class FirstStage:
    """What a hybrid's first stage had spent when it handed its network over (limitation L11.5):
    ``kind`` "pretrained" (a fine-tuned run's ``meta.json``) or "teacher" (a student's dataset),
    the run and unit it came from, its method, its ``cost`` in ``FIRST_STAGE_COSTS`` and the
    selection steps its rule read (0 when a unit was named)."""

    kind: str
    run: str | None
    unit: int | None
    method: str | None
    cost: dict[str, float]
    selection_steps: int


def _first_stage(kind: str, source: dict[str, Any]) -> FirstStage | None:
    cost = source.get("cost")
    if not isinstance(cost, dict):
        return None
    unit = source.get("unit")
    return FirstStage(
        kind=kind,
        run=source.get("run"),
        unit=int(unit) if isinstance(unit, int) else None,
        method=source.get("method"),
        cost={k: float(cost.get(k) or 0.0) for k in FIRST_STAGE_COSTS},
        selection_steps=int(source.get("selection_steps") or 0),
    )


def first_stage(
    meta: dict[str, Any], config: dict[str, Any], datasets_dir: str | Path | None
) -> FirstStage | None:
    """The first stage of a run (limitation L11.5), from JSON files only, or None:

    1. ``meta.json``'s ``pretrained`` with a ``cost`` (a GA or PPO run fine-tuned from another
       run's network, ADR-089);
    2. otherwise, when the run learned from a dataset (``meta.json``'s ``dataset.id``, else the
       config's ``data.dataset``) and ``datasets_dir`` holds it, that dataset's ``meta.json``
       teacher when ``distill.paying_teacher`` says its cost counts (a trained network, ADR-088);
    3. otherwise none: a run from random weights, a scripted expert's or a person's dataset, or a
       dataset that is not in ``datasets_dir``."""
    if isinstance(meta.get("pretrained"), dict):
        return _first_stage("pretrained", meta["pretrained"])
    if datasets_dir is None:
        return None
    dataset, data = meta.get("dataset"), config.get("data")
    name = dataset.get("id") if isinstance(dataset, dict) else None
    if name is None and isinstance(data, dict):
        name = data.get("dataset")
    if not isinstance(name, str) or not name:
        return None
    path = Path(datasets_dir) / name / META_FILE
    if not path.is_file():
        return None
    params = paying_teacher(json.loads(path.read_text(encoding="utf-8")))
    return None if params is None else _first_stage("teacher", params)


@dataclass(frozen=True)
class RunSeries:
    """Everything the comparison needs from one run folder."""

    run_id: str
    method: str
    group_id: str
    seed: int | None
    exam_version: int
    checkpoints: tuple[Checkpoint, ...]  # in unit order
    native: NativeSeries | None
    total: dict[str, float] | None = None  # the whole run's budgets (last metrics line), task 8.2
    several_roads: bool = False  # trained on a list of roads (limitation L5.1a, ADR-106)
    study: str | None = None  # meta.json's study (limitation L8.3)
    tag: str = ""
    first_stage: FirstStage | None = None  # limitation L11.5, ADR-139
    first_selection: int = 0  # S_first, added to the selection steps once counted (``counted``)

    def final_budget(self, budget: str) -> float:
        return self.checkpoints[-1].budget[budget]

    def run_total(self) -> dict[str, float]:
        """What the whole run spent: its last metrics line (all zeros without one, a baseline);
        without ``total`` the last checkpoint's budgets."""
        return dict(self.total) if self.total is not None else dict(self.checkpoints[-1].budget)


def budget_at(records: dict[int, dict[str, Any]], unit: int) -> dict[str, float]:
    """The budgets spent when checkpoint ``unit`` was saved: from the metrics line of that unit
    (0 for unit 0, before any training). ``ValueError`` if a later unit has no metrics line."""
    if unit == 0:
        return dict.fromkeys(BUDGETS, 0.0)
    if unit not in records:
        raise ValueError(f"checkpoint {unit} has an exam card but no metrics line")
    line = records[unit]
    spent = {name: float(line.get(field) or 0.0) for name, field in BUDGET_FIELDS.items()}
    return {**spent, "unit": float(unit)}


def run_total(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """The whole run's budgets: the last metrics line's totals and unit (0 without lines)."""
    if not records:
        return dict.fromkeys(BUDGETS, 0.0)
    return budget_at({int(r["unit"]): r for r in records[-1:]}, int(records[-1]["unit"]))


def native_series(
    method: str, config: dict[str, Any], meta: dict[str, Any], records: Sequence[dict[str, Any]]
) -> NativeSeries | None:
    """The run's own metric: validation loss (or the training loss without a validation set) for
    imitation and DAgger, best fitness so far for the GA and random search, for ES the best
    centre's fitness so far (task 9A.2), and for REINFORCE, the actor-critic and PPO the mean
    undiscounted return of each update's rollout (``mean_return``, task 10.7b, ADR-085: RL's
    learning curve, drops included); None otherwise."""
    if not records:
        return None
    diverged = meta.get("status") == "diverged" or bool(records[-1].get("diverged"))
    if method in LOSS_METHODS:
        metric = "val_loss" if any(r.get("val_loss") is not None for r in records) else "loss"
        objective, formula = "loss", None
    elif method in FITNESS_METHODS:
        metric, objective = "best_fitness", "fitness"
        formula = str((config.get("fitness") or {}).get("formula", "time_bonus"))
    elif method in RETURN_METHODS:
        metric, objective, formula = "mean_return", "return", None
    else:
        return None
    values = [None if r.get(metric) is None else float(r[metric]) for r in records]
    return NativeSeries(
        metric, objective, formula, [int(r["unit"]) for r in records], values, diverged
    )


def run_series(
    store: RunStore,
    read: Callable[[Path], CardNumbers] = read_card,
    datasets_dir: str | Path | None = None,
) -> RunSeries | None:
    """The examined checkpoints of the run in ``store`` (None when it has no exam card), with
    their own budgets, and its first stage (``first_stage``; a student's teacher only when
    ``datasets_dir`` holds its dataset)."""
    units = store.exam_units()
    if not units:
        return None
    meta, config, records = store.read_meta(), store.read_config(), store.read_metrics()
    by_unit = {int(r["unit"]): r for r in records}
    cards = {u: read(store.path / "exams" / f"unit_{u}.json") for u in units}
    noisy = {  # an RL run's noisy cards (ADR-134), at examined units only
        u: read(store.path / NOISY_EXAMS / f"unit_{u}.json").exam
        for u in store.noisy_exam_units()
        if u in cards
    }
    versions = {c.exam_version for c in cards.values()}
    if len(versions) != 1:
        raise ValueError(f"run {store.path.name} has exam cards of versions {sorted(versions)}")
    seed = config.get("seed")
    return RunSeries(
        run_id=store.path.name,
        method=meta["method"],
        group_id=meta.get("sweep") or store.path.name,
        seed=seed if isinstance(seed, int) else None,
        exam_version=versions.pop(),
        checkpoints=tuple(
            _with_selection(
                store,
                Checkpoint(
                    u,
                    budget_at(by_unit, u),
                    cards[u].exam,
                    cards[u].training_steps,
                    noisy=noisy.get(u),
                ),
            )
            for u in units
        ),
        native=native_series(meta["method"], config, meta, records),
        total=run_total(records),
        several_roads=trained_on_several_roads(config, meta),
        study=meta.get("study"),
        tag=str(meta.get("tag") or ""),
        first_stage=first_stage(meta, config, datasets_dir),
    )


def counted(series: RunSeries) -> RunSeries:
    """``series`` with its first stage's cost added (limitation L11.5): c to every checkpoint's
    and the whole run's environment steps, demonstration frames and teacher queries, and S_first
    kept for the selection steps; ``series`` itself when it has no first stage."""
    first = series.first_stage
    if first is None:
        return series

    def plus(budget: dict[str, float]) -> dict[str, float]:
        return {k: v + first.cost.get(k, 0.0) for k, v in budget.items()}

    return replace(
        series,
        checkpoints=tuple(replace(c, budget=plus(c.budget)) for c in series.checkpoints),
        total=None if series.total is None else plus(series.total),
        first_selection=first.selection_steps,
    )


def arm_of(tag: str) -> str:
    """A run's arm: its tag without a trailing ``-s<seed>`` (``s7b-ga-s50`` -> ``s7b-ga``,
    ``baseline-s3`` -> ``baseline``, ``default`` stays)."""
    stem, sep, seed = tag.rpartition("-s")
    return stem if sep and stem and seed.isdigit() else tag


def group_of(series: RunSeries, group_by: str) -> str:
    """The group a run joins: its sweep (or itself) for ``"sweep"``; for ``"arm"``, a run of a
    study joins ``<study>/<method>/<arm>``, any other run keeps its sweep."""
    if group_by not in GROUPINGS:
        raise ValueError(f"unknown grouping {group_by!r}; valid: {', '.join(GROUPINGS)}")
    if group_by == "arm" and series.study:
        return f"{series.study}/{series.method}/{arm_of(series.tag)}"
    return series.group_id


def _with_selection(store: RunStore, c: Checkpoint) -> Checkpoint:
    """``c`` with the numbers of its validation and training-road records, when saved."""
    found = store.load_selection("validation", c.unit)
    roads = store.load_selection("training_roads", c.unit)
    if found is None and roads is None:
        return c
    out = c
    if found is not None:
        s = found["summary"]
        out = replace(out, validation=float(s["score"]), validation_steps=int(s["steps"]))
    if roads is not None:
        s = roads["summary"]
        out = replace(
            out,
            roads_training=(float(s["completion_rate"]), float(s["progress_frac_median"])),
            roads_training_steps=int(s["steps"]),
        )
    return out


def trained_on_several_roads(config: dict[str, Any], meta: dict[str, Any] | None = None) -> bool:
    """True when a run learned on several roads: its config lists them (``fitness.tracks`` or
    ``environment.tracks``, limitation L5.1a; DAgger's ``dagger.tracks``, L5.1b) instead of
    naming the one training track, or its demonstration dataset spans several (``meta.json``'s
    ``dataset.tracks``, L5.1b, ADR-108)."""
    listed = any(
        isinstance(config.get(section), dict) and config[section].get("tracks") is not None
        for section in ("fitness", "environment", "dagger")
    )
    dataset = (meta or {}).get("dataset")
    return listed or (isinstance(dataset, dict) and len(dataset.get("tracks") or []) > 1)


def step_hold(series: RunSeries, budget: str, metric: str, x: float) -> float | None:
    """y_s(x): the ``metric`` of the latest checkpoint whose ``budget`` is at most ``x`` (None if
    the run had examined nothing by then)."""
    value = None
    for c in series.checkpoints:
        if c.budget[budget] <= x:
            value = c.exam[metric]
    return value


@dataclass(frozen=True)
class GroupCurve:
    """A group's exam curve: median, Q1 and Q3 of its seeds' step-hold values at every ``x``."""

    x: list[float]
    median: list[float]
    q1: list[float]
    q3: list[float]
    flat: bool


def step_hold_curve(members: Sequence[RunSeries], budget: str, metric: str) -> GroupCurve:
    """The group curve of ``members`` (see the module docstring)."""
    if not members:
        raise ValueError("a group needs at least one run")
    start = max(m.checkpoints[0].budget[budget] for m in members)
    end = min(m.final_budget(budget) for m in members)
    spent = {c.budget[budget] for m in members for c in m.checkpoints}
    xs = sorted(x for x in spent if start <= x <= end)
    median, q1, q3 = [], [], []
    for x in xs:
        values = [step_hold(m, budget, metric, x) for m in members]
        s = summarise([v for v in values if v is not None])
        median.append(s.median)
        q1.append(s.q1)
        q3.append(s.q3)
    return GroupCurve(xs, median, q1, q3, flat=len(xs) == 1)


def equal_schedule(units: Sequence[int], k: int = EQUAL_CHANCES) -> list[int]:
    """The units the equal schedule reads (see the module docstring): k of the examined
    ``units`` from 1 on, nearest on a log scale to k targets evenly spaced on a log scale from 1
    to the last unit, each target taking a different unit; every unit from 1 on when there are
    at most k; ``[0]`` when 0 is the only unit. Examples: 0 .. 300 give 1, 2, 4, 7, 13, 24, 45,
    84, 159, 300; 0, 1, 2, 3, 5, 7, 10, 12, 20, 26, 35 give the ten units from 1 on."""
    if k < 1:
        raise ValueError(f"the equal schedule needs at least one chance, got {k}")
    trained = sorted({int(u) for u in units if u >= 1})
    if not trained:
        return [0] if 0 in units else []
    if len(trained) <= k:
        return trained
    top = math.log(trained[-1])
    logs = {u: math.log(u) for u in trained}
    taken: set[int] = set()
    for j in range(k):
        target = top * j / (k - 1)
        free = (u for u in trained if u not in taken)
        taken.add(min(free, key=lambda u: (abs(logs[u] - target), u)))
    return sorted(taken)


def candidates(series: RunSeries, schedule: str = "all") -> tuple[Checkpoint, ...]:
    """The checkpoints a rule may pick from: every examined one (``"all"``), or those of
    ``equal_schedule`` (``"equal"``, limitation L8.2)."""
    if schedule == "all":
        return series.checkpoints
    if schedule != "equal":
        raise ValueError(f"unknown schedule {schedule!r}; valid: {', '.join(SCHEDULES)}")
    keep = set(equal_schedule([c.unit for c in series.checkpoints]))
    return tuple(c for c in series.checkpoints if c.unit in keep)


def training_key(checkpoint: Checkpoint) -> tuple[float, float]:
    """What the ``training`` selection ranks a checkpoint by: (completion rate, median progress)
    on the training track. No held-out number (protocol §2.8)."""
    return checkpoint.exam["training_completion"], checkpoint.exam["training_progress"]


def _missing(series: RunSeries, what: str, units: list[int]) -> ValueError:
    shown = ", ".join(str(u) for u in units[:8]) + (", ..." if len(units) > 8 else "")
    return ValueError(
        f"run {series.run_id}: the {what} rule needs drives that units {shown} lack; make them "
        f"with: nd validate --run {series.run_id}"
    )


def selection_key(
    series: RunSeries, rule: str, schedule: str = "all"
) -> Callable[[Checkpoint], Any]:
    """What ``rule`` ranks a checkpoint by (higher is better; ``ValueError`` when a candidate of
    ``schedule`` lacks the drives the rule reads):

    * ``training``: (completion rate, median progress) on the training track, or for a run on
      several roads on its own training roads (``Checkpoint.roads_training``);
    * ``validation``: V, the average progress on the validation roads."""
    pool = candidates(series, schedule)
    if rule == "training":
        if not series.several_roads:
            return training_key
        lacking = [c.unit for c in pool if c.roads_training is None]
        if lacking:
            raise _missing(series, "training (on its own training roads)", lacking)
        return lambda c: c.roads_training
    if rule == "validation":
        lacking = [c.unit for c in pool if c.validation is None]
        if lacking:
            raise _missing(series, "validation", lacking)
        return lambda c: c.validation
    raise ValueError(f"unknown selection {rule!r}; valid: {', '.join(SELECTIONS)}")


def select_checkpoint(series: RunSeries, rule: str, schedule: str = "all") -> Checkpoint:
    """The checkpoint of ``series`` that goes in the table: the ``last`` one, the one chosen on
    the ``training`` track (highest completion rate, then median progress, then the earliest) or
    the one chosen on the ``validation`` roads (highest V, then the earliest), among the
    candidates of ``schedule`` (every examined checkpoint, or the equal schedule's, limitation
    L8.2). A run with one candidate has nothing to choose from: every rule returns it."""
    if rule not in SELECTIONS:
        raise ValueError(f"unknown selection {rule!r}; valid: {', '.join(SELECTIONS)}")
    pool = candidates(series, schedule)
    if rule == "last" or len(pool) == 1:
        return pool[-1]
    # max() keeps the first of equal keys, and the checkpoints are in unit order: the earliest.
    return max(pool, key=selection_key(series, rule, schedule))


@dataclass(frozen=True)
class NativeBands:
    """One group's native metric per unit across its seeds (``stats.curve_bands``; +inf where a
    run diverged)."""

    group_id: str
    run_ids: list[str]
    unit: list[int]
    median: list[float]
    q1: list[float]
    q3: list[float]
    n_present: list[int]
    n_finite: list[int]
    n_diverged: int


def native_bands(group_id: str, members: Sequence[RunSeries]) -> NativeBands:
    """The members' native metric per unit: position i is unit u0 + i for every member (every
    run of one config writes one metrics line per unit from the same first unit u0), summarised
    by ``stats.curve_bands`` (a value of None, and every unit after a diverged run's end, count
    as +inf)."""
    natives = [m.native for m in members]
    if any(n is None for n in natives):
        raise ValueError(f"group {group_id} has runs without a native metric")
    firsts = {n.unit[0] for n in natives if n is not None}
    if len(firsts) != 1:
        raise ValueError(f"the runs of group {group_id} start at different units {sorted(firsts)}")
    first = firsts.pop()
    bands = curve_bands(
        [n.values for n in natives if n is not None],
        [n.diverged for n in natives if n is not None],
    )
    return NativeBands(
        group_id=group_id,
        run_ids=[m.run_id for m in members],
        unit=list(range(first, first + len(bands.median))),
        median=bands.median,
        q1=bands.q1,
        q3=bands.q3,
        n_present=bands.n_present,
        n_finite=bands.n_finite,
        n_diverged=sum(n.diverged for n in natives if n is not None),
    )


@dataclass(frozen=True)
class BudgetTable:
    """A group's budget table: every currency of ``BUDGETS`` across its seeds, for the whole run
    and at the reported checkpoint, and the selection steps (None under the ``last`` rule and for
    a baseline, which is not trained and has nothing to choose from)."""

    run: dict[str, Summary]
    checkpoint: dict[str, Summary]
    selection_steps: Summary | None
    unspent: list[str]  # currencies no seed spent at all in its whole run (shown as "none")
    # limitation L11.5: the first stage's cost per FIRST_STAGE_COSTS currency and its selection
    # steps ("selection_steps"), 0 for a seed without one; None when no seed has one
    first_stage: dict[str, Summary] | None = None
    first_stage_runs: int = 0  # how many seeds have a first stage


def selection_steps(series: RunSeries, rule: str, schedule: str = "all") -> int:
    """S: the car-steps of the drives ``rule`` read to pick the checkpoint, over every candidate
    of ``schedule`` (it compares them all): the training-track exam drives for ``training`` (the
    training-road drives for a run on several roads), the validation drives for ``validation``,
    0 for ``last``. Once ``counted``, the first stage's S_first is added (limitation L11.5)."""
    if rule == "last":
        return 0
    pool = candidates(series, schedule)
    if rule == "training":
        if series.several_roads:
            return series.first_selection + sum(c.roads_training_steps for c in pool)
        return series.first_selection + sum(c.training_steps for c in pool)
    if rule == "validation":
        return series.first_selection + sum(c.validation_steps for c in pool)
    raise ValueError(f"unknown selection {rule!r}; valid: {', '.join(SELECTIONS)}")


def budget_table(
    members: Sequence[RunSeries],
    chosen: Sequence[Checkpoint],
    rule: str,
    baseline: bool = False,
    schedule: str = "all",
) -> BudgetTable:
    """The budget table of one group: ``chosen[i]`` is the checkpoint ``members[i]`` reports."""
    totals = [m.run_total() for m in members]
    sel = None
    if rule != "last" and not baseline:
        sel = summarise([selection_steps(m, rule, schedule) for m in members])
    firsts = [m.first_stage for m in members]
    first = None
    if any(f is not None for f in firsts):
        spent = [
            {**dict.fromkeys(FIRST_STAGE_COSTS, 0.0), "selection_steps": 0.0}
            if f is None
            else {**f.cost, "selection_steps": float(f.selection_steps)}
            for f in firsts
        ]
        first = {
            k: summarise([s[k] for s in spent]) for k in (*FIRST_STAGE_COSTS, "selection_steps")
        }
    return BudgetTable(
        run={b: summarise([t[b] for t in totals]) for b in BUDGETS},
        checkpoint={b: summarise([c.budget[b] for c in chosen]) for b in BUDGETS},
        selection_steps=sel,
        unspent=[b for b in BUDGETS if all(t[b] == 0 for t in totals)],
        first_stage=first,
        first_stage_runs=sum(f is not None for f in firsts),
    )


@dataclass(frozen=True)
class GroupComparison:
    """One group's row of the comparison."""

    group_id: str
    method: str
    baseline: bool
    run_ids: list[str]
    seeds: list[int | None]
    units: list[int]  # the checkpoint each run contributes to the table
    seed_exam: list[dict[str, float]]  # each run's exam numbers at that checkpoint
    table: dict[str, Summary]  # every exam number across the seeds
    final_budget: list[float]  # each run's budget at its last examined checkpoint
    curve: GroupCurve | None  # None for a baseline
    budget: BudgetTable | None = None  # task 8.2
    chances: list[int] | None = None  # each run's number of candidates (limitation L8.2)
    study: str | None = None  # the study its runs share, else None (limitation L8.3)
    ci: dict[str, tuple[float, float]] | None = None  # 95 % interval of each median (L8.3)
    # limitation L10.1b, ADR-134: per run, the chosen unit when it has a noisy card (else None),
    # and every exam number of those noisy cards across the seeds (None when no run has one)
    noisy_units: list[int | None] | None = None
    noisy_table: dict[str, Summary] | None = None


@dataclass(frozen=True)
class NativePanel:
    """The groups that share one method, native metric and fitness formula."""

    method: str
    metric: str
    objective: str
    formula: str | None
    groups: list[NativeBands]


@dataclass(frozen=True)
class Comparison:
    metric: str
    budget: str
    selection: str
    exam_version: int
    groups: list[GroupComparison]
    panels: list[NativePanel]
    schedule: str = "all"  # limitation L8.2
    group_by: str = "sweep"  # limitation L8.3
    reference: str | None = None  # the group the differences are measured from
    differences: list["GroupDifference"] | None = None
    stages: str = "both"  # limitation L11.5: both stages' cost counted, or the second alone


@dataclass(frozen=True)
class GroupDifference:
    """median(group) - median(reference) of the asked exam number over their seeds, with the
    unpaired 95 % bootstrap interval; ``clear`` when it excludes 0 (limitation L8.3)."""

    group_id: str
    estimate: float
    low: float
    high: float
    clear: bool


def noisy_table(chosen: Sequence[Checkpoint]) -> dict[str, Summary] | None:
    """Every exam number of the noisy cards of the ``chosen`` checkpoints that have one, across
    the seeds (ADR-134): the same checkpoints the rule picked from the mean cards, driven with
    their noise. None when none of them has a noisy card."""
    cards = [c.noisy for c in chosen if c.noisy is not None]
    if not cards:
        return None
    return {k: summarise([card[k] for card in cards]) for k in EXAM_METRICS}


def median_interval(values: Sequence[float]) -> tuple[float, float]:
    """The 95 % bootstrap interval of the median of ``values`` (a fresh generator, seed 2026)."""
    i = bootstrap_median_ci(list(values), make_rng(INTERVAL_SEED))
    return i.low, i.high


def difference(group_id: str, a: Sequence[float], b: Sequence[float]) -> GroupDifference:
    """median(a) - median(b), the seeds of each resampled on their own (a fresh generator)."""
    i = bootstrap_median_difference(list(a), list(b), make_rng(INTERVAL_SEED), paired=False)
    return GroupDifference(group_id, i.estimate, i.low, i.high, not i.contains_zero)


def compare_series(
    series: Sequence[RunSeries],
    metric: str,
    budget: str,
    selection: str,
    schedule: str = "all",
    group_by: str = "sweep",
    reference: str | None = None,
    stages: str = "both",
) -> Comparison:
    """Group ``series`` (by sweep, or by study arm, in order of first appearance; each group's
    runs in seed order) and build the
    table at each run's ``selection`` checkpoint among the candidates of ``schedule``, with every
    median's interval and every group's difference from ``reference`` (default: the first
    learning group), the exam curves on ``budget`` for ``metric`` (every examined checkpoint) and
    the native panels. ``stages`` "both" counts a hybrid's first stage in every budget
    (``counted``), "second" its own part alone."""
    if metric not in EXAM_METRICS:
        raise ValueError(f"unknown exam metric {metric!r}; valid: {', '.join(EXAM_METRICS)}")
    if budget not in BUDGETS:
        raise ValueError(f"unknown budget {budget!r}; valid: {', '.join(BUDGETS)}")
    if selection not in SELECTIONS:
        raise ValueError(f"unknown selection {selection!r}; valid: {', '.join(SELECTIONS)}")
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {schedule!r}; valid: {', '.join(SCHEDULES)}")
    if group_by not in GROUPINGS:
        raise ValueError(f"unknown grouping {group_by!r}; valid: {', '.join(GROUPINGS)}")
    if stages not in STAGES:
        raise ValueError(f"unknown stages {stages!r}; valid: {', '.join(STAGES)}")
    if not series:
        raise ValueError("no run with an exam card to compare")
    if stages == "both":
        series = [counted(s) for s in series]
    versions = {s.exam_version for s in series}
    if len(versions) != 1:
        raise ValueError(
            f"the runs were examined with exam versions {sorted(versions)}; results of different "
            "exam versions are never compared"
        )
    groups: list[GroupComparison] = []
    panels: dict[tuple[str, str, str | None], NativePanel] = {}
    keyed = [(group_of(s, group_by), s) for s in series]
    for group_id in dict.fromkeys(k for k, _ in keyed):
        # each group's runs in seed order (then by id), as the study scripts list them, so the
        # intervals do not depend on the order the runs were ticked in
        members = sorted(
            (s for k, s in keyed if k == group_id),
            key=lambda s: (s.seed is None, s.seed if s.seed is not None else 0, s.run_id),
        )
        methods = {m.method for m in members}
        if len(methods) != 1:
            raise ValueError(f"group {group_id} mixes methods {sorted(methods)}")
        method = methods.pop()
        baseline = method in BASELINE_METHODS
        chosen = [select_checkpoint(m, selection, schedule) for m in members]
        groups.append(
            GroupComparison(
                group_id=group_id,
                method=method,
                baseline=baseline,
                run_ids=[m.run_id for m in members],
                seeds=[m.seed for m in members],
                units=[c.unit for c in chosen],
                seed_exam=[dict(c.exam) for c in chosen],
                table={k: summarise([c.exam[k] for c in chosen]) for k in EXAM_METRICS},
                final_budget=[m.final_budget(budget) for m in members],
                curve=None if baseline else step_hold_curve(members, budget, metric),
                budget=budget_table(members, chosen, selection, baseline, schedule),
                chances=[len(candidates(m, schedule)) for m in members],
                study=studies.pop() if len(studies := {m.study for m in members}) == 1 else None,
                ci={k: median_interval([c.exam[k] for c in chosen]) for k in EXAM_METRICS},
                noisy_units=[c.unit if c.noisy is not None else None for c in chosen],
                noisy_table=noisy_table(chosen),
            )
        )
        natives = [m.native for m in members]
        if not baseline and all(n is not None for n in natives):
            n0 = natives[0]
            assert n0 is not None
            key = (method, n0.metric, n0.formula)
            if any(n is not None and (n.metric, n.formula) != key[1:] for n in natives):
                continue  # seeds with different objectives share no panel (not expected)
            panel = panels.setdefault(
                key, NativePanel(method, n0.metric, n0.objective, n0.formula, [])
            )
            panel.groups.append(native_bands(group_id, members))
    learning = [g.group_id for g in groups if not g.baseline]
    if reference is not None and reference not in {g.group_id for g in groups}:
        raise ValueError(f"the reference group {reference!r} is not among the groups compared")
    ref = reference if reference is not None else (learning[0] if learning else None)
    differences = []
    if ref is not None:
        base = next(g for g in groups if g.group_id == ref)
        differences = [
            difference(
                g.group_id, [e[metric] for e in g.seed_exam], [e[metric] for e in base.seed_exam]
            )
            for g in groups
            if g.group_id != ref
        ]
    return Comparison(
        metric,
        budget,
        selection,
        versions.pop(),
        groups,
        list(panels.values()),
        schedule,
        group_by,
        ref,
        differences,
        stages,
    )
