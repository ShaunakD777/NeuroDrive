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
* **Checkpoint selection** for the table: the ``last`` examined checkpoint, or the one chosen on
  the ``training`` track: highest training completion rate, then highest training median
  progress, then the earliest. It never reads a held-out number (protocol §2.8).
* **Native panels.** Each method's own metric (validation loss for imitation and DAgger, best
  fitness so far for the GA and random search) per unit, median and IQR across seeds
  (``stats.curve_bands``), one panel per method, metric and fitness formula: never a shared axis.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from neurodrive.experiment.stats import Summary, curve_bands, summarise
from neurodrive.experiment.store import RunStore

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
SELECTIONS = ("last", "training")
BASELINE_METHODS = frozenset({"random_network", "hand_neuron", "scripted_expert"})
FITNESS_METHODS = frozenset({"ga", "random_search"})
LOSS_METHODS = frozenset({"imitation", "dagger"})


@dataclass(frozen=True)
class CardNumbers:
    """What the comparison reads from one exam card: its version and the five exam numbers."""

    exam_version: int
    exam: dict[str, float]


def card_numbers(card: dict[str, Any]) -> CardNumbers:
    """The exam version and the numbers of ``EXAM_METRICS`` from an exam card (exam v1 JSON)."""
    exam = {name: float(card[part][field]) for name, (part, field) in EXAM_METRICS.items()}
    return CardNumbers(int(card["exam_version"]), exam)


def read_card(path: Path) -> CardNumbers:
    """Read the exam card at ``path`` (the default reader; the server passes a cached one)."""
    return card_numbers(json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Checkpoint:
    """One examined checkpoint: its unit, the budgets spent by then and its exam numbers."""

    unit: int
    budget: dict[str, float]
    exam: dict[str, float]


@dataclass(frozen=True)
class NativeSeries:
    """A run's own training metric per unit (``None`` where it diverged)."""

    metric: str
    objective: str  # "loss" (lower is better) or "fitness" (higher is better)
    formula: str | None  # the fitness formula, for fitness only
    unit: list[int]
    values: list[float | None]
    diverged: bool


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

    def final_budget(self, budget: str) -> float:
        return self.checkpoints[-1].budget[budget]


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


def native_series(
    method: str, config: dict[str, Any], meta: dict[str, Any], records: Sequence[dict[str, Any]]
) -> NativeSeries | None:
    """The run's own metric: validation loss (or the training loss without a validation set) for
    imitation and DAgger, best fitness so far for the GA and random search; None otherwise."""
    if not records:
        return None
    diverged = meta.get("status") == "diverged" or bool(records[-1].get("diverged"))
    if method in LOSS_METHODS:
        metric = "val_loss" if any(r.get("val_loss") is not None for r in records) else "loss"
        objective, formula = "loss", None
    elif method in FITNESS_METHODS:
        metric, objective = "best_fitness", "fitness"
        formula = str((config.get("fitness") or {}).get("formula", "time_bonus"))
    else:
        return None
    values = [None if r.get(metric) is None else float(r[metric]) for r in records]
    return NativeSeries(
        metric, objective, formula, [int(r["unit"]) for r in records], values, diverged
    )


def run_series(
    store: RunStore, read: Callable[[Path], CardNumbers] = read_card
) -> RunSeries | None:
    """The examined checkpoints of the run in ``store`` (None when it has no exam card)."""
    units = store.exam_units()
    if not units:
        return None
    meta, config, records = store.read_meta(), store.read_config(), store.read_metrics()
    by_unit = {int(r["unit"]): r for r in records}
    cards = {u: read(store.path / "exams" / f"unit_{u}.json") for u in units}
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
        checkpoints=tuple(Checkpoint(u, budget_at(by_unit, u), cards[u].exam) for u in units),
        native=native_series(meta["method"], config, meta, records),
    )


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


def training_key(checkpoint: Checkpoint) -> tuple[float, float]:
    """What the ``training`` selection ranks a checkpoint by: (completion rate, median progress)
    on the training track. No held-out number (protocol §2.8)."""
    return checkpoint.exam["training_completion"], checkpoint.exam["training_progress"]


def select_checkpoint(series: RunSeries, rule: str) -> Checkpoint:
    """The checkpoint of ``series`` that goes in the table: the ``last`` one, or the one chosen on
    the ``training`` track (highest completion rate, then median progress, then the earliest)."""
    if rule == "last":
        return series.checkpoints[-1]
    if rule != "training":
        raise ValueError(f"unknown selection {rule!r}; valid: {', '.join(SELECTIONS)}")
    # max() keeps the first of equal keys, and the checkpoints are in unit order: the earliest.
    return max(series.checkpoints, key=training_key)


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


def compare_series(
    series: Sequence[RunSeries], metric: str, budget: str, selection: str
) -> Comparison:
    """Group ``series`` by ``group_id`` (in order of first appearance) and build the table, the
    exam curves on ``budget`` for ``metric`` and the native panels."""
    if metric not in EXAM_METRICS:
        raise ValueError(f"unknown exam metric {metric!r}; valid: {', '.join(EXAM_METRICS)}")
    if budget not in BUDGETS:
        raise ValueError(f"unknown budget {budget!r}; valid: {', '.join(BUDGETS)}")
    if selection not in SELECTIONS:
        raise ValueError(f"unknown selection {selection!r}; valid: {', '.join(SELECTIONS)}")
    if not series:
        raise ValueError("no run with an exam card to compare")
    versions = {s.exam_version for s in series}
    if len(versions) != 1:
        raise ValueError(
            f"the runs were examined with exam versions {sorted(versions)}; results of different "
            "exam versions are never compared"
        )
    groups: list[GroupComparison] = []
    panels: dict[tuple[str, str, str | None], NativePanel] = {}
    for group_id in dict.fromkeys(s.group_id for s in series):
        members = [s for s in series if s.group_id == group_id]
        methods = {m.method for m in members}
        if len(methods) != 1:
            raise ValueError(f"group {group_id} mixes methods {sorted(methods)}")
        method = methods.pop()
        baseline = method in BASELINE_METHODS
        chosen = [select_checkpoint(m, selection) for m in members]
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
    return Comparison(metric, budget, selection, versions.pop(), groups, list(panels.values()))
