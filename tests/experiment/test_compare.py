"""Tests for ``experiment/compare.py``: methods side by side on the Driving Exam (task 8.1,
ADR-069). Run folders are written by hand here (metrics lines and exam cards with only the fields
the comparison reads); ``tests/server/test_method_compare_api.py`` uses real trained runs."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.experiment.compare import (
    BUDGETS,
    EXAM_METRICS,
    Checkpoint,
    RunSeries,
    compare_series,
    native_bands,
    run_series,
    select_checkpoint,
    step_hold,
    step_hold_curve,
)
from neurodrive.experiment.stats import curve_bands, summarise
from neurodrive.experiment.store import RunStore

T0 = datetime(2026, 12, 7, 10, 0, 0, tzinfo=UTC)


def exam(**values: float) -> dict[str, float]:
    """Exam numbers: every metric 0 except the ones given."""
    return {k: float(values.get(k, 0.0)) for k in EXAM_METRICS}


def series(name: str, points, group: str = "g", method: str = "ga", version: int = 1) -> RunSeries:
    """A run whose checkpoint i spent env_steps = points[i][0] and scored heldout_progress =
    points[i][1]."""
    checkpoints = tuple(
        Checkpoint(
            i, {**dict.fromkeys(BUDGETS, 0.0), "env_steps": float(b)}, exam(heldout_progress=v)
        )
        for i, (b, v) in enumerate(points)
    )
    return RunSeries(name, method, group, 0, version, checkpoints, None)


# The Brief's worked example (budgets in thousands of steps).
A = series("A", [(0, 0.0), (100, 0.4), (300, 0.6)])
B = series("B", [(0, 0.0), (200, 0.2), (250, 0.8)])
C = series("C", [(0, 0.0), (150, 0.5), (260, 0.5)])


# ── step-hold curves ────────────────────────────────────────────────────────────────────────


def test_the_worked_example():
    curve = step_hold_curve([A, B, C], "env_steps", "heldout_progress")
    assert curve.x == [0, 100, 150, 200, 250]  # 260 and 300 lie past B's end
    assert curve.median == pytest.approx([0, 0, 0.4, 0.4, 0.5])
    assert curve.q1 == pytest.approx([0, 0, 0.2, 0.3, 0.45])
    assert curve.q3 == pytest.approx([0, 0.2, 0.45, 0.45, 0.65])
    assert not curve.flat


def test_a_seed_holds_its_last_examined_score_until_the_next_checkpoint():
    assert [
        step_hold(A, "env_steps", "heldout_progress", x) for x in (0, 99, 100, 299, 300, 1e9)
    ] == [
        0.0,
        0.0,
        0.4,
        0.4,
        0.6,
        0.6,
    ]


def test_step_hold_agrees_with_a_brute_force_computation():
    rng = make_rng(81)
    for _ in range(30):
        members = []
        for s in range(int(rng.integers(1, 6))):
            n = int(rng.integers(1, 8))
            budgets = np.concatenate([[0], np.cumsum(rng.integers(0, 4, size=n - 1) * 50)])
            scores = rng.random(n).round(2)
            members.append(series(f"r{s}", list(zip(budgets, scores, strict=True))))
        curve = step_hold_curve(members, "env_steps", "heldout_progress")
        end = min(m.checkpoints[-1].budget["env_steps"] for m in members)
        grid = sorted(
            {
                c.budget["env_steps"]
                for m in members
                for c in m.checkpoints
                if c.budget["env_steps"] <= end
            }
        )
        assert curve.x == grid
        for i, x in enumerate(grid):
            # Brute force: of the checkpoints examined by x, the one with the highest unit.
            values = [
                max(
                    (c for c in m.checkpoints if c.budget["env_steps"] <= x), key=lambda c: c.unit
                ).exam["heldout_progress"]
                for m in members
            ]
            assert curve.median[i] == pytest.approx(float(np.percentile(values, 50)))
            assert curve.q1[i] == pytest.approx(float(np.percentile(values, 25)))
            assert curve.q3[i] == pytest.approx(float(np.percentile(values, 75)))


def test_a_currency_the_method_never_spends_gives_one_flat_point():
    imitation = [series(f"i{s}", [(0, 0.1), (0, 0.5), (0, 0.3 + s / 10)]) for s in range(3)]
    curve = step_hold_curve(imitation, "env_steps", "heldout_progress")
    assert curve.x == [0] and curve.flat
    assert curve.median == pytest.approx([0.4])  # the final scores 0.3, 0.4, 0.5


def test_seeds_never_examined_at_one_common_budget_give_no_curve():
    # Two runs examined only at their chosen checkpoint (like the S6 ablations): 20 M and 18 M.
    late = [series("a", [(20e6, 0.2)]), series("b", [(18e6, 0.3)])]
    curve = step_hold_curve(late, "env_steps", "heldout_progress")
    assert curve.x == [] and not curve.flat


# ── checkpoint selection ────────────────────────────────────────────────────────────────────


def selection_run(heldout: float = 0.0) -> RunSeries:
    """The Brief's example: u5 (0.3, 0.9), u10 (1.0, 1.0), u20 (1.0, 1.0), u30 (0.9, 1.0)."""
    points = [(5, 0.3, 0.9), (10, 1.0, 1.0), (20, 1.0, 1.0), (30, 0.9, 1.0)]
    checkpoints = tuple(
        Checkpoint(
            u,
            dict.fromkeys(BUDGETS, float(u)),
            exam(training_completion=c, training_progress=p, heldout_progress=heldout * u),
        )
        for u, c, p in points
    )
    return RunSeries("r", "imitation", "r", 0, 1, checkpoints, None)


def test_the_selection_rules_of_the_brief():
    assert select_checkpoint(selection_run(), "last").unit == 30
    assert select_checkpoint(selection_run(), "training").unit == 10  # ties with 20, earlier


def test_the_training_rule_never_reads_a_held_out_number():
    for heldout in (0.0, 0.01, -0.01):  # held-out progress rising, flat or falling with u
        assert select_checkpoint(selection_run(heldout), "training").unit == 10


def test_an_unknown_selection_is_refused():
    with pytest.raises(ValueError, match="unknown selection"):
        select_checkpoint(selection_run(), "heldout")


# ── reading run folders ─────────────────────────────────────────────────────────────────────


def card(version: int = 1, **values: float) -> dict:
    """An exam card holding only what the comparison reads."""
    e = exam(**values)
    return {
        "exam_version": version,
        "training": {
            "completion_rate": e["training_completion"],
            "progress_frac_median": e["training_progress"],
        },
        "heldout": {
            "completion_rate": e["heldout_completion"],
            "progress_frac_median": e["heldout_progress"],
            "crash_rate": e["heldout_crash"],
        },
    }


def make_run(
    runs_dir: Path,
    method: str,
    tag: str,
    lines: list[dict],
    cards: dict[int, dict],
    sweep: str | None = None,
    seed: int = 0,
    config: dict | None = None,
    when: datetime = T0,
    status: str = "completed",
) -> RunStore:
    store = RunStore.create(
        runs_dir,
        method,
        tag,
        {"method": method, "seed": seed, **(config or {})},
        when=when,
        extra_meta={"sweep": sweep} if sweep else None,
    )
    for line in lines:
        store.append_metrics(line)
    (store.path / "exams").mkdir()
    for unit, c in cards.items():
        (store.path / "exams" / f"unit_{unit}.json").write_text(json.dumps(c), encoding="utf-8")
    store.finish(status, "units")
    return store


def line(
    unit: int, env: float = 0, demo: float = 0, queries: float = 0, clock: float = 0, **native
) -> dict:
    return {
        "unit": unit,
        "env_steps_total": env,
        "demo_frames_total": demo,
        "teacher_queries_total": queries,
        "wall_clock_s": clock,
        **native,
    }


def test_budgets_come_from_the_metrics_line_of_the_checkpoints_own_unit(tmp_path):
    lines = [line(1, 100, 0, 0, 1.5), line(2, 250, 0, 0, 3.0), line(3, 400, 0, 0, 4.5)]
    store = make_run(
        tmp_path, "random_search", "x", lines, {0: card(), 2: card(heldout_progress=0.5)}
    )
    s = run_series(store)
    assert s is not None and [c.unit for c in s.checkpoints] == [0, 2]
    assert s.checkpoints[0].budget == dict.fromkeys(BUDGETS, 0.0)
    assert s.checkpoints[1].budget == {
        "env_steps": 250.0,
        "demo_frames": 0.0,
        "teacher_queries": 0.0,
        "wall_clock": 3.0,
        "unit": 2.0,
    }
    assert s.checkpoints[1].exam["heldout_progress"] == 0.5
    assert s.final_budget("env_steps") == 250.0  # the last examined checkpoint, not the last unit


def test_a_card_without_its_metrics_line_is_refused(tmp_path):
    store = make_run(tmp_path, "ga", "x", [line(1, 100)], {0: card(), 5: card()})
    with pytest.raises(ValueError, match="checkpoint 5 has an exam card but no metrics line"):
        run_series(store)


def test_a_run_without_exam_cards_has_no_series(tmp_path):
    assert run_series(make_run(tmp_path, "toy_sine", "x", [line(1)], {})) is None


def test_a_run_with_cards_of_two_exam_versions_is_refused(tmp_path):
    store = make_run(tmp_path, "ga", "x", [line(1, 100)], {0: card(1), 1: card(2)})
    with pytest.raises(ValueError, match="versions"):
        run_series(store)


def test_native_series_per_method(tmp_path):
    imitation = make_run(
        tmp_path,
        "imitation",
        "i",
        [line(1, 0, 40, loss=0.2, val_loss=0.3), line(2, 0, 40, loss=0.1, val_loss=0.25)],
        {0: card()},
    )
    toyish = make_run(
        tmp_path,
        "imitation",
        "nv",
        [line(1, 0, 40, loss=0.2), line(2, 0, 40, loss=0.1)],
        {0: card()},
    )
    ga = make_run(
        tmp_path,
        "ga",
        "g",
        [line(1, 50, best_fitness=0.4), line(2, 90, best_fitness=0.7)],
        {0: card()},
        config={"fitness": {"formula": "progress"}},
    )
    rs = make_run(tmp_path, "random_search", "r", [line(1, 50, best_fitness=0.4)], {0: card()})
    expert = make_run(tmp_path, "scripted_expert", "baseline", [], {0: card()})
    n = run_series(imitation).native
    assert (n.metric, n.objective, n.formula, n.unit, n.values) == (
        "val_loss",
        "loss",
        None,
        [1, 2],
        [0.3, 0.25],
    )
    assert run_series(toyish).native.metric == "loss"  # no validation set
    n = run_series(ga).native
    assert (n.metric, n.objective, n.formula, n.values) == (
        "best_fitness",
        "fitness",
        "progress",
        [0.4, 0.7],
    )
    assert run_series(rs).native.formula == "time_bonus"  # the default formula
    assert run_series(expert).native is None


# ── whole comparisons ───────────────────────────────────────────────────────────────────────


def sweep_of(
    runs_dir: Path, method: str, tag: str, finals: list[float], when: datetime, **kw
) -> list[RunStore]:
    sweep = f"{when:%Y%m%d-%H%M%S}-{method}-{tag}"
    return [
        make_run(
            runs_dir,
            method,
            f"{tag}-s{s}",
            [
                line(1, 100 * (s + 1), best_fitness=0.1 * s),
                line(2, 200 * (s + 1), best_fitness=0.2 * s),
            ],
            {
                0: card(),
                1: card(training_completion=1.0, heldout_progress=f / 2),
                2: card(heldout_progress=f),
            },
            sweep=sweep,
            seed=s,
            when=when,
            **kw,
        )
        for s, f in enumerate(finals)
    ]


@pytest.fixture
def folders(tmp_path) -> dict[str, list[RunStore]]:
    return {
        "ga": sweep_of(tmp_path, "ga", "a", [0.2, 0.4, 0.9], T0),
        "rs": sweep_of(tmp_path, "random_search", "b", [0.1, 0.3], T0 + timedelta(seconds=1)),
        "ga_progress": sweep_of(
            tmp_path,
            "ga",
            "c",
            [0.5],
            T0 + timedelta(seconds=2),
            config={"fitness": {"formula": "progress"}},
        ),
        "neuron": [
            make_run(tmp_path, "hand_neuron", "baseline", [], {0: card(heldout_progress=0.23)})
        ],
        "toy": [make_run(tmp_path, "toy_xor", "t", [line(1)], {})],
    }


def all_series(folders, *names):
    out = []
    for name in names:
        out += [s for s in (run_series(store) for store in folders[name]) if s is not None]
    return out


def test_groups_follow_sweeps_in_order_with_table_curve_and_panels(folders):
    result = compare_series(
        all_series(folders, "rs", "neuron", "ga", "ga_progress"),
        "heldout_progress",
        "env_steps",
        "last",
    )
    assert [g.method for g in result.groups] == ["random_search", "hand_neuron", "ga", "ga"]
    ga = result.groups[2]
    assert ga.seeds == [0, 1, 2] and ga.units == [2, 2, 2] and not ga.baseline
    assert ga.table["heldout_progress"] == summarise([0.2, 0.4, 0.9])
    assert [e["heldout_progress"] for e in ga.seed_exam] == [0.2, 0.4, 0.9]
    assert ga.final_budget == [200, 400, 600]
    assert ga.curve is not None and ga.curve.x == [0, 100, 200]  # up to seed 0's final 200
    neuron = result.groups[1]
    assert (
        neuron.baseline and neuron.curve is None and neuron.table["heldout_progress"].median == 0.23
    )
    # One panel per method and fitness formula, never shared.
    assert [(p.method, p.formula, len(p.groups)) for p in result.panels] == [
        ("random_search", "time_bonus", 1),
        ("ga", "time_bonus", 1),
        ("ga", "progress", 1),
    ]


def test_the_training_selection_changes_the_table(folders):
    result = compare_series(all_series(folders, "ga"), "heldout_progress", "env_steps", "training")
    (ga,) = result.groups
    assert ga.units == [1, 1, 1]  # completion 1.0 at unit 1, 0 at unit 2
    assert ga.table["heldout_progress"] == summarise([0.1, 0.2, 0.45])


def test_native_bands_are_curve_bands_by_unit(folders):
    members = all_series(folders, "ga")
    bands = native_bands("g", members)
    expected = curve_bands([[0.0, 0.0], [0.1, 0.2], [0.2, 0.4]], [False] * 3)
    assert bands.unit == [1, 2]
    assert bands.median == pytest.approx(expected.median) and bands.q3 == pytest.approx(expected.q3)
    assert bands.n_present == [3, 3] and bands.n_diverged == 0


def test_mixed_exam_versions_are_never_compared():
    with pytest.raises(ValueError, match="never compared"):
        compare_series(
            [A, series("D", [(0, 0.1)], group="h", version=2)],
            "heldout_progress",
            "env_steps",
            "last",
        )


@pytest.mark.parametrize(
    ("metric", "budget", "selection", "message"),
    [
        ("loss", "env_steps", "last", "unknown exam metric"),
        ("heldout_progress", "epochs", "last", "unknown budget"),
        ("heldout_progress", "env_steps", "best", "unknown selection"),
    ],
)
def test_unknown_choices_are_refused(metric, budget, selection, message):
    with pytest.raises(ValueError, match=message):
        compare_series([A], metric, budget, selection)


def test_a_group_mixing_methods_is_refused():
    with pytest.raises(ValueError, match="mixes methods"):
        compare_series(
            [A, series("E", [(0, 0.1)], method="dagger")], "heldout_progress", "env_steps", "last"
        )
