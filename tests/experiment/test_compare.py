"""Tests for ``experiment/compare.py``: methods side by side on the Driving Exam (task 8.1,
ADR-069) and the budget table (task 8.2, ADR-070).
Run folders are written by hand here (metrics lines and exam cards with only the fields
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
    arm_of,
    budget_table,
    candidates,
    card_numbers,
    compare_series,
    counted,
    equal_schedule,
    first_stage,
    median_interval,
    native_bands,
    run_series,
    select_checkpoint,
    selection_steps,
    step_hold,
    step_hold_curve,
)
from neurodrive.experiment.stats import bootstrap_median_difference, curve_bands, summarise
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


def card(version: int = 1, train_steps: tuple[int, ...] = (), **values: float) -> dict:
    """An exam card holding only what the comparison reads: the numbers, and the steps of its
    training-track drives (``train_steps``) beside a held-out track's 999-step drives, which the
    selection steps must never count."""
    e = exam(**values)
    return {
        "exam_version": version,
        "tracks": [
            {"split": "train", "episodes": [{"steps": n} for n in train_steps]},
            {"split": "heldout", "episodes": [{"steps": 999}, {"steps": 999}]},
        ],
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


def test_an_es_run_has_the_best_centres_fitness_as_its_native_series(tmp_path):
    # task 9A.2 (ADR-074): ES's best_fitness is the best centre's so far, a fitness like the GA's
    es = make_run(
        tmp_path,
        "es",
        "e",
        [line(1, 51, best_fitness=0.1), line(2, 102, best_fitness=0.3)],
        {0: card()},
    )
    n = run_series(es).native
    assert (n.metric, n.objective, n.formula, n.unit, n.values) == (
        "best_fitness",
        "fitness",
        "time_bonus",
        [1, 2],
        [0.1, 0.3],
    )


def test_a_neat_run_has_its_best_fitness_as_its_native_series(tmp_path):
    # task 9B.4a (ADR-080): NEAT's best_fitness is its best champion's so far, like the GA's
    neat = make_run(
        tmp_path,
        "neat",
        "n",
        [line(1, 50, best_fitness=0.2), line(2, 100, best_fitness=0.4)],
        {0: card()},
    )
    n = run_series(neat).native
    assert (n.metric, n.objective, n.unit, n.values) == (
        "best_fitness",
        "fitness",
        [1, 2],
        [0.2, 0.4],
    )


@pytest.mark.parametrize("method", ["reinforce", "actor_critic", "ppo"])
def test_an_rl_run_has_its_mean_return_per_update_as_its_native_series(tmp_path, method):
    # task 10.7b (ADR-085, D3A): each update's mean return, drops included (not best-so-far)
    rl = make_run(
        tmp_path,
        method,
        "r",
        [
            line(1, 2000, mean_return=12.5, best_return=12.5),
            line(2, 5000, mean_return=-3.0, best_return=12.5),
            line(3, 9000, mean_return=40.0, best_return=40.0),
        ],
        {0: card()},
    )
    n = run_series(rl).native
    assert (n.metric, n.objective, n.formula, n.unit, n.values) == (
        "mean_return",
        "return",
        None,
        [1, 2, 3],
        [12.5, -3.0, 40.0],
    )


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
                0: card(train_steps=(1,)),
                1: card(train_steps=(2, s), training_completion=1.0, heldout_progress=f / 2),
                2: card(train_steps=(4,), heldout_progress=f),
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


# ── the budget table (task 8.2, ADR-070) ────────────────────────────────────────────────────


def budget_series(name: str, total: float, train_steps: list[int]) -> RunSeries:
    """A run whose whole run spent ``total`` env steps and whose checkpoints u = 0, 1, ... had
    training-track exam drives of ``train_steps[u]`` car-steps; checkpoint u spent 10 u."""
    checkpoints = tuple(
        Checkpoint(u, {**dict.fromkeys(BUDGETS, 0.0), "env_steps": 10.0 * u}, exam(), n)
        for u, n in enumerate(train_steps)
    )
    totals = {**dict.fromkeys(BUDGETS, 0.0), "env_steps": total}
    return RunSeries(name, "imitation", "g", 0, 1, checkpoints, None, totals)


def test_the_budget_table_worked_example():
    members = [
        budget_series("A", 100, [300, 250, 400]),
        budget_series("B", 200, [0, 0]),
        budget_series("C", 400, [10]),
    ]
    assert selection_steps(members[0], "training") == 950  # 300 + 250 + 400
    assert selection_steps(members[0], "last") == 0
    chosen = [m.checkpoints[-1] for m in members]
    table = budget_table(members, chosen, "training")
    run = table.run["env_steps"]
    assert (run.median, run.q1, run.q3) == (200, 150, 300)
    assert table.checkpoint["env_steps"] == summarise([20, 10, 0])
    assert table.selection_steps == summarise([950, 0, 10])
    assert table.run["demo_frames"] == summarise([0, 0, 0])
    assert table.unspent == ["demo_frames", "teacher_queries", "wall_clock", "unit"]
    # One seed of five spending is not "none", though its Q3 is 0.
    few = [budget_series(f"s{k}", 100 if k == 0 else 0, [0]) for k in range(5)]
    few_table = budget_table(few, [m.checkpoints[-1] for m in few], "last")
    assert few_table.run["env_steps"].q3 == 0 and "env_steps" not in few_table.unspent
    # The last rule compares nothing, and a baseline has nothing to choose from.
    assert budget_table(members, chosen, "last").selection_steps is None
    assert budget_table(members, chosen, "training", baseline=True).selection_steps is None


def test_selection_steps_count_only_the_training_track_drives():
    # The held-out track's 999-step drives are left out.
    assert card_numbers(card(train_steps=(10, 20, 30))).training_steps == 60


def test_the_whole_run_row_reads_the_last_metrics_line(tmp_path):
    # Unit 3 diverged after the last checkpoint (2): the run row includes its steps, the
    # checkpoint row does not.
    lines = [line(1, 100, 50, 0, 1.0), line(2, 250, 50, 0, 2.0), line(3, 400, 50, 0, 3.0)]
    lines[-1]["diverged"] = True
    store = make_run(
        tmp_path,
        "imitation",
        "x",
        lines,
        {0: card(train_steps=(5, 6)), 2: card(train_steps=(7,))},
        status="diverged",
    )
    s = run_series(store)
    assert s is not None
    assert s.run_total() == {
        "env_steps": 400.0,
        "demo_frames": 50.0,
        "teacher_queries": 0.0,
        "wall_clock": 3.0,
        "unit": 3.0,
    }
    assert s.final_budget("env_steps") == 250.0
    assert [c.training_steps for c in s.checkpoints] == [11, 7]
    assert selection_steps(s, "training") == 18


def test_a_run_without_metrics_lines_spent_nothing(tmp_path):
    store = make_run(tmp_path, "hand_neuron", "baseline", [], {0: card(train_steps=(9,))})
    s = run_series(store)
    assert s is not None and s.run_total() == dict.fromkeys(BUDGETS, 0.0)


def test_every_group_of_a_comparison_has_its_budget_table(folders):
    names = ("rs", "neuron", "ga")
    last = compare_series(all_series(folders, *names), "heldout_progress", "env_steps", "last")
    rs, neuron, ga = last.groups
    assert ga.budget is not None and ga.budget.selection_steps is None
    assert ga.budget.run["env_steps"] == summarise([200, 400, 600])
    assert ga.budget.run["unit"] == summarise([2, 2, 2])
    trained = compare_series(
        all_series(folders, *names), "heldout_progress", "env_steps", "training"
    )
    ga = trained.groups[2]
    assert ga.budget is not None and ga.budget.checkpoint["env_steps"] == summarise([100, 200, 300])
    assert ga.budget.selection_steps == summarise([7, 8, 9])  # 1 + (2 + s) + 4, all checkpoints
    assert trained.groups[1].budget is not None and trained.groups[1].budget.selection_steps is None


# ── the equal schedule (limitation L8.2, ADR-129) ───────────────────────────────────────────


def scored_run(units: list[int], score=lambda u: float(u), method: str = "imitation") -> RunSeries:
    """A run examined at ``units`` whose validation score V at unit u is ``score(u)`` and whose
    validation drives took 10 car-steps each; budgets equal to the unit."""
    checkpoints = tuple(
        Checkpoint(
            u,
            dict.fromkeys(BUDGETS, float(u)),
            exam(training_completion=1.0, training_progress=1.0),
            validation=score(u),
            validation_steps=10,
        )
        for u in units
    )
    return RunSeries(f"run-{method}", method, method, 0, 1, checkpoints, None)


def test_the_equal_schedules_worked_examples():
    # Imitation examined every epoch to 300.
    assert equal_schedule(range(301)) == [1, 2, 4, 7, 13, 24, 45, 84, 159, 300]
    # A GA with ten examined units from 1 on keeps all of them; unit 0 never counts.
    ga = [0, 1, 2, 3, 5, 7, 10, 12, 20, 26, 35]
    assert equal_schedule(ga) == ga[1:]
    # Random search with 13 examined units from 1 on keeps ten.
    rs = [0, 1, 2, 4, 5, 10, 20, 50, 100, 200, 433, 500, 1000, 1700]
    assert equal_schedule(rs) == [1, 2, 5, 10, 20, 50, 200, 433, 1000, 1700]
    # DAgger's rounds 0..10: rounds 1 to 10.
    assert equal_schedule(range(11)) == list(range(1, 11))


def test_the_equal_schedule_has_exactly_k_distinct_units_and_ends_at_the_last():
    for n in (11, 12, 30, 109, 1000):
        units = sorted({int(1.07**i) for i in range(n * 3)})[:n]
        picked = equal_schedule([0, *units])
        assert len(picked) == min(10, len([u for u in units if u >= 1]))
        assert len(set(picked)) == len(picked) and picked == sorted(picked)
        assert picked[0] == min(u for u in units if u >= 1) and picked[-1] == max(units)
    assert equal_schedule([0]) == [0]  # a baseline: its one checkpoint
    assert equal_schedule([0, 4, 9]) == [4, 9]
    assert equal_schedule(range(50), k=3) == [1, 7, 49]
    with pytest.raises(ValueError, match="at least one chance"):
        equal_schedule([1, 2], k=0)


def test_every_rule_picks_only_among_the_candidates():
    run = scored_run(list(range(301)), score=lambda u: 1.0 if u == 3 else 0.5)
    assert select_checkpoint(run, "validation").unit == 3  # every checkpoint
    # Epoch 3 is not a candidate: the first of the tied candidates wins.
    assert select_checkpoint(run, "validation", "equal").unit == 1
    assert select_checkpoint(run, "last", "equal").unit == 300
    assert select_checkpoint(run, "training", "equal").unit == 1
    assert [c.unit for c in candidates(run, "equal")] == [1, 2, 4, 7, 13, 24, 45, 84, 159, 300]
    assert candidates(run, "all") == run.checkpoints
    with pytest.raises(ValueError, match="unknown schedule"):
        candidates(run, "some")


def test_the_selection_steps_count_only_the_candidates():
    run = scored_run(list(range(301)))
    assert selection_steps(run, "validation") == 3010
    assert selection_steps(run, "validation", "equal") == 100
    assert selection_steps(run, "last", "equal") == 0


def test_the_candidates_never_depend_on_a_score():
    units = list(range(0, 301, 3)) + [1, 2, 5, 10, 20, 50, 100, 200]
    units = sorted(set(units))
    rng = make_rng(8)
    first = [c.unit for c in candidates(scored_run(units), "equal")]
    for _ in range(20):
        noise = {u: float(rng.random()) for u in units}
        again = [c.unit for c in candidates(scored_run(units, score=noise.get), "equal")]
        assert again == first


def test_a_planted_score_ranking_schedule_would_fail_the_independence_check():
    def planted(series: RunSeries) -> list[int]:  # the ten best by V: depends on the scores
        best = sorted(series.checkpoints, key=lambda c: -(c.validation or 0.0))[:10]
        return sorted(c.unit for c in best)

    units = list(range(301))
    a = planted(scored_run(units, score=lambda u: float(u)))
    b = planted(scored_run(units, score=lambda u: -float(u)))
    assert a != b  # what the real schedule never does (the test above)


def test_a_mixed_comparison_gives_every_method_the_same_chances():
    runs = [
        scored_run(list(range(301)), method="imitation"),
        scored_run(list(range(11)), method="dagger"),
        scored_run([0, 1, 2, 5, 10, 13, 20, 26, 31, 35, 40, 50, 66], method="ga"),
        scored_run([0, 1, 2, 5], method="random_search"),
    ]
    equal = compare_series(runs, "heldout_progress", "unit", "validation", "equal")
    assert equal.schedule == "equal"
    assert [g.chances for g in equal.groups] == [[10], [10], [10], [3]]
    every = compare_series(runs, "heldout_progress", "unit", "validation")
    assert every.schedule == "all"
    assert [g.chances for g in every.groups] == [[301], [11], [13], [4]]
    # Scores rise with the unit, so both pick each run's last candidate.
    assert [g.units for g in equal.groups] == [[300], [10], [66], [5]]
    with pytest.raises(ValueError, match="unknown schedule"):
        compare_series(runs, "heldout_progress", "unit", "validation", "most")


# ── groups by study arm and intervals (limitation L8.3, ADR-130) ────────────────────────────


def study_run(name: str, method: str, tag: str, study: str | None, value: float, sweep: str):
    """A run with one examined checkpoint (unit 1) whose held-out progress is ``value``."""
    checkpoints = (Checkpoint(1, dict.fromkeys(BUDGETS, 1.0), exam(heldout_progress=value)),)
    return RunSeries(name, method, sweep, 0, 1, checkpoints, None, study=study, tag=tag)


def test_a_runs_arm_is_its_tag_without_the_seed():
    assert arm_of("s7b-ga-s50") == "s7b-ga"
    assert arm_of("baseline-s3") == "baseline"
    assert arm_of("default") == "default"
    assert arm_of("tight-s") == "tight-s"  # no digits: not a seed
    assert arm_of("s5i2-smooth-s0") == "s5i2-smooth"


def test_grouping_by_arm_joins_a_studys_sweeps_and_keeps_other_runs_apart():
    runs = [
        study_run("a1", "ga", "s7b-ga-s50", "S7b", 0.7, "sweep-1"),
        study_run("a2", "ga", "s7b-ga-s51", "S7b", 0.8, "sweep-2"),  # resumed in another sweep
        study_run("b1", "imitation", "s7b-imitation-s50", "S7b", 0.9, "sweep-3"),
        study_run("c1", "ga", "other-s0", None, 0.5, "sweep-4"),
    ]
    by_sweep = compare_series(runs, "heldout_progress", "unit", "last")
    assert [g.group_id for g in by_sweep.groups] == ["sweep-1", "sweep-2", "sweep-3", "sweep-4"]
    by_arm = compare_series(runs, "heldout_progress", "unit", "last", group_by="arm")
    assert by_arm.group_by == "arm"
    assert [g.group_id for g in by_arm.groups] == [
        "S7b/ga/s7b-ga",
        "S7b/imitation/s7b-imitation",
        "sweep-4",
    ]
    assert [g.run_ids for g in by_arm.groups][0] == ["a1", "a2"]
    assert [g.study for g in by_arm.groups] == ["S7b", "S7b", None]
    with pytest.raises(ValueError, match="unknown grouping"):
        compare_series(runs, "heldout_progress", "unit", "last", group_by="tag")


def test_every_median_has_its_interval_and_every_group_its_difference():
    a = [
        study_run(f"a{k}", "imitation", f"x-s{k}", "S", v, "A")
        for k, v in enumerate([0.7, 0.8, 0.9])
    ]
    b = [study_run(f"b{k}", "ga", f"y-s{k}", "S", v, "B") for k, v in enumerate([0.6, 0.7, 0.8])]
    result = compare_series([*a, *b], "heldout_progress", "unit", "last")
    first, second = result.groups
    low, high = first.ci["heldout_progress"]
    assert low <= 0.8 <= high and 0.7 <= low and high <= 0.9
    assert first.ci == {k: median_interval([0.0] * 3) for k in EXAM_METRICS} | {
        "heldout_progress": median_interval([0.7, 0.8, 0.9])
    }
    assert result.reference == "A"  # the first learning group
    (d,) = result.differences
    assert d.group_id == "B" and d.estimate == pytest.approx(-0.1)
    want = bootstrap_median_difference([0.6, 0.7, 0.8], [0.7, 0.8, 0.9], make_rng(2026))
    assert (d.low, d.high) == (want.low, want.high) and d.clear == (not want.contains_zero)
    other = compare_series([*a, *b], "heldout_progress", "unit", "last", reference="B")
    assert other.reference == "B" and other.differences[0].estimate == pytest.approx(0.1)
    with pytest.raises(ValueError, match="reference group"):
        compare_series([*a, *b], "heldout_progress", "unit", "last", reference="C")


def test_intervals_do_not_depend_on_the_order_of_the_runs():
    a = [
        study_run(f"a{k}", "imitation", f"x-s{k}", "S", v, "A")
        for k, v in enumerate([0.9, 0.3, 0.7, 0.5])
    ]
    b = [study_run(f"b{k}", "ga", f"y-s{k}", "S", v, "B") for k, v in enumerate([0.2, 0.8, 0.4])]
    one = compare_series([*a, *b], "heldout_progress", "unit", "last")
    two = compare_series([*a[::-1], *b[::-1]], "heldout_progress", "unit", "last")
    assert one.groups[0].ci == two.groups[0].ci and one.differences == two.differences


def test_far_apart_groups_differ_clearly():
    a = [study_run(f"a{k}", "imitation", f"x-s{k}", "S", 0.9 + 0.01 * k, "A") for k in range(10)]
    b = [study_run(f"b{k}", "ga", f"y-s{k}", "S", 0.2 + 0.01 * k, "B") for k in range(10)]
    (d,) = compare_series([*a, *b], "heldout_progress", "unit", "last").differences
    assert d.clear and d.high < 0


# ── both stages of a hybrid (limitation L11.5, ADR-139) ─────────────────────────────────────

# The Brief's worked example (S10, imitation -> PPO, seed 20): the first stage read 39,338
# frames and its rule read 898,875 selection steps; PPO's unit 1 drove 4,472 car-steps.
PRETRAINED = {
    "run": "20261216-061912-imitation-s10-imitation-s20",
    "unit": 3,
    "method": "imitation",
    "seed": 20,
    "chosen_by": "training",
    "cost": {"env_steps": 0, "demo_frames": 39338, "teacher_queries": 0},
    "selection_steps": 898875,
    "sha256": "0" * 64,
}


def hybrid_run(tmp_path: Path, extra: dict, config: dict | None = None, tag: str = "h") -> RunStore:
    """A two-checkpoint PPO run (units 0 and 1, 4,472 car-steps in unit 1) with ``extra`` in its
    ``meta.json``; its exam cards read 100 and 200 training-track steps."""
    store = make_run(
        tmp_path,
        "ppo",
        tag,
        [line(1, 4472, 0, 0, 2.5, mean_return=1.0)],
        {0: card(train_steps=(100,)), 1: card(train_steps=(200,), heldout_progress=0.5)},
        config=config,
    )
    store.update_meta(**extra)
    return store


def dataset_folder(root: Path, name: str, teacher: dict) -> Path:
    """A dataset folder holding only the ``meta.json`` a comparison reads."""
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"teacher": teacher}), encoding="utf-8")
    return folder


def test_the_worked_example_counts_both_stages(tmp_path):
    s = run_series(hybrid_run(tmp_path, {"pretrained": PRETRAINED}))
    assert s is not None and s.first_stage is not None
    assert s.first_stage.kind == "pretrained" and s.first_stage.selection_steps == 898875
    both = counted(s)
    assert [c.budget["env_steps"] + c.budget["demo_frames"] for c in both.checkpoints] == [
        39338,
        43810,  # 4,472 + 39,338, S10's X at unit 1
    ]
    assert both.run_total()["demo_frames"] == 39338 and both.run_total()["env_steps"] == 4472
    # training time and the unit stay the run's own
    assert both.run_total()["wall_clock"] == 2.5 and both.run_total()["unit"] == 1
    assert selection_steps(both, "training") == 898875 + 300
    assert selection_steps(both, "last") == 0
    # the run's own part is untouched
    assert [c.budget["demo_frames"] for c in s.checkpoints] == [0, 0]
    assert selection_steps(s, "training") == 300


def test_compare_counts_both_stages_by_default_and_the_second_on_request(tmp_path):
    s = run_series(hybrid_run(tmp_path, {"pretrained": PRETRAINED}))
    assert s is not None
    both = compare_series([s], "heldout_progress", "demo_frames", "training")
    second = compare_series([s], "heldout_progress", "demo_frames", "training", stages="second")
    assert both.stages == "both" and second.stages == "second"
    (b,), (o,) = both.groups, second.groups
    assert b.curve is not None and b.curve.x == [39338.0]
    assert o.curve is not None and o.curve.x == [0.0]
    assert b.budget is not None and o.budget is not None
    assert (
        b.budget.run["demo_frames"] == summarise([39338]) and "demo_frames" not in b.budget.unspent
    )
    assert o.budget.run["demo_frames"] == summarise([0]) and "demo_frames" in o.budget.unspent
    assert b.budget.selection_steps == summarise([899175])
    assert o.budget.selection_steps == summarise([300])
    # the first stage's own line is there in both modes
    for table in (b.budget, o.budget):
        assert table.first_stage_runs == 1 and table.first_stage is not None
        assert table.first_stage["demo_frames"] == summarise([39338])
        assert table.first_stage["selection_steps"] == summarise([898875])
    assert b.table == o.table  # the exam numbers do not depend on what is counted
    with pytest.raises(ValueError, match="unknown stages"):
        compare_series([s], "heldout_progress", "env_steps", "last", stages="first")


def test_a_run_without_a_first_stage_is_compared_as_before(folders):
    runs = all_series(folders, "rs", "neuron", "ga")
    assert all(r.first_stage is None and counted(r) is r for r in runs)
    both = compare_series(runs, "heldout_progress", "env_steps", "training")
    second = compare_series(runs, "heldout_progress", "env_steps", "training", stages="second")
    for a, b in zip(both.groups, second.groups, strict=True):
        assert (a.curve, a.table, a.budget, a.final_budget) == (
            b.curve,
            b.table,
            b.budget,
            b.final_budget,
        )
        assert a.budget is not None and a.budget.first_stage is None
        assert a.budget.first_stage_runs == 0


def test_a_student_gets_its_teachers_cost_from_its_dataset(tmp_path):
    demos = tmp_path / "demos"
    params = {
        "run": "ga-run",
        "unit": 17,
        "method": "ga",
        "chosen_by": "unit",
        "cost": {"env_steps": 8102874, "demo_frames": 0, "teacher_queries": 0},
        "selection_steps": 0,
    }
    dataset_folder(demos, "d-network", {"kind": "network", "params": params})
    student = make_run(
        tmp_path / "runs",
        "imitation",
        "student",
        [line(1, 0, 45160, 0, 1.0, val_loss=0.1)],
        {0: card(), 1: card()},
        config={"data": {"dataset": "d-network"}},
    )
    s = run_series(student, datasets_dir=demos)
    assert s is not None and s.first_stage is not None
    assert (s.first_stage.kind, s.first_stage.unit, s.first_stage.run) == ("teacher", 17, "ga-run")
    budgets = [c.budget for c in counted(s).checkpoints]
    assert [b["env_steps"] + b["demo_frames"] for b in budgets] == [8102874, 8148034]  # S10's X
    # without the datasets folder, or with the dataset gone, the student has no first stage
    assert run_series(student).first_stage is None  # type: ignore[union-attr]
    assert run_series(student, datasets_dir=tmp_path / "none").first_stage is None  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("teacher", "counts"),
    [
        ({"kind": "expert", "params": {}}, False),  # nobody trained the scripted expert
        ({"kind": "keyboard", "params": {}}, False),  # nor a person
        ({"kind": "live", "params": {"driver": "neuron"}}, False),  # a live drive without a cost
        ({"kind": "live", "params": {"cost": {"env_steps": 5, "demo_frames": 1}}}, True),
        (
            {
                "kind": "relabelled",
                "driver": {"kind": "network", "params": {"cost": {"env_steps": 7}}},
                "labeller": {"kind": "expert"},
            },
            True,  # a relabelled dataset counts its driver, as total_experience does
        ),
    ],
)
def test_which_teachers_cost_counts(tmp_path, teacher, counts):
    demos = tmp_path / "demos"
    dataset_folder(demos, "d", teacher)
    found = first_stage({"dataset": {"id": "d"}}, {}, demos)
    assert (found is not None) == counts
    if found is not None:
        assert found.kind == "teacher" and found.selection_steps == 0
        assert set(found.cost) == {"env_steps", "demo_frames", "teacher_queries"}


def test_a_pretrained_entry_comes_before_any_dataset(tmp_path):
    demos = tmp_path / "demos"
    dataset_folder(demos, "d", {"kind": "network", "params": {"cost": {"env_steps": 1}}})
    found = first_stage({"pretrained": PRETRAINED, "dataset": {"id": "d"}}, {}, demos)
    assert found is not None and found.kind == "pretrained"
    assert first_stage({}, {}, demos) is None
    assert first_stage({"pretrained": {"run": "x"}}, {}, demos) is None  # no cost recorded
