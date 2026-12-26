"""Tests for ``POST /api/compare``: methods side by side on the Driving Exam (api v1.27, task 8.1,
ADR-069), on real trained run folders: a 2-seed GA sweep examined at every checkpoint, the random
network for 2 seeds and the hand-wired neuron, and a toy run (no exam)."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neurodrive.experiment.baselines import make_baselines
from neurodrive.experiment.config import load_config, parse_config
from neurodrive.experiment.runner import sweep_seeds, train_toy_run
from neurodrive.experiment.stats import summarise
from neurodrive.server.app import MAX_METHOD_COMPARE_RUNS, create_app
from neurodrive.server.schemas import MethodCompareResponse

pytestmark = pytest.mark.slow  # trains and examines runs (about 35 s)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("runs")
    config = parse_config(
        {
            "method": "ga",
            "tag": "cmp",
            "population": {"size": 5, "elite": 1},
            "variation": {"mutation_rate": 0.1, "mutation_strength": 0.2},
            "fitness": {"start_fractions": [0.0], "lateral_offsets": [0.0], "target_laps": 1},
            "budget": {"units": 2},
            "exams": True,
        }
    )
    sweep, ga = sweep_seeds(config, [0, 1], folder)
    baselines = make_baselines(folder, names=("random_network", "hand_neuron"), seeds=(0, 1))
    toy = train_toy_run(load_config(CONFIGS / "toy_xor.yaml", tag="cmp", epochs=3), folder)
    return {
        "client": TestClient(create_app(runs_dir=folder, datasets_dir=folder / "none")),
        "sweep": sweep,
        "ga": [r.store for r in ga],
        "random": [b.store for b in baselines if b.store.read_meta()["method"] == "random_network"],
        "neuron": next(
            b.store for b in baselines if b.store.read_meta()["method"] == "hand_neuron"
        ),
        "toy": toy.store,
    }


def ids(stores) -> list[str]:
    return [s.path.name for s in stores]


def post(runs, run_ids, **options):
    answer = runs["client"].post("/api/compare", json={"run_ids": run_ids, **options})
    assert answer.status_code == 200, answer.text
    return MethodCompareResponse.model_validate(answer.json())


def cards(store) -> dict[int, dict]:
    return {
        int(p.stem.removeprefix("unit_")): json.loads(p.read_text(encoding="utf-8"))
        for p in (store.path / "exams").glob("unit_*.json")
    }


def test_the_answer_agrees_with_the_cards_and_metrics_lines(runs):
    every = [
        *ids(runs["ga"]),
        *ids(runs["random"]),
        runs["neuron"].path.name,
        runs["toy"].path.name,
    ]
    result = post(runs, every)
    assert result.metric == "heldout_progress" and result.budget == "env_steps"
    assert result.selection == "last" and result.exam_version == 1
    assert result.skipped == [runs["toy"].path.name]
    ga, random, neuron = result.groups
    assert ga.group_id == runs["sweep"] and ga.method == "ga" and ga.seeds == [0, 1]
    assert random.baseline and neuron.baseline and not ga.baseline
    # Table: each seed's last examined checkpoint, summarised across the seeds.
    last = [cards(s)[2] for s in runs["ga"]]
    assert ga.units == [2, 2]
    expected = summarise([c["heldout"]["progress_frac_median"] for c in last])
    assert ga.table.heldout_progress.median == pytest.approx(expected.median, rel=1e-5)
    assert ga.seed_values == pytest.approx(
        [c["heldout"]["progress_frac_median"] for c in last], rel=1e-5
    )
    crash = summarise([c["heldout"]["crash_rate"] for c in last])
    assert ga.table.heldout_crash.q3 == pytest.approx(crash.q3, rel=1e-5)
    # Budgets: the metrics line of the checkpoint's own unit.
    finals = [s.read_metrics()[-1]["env_steps_total"] for s in runs["ga"]]
    assert ga.final_budget == pytest.approx(finals, rel=1e-5)
    # Curve: from 0 to the smaller final budget, every point a checkpoint budget of some seed.
    steps = {0} | {r["env_steps_total"] for s in runs["ga"] for r in s.read_metrics()}
    assert ga.curve_x[0] == 0 and ga.curve_x[-1] == pytest.approx(min(finals), rel=1e-5)
    assert all(any(abs(x - b) <= 1e-5 * max(b, 1) for b in steps) for x in ga.curve_x)
    assert len(ga.curve_x) == len(ga.curve_median) == len(ga.curve_q1) == len(ga.curve_q3)
    # At the last point x = the smaller final budget, each seed holds its latest card spent by x.
    x = min(finals)
    held = []
    for store in runs["ga"]:
        spent = {0: 0} | {r["unit"]: r["env_steps_total"] for r in store.read_metrics()}
        unit = max(u for u in cards(store) if spent[u] <= x)
        held.append(cards(store)[unit]["heldout"]["progress_frac_median"])
    assert ga.curve_median[-1] == pytest.approx(summarise(held).median, rel=1e-5)
    # Baselines: their one card at unit 0, no curve.
    neuron_card = cards(runs["neuron"])[0]
    assert neuron.units == [0] and neuron.curve_x == []
    assert neuron.table.heldout_progress.median == pytest.approx(
        neuron_card["heldout"]["progress_frac_median"], rel=1e-5
    )
    assert random.run_ids == ids(runs["random"])
    # The GA's own panel: best fitness so far per generation, its formula named.
    (panel,) = result.panels
    assert (panel.method, panel.metric, panel.objective, panel.formula) == (
        "ga",
        "best_fitness",
        "fitness",
        "time_bonus",
    )
    (bands,) = panel.groups
    best = [[r["best_fitness"] for r in s.read_metrics()] for s in runs["ga"]]
    assert bands.unit == [1, 2]
    assert bands.median == pytest.approx(
        [summarise(v).median for v in zip(*best, strict=True)], rel=1e-5
    )


def test_other_currencies_and_the_training_selection(runs):
    by_unit = post(runs, ids(runs["ga"]), budget="unit", metric="training_progress")
    assert by_unit.groups[0].curve_x == [0, 1, 2]
    clock = post(runs, ids(runs["ga"]), budget="wall_clock")
    assert clock.groups[0].final_budget == pytest.approx(
        [s.read_metrics()[-1]["wall_clock_s"] for s in runs["ga"]], rel=1e-5
    )
    flat = post(runs, ids(runs["ga"]), budget="demo_frames")  # the GA records no demonstrations
    assert flat.groups[0].curve_x == [0] and flat.groups[0].flat
    chosen = post(runs, ids(runs["ga"]), selection="training")
    for store, unit in zip(runs["ga"], chosen.groups[0].units, strict=True):
        training = {
            u: (c["training"]["completion_rate"], c["training"]["progress_frac_median"])
            for u, c in cards(store).items()
        }
        best = max(training.values())
        assert unit == min(u for u, v in training.items() if v == best)


def training_drive_steps(card: dict) -> int:
    """Car-steps of a card's training-track drives, counted here from the card itself."""
    return sum(e["steps"] for t in card["tracks"] if t["split"] == "train" for e in t["episodes"])


def test_the_budget_table_agrees_with_the_folders(runs):
    every = [*ids(runs["ga"]), runs["neuron"].path.name]
    last = post(runs, every)
    ga, neuron = last.groups
    lines = [s.read_metrics()[-1] for s in runs["ga"]]
    for field, name in (
        ("env_steps_total", "env_steps"),
        ("demo_frames_total", "demo_frames"),
        ("teacher_queries_total", "teacher_queries"),
        ("wall_clock_s", "wall_clock"),
        ("unit", "unit"),
    ):
        want = summarise([line[field] for line in lines])
        got = getattr(ga.budget.run, name)
        assert (got.median, got.q1, got.q3) == pytest.approx(
            (want.median, want.q1, want.q3), rel=1e-5
        )
    assert ga.budget.run.env_steps.median > 0 and ga.budget.run.demo_frames.q3 == 0
    assert ga.budget.unspent == ["demo_frames", "teacher_queries"]
    every_currency = ["env_steps", "demo_frames", "teacher_queries", "wall_clock", "unit"]
    assert neuron.budget.unspent == every_currency
    # The last checkpoint is the last unit here, so both rows agree; nothing was chosen.
    assert ga.budget.checkpoint == ga.budget.run and ga.budget.selection_steps is None
    assert neuron.budget.run.env_steps.q3 == 0 and neuron.budget.selection_steps is None
    chosen = post(runs, every, selection="training")
    ga, neuron = chosen.groups
    spent = [sum(training_drive_steps(c) for c in cards(store).values()) for store in runs["ga"]]
    want = summarise(spent)
    got = ga.budget.selection_steps
    assert got is not None and min(spent) > 0
    assert (got.median, got.q1, got.q3) == pytest.approx((want.median, want.q1, want.q3), rel=1e-5)
    at = [
        0 if u == 0 else s.read_metrics()[u - 1]["env_steps_total"]
        for s, u in zip(runs["ga"], ga.units, strict=True)
    ]
    assert ga.budget.checkpoint.env_steps.median == pytest.approx(summarise(at).median, rel=1e-5)
    assert neuron.budget.selection_steps is None  # a baseline has nothing to choose from


def test_refusals(runs):
    client = runs["client"]
    assert client.post("/api/compare", json={"run_ids": []}).status_code == 422
    too_many = [runs["neuron"].path.name] * (MAX_METHOD_COMPARE_RUNS + 1)
    assert client.post("/api/compare", json={"run_ids": too_many}).status_code == 422
    one = ids(runs["ga"])[:1]
    assert client.post("/api/compare", json={"run_ids": one, "metric": "loss"}).status_code == 422
    assert client.post("/api/compare", json={"run_ids": one, "budget": "epochs"}).status_code == 422
    assert client.post("/api/compare", json={"run_ids": one, "extra": 1}).status_code == 422
    assert (
        client.post("/api/compare", json={"run_ids": ["20260101-000000-ga-nope"]}).status_code
        == 404
    )
    assert client.post("/api/compare", json={"run_ids": ["../etc"]}).status_code == 404
    toy = client.post("/api/compare", json={"run_ids": [runs["toy"].path.name]})
    assert toy.status_code == 400 and "exam card" in toy.json()["detail"]


def test_a_card_changed_on_disk_is_read_again(runs, tmp_path):
    import shutil

    copy = tmp_path / "runs"
    shutil.copytree(runs["neuron"].path, copy / runs["neuron"].path.name)
    client = TestClient(create_app(runs_dir=copy, datasets_dir=copy / "none"))
    run_id = runs["neuron"].path.name
    first = client.post("/api/compare", json={"run_ids": [run_id]}).json()
    path = copy / run_id / "exams" / "unit_0.json"
    card = json.loads(path.read_text(encoding="utf-8"))
    card["heldout"]["progress_frac_median"] = 0.5
    path.write_text(json.dumps(card, indent=1), encoding="utf-8")  # another size: a new card
    second = client.post("/api/compare", json={"run_ids": [run_id]}).json()
    assert first["groups"][0]["table"]["heldout_progress"]["median"] != 0.5
    assert second["groups"][0]["table"]["heldout_progress"]["median"] == 0.5


def test_the_validation_selection(runs, tmp_path):
    """Limitation L5.2 (ADR-109, api v1.37): refused, naming the command, until `nd validate` has
    driven every checkpoint; then each run's checkpoint with the highest V (the earliest of
    equals), and the validation drives as selection steps. A baseline needs no drives."""
    import shutil

    from neurodrive.experiment.store import RunStore
    from neurodrive.experiment.validate import validate_run

    copy = tmp_path / "runs"
    ga = [shutil.copytree(s.path, copy / s.path.name) for s in runs["ga"]]
    neuron = shutil.copytree(runs["neuron"].path, copy / runs["neuron"].path.name)
    client = TestClient(create_app(runs_dir=copy, datasets_dir=copy / "none"))
    names = [p.name for p in ga]
    refused = client.post("/api/compare", json={"run_ids": names, "selection": "validation"})
    assert refused.status_code == 400
    assert f"nd validate --run {names[0]}" in refused.json()["detail"]
    for path in ga:
        validate_run(path)
    answer = client.post(
        "/api/compare", json={"run_ids": [*names, neuron.name], "selection": "validation"}
    )
    assert answer.status_code == 200, answer.text
    result = MethodCompareResponse.model_validate(answer.json())
    assert result.selection == "validation"
    group, baseline = result.groups
    wanted, steps = [], []
    for path in ga:
        store = RunStore.open(path)
        records = {u: store.load_selection("validation", u) for u in store.exam_units()}
        scores = {u: r["summary"]["score"] for u, r in records.items()}
        best = max(scores.values())
        wanted.append(min(u for u, s in scores.items() if s == best))
        steps.append(sum(r["summary"]["steps"] for r in records.values()))
    assert group.units == wanted
    assert group.budget.selection_steps.median == pytest.approx(summarise(steps).median, rel=1e-5)
    assert baseline.units == [0] and baseline.budget.selection_steps is None


def test_the_equal_schedule(runs):
    """Limitation L8.2 (ADR-129, api v1.45): the default answers as before ("all", every examined
    checkpoint a chance); "equal" leaves unit 0 out and echoes the schedule."""
    every = post(runs, ids(runs["ga"]), selection="training")
    assert every.schedule == "all"
    units = [sorted(cards(s)) for s in runs["ga"]]
    assert every.groups[0].chances == [len(u) for u in units]
    equal = post(runs, ids(runs["ga"]), selection="training", schedule="equal")
    assert equal.schedule == "equal"
    assert equal.groups[0].chances == [len([x for x in u if x >= 1]) for u in units]
    bad = runs["client"].post("/api/compare", json={"run_ids": ids(runs["ga"]), "schedule": "x"})
    assert bad.status_code == 422


def test_a_study_grouped_by_arm_with_intervals(runs, tmp_path):
    """Limitation L8.3 (ADR-130, api v1.46): the run list names each run's study; group_by "arm"
    joins a study's runs of one arm even from two sweeps; every median has its interval, every
    group but the reference its difference; an unknown reference answers 400."""
    import shutil

    from neurodrive.core.rng import make_rng
    from neurodrive.experiment.stats import bootstrap_median_ci
    from neurodrive.server.schemas import RunListResponse

    copy = tmp_path / "runs"
    ga = [shutil.copytree(s.path, copy / s.path.name) for s in runs["ga"]]
    neuron = shutil.copytree(runs["neuron"].path, copy / runs["neuron"].path.name)
    for k, path in enumerate(ga):  # two sweeps of one study arm
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        meta.update(study="SX", sweep=f"sweep-{k}", tag=f"sx-ga-s{k}")
        (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    client = TestClient(create_app(runs_dir=copy, datasets_dir=copy / "none"))
    listing = RunListResponse.model_validate(client.get("/api/runs").json())
    studies = {r.run_id: r.study for r in listing.runs}
    assert [studies[p.name] for p in ga] == ["SX", "SX"] and studies[neuron.name] is None
    names = [p.name for p in ga]
    by_sweep = client.post("/api/compare", json={"run_ids": [*names, neuron.name]}).json()
    assert [g["group_id"] for g in by_sweep["groups"]] == ["sweep-0", "sweep-1", neuron.name]
    answer = client.post("/api/compare", json={"run_ids": [*names, neuron.name], "group_by": "arm"})
    assert answer.status_code == 200, answer.text
    result = MethodCompareResponse.model_validate(answer.json())
    assert result.group_by == "arm" and result.reference == "SX/ga/sx-ga"
    group, baseline = result.groups
    assert group.group_id == "SX/ga/sx-ga" and group.study == "SX" and group.run_ids == names
    want = bootstrap_median_ci(group.seed_values, make_rng(2026))
    assert group.ci.heldout_progress.low == pytest.approx(want.low, rel=1e-5)
    assert group.ci.heldout_progress.high == pytest.approx(want.high, rel=1e-5)
    (d,) = result.differences
    assert d.group_id == baseline.group_id
    assert d.estimate == pytest.approx(
        baseline.table.heldout_progress.median - group.table.heldout_progress.median, abs=1e-5
    )
    bad = client.post("/api/compare", json={"run_ids": names, "reference": "nope"})
    assert bad.status_code == 400 and "reference group" in bad.json()["detail"]
