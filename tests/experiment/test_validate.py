"""Tests for experiment/validate.py, the validation rule and `nd validate` (limitation L5.2,
ADR-109): the Brief's worked examples, the drives on the validation roads and on a multi-road
run's own training roads, determinism, skipping, and what other tools must not notice."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.experiment import validate as v
from neurodrive.experiment.baselines import hand_neuron_network, load_hand_neuron
from neurodrive.experiment.compare import (
    Checkpoint,
    RunSeries,
    run_series,
    select_checkpoint,
    selection_steps,
)
from neurodrive.experiment.db import Mirror, check
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.experiment.reproduce import compare_runs
from neurodrive.experiment.store import RunStore
from neurodrive.experiment.teachers import network_teacher

runner = CliRunner()
TWO_ROADS = ["training/train_gentle_01", "training/train_tight_01"]


# ── the worked examples of the Brief ────────────────────────────────────────────────────────


def _point(unit: int, score: float | None, steps: int = 0) -> Checkpoint:
    exam = {"training_completion": 1.0, "training_progress": 1.0}  # all lap: the old rule ties
    return Checkpoint(unit, {}, exam, 10, validation=score, validation_steps=steps)


def test_the_validation_rule_picks_the_highest_v_and_the_earliest_of_equals():
    series = RunSeries(
        "r", "ga", "r", 0, 1,
        (_point(10, 0.62, 70_000), _point(30, 0.81, 85_000), _point(60, 0.74, 90_000)),
        None,
    )  # fmt: skip
    assert select_checkpoint(series, "training").unit == 10  # a three-way tie: the earliest
    assert select_checkpoint(series, "validation").unit == 30
    assert selection_steps(series, "validation") == 245_000
    tied = replace(series, checkpoints=(_point(10, 0.5), _point(30, 0.81), _point(60, 0.81)))
    assert select_checkpoint(tied, "validation").unit == 30  # not 60


def test_the_validation_rule_refuses_a_run_without_its_drives():
    series = RunSeries("run-x", "ga", "r", 0, 1, (_point(0, 0.3), _point(1, None)), None)
    with pytest.raises(ValueError, match="units 1 lack; make them with: nd validate --run run-x"):
        select_checkpoint(series, "validation")
    one = replace(series, checkpoints=(_point(0, None),))
    assert select_checkpoint(one, "validation").unit == 0  # a baseline: nothing to choose
    with pytest.raises(ValueError, match="unknown selection"):
        select_checkpoint(series, "heldout")


def _episode(progress: float) -> dict:
    return {"progress_frac": progress, "completed": progress >= 1.0, "steps": 100}


def test_v_t_and_g_from_the_drives():
    four = v._summary([_episode(p) for p in (1.0, 1.0, 0.5, 0.74)])
    assert four["score"] == pytest.approx(0.81)
    assert four["steps"] == 400
    ten = v._summary([_episode(1.0)] * 8 + [_episode(0.4), _episode(0.6)])
    assert ten["completion_rate"] == pytest.approx(0.8)
    assert ten["progress_frac_median"] == pytest.approx(1.0)


def test_the_training_deal_is_start_k_on_road_k_mod_k():
    assert v.training_deal(2) == [[0, 2, 4, 6, 8], [1, 3, 5, 7, 9]]
    assert v.training_deal(1) == [list(range(10))]
    assert v.training_deal(10) == [[k] for k in range(10)]
    with pytest.raises(ValueError):
        v.training_deal(11)


# ── the roads ───────────────────────────────────────────────────────────────────────────────


def test_the_validation_roads(tmp_path):
    roads = v.validation_roads()
    assert len(roads.tracks) == 8
    assert roads.names == sorted(roads.names)
    assert {t.split for t in roads.tracks} == {"validation"}
    assert v.validation_roads().sha256 == roads.sha256
    # a road of another split in the folder is refused
    (tmp_path / "validation").mkdir()
    shutil.copy(DEFAULT_TRACKS_DIR / "training" / "train_gentle_01.json", tmp_path / "validation")
    with pytest.raises(ValueError, match="not 'validation'"):
        v.validation_roads(tmp_path)


def test_a_runs_training_roads():
    assert v.run_training_roads({"fitness": {"track": "train_loop_01"}}, {}) is None
    assert v.run_training_roads({"method": "imitation"}, {"dataset": {"id": "x"}}) is None
    roads = v.run_training_roads({"fitness": {"tracks": TWO_ROADS}}, {})
    assert roads is not None and roads.names == ["train_gentle_01", "train_tight_01"]
    one = v.run_training_roads({"environment": {"track": None, "tracks": TWO_ROADS[:1]}}, {})
    assert one is not None and one.names == ["train_gentle_01"]  # a list of one is still a list
    meta = {"dataset": {"tracks": ["train_tight_01", "train_gentle_02"]}}
    both = v.run_training_roads({"dagger": {"tracks": TWO_ROADS}}, meta)
    assert both is not None
    assert both.names == ["train_gentle_01", "train_tight_01", "train_gentle_02"]


# ── a hand-written run ──────────────────────────────────────────────────────────────────────


def _network(unit: int):
    """Unit 2 drives (the hand-wired neuron); unit 0 is a random beginner."""
    if unit == 2:
        return hand_neuron_network(load_hand_neuron())
    return init_network(NetworkSpec(), make_rng(unit))


def _make_run(folder: Path, config: dict) -> Path:
    """Units 0 and 2, both finishing every training start on their (made-up) exam cards."""
    store = RunStore.create(folder, "ga", "t", {"method": "ga", "seed": 7, **config})
    (store.path / "exams").mkdir()
    for unit in (0, 2):
        store.append_metrics({"unit": unit, "env_steps_total": 100 * unit, "wall_clock_s": 1.0})
        store.save_checkpoint(unit, _network(unit))
        card = {
            "exam_version": 1,
            "training": {"completion_rate": 1.0, "progress_frac_median": 1.0},
            "heldout": {"completion_rate": 0.0, "progress_frac_median": 0.0, "crash_rate": 0.0},
            "tracks": [{"split": "train", "episodes": [{"steps": 10}]}],
        }
        (store.path / "exams" / f"unit_{unit}.json").write_text(json.dumps(card), "utf-8")
    store.finish("completed")
    return store.path


@pytest.fixture(scope="module")
def validated(tmp_path_factory) -> Path:
    run = _make_run(tmp_path_factory.mktemp("runs"), {"fitness": {"track": "train_loop_01"}})
    v.validate_run(run)
    return run


def test_nd_validate_writes_each_checkpoints_drives_and_the_rule_reads_them(validated):
    store = RunStore.open(validated)
    assert store.selection_units("validation") == [0, 2]
    assert store.selection_units("training_roads") == []  # one road: the exam's row serves
    record = store.load_selection("validation", 2)
    assert record is not None
    assert record["roads"] == v.validation_roads().names
    assert [len(t["episodes"]) for t in record["tracks"]] == [5] * 8
    progress = [e["progress_frac"] for t in record["tracks"] for e in t["episodes"]]
    assert record["summary"]["score"] == pytest.approx(sum(progress) / 40)
    series = run_series(store)
    assert series is not None
    assert select_checkpoint(series, "training").unit == 0  # a tie on the training track
    assert series.checkpoints[1].validation > series.checkpoints[0].validation
    assert select_checkpoint(series, "validation").unit == 2
    assert selection_steps(series, "validation") == sum(
        store.load_selection("validation", u)["summary"]["steps"] for u in (0, 2)
    )


def test_validation_is_deterministic_and_skips_what_is_done(validated, tmp_path):
    files = {p.name: p.read_bytes() for p in (validated / "validation").glob("*.json")}
    assert v.validate_run(validated).driven == {"validation": []}  # nothing left to drive
    again = v.validate_run(validated, again=True, workers=2)
    assert again.driven == {"validation": [0, 2]}
    assert {p.name: p.read_bytes() for p in (validated / "validation").glob("*.json")} == files
    # a record of other roads is not reused
    store = RunStore.open(validated)
    record = store.load_selection("validation", 0)
    store.save_selection("validation", 0, {**record, "roads_sha256": "other"})
    assert v.validate_run(validated).driven == {"validation": [0]}
    assert (validated / "validation" / "unit_0.json").read_bytes() == files["unit_0.json"]


def test_resuming_forgets_later_validation_drives(validated, tmp_path):
    copy = shutil.copytree(validated, tmp_path / validated.name)
    RunStore.open(copy).cut_back(0)
    assert RunStore.open(copy).selection_units("validation") == [0]


@pytest.mark.filterwarnings("ignore:the database mirror:RuntimeWarning")
def test_reproduce_and_the_database_do_not_notice_the_drives(validated, tmp_path):
    bare = shutil.copytree(validated, tmp_path / "bare" / validated.name)
    shutil.rmtree(bare / "validation")
    assert compare_runs(validated, bare).same
    db = tmp_path / "bare" / "neurodrive.db"
    mirror = Mirror(db)
    mirror.sync_run(RunStore.open(bare))
    mirror.close()
    before = check(tmp_path / "bare", db)  # (this hand-written card is too thin for it anyway)
    shutil.copytree(validated / "validation", bare / "validation")
    assert check(tmp_path / "bare", db) == before


def test_a_multi_road_run_gets_its_training_rule_from_its_own_roads(tmp_path):
    run = _make_run(tmp_path / "runs", {"fitness": {"tracks": TWO_ROADS}})
    store = RunStore.open(run)
    series = run_series(store)
    assert series is not None and series.several_roads
    with pytest.raises(ValueError, match="nd validate"):
        select_checkpoint(series, "training")
    with pytest.raises(ValueError, match="nd validate"):
        network_teacher(run)  # the default teacher needs the rule
    done = v.validate_run(run, workers=2)
    assert done.training_roads == ["train_gentle_01", "train_tight_01"]
    assert done.driven == {"validation": [0, 2], "training_roads": [0, 2]}
    record = store.load_selection("training_roads", 2)
    assert record is not None and record["spec"]["deal"] == "start k on road k mod K"
    dealt = [[e["start_index"] for e in t["episodes"]] for t in record["tracks"]]
    assert dealt == [[0, 2, 4, 6, 8], [1, 3, 5, 7, 9]]
    lateral = [e["start_lateral_m"] for t in record["tracks"] for e in t["episodes"]]
    assert sorted(lateral) == [0.0] * 5 + [1.5] * 5  # the exam's starts, as training deals them
    series = run_series(store)
    assert series is not None
    expected = max(series.checkpoints, key=lambda c: c.roads_training)  # earliest of equals
    assert select_checkpoint(series, "training") == expected
    steps = sum(store.load_selection("training_roads", u)["summary"]["steps"] for u in (0, 2))
    assert selection_steps(series, "training") == steps
    teacher = network_teacher(run)
    assert teacher.source["chosen_by"] == "training"
    assert teacher.source["unit"] == expected.unit
    assert teacher.source["selection_steps"] == steps


def test_the_command(validated):
    result = runner.invoke(app, ["validate", "--run", str(validated)])
    assert result.exit_code == 0, result.output
    assert "validation: 0 checkpoints driven now" in result.output
    assert "validation rule picks unit 2" in result.output
    assert "training rule picks unit 0" in result.output
    bad = runner.invoke(app, ["validate", "--run", str(validated), "--units", "7"])
    assert bad.exit_code == 2
    assert "no exam card for units [7]" in bad.output


def test_the_equal_schedule_drives_only_its_candidates(tmp_path):
    """Limitation L8.2 (ADR-129): units 0 and 2 examined; the equal schedule reads unit 2 only."""
    run = _make_run(tmp_path / "runs", {"fitness": {"track": "train_loop_01"}})
    done = v.validate_run(run, schedule="equal")
    assert done.driven == {"validation": [2]}
    series = run_series(RunStore.open(run))
    assert series is not None
    with pytest.raises(ValueError, match="nd validate"):
        select_checkpoint(series, "validation")  # every checkpoint needs unit 0's drives too
    assert select_checkpoint(series, "validation", "equal").unit == 2
    with pytest.raises(ValueError, match="unknown schedule"):
        v.validate_run(run, schedule="half")
    result = runner.invoke(app, ["validate", "--run", str(run), "--schedule", "equal"])
    assert result.exit_code == 0, result.output
    assert "equal schedule: units 2" in result.output
    assert "validation rule picks unit 2" in result.output
