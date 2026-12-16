"""Tests for experiment/teachers.py and `nd demo-record --teacher network` (task 11.1): which
checkpoint teaches, what its training cost, and a student trained from the recorded dataset."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.experiment.baselines import (
    hand_neuron_network,
    load_hand_neuron,
)
from neurodrive.experiment.compare import run_series, select_checkpoint, selection_steps
from neurodrive.experiment.config import ImitationRunConfig, load_config, parse_config, resolved
from neurodrive.experiment.runner import learner_from_config, resume, train_imitation_run
from neurodrive.experiment.store import RunStore
from neurodrive.experiment.teachers import network_teacher
from neurodrive.learn.supervised.demos import DemoDataset
from neurodrive.learn.supervised.imitation import ImitationLearner

REPO = Path(__file__).resolve().parents[2]
runner = CliRunner()

# unit: (training completion, training progress, held-out progress, training exam steps)
CARDS = {
    0: (0.0, 0.1, 0.9, 10),
    1: (0.5, 0.9, 1.0, 20),
    2: (1.0, 1.0, 0.2, 30),
    5: (1.0, 1.0, 0.8, 40),
}
STEPS = {1: 1_000, 2: 2_500, 3: 4_000, 4: 5_000, 5: 7_000}


def network(unit: int):
    """Unit 2 drives well (the hand-wired neuron); the others are random beginners."""
    if unit == 2:
        return hand_neuron_network(load_hand_neuron())
    return init_network(NetworkSpec(), make_rng(unit))


@pytest.fixture
def ga_run(tmp_path) -> Path:
    """A hand-written run of 5 units. Units 2 and 5 tie on the training track; unit 1 is the best
    on the held-out tracks, which must not matter."""
    store = RunStore.create(tmp_path / "runs", "ga", "t", {"method": "ga", "seed": 7})
    for unit, total in STEPS.items():
        store.append_metrics({"unit": unit, "env_steps_total": total, "wall_clock_s": 1.0})
    (store.path / "exams").mkdir()
    for unit, (done, progress, heldout, steps) in CARDS.items():
        store.save_checkpoint(unit, network(unit))
        card = {
            "exam_version": 1,
            "training": {"completion_rate": done, "progress_frac_median": progress},
            "heldout": {
                "completion_rate": 0.0,
                "progress_frac_median": heldout,
                "crash_rate": 0.0,
            },
            "tracks": [
                {"split": "train", "episodes": [{"steps": steps}]},
                {"split": "heldout", "episodes": [{"steps": 999}]},
            ],
        }
        (store.path / "exams" / f"unit_{unit}.json").write_text(json.dumps(card), "utf-8")
    store.finish("completed")
    return store.path


# ── which checkpoint teaches, and its price ─────────────────────────────────────────────────


def test_the_training_track_rule_picks_the_teacher(ga_run):
    teacher = network_teacher(ga_run)
    assert teacher.source == {
        "run": ga_run.name,
        "unit": 2,  # ties with 5 on the training track: the earlier one
        "method": "ga",
        "seed": 7,
        "chosen_by": "training",
        "cost": {"env_steps": 2_500, "demo_frames": 0, "teacher_queries": 0},
        "selection_steps": 10 + 20 + 30 + 40,
    }
    assert np.array_equal(teacher.network.flatten(), network(2).flatten())
    series = run_series(RunStore.open(ga_run))  # the rule of Compare methods
    assert select_checkpoint(series, "training").unit == 2
    assert selection_steps(series, "training") == 100


def test_a_named_unit_teaches_and_reads_no_exam(ga_run):
    source = network_teacher(ga_run, 5).source
    assert (source["unit"], source["chosen_by"], source["selection_steps"]) == (5, "unit", 0)
    assert source["cost"]["env_steps"] == 7_000
    assert network_teacher(ga_run, 0).source["cost"]["env_steps"] == 0  # before any training


def test_runs_without_a_usable_teacher_are_refused(ga_run, tmp_path):
    with pytest.raises(ValueError, match="no checkpoint for unit 3"):
        network_teacher(ga_run, 3)
    with pytest.raises(FileNotFoundError, match="not a run folder"):
        network_teacher(tmp_path)
    shutil.rmtree(ga_run / "exams")
    with pytest.raises(ValueError, match="no examined checkpoints"):
        network_teacher(ga_run)
    toy = RunStore.create(tmp_path / "runs", "toy", "t", {"seed": 0})
    toy.save_checkpoint(0, init_network(NetworkSpec(layer_sizes=(2, 4, 1)), make_rng(0)))
    with pytest.raises(ValueError, match="7"):
        network_teacher(toy.path, 0)


# ── the command ─────────────────────────────────────────────────────────────────────────────


def record(ga_run: Path, out: Path, *args: str):
    base = ["demo-record", "--teacher", "network", "--run", str(ga_run), "--tag", "ga"]
    return runner.invoke(app, [*base, "--out-dir", str(out), *args])


@pytest.mark.slow
def test_record_train_and_resume_a_student(ga_run, tmp_path, monkeypatch):
    demos = tmp_path / "demos"
    result = record(ga_run, demos, "--random-starts", "0")
    assert result.exit_code == 0, result.output
    (folder,) = list(demos.iterdir())
    assert folder.name.endswith("-network-ga")
    data = DemoDataset.load(folder)
    assert "from 10 episodes (10 finished)" in result.stdout
    assert f"teacher: {ga_run.name} unit 2 (best on the training track)" in result.stdout
    assert f"= {2_500 + data.n_frames:,}" in result.stdout
    assert data.meta["teacher"]["params"] == network_teacher(ga_run).source

    # the shipped config finds it; a shorter run learns, and resumes exactly after a failure
    shipped = resolved(load_config(REPO / "configs" / "distill.yaml"))
    shipped.update(training={"epochs": 4, "batch_size": 256}, exams=False)
    config = parse_config(shipped)
    whole = train_imitation_run(config, tmp_path / "a", datasets_dir=demos)
    metrics = whole.store.read_metrics()
    assert metrics[-1]["val_loss"] < metrics[0]["loss_before"] / 10
    assert metrics[-1]["demo_frames_total"] == data.n_frames  # the student's own budget (D3)
    assert metrics[-1]["env_steps_total"] == 0
    original = ImitationLearner.train_unit

    def fails_in_unit_3(self):
        if self.epochs == 2:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(ImitationLearner, "train_unit", fails_in_unit_3)
    with pytest.raises(RuntimeError):
        train_imitation_run(config, tmp_path / "b", datasets_dir=demos)
    monkeypatch.setattr(ImitationLearner, "train_unit", original)
    (broken,) = (tmp_path / "b").glob("*-imitation-*")
    store = RunStore.open(broken)
    resume(learner_from_config(store.read_config(), datasets_dir=demos), store)
    again = store.load_checkpoint(4)
    assert np.array_equal(again.flatten(), whole.store.load_checkpoint(4).flatten())


def test_the_command_refuses_bad_combinations_and_creates_nothing(ga_run, tmp_path):
    out = tmp_path / "demos"
    cases = (
        (["--teacher", "network"], "needs --run"),
        (["--run", str(ga_run)], "need --teacher network"),
        (["--unit", "2"], "need --teacher network"),
        (
            ["--teacher", "network", "--run", str(ga_run), "--starts-from", "expert-x"],
            "only for the expert",
        ),
        (["--teacher", "network", "--run", str(ga_run), "--unit", "3"], "no checkpoint"),
        (["--teacher", "network", "--run", str(tmp_path / "no")], "not a run folder"),
        (
            ["--teacher", "network", "--run", str(ga_run), "--track", "hairpins_01"],
            "held-out track",
        ),
    )
    for args, message in cases:
        result = runner.invoke(app, ["demo-record", *args, "--out-dir", str(out)])
        assert result.exit_code == 2, args
        assert message in result.output, (args, result.output)
    assert not out.exists()


def test_the_shipped_config_is_imitation_with_another_teacher():
    distill = load_config(REPO / "configs" / "distill.yaml")
    assert isinstance(distill, ImitationRunConfig)
    mine, cloning = resolved(distill), resolved(load_config(REPO / "configs" / "imitation.yaml"))
    assert mine["data"].pop("dataset") == "network-ga"
    assert cloning["data"].pop("dataset") == "expert-default"
    assert (mine.pop("seed"), cloning.pop("seed")) == (100, 0)  # apart from GA seeds (ADR-088)
    assert (mine.pop("tag"), mine.pop("checkpoint_every")) == ("distill", 5)
    assert (cloning.pop("tag"), cloning.pop("checkpoint_every")) == ("default", 1)
    assert mine == cloning
