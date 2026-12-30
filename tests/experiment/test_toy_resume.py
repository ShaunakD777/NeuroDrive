"""Toy runs can be resumed (limitation L5.7, ADR-117): a stopped run, continued, equals the run that
was never stopped, bit for bit, for every optimizer, batch size and decay."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.core.rng import make_rng
from neurodrive.experiment.config import load_config
from neurodrive.experiment.db import check
from neurodrive.experiment.runner import train_toy_run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.base import Resumable
from neurodrive.learn.supervised.train_toy import ToyConfig, ToyLearner

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
EPOCHS = 60


def same_run(a: RunStore, b: RunStore) -> None:
    """Equal in everything except wall-clock times and the run's own name."""

    def metrics(store):
        return [{k: v for k, v in m.items() if k != "wall_clock_s"} for m in store.read_metrics()]

    assert metrics(a) == metrics(b) and len(metrics(a)) > 0
    assert a.checkpoint_units() == b.checkpoint_units()
    for unit in a.checkpoint_units():
        assert a.load_checkpoint(unit).equals(b.load_checkpoint(unit))
    (state_a, runner_a), (state_b, runner_b) = a.load_state(), b.load_state()
    assert runner_a["unit"] == runner_b["unit"] == metrics(a)[-1]["unit"]
    assert state_a.info == state_b.info and state_a.arrays.keys() == state_b.arrays.keys()
    for name, values in state_a.arrays.items():
        assert np.array_equal(values, state_b.arrays[name]), name


@pytest.mark.parametrize("decay", [False, True])
@pytest.mark.parametrize("batch_size", [None, 16])
@pytest.mark.parametrize("optimizer", ["sgd", "momentum", "rmsprop", "adam"])
def test_a_restored_learner_continues_bit_for_bit(optimizer, batch_size, decay, tmp_path):
    settings = {"lr_half_life": 20, "weight_decay": 0.01} if decay else {}
    config = ToyConfig.for_task(
        "sine",
        optimizer=optimizer,
        optimizer_settings=settings,
        batch_size=batch_size,
        learning_rate=0.005,
        val_fraction=0.25,
    )
    whole = ToyLearner(config, make_rng(3))
    assert isinstance(whole, Resumable)
    for _ in range(7):
        whole.train_unit()
    store = RunStore.create(tmp_path, "toy_sine", "state", {})  # through the file, as a run does
    store.save_state(whole.state(), {"unit": 7})
    expected = [whole.train_unit().metrics for _ in range(8)]
    saved, _ = store.load_state()
    resumed = ToyLearner(config, make_rng(3))
    resumed.restore(saved)
    assert [resumed.train_unit().metrics for _ in range(8)] == expected
    assert resumed.network.equals(whole.network)


@pytest.mark.parametrize("interval, kept", [(0.0, 41), (1e9, 0)])
def test_a_failed_toy_run_is_finished_by_nd_resume(interval, kept, tmp_path, monkeypatch):
    """With a state after every epoch 41 epochs are kept; with none saved yet it starts again."""
    config = load_config(CONFIGS / "toy_two_spirals.yaml", epochs=EPOCHS, tag="whole")
    whole = train_toy_run(config, tmp_path / "whole").store
    original, calls = ToyLearner.train_unit, []

    def fails_in_epoch_42(self):
        calls.append(1)
        if len(calls) == 42:
            raise RuntimeError("stopped on purpose")
        return original(self)

    monkeypatch.setattr(ToyLearner, "train_unit", fails_in_epoch_42)
    monkeypatch.setattr(ToyLearner, "state_interval_s", interval)
    with pytest.raises(RuntimeError, match="on purpose"):
        train_toy_run(config, tmp_path / "cut")
    (folder,) = [p for p in (tmp_path / "cut").iterdir() if p.is_dir()]
    store = RunStore.open(folder)
    assert len(store.read_metrics()) == 41
    assert (0 if store.load_state() is None else store.load_state()[1]["unit"]) == kept
    calls.clear()
    monkeypatch.setattr(ToyLearner, "train_unit", original)
    answer = CliRunner().invoke(app, ["resume", "--run", str(folder)])
    assert answer.exit_code == 0, answer.output
    assert f"status: completed after {EPOCHS} units" in answer.stdout and "loss: " in answer.stdout
    same_run(store, whole)
    assert check(tmp_path / "cut") == []


def test_the_state_is_saved_about_once_a_second_and_after_the_last_epoch(tmp_path, monkeypatch):
    saved = []
    original = RunStore.save_state
    monkeypatch.setattr(
        RunStore,
        "save_state",
        lambda self, state, runner: (saved.append(runner["unit"]), original(self, state, runner)),
    )
    monkeypatch.setattr(ToyLearner, "state_interval_s", 1e9)
    train_toy_run(load_config(CONFIGS / "toy_line.yaml", epochs=30), tmp_path)
    assert saved == [30]


# `nd` in a process of its own that stops by itself 5 epochs after its first saved state and waits
# to be killed. Without it the whole run takes a few seconds, and on a busy machine it was over
# before the test had seen the state and killed it (GitHub, 2026-12-30).
WAITS_TO_BE_KILLED = """
import time
from neurodrive.cli import app
from neurodrive.experiment.store import RunStore
from neurodrive.learn.supervised.train_toy import ToyLearner
ToyLearner.state_interval_s = 0.2
save, train, since = RunStore.save_state, ToyLearner.train_unit, []
def save_state(self, *args, **kwargs):
    save(self, *args, **kwargs)
    since.append(0)
def train_unit(self, *args, **kwargs):
    if since:
        since[0] += 1
        if since[0] > 5:
            print("waiting", flush=True)
            time.sleep(600)
    return train(self, *args, **kwargs)
RunStore.save_state, ToyLearner.train_unit = save_state, train_unit
app()
"""


@pytest.mark.slow
def test_a_killed_toy_process_is_finished_by_nd_resume(tmp_path):
    """The real thing: `nd train` in its own process, killed soon after its first saved state."""
    config, runs = CONFIGS / "toy_two_spirals.yaml", tmp_path / "cut"
    process = subprocess.Popen(
        [sys.executable, "-c", WAITS_TO_BE_KILLED, "train", "--config", str(config)]
        + ["--runs-dir", str(runs)],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert any(line.strip() == "waiting" for line in process.stdout)  # False if it ended instead
    process.kill()
    process.wait(30)
    (folder,) = [p for p in runs.iterdir() if p.is_dir()]
    store = RunStore.open(folder)
    assert store.read_meta()["status"] == "running"
    unit = store.load_state()[1]["unit"]
    assert 0 < unit < 2000
    assert len(store.read_metrics()) == unit + 5  # 5 epochs the state has not seen
    answer = CliRunner().invoke(app, ["resume", "--run", str(folder)])
    assert answer.exit_code == 0, answer.output
    same_run(store, train_toy_run(load_config(config), tmp_path / "whole").store)
