"""Tests for PPO runs that start from a network the GA evolved (task 11.3, ADR-090): which network
evolution hands over, what it cost, and that a killed run continues exactly."""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.rng import make_rng
from neurodrive.experiment.baselines import hand_neuron_network, load_hand_neuron
from neurodrive.experiment.config import load_config, parse_config, resolved
from neurodrive.experiment.runner import train_rl_run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.hybrid.pretrain_finetune import hybrid_experience
from neurodrive.learn.rl.ppo import PPOLearner

REPO = Path(__file__).resolve().parents[2]
runner = CliRunner()
DRIVER = hand_neuron_network(load_hand_neuron())  # a 7 -> 2 network that drives without training
FASTER = Network(DRIVER.spec, DRIVER.weights, [b * 1.01 for b in DRIVER.biases])
STEPS = 1000  # car-steps per generation of the hand-written GA run


def card(done: float, steps: int) -> dict:
    """An exam card: the share of training starts finished, and that share as its progress."""
    return {
        "exam_version": 1,
        "training": {"completion_rate": done, "progress_frac_median": done},
        "heldout": {"completion_rate": 0.0, "progress_frac_median": 0.0, "crash_rate": 0.0},
        "tracks": [{"split": "train", "episodes": [{"steps": steps}]}],
    }


@pytest.fixture
def runs(tmp_path) -> Path:
    """A hand-written GA run of 4 generations: some starts finished in generation 2, all in
    generation 3 (DRIVER), all and with a better fitness in generation 4 (FASTER)."""
    folder = tmp_path / "runs"
    when = datetime(2026, 12, 1, 9, tzinfo=UTC)
    store = RunStore.create(folder, "ga", "first", {"method": "ga", "seed": 4}, when=when)
    (store.path / "exams").mkdir()
    beginner = init_network(DRIVER.spec, make_rng(8))
    generations = ((1, beginner, 0.0), (2, beginner, 0.4), (3, DRIVER, 1.0), (4, FASTER, 1.0))
    for unit, network, done in generations:
        store.save_checkpoint(unit, network)
        text = json.dumps(card(done, 100 - unit))
        (store.path / "exams" / f"unit_{unit}.json").write_text(text, "utf-8")
        line = {"unit": unit, "env_steps_total": STEPS * unit, "wall_clock_s": 1.0}
        store.append_metrics({**line, "best_fitness": done + 0.01 * unit})
    store.finish("completed")
    return folder


def small(units: int = 2, **pretrained):
    data = {
        "method": "ppo",
        "tag": "refined",
        "seed": 3,
        "budget": {"units": units},
        "exams": False,
        "pretrained": {"run": "ga-first", **pretrained},
        "network": {"layer_sizes": [7, 2]},
        "environment": {"cars": 2, "target_laps": 1},
        "ppo": {"epochs": 2, "minibatches": 4},
    }
    return parse_config(data)


def metrics_of(store: RunStore) -> list[dict]:
    return [{k: v for k, v in m.items() if k != "wall_clock_s"} for m in store.read_metrics()]


def test_the_shipped_config_is_ppo_with_an_evolved_start():
    evolved = resolved(load_config(REPO / "configs" / "ppo_evolved.yaml"))
    plain = resolved(load_config(REPO / "configs" / "ppo.yaml"))
    assert evolved["pretrained"] == {"run": "ga-default", "unit": None, "sha256": None}
    assert {k for k in plain if plain[k] != evolved[k]} == {"pretrained", "seed", "tag"}
    ga = resolved(load_config(REPO / "configs" / "ga.yaml"))
    assert (ga["method"], ga["tag"]) == ("ga", "default")  # the run the start names
    assert ga["seed"] != evolved["seed"] and ga["network"] == evolved["network"]


def test_evolution_hands_over_early_and_its_cost_is_recorded(runs):
    """The first generation that finishes every start, not the last and fastest one."""
    store = train_rl_run(small(), runs).store
    assert store.load_checkpoint(0).equals(DRIVER)
    assert store.load_checkpoint(1).equals(DRIVER)  # update 1's drives were driven by it
    assert not store.load_checkpoint(2).equals(DRIVER)
    source = store.read_meta()["pretrained"]
    assert (source["method"], source["unit"], source["chosen_by"]) == ("ga", 3, "training")
    assert source["cost"] == {"env_steps": 3 * STEPS, "demo_frames": 0, "teacher_queries": 0}
    assert source["selection_steps"] == 99 + 98 + 97 + 96  # the exams the choice had to read
    own = store.read_metrics()[-1]["env_steps_total"]
    driven = sum(sum(line["lengths"]) for line in store.read_extra_lines("episodes"))
    assert own == driven  # the run's own budget holds only its own driving
    assert hybrid_experience(source["cost"], own) == 3 * STEPS + own


def test_a_late_hand_over_is_named_by_its_generation(runs):
    store = train_rl_run(small(unit=4), runs).store
    assert store.load_checkpoint(0).equals(FASTER)
    source = store.read_meta()["pretrained"]
    assert (source["chosen_by"], source["cost"]["env_steps"]) == ("unit", 4 * STEPS)


@pytest.mark.slow
def test_a_killed_run_continues_exactly(runs, tmp_path, monkeypatch):
    shutil.copytree(runs, tmp_path / "b")
    reference = train_rl_run(small(units=4), runs).store
    original = PPOLearner.train_unit

    def dies_in_update_3(self):
        if self.units == 2:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(PPOLearner, "train_unit", dies_in_update_3)
    with pytest.raises(RuntimeError):
        train_rl_run(small(units=4), tmp_path / "b")
    monkeypatch.undo()
    (folder,) = (tmp_path / "b").glob("*-ppo-refined")
    answer = runner.invoke(app, ["resume", "--run", str(folder)])
    assert answer.exit_code == 0, answer.output
    store = RunStore.open(folder)
    assert metrics_of(store) == metrics_of(reference) and len(metrics_of(store)) == 4
    assert store.load_checkpoint(4).equals(reference.load_checkpoint(4))
