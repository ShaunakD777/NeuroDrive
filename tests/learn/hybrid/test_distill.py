"""Tests for learn/hybrid/distill.py (task 11.1): the labels are the teacher network's own
outputs, a network teacher has no loss floor, recording is deterministic and keeps the rules of
demonstration datasets, and the experience of teacher and student add up."""

from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.car import ACTION_VERSION
from neurodrive.env.sensors import OBSERVATION_VERSION
from neurodrive.env.track import Track
from neurodrive.experiment.baselines import hand_neuron_network, load_hand_neuron
from neurodrive.learn.hybrid.distill import record_network, total_experience
from neurodrive.learn.supervised.demos import DemoDataset, record_expert
from neurodrive.learn.supervised.imitation import ImitationLearner, ImitationSettings

TRACKS_DIR = Path(__file__).resolve().parents[3] / "tracks"
SOURCE = {
    "run": "r",
    "unit": 1,
    "cost": {"env_steps": 72_890, "demo_frames": 0, "teacher_queries": 0},
}


def load(name: str = "train_loop_01") -> Track:
    return Track.from_json(TRACKS_DIR / f"{name}.json")


def driver() -> Network:
    """A network that laps without any training: Study S1's hand-wired neuron as a 7 -> 2 net."""
    return hand_neuron_network(load_hand_neuron())


def record(network: Network, track: Track | None = None, **changes) -> DemoDataset:
    starts = {
        "start_fractions": (0.0, 0.5),
        "lateral_offsets": (0.0,),
        "random_starts": 2,
        "seed": 0,
    }
    return record_network(track or load(), network, SOURCE, **{**starts, **changes})


@pytest.fixture(scope="module")
def taught() -> DemoDataset:
    return record(driver())


# ── the worked example: a floor for the expert, none for a network ──────────────────────────


@pytest.mark.parametrize(
    ("throttles", "answer", "floor"), [((1.0, 0.6), 0.8, 0.04), ((0.8, 0.8), 0.8, 0.0)]
)
def test_worked_example_same_input_different_labels_leave_a_floor(throttles, answer, floor):
    """Two frames with one observation. Labels 1.0 and 0.6: the best output is their mean 0.8,
    throttle loss 0.04, L = (0 + 0.04) / 2 = 0.02. One label 0.8: both reach 0."""
    observation = np.tile([0.3, 0.5, 0.9, 0.5, 0.3, 0.4, 0.1], (2, 1))
    data = DemoDataset(
        meta={
            "track_split": "train",
            "observation_version": OBSERVATION_VERSION,
            "action_version": ACTION_VERSION,
        },
        observation=observation,
        label=np.array([[0.0, t] for t in throttles]),
        episode=np.zeros(2, dtype=np.int64),
        step=np.arange(2),
        **{name: np.zeros(2) for name in ("x", "y", "psi", "v")},
    )
    learner = ImitationLearner(ImitationSettings(val_fraction=0.0), data, make_rng(0))
    for _ in range(800):
        result = learner.train_unit()
    assert forward(learner.network, observation).output[0] == pytest.approx([0, answer], abs=1e-3)
    assert result.metrics["loss_throttle"] == pytest.approx(floor, abs=1e-5)
    assert result.metrics["loss"] == pytest.approx(floor / 2, abs=1e-5)


# ── the dataset ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_every_label_is_the_teachers_output_for_that_rows_observation(taught):
    assert np.array_equal(forward(driver(), taught.observation).output, taught.label)
    assert taught.meta["teacher"] == {"kind": "network", "params": SOURCE}
    assert [e["status"] for e in taught.meta["episodes"]] == ["finished"] * 4
    assert [e["start_kind"] for e in taught.meta["episodes"]] == ["exam"] * 2 + ["random"] * 2


@pytest.mark.slow
def test_the_teacher_starts_where_the_expert_starts_and_drives_its_own_way(taught):
    expert = record_expert(
        load(), start_fractions=(0.0, 0.5), lateral_offsets=(0.0,), random_starts=2, seed=0
    )
    poses = ("start_s0_m", "start_lateral_m", "start_heading_offset_rad", "start_speed_mps")
    for mine, theirs in zip(taught.meta["episodes"], expert.meta["episodes"], strict=True):
        assert [mine[p] for p in poses] == [theirs[p] for p in poses]
    assert taught.meta.keys() == expert.meta.keys()
    first = taught.step == 0
    assert np.array_equal(taught.observation[first], expert.observation[expert.step == 0])
    assert taught.n_frames != expert.n_frames


def test_recording_is_deterministic_and_a_poor_teacher_is_recorded_as_it_drives():
    beginner = init_network(NetworkSpec(), make_rng(3))
    a, b = record(beginner), record(beginner)
    assert a.identical_to(b)
    assert a.n_frames == sum(e["frames"] for e in a.meta["episodes"]) > 0
    assert "finished" not in {e["status"] for e in a.meta["episodes"]}
    other = record(beginner, seed=1)
    assert not a.identical_to(other)


def test_held_out_tracks_and_networks_that_cannot_drive_are_refused():
    with pytest.raises(ValueError, match="held-out track"):
        record(driver(), load("hairpins_01"))
    with pytest.raises(ValueError, match="7"):
        record(init_network(NetworkSpec(layer_sizes=(2, 4, 1)), make_rng(0)))


# ── what it costs ───────────────────────────────────────────────────────────────────────────


def test_total_experience_adds_the_teachers_training():
    zeros = {k: np.zeros(49_804) for k in ("episode", "step", "x", "y", "psi", "v")}
    data = DemoDataset(
        meta={"teacher": {"kind": "network", "params": SOURCE}},
        observation=np.zeros((49_804, 7)),
        label=np.zeros((49_804, 2)),
        **zeros,
    )
    assert total_experience(data) == 72_890 + 49_804 == 122_694  # the Brief's GA seed 10
    cost = {"env_steps": 100, "demo_frames": 20, "teacher_queries": 100}  # a DAgger run teaches
    data.meta["teacher"]["params"] = {**SOURCE, "cost": cost}
    assert total_experience(data) == 100 + 20 + 49_804  # queries label steps already counted
    data.meta["teacher"] = {"kind": "expert", "params": {}}
    assert total_experience(data) == 49_804
    # drives saved from the live view (L1.8): a trained network is charged, a hand-wired neuron not
    data.meta["teacher"] = {"kind": "live", "params": {"driver": "checkpoint", "cost": cost}}
    assert total_experience(data) == 100 + 20 + 49_804
    data.meta["teacher"] = {"kind": "live", "params": {"driver": "neuron", "settings": []}}
    assert total_experience(data) == 49_804
