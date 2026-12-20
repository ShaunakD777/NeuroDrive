"""Tests for the baseline runs (task 5.6, ADR-039): each baseline is a complete run folder with an
exam card, the card is the exam of the policy its config describes, and the three land where a
floor, a hand-tuned controller and a ceiling should."""

from contextlib import closing

import numpy as np
import pytest
import yaml

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.experts import EXPERTS, ExpertParams, RacingExpert
from neurodrive.env.policies import MLPPolicy, NeuronPolicy
from neurodrive.env.track import Track
from neurodrive.env.world import World
from neurodrive.experiment import db
from neurodrive.experiment.baselines import (
    ALL_BASELINES,
    BASELINES,
    HAND_NEURON_FILE,
    baseline_config,
    baseline_network,
    baseline_policy,
    hand_neuron_network,
    load_hand_neuron,
    load_two_neurons,
    make_baseline_run,
    make_baselines,
    two_neurons_network,
)
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, EXAM_V1, TRAINING_TRACK, exam_track
from neurodrive.experiment.stats import percentile

SEEDS = (0, 1)
COUNTED = ("track", "start_index", "status", "steps", "laps", "completed", "crashed")


def committed_neuron() -> NeuronPolicy:
    """The neuron straight from the committed YAML file, without the code under test."""
    raw = yaml.safe_load(HAND_NEURON_FILE.read_text(encoding="utf-8"))["neuron"]
    weights = (raw["w_left"], raw["w_right"])
    return NeuronPolicy(weights, raw["bias"], raw["activation"], raw["throttle"])


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Every baseline, made once: random networks for seeds 0 and 1, the neuron, the expert."""
    runs_dir = tmp_path_factory.mktemp("baselines")
    made = make_baselines(runs_dir, seeds=SEEDS)
    return runs_dir, {r.store.path.name: r for r in made}


def by_method(runs, method):
    return [r for r in runs[1].values() if r.store.read_meta()["method"] == method]


def training_track_part(policy_for):
    """The training track's part of an exam of ``policy_for``, taken afresh."""
    track = Track.from_json(DEFAULT_TRACKS_DIR / f"{TRAINING_TRACK}.json")
    part, _ = exam_track(track, policy_for, EXAM_V1)
    return part.to_dict()


# ── configs ─────────────────────────────────────────────────────────────────────────────────


def test_configs_describe_each_baseline_completely():
    neuron = baseline_config("hand_neuron")["neuron"]
    raw = yaml.safe_load(HAND_NEURON_FILE.read_text(encoding="utf-8"))["neuron"]
    assert neuron == {k: raw[k] for k in ("w_left", "w_right", "bias", "activation", "throttle")}
    assert neuron == {
        "w_left": -12.0,
        "w_right": 12.0,
        "bias": 0.0,
        "activation": "tanh",
        "throttle": 0.24,
    }
    assert baseline_config("scripted_expert")["expert"]["look_base"] == ExpertParams().look_base
    random = baseline_config("random_network", seed=3)
    assert random["seed"] == 3 and random["network"]["layer_sizes"] == [7, 16, 16, 2]
    assert random["network"]["init_scheme"] == "xavier"
    for bad in (("nope", None), ("hand_neuron", 3), ("random_network", None)):
        with pytest.raises(ValueError):
            baseline_config(*bad)


def test_the_neuron_in_the_worked_example_steers_away_from_the_near_wall():
    policy = baseline_policy(baseline_config("hand_neuron"))(None)
    obs = np.full((2, 7), 0.5)
    obs[0, 0], obs[0, 4] = 0.3, 0.5  # wall close on the left: z = -3.6 + 6.0 = 2.4
    steer, throttle = policy.act(obs)[0]
    assert steer == pytest.approx(np.tanh(2.4)) and steer == pytest.approx(0.984, abs=5e-4)
    assert throttle == 0.24  # tanh(atanh(0.24)) is exactly 0.24
    assert policy.act(obs)[1, 0] == 0.0  # centred: z = 0, straight on


def test_the_neuron_as_a_network_drives_like_the_neuron():
    network = hand_neuron_network(load_hand_neuron())
    assert network.spec.layer_sizes == (7, 2) and network.n_parameters == 16
    assert network.weights[0][0].tolist() == [-12.0, 0, 0, 0, 12.0, 0, 0]
    assert network.weights[0][1].tolist() == [0.0] * 7
    obs = np.random.default_rng(0).random((10_000, 7))
    as_network, as_neuron = MLPPolicy(network).act(obs), committed_neuron().act(obs)
    assert np.all(as_network[:, 1] == 0.24)  # the throttle is exact
    assert np.abs(as_network - as_neuron).max() < 1e-14  # the steering: the last bit at most
    with pytest.raises(ValueError, match="constant throttle"):
        hand_neuron_network({**load_hand_neuron(), "activation": "sigmoid", "throttle": -0.2})


def test_a_broken_neuron_file_is_refused(tmp_path):
    good = yaml.safe_load(HAND_NEURON_FILE.read_text(encoding="utf-8"))
    cases = {
        "missing": {**good, "neuron": {k: v for k, v in good["neuron"].items() if k != "throttle"}},
        "inputs": {**good, "inputs": ["far_left_ray", "middle_ray"]},
        "policy": {**good, "policy": "mlp"},
    }
    messages = {"missing": "missing throttle", "inputs": "inputs must be", "policy": "not a neuron"}
    for case, data in cases.items():
        path = tmp_path / f"{case}.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        with pytest.raises(ValueError, match=messages[case]):
            load_hand_neuron(path)


# ── the two-neuron braking driver (limitation L1.1, ADR-100) ────────────────────────────────

# The worked example of the L1.1 Brief: w_c = 4, w_v = -4, b = 0, steering as hand_neuron.yaml.
EXAMPLE = {
    "name": "two_neurons",
    "policy": "two_neurons",
    "inputs": ["far_left_ray", "far_right_ray"],
    "neuron": {"w_left": -12.0, "w_right": 12.0, "bias": 0.0, "activation": "tanh"},
    "throttle_inputs": ["centre_ray", "speed"],
    "throttle_neuron": {"w_centre": 4.0, "w_speed": -4.0, "bias": 0.0},
}


def example_file(tmp_path, data=EXAMPLE, name="two_neurons.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_the_other_baselines_are_made_only_when_named():
    assert BASELINES == ("random_network", "hand_neuron", "scripted_expert")  # as old studies make
    assert ALL_BASELINES == (*BASELINES, "two_neurons", "racing_expert", "racing_expert_full")


def test_a_racing_experts_config_rebuilds_it():
    """Limitation L5.3 (ADR-112): its settings, the line's room included, are the whole policy."""
    for name in ("racing_expert", "racing_expert_full"):
        config = yaml.safe_load(yaml.safe_dump(baseline_config(name)))
        world = World(Track.from_json(DEFAULT_TRACKS_DIR / f"{TRAINING_TRACK}.json"))
        policy = baseline_policy(config)(world)
        assert isinstance(policy, RacingExpert) and policy.params == EXPERTS[name]
        with pytest.raises(ValueError):
            baseline_config(name, seed=1)
    assert "max_offset" not in baseline_config("scripted_expert")["expert"]  # as stored before


def test_the_throttle_neuron_in_the_worked_example_accelerates_on_a_clear_road_and_brakes(
    tmp_path,
):
    config = baseline_config("two_neurons", two_neurons_file=example_file(tmp_path))
    assert config["throttle_neuron"] == {"w_centre": 4.0, "w_speed": -4.0, "bias": 0.0}
    assert config["source"] == "configs/baselines/two_neurons.yaml"
    policy = baseline_policy(config)(None)
    obs = np.full((2, 7), 0.5)
    obs[:, 5] = 19.0 / 30.0  # 19 m/s
    obs[0, 2], obs[1, 2] = 1.0, 0.4  # clear road; a wall 20 m ahead
    actions = policy.act(obs)
    # clear road: z = 4 - 2.533 = 1.467; wall: z = 1.6 - 2.533 = -0.933
    assert actions[0, 1] == pytest.approx(np.tanh(4.0 - 4.0 * 19 / 30))
    assert actions[0, 1] == pytest.approx(0.90, abs=5e-3)
    assert actions[1, 1] == pytest.approx(-0.73, abs=5e-3)
    assert np.all(actions[:, 0] == 0.0)  # centred between the side walls: straight on
    # one physics step (1/30 s) of that brake: (-0.73 * 16 - 0.1 * 19) / 30 = -0.45 m/s
    assert (actions[1, 1] * 16.0 - 0.1 * 19.0) / 30.0 == pytest.approx(-0.45, abs=5e-3)


def test_the_two_neurons_are_the_two_rows_of_a_7_to_2_network():
    neuron = {"w_left": -12.0, "w_right": 12.0, "bias": 0.0, "activation": "tanh"}
    network = two_neurons_network(neuron, {"w_centre": 4.0, "w_speed": -4.0, "bias": 0.5})
    assert network.spec.layer_sizes == (7, 2) and network.spec.output_activation == "tanh"
    assert network.weights[0][0].tolist() == [-12.0, 0, 0, 0, 12.0, 0, 0]
    assert network.weights[0][1].tolist() == [0, 0, 4.0, 0, 0, -4.0, 0]  # centre ray, speed
    assert network.biases[0].tolist() == [0.0, 0.5]


def test_with_a_zero_throttle_neuron_it_is_the_old_hand_wired_neuron():
    old = hand_neuron_network(load_hand_neuron())
    constant = {"w_centre": 0.0, "w_speed": 0.0, "bias": float(np.arctanh(0.24))}
    new = two_neurons_network({**load_hand_neuron(), "activation": "tanh"}, constant)
    for w_old, w_new in zip(old.weights + old.biases, new.weights + new.biases, strict=True):
        assert np.array_equal(w_old, w_new)  # the same network, number for number
    obs = np.random.default_rng(1).random((1_000, 7))
    assert np.array_equal(MLPPolicy(old).act(obs), MLPPolicy(new).act(obs))


def test_a_broken_two_neurons_file_is_refused(tmp_path):
    throttle = EXAMPLE["throttle_neuron"]
    cases = {
        "policy": ({**EXAMPLE, "policy": "neuron"}, "not a two-neuron baseline"),
        "inputs": ({**EXAMPLE, "throttle_inputs": ["centre_ray"]}, "throttle_inputs must be"),
        "missing": (
            {**EXAMPLE, "throttle_neuron": {k: v for k, v in throttle.items() if k != "w_speed"}},
            "throttle_neuron is missing w_speed",
        ),
        "text": (
            {**EXAMPLE, "throttle_neuron": {**throttle, "bias": "high"}},
            "throttle_neuron.bias must be a finite number",
        ),
        "sigmoid": (
            {**EXAMPLE, "neuron": {**EXAMPLE["neuron"], "activation": "sigmoid"}},
            "activation must be tanh",
        ),
    }
    for case, (data, message) in cases.items():
        with pytest.raises(ValueError, match=message):
            load_two_neurons(example_file(tmp_path, data, f"{case}.yaml"))


@pytest.mark.slow
def test_a_two_neurons_baseline_is_a_complete_run_folder_examined_from_its_checkpoint(tmp_path):
    made = make_baseline_run(
        "two_neurons", tmp_path / "runs", study="S1c", two_neurons_file=example_file(tmp_path)
    )
    meta = made.store.read_meta()
    assert meta["method"] == "two_neurons" and meta["tag"] == "baseline"
    assert meta["study"] == "S1c" and meta["budget"]["units"] == 0
    assert made.store.exam_units() == [0]
    assert made.card.policy == {"kind": "checkpoint", "run": made.store.path.name, "unit": 0}
    config = made.store.read_config()
    saved = made.store.load_checkpoint(0)
    rebuilt = baseline_network(config)
    for a, b in zip(saved.weights + saved.biases, rebuilt.weights + rebuilt.biases, strict=True):
        assert np.array_equal(a, b)
    assert made.card.to_dict()["tracks"][0]["track"] == TRAINING_TRACK
    with closing(db.connect(tmp_path / "runs" / db.DB_NAME)) as conn:
        assert db.check(tmp_path / "runs") == []
        assert conn.execute("SELECT method FROM runs").fetchall() == [("two_neurons",)]


# ── the baseline runs ───────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_every_baseline_is_a_complete_run_folder_with_an_exam_card(runs):
    runs_dir, made = runs
    assert sorted(r.store.read_meta()["method"] for r in made.values()) == [
        "hand_neuron",
        "random_network",
        "random_network",
        "scripted_expert",
    ]
    for run in made.values():
        meta = run.store.read_meta()
        assert meta["run_version"] == 1 and meta["status"] == "completed"
        assert meta["stop_reason"] == "units" and meta["exams"] is True
        assert meta["budget"] == {"units": 0, "env_steps": None, "wall_clock_s": None}
        assert meta["exam_wall_clock_s"] > 0
        assert run.store.read_metrics() == []  # nothing was trained
        assert run.store.exam_units() == [0]
        assert run.store.load_exam(0).to_dict() == run.card.to_dict()
        assert run.store.read_config() == baseline_config(
            meta["method"], run.store.read_config().get("seed")
        )
    for run in by_method(runs, "random_network"):
        assert run.store.checkpoint_units() == [0]
        assert run.card.policy == {"kind": "checkpoint", "run": run.store.path.name, "unit": 0}
    (neuron,) = by_method(runs, "hand_neuron")
    assert neuron.store.checkpoint_units() == [0]  # the neuron as a 7 -> 2 network
    assert neuron.store.load_checkpoint(0).equals(hand_neuron_network(load_hand_neuron()))
    assert neuron.card.policy == {"kind": "checkpoint", "run": neuron.store.path.name, "unit": 0}
    (expert,) = by_method(runs, "scripted_expert")
    assert expert.store.checkpoint_units() == []  # not a network: no checkpoint (ADR-039)
    assert expert.card.policy == {
        "kind": "baseline",
        "name": "scripted_expert",
        "run": expert.store.path.name,
    }
    sweeps = {r.store.read_meta().get("sweep") for r in made.values()}
    assert len(sweeps) == 2 and None in sweeps  # one sweep for the random seeds, none otherwise
    assert db.check(runs_dir) == []


@pytest.mark.slow
def test_each_card_is_the_exam_of_the_policy_its_config_describes(runs):
    for run in runs[1].values():
        rebuilt = baseline_policy(run.store.read_config())
        assert training_track_part(rebuilt) == run.card.tracks[0].to_dict()


@pytest.mark.slow
def test_the_random_network_is_the_one_a_learner_with_that_seed_starts_from(runs):
    for run in by_method(runs, "random_network"):
        seed = run.store.read_config()["seed"]
        assert run.store.load_checkpoint(0).equals(init_network(NetworkSpec(), make_rng(seed)))


@pytest.mark.slow
def test_the_neuron_card_is_the_committed_yaml_neuron(runs):
    """The checkpoint is examined; the YAML neuron gives the same drives: every outcome equal,
    every number equal to 1e-9 (the network's sums differ from the neuron's in the last bit)."""
    (run,) = by_method(runs, "hand_neuron")
    direct = training_track_part(lambda world: committed_neuron())
    card = run.card.tracks[0].to_dict()
    for ours, theirs in zip(card["episodes"], direct["episodes"], strict=True):
        assert {k: ours[k] for k in COUNTED if k in ours} == {
            k: theirs[k] for k in COUNTED if k in theirs
        }
        for key in ("progress_m", "time_s", "mean_speed", "best_lap_s", "end_s_m"):
            assert ours[key] == pytest.approx(theirs[key], rel=1e-9, abs=1e-9)


@pytest.mark.slow
def test_floor_hand_tuned_and_ceiling(runs):
    (neuron,) = by_method(runs, "hand_neuron")
    (expert,) = by_method(runs, "scripted_expert")
    # the expert: every start of every track, no crash (task 5.4's card)
    assert expert.card.training["completion_rate"] == expert.card.heldout["completion_rate"] == 1.0
    assert expert.card.heldout["crash_rate"] == 0.0
    # the neuron (Study S1): the loop and its mirror, nothing else
    assert neuron.card.training["completion_rate"] == 1.0
    assert neuron.card.heldout["completion_rate"] == 0.25
    rates = {t.track: t.aggregate["completion_rate"] for t in neuron.card.tracks}
    assert rates == {
        "train_loop_01": 1.0,
        "hairpins_01": 0.0,
        "monza_ccw": 0.0,
        "sweeper_01": 0.0,
        "train_loop_01_mirror": 1.0,
    }
    # random networks: never a lap, and below the neuron's progress everywhere
    for run in by_method(runs, "random_network"):
        assert run.card.training["completion_rate"] == run.card.heldout["completion_rate"] == 0.0
        neuron_progress = neuron.card.heldout["progress_frac_median"]
        assert run.card.heldout["progress_frac_median"] < neuron_progress


@pytest.mark.slow
def test_the_random_sweep_median_from_sql_equals_the_cards(runs):
    runs_dir, _ = runs
    randoms = by_method(runs, "random_network")
    (sweep,) = {r.store.read_meta()["sweep"] for r in randoms}
    values = [r.card.heldout["progress_frac_median"] for r in randoms]
    with closing(db.connect(runs_dir / db.DB_NAME)) as conn:
        assert db.median_final_heldout_progress(conn, sweep) == percentile(values, 50)
