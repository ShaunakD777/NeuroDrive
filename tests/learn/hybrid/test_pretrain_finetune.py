"""Tests for learn/hybrid/pretrain_finetune.py (tasks 11.2 and 11.3, ADR-089, ADR-090): how one
trained network becomes a first generation or the start of a policy, and what both stages cost
together."""

import math
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.forward import predict
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import child_rng, make_rng
from neurodrive.env.track import Track
from neurodrive.learn.evolution.ga import BreedingSettings, Founders, GALearner, GASettings
from neurodrive.learn.hybrid import pretrain_finetune
from neurodrive.learn.hybrid.pretrain_finetune import hybrid_experience, pretrained_founders
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy
from neurodrive.learn.rl.ppo import PPOLearner, PPOSettings, ppo_gradient
from neurodrive.learn.rl.rollout import TrackEnv

TRAIN = Track.from_json(Path(__file__).resolve().parents[3] / "tracks" / "train_loop_01.json")


class FixedRng:
    """Stands in for a generator: hands out the given uniform and normal tables."""

    def __init__(self, uniform=None, normal=None) -> None:
        self.uniform, self.normal = uniform, normal

    def random(self, shape):
        return self.uniform

    def standard_normal(self, shape):
        return np.broadcast_to(self.normal, shape)


# ── the GA's first generation ───────────────────────────────────────────────────────────────


def test_the_briefs_three_rows(monkeypatch):
    """theta = (0.4, -0.2, ...): row 1 moves only gene 0 by +0.05, row 2 only gene 1 by -0.03."""
    settings = GASettings(population=3)  # p 0.02, sigma 0.05
    theta = np.zeros(settings.spec.n_parameters)
    theta[:2] = 0.4, -0.2
    v, z = np.ones((2, len(theta))), np.zeros((2, len(theta)))
    v[0, 0], z[0, 0] = 0.01, 1.0  # 0.05 x 1.0
    v[1, 1], z[1, 1] = 0.01, -0.6  # 0.05 x -0.6
    z[0, 5] = 3.0  # drawn, but v = 1 is not below p: not used
    monkeypatch.setattr(pretrain_finetune, "child_rng", lambda rng, name: FixedRng(v, z))
    network = Network.unflatten(settings.spec, theta)
    founders = pretrained_founders(network, settings, make_rng(0))
    np.testing.assert_allclose(
        founders.genomes[:, :2], [[0.4, -0.2], [0.45, -0.2], [0.4, -0.23]], atol=1e-15
    )
    assert np.all(founders.genomes[:, 2:] == 0.0)
    assert founders.lineage == [
        {"origin": "pretrained", "mutated": []},
        {"origin": "pretrained", "mutated": [0]},
        {"origin": "pretrained", "mutated": [1]},
    ]


def test_the_copies_use_the_gas_own_mutation_and_their_own_generator():
    settings = GASettings(breeding=BreedingSettings(mutation_rate=0.3, mutation_strength=0.2))
    network = init_network(settings.spec, make_rng(5))
    theta = network.flatten()
    founders = pretrained_founders(network, settings, make_rng(1))
    assert founders.genomes.shape == (50, 434)
    assert np.array_equal(founders.genomes[0], theta)  # bit for bit
    moved = founders.genomes[1:] != theta
    assert 0.28 < moved.mean() < 0.32
    assert 0.19 < (founders.genomes[1:] - theta)[moved].std() < 0.21
    for row, record in zip(moved, founders.lineage[1:], strict=True):
        assert record["mutated"] == np.flatnonzero(row).tolist()
    again = pretrained_founders(network, settings, make_rng(1))
    assert np.array_equal(again.genomes, founders.genomes)
    other = pretrained_founders(network, settings, make_rng(2))
    assert not np.array_equal(other.genomes, founders.genomes)
    # the nudges come from the generator's child "pretrained", not from "init" or "mutation"
    v = child_rng(make_rng(1), "pretrained").random((49, 434))
    assert np.array_equal(moved, v < 0.3)


def test_a_network_of_another_shape_is_refused():
    other = init_network(NetworkSpec(layer_sizes=(7, 2)), make_rng(0))
    with pytest.raises(ValueError, match="the GA needs"):
        pretrained_founders(other, GASettings(), make_rng(0))


def test_the_learner_starts_from_the_founders():
    settings = GASettings(population=4)
    network = init_network(settings.spec, make_rng(5))
    founders = pretrained_founders(network, settings, make_rng(1))
    learner = GALearner(settings, TRAIN, make_rng(1), founders)
    assert learner.genomes is founders.genomes
    assert learner.current_networks()[0].equals(network)  # checkpoint 0 is the pretrained network
    assert learner.lineage == founders.lineage
    plain = GALearner(settings, TRAIN, make_rng(1))
    # breeding draws the same numbers with or without a pretrained start
    assert learner.generators.state() == plain.generators.state()
    with pytest.raises(ValueError, match="first generation must have shape"):
        GALearner(settings, TRAIN, make_rng(1), Founders(founders.genomes[:3], founders.lineage))
    with pytest.raises(ValueError, match="first generation must have shape"):
        GALearner(settings, TRAIN, make_rng(1), Founders(founders.genomes, founders.lineage[:3]))


# ── PPO's start ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("std", "steer"), [(0.5, 0.95), (0.1, 0.35)])
def test_the_briefs_noisy_action(std, steer):
    """mu = 0.2 and eps = 1.5 steer 0.95 with s = 0.5 and 0.35 with s = 0.1."""
    spec = NetworkSpec(layer_sizes=(7, 2))
    network = Network(spec, [np.zeros((2, 7))], [np.full(2, math.atanh(0.2))])
    sample = GaussianPolicy(network, math.log(std)).sample(
        np.zeros((1, 7)), FixedRng(normal=np.array([1.5]))
    )
    np.testing.assert_allclose(sample.actions, [[steer, steer]], atol=1e-12)


@pytest.mark.parametrize(("advantage", "gradient", "after"), [(2.0, 2.0, 0.22), (-2.0, -2.0, 0.18)])
def test_the_gradient_moves_the_answer_towards_what_worked(advantage, gradient, after):
    """Task 11.3's worked example: mu = 0.2, s = 0.5, a = 0.45 and A = 2 give the gradient
    A (a - mu) / s**2 = 2, and a plain step of 0.01 moves the answer to 0.22 (A = -2: 0.18)."""
    spec = NetworkSpec(layer_sizes=(7, 2), output_activation="linear")  # its answer is its bias
    network = Network(spec, [np.zeros((2, 7))], [np.full(2, 0.2)])
    policy = GaussianPolicy(network, math.log(0.5))
    obs, act = np.zeros((1, 7)), np.full((1, 2), 0.45)
    found = ppo_gradient(policy, obs, act, policy.log_prob(obs, act), [advantage], clip=0.2)
    np.testing.assert_allclose(found.gradients.network.biases[0], [gradient] * 2, atol=1e-12)
    parameters = policy.parameters()
    steps = [p + 0.01 * g for p, g in zip(parameters, found.gradients.as_list(), strict=True)]
    nudged = policy.with_parameters(steps).network
    np.testing.assert_allclose(predict(nudged, obs), [[after, after]], atol=1e-12)


def test_ppo_starts_from_the_network_and_changes_nothing_else():
    network = init_network(NetworkSpec(), make_rng(5))

    def build(start):
        return PPOLearner(PPOSettings(), TrackEnv(TRAIN, 2), make_rng(1), start)

    tuned, plain = build(network), build(None)
    assert tuned.policy.network.equals(network) and tuned.current_networks()[0].equals(network)
    assert not plain.policy.network.equals(network)
    assert tuned.policy.std.tolist() == plain.policy.std.tolist() == [0.5, 0.5]
    assert tuned.critic.equals(plain.critic)
    assert tuned.state().info == plain.state().info  # every generator and counter
    with pytest.raises(ValueError, match="the policy needs"):
        build(init_network(NetworkSpec(layer_sizes=(7, 2)), make_rng(0)))


# ── the price of both stages ────────────────────────────────────────────────────────────────


def test_both_stages_are_added_up():
    cloned = {"env_steps": 0, "demo_frames": 39_338, "teacher_queries": 0}
    assert hybrid_experience(cloned, 10_000_000) == 10_039_338
    evolved = {"env_steps": 4_254_394, "demo_frames": 0, "teacher_queries": 0}
    assert hybrid_experience(evolved, 4_000_000) == 8_254_394  # task 11.3's Brief
    dagger = {"env_steps": 100, "demo_frames": 20, "teacher_queries": 100}
    assert hybrid_experience(dagger, 3, demo_frames=4) == 127  # queries label steps counted in E
