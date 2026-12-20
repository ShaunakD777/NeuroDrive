"""Training blind to an input (limitation L2.1, ADR-111): every learner that accepts
``blind_inputs`` (imitation, DAgger, the GA, REINFORCE, the actor-critic, PPO) keeps the blind
input's first-layer weights at exactly 0, so the trained network's output never depends on it;
a blind learner starts from its seeing twin's network with those weights zeroed; and the GA's
generators stay where its twin's are."""

from dataclasses import replace

import numpy as np
import pytest

from neurodrive.core.nn.blind import blind_genes, blind_rows, blinded
from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.car import ACTION_VERSION
from neurodrive.env.sensors import OBSERVATION_VERSION
from neurodrive.env.track import Track
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.learn.evolution.ga import (
    BreedingSettings,
    GAGenerators,
    GALearner,
    GASettings,
    next_generation,
)
from neurodrive.learn.rl.actor_critic import ActorCriticLearner, ActorCriticSettings
from neurodrive.learn.rl.ppo import PPOLearner, PPOSettings
from neurodrive.learn.rl.reinforce import ReinforceLearner, ReinforceSettings
from neurodrive.learn.rl.rollout import TrackEnv
from neurodrive.learn.supervised.dagger import DaggerLearner, DaggerSettings
from neurodrive.learn.supervised.demos import DemoDataset, record_expert
from neurodrive.learn.supervised.imitation import ImitationLearner, ImitationSettings

HEADING = 6  # o7, the heading error, counted from 0
BLIND = (HEADING,)
SPEC = NetworkSpec()
TRACK = Track.from_json(DEFAULT_TRACKS_DIR / "train_loop_01.json")


def heading_blind(net: Network) -> bool:
    """Whether every weight from the heading error into layer 0 is exactly 0."""
    return bool(np.all(net.weights[0][:, HEADING] == 0.0))


def ignores_heading(net: Network) -> bool:
    """Whether the output is the same, bit for bit, whatever the heading error is."""
    x = make_rng(50).uniform(-1, 1, size=(300, 7))
    y = x.copy()
    y[:, HEADING] = make_rng(51).uniform(-1, 1, size=300)
    return bool(np.array_equal(forward(net, x).output, forward(net, y).output))


def heading_dataset(episodes: int = 10, frames: int = 20) -> DemoDataset:
    """Random observations whose labels depend on the heading error, so cloning them pushes the
    heading error's weights hard unless they are held at 0."""
    rng = make_rng(0)
    n = episodes * frames
    obs = rng.uniform(-1.0, 1.0, size=(n, 7))
    label = np.stack([np.tanh(2.0 * obs[:, HEADING]), 0.5 - 0.3 * obs[:, 2]], axis=1)
    zeros = np.zeros(n)
    meta = {
        "dataset_version": 1,
        "track": "train_loop_01",
        "track_split": "train",
        "observation_version": OBSERVATION_VERSION,
        "action_version": ACTION_VERSION,
        "demo_frames": n,
    }
    episode, step = np.repeat(np.arange(episodes), frames), np.tile(np.arange(frames), episodes)
    return DemoDataset(meta, obs, label, episode, step, zeros, zeros, zeros, zeros)


# ── imitation and DAgger ────────────────────────────────────────────────────────────────────

IMITATION = ImitationSettings(batch_size=32, val_fraction=0.0)


def test_imitation_keeps_the_blind_weights_at_zero_and_its_optimizer_too():
    settings = replace(IMITATION, blind_inputs=BLIND)
    learner = ImitationLearner(settings, heading_dataset(), make_rng(3))
    start = learner.network
    for _ in range(4):
        assert not learner.train_unit().diverged
    net = learner.network
    assert heading_blind(net) and ignores_heading(net)
    assert not np.array_equal(net.weights[0][:, :HEADING], start.weights[0][:, :HEADING])
    for moments in (learner.optimizer.first_moments, learner.optimizer.second_moments):
        assert np.all(moments[0][:, HEADING] == 0.0)
    # its seeing twin learns to use the heading error, which the labels depend on
    twin = ImitationLearner(IMITATION, heading_dataset(), make_rng(3))
    for _ in range(4):
        twin.train_unit()
    assert not heading_blind(twin.network) and not ignores_heading(twin.network)


def test_a_blind_learner_starts_from_its_twins_network_without_the_blind_weights():
    blind = ImitationLearner(replace(IMITATION, blind_inputs=BLIND), heading_dataset(), make_rng(9))
    twin = ImitationLearner(IMITATION, heading_dataset(), make_rng(9))
    assert np.array_equal(blind.network.flatten(), blinded(twin.network, BLIND).flatten())
    ga, ga_twin = GALearner(SMALL_BLIND, TRACK, make_rng(9)), GALearner(SMALL, TRACK, make_rng(9))
    assert np.array_equal(ga.genomes, blind_rows(ga_twin.genomes, SPEC, BLIND))
    rl = PPOLearner(replace(PPO, blind_inputs=BLIND), TrackEnv(TRACK, 2), make_rng(9))
    rl_twin = PPOLearner(PPO, TrackEnv(TRACK, 2), make_rng(9))
    want = blinded(rl_twin.policy.network, BLIND).flatten()
    assert np.array_equal(rl.policy.network.flatten(), want)
    assert np.array_equal(rl.critic.flatten(), rl_twin.critic.flatten())  # the critic sees all


def test_dagger_keeps_the_blind_weights_at_zero():
    demo = record_expert(
        TRACK, start_fractions=(0.0, 0.5), lateral_offsets=(0.0,), random_starts=1, seed=0
    )
    demo.meta["dataset_id"] = "20261219-120000-expert-blind"
    settings = DaggerSettings(
        imitation=ImitationSettings(batch_size=512, blind_inputs=BLIND),
        epochs_per_round=1,
        random_starts=2,
    )
    learner = DaggerLearner(settings, demo, TRACK, make_rng(1))
    for _ in range(2):
        assert not learner.train_unit().diverged
    assert heading_blind(learner.network) and ignores_heading(learner.network)


# ── the GA ──────────────────────────────────────────────────────────────────────────────────

SMALL = GASettings(
    population=6,
    start_fractions=(0.0, 0.5),
    lateral_offsets=(0.0,),
    target_laps=1,
    breeding=BreedingSettings(elite=1, mutation_rate=0.3, mutation_strength=0.2),
)
SMALL_BLIND = replace(SMALL, blind_inputs=BLIND)


def test_the_ga_never_moves_a_blind_gene():
    learner = GALearner(SMALL_BLIND, TRACK, make_rng(2))
    mask = blind_genes(SPEC, BLIND)
    for _ in range(3):
        result = learner.train_unit()
        assert np.all(result.arrays["generations"]["genomes"][:, mask] == 0.0)
        assert np.all(learner.genomes[:, mask] == 0.0)
    assert heading_blind(learner.current_networks()[0])
    assert ignores_heading(learner.current_networks()[0])


def test_frozen_genes_keep_their_value_are_not_listed_and_the_generators_stay_in_step():
    """With p = 0.3 about 5 of the 16 blind genes of each child would move. Frozen, none moves,
    none is listed as mutated, every other gene is the unfrozen run's, and every generator ends
    where the unfrozen run's ends."""
    mask = blind_genes(SPEC, BLIND)
    genomes = blind_rows(make_rng(7).normal(size=(6, SPEC.n_parameters)), SPEC, BLIND)
    fitness = np.arange(6.0)
    gens_a, gens_b = GAGenerators.from_master(make_rng(8)), GAGenerators.from_master(make_rng(8))
    free = next_generation(genomes, fitness, SMALL.breeding, gens_a)
    held = next_generation(genomes, fitness, SMALL.breeding, gens_b, frozen=mask)
    assert free.mutation.mutated[:, mask].any()  # without the mask they would move
    assert not held.mutation.mutated[:, mask].any()
    assert np.all(held.genomes[:, mask] == 0.0)
    assert np.array_equal(held.genomes[:, ~mask], free.genomes[:, ~mask])
    assert np.array_equal(held.mutation.mutated[:, ~mask], free.mutation.mutated[:, ~mask])
    assert gens_a.state() == gens_b.state()


# ── REINFORCE, the actor-critic and PPO ─────────────────────────────────────────────────────

PPO = replace(PPOSettings(), epochs=2, minibatches=4)


@pytest.mark.parametrize(
    "make",
    [
        lambda: ReinforceLearner(
            ReinforceSettings(blind_inputs=BLIND), TrackEnv(TRACK, 4), make_rng(5)
        ),
        lambda: ActorCriticLearner(
            ActorCriticSettings(blind_inputs=BLIND, critic_steps=2), TrackEnv(TRACK, 4), make_rng(5)
        ),
        lambda: PPOLearner(replace(PPO, blind_inputs=BLIND), TrackEnv(TRACK, 4), make_rng(5)),
    ],
    ids=["reinforce", "actor_critic", "ppo"],
)
def test_reinforcement_learners_keep_the_blind_weights_at_zero(make):
    learner = make()
    start = learner.policy.network
    for _ in range(3):
        assert not learner.train_unit().diverged
    net = learner.policy.network
    assert heading_blind(net) and ignores_heading(net)
    assert not np.array_equal(net.weights[0], start.weights[0])  # the rest did learn
    assert np.all(learner.optimizer.first_moments[0][:, HEADING] == 0.0)
    assert heading_blind(learner.current_networks()[0])
