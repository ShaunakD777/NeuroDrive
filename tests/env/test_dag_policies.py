"""Tests for the DAG driving policies of env/policies.py (task 9B.4a, ADR-080): DagPolicy,
DagPopulationPolicy and network_policy."""

import numpy as np
import pytest
from tests.core.nn.test_dag import random_dag

from neurodrive.core.nn.dag import DagNetwork, DagPopulation, dag_forward
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.policies import (
    DagPolicy,
    DagPopulationPolicy,
    MLPPolicy,
    network_policy,
)
from neurodrive.learn.evolution.neat.genome import minimal_genome
from neurodrive.learn.evolution.neat.innovation import InnovationTracker
from neurodrive.learn.evolution.neat.phenotype import genome_to_network
from neurodrive.learn.evolution.neat.variation import split_node


def start_pair(seed: int = 0) -> tuple[DagNetwork, Network]:
    """The 7 x 2 starting genome's DAG network and the equal [7, 2] layered network."""
    tracker = InnovationTracker(7, 2)
    genome = minimal_genome(tracker, make_rng(seed))
    dag = genome_to_network(genome)
    w = np.zeros((2, 7))
    for c in genome.connections:
        w[c.target - 7, c.source] = c.weight
    layered = Network(NetworkSpec(layer_sizes=(7, 2)), [w], [np.zeros(2)])
    return dag, layered


def observations(n: int, seed: int = 1) -> np.ndarray:
    return make_rng(seed).uniform(0.0, 1.0, size=(n, 7))


def test_dag_policy_equals_dag_forward_row_by_row():
    net = random_dag(make_rng(3), n_in=7, n_out=2)
    obs = observations(6)
    policy = DagPolicy(net)
    actions = policy.act(obs)
    assert actions.shape == (6, 2)
    for i in range(6):
        assert np.array_equal(actions[i], dag_forward(net, obs[i]).output)
        assert np.array_equal(policy.trace_for(i).values, dag_forward(net, obs[i]).values)
        assert np.array_equal(policy.trace_of(obs, i).values, dag_forward(net, obs[i]).values)
    assert policy.network_of(4) is net


def test_the_minimal_start_drives_like_the_equal_layered_network():
    dag, layered = start_pair()
    obs = observations(10)
    assert np.allclose(DagPolicy(dag).act(obs), MLPPolicy(layered).act(obs), atol=1e-12, rtol=0)


def test_population_policy_row_i_is_network_i_alone():
    rng = make_rng(5)
    tracker = InnovationTracker(7, 2)
    genomes = [minimal_genome(tracker, rng) for _ in range(3)]
    grown, _ = split_node(genomes[1], genomes[1].connections[0].innovation, tracker)
    nets = [genome_to_network(g) for g in (genomes[0], grown, genomes[2])]
    obs = observations(3, seed=9)
    policy = DagPopulationPolicy(DagPopulation(nets))
    actions = policy.act(obs)
    for i, net in enumerate(nets):
        assert np.array_equal(actions[i], dag_forward(net, obs[i]).output)
        assert policy.network_of(i) is net
        assert np.array_equal(policy.trace_of(obs, i).values, dag_forward(net, obs[i]).values)
    with pytest.raises(ValueError, match="3 networks but got 2 cars"):
        policy.act(obs[:2])
    with pytest.raises(IndexError):
        policy.network_of(3)


def test_network_policy_picks_the_kind():
    dag, layered = start_pair()
    assert isinstance(network_policy(dag), DagPolicy)
    assert isinstance(network_policy(layered), MLPPolicy)
    with pytest.raises(TypeError):
        network_policy("not a network")  # type: ignore[arg-type]


def test_networks_that_do_not_drive_are_refused():
    not_a_driver = random_dag(make_rng(2), n_in=4, n_out=2)
    with pytest.raises(ValueError, match="7 inputs and 2 outputs"):
        DagPolicy(not_a_driver)
    with pytest.raises(ValueError, match="7 inputs and 2 outputs"):
        DagPopulationPolicy(DagPopulation([not_a_driver]))
    with pytest.raises(ValueError, match="7 inputs and 2 outputs"):
        network_policy(init_network(NetworkSpec(layer_sizes=(4, 2)), make_rng(0)))
    with pytest.raises(TypeError):
        DagPolicy(init_network(NetworkSpec(), make_rng(0)))  # type: ignore[arg-type]
    dag, _ = start_pair()
    with pytest.raises(ValueError, match="shape"):
        DagPolicy(dag).act(np.zeros((2, 5)))
    with pytest.raises(RuntimeError, match="no trace yet"):
        DagPolicy(dag).trace_for(0)
