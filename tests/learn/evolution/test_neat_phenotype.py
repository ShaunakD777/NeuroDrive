"""Tests for learn/evolution/neat/phenotype.py: a genome's network computes what its genes say,
the 7 x 2 start equals the [7, 2] layered network, disabled wires carry no signal."""

import math

import numpy as np
import pytest

from neurodrive.core.nn.dag import DagPopulation, dag_forward
from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.learn.evolution.neat.genome import ConnectionGene, Genome, NodeGene, minimal_genome
from neurodrive.learn.evolution.neat.innovation import InnovationTracker
from neurodrive.learn.evolution.neat.phenotype import genome_to_network


def example_genome(enable_1_2: bool = False) -> Genome:
    """The Brief's worked example 1 as genes, with the wire 1 -> 2 (weight 4) switched off."""
    nodes = (NodeGene(2, "output", 0.5, "tanh"), NodeGene(3, "hidden", 0.0, "tanh"))
    conns = (
        ConnectionGene(0, 0, 2, 1.0),
        ConnectionGene(1, 1, 2, 4.0, enable_1_2),
        ConnectionGene(2, 0, 3, 0.5),
        ConnectionGene(3, 3, 2, 2.0),
        ConnectionGene(4, 1, 3, -1.5),
    )
    return Genome(2, 1, nodes, conns)


def layered_twin(genome: Genome) -> Network:
    """The [n_in, n_out] layered network of a genome without hidden nodes: W[j, i] = weight of
    the enabled wire i -> n_in + j (0 if there is none), b_j = the output's bias."""
    n_in, n_out = genome.n_inputs, genome.n_outputs
    w = np.zeros((n_out, n_in))
    for c in genome.connections:
        if c.enabled:
            w[c.target - n_in, c.source] = c.weight
    b = [genome.node(n_in + j).bias for j in range(n_out)]
    return Network(NetworkSpec((n_in, n_out)), [w], [b])


def test_worked_example_1_from_genes_disabled_wire_carries_nothing():
    net = genome_to_network(example_genome())
    assert net.n_wires == 4  # the disabled wire is left out
    assert net.nodes == (3, 2)  # the genome's order
    assert net.depth(2) == 2
    trace = dag_forward(net, [2.0, 1.0])
    assert trace.weighted_sum(3) == -0.5
    assert trace.weighted_sum(2) == pytest.approx(1.57577, abs=1e-5)
    assert trace.output[0] == pytest.approx(0.91794, abs=1e-5)
    on = dag_forward(genome_to_network(example_genome(enable_1_2=True)), [2.0, 1.0])
    assert on.weighted_sum(2) == pytest.approx(1.57577 + 4.0, abs=1e-5)


def test_parameter_counts_agree():
    for g in (example_genome(), example_genome(True)):
        assert genome_to_network(g).n_parameters == g.n_parameters


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_minimal_genome_equals_the_layered_7x2_network(seed):
    genome = minimal_genome(InnovationTracker(7, 2), make_rng(seed))
    # non-zero biases too, so both halves of z = W x + b are checked
    genome = Genome(
        7, 2, (NodeGene(7, "output", 0.3, "tanh"), NodeGene(8, "output", -0.2, "tanh")),
        genome.connections,
    )  # fmt: skip
    net, twin = genome_to_network(genome), layered_twin(genome)
    assert net.n_parameters == twin.n_parameters == 16
    obs = make_rng(seed + 10).normal(size=(40, 7))
    ours, theirs = dag_forward(net, obs), forward(twin, obs)
    np.testing.assert_array_equal(ours.values[:, :7], theirs.activations[0])
    z = np.stack([ours.weighted_sum(7), ours.weighted_sum(8)], axis=1)
    np.testing.assert_allclose(z, theirs.weighted_sums[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ours.output, theirs.output, rtol=0, atol=1e-12)


def test_split_genome_runs_through_the_new_node():
    tracker = InnovationTracker(2, 1)
    start = minimal_genome(tracker, make_rng(0))
    split = tracker.split(0, start.node_ids)  # wire 0: input 0 -> output 2
    old = start.connection(0)
    conns = [
        ConnectionGene(0, 0, 2, old.weight, False),
        start.connection(1),
        ConnectionGene(split.incoming, 0, split.node, 1.0),
        ConnectionGene(split.outgoing, split.node, 2, old.weight),
    ]
    nodes = (*start.nodes, NodeGene(split.node, "hidden", 0.0, "tanh"))
    net = genome_to_network(Genome(2, 1, nodes, tuple(conns)))
    assert net.depth(split.node) == 1 and net.depth(2) == 2
    x = [0.7, -0.4]
    expected = math.tanh(
        start.connection(1).weight * x[1] + old.weight * math.tanh(1.0 * x[0] + 0.0)
    )
    assert dag_forward(net, x).output[0] == pytest.approx(expected, abs=1e-15)


def test_population_of_different_genomes():
    tracker = InnovationTracker(2, 1)
    genomes = [minimal_genome(tracker, make_rng(s)) for s in range(3)] + [example_genome()]
    nets = [genome_to_network(g) for g in genomes]
    obs = make_rng(5).normal(size=(4, 2))
    trace = DagPopulation(nets).forward(obs)
    for i, net in enumerate(nets):
        np.testing.assert_array_equal(trace.output[i], dag_forward(net, obs[i]).output)
