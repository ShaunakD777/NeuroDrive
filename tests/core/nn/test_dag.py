"""Tests for core/nn/dag.py: the Brief's worked examples, a node-by-node oracle on random DAGs,
a layered network rewritten as a DAG, batching and populations, and every rejected network."""

import math

import numpy as np
import pytest

from neurodrive.core.activations import ACTIVATIONS, get_activation
from neurodrive.core.nn.dag import DagNetwork, DagPopulation, dag_forward, dag_predict
from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng


def example_a() -> DagNetwork:
    """Worked example 1: inputs 0, 1; output 2; hidden 3; tanh. Wires 0->3 (0.5), 1->3 (-1.5),
    3->2 (2), 0->2 (1, a skip connection); the disabled wire 1->2 is simply not given."""
    return DagNetwork(
        2,
        1,
        nodes=[3, 2],
        biases=[0.0, 0.5],
        activations=["tanh", "tanh"],
        sources=[0, 1, 3, 0],
        targets=[3, 3, 2, 2],
        weights=[0.5, -1.5, 2.0, 1.0],
    )


def example_b() -> DagNetwork:
    """Worked example 2's second network: 0->2 (1), 1->2 (-1), bias 0, no hidden node."""
    return DagNetwork(2, 1, [2], [0.0], ["tanh"], [0, 1], [2, 2], [1.0, -1.0])


def oracle(net: DagNetwork, x: np.ndarray) -> tuple[dict[int, float], dict[int, float]]:
    """The formula, node by node in evaluation order, with Python floats: z_j = sum of w * a over
    the wires into j (in their given order) + b_j, a_j = f_j(z_j)."""
    a = {i: float(x[i]) for i in range(net.n_inputs)}
    z: dict[int, float] = {}
    for k, node in enumerate(net.nodes):
        s = 0.0
        for src, tgt, w in zip(net.sources, net.targets, net.weights, strict=True):
            if tgt == node:
                s += float(w) * a[src]
        z[node] = s + float(net.biases[k])
        a[node] = float(get_activation(net.activations[k])(z[node]))
    return a, z


def random_dag(rng: np.random.Generator, n_in: int = 4, n_out: int = 2) -> DagNetwork:
    """A random DAG: up to 6 hidden nodes, a random evaluation order of all computing nodes,
    each possible forward wire present with probability 0.4, random activations."""
    n_hidden = int(rng.integers(0, 7))
    computing = list(range(n_in, n_in + n_out + n_hidden))
    order = [computing[i] for i in rng.permutation(len(computing))]
    names = sorted(ACTIVATIONS)
    sources, targets = [], []
    for k, t in enumerate(order):
        for s in list(range(n_in)) + order[:k]:
            if rng.random() < 0.4:
                sources.append(s)
                targets.append(t)
    shuffle = rng.permutation(len(sources))  # wires in any order
    return DagNetwork(
        n_in,
        n_out,
        order,
        rng.normal(size=len(order)),
        [names[int(i)] for i in rng.integers(0, len(names), size=len(order))],
        [sources[i] for i in shuffle],
        [targets[i] for i in shuffle],
        rng.normal(size=len(sources)),
    )


def layered_as_dag(network: Network) -> DagNetwork:
    """A layered network rewritten as a DAG: inputs 0..n_in-1, outputs next, then the hidden
    layers' neurons; neuron j of layer l gets the wires from every neuron of layer l - 1, in
    order, with weight W_l[j, m]."""
    spec = network.spec
    n_in, n_out = spec.n_inputs, spec.n_outputs
    next_id = n_in + n_out
    layer_ids = [list(range(n_in))]
    for size in spec.layer_sizes[1:-1]:
        layer_ids.append(list(range(next_id, next_id + size)))
        next_id += size
    layer_ids.append(list(range(n_in, n_in + n_out)))
    nodes, biases, acts, sources, targets, weights = [], [], [], [], [], []
    for layer in range(spec.n_layers):
        for j, node in enumerate(layer_ids[layer + 1]):
            nodes.append(node)
            biases.append(network.biases[layer][j])
            acts.append(spec.activation_name(layer))
            for m, src in enumerate(layer_ids[layer]):
                sources.append(src)
                targets.append(node)
                weights.append(network.weights[layer][j, m])
    return DagNetwork(n_in, n_out, nodes, biases, acts, sources, targets, weights)


# --------------------------------------------------------------------- worked examples


def test_worked_example_1_depths_and_every_value():
    net = example_a()
    assert net.depth(0) == net.depth(1) == 0
    assert net.depth(3) == 1
    assert net.depth(2) == 2  # fed by 3 (depth 1) and 0 (depth 0): 1 + 1
    assert net.max_depth == 2
    trace = dag_forward(net, [2.0, 1.0])
    assert trace.node_ids == (0, 1, 3, 2)
    assert trace.weighted_sum(3) == pytest.approx(-0.5, abs=1e-15)
    assert trace.value(3) == pytest.approx(-0.46212, abs=1e-5)
    assert trace.weighted_sum(2) == pytest.approx(1.57577, abs=1e-5)
    assert trace.value(2) == pytest.approx(0.91794, abs=1e-5)
    assert trace.value(2) == pytest.approx(math.tanh(2 * math.tanh(-0.5) + 2 + 0.5), abs=1e-15)
    np.testing.assert_array_equal(trace.output, [trace.value(2)])
    np.testing.assert_array_equal(trace.values[:2], [2.0, 1.0])


def test_worked_example_1_batch_of_two():
    trace = dag_forward(example_a(), [[2.0, 1.0], [0.0, 0.0]])
    assert trace.values.shape == (2, 4)
    assert trace.weighted_sums.shape == (2, 2)
    np.testing.assert_allclose(trace.output[:, 0], [0.91794, 0.46212], atol=1e-5)
    np.testing.assert_allclose(trace.weighted_sum(2), [1.57577, 0.5], atol=1e-5)
    np.testing.assert_array_equal(trace.value(3)[1], 0.0)


def test_worked_example_2_population_of_two_shapes():
    pop = DagPopulation([example_a(), example_b()])
    out = pop.predict([[2.0, 1.0], [2.0, 1.0]])
    np.testing.assert_allclose(out[:, 0], [0.91794, 0.76159], atol=1e-5)
    assert out[1, 0] == math.tanh(1.0)
    trace = pop.forward([[2.0, 1.0], [2.0, 1.0]])
    np.testing.assert_array_equal(trace.output, out)
    assert trace.car(1).node_ids == (0, 1, 2)
    assert trace.car(0).weighted_sum(3) == -0.5


# ------------------------------------------------------------------------- the oracle


def test_agrees_with_node_by_node_oracle_on_random_dags():
    rng = make_rng(7)
    for _ in range(50):
        net = random_dag(rng)
        obs = rng.normal(size=(5, net.n_inputs))
        trace = dag_forward(net, obs)
        for row in range(5):
            a, z = oracle(net, obs[row])
            for node in net.node_ids:
                assert trace.value(node)[row] == pytest.approx(a[node], abs=1e-12)
                if node >= net.n_inputs:
                    assert trace.weighted_sum(node)[row] == pytest.approx(z[node], abs=1e-12)


def test_layered_network_as_dag_equals_forward():
    spec = NetworkSpec((7, 16, 16, 2))
    net = Network.unflatten(spec, make_rng(3).normal(scale=0.5, size=spec.n_parameters))
    dag = layered_as_dag(net)
    assert dag.n_parameters == spec.n_parameters == 434
    assert dag.max_depth == 3
    obs = make_rng(4).normal(size=(50, 7))
    ours, theirs = dag_forward(dag, obs), forward(net, obs)
    np.testing.assert_allclose(ours.output, theirs.output, rtol=0, atol=1e-12)
    hidden1, hidden2 = list(range(9, 25)), list(range(25, 41))
    for layer, ids in enumerate([hidden1, hidden2, [7, 8]]):
        z = np.stack([ours.weighted_sum(i) for i in ids], axis=1)
        a = np.stack([ours.value(i) for i in ids], axis=1)
        np.testing.assert_allclose(z, theirs.weighted_sums[layer], rtol=0, atol=1e-12)
        np.testing.assert_allclose(a, theirs.activations[layer + 1], rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- batching


def test_single_batch_and_population_give_identical_numbers():
    rng = make_rng(11)
    nets = [random_dag(rng, 7, 2) for _ in range(12)]
    obs = rng.normal(size=(12, 7))
    trace = DagPopulation(nets).forward(obs)
    for i, net in enumerate(nets):
        alone = dag_forward(net, obs[i])
        car = trace.car(i)
        assert car.node_ids == alone.node_ids
        np.testing.assert_array_equal(car.values, alone.values)
        np.testing.assert_array_equal(car.weighted_sums, alone.weighted_sums)
        np.testing.assert_array_equal(trace.output[i], alone.output)
        batch = dag_forward(net, obs)
        np.testing.assert_array_equal(batch.values[i], alone.values)


def test_same_input_same_output():
    net = random_dag(make_rng(2), 7, 2)
    obs = make_rng(3).normal(size=(9, 7))
    np.testing.assert_array_equal(dag_predict(net, obs), dag_predict(net, obs))
    pop = DagPopulation([net] * 9)
    np.testing.assert_array_equal(pop.predict(obs), pop.predict(obs))
    np.testing.assert_array_equal(pop.predict(obs), dag_predict(net, obs))


def test_node_without_wires_outputs_its_bias():
    net = DagNetwork(2, 2, [2, 3], [0.3, -1.0], ["linear", "tanh"], [0], [2], [2.0])
    assert net.depth(3) == 1
    trace = dag_forward(net, [1.0, 5.0])
    np.testing.assert_allclose(trace.output, [2.3, math.tanh(-1.0)], atol=1e-15)


def test_mixed_activations_in_one_level():
    net = DagNetwork(
        1, 4, [1, 2, 3, 4], [0.0] * 4, ["tanh", "relu", "linear", "sigmoid"],
        [0, 0, 0, 0], [1, 2, 3, 4], [1.0, 1.0, 1.0, 1.0],
    )  # fmt: skip
    out = dag_predict(net, [-2.0])
    np.testing.assert_allclose(out, [math.tanh(-2.0), 0.0, -2.0, 1 / (1 + math.e**2)], atol=1e-15)


def test_output_may_be_computed_before_a_hidden_node():
    # order: output 1, then hidden 2 (a dead end); both depth 1, the output is unaffected
    net = DagNetwork(1, 1, [1, 2], [0.0, 0.0], ["linear", "tanh"], [0, 0], [1, 2], [3.0, 1.0])
    trace = dag_forward(net, [2.0])
    np.testing.assert_allclose(trace.output, [6.0])
    assert trace.value(2) == math.tanh(2.0)


def test_counts_and_repr():
    net = example_a()
    assert net.n_nodes == 4
    assert net.n_wires == 4
    assert net.n_parameters == 6  # 4 weights + 2 biases
    assert net.output_ids == (2,)
    assert net.slot(3) == 2
    assert "1 hidden" in repr(net)
    with pytest.raises(ValueError):
        net.weights[0] = 9.0  # read-only
    with pytest.raises(KeyError):
        net.depth(9)


# ------------------------------------------------------------------------- rejections


def _make(**changes):
    base = {
        "n_inputs": 2,
        "n_outputs": 1,
        "nodes": [3, 2],
        "biases": [0.0, 0.5],
        "activations": ["tanh", "tanh"],
        "sources": [0, 1, 3, 0],
        "targets": [3, 3, 2, 2],
        "weights": [0.5, -1.5, 2.0, 1.0],
    }
    base.update(changes)
    return DagNetwork(**base)


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"n_inputs": 0}, ValueError),
        ({"n_outputs": 0}, ValueError),
        ({"n_inputs": 2.0}, TypeError),
        ({"nodes": [3, 3], "biases": [0.0, 0.0]}, ValueError),  # duplicate id
        ({"nodes": [3]}, ValueError),  # biases and activations do not match
        ({"nodes": [3, 1]}, ValueError),  # an input id as computing node
        ({"nodes": [3, 4]}, ValueError),  # output 2 missing
        ({"biases": [0.0, float("nan")]}, ValueError),
        ({"activations": ["tanh", "swish"]}, ValueError),
        ({"weights": [0.5, -1.5, 2.0, float("inf")]}, ValueError),
        ({"weights": [0.5, -1.5, 2.0]}, ValueError),  # one weight short
        ({"targets": [3, 3, 2, 1]}, ValueError),  # wire into an input
        ({"sources": [0, 1, 3, 7]}, ValueError),  # unknown source
        ({"targets": [3, 3, 2, 9]}, ValueError),  # unknown target
        ({"nodes": [2, 3], "sources": [0, 1, 3, 0]}, ValueError),  # 3 -> 2 but 2 comes first
        ({"sources": [0, 1, 3, 3]}, ValueError),  # two wires 3 -> 2
        ({"sources": [0, 3, 3, 0], "targets": [3, 3, 2, 2]}, ValueError),  # self-loop 3 -> 3
    ],
)
def test_invalid_networks_are_rejected(changes, error):
    with pytest.raises(error):
        _make(**changes)


def test_observation_and_population_checks():
    net = example_a()
    with pytest.raises(ValueError):
        dag_forward(net, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        dag_forward(net, np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        DagPopulation([])
    with pytest.raises(ValueError):
        DagPopulation([net, DagNetwork(3, 1, [3], [0.0], ["tanh"], [], [], [])])
    with pytest.raises(TypeError):
        DagPopulation([net, "not a network"])
    pop = DagPopulation([net, example_b()])
    with pytest.raises(ValueError):
        pop.predict([[1.0, 2.0]])  # one row for two networks
    with pytest.raises(IndexError):
        pop.forward([[1.0, 2.0], [0.0, 0.0]]).car(2)
    with pytest.raises(KeyError):
        dag_forward(net, [1.0, 2.0]).weighted_sum(0)  # inputs have no z
    with pytest.raises(KeyError):
        dag_forward(net, [1.0, 2.0]).value(9)
