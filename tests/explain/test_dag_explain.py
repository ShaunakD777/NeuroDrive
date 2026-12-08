"""Tests for the explanations of DAG networks (task 9B.5, ADR-081): contributions, receipts, the
exact sensitivity by a backward pass through the DAG, and the change between two checkpoints."""

import numpy as np
import pytest
from tests.core.nn.test_dag import example_a, layered_as_dag, random_dag

from neurodrive.core.nn.dag import DagNetwork, dag_forward
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.explain.dag import (
    dag_change,
    dag_contributions,
    dag_receipt,
    dag_sensitivity,
    dag_sensitivity_finite_difference,
)
from neurodrive.explain.sensitivity import sensitivity

X = np.array([2.0, 1.0])

# ── worked example 1 ───────────────────────────────────────────────────────────────────────────


def test_worked_example_1_contributions_in_wire_order():
    net = example_a()  # wires 0->3 (0.5), 1->3 (-1.5), 3->2 (2), 0->2 (1)
    c = dag_contributions(net, dag_forward(net, X))
    assert c == pytest.approx([1.0, -1.5, 2 * np.tanh(-0.5), 2.0], abs=1e-12)
    assert round(float(c[2]), 5) == -0.92423  # 2 * (-0.462117...)


def test_worked_example_1_receipt_adds_up_to_z():
    net = example_a()
    trace = dag_forward(net, X)
    r = dag_receipt(net, trace, 2)
    assert r.node == 2 and r.sources == (3, 0)  # the wires into node 2, in wire order
    assert r.inputs == pytest.approx([np.tanh(-0.5), 2.0])
    assert r.contributions == pytest.approx([2 * np.tanh(-0.5), 2.0])
    assert r.bias == 0.5
    assert r.z == pytest.approx(float(r.contributions.sum()) + r.bias, abs=1e-12)
    assert round(r.z, 5) == 1.57577 and round(r.output, 5) == 0.91794
    hidden = dag_receipt(net, trace, 3)
    assert hidden.sources == (0, 1) and round(hidden.z, 5) == -0.5


def test_worked_example_1_sensitivity_sums_both_paths():
    net = example_a()
    s = dag_sensitivity(net, X)
    assert s.shape == (1, 2)
    a2, a3 = np.tanh(1.5757664), np.tanh(-0.5)
    slope2, slope3 = 1 - np.tanh(2 * a3 + 2.5) ** 2, 1 - a3**2
    # input 0: straight along the skip wire (1) and through node 3 (2 * f'(z3) * 0.5)
    assert s[0, 0] == pytest.approx(slope2 * (1 + 2 * slope3 * 0.5), abs=1e-12)
    assert s[0, 1] == pytest.approx(slope2 * 2 * slope3 * (-1.5), abs=1e-12)
    assert (round(float(s[0, 0]), 5), round(float(s[0, 1]), 5)) == (0.28117, -0.37134)
    assert a2 == pytest.approx(0.91794, abs=1e-5)
    assert s == pytest.approx(dag_sensitivity_finite_difference(net, X), abs=1e-8)


def test_the_skip_path_matters():
    """Without the skip wire 0 -> 2 the slope of input 0 is only the path through node 3."""
    net = example_a()
    cut = DagNetwork(
        2, 1, [3, 2], [0.0, 0.5], ["tanh", "tanh"], [0, 1, 3], [3, 3, 2], [0.5, -1.5, 2.0]
    )
    assert dag_sensitivity(net, X)[0, 0] != pytest.approx(dag_sensitivity(cut, X)[0, 0], abs=1e-3)


# ── against independent references ─────────────────────────────────────────────────────────────


def test_backward_pass_equals_finite_differences_on_random_dags():
    rng = make_rng(9)
    checked = 0
    for _ in range(30):
        net = random_dag(rng, n_in=4, n_out=2)
        x = rng.normal(size=4)
        if "relu" in net.activations:
            # keep away from ReLU's corner, where a finite difference averages two slopes
            z = dag_forward(net, x).weighted_sums
            if np.min(np.abs(z)) < 1e-3:
                continue
        assert dag_sensitivity(net, x) == pytest.approx(
            dag_sensitivity_finite_difference(net, x), abs=1e-6
        )
        checked += 1
    assert checked >= 20


def test_a_layered_network_as_a_dag_has_the_layered_sensitivity():
    net = init_network(NetworkSpec(layer_sizes=(7, 5, 4, 2)), make_rng(3))
    dag = layered_as_dag(net)
    x = make_rng(4).uniform(-1, 1, size=7)
    assert dag_sensitivity(dag, x) == pytest.approx(sensitivity(net, x), abs=1e-10)


def test_a_minimal_7x2_network_contribution_per_wire_is_weight_times_input():
    net = DagNetwork(
        7,
        2,
        [7, 8],
        [0.1, -0.2],
        ["tanh", "tanh"],
        [i for i in range(7) for _ in (7, 8)],
        [t for _ in range(7) for t in (7, 8)],
        np.linspace(-1, 1, 14),
    )
    x = np.linspace(0, 1, 7)
    c = dag_contributions(net, dag_forward(net, x))
    assert c == pytest.approx(np.linspace(-1, 1, 14) * np.repeat(x, 2))
    for m, node in enumerate((7, 8)):
        r = dag_receipt(net, dag_forward(net, x), node)
        assert r.sources == tuple(range(7))
        assert r.output == pytest.approx(dag_forward(net, x).output[m])


def test_checks():
    net = example_a()
    with pytest.raises(ValueError, match="1-D"):
        dag_contributions(net, dag_forward(net, np.stack([X, X])))
    with pytest.raises(ValueError, match="input"):
        dag_receipt(net, dag_forward(net, X), 0)
    with pytest.raises(KeyError):
        dag_receipt(net, dag_forward(net, X), 9)
    with pytest.raises(ValueError, match="shape"):
        dag_sensitivity(net, [1.0, 2.0, 3.0])
    other = random_dag(make_rng(1), n_in=2, n_out=1)
    with pytest.raises(ValueError, match="belong"):
        dag_contributions(other, dag_forward(net, X))


# ── worked example 3: the change between two checkpoints ───────────────────────────────────────


def minimal(weights: dict[tuple[int, int], float]) -> DagNetwork:
    return DagNetwork(
        7,
        2,
        [7, 8],
        [0.0, 0.1],
        ["tanh", "tanh"],
        [s for s, _ in weights],
        [t for _, t in weights],
        list(weights.values()),
    )


def test_worked_example_3_change():
    pairs = [(i, o) for i in range(7) for o in (7, 8)]
    a_weights = {p: 0.0 for p in pairs}
    a_weights[(0, 7)] = 0.40
    a_weights[(3, 8)] = 0.6
    a_weights[(5, 7)] = 0.2
    old = minimal(a_weights)
    # B: wire 3 -> 8 split by node 13 (3 -> 13 weight 1, 13 -> 8 the old 0.6), 0 -> 7 to 0.55,
    # 5 -> 7 to -0.1 (the largest change, 0.30), output 8's bias 0.1 -> 0.05
    b = {p: w for p, w in a_weights.items() if p != (3, 8)}
    b[(0, 7)] = 0.55
    b[(5, 7)] = -0.1
    b[(3, 13)] = 1.0
    b[(13, 8)] = 0.6
    new = DagNetwork(
        7,
        2,
        [7, 13, 8],
        [0.0, 0.0, 0.05],
        ["tanh"] * 3,
        [s for s, _ in b],
        [t for _, t in b],
        list(b.values()),
    )
    change = dag_change(old, new)
    assert change.new_nodes == (13,)
    assert change.bias_new == (False, True, False)
    assert change.removed_wires == ((3, 8),)
    pairs_b = list(zip(new.sources, new.targets, strict=True))
    new_pairs = {p for p, isnew in zip(pairs_b, change.wire_new, strict=True) if isnew}
    assert new_pairs == {(3, 13), (13, 8)}
    assert change.max_abs_delta == pytest.approx(0.30)
    e = pairs_b.index((0, 7))
    assert change.weight_delta[e] == pytest.approx(0.15)
    assert change.weight_change[e] == pytest.approx(0.5)
    assert change.weight_change[pairs_b.index((5, 7))] == pytest.approx(-1.0)
    assert change.weight_delta[pairs_b.index((13, 8))] == 0.0  # new: no delta
    assert change.bias_delta == pytest.approx([0.0, 0.0, -0.05])
    assert np.all(np.abs(change.weight_change) <= 1) and np.all(np.abs(change.bias_change) <= 1)


def test_change_matches_by_pair_not_by_position():
    """The same wires listed in another order are the same network: nothing changed."""
    net = random_dag(make_rng(5), n_in=4, n_out=2)
    order = make_rng(6).permutation(net.n_wires)
    shuffled = DagNetwork(
        4,
        2,
        net.nodes,
        net.biases,
        net.activations,
        [net.sources[i] for i in order],
        [net.targets[i] for i in order],
        net.weights[order],
    )
    change = dag_change(net, shuffled)
    assert change.max_abs_delta == 0.0 and not any(change.wire_new)
    assert change.new_nodes == () and change.removed_wires == ()
    same = dag_change(net, net)
    assert same.max_abs_delta == 0.0 and np.all(same.weight_change == 0)


def test_change_refuses_other_inputs_or_outputs():
    with pytest.raises(ValueError, match="different inputs or outputs"):
        dag_change(example_a(), random_dag(make_rng(1), n_in=4, n_out=2))
