"""Tests for blind inputs (limitation L2.1, ADR-111): the Brief's worked example, the genome
positions of a blind input, and the helpers that zero them."""

import numpy as np
import pytest

from neurodrive.core.nn.blind import blind_first, blind_genes, blind_rows, blinded, check_blind
from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng

DRIVING = NetworkSpec()  # [7, 16, 16, 2]


def test_the_briefs_worked_example():
    """3 inputs, 2 neurons, input 3 (index 2) blind: z = (-0.3, 0.4) for o3 = 0.9 and -0.3."""
    spec = NetworkSpec((3, 2), output_activation="linear")
    seeing = Network(spec, [np.array([[0.5, -1.0, 2.0], [1.0, 0.5, -0.5]])], [np.zeros(2)])
    blind = blinded(seeing, [2])
    a, b = np.array([[0.2, 0.4, 0.9]]), np.array([[0.2, 0.4, -0.3]])
    np.testing.assert_allclose(forward(blind, a).output, [[-0.3, 0.4]])
    np.testing.assert_allclose(forward(blind, b).output, [[-0.3, 0.4]])
    # seeing, w = 2.0 on input 3 moves z_1 to 1.5 and -0.9
    np.testing.assert_allclose(forward(seeing, a).output[0, 0], 1.5)
    np.testing.assert_allclose(forward(seeing, b).output[0, 0], -0.9)
    assert np.array_equal(seeing.weights[0][:, 2], [2.0, -0.5])  # the original is untouched


def test_the_heading_error_is_16_genes_of_the_driving_network():
    """Input 6 (o7) of [7, 16, 16, 2]: genes 6, 13, ..., 111 (W0[j, 6] = gene 7j + 6)."""
    mask = blind_genes(DRIVING, [6])
    assert mask.shape == (434,) and mask.sum() == 16
    assert np.flatnonzero(mask).tolist() == [7 * j + 6 for j in range(16)]
    net = blinded(init_network(DRIVING, make_rng(0)), [6])
    assert np.all(net.flatten()[mask] == 0.0)
    assert np.all(net.weights[0][:, :6] != 0.0)  # the other inputs keep their Xavier weights
    assert not blind_genes(DRIVING, []).any()


def test_a_blind_network_answers_the_same_for_any_heading_error():
    net = blinded(init_network(DRIVING, make_rng(4)), [6])
    x = make_rng(5).uniform(-1, 1, size=(200, 7))
    y = x.copy()
    y[:, 6] = make_rng(6).uniform(-1, 1, size=200)
    assert np.array_equal(forward(net, x).output, forward(net, y).output)


def test_the_helpers_change_only_the_blind_weights():
    net = init_network(DRIVING, make_rng(1))
    arrays = [*sum(([w, b] for w, b in zip(net.weights, net.biases, strict=True)), []), np.ones(2)]
    out = blind_first(arrays, (6,))
    assert np.all(out[0][:, 6] == 0.0) and np.array_equal(out[0][:, :6], net.weights[0][:, :6])
    assert all(o is a for o, a in zip(out[1:], arrays[1:], strict=True))  # not copied
    assert np.array_equal(arrays[0], net.weights[0])  # the input list is untouched
    assert all(o is a for o, a in zip(blind_first(arrays, ()), arrays, strict=True))
    genomes = np.stack([net.flatten(), net.flatten() + 1.0])
    rows = blind_rows(genomes, DRIVING, [6])
    mask = blind_genes(DRIVING, [6])
    assert np.all(rows[:, mask] == 0.0) and np.array_equal(rows[:, ~mask], genomes[:, ~mask])
    assert blinded(net, []) is net


@pytest.mark.parametrize("inputs", [[7], [-1], [6, 6], [0, 1, 2, 3, 4, 5, 6], [True], [1.0]])
def test_bad_blind_inputs_are_refused(inputs):
    with pytest.raises(ValueError):
        check_blind(DRIVING, inputs)


def test_blind_inputs_are_sorted():
    assert check_blind(DRIVING, [6, 0]) == (0, 6)
