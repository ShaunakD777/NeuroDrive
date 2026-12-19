"""Blind inputs: a network that cannot see some of its inputs (limitation L2.1, ADR-111).

A network is *blind* to input m when every weight from that input into the first layer is 0:
W_0[j, m] = 0 for every neuron j of layer 0. Neuron j's input sum is

    z_j = W_0[j, 0] x_0 + ... + W_0[j, m] x_m + ... + b_j,

so with W_0[j, m] = 0 the term W_0[j, m] x_m is 0 whatever x_m is, and nothing after the first
layer can depend on x_m either. Example, 3 inputs and 2 neurons, input 2 blind (counting from 0):
W_0 = [[0.5, -1.0, 0], [1.0, 0.5, 0]] and zero biases give z = (-0.3, 0.4) for the input
(0.2, 0.4, 0.9) and for (0.2, 0.4, -0.3) alike.

The network itself stays an ordinary network of its spec: the zeros *are* the blindness, so a
network file, the exam, a replay and every view need to know nothing about it. A learner keeps the
zeros by applying these helpers wherever weights are made or changed: to the first network or
generation, to every gradient before an optimizer step (so the optimizer's running averages for
those weights stay 0 too), and to every new set of weights after a step or a breeding.

Inputs are counted from 0 here, as columns of W_0. In the genome (docs/ARCHITECTURE.md §6.8) the
weight W_0[j, m] is gene j * n_in + m, so for the [7, 16, 16, 2] driving network input 6 (the
heading error, o7) is genes 6, 13, 20, ..., 111: 16 of the 434.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec


def check_blind(spec: NetworkSpec, inputs: Sequence[int]) -> tuple[int, ...]:
    """``inputs`` as a sorted tuple, after checking it: whole numbers in 0 .. n_inputs - 1, none
    twice, and at least one input left seeing. Raises ``ValueError`` otherwise."""
    n = spec.n_inputs
    out = []
    for m in inputs:
        if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or not 0 <= m < n:
            raise ValueError(f"a blind input must be a whole number in 0..{n - 1}, got {m!r}")
        out.append(int(m))
    if len(set(out)) != len(out):
        raise ValueError(f"an input is named twice in {list(inputs)}")
    if len(out) >= n:
        raise ValueError(f"a network blind to all {n} of its inputs could not see anything")
    return tuple(sorted(out))


def blind_genes(spec: NetworkSpec, inputs: Sequence[int]) -> NDArray[np.bool_]:
    """A True/False vector over the genome (length ``spec.n_parameters``): True at every gene
    W_0[j, m] of a blind input m, that is gene j * n_in + m for each neuron j of layer 0."""
    mask = np.zeros(spec.n_parameters, dtype=bool)
    blind = check_blind(spec, inputs)
    if blind:
        n_in, n_out = spec.layer_sizes[0], spec.layer_sizes[1]
        rows = np.arange(n_out)[:, None] * n_in
        mask[(rows + np.asarray(blind)[None, :]).ravel()] = True
    return mask


def blind_first(arrays: list[ArrayLike], inputs: Sequence[int]) -> list[NDArray[np.float64]]:
    """A copy of a parameter or gradient list [W_0, b_0, W_1, ...] (the order of
    ``core.optim.params_of``, an RL policy's list too) with the blind columns of W_0 set to 0.
    Every other array is returned as it was (not copied)."""
    out = [np.asarray(a, dtype=np.float64) for a in arrays]
    if inputs:
        first = out[0].copy()
        first[:, list(inputs)] = 0.0
        out[0] = first
    return out


def blinded(network: Network, inputs: Sequence[int]) -> Network:
    """``network`` with the weights from the blind inputs into layer 0 set to 0 (a new network;
    the same network back when ``inputs`` is empty)."""
    blind = check_blind(network.spec, inputs)
    if not blind:
        return network
    weights = blind_first(list(network.weights), blind)
    return Network(network.spec, weights[:1] + list(network.weights[1:]), network.biases)


def blind_rows(genomes: ArrayLike, spec: NetworkSpec, inputs: Sequence[int]) -> NDArray[np.float64]:
    """A copy of a genome matrix (N, P), or one genome (P,), with every blind gene set to 0."""
    g = np.array(genomes, dtype=np.float64)
    mask = blind_genes(spec, inputs)
    g[..., mask] = 0.0
    return g
