"""Explanations of a DAG network's decisions (task 9B.5): what every wire carries, why each output
has its value, and how each output reacts to each input.

A NEAT network (``core/nn/dag.py``) has no layers, so the layered explanations
(``contributions.py``, ``sensitivity.py``) do not apply. The ideas are the same.

**Contribution of a wire.** Wire e runs from node s(e) to node t(e) with weight w_e. What it
carries into t(e) right now is

    c_e = w_e * a_s(e),

where a_s(e) is the value of its source (for an input, the observation). The wires into a node
plus the node's bias b_j add up to its weighted sum: z_j = (sum of c_e over the wires into j) + b_j.

**Receipt of an output.** The contributions of the wires into output node m, its bias, z_m and
a_m = f(z_m): the "why" of the inspector.

**Sensitivity.** S[m, k] = d a_m / d x_k: how much output m moves per unit change of input k, every
other input held still. In a DAG an input can reach an output along several paths (straight
along a skip wire, or through hidden nodes). The chain rule adds the products of the slopes over
every path; the backward pass computes that sum without listing the paths:

1. g_j = d a_m / d a_j; start with g = 1 at output m and 0 everywhere else.
2. For every computing node j in *reverse* evaluation order (so all of j's readers are done):
   delta_j = g_j * f'_j(z_j), then for every wire e into j: g_s(e) += w_e * delta_j.
3. S[m, k] = g_k for every input k.

All outputs are handled at once (g has one column per output). ``dag_sensitivity_finite_difference``
measures the same slopes by nudging each input (an independent check, as for layered networks).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.activations import get_derivative
from neurodrive.core.nn.dag import DagNetwork, DagTrace, dag_forward

Array = NDArray[np.float64]

DEFAULT_STEP = 1e-4


def _single(network: DagNetwork, trace: DagTrace) -> None:
    """Check that ``trace`` is one observation's trace of ``network``."""
    if trace.node_ids != network.node_ids:
        raise ValueError("the trace does not belong to this network (node ids differ)")
    if trace.values.ndim != 1:
        raise ValueError("explain one observation at a time: the trace must be 1-D")


def dag_contributions(network: DagNetwork, trace: DagTrace) -> Array:
    """c_e = w_e * a_s(e) for every wire, in the network's wire order (shape (n_wires,))."""
    _single(network, trace)
    sources = np.array([network.slot(s) for s in network.sources], dtype=np.intp)
    return network.weights * trace.values[sources]


@dataclass(frozen=True)
class DagReceipt:
    """Why node ``node`` has its value: ``sources`` are the nodes of its incoming wires (in the
    network's wire order), ``inputs`` their values a, ``contributions`` the products w * a,
    ``bias`` its bias, ``z`` its weighted sum and ``output`` its value f(z)."""

    node: int
    sources: tuple[int, ...]
    inputs: Array
    contributions: Array
    bias: float
    z: float
    output: float


def dag_receipt(network: DagNetwork, trace: DagTrace, node: int) -> DagReceipt:
    """The receipt of computing node ``node`` (an output id for the inspector); ``KeyError`` for an
    unknown id, ``ValueError`` for an input."""
    _single(network, trace)
    if node < network.n_inputs:
        raise ValueError(f"node {node} is an input: inputs have no receipt")
    k = network.nodes.index(node) if node in network.nodes else -1
    if k < 0:
        raise KeyError(f"no computing node with id {node}")
    wires = [e for e, t in enumerate(network.targets) if t == node]
    sources = tuple(network.sources[e] for e in wires)
    inputs = np.array([trace.values[network.slot(s)] for s in sources], dtype=np.float64)
    weights = network.weights[wires] if wires else np.zeros(0)
    return DagReceipt(
        node=node,
        sources=sources,
        inputs=inputs,
        contributions=weights * inputs,
        bias=float(network.biases[k]),
        z=float(trace.weighted_sum(node)),
        output=float(trace.value(node)),
    )


def dag_sensitivity(network: DagNetwork, observation: ArrayLike) -> Array:
    """The exact table S[m, k] = d output_m / d input_k at ``observation``, shape (n_out, n_in),
    by one forward pass and the backward pass of the module docstring (all outputs at once)."""
    x = np.asarray(observation, dtype=np.float64)
    if x.shape != (network.n_inputs,):
        raise ValueError(f"observation must have shape ({network.n_inputs},), got {x.shape}")
    trace = dag_forward(network, x)
    n_in, n_out = network.n_inputs, network.n_outputs
    # g[slot, m] = d output_m / d a_(node in that slot)
    g = np.zeros((network.n_nodes, n_out))
    for m, o in enumerate(network.output_ids):
        g[network.slot(o), m] = 1.0
    incoming: dict[int, list[int]] = {}
    for e, t in enumerate(network.targets):
        incoming.setdefault(t, []).append(e)
    for k in range(len(network.nodes) - 1, -1, -1):
        node = network.nodes[k]
        slope = get_derivative(network.activations[k])(trace.weighted_sums[k])
        delta = g[n_in + k] * slope  # d output / d z_node, one entry per output
        for e in incoming.get(node, []):
            g[network.slot(network.sources[e])] += network.weights[e] * delta
    return g[:n_in].T.copy()


def dag_sensitivity_finite_difference(
    network: DagNetwork, observation: ArrayLike, step: float = DEFAULT_STEP
) -> Array:
    """The same table measured: s_mk = (f_m(x + h e_k) - f_m(x - h e_k)) / (2 h)."""
    x = np.asarray(observation, dtype=np.float64)
    if x.shape != (network.n_inputs,):
        raise ValueError(f"observation must have shape ({network.n_inputs},), got {x.shape}")
    nudges = np.eye(network.n_inputs) * step
    up = dag_forward(network, x + nudges).output  # row k: input k nudged up
    down = dag_forward(network, x - nudges).output
    return ((up - down) / (2 * step)).T


@dataclass(frozen=True)
class DagChange:
    """What changed from network ``old`` (an earlier checkpoint) to network ``new``, matched by
    identity: a node by its id, a wire by its (source, target) pair. In a NEAT run both are
    run-wide identities (a pair always gets the same innovation number, ADR-076), so a match means
    "the same gene".

    Per wire of ``new`` (its wire order): ``wire_new[e]`` true if ``old`` had no such wire, else
    ``weight_delta[e]`` = w_new - w_old (0 for a new wire). Per computing node of ``new`` (its
    ``nodes`` order): ``bias_new`` and ``bias_delta`` likewise. ``new_nodes`` are the node ids
    ``old`` did not have; ``removed_wires`` the (source, target) pairs ``old`` had and ``new`` does
    not (switched off, or their node is gone). ``max_abs_delta`` = M, the largest |delta| over every
    matching weight and bias (0 when nothing matching changed).
    """

    new_nodes: tuple[int, ...]
    wire_new: tuple[bool, ...]
    weight_delta: Array
    bias_new: tuple[bool, ...]
    bias_delta: Array
    removed_wires: tuple[tuple[int, int], ...]
    max_abs_delta: float

    @property
    def weight_change(self) -> Array:
        """delta / M per wire (between -1 and 1; all 0 when M = 0)."""
        return self.weight_delta / (self.max_abs_delta or 1.0)

    @property
    def bias_change(self) -> Array:
        """delta / M per computing node."""
        return self.bias_delta / (self.max_abs_delta or 1.0)


def dag_change(old: DagNetwork, new: DagNetwork) -> DagChange:
    """Compare two DAG networks with the same inputs and outputs (``ValueError`` otherwise)."""
    if (old.n_inputs, old.n_outputs) != (new.n_inputs, new.n_outputs):
        raise ValueError(
            f"the networks have different inputs or outputs ({old.n_inputs} -> {old.n_outputs} "
            f"and {new.n_inputs} -> {new.n_outputs})"
        )
    old_wires = {
        (s, t): float(w) for s, t, w in zip(old.sources, old.targets, old.weights, strict=True)
    }
    old_bias = {n: float(b) for n, b in zip(old.nodes, old.biases, strict=True)}
    wire_new, weight_delta = [], []
    for s, t, w in zip(new.sources, new.targets, new.weights, strict=True):
        before = old_wires.get((s, t))
        wire_new.append(before is None)
        weight_delta.append(0.0 if before is None else float(w) - before)
    bias_new, bias_delta = [], []
    for n, b in zip(new.nodes, new.biases, strict=True):
        before = old_bias.get(n)
        bias_new.append(before is None)
        bias_delta.append(0.0 if before is None else float(b) - before)
    kept = set(zip(new.sources, new.targets, strict=True))
    deltas = np.array(weight_delta + bias_delta, dtype=np.float64)
    return DagChange(
        new_nodes=tuple(n for n in new.nodes if n not in old_bias),
        wire_new=tuple(wire_new),
        weight_delta=np.array(weight_delta, dtype=np.float64),
        bias_new=tuple(bias_new),
        bias_delta=np.array(bias_delta, dtype=np.float64),
        removed_wires=tuple(pair for pair in old_wires if pair not in kept),
        max_abs_delta=float(np.max(np.abs(deltas), initial=0.0)),
    )
