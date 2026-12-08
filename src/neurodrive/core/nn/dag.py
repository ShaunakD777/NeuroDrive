"""Feed-forward networks of any shape (DAGs) and their forward pass, for one or many networks.

A layered network (``network.py``) computes a whole layer at once, because every neuron of
layer l reads only layer l - 1. A network grown by NEAT (Phase 9B) has no layers: a node may read
an input directly *and* a hidden node (a skip connection). It is still a DAG (directed acyclic
graph: one-way wires, no loop), and every node that computes follows the rule of Phase 1:

    z_j = sum over the wires k -> j of w_kj * a_k, plus b_j;    a_j = f_j(z_j),

where a_k is the output (activation) of node k (for an input i, a_i = x_i, the observation),
w_kj the weight of the wire k -> j, b_j node j's bias and f_j its activation function.

**When can node j be computed?** After every node that feeds it. The *depth* of a node says
when: inputs have depth 0, and a computing node has depth 1 + the largest depth among the nodes
feeding it (1 if nothing feeds it). Every wire runs from a smaller depth to a larger one, so all
nodes of one depth can be computed together, as a "layer" whose input is everything computed so
far. That gives back the batching that layers gave.

**Node ids** follow the NEAT genome's convention (docs/ARCHITECTURE.md §6.8): inputs are
0 ... n_in - 1, outputs n_in ... n_in + n_out - 1, any other id is a hidden node. A network is
built from plain numbers (ids, biases, activation names, wires) and knows nothing about genes;
``learn/evolution/neat/phenotype.py`` translates a genome into one.

**Many networks at once** (``DagPopulation``): N networks, possibly all of different shapes, are
laid side by side as one big graph. Each node gets a *slot* in one long array of values (network
i's slots shifted by the sizes of the networks before it). Then, for each depth d = 1, 2, ...:
*gather* the values of every wire's source slot, multiply by the weights, *scatter-add* the
products into the target nodes (``np.bincount``), add the biases and apply the activations. A
depth costs a handful of NumPy calls however many cars there are. One network on N observations
is the special case "the same network N times" (``dag_forward``).

Each node's sum is accumulated in the order its wires were given, the same in every case, so a
network computes exactly the same numbers alone, in a batch or inside a population.

The trace (``DagTrace``) is this module's ``ForwardTrace`` (§6.9): every node's value a and every
computing node's weighted sum z, which the Network view (9B.5) and explanations read.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.activations import Activation, get_activation

Array = NDArray[np.float64]


def _whole(value: object, what: str) -> int:
    """``value`` as a Python int, rejecting bools, floats and other types."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{what} must be a whole number, got {value!r}")
    return int(value)


def _read_only(values: ArrayLike) -> Array:
    """A float64 copy that cannot be changed by accident."""
    out = np.array(values, dtype=np.float64)
    out.setflags(write=False)
    return out


class DagNetwork:
    """A feed-forward network of any shape: ``n_inputs`` inputs, computing nodes evaluated in
    ``nodes`` order, and wires ``sources[e] -> targets[e]`` with weight ``weights[e]``.

    ``nodes`` lists the ids of every computing node (hidden and output) in an *evaluation order*:
    each node after every node that feeds it (a genome's ``order``). ``biases[k]`` and
    ``activations[k]`` (a name from ``core/activations``) belong to ``nodes[k]``. Only wires that
    carry a signal are given (a NEAT genome's disabled wires are left out). Each node's weighted
    sum adds its incoming wires in the order they are given here.

    Construction checks: at least one input and one output; ids are whole numbers, unique, none
    of them an input id, every output id n_in ... n_in + n_out - 1 present; biases and weights
    finite; activation names known; every wire's target a computing node and its source an input
    or a computing node that comes *earlier* in ``nodes`` than the target; no two wires with the
    same (source, target). It raises ``ValueError`` (or ``TypeError``) otherwise. The network is
    immutable.
    """

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        nodes: Sequence[int],
        biases: ArrayLike,
        activations: Sequence[str],
        sources: Sequence[int],
        targets: Sequence[int],
        weights: ArrayLike,
    ) -> None:
        n_in = _whole(n_inputs, "n_inputs")
        n_out = _whole(n_outputs, "n_outputs")
        if n_in < 1 or n_out < 1:
            raise ValueError("a network needs at least one input and one output")
        computing = tuple(_whole(n, "node id") for n in nodes)
        bias = np.asarray(biases, dtype=np.float64)
        acts = tuple(activations)
        if bias.shape != (len(computing),) or len(acts) != len(computing):
            raise ValueError(
                f"need one bias and one activation per node: {len(computing)} nodes, "
                f"{bias.shape} biases, {len(acts)} activations"
            )
        if not np.all(np.isfinite(bias)):
            raise ValueError("biases must be finite")
        for name in acts:
            get_activation(name)  # raises ValueError for an unknown name
        if len(set(computing)) != len(computing):
            raise ValueError("node ids must be unique")
        for n in computing:
            if n < n_in:
                raise ValueError(f"node {n} is an input id; inputs have no bias or activation")
        missing = [o for o in range(n_in, n_in + n_out) if o not in set(computing)]
        if missing:
            raise ValueError(f"output nodes {missing} are missing")

        src = tuple(_whole(s, "source") for s in sources)
        tgt = tuple(_whole(t, "target") for t in targets)
        w = np.asarray(weights, dtype=np.float64)
        if len(src) != len(tgt) or w.shape != (len(src),):
            raise ValueError(
                f"need one source, target and weight per wire: {len(src)} sources, "
                f"{len(tgt)} targets, weights of shape {w.shape}"
            )
        if not np.all(np.isfinite(w)):
            raise ValueError("weights must be finite")
        if len(set(zip(src, tgt, strict=True))) != len(src):
            raise ValueError("a network may hold only one wire per (source, target) pair")

        # Slots: inputs 0 ... n_in - 1, then the computing nodes in evaluation order.
        slot = {i: i for i in range(n_in)}
        for k, n in enumerate(computing):
            slot[n] = n_in + k
        for s, t in zip(src, tgt, strict=True):
            if t < n_in or t not in slot:
                raise ValueError(f"wire {s} -> {t}: the target must be a computing node")
            if s not in slot:
                raise ValueError(f"wire {s} -> {t}: the source {s} does not exist")
            if slot[s] >= slot[t]:
                raise ValueError(
                    f"wire {s} -> {t}: node {s} must come before node {t} in the evaluation order"
                )

        # Depth: 0 for inputs, 1 + the largest depth among a node's sources (1 if none).
        n_nodes = n_in + len(computing)
        depth = [0] * n_nodes
        incoming: list[list[int]] = [[] for _ in range(n_nodes)]
        for s, t in zip(src, tgt, strict=True):
            incoming[slot[t]].append(slot[s])
        for k in range(n_in, n_nodes):
            depth[k] = 1 + max((depth[j] for j in incoming[k]), default=0)

        self.n_inputs = n_in
        self.n_outputs = n_out
        self.nodes: tuple[int, ...] = computing
        self.biases = _read_only(bias)
        self.activations: tuple[str, ...] = acts
        self.sources: tuple[int, ...] = src
        self.targets: tuple[int, ...] = tgt
        self.weights = _read_only(w)
        self.node_ids: tuple[int, ...] = tuple(range(n_in)) + computing
        self.depths: tuple[int, ...] = tuple(depth)
        self._slot = slot
        self._edge_src = np.array([slot[s] for s in src], dtype=np.intp)
        self._edge_tgt = np.array([slot[t] for t in tgt], dtype=np.intp)
        self._plans: dict[int, _Plan] = {}

    # ----------------------------------------------------------------------- properties

    @property
    def output_ids(self) -> tuple[int, ...]:
        """n_in ... n_in + n_out - 1."""
        return tuple(range(self.n_inputs, self.n_inputs + self.n_outputs))

    @property
    def n_nodes(self) -> int:
        """Every node: the inputs and the computing nodes."""
        return len(self.node_ids)

    @property
    def n_wires(self) -> int:
        """Number of wires (each carries a signal)."""
        return len(self.sources)

    @property
    def n_parameters(self) -> int:
        """P = wires + computing nodes: one weight per wire and one bias per computing node."""
        return self.n_wires + len(self.nodes)

    @property
    def max_depth(self) -> int:
        """The largest depth: how many rounds of computing one forward pass needs."""
        return max(self.depths)

    def depth(self, node_id: int) -> int:
        """Depth of node ``node_id`` (0 for an input); ``KeyError`` for an unknown id."""
        return self.depths[self.slot(node_id)]

    def slot(self, node_id: int) -> int:
        """Position of ``node_id`` in ``node_ids`` (and in a trace's ``values``)."""
        try:
            return self._slot[node_id]
        except KeyError:
            raise KeyError(f"no node with id {node_id}") from None

    def __repr__(self) -> str:
        return (
            f"DagNetwork({self.n_inputs} inputs, {self.n_outputs} outputs, "
            f"{len(self.nodes) - self.n_outputs} hidden, {self.n_wires} wires, "
            f"depth {self.max_depth})"
        )

    def _plan(self, copies: int) -> "_Plan":
        """The evaluation plan for ``copies`` copies of this network side by side (cached: the
        network never changes)."""
        if copies not in self._plans:
            if len(self._plans) >= 8:
                self._plans.clear()
            self._plans[copies] = _Plan([self] * copies)
        return self._plans[copies]


# ------------------------------------------------------------------------------- the trace


@dataclass(frozen=True)
class DagTrace:
    """Every intermediate value of one DAG forward pass (this module's ``ForwardTrace``).

    ``node_ids`` lists the nodes: the inputs 0 ... n_in - 1, then the computing nodes in
    evaluation order. ``values[..., k]`` is the output a of node ``node_ids[k]`` (for an input,
    the observation); ``weighted_sums[..., k]`` is the weighted sum z of the computing node
    ``node_ids[n_inputs + k]``. For one observation the arrays are 1-D; for a batch of N they
    have a leading dimension N, as in ``ForwardTrace``.
    """

    node_ids: tuple[int, ...]
    n_inputs: int
    n_outputs: int
    values: Array
    weighted_sums: Array

    def _index(self, node_id: int) -> int:
        try:
            return self.node_ids.index(node_id)
        except ValueError:
            raise KeyError(f"no node with id {node_id}") from None

    @property
    def output(self) -> Array:
        """The network's output: the output nodes' values in id order, shape (n_out,) or
        (N, n_out)."""
        idx = [self._index(o) for o in range(self.n_inputs, self.n_inputs + self.n_outputs)]
        return self.values[..., idx]

    def value(self, node_id: int) -> Array:
        """a of node ``node_id`` (a number, or one per observation in a batch)."""
        return self.values[..., self._index(node_id)]

    def weighted_sum(self, node_id: int) -> Array:
        """z of the computing node ``node_id``; ``KeyError`` for an input (inputs have no z)."""
        k = self._index(node_id)
        if k < self.n_inputs:
            raise KeyError(f"node {node_id} is an input; inputs have no weighted sum")
        return self.weighted_sums[..., k - self.n_inputs]


# ---------------------------------------------------------------------- the evaluation plan


@dataclass(frozen=True)
class _Level:
    """Everything one depth needs: the slots of its nodes, their biases and activation groups,
    and its wires as (source slot, position of the target among this level's nodes, weight)."""

    slots: NDArray[np.intp]
    biases: Array
    groups: tuple[tuple[Activation, NDArray[np.intp] | None], ...]
    sources: NDArray[np.intp]
    targets: NDArray[np.intp]
    weights: Array


class _Plan:
    """N networks laid side by side in one array of slots, split into depth levels.

    Network i's slots are its own slots plus ``offsets[i]``, the number of nodes of the networks
    before it. Inside a level the nodes and wires keep the networks' order (network 0 first, each
    network's wires in their given order), so every node adds its products in the same order as
    when its network is evaluated alone.
    """

    def __init__(self, networks: Sequence[DagNetwork]) -> None:
        sizes = np.array([net.n_nodes for net in networks], dtype=np.intp)
        offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.intp)
        self.size = int(sizes.sum())
        self.offsets = offsets
        n_in, n_out = networks[0].n_inputs, networks[0].n_outputs
        self.input_slots = offsets[:, None] + np.arange(n_in, dtype=np.intp)
        self.output_slots = np.array(
            [
                [off + net.slot(o) for o in net.output_ids]
                for off, net in zip(offsets, networks, strict=True)
            ],
            dtype=np.intp,
        ).reshape(len(networks), n_out)

        names = sorted({a for net in networks for a in net.activations})
        node_slot, node_depth, node_bias, node_act = [], [], [], []
        edge_src, edge_tgt, edge_w = [], [], []
        for off, net in zip(offsets, networks, strict=True):
            node_slot.append(off + np.arange(net.n_inputs, net.n_nodes, dtype=np.intp))
            node_depth.append(np.array(net.depths[net.n_inputs :], dtype=np.intp))
            node_bias.append(net.biases)
            node_act.append(np.array([names.index(a) for a in net.activations], dtype=np.intp))
            edge_src.append(off + net._edge_src)
            edge_tgt.append(off + net._edge_tgt)
            edge_w.append(net.weights)
        slots = np.concatenate(node_slot)
        depths = np.concatenate(node_depth)
        biases = np.concatenate(node_bias)
        acts = np.concatenate(node_act)
        src = np.concatenate(edge_src)
        tgt = np.concatenate(edge_tgt)
        w = np.concatenate(edge_w)
        depth_of_slot = np.zeros(self.size, dtype=np.intp)
        depth_of_slot[slots] = depths
        edge_depth = depth_of_slot[tgt]

        position = np.full(self.size, -1, dtype=np.intp)
        levels = []
        for d in range(1, int(depths.max()) + 1):
            at_d = depths == d
            level_slots = slots[at_d]
            position[level_slots] = np.arange(len(level_slots), dtype=np.intp)
            on_d = edge_depth == d
            level_acts = acts[at_d]
            present = np.unique(level_acts)
            if len(present) == 1:
                groups = ((get_activation(names[present[0]]), None),)
            else:
                groups = tuple(
                    (get_activation(names[k]), np.flatnonzero(level_acts == k)) for k in present
                )
            levels.append(
                _Level(level_slots, biases[at_d], groups, src[on_d], position[tgt[on_d]], w[on_d])
            )
        self.levels = tuple(levels)

    def run(self, observations: Array) -> tuple[Array, Array]:
        """Every slot's value a and weighted sum z (0 for inputs), for one observation row per
        network: ``observations`` has shape (N, n_in)."""
        values = np.zeros(self.size)
        sums = np.zeros(self.size)
        values[self.input_slots] = observations
        for lv in self.levels:
            # gather the sources, multiply by the weights, scatter-add into the targets
            products = values[lv.sources] * lv.weights
            z = np.bincount(lv.targets, weights=products, minlength=len(lv.slots)) + lv.biases
            if lv.groups[0][1] is None:
                a = lv.groups[0][0](z)
            else:
                a = np.empty_like(z)
                for fn, where in lv.groups:
                    a[where] = fn(z[where])
            values[lv.slots] = a
            sums[lv.slots] = z
        return values, sums


def _observations(obs: ArrayLike, n_inputs: int) -> tuple[Array, bool]:
    """Observations as an (N, n_inputs) float array, and whether a single row was given."""
    a = np.asarray(obs, dtype=np.float64)
    if a.ndim not in (1, 2) or a.shape[-1] != n_inputs:
        raise ValueError(
            f"expected observations of shape ({n_inputs},) or (N, {n_inputs}), got {a.shape}"
        )
    return (a.reshape(1, -1), True) if a.ndim == 1 else (a, False)


# ---------------------------------------------------------------- one network, N observations


def dag_forward(network: DagNetwork, observations: ArrayLike) -> DagTrace:
    """Run ``observations`` through ``network`` and return the full trace.

    ``observations`` has shape (n_inputs,) for one example or (N, n_inputs) for N at once; the
    trace's arrays then have shape (n_nodes,) / (n_computing,) or (N, n_nodes) / (N, n_computing).
    Raises ``ValueError`` if the last dimension is not ``network.n_inputs``.
    """
    obs, single = _observations(observations, network.n_inputs)
    n = len(obs)
    values, sums = network._plan(n).run(obs)
    values = values.reshape(n, network.n_nodes)
    sums = sums.reshape(n, network.n_nodes)[:, network.n_inputs :]
    if single:
        values, sums = values[0], sums[0]
    return DagTrace(network.node_ids, network.n_inputs, network.n_outputs, values, sums)


def dag_predict(network: DagNetwork, observations: ArrayLike) -> Array:
    """The network's output only (``dag_forward(...).output``)."""
    return dag_forward(network, observations).output


# ----------------------------------------------------------------- N networks, one row each


@dataclass(frozen=True)
class DagPopulationTrace:
    """The result of a population pass: ``output`` (N, n_out), row i from network i, and
    :meth:`car` to cut out one network's full trace."""

    networks: tuple[DagNetwork, ...]
    offsets: NDArray[np.intp]
    output: Array
    values: Array
    weighted_sums: Array

    def car(self, index: int) -> DagTrace:
        """Network ``index``'s trace (1-D arrays), as ``dag_forward`` would give for its row."""
        if not 0 <= index < len(self.networks):
            raise IndexError(f"car {index} out of range for {len(self.networks)} networks")
        net, off = self.networks[index], int(self.offsets[index])
        return DagTrace(
            net.node_ids,
            net.n_inputs,
            net.n_outputs,
            self.values[off : off + net.n_nodes].copy(),
            self.weighted_sums[off + net.n_inputs : off + net.n_nodes].copy(),
        )


class DagPopulation:
    """N DAG networks, each of its own shape, evaluated together: car i is driven by network i.

    All networks need the same number of inputs and outputs. The side-by-side plan is built once
    here, so build a population once per generation and call :meth:`forward` or :meth:`predict`
    at every step.
    """

    def __init__(self, networks: Sequence[DagNetwork]) -> None:
        nets = tuple(networks)
        if not nets:
            raise ValueError("a population needs at least one network")
        if not all(isinstance(n, DagNetwork) for n in nets):
            raise TypeError("a DagPopulation holds DagNetwork objects")
        first = nets[0]
        for net in nets:
            if (net.n_inputs, net.n_outputs) != (first.n_inputs, first.n_outputs):
                raise ValueError("all networks in a population need the same inputs and outputs")
        self.networks = nets
        self.n_inputs = first.n_inputs
        self.n_outputs = first.n_outputs
        self._plan = _Plan(nets)

    @property
    def size(self) -> int:
        """N, the number of networks."""
        return len(self.networks)

    def _run(self, observations: ArrayLike) -> tuple[Array, Array]:
        obs = np.asarray(observations, dtype=np.float64)
        want = (self.size, self.n_inputs)
        if obs.shape != want:
            raise ValueError(f"expected observations of shape {want}, got {obs.shape}")
        return self._plan.run(obs)

    def forward(self, observations: ArrayLike) -> DagPopulationTrace:
        """Give row i of ``observations`` (shape (N, n_inputs)) to network i; the full trace."""
        values, sums = self._run(observations)
        return DagPopulationTrace(
            self.networks, self._plan.offsets, values[self._plan.output_slots], values, sums
        )

    def predict(self, observations: ArrayLike) -> Array:
        """The outputs only, shape (N, n_outputs); row i from network i."""
        values, _ = self._run(observations)
        return values[self._plan.output_slots]
