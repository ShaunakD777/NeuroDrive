"""The NEAT genome: node genes and connection genes that describe a network's structure.

The GA's genome (``learn/evolution/genome.py``) is a flat list of 434 weights for a network whose
shape never changes. A NEAT genome describes the shape too, as two lists of genes:

* a **node gene** for every node that computes something (hidden nodes and outputs): its id,
  its kind, its bias b and its activation f. Inputs have no gene; their ids are 0 ... n_in - 1.
* a **connection gene** for every wire: its innovation number, the source node, the target
  node, its weight w and whether it is enabled (switched on).

The network a genome builds (9B.2) computes, for each computing node j in a feed-forward order,
z_j = sum of w * a_source over its enabled incoming wires, plus b_j, and a_j = f_j(z_j), the
same rule as a layer of ``core/nn`` (z = W a + b) but node by node. Disabled wires stay in the
genome (crossover may switch them back on, 9B.3) but carry no signal.

Rules of a valid genome (ADR-076), checked whenever one is built:

1. one output gene for each output id n_in ... n_in + n_out - 1; every other node gene is a
   hidden node with an id of n_in + n_out or more; ids are unique;
2. activations are names ``core/activations`` knows; biases and weights are finite;
3. innovation numbers are unique whole numbers >= 0, and (source, target) pairs are unique;
4. both ends of a wire exist; the source is an input or a hidden node (outputs are pure sinks),
   the target a hidden node or an output (inputs are pure sources);
5. the wires, **disabled ones included**, form no cycle, so the network is a DAG (directed
   acyclic graph) and switching a wire back on can never create a cycle.

The cycle check is Kahn's algorithm: repeatedly take a node none of whose incoming wires comes
from a node not yet taken (smallest id first, so the order is deterministic). If every node is
taken, the order in which they were taken is a *topological order*: each node comes after every
node that feeds it, the order the forward pass (9B.2) evaluates them in. If some are never
taken, they lie on a cycle.

Parameter count (the network's size, for Study S8b): P = enabled wires + hidden nodes + n_out,
one weight per enabled wire and one bias per computing node. The 7 x 2 starting genome has
14 + 0 + 2 = 16 (the fixed [7, 16, 16, 2] network has 434).

Alignment (``align``): two genomes are lined up by innovation number. A number both have is
*matching*. A number only one has is *excess* if it is larger than every number the other has
(or the other has no wires), otherwise *disjoint*. Crossover (9B.3) and the distance between
genomes (9B.4) are built on it.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from neurodrive.core.activations import get_activation
from neurodrive.core.rng import Rng
from neurodrive.learn.evolution.neat.innovation import InnovationTracker

GENOME_VERSION = 1
NodeKind = Literal["hidden", "output"]
AlignKind = Literal["matching", "disjoint", "excess"]
DEFAULT_HIDDEN_ACTIVATION = "tanh"
DEFAULT_OUTPUT_ACTIVATION = "tanh"


def _whole(value: object, what: str) -> int:
    """``value`` as a Python int, rejecting bools, floats and other types."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{what} must be a whole number, got {value!r}")
    return int(value)


def _finite(value: object, what: str) -> float:
    """``value`` as a Python float, rejecting bools, non-numbers, infinities and NaN."""
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise TypeError(f"{what} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class NodeGene:
    """A node that computes: ``id``, ``kind`` ("hidden" or "output"), its bias b and the name of
    its activation f (a_j = f(z_j))."""

    id: int
    kind: NodeKind
    bias: float = 0.0
    activation: str = DEFAULT_HIDDEN_ACTIVATION

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _whole(self.id, "node id"))
        if self.kind not in ("hidden", "output"):
            raise ValueError(f"node kind must be 'hidden' or 'output', got {self.kind!r}")
        object.__setattr__(self, "bias", _finite(self.bias, f"bias of node {self.id}"))
        get_activation(self.activation)  # raises ValueError for an unknown name


@dataclass(frozen=True)
class ConnectionGene:
    """A wire ``source`` -> ``target`` with weight w, its ``innovation`` number, and whether it is
    ``enabled`` (a disabled wire stays in the genome but carries no signal)."""

    innovation: int
    source: int
    target: int
    weight: float
    enabled: bool = True

    def __post_init__(self) -> None:
        for name in ("innovation", "source", "target"):
            object.__setattr__(self, name, _whole(getattr(self, name), name))
        if self.innovation < 0:
            raise ValueError(f"innovation must be >= 0, got {self.innovation}")
        object.__setattr__(
            self, "weight", _finite(self.weight, f"weight of connection {self.innovation}")
        )
        if not isinstance(self.enabled, bool):
            raise TypeError(f"enabled must be True or False, got {self.enabled!r}")


@dataclass(frozen=True)
class Genome:
    """One NEAT individual: ``n_inputs`` inputs, ``n_outputs`` outputs, its node genes (hidden
    and output nodes) and its connection genes.

    The genes may be given in any order; they are stored as tuples sorted by node id and by
    innovation number. Construction checks every rule in the module docstring and raises
    ``ValueError`` (or ``TypeError``) on the first one broken. The genome is immutable: mutation
    and crossover (9B.3) build new genomes.
    """

    n_inputs: int
    n_outputs: int
    nodes: tuple[NodeGene, ...]
    connections: tuple[ConnectionGene, ...]
    order: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        n_in = _whole(self.n_inputs, "n_inputs")
        n_out = _whole(self.n_outputs, "n_outputs")
        object.__setattr__(self, "n_inputs", n_in)
        object.__setattr__(self, "n_outputs", n_out)
        if n_in < 1 or n_out < 1:
            raise ValueError("a network needs at least one input and one output")
        given_nodes, given_conns = tuple(self.nodes), tuple(self.connections)
        if not all(isinstance(g, NodeGene) for g in given_nodes):
            raise TypeError("nodes must be NodeGene objects")
        if not all(isinstance(g, ConnectionGene) for g in given_conns):
            raise TypeError("connections must be ConnectionGene objects")
        nodes = tuple(sorted(given_nodes, key=lambda g: g.id))
        conns = tuple(sorted(given_conns, key=lambda g: g.innovation))
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "connections", conns)

        # Rule 1: the output genes, then hidden genes above the outputs, ids unique.
        ids = [g.id for g in nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("node ids must be unique")
        outputs = list(range(n_in, n_in + n_out))
        if [g.id for g in nodes if g.kind == "output"] != outputs:
            raise ValueError(f"need exactly one output gene for each output id {outputs}")
        for g in nodes:
            if g.kind == "hidden" and g.id < n_in + n_out:
                raise ValueError(f"hidden node {g.id} must have an id of {n_in + n_out} or more")

        # Rules 3 and 4: unique numbers and pairs, ends that exist, sources and targets.
        computing = set(ids)
        hidden = {g.id for g in nodes if g.kind == "hidden"}
        innovations = [g.innovation for g in conns]
        if len(set(innovations)) != len(innovations):
            raise ValueError("innovation numbers must be unique within a genome")
        pairs = [(g.source, g.target) for g in conns]
        if len(set(pairs)) != len(pairs):
            raise ValueError("a genome may hold only one wire per (source, target) pair")
        for g in conns:
            if not (0 <= g.source < n_in or g.source in hidden):
                raise ValueError(
                    f"connection {g.innovation}: source {g.source} must be an input or hidden node"
                )
            if g.target not in computing:
                raise ValueError(
                    f"connection {g.innovation}: target {g.target} must be a hidden or output node"
                )

        # Rule 5: no cycle among all wires (disabled ones included); keep the order.
        order = _topological_order(nodes, conns)
        if order is None:
            raise ValueError("the connections form a cycle; a genome must be feed-forward")
        object.__setattr__(self, "order", order)

    # ------------------------------------------------------------------------------ ids

    @property
    def input_ids(self) -> tuple[int, ...]:
        """0 ... n_in - 1."""
        return tuple(range(self.n_inputs))

    @property
    def output_ids(self) -> tuple[int, ...]:
        """n_in ... n_in + n_out - 1."""
        return tuple(range(self.n_inputs, self.n_inputs + self.n_outputs))

    @property
    def hidden_ids(self) -> tuple[int, ...]:
        """The hidden nodes' ids in increasing order."""
        return tuple(g.id for g in self.nodes if g.kind == "hidden")

    @property
    def node_ids(self) -> tuple[int, ...]:
        """Every node id: the inputs, then the computing nodes in increasing order."""
        return self.input_ids + tuple(g.id for g in self.nodes)

    # -------------------------------------------------------------------------- counts

    @property
    def n_hidden(self) -> int:
        """Number of hidden nodes."""
        return sum(1 for g in self.nodes if g.kind == "hidden")

    @property
    def n_enabled(self) -> int:
        """Number of enabled wires."""
        return sum(1 for g in self.connections if g.enabled)

    @property
    def n_parameters(self) -> int:
        """P = enabled wires + hidden nodes + outputs: one weight per enabled wire and one bias
        per computing node."""
        return self.n_enabled + len(self.nodes)

    @property
    def max_innovation(self) -> int | None:
        """The largest innovation number in the genome (``None`` when it has no wires)."""
        return self.connections[-1].innovation if self.connections else None

    # -------------------------------------------------------------------------- lookups

    def node(self, node_id: int) -> NodeGene:
        """The node gene with id ``node_id`` (``KeyError`` if there is none; inputs have none)."""
        for g in self.nodes:
            if g.id == node_id:
                return g
        raise KeyError(f"no node gene with id {node_id}")

    def connection(self, innovation: int) -> ConnectionGene:
        """The connection gene with this innovation number (``KeyError`` if absent)."""
        for g in self.connections:
            if g.innovation == innovation:
                return g
        raise KeyError(f"no connection gene with innovation {innovation}")

    def has_connection(self, source: int, target: int) -> bool:
        """True when the genome already has a wire ``source`` -> ``target`` (enabled or not)."""
        return any(g.source == source and g.target == target for g in self.connections)

    def creates_cycle(self, source: int, target: int) -> bool:
        """True when adding a wire ``source`` -> ``target`` would close a cycle: exactly when
        ``source`` can already be reached from ``target`` along the genome's wires (disabled ones
        included, rule 5), or the two are the same node. Walks forward from ``target``."""
        if source == target:
            return True
        successors: dict[int, list[int]] = {}
        for g in self.connections:
            successors.setdefault(g.source, []).append(g.target)
        seen, stack = {target}, [target]
        while stack:
            for nxt in successors.get(stack.pop(), []):
                if nxt == source:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False


def _topological_order(
    nodes: tuple[NodeGene, ...], conns: tuple[ConnectionGene, ...]
) -> tuple[int, ...] | None:
    """Kahn's algorithm over the computing nodes: the order in which they can be evaluated, each
    after every node that feeds it, smallest id first among the ready ones; ``None`` if the
    wires (all of them, disabled ones included) form a cycle. Inputs are always ready."""
    waiting = {g.id: 0 for g in nodes}  # incoming wires from computing nodes not yet taken
    successors: dict[int, list[int]] = {}
    for g in conns:
        if g.source in waiting:
            waiting[g.target] += 1
            successors.setdefault(g.source, []).append(g.target)
    ready = sorted(n for n, k in waiting.items() if k == 0)
    order: list[int] = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for nxt in successors.get(node, []):
            waiting[nxt] -= 1
            if waiting[nxt] == 0:
                ready.append(nxt)
                ready.sort()
    return tuple(order) if len(order) == len(nodes) else None


# ----------------------------------------------------------------------- the starting genome


def minimal_genome(
    tracker: InnovationTracker,
    rng: Rng,
    weight_limit: float | None = None,
    output_activation: str = DEFAULT_OUTPUT_ACTIVATION,
) -> Genome:
    """NEAT's minimal start: every input wired to every output, no hidden nodes.

    Wire k = i * n_out + j runs from input i to output j; its innovation number comes from
    ``tracker`` (with a fresh tracker it is k itself). The n_in * n_out weights are drawn in one
    call, evenly from [-a, a], with a = ``weight_limit`` or, by default, Xavier's
    a = sqrt(6 / (n_in + n_out)) (0.8165 for 7 inputs and 2 outputs); biases are 0. The same
    generator state always gives the same genome.
    """
    n_in, n_out = tracker.n_inputs, tracker.n_outputs
    a = math.sqrt(6.0 / (n_in + n_out)) if weight_limit is None else weight_limit
    if not (math.isfinite(a) and a >= 0):
        raise ValueError(f"weight_limit must be finite and >= 0, got {weight_limit!r}")
    weights = rng.uniform(-a, a, size=n_in * n_out)
    conns = []
    for i in range(n_in):
        for j in range(n_out):
            target = n_in + j
            conns.append(
                ConnectionGene(
                    tracker.connection(i, target), i, target, float(weights[i * n_out + j])
                )
            )
    nodes = [NodeGene(n_in + j, "output", 0.0, output_activation) for j in range(n_out)]
    return Genome(n_in, n_out, tuple(nodes), tuple(conns))


# ---------------------------------------------------------------------------------- alignment


@dataclass(frozen=True)
class AlignedGene:
    """One innovation number of an alignment: the gene in genome A and in genome B (``None``
    where the genome lacks it), and whether it is matching, disjoint or excess."""

    innovation: int
    a: ConnectionGene | None
    b: ConnectionGene | None
    kind: AlignKind


@dataclass(frozen=True)
class Alignment:
    """Two genomes lined up by innovation number, in increasing order (``genes``), with counts."""

    genes: tuple[AlignedGene, ...]

    def _count(self, kind: AlignKind, side: str | None = None) -> int:
        return sum(
            1
            for g in self.genes
            if g.kind == kind and (side is None or getattr(g, side) is not None)
        )

    @property
    def n_matching(self) -> int:
        """Number of innovation numbers both genomes have."""
        return self._count("matching")

    @property
    def n_disjoint(self) -> int:
        """Number of disjoint genes, in A and B together."""
        return self._count("disjoint")

    @property
    def n_excess(self) -> int:
        """Number of excess genes, in A and B together (only one genome can have any)."""
        return self._count("excess")

    def innovations(self, kind: AlignKind, side: Literal["a", "b"] | None = None) -> list[int]:
        """The innovation numbers of one kind, optionally only those genome ``side`` holds."""
        return [
            g.innovation
            for g in self.genes
            if g.kind == kind and (side is None or getattr(g, side) is not None)
        ]


def align(a: Genome, b: Genome) -> Alignment:
    """Line up genomes A and B by innovation number.

    Steps: (1) take the union of both genomes' innovation numbers in increasing order; (2) a
    number in both is matching; a number only in one genome is excess if it is larger than the
    other genome's largest number (or the other has no wires), otherwise disjoint.
    """
    in_a = {g.innovation: g for g in a.connections}
    in_b = {g.innovation: g for g in b.connections}
    max_a, max_b = a.max_innovation, b.max_innovation
    genes = []
    for number in sorted(in_a.keys() | in_b.keys()):
        ga, gb = in_a.get(number), in_b.get(number)
        if ga is not None and gb is not None:
            kind: AlignKind = "matching"
        else:
            other_max = max_b if ga is not None else max_a
            kind = "excess" if other_max is None or number > other_max else "disjoint"
        genes.append(AlignedGene(number, ga, gb, kind))
    return Alignment(tuple(genes))


# ------------------------------------------------------------------------ dictionary form


def genome_to_dict(genome: Genome) -> dict[str, Any]:
    """The genome as JSON-friendly lists and numbers (genome v1). Floats are written exactly
    (Python's JSON writes the shortest text that reads back to the same float)."""
    return {
        "version": GENOME_VERSION,
        "n_inputs": genome.n_inputs,
        "n_outputs": genome.n_outputs,
        "nodes": [
            {"id": g.id, "kind": g.kind, "bias": g.bias, "activation": g.activation}
            for g in genome.nodes
        ],
        "connections": [
            {
                "innovation": g.innovation,
                "source": g.source,
                "target": g.target,
                "weight": g.weight,
                "enabled": g.enabled,
            }
            for g in genome.connections
        ],
    }


def genome_from_dict(data: dict[str, Any]) -> Genome:
    """Rebuild a genome from ``genome_to_dict``; every rule is checked again. Raises
    ``ValueError`` for another version."""
    if data.get("version") != GENOME_VERSION:
        raise ValueError(f"unknown genome version {data.get('version')!r}")
    nodes: Iterable[NodeGene] = (
        NodeGene(d["id"], d["kind"], d["bias"], d["activation"]) for d in data["nodes"]
    )
    conns: Iterable[ConnectionGene] = (
        ConnectionGene(d["innovation"], d["source"], d["target"], d["weight"], d["enabled"])
        for d in data["connections"]
    )
    return Genome(data["n_inputs"], data["n_outputs"], tuple(nodes), tuple(conns))
