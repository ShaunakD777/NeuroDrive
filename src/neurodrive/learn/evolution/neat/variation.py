"""NEAT variation (task 9B.3): weight mutation, the two structural mutations, and crossover.

The GA's variation (``learn/evolution/variation.py``) can only change numbers, because its
network's shape is fixed. NEAT has two kinds of mutation: *weight* mutation changes numbers, and
*structural* mutation changes the shape, by splitting a wire with a new hidden node (add node) or
by joining two nodes that were not joined (add connection). Networks start minimal and only grow
through structural mutations (*complexification*). Crossover lines two parents up by innovation
number (``genome.align``), so genes that describe the same structure are mixed with each other.
Every operator builds a new immutable ``Genome`` (all rules of task 9B.1 are checked again) and
returns, next to it, a record of what happened, as the GA's ``MutationResult`` and
``CrossoverResult`` do. Nothing changes its inputs except the ``InnovationTracker``, which learns
the new structure (ADR-078).

Symbols. A genome's *genes* here are its connection genes (weight w, innovation order) followed by
its node genes (bias b, id order); K is their number. p_perturb, p_replace: the weight mutation's
perturbation and replacement rates; sigma: the nudge strength; a: the weight limit (fresh values
lie in [-a, a]; by default Xavier's a = sqrt(6 / (n_in + n_out)), the starting weights' range);
p_node, p_conn: the add-node and add-connection rates; p_disable: crossover's rate for keeping a
gene switched off. u, r, c, d, v: uniform random numbers in [0, 1); z: a standard normal one.

Weight mutation, for every gene k (weights of disabled wires and biases included):

    w' = w + sigma * z_k         if u_k < p_perturb            (perturbed)
    w' = a * (2 r_k - 1)         if u_k >= 1 - p_replace       (replaced)
    w' = w                       otherwise.

Every gene draws its u, z and r whatever the rates are, so with the same generator a higher
p_perturb only adds perturbed genes and a higher p_replace only adds replaced genes (perturbation
uses the bottom of [0, 1), replacement the top): the masks nest, as in the GA.

Add node: choose one enabled wire s -> t (weight w) uniformly, switch it off, and add the hidden
node h the tracker gives for that split (bias 0, tanh), a wire s -> h with weight 1 and a wire
h -> t with weight w. Node t then receives w * tanh(a_s) instead of w * a_s: its weighted sum
changes by w * (tanh(a_s) - a_s), at most |w| |a_s|^3 / 3 in size, so the network behaves almost
as before and the new node can be tuned later.

Add connection: the candidates are every pair (s, t) with s an input or hidden node, t a hidden
or output node, s != t, no wire s -> t in the genome yet (enabled or not), and s not reachable
from t (otherwise the wire would close a cycle). They are listed in (source, target) order and
one is chosen uniformly, index floor(c * n); its weight is a * (2 r - 1).

Crossover of parents A and B with fitness f_A and f_B: F is the fitter (A when f_A >= f_B) and O
the other. The child has exactly F's connection and node genes, so it is always a valid DAG (its
wires are F's, and switching a wire on can never close a cycle, rule 5 of 9B.1). A matching gene
(both parents hold it) takes its weight from A when its coin u < 0.5, else from B; a disjoint or
excess gene comes from F. Any child gene is switched off with probability p_disable (d <
p_disable) if either parent's copy is off, and on otherwise. A node gene both parents hold takes
its bias and activation from A when its coin v < 0.5, else from B.

Worked example (weight mutation; the Brief's example 1): wires w = 0.8 and -0.4, output bias 0,
p_perturb 0.8, p_replace 0.1, sigma 0.1, a 1, u = (0.95, 0.50, 0.85), z = (0.3, 1.2, -0.7),
r = (0.75, 0.10, 0.90): the first weight is replaced by 1 * (2 * 0.75 - 1) = 0.5, the second
perturbed to -0.4 + 0.1 * 1.2 = -0.28, the bias stays 0.
"""

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from neurodrive.core.rng import Rng
from neurodrive.learn.evolution.neat.genome import (
    DEFAULT_HIDDEN_ACTIVATION,
    ConnectionGene,
    Genome,
    NodeGene,
    align,
)
from neurodrive.learn.evolution.neat.innovation import InnovationTracker, Split

# --------------------------------------------------------------------------------- settings


def _rate(value: float, name: str) -> float:
    """A probability, checked: a number between 0 and 1."""
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise TypeError(f"{name} must be a number between 0 and 1, got {value!r}")
    v = float(value)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}")
    return v


def _non_negative(value: float, name: str) -> float:
    """A finite number >= 0, checked."""
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise TypeError(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not (math.isfinite(v) and v >= 0):
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return v


@dataclass(frozen=True)
class MutationSettings:
    """The rates and sizes of NEAT's mutations (defaults close to the NEAT paper and neat-python).

    ``perturb_rate`` (p_perturb) and ``replace_rate`` (p_replace) are per gene, with
    p_perturb + p_replace <= 1; ``strength`` is sigma; ``weight_limit`` is a (``None``: Xavier's
    sqrt(6 / (n_in + n_out)) of the genome being mutated); ``add_node_rate`` (p_node) and
    ``add_connection_rate`` (p_conn) are per genome.
    """

    perturb_rate: float = 0.8
    replace_rate: float = 0.1
    strength: float = 0.1
    weight_limit: float | None = None
    add_node_rate: float = 0.03
    add_connection_rate: float = 0.05

    def __post_init__(self) -> None:
        for name in ("perturb_rate", "replace_rate", "add_node_rate", "add_connection_rate"):
            object.__setattr__(self, name, _rate(getattr(self, name), name))
        if self.perturb_rate + self.replace_rate > 1.0 + 1e-12:
            raise ValueError("perturb_rate + replace_rate must be at most 1")
        object.__setattr__(self, "strength", _non_negative(self.strength, "strength"))
        if self.weight_limit is not None:
            object.__setattr__(
                self, "weight_limit", _non_negative(self.weight_limit, "weight_limit")
            )

    def limit_for(self, genome: Genome) -> float:
        """The weight limit a for ``genome``: the setting, or Xavier's sqrt(6 / (n_in + n_out))."""
        if self.weight_limit is not None:
            return self.weight_limit
        return math.sqrt(6.0 / (genome.n_inputs + genome.n_outputs))


def _rebuild(genome: Genome, nodes: list[NodeGene], conns: list[ConnectionGene]) -> Genome:
    """A new genome with the same input and output counts (all rules checked again)."""
    return Genome(genome.n_inputs, genome.n_outputs, tuple(nodes), tuple(conns))


# ---------------------------------------------------------------------------- weight mutation


@dataclass(frozen=True)
class WeightMutation:
    """The genome after weight mutation and which genes changed: the innovation numbers of the
    perturbed and replaced connection genes and the ids of the perturbed and replaced node genes
    (with sigma = 0 a perturbed gene keeps its value but still counts as perturbed)."""

    genome: Genome
    perturbed_connections: tuple[int, ...]
    replaced_connections: tuple[int, ...]
    perturbed_nodes: tuple[int, ...]
    replaced_nodes: tuple[int, ...]


def mutate_weights(
    genome: Genome, rng: Rng, settings: MutationSettings | None = None
) -> WeightMutation:
    """Weight mutation of every weight and bias (the module docstring's rule).

    1. K = connection genes (innovation order) + node genes (id order).
    2. Draw u = K uniform numbers, then z = K standard normal numbers, then r = K uniform numbers.
    3. Gene k is perturbed (w + sigma z_k) if u_k < p_perturb, replaced (a (2 r_k - 1)) if
       u_k >= 1 - p_replace, and copied otherwise.
    """
    s = settings or MutationSettings()
    a = s.limit_for(genome)
    n_conn = len(genome.connections)
    k = n_conn + len(genome.nodes)
    u = rng.random(k)
    z = rng.standard_normal(k)
    r = rng.random(k)
    perturbed = u < s.perturb_rate
    replaced = u >= 1.0 - s.replace_rate
    old = np.array(
        [g.weight for g in genome.connections] + [g.bias for g in genome.nodes], dtype=np.float64
    )
    new = np.where(perturbed, old + s.strength * z, np.where(replaced, a * (2.0 * r - 1.0), old))
    conns = [replace(g, weight=float(new[i])) for i, g in enumerate(genome.connections)]
    nodes = [replace(g, bias=float(new[n_conn + i])) for i, g in enumerate(genome.nodes)]
    return WeightMutation(
        genome=_rebuild(genome, nodes, conns),
        perturbed_connections=tuple(
            g.innovation for i, g in enumerate(genome.connections) if perturbed[i]
        ),
        replaced_connections=tuple(
            g.innovation for i, g in enumerate(genome.connections) if replaced[i]
        ),
        perturbed_nodes=tuple(g.id for i, g in enumerate(genome.nodes) if perturbed[n_conn + i]),
        replaced_nodes=tuple(g.id for i, g in enumerate(genome.nodes) if replaced[n_conn + i]),
    )


# ----------------------------------------------------------------------- structural mutations


def _pick(c: float, n: int) -> int:
    """Index floor(c * n) of a uniform choice among n items (c in [0, 1)), kept below n."""
    return min(int(c * n), n - 1)


def split_node(genome: Genome, innovation: int, tracker: InnovationTracker) -> tuple[Genome, Split]:
    """Split the enabled wire ``innovation`` (s -> t, weight w): switch it off, add the hidden node
    h the tracker gives (bias 0, tanh), s -> h with weight 1 and h -> t with weight w."""
    old = genome.connection(innovation)
    if not old.enabled:
        raise ValueError(f"connection {innovation} is disabled; only an enabled wire is split")
    split = tracker.split(innovation, genome.node_ids)
    conns = [
        replace(g, enabled=False) if g.innovation == innovation else g for g in genome.connections
    ]
    conns.append(ConnectionGene(split.incoming, old.source, split.node, 1.0))
    conns.append(ConnectionGene(split.outgoing, split.node, old.target, old.weight))
    nodes = [*genome.nodes, NodeGene(split.node, "hidden", 0.0, DEFAULT_HIDDEN_ACTIVATION)]
    return _rebuild(genome, nodes, conns), split


@dataclass(frozen=True)
class NodeAddition:
    """The result of an add-node attempt: the genome, and the split wire's innovation number and
    the ``Split`` (both ``None`` when nothing happened)."""

    genome: Genome
    split_connection: int | None
    split: Split | None


def add_node(
    genome: Genome, tracker: InnovationTracker, rng: Rng, rate: float = 1.0
) -> NodeAddition:
    """Add-node mutation with probability p_node (``rate``).

    1. Draw two uniform numbers w and c (always both).
    2. If w < p_node and the genome has an enabled wire, split the enabled wire at index
       floor(c * n) of the n enabled wires in innovation order (``split_node``).
    """
    p = _rate(rate, "add_node_rate")
    w, c = rng.random(2)
    enabled = [g.innovation for g in genome.connections if g.enabled]
    if not (w < p and enabled):
        return NodeAddition(genome, None, None)
    chosen = enabled[_pick(float(c), len(enabled))]
    child, split = split_node(genome, chosen, tracker)
    return NodeAddition(child, chosen, split)


def connection_candidates(genome: Genome) -> list[tuple[int, int]]:
    """Every wire (s, t) the genome could gain, in (source, target) order: s an input or hidden
    node, t a hidden or output node, s != t, no wire s -> t yet (enabled or not), and s not
    reachable from t along the genome's wires (disabled ones included), so no cycle is closed."""
    successors: dict[int, list[int]] = {}
    for g in genome.connections:
        successors.setdefault(g.source, []).append(g.target)
    reach: dict[int, set[int]] = {}  # node -> every node reachable from it
    for node in reversed(genome.order):  # each node after every node it feeds is done
        below: set[int] = set()
        for nxt in successors.get(node, []):
            below.add(nxt)
            below |= reach.get(nxt, set())
        reach[node] = below
    existing = {(g.source, g.target) for g in genome.connections}
    sources = list(genome.input_ids) + list(genome.hidden_ids)
    targets = sorted(g.id for g in genome.nodes)
    return [
        (s, t)
        for s in sources
        for t in targets
        if s != t and (s, t) not in existing and s not in reach.get(t, set())
    ]


@dataclass(frozen=True)
class ConnectionAddition:
    """The result of an add-connection attempt: the genome and the new wire's innovation number
    (``None`` when nothing happened)."""

    genome: Genome
    innovation: int | None


def add_connection(
    genome: Genome,
    tracker: InnovationTracker,
    rng: Rng,
    rate: float = 1.0,
    weight_limit: float | None = None,
) -> ConnectionAddition:
    """Add-connection mutation with probability p_conn (``rate``).

    1. Draw three uniform numbers w, c and r (always all three).
    2. If w < p_conn and there are candidates (``connection_candidates``), take the one at index
       floor(c * n), give it the weight a (2 r - 1) (a = ``weight_limit`` or Xavier's) and the
       innovation number the tracker gives its (source, target) pair.
    """
    p = _rate(rate, "add_connection_rate")
    a = MutationSettings(weight_limit=weight_limit).limit_for(genome)
    w, c, r = rng.random(3)
    if not w < p:
        return ConnectionAddition(genome, None)
    candidates = connection_candidates(genome)
    if not candidates:
        return ConnectionAddition(genome, None)
    s, t = candidates[_pick(float(c), len(candidates))]
    number = tracker.connection(s, t)
    gene = ConnectionGene(number, s, t, float(a * (2.0 * r - 1.0)))
    return ConnectionAddition(
        _rebuild(genome, list(genome.nodes), [*genome.connections, gene]), number
    )


# ------------------------------------------------------------------------------ all of them


@dataclass(frozen=True)
class NeatMutation:
    """A mutated child and the record of every step: the weight mutation, then the split (the
    split wire's number and the ``Split``, or ``None``), then the new wire's number (or
    ``None``)."""

    genome: Genome
    weights: WeightMutation
    split_connection: int | None
    split: Split | None
    new_connection: int | None


def mutate(
    genome: Genome,
    tracker: InnovationTracker,
    rng: Rng,
    settings: MutationSettings | None = None,
) -> NeatMutation:
    """Mutate one genome: weights first, then add node (rate p_node), then add connection (rate
    p_conn). New genes therefore keep their designed values (a split's weight 1). Each step draws
    a fixed number of random numbers (3K, then 2, then 3), whatever happens."""
    s = settings or MutationSettings()
    weights = mutate_weights(genome, rng, s)
    node = add_node(weights.genome, tracker, rng, s.add_node_rate)
    conn = add_connection(node.genome, tracker, rng, s.add_connection_rate, s.weight_limit)
    return NeatMutation(conn.genome, weights, node.split_connection, node.split, conn.innovation)


# ---------------------------------------------------------------------------------- crossover


@dataclass(frozen=True)
class NeatCrossover:
    """A crossed child and where its values came from.

    ``fitter`` is "a" or "b": the parent whose structure the child has. ``from_a[i]`` is True when
    the weight of the child's i-th connection gene (innovation order) is parent A's, and
    ``node_from_a[j]`` when the bias and activation of its j-th node gene (id order) are A's.
    ``kept_disabled`` and ``re_enabled`` list the innovation numbers of the genes that were off in
    a parent and stayed off, or were switched on again.
    """

    genome: Genome
    fitter: Literal["a", "b"]
    from_a: tuple[bool, ...]
    node_from_a: tuple[bool, ...]
    kept_disabled: tuple[int, ...]
    re_enabled: tuple[int, ...]


def _fitness(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def crossover(
    a: Genome,
    b: Genome,
    fitness_a: float,
    fitness_b: float,
    rng: Rng,
    disable_rate: float = 0.75,
) -> NeatCrossover:
    """Cross parents A and B by innovation number (the module docstring's rule).

    1. F = A if f_A >= f_B else B; the child has F's connection and node genes.
    2. Draw u and d (one each per connection gene of F), then v (one per node gene of F).
    3. Connection gene i: weight from A if it is matching and u_i < 0.5, from B if it is matching
       and u_i >= 0.5, from F otherwise; switched off if either parent's copy is off and
       d_i < p_disable, else on.
    4. Node gene j: bias and activation from A if both parents hold it and v_j < 0.5, from B if
       both hold it and v_j >= 0.5, from F otherwise.
    """
    if (a.n_inputs, a.n_outputs) != (b.n_inputs, b.n_outputs):
        raise ValueError("the parents must have the same numbers of inputs and outputs")
    fa, fb = _fitness(fitness_a, "fitness_a"), _fitness(fitness_b, "fitness_b")
    p_off = _rate(disable_rate, "disable_rate")
    fitter: Literal["a", "b"] = "a" if fa >= fb else "b"
    f = a if fitter == "a" else b

    alignment = {g.innovation: g for g in align(a, b).genes}
    n_conn = len(f.connections)
    u = rng.random(n_conn)
    d = rng.random(n_conn)
    v = rng.random(len(f.nodes))

    conns: list[ConnectionGene] = []
    from_a: list[bool] = []
    kept_off: list[int] = []
    back_on: list[int] = []
    for i, gene in enumerate(f.connections):
        pair = alignment[gene.innovation]
        if pair.kind == "matching":
            take_a = bool(u[i] < 0.5)
        else:
            take_a = fitter == "a"
        donor = pair.a if take_a else pair.b
        assert donor is not None  # matching genes have both; others come from F, which holds it
        off_in_a = pair.a is not None and not pair.a.enabled
        off_in_b = pair.b is not None and not pair.b.enabled
        enabled = True
        if off_in_a or off_in_b:
            enabled = not bool(d[i] < p_off)
            (back_on if enabled else kept_off).append(gene.innovation)
        conns.append(replace(gene, weight=donor.weight, enabled=enabled))
        from_a.append(take_a)

    other = b if fitter == "a" else a
    other_nodes = {g.id: g for g in other.nodes}
    nodes: list[NodeGene] = []
    node_from_a: list[bool] = []
    for j, gene in enumerate(f.nodes):
        twin = other_nodes.get(gene.id)
        if twin is None:  # only F has this node
            take_a = fitter == "a"
            donor_node = gene
        else:
            node_a, node_b = (gene, twin) if fitter == "a" else (twin, gene)
            take_a = bool(v[j] < 0.5)
            donor_node = node_a if take_a else node_b
        nodes.append(replace(gene, bias=donor_node.bias, activation=donor_node.activation))
        node_from_a.append(take_a)

    return NeatCrossover(
        genome=_rebuild(f, nodes, conns),
        fitter=fitter,
        from_a=tuple(from_a),
        node_from_a=tuple(node_from_a),
        kept_disabled=tuple(kept_off),
        re_enabled=tuple(back_on),
    )
