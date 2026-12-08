"""Innovation tracking: one historical number for each piece of structure, for the whole run.

When evolution adds a wire (a *connection*) from node s to node t for the first time in a run,
the wire is given the next free *innovation number*. Whenever any genome later gets a wire from
s to t again, it is given the same number. Two connection genes with the same number therefore
describe the same piece of structure, and two genomes can be lined up gene by gene by these
numbers alone (``genome.align``), however differently they grew.

Node ids (``n_in`` inputs, ``n_out`` outputs):

* inputs are 0 ... n_in - 1 (the observation, 0 ... 6 for driving);
* outputs are n_in ... n_in + n_out - 1 (7 = steer and 8 = throttle for driving);
* hidden nodes get n_in + n_out, n_in + n_out + 1, ... in the order the run first creates them.

Symbols: T is the table from a (source, target) pair to its innovation number i. The rule is
innovation(s, t) = T[(s, t)] if the pair is in T, otherwise the next free number, which is then
stored in T. The numbers are 0, 1, 2, ... in order of first appearance.

A *node split* replaces connection i (s -> t) by a hidden node h and two wires s -> h and h -> t.
The tracker remembers, for each connection i, the hidden nodes splitting it has created. A genome
that splits i gets the first of them it does not already contain (so two genomes that split the
same wire get the same node, and the same two innovation numbers); only if it contains all of
them is a new node created. The two new wires then get innovation(s, h) and innovation(h, t).

The table is kept for the whole run (ADR-076), not cleared every generation as in the original
NEAT paper, so a wire invented in generation 3 and again in generation 40 still matches.
"""

from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from neurodrive.learn.evolution.neat.genome import Genome

TRACKER_VERSION = 1


@dataclass(frozen=True)
class Split:
    """What a node split of one connection adds: the hidden ``node`` and the innovation numbers of
    the ``incoming`` wire (source -> node) and the ``outgoing`` wire (node -> target)."""

    node: int
    incoming: int
    outgoing: int


def _whole(value: object, what: str) -> int:
    """``value`` as an int, rejecting bools, floats and other types."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{what} must be a whole number, got {value!r}")
    return int(value)


class InnovationTracker:
    """Hands out innovation numbers and hidden-node ids for one run.

    ``n_inputs`` (n_in) and ``n_outputs`` (n_out) fix the input and output ids (see the module
    docstring). The tracker is the only object that creates innovation numbers and hidden-node
    ids; a learner keeps exactly one per run and saves it with ``state()``.
    """

    def __init__(self, n_inputs: int, n_outputs: int) -> None:
        n_inputs = _whole(n_inputs, "n_inputs")
        n_outputs = _whole(n_outputs, "n_outputs")
        if n_inputs < 1 or n_outputs < 1:
            raise ValueError("a network needs at least one input and one output")
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self._by_pair: dict[tuple[int, int], int] = {}
        self._pairs: list[tuple[int, int]] = []  # innovation i -> (source, target)
        self._splits: dict[int, list[int]] = {}  # innovation i -> hidden nodes made from it
        self._next_node = n_inputs + n_outputs

    # ----------------------------------------------------------------------------- counters

    @property
    def n_innovations(self) -> int:
        """How many innovation numbers have been issued: the next one is this number."""
        return len(self._pairs)

    @property
    def next_node(self) -> int:
        """The id the next new hidden node will get."""
        return self._next_node

    def is_input(self, node: int) -> bool:
        """True when ``node`` is an input id (0 ... n_in - 1)."""
        return 0 <= node < self.n_inputs

    def is_output(self, node: int) -> bool:
        """True when ``node`` is an output id (n_in ... n_in + n_out - 1)."""
        return self.n_inputs <= node < self.n_inputs + self.n_outputs

    def is_hidden(self, node: int) -> bool:
        """True when ``node`` is a hidden id that this tracker has already issued."""
        return self.n_inputs + self.n_outputs <= node < self._next_node

    # ---------------------------------------------------------------------------- the rules

    def connection(self, source: int, target: int) -> int:
        """The innovation number of the wire ``source`` -> ``target``: T[(s, t)] if the pair has
        been seen before in this run, otherwise the next free number (then stored).

        The source must be an input or an issued hidden node, the target an issued hidden node
        or an output, and they must differ (raises ``ValueError`` otherwise). Whether the wire
        would close a cycle in a particular genome is the genome's business
        (``Genome.creates_cycle``), not the tracker's.
        """
        s = _whole(source, "source")
        t = _whole(target, "target")
        if not (self.is_input(s) or self.is_hidden(s)):
            raise ValueError(f"source {s} must be an input or an issued hidden node")
        if not (self.is_output(t) or self.is_hidden(t)):
            raise ValueError(f"target {t} must be an output or an issued hidden node")
        if s == t:
            raise ValueError(f"a wire from node {s} to itself is not allowed")
        known = self._by_pair.get((s, t))
        if known is not None:
            return known
        number = len(self._pairs)
        self._by_pair[(s, t)] = number
        self._pairs.append((s, t))
        return number

    def endpoints(self, innovation: int) -> tuple[int, int]:
        """The (source, target) pair of an issued innovation number (``KeyError`` if unknown)."""
        i = _whole(innovation, "innovation")
        if not 0 <= i < len(self._pairs):
            raise KeyError(f"innovation {i} has not been issued")
        return self._pairs[i]

    def split(self, innovation: int, taken: Collection[int] = ()) -> Split:
        """The hidden node and the two new innovation numbers for splitting connection
        ``innovation`` (s -> t) in a genome whose node ids are ``taken``.

        Steps: (1) look up s and t; (2) among the nodes earlier splits of this connection
        created, take the first that is not in ``taken``; if there is none, create node h = the
        next free id and remember it; (3) return h, innovation(s, h) and innovation(h, t).
        """
        source, target = self.endpoints(innovation)
        made = self._splits.setdefault(innovation, [])
        node = next((h for h in made if h not in taken), None)
        if node is None:
            node = self._next_node
            self._next_node += 1
            made.append(node)
        return Split(node, self.connection(source, node), self.connection(node, target))

    def check(self, genome: "Genome") -> None:
        """Raise ``ValueError`` unless ``genome`` is consistent with this tracker: the same input
        and output counts, every hidden id issued, and every connection gene's innovation number
        the one the tracker issued for its (source, target) pair."""
        if (genome.n_inputs, genome.n_outputs) != (self.n_inputs, self.n_outputs):
            raise ValueError(
                f"genome has {genome.n_inputs} inputs and {genome.n_outputs} outputs, the "
                f"tracker {self.n_inputs} and {self.n_outputs}"
            )
        for node in genome.hidden_ids:
            if not self.is_hidden(node):
                raise ValueError(f"hidden node {node} was not issued by this tracker")
        for gene in genome.connections:
            known = self._by_pair.get((gene.source, gene.target))
            if known != gene.innovation:
                raise ValueError(
                    f"connection {gene.source}->{gene.target} has innovation {gene.innovation}, "
                    f"the tracker says {known}"
                )

    # ---------------------------------------------------------------------- save / restore

    def state(self) -> dict[str, Any]:
        """Everything needed to continue the run, as JSON-friendly lists and numbers.

        ``pairs[i]`` is the (source, target) pair of innovation i; ``splits`` lists
        [innovation, [nodes]] in increasing innovation order.
        """
        return {
            "version": TRACKER_VERSION,
            "n_inputs": self.n_inputs,
            "n_outputs": self.n_outputs,
            "next_node": self._next_node,
            "pairs": [[s, t] for s, t in self._pairs],
            "splits": [[i, list(nodes)] for i, nodes in sorted(self._splits.items())],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "InnovationTracker":
        """Rebuild a tracker from ``state()``; it then issues exactly the numbers and ids the
        original would have issued. Raises ``ValueError`` for another version or bad entries."""
        if state.get("version") != TRACKER_VERSION:
            raise ValueError(f"unknown tracker version {state.get('version')!r}")
        tracker = cls(state["n_inputs"], state["n_outputs"])
        next_node = _whole(state["next_node"], "next_node")
        if next_node < tracker._next_node:
            raise ValueError(f"next_node {next_node} is below the first hidden id")
        tracker._next_node = next_node
        for s, t in state["pairs"]:
            if (int(s), int(t)) in tracker._by_pair:
                raise ValueError(f"pair {s}->{t} appears twice")
            tracker.connection(s, t)
        for innovation, nodes in state["splits"]:
            tracker.endpoints(innovation)
            if any(not tracker.is_hidden(_whole(h, "node")) for h in nodes):
                raise ValueError(f"split of {innovation} names a node that was not issued")
            tracker._splits[int(innovation)] = [int(h) for h in nodes]
        return tracker
