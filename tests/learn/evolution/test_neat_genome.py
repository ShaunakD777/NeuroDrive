"""Tests for learn/evolution/neat (task 9B.1): the innovation tracker, the genome's rules, the
starting genome, the alignment by innovation number and the dictionary forms, on small
hand-built genomes (the Brief's two worked examples)."""

import dataclasses
import itertools
import json
import math

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.learn.evolution.neat.genome import (
    GENOME_VERSION,
    ConnectionGene,
    Genome,
    NodeGene,
    align,
    genome_from_dict,
    genome_to_dict,
    minimal_genome,
)
from neurodrive.learn.evolution.neat.innovation import InnovationTracker, Split

C = ConnectionGene


def out(node_id: int, bias: float = 0.0) -> NodeGene:
    return NodeGene(node_id, "output", bias, "tanh")


def hid(node_id: int, bias: float = 0.0) -> NodeGene:
    return NodeGene(node_id, "hidden", bias, "tanh")


def chain() -> Genome:
    """2 inputs (0, 1), output 2, hidden 3 and 4: 0 -> 3 -> 4 -> 2 and 1 -> 2."""
    return Genome(
        2,
        1,
        (out(2), hid(3), hid(4)),
        (C(0, 0, 3, 0.5), C(1, 3, 4, 1.0), C(2, 4, 2, -1.0), C(3, 1, 2, 2.0)),
    )


# ------------------------------------------------------------------- worked example 1


def test_worked_example_1_innovation_numbers():
    tracker = InnovationTracker(2, 1)
    start = minimal_genome(tracker, make_rng(0))
    assert [(g.innovation, g.source, g.target) for g in start.connections] == [(0, 0, 2), (1, 1, 2)]

    # Genome A splits connection 0: new hidden node 3, wires 0->3 (2) and 3->2 (3).
    split_a = tracker.split(0, taken=start.node_ids)
    assert split_a == Split(node=3, incoming=2, outgoing=3)
    # Genome B, independently, splits the same connection: the same node and numbers.
    split_b = tracker.split(0, taken=start.node_ids)
    assert split_b == split_a
    # B adds 1->3 first (new: 4); A adds it later and gets 4 as well.
    assert tracker.connection(1, 3) == 4
    assert tracker.connection(1, 3) == 4
    assert tracker.n_innovations == 5 and tracker.next_node == 4

    w0 = start.connection(0).weight
    a = Genome(
        2,
        1,
        (start.node(2), hid(3)),
        (
            dataclasses.replace(start.connection(0), enabled=False),
            start.connection(1),
            C(2, 0, 3, 1.0),
            C(3, 3, 2, w0),
            C(4, 1, 3, 0.7),
        ),
    )
    tracker.check(a)
    assert a.n_hidden == 1 and a.n_enabled == 4
    assert a.n_parameters == 6  # 4 enabled wires + 1 hidden bias + 1 output bias
    assert a.order == (3, 2)
    assert a.max_innovation == 4


def test_a_second_split_in_a_genome_that_has_the_node_makes_a_new_one():
    tracker = InnovationTracker(2, 1)
    start = minimal_genome(tracker, make_rng(0))
    first = tracker.split(0, taken=start.node_ids)
    # A genome that already holds node 3 splits connection 0 again: new node 4, new wires.
    again = tracker.split(0, taken=(*start.node_ids, first.node))
    assert again == Split(node=4, incoming=4, outgoing=5)
    # A genome holding neither gets the first one back; one holding 3 only gets 4 back.
    assert tracker.split(0, taken=start.node_ids) == first
    assert tracker.split(0, taken=(0, 1, 2, 3)) == again
    assert tracker.next_node == 5


def test_split_of_a_hidden_wire_and_endpoints():
    tracker = InnovationTracker(2, 1)
    minimal_genome(tracker, make_rng(0))
    s = tracker.split(1, taken=(0, 1, 2))  # 1 -> 2 becomes 1 -> 3 -> 2
    s2 = tracker.split(s.outgoing, taken=(0, 1, 2, 3))  # 3 -> 2 becomes 3 -> 4 -> 2
    assert tracker.endpoints(s2.incoming) == (3, 4)
    assert tracker.endpoints(s2.outgoing) == (4, 2)


# ------------------------------------------------------------------- worked example 2


def paper_genomes() -> tuple[Genome, Genome]:
    """The NEAT paper's crossover figure (Stanley and Miikkulainen 2002) with our ids: inputs
    0, 1, 2 (paper 1, 2, 3), output 3 (paper 4), hidden 4 and 5 (paper 5 and 6); the paper's
    innovation numbers are kept."""
    a = Genome(
        3,
        1,
        (out(3), hid(4)),
        (
            C(1, 0, 3, 0.1),
            C(2, 1, 3, 0.2, enabled=False),
            C(3, 2, 3, 0.3),
            C(4, 1, 4, 0.4),
            C(5, 4, 3, 0.5),
            C(8, 0, 4, 0.8),
        ),
    )
    b = Genome(
        3,
        1,
        (out(3), hid(4), hid(5)),
        (
            C(1, 0, 3, -0.1),
            C(2, 1, 3, -0.2, enabled=False),
            C(3, 2, 3, -0.3),
            C(4, 1, 4, -0.4),
            C(5, 4, 3, -0.5, enabled=False),
            C(6, 4, 5, -0.6),
            C(7, 5, 3, -0.7),
            C(9, 2, 4, -0.9),
            C(10, 0, 5, -1.0),
        ),
    )
    return a, b


def test_worked_example_2_alignment():
    a, b = paper_genomes()
    al = align(a, b)
    assert [g.innovation for g in al.genes] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert al.innovations("matching") == [1, 2, 3, 4, 5]
    assert al.innovations("disjoint", "a") == [8]
    assert al.innovations("disjoint", "b") == [6, 7]
    assert al.innovations("excess", "b") == [9, 10]
    assert al.innovations("excess", "a") == []
    assert (al.n_matching, al.n_disjoint, al.n_excess) == (5, 3, 2)
    # Each aligned entry carries the genes themselves.
    first = al.genes[0]
    assert first.a is a.connection(1) and first.b is b.connection(1)
    assert al.genes[7].a is a.connection(8) and al.genes[7].b is None


def test_alignment_the_other_way_round_swaps_the_sides():
    a, b = paper_genomes()
    al = align(b, a)
    assert al.innovations("excess", "a") == [9, 10]
    assert al.innovations("disjoint", "b") == [8]
    assert (al.n_matching, al.n_disjoint, al.n_excess) == (5, 3, 2)


def test_alignment_edge_cases():
    a, _ = paper_genomes()
    empty = Genome(3, 1, (out(3),), ())
    assert align(a, a).n_matching == 6 and align(a, a).n_disjoint == align(a, a).n_excess == 0
    al = align(empty, a)
    assert al.innovations("excess", "b") == [1, 2, 3, 4, 5, 8] and al.n_disjoint == 0
    assert align(empty, empty).genes == ()


# ------------------------------------------------------------------- the starting genome


def test_minimal_genome_for_driving():
    tracker = InnovationTracker(7, 2)
    g = minimal_genome(tracker, make_rng(3))
    assert [c.innovation for c in g.connections] == list(range(14))
    for c in g.connections:
        i, j = divmod(c.innovation, 2)
        assert (c.source, c.target) == (i, 7 + j)
        assert c.enabled
    a = math.sqrt(6 / 9)
    assert a == pytest.approx(0.8165, abs=1e-4)
    weights = np.array([c.weight for c in g.connections])
    np.testing.assert_array_equal(weights, make_rng(3).uniform(-a, a, size=14))
    assert np.all(np.abs(weights) <= a)
    assert g.output_ids == (7, 8) and g.hidden_ids == () and g.n_parameters == 16
    assert all(n.bias == 0.0 and n.activation == "tanh" for n in g.nodes)
    assert g.order == (7, 8)
    tracker.check(g)


def test_minimal_genome_is_deterministic_and_reuses_the_numbers():
    tracker = InnovationTracker(7, 2)
    g1 = minimal_genome(tracker, make_rng(5))
    g2 = minimal_genome(tracker, make_rng(5))
    g3 = minimal_genome(tracker, make_rng(6))
    assert g1 == g2 and g1 != g3
    assert [c.innovation for c in g3.connections] == list(range(14))
    assert tracker.n_innovations == 14  # the second and third genomes added no numbers


def test_minimal_genome_options():
    tracker = InnovationTracker(3, 2)
    zero = minimal_genome(tracker, make_rng(0), weight_limit=0.0, output_activation="linear")
    assert all(c.weight == 0.0 for c in zero.connections)
    assert all(n.activation == "linear" for n in zero.nodes)
    with pytest.raises(ValueError):
        minimal_genome(tracker, make_rng(0), weight_limit=-1.0)
    with pytest.raises(ValueError):
        minimal_genome(tracker, make_rng(0), output_activation="softmax")


# ----------------------------------------------------------------------- the rules


def test_genes_are_sorted_and_the_genome_is_immutable():
    g = Genome(2, 1, [hid(3), out(2)], [C(5, 3, 2, 1.0), C(0, 0, 3, 1.0)])
    assert [n.id for n in g.nodes] == [2, 3]
    assert [c.innovation for c in g.connections] == [0, 5]
    assert isinstance(g.nodes, tuple) and isinstance(g.connections, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        g.n_inputs = 3  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        g.connections[0].weight = 2.0  # type: ignore[misc]


def test_numpy_numbers_become_python_numbers():
    c = C(np.int64(3), np.int64(0), np.int64(2), np.float64(0.25))
    assert type(c.innovation) is int and type(c.source) is int and type(c.weight) is float
    assert type(NodeGene(np.int64(2), "output").id) is int


INVALID = {
    "duplicate node id": ((out(2), hid(3), hid(3)), ()),
    "missing output gene": ((hid(3),), ()),
    "two outputs at one id": ((out(2), out(2)), ()),
    "output gene at a hidden id": ((out(2), out(3)), ()),
    "hidden node at an output id": ((hid(2),), ()),
    "hidden node at an input id": ((out(2), hid(1)), ()),
    "duplicate innovation": ((out(2),), (C(0, 0, 2, 1.0), C(0, 1, 2, 1.0))),
    "duplicate pair": ((out(2),), (C(0, 0, 2, 1.0), C(1, 0, 2, 1.0))),
    "source is an output": ((out(2), hid(3)), (C(0, 2, 3, 1.0),)),
    "target is an input": ((out(2),), (C(0, 0, 1, 1.0),)),
    "source does not exist": ((out(2),), (C(0, 7, 2, 1.0),)),
    "target does not exist": ((out(2),), (C(0, 0, 7, 1.0),)),
    "self loop": ((out(2), hid(3)), (C(0, 3, 3, 1.0),)),
    "cycle": ((out(2), hid(3), hid(4)), (C(0, 3, 4, 1.0), C(1, 4, 3, 1.0))),
    "cycle through a disabled wire": (
        (out(2), hid(3), hid(4)),
        (C(0, 0, 3, 1.0), C(1, 3, 4, 1.0), C(2, 4, 3, 1.0, enabled=False), C(3, 4, 2, 1.0)),
    ),
}


@pytest.mark.parametrize("case", list(INVALID))
def test_invalid_genomes_are_rejected(case):
    nodes, conns = INVALID[case]
    with pytest.raises(ValueError):
        Genome(2, 1, nodes, conns)


def test_invalid_genes_are_rejected():
    with pytest.raises(ValueError):
        NodeGene(3, "input")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NodeGene(3, "hidden", 0.0, "softmax")
    with pytest.raises(ValueError):
        NodeGene(3, "hidden", math.nan)
    with pytest.raises(ValueError):
        C(0, 0, 2, math.inf)
    with pytest.raises(ValueError):
        C(-1, 0, 2, 1.0)
    with pytest.raises(TypeError):
        C(True, 0, 2, 1.0)
    with pytest.raises(TypeError):
        C(0.0, 0, 2, 1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        C(0, 0, 2, 1.0, enabled=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Genome(0, 1, (out(0),), ())
    with pytest.raises(TypeError):
        Genome(2, 1, ((2, "output"),), ())  # type: ignore[arg-type]


def test_topological_order_puts_every_node_after_its_sources():
    a, b = paper_genomes()
    assert chain().order == (3, 4, 2)
    assert b.order == (4, 5, 3)
    for g in (a, b, chain()):
        place = {n: k for k, n in enumerate(g.order)}
        assert sorted(g.order) == [n.id for n in g.nodes]
        for c in g.connections:
            if c.source in place:
                assert place[c.source] < place[c.target]


def test_creates_cycle_on_the_chain():
    g = chain()
    assert g.creates_cycle(4, 3)  # 3 -> 4 exists, so 4 -> 3 closes a loop
    assert g.creates_cycle(3, 3)
    assert not g.creates_cycle(1, 4)
    assert not g.creates_cycle(3, 2)
    assert g.has_connection(3, 4) and not g.has_connection(4, 3)


@pytest.mark.parametrize("which", ["chain", "paper_a", "paper_b"])
def test_creates_cycle_agrees_with_the_genome_rules(which):
    """For every new wire a genome could get, building the bigger genome succeeds exactly when
    ``creates_cycle`` says no, also when the existing path runs through a disabled wire."""
    g = {"chain": chain(), "paper_a": paper_genomes()[0], "paper_b": paper_genomes()[1]}[which]
    g = Genome(
        g.n_inputs,
        g.n_outputs,
        g.nodes,
        tuple(dataclasses.replace(c, enabled=(k % 2 == 0)) for k, c in enumerate(g.connections)),
    )
    sources = (*g.input_ids, *g.hidden_ids)
    targets = (*g.hidden_ids, *g.output_ids)
    tried = 0
    for s, t in itertools.product(sources, targets):
        if g.has_connection(s, t) or s == t:
            continue
        bigger = (*g.connections, C(100, s, t, 1.0))
        tried += 1
        if g.creates_cycle(s, t):
            with pytest.raises(ValueError, match="cycle"):
                Genome(g.n_inputs, g.n_outputs, g.nodes, bigger)
        else:
            Genome(g.n_inputs, g.n_outputs, g.nodes, bigger)
    assert tried > 0


def test_lookups():
    a, _ = paper_genomes()
    assert a.node(4).kind == "hidden" and a.node_ids == (0, 1, 2, 3, 4)
    with pytest.raises(KeyError):
        a.node(0)  # inputs have no gene
    with pytest.raises(KeyError):
        a.connection(6)
    assert a.connection(8).source == 0


# ------------------------------------------------------------------------- the tracker


def test_tracker_rejects_bad_wires():
    tracker = InnovationTracker(2, 1)
    for s, t in [(2, 0), (0, 1), (0, 3), (3, 2), (2, 2)]:  # from output, into input, unissued
        with pytest.raises(ValueError):
            tracker.connection(s, t)
    with pytest.raises(TypeError):
        tracker.connection(0.0, 2)  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        tracker.endpoints(0)
    with pytest.raises(KeyError):
        tracker.split(0)
    with pytest.raises(ValueError):
        InnovationTracker(0, 2)
    # Once node 3 is issued it can be wired.
    tracker.connection(0, 2)
    assert tracker.split(0).node == 3
    assert tracker.connection(3, 2) == 2


def test_tracker_check_finds_inconsistent_genomes():
    tracker = InnovationTracker(2, 1)
    g = minimal_genome(tracker, make_rng(0))
    tracker.check(g)
    wrong_number = Genome(2, 1, g.nodes, (C(5, 0, 2, 1.0), C(1, 1, 2, 1.0)))
    with pytest.raises(ValueError, match="innovation"):
        tracker.check(wrong_number)
    unissued = Genome(2, 1, (out(2), hid(3)), (C(0, 0, 2, 1.0),))
    with pytest.raises(ValueError, match="hidden node 3"):
        tracker.check(unissued)
    with pytest.raises(ValueError):
        InnovationTracker(3, 1).check(g)


def test_tracker_state_round_trip_continues_identically():
    original = InnovationTracker(7, 2)
    minimal_genome(original, make_rng(0))
    original.split(3, taken=range(9))
    original.split(3, taken=range(10))
    original.connection(9, 10)
    state = json.loads(json.dumps(original.state()))
    copy = InnovationTracker.from_state(state)
    assert copy.state() == original.state()
    for tracker in (original, copy):
        tracker.results = [  # type: ignore[attr-defined]
            tracker.split(0, taken=range(9)),
            tracker.split(3, taken=range(11)),
            tracker.connection(10, 8),
            tracker.connection(2, 9),
        ]
    assert copy.results == original.results  # type: ignore[attr-defined]
    bad = dict(state, version=99)
    with pytest.raises(ValueError):
        InnovationTracker.from_state(bad)
    with pytest.raises(ValueError):
        InnovationTracker.from_state(dict(state, pairs=state["pairs"] + [state["pairs"][0]]))


# --------------------------------------------------------------------- dictionary form


def test_genome_dictionary_round_trip_is_exact():
    _, b = paper_genomes()
    tracker = InnovationTracker(7, 2)
    driving = minimal_genome(tracker, make_rng(11))
    for g in (b, driving, chain()):
        data = json.loads(json.dumps(genome_to_dict(g)))
        assert data["version"] == GENOME_VERSION
        back = genome_from_dict(data)
        assert back == g and back.order == g.order
    with pytest.raises(ValueError):
        genome_from_dict(dict(genome_to_dict(b), version=2))
    broken = genome_to_dict(b)
    broken["connections"].append({**broken["connections"][0], "innovation": 50, "source": 3})
    with pytest.raises(ValueError):
        genome_from_dict(broken)
