"""Tests for learn/evolution/neat/variation.py (task 9B.3): weight mutation, add node, add
connection and crossover by innovation number, on small hand-built genomes (the Brief's four
worked examples), plus rate statistics and long random chains.

The random tests are seeded, so they are deterministic; their tolerances are 5 standard
deviations or the 0.1 % critical value of chi-squared, so a correct operator would fail them less
than once in a thousand seeds, and the seeds used here pass.
"""

import math

import numpy as np
import pytest

from neurodrive.core.nn.dag import DagPopulation, dag_forward
from neurodrive.core.rng import child_rng, make_rng
from neurodrive.learn.evolution.neat.genome import (
    ConnectionGene,
    Genome,
    NodeGene,
    minimal_genome,
)
from neurodrive.learn.evolution.neat.innovation import InnovationTracker, Split
from neurodrive.learn.evolution.neat.phenotype import genome_to_network
from neurodrive.learn.evolution.neat.variation import (
    MutationSettings,
    add_connection,
    add_node,
    connection_candidates,
    crossover,
    mutate,
    mutate_weights,
    split_node,
)

C = ConnectionGene


def out(node_id: int, bias: float = 0.0) -> NodeGene:
    return NodeGene(node_id, "output", bias, "tanh")


def hid(node_id: int, bias: float = 0.0) -> NodeGene:
    return NodeGene(node_id, "hidden", bias, "tanh")


class ScriptedRng:
    """A stand-in generator that hands out prepared arrays in order (checking each kind and
    shape)."""

    def __init__(self, *draws: tuple[str, list]) -> None:
        self.draws = [(kind, np.asarray(values, dtype=np.float64)) for kind, values in draws]

    def _next(self, kind: str, size) -> np.ndarray:
        expected_kind, values = self.draws.pop(0)
        assert kind == expected_kind, f"asked for {kind}, the script has {expected_kind}"
        assert values.shape == tuple(np.atleast_1d(size)), f"shape {size} vs {values.shape}"
        return values

    def random(self, size):
        return self._next("random", size)

    def standard_normal(self, size):
        return self._next("normal", size)


def chi2_critical_999(df: int) -> float:
    """The 0.1 % critical value of chi-squared with df degrees of freedom (Wilson-Hilferty)."""
    z = 3.090232306167813
    return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3


def within_5_sd(count: int, trials: int, p: float) -> bool:
    return abs(count - trials * p) <= 5 * math.sqrt(trials * p * (1 - p))


def two_by_one() -> tuple[InnovationTracker, Genome]:
    """The Brief's examples 1 and 2: inputs 0, 1, output 2, wires 0: 0->2 (0.8), 1: 1->2 (-0.4)."""
    tracker = InnovationTracker(2, 1)
    assert tracker.connection(0, 2) == 0 and tracker.connection(1, 2) == 1
    return tracker, Genome(2, 1, (out(2),), (C(0, 0, 2, 0.8), C(1, 1, 2, -0.4)))


def chain() -> tuple[InnovationTracker, Genome]:
    """The Brief's example 3: inputs 0, 1, output 2, hidden 3 and 4; 0->3->4->2 and 1->2."""
    tracker = InnovationTracker(2, 1)
    tracker.split(tracker.connection(0, 2))  # node 3
    tracker.split(tracker.connection(3, 2))  # node 4
    conns = [(0, 3), (3, 4), (4, 2), (1, 2)]
    genome = Genome(
        2,
        1,
        (out(2), hid(3), hid(4)),
        tuple(C(tracker.connection(s, t), s, t, 0.5) for s, t in conns),
    )
    tracker.check(genome)
    return tracker, genome


def paper_genomes() -> tuple[Genome, Genome]:
    """The NEAT paper's crossover figure, as in test_neat_genome.py: A's weights +0.1 x number,
    B's -0.1 x number; gene 2 off in both, gene 5 off in B."""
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
        (out(3, 0.25), hid(4, -0.25), hid(5, 0.5)),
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


# ----------------------------------------------------------- worked example 1: weights


def test_worked_example_1_weight_mutation():
    _, g = two_by_one()
    rng = ScriptedRng(
        ("random", [0.95, 0.50, 0.85]),
        ("normal", [0.3, 1.2, -0.7]),
        ("random", [0.75, 0.10, 0.90]),
    )
    settings = MutationSettings(perturb_rate=0.8, replace_rate=0.1, strength=0.1, weight_limit=1)
    result = mutate_weights(g, rng, settings)
    child = result.genome
    assert child.connection(0).weight == pytest.approx(0.5)  # replaced: 1 * (2 * 0.75 - 1)
    assert child.connection(1).weight == pytest.approx(-0.28)  # perturbed: -0.4 + 0.1 * 1.2
    assert child.node(2).bias == 0.0  # unchanged
    assert result.replaced_connections == (0,)
    assert result.perturbed_connections == (1,)
    assert result.perturbed_nodes == () and result.replaced_nodes == ()
    assert g.connection(0).weight == 0.8  # the parent is untouched
    assert [c.enabled for c in child.connections] == [True, True]


def test_weight_mutation_touches_biases_and_disabled_wires():
    g = Genome(
        2,
        1,
        (out(2, 0.3), hid(3)),
        (C(0, 0, 2, 0.8, enabled=False), C(1, 0, 3, 1.0), C(2, 3, 2, 0.8)),
    )
    k = 5  # three weights, two biases
    rng = ScriptedRng(("random", [0.0] * k), ("normal", [1.0] * k), ("random", [0.5] * k))
    child = mutate_weights(g, rng, MutationSettings(strength=0.5)).genome
    assert [c.weight for c in child.connections] == pytest.approx([1.3, 1.5, 1.3])
    assert [n.bias for n in child.nodes] == pytest.approx([0.8, 0.5])
    assert child.connection(0).enabled is False  # mutation never switches wires


def test_default_weight_limit_is_xavier():
    tracker = InnovationTracker(7, 2)
    g = minimal_genome(tracker, make_rng(0))
    assert MutationSettings().limit_for(g) == pytest.approx(math.sqrt(6 / 9))
    child = mutate_weights(g, make_rng(1), MutationSettings(perturb_rate=0, replace_rate=1)).genome
    values = [c.weight for c in child.connections] + [n.bias for n in child.nodes]
    assert max(abs(v) for v in values) <= math.sqrt(6 / 9)


# ---------------------------------------------------------- worked example 2: add node


def test_worked_example_2_add_node():
    tracker, g = two_by_one()
    x = np.array([0.5, 0.5])
    before = dag_forward(genome_to_network(g), x)
    assert before.weighted_sum(2) == pytest.approx(0.2)
    assert before.output[0] == pytest.approx(0.19738, abs=5e-6)

    rng = ScriptedRng(("random", [0.0, 0.1]))  # happens; index floor(0.1 * 2) = 0 -> wire 0
    result = add_node(g, tracker, rng, rate=1.0)
    child = result.genome
    assert result.split_connection == 0
    assert result.split == Split(node=3, incoming=2, outgoing=3)
    assert child.connection(0).enabled is False
    assert (child.connection(2).source, child.connection(2).target) == (0, 3)
    assert child.connection(2).weight == 1.0
    assert (child.connection(3).source, child.connection(3).target) == (3, 2)
    assert child.connection(3).weight == 0.8
    assert child.node(3).kind == "hidden" and child.node(3).bias == 0.0
    assert child.node(3).activation == "tanh"
    assert (g.n_parameters, child.n_parameters) == (3, 5)
    tracker.check(child)

    after = dag_forward(genome_to_network(child), x)
    assert after.value(3) == pytest.approx(0.46212, abs=5e-6)
    assert after.weighted_sum(2) == pytest.approx(0.16969, abs=5e-6)
    assert after.output[0] == pytest.approx(0.16808, abs=5e-6)
    change = after.weighted_sum(2) - before.weighted_sum(2)
    assert change == pytest.approx(-0.03031, abs=5e-6)
    assert abs(change) <= 0.8 * 0.5**3 / 3


def test_split_keeps_the_start_almost_unchanged():
    """Every one of the 14 wires of the 7 x 2 start, split in turn: on 200 observations each
    output's weighted sum moves by exactly w (tanh(a_s) - a_s), at most |w| |a_s|^3 / 3."""
    tracker = InnovationTracker(7, 2)
    g = minimal_genome(tracker, make_rng(3))
    obs = make_rng(4).uniform(-1, 1, size=(200, 7))
    before = dag_forward(genome_to_network(g), obs)
    for gene in g.connections:
        child, split = split_node(g, gene.innovation, tracker)
        after = dag_forward(genome_to_network(child), obs)
        a_s = obs[:, gene.source]
        expected = gene.weight * (np.tanh(a_s) - a_s)
        change = after.weighted_sum(gene.target) - before.weighted_sum(gene.target)
        np.testing.assert_allclose(change, expected, atol=1e-12)
        assert np.all(np.abs(change) <= abs(gene.weight) * np.abs(a_s) ** 3 / 3 + 1e-15)
        other = 7 + (1 - (gene.target - 7))
        np.testing.assert_array_equal(after.weighted_sum(other), before.weighted_sum(other))
        assert split.node not in g.node_ids and child.n_hidden == 1


def test_two_genomes_splitting_the_same_wire_get_the_same_genes():
    tracker, g = two_by_one()
    one = add_node(g, tracker, ScriptedRng(("random", [0.0, 0.0])), 1.0).genome
    two = add_node(g, tracker, ScriptedRng(("random", [0.0, 0.0])), 1.0).genome
    assert one == two
    # The same genome splitting wire 0's replacement again gets a new node.
    again = split_node(one, 2, tracker)[1]
    assert again.node == 4


def test_add_node_does_nothing_without_enabled_wires_or_below_its_rate():
    tracker, g = two_by_one()
    off = Genome(
        2,
        1,
        (out(2),),
        tuple(C(c.innovation, c.source, c.target, c.weight, False) for c in g.connections),
    )
    result = add_node(off, tracker, ScriptedRng(("random", [0.0, 0.5])), 1.0)
    assert result.genome is off and result.split is None
    result = add_node(g, tracker, ScriptedRng(("random", [0.5, 0.5])), 0.4)
    assert result.genome is g and result.split_connection is None
    with pytest.raises(ValueError, match="disabled"):
        split_node(off, 0, tracker)


# ---------------------------------------------------- worked example 3: add connection


def test_worked_example_3_add_connection():
    tracker, g = chain()
    assert connection_candidates(g) == [(0, 2), (0, 4), (1, 3), (1, 4), (3, 2)]
    n_before = tracker.n_innovations
    rng = ScriptedRng(("random", [0.0, 0.5, 0.75]))  # happens; index 2 -> 1 -> 3; r = 0.75
    result = add_connection(g, tracker, rng, rate=1.0, weight_limit=1.0)
    assert result.innovation == n_before  # a new pair gets the next number
    gene = result.genome.connection(result.innovation)
    assert (gene.source, gene.target, gene.enabled) == (1, 3, True)
    assert gene.weight == pytest.approx(0.5)  # 1 * (2 * 0.75 - 1)
    tracker.check(result.genome)
    # A second genome adding the same wire gets the same number.
    again = add_connection(g, tracker, ScriptedRng(("random", [0.0, 0.5, 0.1])), 1.0)
    assert again.innovation == result.innovation


def test_candidates_agree_with_the_genome_rules():
    """Every pair the candidates leave out is either present, a self-loop, not allowed as an end,
    or closes a cycle; every candidate builds a valid genome."""
    tracker, g = chain()
    g = split_node(g, g.connections[0].innovation, tracker)[0]  # disabled wire 0->3, node 5
    candidates = set(connection_candidates(g))
    sources = list(g.input_ids) + list(g.hidden_ids)
    targets = [n.id for n in g.nodes]
    for s in sources:
        for t in targets:
            excluded = s == t or g.has_connection(s, t) or g.creates_cycle(s, t)
            assert ((s, t) in candidates) == (not excluded)
    for s, t in candidates:
        Genome(2, 1, g.nodes, (*g.connections, C(999, s, t, 0.1)))


def test_add_connection_on_a_full_genome_does_nothing():
    tracker = InnovationTracker(7, 2)
    g = minimal_genome(tracker, make_rng(0))
    assert connection_candidates(g) == []
    result = add_connection(g, tracker, make_rng(1), rate=1.0)
    assert result.genome is g and result.innovation is None


# --------------------------------------------------------- worked example 4: crossover


def test_worked_example_4_crossover():
    a, b = paper_genomes()
    rng = ScriptedRng(
        ("random", [0.3, 0.7, 0.6, 0.2, 0.9, 0.4]),  # u for child genes 1, 2, 3, 4, 5, 8
        ("random", [0.5, 0.5, 0.1, 0.1, 0.9, 0.1]),  # d
        ("random", [0.2, 0.6]),  # v for nodes 3 and 4
    )
    result = crossover(a, b, 2.0, 1.0, rng, disable_rate=0.75)
    child = result.genome
    assert result.fitter == "a"
    assert [c.innovation for c in child.connections] == [1, 2, 3, 4, 5, 8]
    assert [c.weight for c in child.connections] == pytest.approx([0.1, -0.2, -0.3, 0.4, -0.5, 0.8])
    assert [c.enabled for c in child.connections] == [True, False, True, True, True, True]
    assert result.from_a == (True, False, False, True, False, True)
    assert result.kept_disabled == (2,) and result.re_enabled == (5,)
    assert child.node_ids == a.node_ids
    assert result.node_from_a == (True, False)
    assert [n.bias for n in child.nodes] == [0.0, -0.25]  # node 4's bias from B


def test_crossover_with_the_other_parent_fitter():
    a, b = paper_genomes()
    result = crossover(a, b, 1.0, 3.0, make_rng(0))
    assert result.fitter == "b"
    assert [c.innovation for c in result.genome.connections] == [1, 2, 3, 4, 5, 6, 7, 9, 10]
    assert result.genome.node_ids == b.node_ids
    for gene, took_a in zip(result.genome.connections, result.from_a, strict=True):
        if gene.innovation in (6, 7, 9, 10):
            assert not took_a and gene.weight == pytest.approx(-0.1 * gene.innovation)
        else:
            sign = 1 if took_a else -1
            assert gene.weight == pytest.approx(sign * 0.1 * gene.innovation)
    # Ties go to A.
    assert crossover(a, b, 1.0, 1.0, make_rng(0)).fitter == "a"


def test_crossing_a_genome_with_itself_keeps_its_values():
    a, _ = paper_genomes()
    child = crossover(a, a, 0.0, 0.0, make_rng(5), disable_rate=1.0).genome
    assert child == a


# ---------------------------------------------------------------------- rate statistics


def test_weight_mutation_rates():
    tracker = InnovationTracker(7, 2)
    g = minimal_genome(tracker, make_rng(0))
    rng = make_rng(11)
    settings = MutationSettings(perturb_rate=0.8, replace_rate=0.1, strength=0.1)
    trials, perturbed, replaced = 0, 0, 0
    nudges = []
    for _ in range(2000):
        r = mutate_weights(g, rng, settings)
        trials += 16
        perturbed += len(r.perturbed_connections) + len(r.perturbed_nodes)
        replaced += len(r.replaced_connections) + len(r.replaced_nodes)
        nudges += [
            r.genome.connection(i).weight - g.connection(i).weight for i in r.perturbed_connections
        ]
    assert within_5_sd(perturbed, trials, 0.8)
    assert within_5_sd(replaced, trials, 0.1)
    assert np.std(nudges) == pytest.approx(0.1, rel=0.05)
    assert abs(np.mean(nudges)) < 5 * 0.1 / math.sqrt(len(nudges))


def test_weight_masks_nest_across_rates():
    tracker = InnovationTracker(7, 2)
    g = minimal_genome(tracker, make_rng(0))
    low = mutate_weights(g, make_rng(9), MutationSettings(perturb_rate=0.3, replace_rate=0.05))
    high = mutate_weights(g, make_rng(9), MutationSettings(perturb_rate=0.6, replace_rate=0.2))
    assert set(low.perturbed_connections) <= set(high.perturbed_connections)
    assert set(low.replaced_connections) <= set(high.replaced_connections)
    assert set(low.perturbed_connections) < set(high.perturbed_connections)
    for i in low.perturbed_connections:  # the same nudge at either rate
        assert low.genome.connection(i).weight == high.genome.connection(i).weight
    for i in low.replaced_connections:
        assert low.genome.connection(i).weight == high.genome.connection(i).weight


def test_add_node_rate_and_uniform_choice():
    tracker = InnovationTracker(7, 2)
    g = minimal_genome(tracker, make_rng(0))
    rng = make_rng(12)
    happened = sum(add_node(g, tracker, rng, 0.03).split is not None for _ in range(20000))
    assert within_5_sd(happened, 20000, 0.03)
    counts = np.zeros(14)
    for _ in range(7000):
        counts[add_node(g, tracker, rng, 1.0).split_connection] += 1
    chi2 = float(((counts - 500) ** 2 / 500).sum())
    assert chi2 < chi2_critical_999(13)


def test_add_connection_rate_and_uniform_choice():
    tracker, g = chain()
    rng = make_rng(13)
    happened = sum(
        add_connection(g, tracker, rng, 0.05).innovation is not None for _ in range(20000)
    )
    assert within_5_sd(happened, 20000, 0.05)
    pairs = connection_candidates(g)
    counts = dict.fromkeys(pairs, 0)
    for _ in range(5000):
        r = add_connection(g, tracker, rng, 1.0)
        gene = r.genome.connection(r.innovation)
        counts[(gene.source, gene.target)] += 1
    values = np.array(list(counts.values()))
    assert float(((values - 1000) ** 2 / 1000).sum()) < chi2_critical_999(4)


def test_crossover_coin_and_disable_rate():
    a, b = paper_genomes()
    rng = make_rng(14)
    from_a = trials = kept_off = off_trials = 0
    for _ in range(5000):
        r = crossover(a, b, 2.0, 1.0, rng)
        from_a += sum(r.from_a[:5])  # genes 1-5 are matching
        trials += 5
        kept_off += len(r.kept_disabled)
        off_trials += len(r.kept_disabled) + len(r.re_enabled)
    assert off_trials == 10000  # genes 2 and 5 are off in a parent, every time
    assert within_5_sd(from_a, trials, 0.5)
    assert within_5_sd(kept_off, off_trials, 0.75)


# ---------------------------------------------------------- determinism and long chains


def test_mutate_is_deterministic_and_draws_a_fixed_amount():
    def run() -> tuple[Genome, float]:
        tracker = InnovationTracker(7, 2)
        rng = make_rng(21)
        g = minimal_genome(tracker, rng)
        for _ in range(30):
            g = mutate(
                g, tracker, rng, MutationSettings(add_node_rate=0.3, add_connection_rate=0.3)
            ).genome
        return g, float(rng.random())

    assert run() == run()
    # Whatever happens, mutate draws 3K + 2 + 3 numbers.
    tracker, g = two_by_one()
    rng = ScriptedRng(
        ("random", [0.99] * 3),
        ("normal", [0.0] * 3),
        ("random", [0.5] * 3),
        ("random", [0.99, 0.0]),
        ("random", [0.99, 0.0, 0.0]),
    )
    result = mutate(g, tracker, rng, MutationSettings(perturb_rate=0, replace_rate=0))
    assert rng.draws == [] and result.genome == g
    assert result.split is None and result.new_connection is None


def test_mutate_order_weights_then_node_then_connection():
    tracker, g = two_by_one()
    rng = ScriptedRng(
        ("random", [0.0, 0.0, 0.0]),
        ("normal", [1.0, 1.0, 1.0]),
        ("random", [0.5] * 3),
        ("random", [0.0, 0.0]),  # split wire 0
        ("random", [0.0, 0.0, 1.0 - 1e-9]),  # add the first candidate, 1 -> 3
    )
    settings = MutationSettings(
        perturb_rate=1,
        replace_rate=0,
        strength=0.1,
        weight_limit=1,
        add_node_rate=1,
        add_connection_rate=1,
    )
    result = mutate(g, tracker, rng, settings)
    child = result.genome
    assert result.weights.perturbed_connections == (0, 1)
    assert result.split == Split(3, 2, 3)
    assert child.connection(2).weight == 1.0  # the split's weight 1 is not nudged
    assert child.connection(3).weight == pytest.approx(0.9)  # the old weight 0.8, nudged first
    new = child.connection(result.new_connection)
    assert (new.source, new.target) == (1, 3)
    assert new.weight == pytest.approx(1.0, abs=1e-8)
    tracker.check(child)


def test_long_random_chains_stay_valid():
    """A population of 20 evolves for 150 generations by crossover of random pairs (random
    fitness) and mutation with high structural rates: every genome is valid, consistent with
    the tracker, has its fitter parent's structure, and runs in one population pass."""
    tracker = InnovationTracker(7, 2)
    master = make_rng(31)
    init, pick, mut, cross = (
        child_rng(master, n) for n in ("init", "pick", "mutation", "crossover")
    )
    population = [minimal_genome(tracker, init) for _ in range(20)]
    settings = MutationSettings(add_node_rate=0.2, add_connection_rate=0.3)
    for _ in range(150):
        fitness = pick.random(len(population))
        children = []
        for _ in range(len(population)):
            i, j = pick.integers(0, len(population), size=2)
            crossed = crossover(population[i], population[j], fitness[i], fitness[j], cross)
            fitter = population[i] if fitness[i] >= fitness[j] else population[j]
            assert [c.innovation for c in crossed.genome.connections] == [
                c.innovation for c in fitter.connections
            ]
            assert crossed.genome.node_ids == fitter.node_ids
            children.append(mutate(crossed.genome, tracker, mut, settings).genome)
        population = children
    for g in population:
        tracker.check(g)
    assert max(g.n_hidden for g in population) >= 3
    networks = [genome_to_network(g) for g in population]
    obs = make_rng(32).uniform(-1, 1, size=(20, 7))
    pop_out = DagPopulation(networks).predict(obs)
    for k, net in enumerate(networks):
        np.testing.assert_array_equal(pop_out[k], dag_forward(net, obs[k]).output)


# ------------------------------------------------------------------------------ errors


@pytest.mark.parametrize(
    "kwargs",
    [
        {"perturb_rate": 1.5},
        {"replace_rate": -0.1},
        {"perturb_rate": 0.8, "replace_rate": 0.3},
        {"strength": -1.0},
        {"strength": math.inf},
        {"weight_limit": math.nan},
        {"add_node_rate": 2},
        {"add_connection_rate": -0.5},
    ],
)
def test_bad_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        MutationSettings(**kwargs)


def test_bad_types_and_parents_are_rejected():
    with pytest.raises(TypeError):
        MutationSettings(perturb_rate=True)
    a, b = paper_genomes()
    with pytest.raises(ValueError):
        crossover(a, b, math.nan, 1.0, make_rng(0))
    with pytest.raises(ValueError):
        crossover(a, b, 1.0, 1.0, make_rng(0), disable_rate=1.5)
    tracker, g = two_by_one()
    with pytest.raises(ValueError, match="inputs and outputs"):
        crossover(a, g, 1.0, 1.0, make_rng(0))
    with pytest.raises(ValueError):
        add_node(g, tracker, make_rng(0), rate=-0.1)
