"""Tests for learn/evolution/neat/speciation.py (task 9B.4): the compatibility distance, speciation
with representatives, the adaptive threshold and explicit fitness sharing, on small hand-built
genomes (the Brief's worked examples 1 and 2) and on random grown genomes against an oracle."""

import math

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.learn.evolution.neat.genome import (
    ConnectionGene,
    Genome,
    NodeGene,
    genome_from_dict,
    genome_to_dict,
    minimal_genome,
)
from neurodrive.learn.evolution.neat.innovation import InnovationTracker
from neurodrive.learn.evolution.neat.speciation import (
    SpeciationSettings,
    SpeciationState,
    Species,
    adjust_threshold,
    compatibility,
    distance,
    shared_fitness,
    speciate,
)
from neurodrive.learn.evolution.neat.variation import MutationSettings, mutate, split_node

C = ConnectionGene


def out(node_id: int, bias: float = 0.0) -> NodeGene:
    return NodeGene(node_id, "output", bias, "tanh")


def hid(node_id: int, bias: float = 0.0) -> NodeGene:
    return NodeGene(node_id, "hidden", bias, "tanh")


def paper_genomes() -> tuple[Genome, Genome]:
    """The NEAT paper's figure, as in test_neat_genome.py: A has 1-5 and 8, B has 1-7, 9, 10; A's
    weights +0.1 x number, B's -0.1 x number; gene 2 off in both, gene 5 off in B."""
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


def copy_of(g: Genome) -> Genome:
    return genome_from_dict(genome_to_dict(g))


def example_2() -> tuple[InnovationTracker, Genome, list[Genome]]:
    """The Brief's worked example 2: the 7 x 2 start S and the generation [A, S', B, B+]."""
    tracker = InnovationTracker(7, 2)
    s = minimal_genome(tracker, make_rng(0))
    a, split_a = split_node(s, 0, tracker)
    b, split_b = split_node(s, 1, tracker)
    assert (split_a.incoming, split_a.outgoing) == (14, 15)
    assert (split_b.incoming, split_b.outgoing) == (16, 17)
    new = C(tracker.connection(1, split_b.node), 1, split_b.node, 0.5)
    assert new.innovation == 18
    b_plus = Genome(7, 2, b.nodes, (*b.connections, new))
    return tracker, s, [a, copy_of(s), b, b_plus]


# ------------------------------------------------------------------------------- distance


def test_worked_example_1_paper_genomes() -> None:
    a, b = paper_genomes()
    c = compatibility(a, b)
    assert (c.excess, c.disjoint, c.matching, c.normaliser) == (2, 3, 5, 1)
    assert c.mean_weight_difference == pytest.approx(0.6, abs=1e-12)
    assert c.distance == pytest.approx(5.24, abs=1e-12)
    assert distance(b, a) == pytest.approx(5.24, abs=1e-12)
    # Always normalised (normalise_from 0): N_g = 9 genes of B.
    always = SpeciationSettings(normalise_from=0)
    assert compatibility(a, b, always).normaliser == 9
    assert distance(a, b, always) == pytest.approx(2 / 9 + 3 / 9 + 0.24, abs=1e-12)
    assert distance(a, b, always) == pytest.approx(0.796, abs=1e-3)


def test_each_coefficient_weighs_its_own_term() -> None:
    a, b = paper_genomes()
    assert distance(a, b, SpeciationSettings(1, 0, 0)) == pytest.approx(2.0)
    assert distance(a, b, SpeciationSettings(0, 1, 0)) == pytest.approx(3.0)
    assert distance(a, b, SpeciationSettings(0, 0, 1)) == pytest.approx(0.6)
    assert distance(a, b, SpeciationSettings(2, 0.5, 0.4)) == pytest.approx(4 + 1.5 + 0.24)


def test_normaliser_switches_on_at_twenty_genes() -> None:
    def fan_in(n: int) -> Genome:  # n inputs all wired to the one output, innovation = input id
        return Genome(25, 1, (out(25),), tuple(C(i, i, 25, 0.0) for i in range(n)))

    # 20 vs 19 genes: N_g = 20, one excess gene -> 1 / 20.
    c = compatibility(fan_in(20), fan_in(19))
    assert (c.excess, c.disjoint, c.normaliser) == (1, 0, 20)
    assert c.distance == pytest.approx(0.05)
    # 19 vs 18 genes: below 20, N_g = 1 -> 1.
    c = compatibility(fan_in(19), fan_in(18))
    assert (c.excess, c.normaliser) == (1, 1)
    assert c.distance == pytest.approx(1.0)
    # Two genomes without wires: nothing to compare, distance 0.
    empty = Genome(2, 1, (out(2),), ())
    assert compatibility(empty, empty).distance == 0.0


def test_disabled_genes_count_and_biases_do_not() -> None:
    a, b = paper_genomes()
    base = distance(a, b)
    a_off = Genome(
        3,
        1,
        a.nodes,
        tuple(C(g.innovation, g.source, g.target, g.weight, False) for g in a.connections),
    )
    a_bias = Genome(3, 1, (out(3, 2.0), hid(4, -3.0)), a.connections)
    assert distance(a_off, b) == pytest.approx(base)
    assert distance(a_bias, b) == pytest.approx(base)


def test_distance_is_symmetric_and_zero_for_twins() -> None:
    tracker = InnovationTracker(7, 2)
    rng = make_rng(3)
    grow = MutationSettings(add_node_rate=0.5, add_connection_rate=0.5)
    genomes = []
    for k in range(12):
        g = minimal_genome(tracker, rng)
        for _ in range(k):
            g = mutate(g, tracker, rng, grow).genome
        genomes.append(g)
    for x in genomes:
        assert distance(x, x) == 0.0
        assert distance(x, copy_of(x)) == 0.0
        for y in genomes:
            assert distance(x, y) == pytest.approx(distance(y, x), abs=1e-12)
            assert distance(x, y) >= 0.0


def test_distance_rejects_other_shapes() -> None:
    a, _ = paper_genomes()
    with pytest.raises(ValueError, match="inputs and outputs"):
        compatibility(a, Genome(2, 1, (out(2),), ()))


# ------------------------------------------------------------------------------ speciation


def test_worked_example_2_speciation() -> None:
    _, s, generation = example_2()
    a, s2, b, b_plus = generation
    assert distance(a, s2) == pytest.approx(2.0)
    assert distance(b, s2) == pytest.approx(2.0)
    assert distance(b_plus, s2) == pytest.approx(3.0)
    assert distance(a, b) == pytest.approx(4.0)
    state = SpeciationState((Species(1, s, 0, 1.0, 0),), threshold=3.0, next_id=2)
    result = speciate(generation, state, SpeciationSettings(target_species=None))
    assert result.assignment == (1, 1, 1, 2)
    assert [(g.id, g.representative, g.members) for g in result.groups] == [
        (1, 1, (0, 1, 2)),
        (2, 3, (3,)),
    ]
    assert result.new_ids == (2,)
    assert result.next_id == 3
    assert result.group(2).size == 1
    with pytest.raises(KeyError):
        result.group(7)


def test_threshold_is_strict() -> None:
    _, s, generation = example_2()
    state = SpeciationState((Species(1, s, 0, 1.0, 0),), threshold=3.0 + 1e-9, next_id=2)
    assert speciate(generation, state).assignment == (1, 1, 1, 1)


def test_first_generation_founds_species_in_index_order() -> None:
    _, s, generation = example_2()
    a, s2, b, b_plus = generation
    # No previous species: A founds 1; S' (2.0 from A) joins it; B (4.0 from A) founds 2;
    # B+ is 1.0 from B and 5.0 from A -> species 2.
    result = speciate([a, s2, b, b_plus], SpeciationState.initial())
    assert result.assignment == (1, 1, 2, 2)
    assert [g.representative for g in result.groups] == [0, 2]
    assert result.new_ids == (1, 2)


def test_old_species_without_a_close_genome_ends() -> None:
    a, b = paper_genomes()  # 5.24 apart
    state = SpeciationState((Species(4, a, 0, 1.0, 0),), threshold=3.0, next_id=5)
    result = speciate([b, copy_of(b)], state)
    assert result.assignment == (5, 5)
    assert [g.id for g in result.groups] == [5]


def test_closest_representative_wins_not_the_first() -> None:
    _, s, generation = example_2()
    a, _, b, b_plus = generation
    # Species 1 is represented by A, species 2 by B. B+ is 5.0 from A and 1.0 from B; with a
    # threshold of 6 both would take it, and it joins the closer one, species 2.
    state = SpeciationState(
        (Species(1, a, 0, 1.0, 0), Species(2, b, 0, 1.0, 0)), threshold=6.0, next_id=3
    )
    result = speciate([copy_of(a), copy_of(b), b_plus], state)
    assert result.assignment == (1, 2, 2)


def test_representatives_are_taken_once_in_id_order() -> None:
    _, s, generation = example_2()
    a, s2, _, _ = generation
    # Two old species with the same representative S: species 1 takes S' (0.0), species 2 the
    # next closest not yet taken, A (2.0).
    state = SpeciationState(
        (Species(2, s, 0, 1.0, 0), Species(1, s, 0, 1.0, 0)), threshold=3.0, next_id=3
    )
    result = speciate([a, s2], state)
    assert result.assignment == (2, 1)
    assert [(g.id, g.representative) for g in result.groups] == [(1, 1), (2, 0)]


def test_speciation_matches_an_oracle_on_random_populations() -> None:
    """Every genome is in exactly one species; a representative taken in step 1 is the closest
    genome to its old representative among those left; every other genome joined the closest
    representative existing when its turn came, within the threshold, or founded a species
    because none was within it."""
    for seed in range(6):
        tracker = InnovationTracker(3, 2)
        rng = make_rng(seed)
        grow = MutationSettings(add_node_rate=0.4, add_connection_rate=0.4, strength=0.5)
        base = [minimal_genome(tracker, rng) for _ in range(4)]
        old = []
        for k, g in enumerate(base):
            for _ in range(3):
                g = mutate(g, tracker, rng, grow).genome
            old.append(Species(10 + k, g, 0, 1.0, 0))
        genomes = []
        for k in range(30):
            g = old[k % 4].representative
            for _ in range(k % 5):
                g = mutate(g, tracker, rng, grow).genome
            genomes.append(g)
        threshold = 2.0 + seed * 0.5
        state = SpeciationState(tuple(old), threshold, 20)
        result = speciate(genomes, state)
        assert sorted(i for g in result.groups for i in g.members) == list(range(30))
        reps = {g.id: g.representative for g in result.groups}
        taken: set[int] = set()
        for sp in old:  # step 1 in id order
            if sp.id in reps:
                r = reps[sp.id]
                d = distance(sp.representative, genomes[r])
                assert d < threshold
                for i in range(30):
                    if i not in taken:
                        assert distance(sp.representative, genomes[i]) >= d - 1e-12
                taken.add(r)
        for i in range(30):  # step 2 in index order
            if i in taken:
                continue
            existing = [
                (sid, r)
                for sid, r in sorted(reps.items())
                if r in taken or (r < i and r not in taken)
            ]
            ds = [distance(genomes[r], genomes[i]) for _, r in existing]
            sid = result.assignment[i]
            if reps[sid] == i:  # founded a species
                assert sid in result.new_ids
                assert all(d >= threshold for d in ds)
            else:
                best = min(ds)
                assert best < threshold
                assert distance(genomes[reps[sid]], genomes[i]) == best
                assert sid == next(s for (s, _), d in zip(existing, ds, strict=True) if d == best)
        assert list(result.new_ids) == list(range(20, result.next_id))


def test_speciate_rejects_an_empty_generation() -> None:
    with pytest.raises(ValueError, match="empty"):
        speciate([], SpeciationState.initial())


# ----------------------------------------------------------------- threshold and sharing


def test_adjust_threshold_steers_towards_the_target() -> None:
    s = SpeciationSettings()  # target 10, step 0.3, floor 0.3
    assert adjust_threshold(3.0, 3, s) == pytest.approx(2.7)
    assert adjust_threshold(3.0, 12, s) == pytest.approx(3.3)
    assert adjust_threshold(3.0, 10, s) == 3.0
    assert adjust_threshold(0.4, 1, s) == 0.3
    assert adjust_threshold(0.3, 1, s) == 0.3
    fixed = SpeciationSettings(target_species=None)
    assert adjust_threshold(3.0, 1, fixed) == 3.0
    assert adjust_threshold(3.0, 50, fixed) == 3.0


def test_shared_fitness_divides_by_species_size() -> None:
    _, s, generation = example_2()
    result = speciate(generation, SpeciationState((Species(1, s, 0, 1.0, 0),), 3.0, 2))
    shared = shared_fitness([0.9, 0.6, 0.3, 0.4], result)  # species sizes 3, 3, 3, 1
    np.testing.assert_allclose(shared, [0.3, 0.2, 0.1, 0.4])
    with pytest.raises(ValueError, match="one fitness per genome"):
        shared_fitness([1.0, 2.0], result)


def test_worked_example_3_shared_fitness() -> None:
    from neurodrive.learn.evolution.neat.speciation import Speciation, SpeciesGroup

    groups = (
        SpeciesGroup(1, 0, (0, 1, 2, 3, 4)),
        SpeciesGroup(2, 5, (5, 6, 7, 8)),
        SpeciesGroup(3, 9, (9,)),
    )
    speciation = Speciation(groups, (1, 1, 1, 1, 1, 2, 2, 2, 2, 3), 4)
    f = [1.0, 0.8, 0.6, 0.4, 0.2, 0.9, 0.5, 0.3, 0.3, 0.4]
    shared = shared_fitness(f, speciation)
    np.testing.assert_allclose(
        shared, [0.2, 0.16, 0.12, 0.08, 0.04, 0.225, 0.125, 0.075, 0.075, 0.4], atol=1e-12
    )
    sums = [shared[list(g.members)].sum() for g in groups]
    np.testing.assert_allclose(sums, [0.6, 0.5, 0.4], atol=1e-12)
    assert int(np.argmax(shared)) == 9  # the lone genome has the highest shared fitness


# ------------------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "kwargs",
    [
        {"excess_coefficient": -1.0},
        {"weight_coefficient": math.inf},
        {"threshold": 0.0},
        {"threshold_step": -0.1},
        {"threshold_min": 0.0},
        {"target_species": 0},
        {"normalise_from": -1},
    ],
)
def test_invalid_settings_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SpeciationSettings(**kwargs)


def test_invalid_types_and_states_are_rejected() -> None:
    with pytest.raises(TypeError):
        SpeciationSettings(threshold="3")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SpeciationSettings(target_species=2.5)  # type: ignore[arg-type]
    a, b = paper_genomes()
    with pytest.raises(ValueError, match="unique"):
        SpeciationState((Species(1, a, 0, 1.0, 0), Species(1, b, 0, 1.0, 0)), 3.0, 2)
    with pytest.raises(ValueError, match="next_id"):
        SpeciationState((Species(3, a, 0, 1.0, 0),), 3.0, 3)
    with pytest.raises(ValueError, match="threshold"):
        SpeciationState((), 0.0, 1)
    assert SpeciationState.initial(SpeciationSettings(threshold=1.5)).threshold == 1.5
