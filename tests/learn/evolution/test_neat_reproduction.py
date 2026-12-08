"""Tests for learn/evolution/neat/reproduction.py (task 9B.4): seats by largest remainder,
stagnation, elitism, parents inside a species, and ``next_generation`` (the Brief's worked examples
3 and 4), plus determinism, validity over many generations, the protection of new structure and
the toy problem XOR, which needs a hidden neuron.

The XOR test is seeded and counts solved runs over 20 seeds with wide margins (measured: 20 of 20
with speciation, 10 of 20 with one species), because a run's exact path may differ between
machines (docs: CI on Linux rounds some sums differently).
"""

import math

import numpy as np
import pytest

from neurodrive.core.nn.dag import dag_predict
from neurodrive.core.rng import child_rng, make_rng
from neurodrive.learn.evolution.neat.genome import Genome, minimal_genome
from neurodrive.learn.evolution.neat.innovation import InnovationTracker
from neurodrive.learn.evolution.neat.phenotype import genome_to_network
from neurodrive.learn.evolution.neat.reproduction import (
    NeatGenerators,
    ReproductionSettings,
    allocate_offspring,
    next_generation,
    quotas_of,
)
from neurodrive.learn.evolution.neat.speciation import (
    SpeciationSettings,
    SpeciationState,
    Species,
)
from neurodrive.learn.evolution.neat.variation import MutationSettings, split_node

FIXED = SpeciationSettings(target_species=None)  # delta_t stays 3.0
NO_GROWTH = MutationSettings(add_node_rate=0.0, add_connection_rate=0.0)


def variant(start: Genome, tracker: InnovationTracker, wires: tuple[int, ...]) -> Genome:
    """``start`` with each of ``wires`` split in turn (2 new genes per split)."""
    g = start
    for w in wires:
        g = split_node(g, w, tracker)[0]
    return g


def three_species() -> tuple[InnovationTracker, Genome, Genome, Genome]:
    """The 7 x 2 start S, T = S with wires 0 and 1 split (4.0 from S), U = S with wires 2 and 3
    split (4.0 from S, 8.0 from T): three species at delta_t = 3. (A third split would give U 20
    genes, so N_g = 20 and U would be only 0.3 from S: the paper's rule for small genomes.)"""
    tracker = InnovationTracker(7, 2)
    s = minimal_genome(tracker, make_rng(0))
    return tracker, s, variant(s, tracker, (0, 1)), variant(s, tracker, (2, 3))


def generators(seed: int = 0) -> NeatGenerators:
    return NeatGenerators.from_master(make_rng(seed))


# ------------------------------------------------------------------------------- allocation


def test_allocation_worked_example() -> None:
    assert allocate_offspring([0.6, 0.5, 0.4], 10) == (4, 3, 3)
    np.testing.assert_allclose(quotas_of([0.6, 0.5, 0.4], 10), [4.0, 10 / 3, 8 / 3])
    # Without sharing: the raw sums 3.0, 2.0, 0.4.
    assert allocate_offspring([3.0, 2.0, 0.4], 10) == (5, 4, 1)
    np.testing.assert_allclose(quotas_of([3.0, 2.0, 0.4], 10), [5.556, 3.704, 0.741], atol=1e-3)


def test_allocation_edge_cases() -> None:
    assert allocate_offspring([0.0, 0.0, 0.0], 10) == (4, 3, 3)  # equal shares, ties to the first
    assert allocate_offspring([1.0, 1.0], 3) == (2, 1)
    assert allocate_offspring([5.0], 7) == (7,)
    assert allocate_offspring([0.0, 2.0], 4) == (0, 4)
    assert allocate_offspring([1.0, 2.0], 0) == (0, 0)


def test_allocation_sums_exactly_and_rounds_by_largest_remainder() -> None:
    rng = make_rng(11)
    for _ in range(3000):
        k = int(rng.integers(1, 12))
        scores = rng.random(k) * (rng.random(k) < 0.8)  # some zeros
        n = int(rng.integers(0, 200))
        seats = np.array(allocate_offspring(scores, n))
        q = np.array(quotas_of(scores, n))
        assert seats.sum() == n
        assert ((seats == np.floor(q)) | (seats == np.floor(q) + 1)).all()
        # Largest remainder: a species rounded up never has a smaller fraction than one rounded
        # down.
        up = seats > np.floor(q)
        if up.any() and (~up).any():
            frac = q - np.floor(q)
            assert frac[up].min() >= frac[~up].max() - 1e-12


@pytest.mark.parametrize("scores", [[], [1.0, -0.1], [np.nan, 1.0], [np.inf]])
def test_allocation_rejects_bad_scores(scores: list) -> None:
    with pytest.raises(ValueError):
        allocate_offspring(scores, 5)


# ------------------------------------------------------------------- next_generation basics


def example_3_generation() -> tuple[InnovationTracker, list[Genome], list[float]]:
    """The Brief's worked example 3: species 1 = 5 copies of S, species 2 = 4 copies of T,
    species 3 = U alone, with fitness (1.0, 0.8, 0.6, 0.4, 0.2 | 0.9, 0.5, 0.3, 0.3 | 0.4)."""
    tracker, s, t, u = three_species()
    genomes = [s] * 5 + [t] * 4 + [u]
    fitness = [1.0, 0.8, 0.6, 0.4, 0.2, 0.9, 0.5, 0.3, 0.3, 0.4]
    return tracker, genomes, fitness


def test_worked_example_3_next_generation() -> None:
    tracker, genomes, fitness = example_3_generation()
    bred = next_generation(
        genomes, fitness, SpeciationState.initial(FIXED), 0, tracker, generators(), FIXED
    )
    assert bred.speciation.assignment == (1, 1, 1, 1, 1, 2, 2, 2, 2, 3)
    rep = {r.id: r for r in bred.species}
    assert [r.mean_fitness for r in bred.species] == pytest.approx([0.6, 0.5, 0.4])
    assert [r.quota for r in bred.species] == pytest.approx([4.0, 10 / 3, 8 / 3])
    assert [r.seats for r in bred.species] == [4, 3, 3]
    assert [r.elites for r in bred.species] == [1, 0, 0]
    assert rep[1].survivors == (0, 1) and rep[2].survivors == (5, 6) and rep[3].survivors == (9,)
    assert bred.champion == 0
    assert len(bred.genomes) == 10
    # Row 0: the champion, unchanged; then species 1's 3 children, species 2's 3, species 3's 3.
    assert bred.genomes[0] is genomes[0]
    assert bred.offspring[0].origin == "elite" and bred.offspring[0].parents == (0,)
    assert [o.species for o in bred.offspring] == [1] * 4 + [2] * 3 + [3] * 3
    for o in bred.offspring[1:]:
        assert o.origin in ("crossover", "mutation")
        assert set(o.parents) <= set(rep[o.species].survivors)
        assert (o.crossover is not None) == (o.origin == "crossover")
        assert o.mutation is not None
    # Every child of species 3 has U's structure (only U can be its parent).
    u = genomes[9]
    for g in bred.genomes[7:]:
        assert set(u.hidden_ids) <= set(g.hidden_ids)
    # Next state: all three species live on, represented by this generation's representatives.
    assert [
        (sp.id, sp.created, sp.best_fitness, sp.last_improved) for sp in bred.state.species
    ] == [
        (1, 0, 1.0, 0),
        (2, 0, 0.9, 0),
        (3, 0, 0.4, 0),
    ]
    assert [sp.representative for sp in bred.state.species] == [genomes[0], genomes[5], genomes[9]]
    assert bred.state.threshold == 3.0 and bred.state.next_id == 4


def test_sharing_protects_new_structure() -> None:
    """19 networks of the old shape score 1.0, one with a new hidden neuron scores 0.5. In its own
    species it gets 20 * 0.5 / 1.5 = 6.67 -> 7 seats; in one species with the others it is never
    a parent (the parents are the top 4) and its neuron is lost."""
    tracker, s, t, _ = three_species()
    genomes = [s] * 19 + [t]
    fitness = [1.0] * 19 + [0.5]
    new_node = t.hidden_ids[0]
    rs = ReproductionSettings(mutation=NO_GROWTH)
    for settings, carriers in ((FIXED, 7), (SpeciationSettings(threshold=1e9), 0)):
        bred = next_generation(
            genomes,
            fitness,
            SpeciationState.initial(settings),
            0,
            tracker,
            generators(),
            settings,
            rs,
        )
        assert sum(new_node in g.hidden_ids for g in bred.genomes) == carriers


def test_champion_gets_a_seat_even_when_rounding_gives_none() -> None:
    """Species 1: the champion (1.0) and 7 networks at 0 (mean 0.125); species 2 and 3: one
    network at 0.9 each. Quotas 0.649, 4.675, 4.675 round to 0, 5, 5; the champion's species
    takes one seat from species 2 (the most seats, lower id)."""
    tracker, s, t, u = three_species()
    genomes = [s] * 8 + [t, u]
    fitness = [1.0] + [0.0] * 7 + [0.9, 0.9]
    assert allocate_offspring([0.125, 0.9, 0.9], 10) == (0, 5, 5)
    bred = next_generation(
        genomes, fitness, SpeciationState.initial(FIXED), 0, tracker, generators(), FIXED
    )
    assert [r.seats for r in bred.species] == [1, 4, 5]
    assert bred.genomes[0] is genomes[0]
    assert bred.offspring[0].origin == "elite"


def test_elites_and_survivors_by_species_size() -> None:
    tracker, s, t, u = three_species()
    rs = ReproductionSettings(mutation=NO_GROWTH)
    for size, survivors in ((1, 1), (2, 2), (4, 2), (5, 2), (10, 2), (11, 3), (20, 4)):
        genomes = [s] + [t] * size  # species 2 has `size` members, species 1 the champion
        fitness = [2.0] + [1.0 - 0.01 * k for k in range(size)]
        bred = next_generation(
            genomes, fitness, SpeciationState.initial(FIXED), 0, tracker, generators(), FIXED, rs
        )
        second = bred.species[1]
        assert len(second.survivors) == survivors
        assert second.survivors == tuple(range(1, 1 + survivors))
        assert second.elites == (1 if size >= 5 and second.seats > 0 else 0)
        assert bred.species[0].elites == 1  # the champion, in a species of 1
    # elite 0: only the champion is copied.
    rs0 = ReproductionSettings(elite=0, mutation=NO_GROWTH)
    bred = next_generation(
        [s] * 6 + [t] * 6,
        [1.0] * 5 + [2.0] + [1.5] * 6,
        SpeciationState.initial(FIXED),
        0,
        tracker,
        generators(),
        FIXED,
        rs0,
    )
    assert [r.elites for r in bred.species] == [1, 0]
    assert bred.champion == 5
    assert bred.offspring[0].parents == (5,) and bred.offspring[0].origin == "elite"


def test_crossover_rate_and_selection_draws() -> None:
    tracker, genomes, fitness = example_3_generation()
    for rate, origin in ((1.0, "crossover"), (0.0, "mutation")):
        rs = ReproductionSettings(crossover_rate=rate)
        gens = generators(4)
        bred = next_generation(
            genomes, fitness, SpeciationState.initial(FIXED), 0, tracker, gens, FIXED, rs
        )
        children = [o for o in bred.offspring if o.origin != "elite"]
        assert len(children) == 9
        assert all(o.origin == origin for o in children)
        # Exactly 3 selection numbers per child: the generator is where a fresh one is after 27.
        fresh = generators(4).selection
        fresh.random(27)
        assert gens.selection.random() == fresh.random()


# -------------------------------------------------------------------------------- stagnation


def test_worked_example_4_stagnation() -> None:
    tracker, s, t, u = three_species()
    genomes = [s] * 4 + [t] * 3 + [u] * 3
    fitness = [0.9, 0.5, 0.5, 0.5] + [1.2, 1.0, 1.0] + [1.1, 0.8, 0.8]
    old = (
        Species(1, s, 0, 1.0, 5),  # best ever 1.0, last improved at generation 5
        Species(2, t, 0, 1.2, 15),
        Species(3, u, 0, 1.1, 15),
    )
    state = SpeciationState(old, 3.0, 4)
    for generation, stagnant in ((19, False), (20, True)):
        bred = next_generation(genomes, fitness, state, generation, tracker, generators(), FIXED)
        first = bred.species[0]
        assert (first.best_fitness, first.best_ever, first.last_improved) == (0.9, 1.0, 5)
        assert first.stagnant is stagnant and first.protected is False
        assert (first.seats == 0) is stagnant
        assert [r.protected for r in bred.species] == [False, True, True]
        assert sum(r.seats for r in bred.species) == 10
        assert (1 in [sp.id for sp in bred.state.species]) is (not stagnant)
    # An improvement resets the clock.
    better = [1.05] + fitness[1:]
    bred = next_generation(genomes, better, state, 20, tracker, generators(), FIXED)
    assert (bred.species[0].best_ever, bred.species[0].last_improved) == (1.05, 20)
    assert not bred.species[0].stagnant


def test_protected_species_reproduce_even_when_stagnant() -> None:
    tracker, s, t, _ = three_species()
    genomes = [s] * 5 + [t] * 5
    fitness = [0.5] * 5 + [0.4] * 5
    old = (Species(1, s, 0, 1.0, 0), Species(2, t, 0, 1.0, 0))
    bred = next_generation(
        genomes, fitness, SpeciationState(old, 3.0, 3), 40, tracker, generators(), FIXED
    )
    assert [r.stagnant for r in bred.species] == [False, False]
    assert [r.protected for r in bred.species] == [True, True]
    assert [r.seats for r in bred.species] == [6, 4]  # quotas 5.56, 4.44
    rs1 = ReproductionSettings(protected_species=1)
    bred = next_generation(
        genomes, fitness, SpeciationState(old, 3.0, 3), 40, tracker, generators(), FIXED, rs1
    )
    assert [r.stagnant for r in bred.species] == [False, True]
    assert [r.seats for r in bred.species] == [10, 0]
    assert [sp.id for sp in bred.state.species] == [1]


# -------------------------------------------------------------------- many generations


def xor_fitness(genome: Genome) -> tuple[float, bool]:
    """f = 4 - (1/4) * sum of squared errors on XOR with targets -1 / +1 (0 <= f <= 4), and
    whether every case has the right sign."""
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    target = np.array([-1.0, 1.0, 1.0, -1.0])
    y = dag_predict(genome_to_network(genome), x).reshape(-1)
    return float(4 - 0.25 * np.sum((y - target) ** 2)), bool(np.all(np.sign(y) == target))


def evolve(
    seed: int,
    generations: int,
    n: int = 30,
    speciation: SpeciationSettings | None = None,
    stop_when_solved: bool = False,
) -> dict:
    """A small NEAT loop on XOR (2 inputs, 1 output): the pieces a learner will join (9B.4a)."""
    tracker = InnovationTracker(2, 1)
    rng = make_rng(seed)
    pop = [minimal_genome(tracker, child_rng(rng, f"init{i}")) for i in range(n)]
    gens = NeatGenerators.from_master(rng)
    sp = speciation or SpeciationSettings()
    state = SpeciationState.initial(sp)
    history: list[dict] = []
    for g in range(generations):
        scored = [xor_fitness(x) for x in pop]
        f = np.array([s[0] for s in scored])
        solved = any(s[1] for s in scored)
        history.append({"best": float(f.max()), "pop": pop})
        if solved and stop_when_solved:
            return {"solved_at": g, "history": history, "tracker": tracker, "state": state}
        bred = next_generation(pop, f, state, g, tracker, gens, sp)
        history[-1]["bred"] = bred
        pop, state = list(bred.genomes), bred.state
    return {"solved_at": None, "history": history, "tracker": tracker, "state": state}


def test_many_generations_stay_valid_and_the_best_never_falls() -> None:
    run = evolve(seed=1, generations=40)
    tracker = run["tracker"]
    best = [h["best"] for h in run["history"]]
    assert all(b2 >= b1 for b1, b2 in zip(best, best[1:], strict=False))
    seen_ids: list[int] = []
    for h in run["history"]:
        assert len(h["pop"]) == 30
        for g in h["pop"]:
            tracker.check(g)
        if "bred" in h:
            bred = h["bred"]
            copies = [
                row
                for row, o in enumerate(bred.offspring)
                if o.origin == "elite" and o.parents == (bred.champion,)
            ]
            assert len(copies) == 1
            assert bred.genomes[copies[0]] is h["pop"][bred.champion]
            assert sum(r.seats for r in bred.species) == 30
            ids = [r.id for r in bred.species]
            assert ids == sorted(set(ids))
            seen_ids += list(bred.speciation.new_ids)
    assert seen_ids == sorted(set(seen_ids))  # species ids are never reused
    assert max(g.n_hidden for g in run["history"][-1]["pop"]) >= 1


def test_same_seed_same_generations_and_named_generators_are_independent() -> None:
    a, b = evolve(seed=2, generations=12), evolve(seed=2, generations=12)
    assert a["history"][-1]["pop"] == b["history"][-1]["pop"]
    assert a["tracker"].state() == b["tracker"].state()
    assert a["state"] == b["state"]
    # Changing the mutation generator only leaves the first generation's parent choices alone.
    tracker, genomes, fitness = example_3_generation()
    g1, g2 = generators(5), generators(5)
    g2.mutation = make_rng(99)
    state = SpeciationState.initial(FIXED)
    one = next_generation(genomes, fitness, state, 0, tracker, g1, FIXED)
    two = next_generation(genomes, fitness, state, 0, tracker, g2, FIXED)
    assert [o.parents for o in one.offspring] == [o.parents for o in two.offspring]
    assert [o.origin for o in one.offspring] == [o.origin for o in two.offspring]
    assert one.genomes[1:] != two.genomes[1:]


def test_generator_state_round_trip() -> None:
    g = generators(3)
    g.selection.random(5)
    saved = g.state()
    x = g.selection.random(), g.crossover.random(), g.mutation.random()
    g.set_state(saved)
    assert (g.selection.random(), g.crossover.random(), g.mutation.random()) == x


@pytest.mark.slow
def test_speciation_helps_neat_solve_xor() -> None:
    """XOR needs a hidden neuron. 20 seeds, 50 genomes, at most 60 generations: with speciation
    (adaptive threshold) measured 20 of 20 solved; with one species (delta_t = 1e9) 10 of 20."""
    one_species = SpeciationSettings(threshold=1e9, target_species=None)
    with_sp = [evolve(s, 60, 50, None, True)["solved_at"] for s in range(20)]
    without = [evolve(s, 60, 50, one_species, True)["solved_at"] for s in range(20)]
    solved_with = sum(x is not None for x in with_sp)
    solved_without = sum(x is not None for x in without)
    assert solved_with >= 18
    assert solved_without <= 15
    assert solved_with - solved_without >= 4


# -------------------------------------------------------------------------------- validation


def test_invalid_inputs_are_rejected() -> None:
    tracker, genomes, fitness = example_3_generation()
    state = SpeciationState.initial(FIXED)
    for bad in ([-0.1] + fitness[1:], [math.nan] + fitness[1:], fitness[:-1]):
        with pytest.raises(ValueError):
            next_generation(genomes, bad, state, 0, tracker, generators(), FIXED)
    with pytest.raises(ValueError, match="empty"):
        next_generation([], [], state, 0, tracker, generators(), FIXED)
    with pytest.raises(ValueError):
        next_generation(genomes, fitness, state, -1, tracker, generators(), FIXED)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"elite": -1},
        {"elite_min_size": 0},
        {"survival_rate": 0.0},
        {"survival_rate": 1.5},
        {"min_parents": 0},
        {"crossover_rate": -0.1},
        {"disable_rate": 2.0},
        {"stagnation_limit": 0},
        {"protected_species": 0},
    ],
)
def test_invalid_settings_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ReproductionSettings(**kwargs)


def test_invalid_setting_types_are_rejected() -> None:
    with pytest.raises(TypeError):
        ReproductionSettings(elite=1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ReproductionSettings(mutation={"strength": 0.1})  # type: ignore[arg-type]
