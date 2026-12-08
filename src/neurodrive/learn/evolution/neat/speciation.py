"""NEAT speciation (task 9B.4, ADR-079): the compatibility distance, species, fitness sharing.

A new neuron usually makes a network a little *worse* at first, because its weights are not tuned
yet. If it had to compete with the whole population it would vanish before evolution could tune
it. NEAT therefore groups genomes into *species* of similar structure, and a genome competes mainly
inside its species (``reproduction.py`` decides how many children each species gets).

Symbols. For genomes A and B lined up by innovation number (``genome.align``): E the number of
excess genes, D the number of disjoint genes, W the mean absolute weight difference of the matching
connection genes (0 if there are none), N_g the number of connection genes of the larger genome
(replaced by 1 when it is below ``normalise_from``, 20 by default: the NEAT paper's rule for small
genomes); c1, c2, c3 the weights of the three terms; delta_t the compatibility threshold. For a
generation: f_i >= 0 the fitness of genome i, S(i) its species, |S| a species' size.

Compatibility distance (disabled connection genes count like enabled ones; biases do not count):

    delta = c1 * E / N_g + c2 * D / N_g + c3 * W.

Speciation (deterministic, no random numbers). Every species carries a representative genome from
the previous generation:

1. each previous species, in id order, takes as its new representative the not yet taken genome
   closest to its old representative (ties: lower index), if that distance is below delta_t;
   otherwise it has no members this generation and ends;
2. every other genome, in index order, joins the species whose representative is closest (ties:
   lower species id), if that distance is below delta_t; otherwise it founds a new species (the
   next unused id) and is its representative.

Adaptive threshold: after speciating, delta_t moves by ``threshold_step`` towards the target number
of species (up if there are more, down if fewer, never below ``threshold_min``).

Explicit fitness sharing: f'_i = f_i / |S(i)|. The sum of f' over a species is its mean fitness,
which is what its share of the next generation is proportional to (``reproduction.py``).

Worked example (the NEAT paper's genomes of task 9B.1): A has innovations 1-5 and 8, B has 1-7, 9
and 10, A's weights +0.1 * number and B's -0.1 * number. E = 2 (9, 10), D = 3 (8 | 6, 7), the
matching differences 0.2, 0.4, 0.6, 0.8, 1.0 give W = 0.6, and B has 9 < 20 genes, so N_g = 1:
delta = 2 + 3 + 0.4 * 0.6 = 5.24.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.learn.evolution.neat.genome import Genome, align

# --------------------------------------------------------------------------------- settings


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise TypeError(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return v


def _whole(value: object, name: str, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be a whole number, got {value!r}")
    if int(value) < low:
        raise ValueError(f"{name} must be at least {low}, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class SpeciationSettings:
    """The distance's weights and the threshold (defaults: the NEAT paper's c1, c2, c3 and
    delta_t; the adaptive threshold of ADR-079).

    ``excess_coefficient`` c1, ``disjoint_coefficient`` c2, ``weight_coefficient`` c3 (all >= 0);
    ``normalise_from``: N_g is 1 while the larger genome has fewer connection genes than this;
    ``threshold`` the starting delta_t (> 0); ``target_species``: the number of species the
    threshold steers towards (``None``: the threshold stays fixed); ``threshold_step`` (> 0) and
    ``threshold_min`` (> 0) the step and the floor of that steering.
    """

    excess_coefficient: float = 1.0
    disjoint_coefficient: float = 1.0
    weight_coefficient: float = 0.4
    normalise_from: int = 20
    threshold: float = 3.0
    target_species: int | None = 10
    threshold_step: float = 0.3
    threshold_min: float = 0.3

    def __post_init__(self) -> None:
        for name in ("excess_coefficient", "disjoint_coefficient", "weight_coefficient"):
            v = _number(getattr(self, name), name)
            if v < 0:
                raise ValueError(f"{name} must be >= 0, got {v}")
            object.__setattr__(self, name, v)
        object.__setattr__(self, "normalise_from", _whole(self.normalise_from, "normalise_from", 0))
        for name in ("threshold", "threshold_step", "threshold_min"):
            v = _number(getattr(self, name), name)
            if v <= 0:
                raise ValueError(f"{name} must be > 0, got {v}")
            object.__setattr__(self, name, v)
        if self.target_species is not None:
            object.__setattr__(
                self, "target_species", _whole(self.target_species, "target_species", 1)
            )


# --------------------------------------------------------------------------------- distance


@dataclass(frozen=True)
class Compatibility:
    """The parts of the compatibility distance of two genomes: E (``excess``), D (``disjoint``),
    the number of matching genes, W (``mean_weight_difference``), N_g (``normaliser``) and delta
    (``distance``)."""

    excess: int
    disjoint: int
    matching: int
    mean_weight_difference: float
    normaliser: int
    distance: float


def compatibility(
    a: Genome, b: Genome, settings: SpeciationSettings | None = None
) -> Compatibility:
    """The compatibility distance delta = c1 E / N_g + c2 D / N_g + c3 W, with its parts.

    1. Line A and B up by innovation number (``align``): E, D and the matching genes.
    2. W = the mean of |w_A - w_B| over the matching genes (0 if none).
    3. N_g = the larger genome's number of connection genes, or 1 when that is below
       ``normalise_from`` (or 0).
    """
    s = settings or SpeciationSettings()
    if (a.n_inputs, a.n_outputs) != (b.n_inputs, b.n_outputs):
        raise ValueError("the genomes must have the same numbers of inputs and outputs")
    alignment = align(a, b)
    diffs = [
        abs(g.a.weight - g.b.weight)
        for g in alignment.genes
        if g.kind == "matching" and g.a is not None and g.b is not None
    ]
    w = sum(diffs) / len(diffs) if diffs else 0.0
    larger = max(len(a.connections), len(b.connections))
    n_g = larger if larger >= max(s.normalise_from, 1) else 1
    e, d = alignment.n_excess, alignment.n_disjoint
    delta = s.excess_coefficient * e / n_g + s.disjoint_coefficient * d / n_g
    delta += s.weight_coefficient * w
    return Compatibility(e, d, len(diffs), w, n_g, delta)


def distance(a: Genome, b: Genome, settings: SpeciationSettings | None = None) -> float:
    """delta, the compatibility distance of A and B (``compatibility(a, b).distance``)."""
    return compatibility(a, b, settings).distance


# ---------------------------------------------------------------------------------- species


@dataclass(frozen=True)
class Species:
    """A species as speciation remembers it between generations: its ``id``, its representative
    genome (from the last generation), the generation it was ``created`` in, the best fitness any
    member ever had (``best_fitness``) and the generation that best was set (``last_improved``)."""

    id: int
    representative: Genome
    created: int
    best_fitness: float
    last_improved: int


@dataclass(frozen=True)
class SpeciationState:
    """What speciation carries from one generation to the next: the living ``species`` (id
    order), the threshold delta_t and the next unused species id."""

    species: tuple[Species, ...] = ()
    threshold: float = 3.0
    next_id: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "species", tuple(sorted(self.species, key=lambda s: s.id)))
        ids = [s.id for s in self.species]
        if len(set(ids)) != len(ids):
            raise ValueError("species ids must be unique")
        if ids and ids[-1] >= self.next_id:
            raise ValueError("next_id must be larger than every species id")
        if not (math.isfinite(self.threshold) and self.threshold > 0):
            raise ValueError(f"the threshold must be > 0, got {self.threshold!r}")

    @classmethod
    def initial(cls, settings: SpeciationSettings | None = None) -> "SpeciationState":
        """No species yet, the settings' starting threshold, ids from 1."""
        s = settings or SpeciationSettings()
        return cls((), s.threshold, 1)


@dataclass(frozen=True)
class SpeciesGroup:
    """One species in one generation: its ``id``, the index of its representative genome and its
    ``members`` (genome indices, increasing; the representative is one of them)."""

    id: int
    representative: int
    members: tuple[int, ...]

    @property
    def size(self) -> int:
        """|S|, the number of members."""
        return len(self.members)


@dataclass(frozen=True)
class Speciation:
    """The species of one generation: ``groups`` in id order, ``assignment[i]`` the species id of
    genome i, ``next_id`` the next unused species id and ``new_ids`` the species founded now."""

    groups: tuple[SpeciesGroup, ...]
    assignment: tuple[int, ...]
    next_id: int
    new_ids: tuple[int, ...] = field(default=())

    def group(self, species_id: int) -> SpeciesGroup:
        """The group with this species id (``KeyError`` if there is none)."""
        for g in self.groups:
            if g.id == species_id:
                return g
        raise KeyError(f"no species {species_id} in this generation")


def speciate(
    genomes: Sequence[Genome],
    state: SpeciationState,
    settings: SpeciationSettings | None = None,
) -> Speciation:
    """Group a generation into species (the module docstring's two steps), with the threshold of
    ``state`` and its species' representatives. Draws no random numbers."""
    s = settings or SpeciationSettings()
    if not genomes:
        raise ValueError("cannot speciate an empty generation")
    threshold = state.threshold
    assignment: list[int | None] = [None] * len(genomes)
    reps: list[tuple[int, int]] = []  # (species id, genome index), in id order

    # Step 1: each previous species re-anchors on the closest genome not yet taken.
    for sp in state.species:
        best: tuple[float, int] | None = None
        for i, g in enumerate(genomes):
            if assignment[i] is not None:
                continue
            d = distance(sp.representative, g, s)
            if best is None or d < best[0]:
                best = (d, i)
        if best is not None and best[0] < threshold:
            assignment[best[1]] = sp.id
            reps.append((sp.id, best[1]))

    # Step 2: every other genome joins the closest representative, or founds a species.
    next_id = state.next_id
    new_ids: list[int] = []
    for i, g in enumerate(genomes):
        if assignment[i] is not None:
            continue
        closest: tuple[float, int] | None = None
        for sid, r in reps:  # in id order, so ties go to the lower id
            d = distance(genomes[r], g, s)
            if closest is None or d < closest[0]:
                closest = (d, sid)
        if closest is not None and closest[0] < threshold:
            assignment[i] = closest[1]
        else:
            assignment[i] = next_id
            reps.append((next_id, i))
            new_ids.append(next_id)
            next_id += 1

    final = [int(sid) for sid in assignment if sid is not None]
    groups = tuple(
        SpeciesGroup(sid, r, tuple(i for i, a in enumerate(final) if a == sid))
        for sid, r in sorted(reps)
    )
    return Speciation(groups, tuple(final), next_id, tuple(new_ids))


def adjust_threshold(
    threshold: float, n_species: int, settings: SpeciationSettings | None = None
) -> float:
    """The next generation's delta_t: one step up if there are more species than the target, one
    step down (not below the floor) if fewer, unchanged if equal or if there is no target.
    Example: 3 species, target 10, step 0.3: 3.0 -> 2.7."""
    s = settings or SpeciationSettings()
    if s.target_species is None or n_species == s.target_species:
        return threshold
    if n_species > s.target_species:
        return threshold + s.threshold_step
    return max(s.threshold_min, threshold - s.threshold_step)


def shared_fitness(fitness: ArrayLike, speciation: Speciation) -> NDArray[np.float64]:
    """Explicit fitness sharing: f'_i = f_i / |S(i)|, each fitness divided by its species' size.
    Example: fitness (0.9, 0.5, 0.3, 0.3) in one species of 4 -> (0.225, 0.125, 0.075, 0.075)."""
    f = np.asarray(fitness, dtype=np.float64)
    if f.shape != (len(speciation.assignment),):
        raise ValueError(
            f"need one fitness per genome ({len(speciation.assignment)}), got shape {f.shape}"
        )
    sizes = {g.id: g.size for g in speciation.groups}
    return f / np.array([sizes[sid] for sid in speciation.assignment], dtype=np.float64)
