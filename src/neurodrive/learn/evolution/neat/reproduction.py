"""NEAT reproduction (task 9B.4, ADR-079): from one generation's genomes and fitness to the next.

``speciation.py`` groups a generation into species. This module decides how many children each
species gets (its *seats*), which members survive to be parents, which are copied unchanged
(elites), and makes the children with the operators of task 9B.3. ``next_generation`` is the NEAT
counterpart of the GA's ``ga.next_generation``: a pure function of the genomes, their fitness, the
speciation state, the innovation tracker and named seeded generators.

Symbols: N the population size; f_i >= 0 the fitness of genome i; for a species S, |S| its size,
m_S its mean fitness (= the sum of its members' shared fitness f_i / |S|), q_S its quota and n_S
its seats; g the generation number and g_S the last generation in which S's best member beat its
best ever; L the stagnation limit; e the elite per species and s_min the size from which a species
keeps it; r the survival rate; c the crossover rate.

1. **Speciate** generation g (``speciation.speciate``).
2. **Stagnation.** A species improved at g if its best member beats its best ever (a new species
   always has). It is *stagnant* when g - g_S >= L (15). The species with the best members this
   generation (2 by default; on equal fitness the one whose best member has the lower index, so
   the champion's species is always among them) are *protected*: never stagnant.
3. **Seats** (explicit fitness sharing). Every species that may reproduce (not stagnant, or
   protected) has quota q_S = N * m_S / sum of m over those species (all equal if that sum is 0);
   the others get 0. Largest-remainder rounding: each gets floor(q_S), then the seats still
   missing go one each to the largest fractional parts (ties: lower id), so the seats add up to
   exactly N and every n_S is floor(q_S) or floor(q_S) + 1. The species holding the champion (the
   best genome, lower index on ties) gets at least one seat, taken from the species with the most
   seats (ties: lower id).
4. **Next threshold**: ``speciation.adjust_threshold`` with the number of species found.
5. **Children**, species by id: the members ranked by fitness (best first, ties: lower index); the
   best e (1) are copied unchanged if |S| >= s_min (5), and always the champion; the survivors are
   the top ceil(r |S|) (r = 0.2), at least min(2, |S|). Each other seat draws three uniform numbers
   (k, p_a, p_b) from the "selection" generator: parents a and b are survivors number
   floor(p_a K) and floor(p_b K) of the K survivors; if k < c (0.75) the child is a's and b's
   crossover ("crossover" generator), else a copy of a; then it is mutated ("mutation"
   generator, which may give the tracker new innovations).
6. The species with at least one seat live on, each represented by this generation's
   representative genome.

The order is fixed (species by id, elites first, then children in order), so the same seed always
gives the same genomes and the same innovation numbers. With deterministic fitness the champion
scores again exactly what it scored, so the best fitness never falls.

Worked example (N = 10): species 1 (1.0, 0.8, 0.6, 0.4, 0.2), 2 (0.9, 0.5, 0.3, 0.3), 3 (0.4):
means 0.6, 0.5, 0.4 (sum 1.5), quotas 4.0, 3.333, 2.667, floors 4, 3, 2, the last seat to the
largest remainder (species 3): seats 4, 3, 3. Without sharing (raw sums 3.0, 2.0, 0.4) they would
be 5, 4, 1.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from neurodrive.core.rng import Rng, child_rng
from neurodrive.learn.base import generator_state, set_generator_state
from neurodrive.learn.evolution.neat.genome import Genome
from neurodrive.learn.evolution.neat.innovation import InnovationTracker
from neurodrive.learn.evolution.neat.speciation import (
    Speciation,
    SpeciationSettings,
    SpeciationState,
    Species,
    adjust_threshold,
    speciate,
)
from neurodrive.learn.evolution.neat.variation import (
    MutationSettings,
    NeatCrossover,
    NeatMutation,
    crossover,
    mutate,
)

# --------------------------------------------------------------------------------- settings


def _whole(value: object, name: str, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be a whole number, got {value!r}")
    if int(value) < low:
        raise ValueError(f"{name} must be at least {low}, got {value!r}")
    return int(value)


def _rate(value: object, name: str, open_low: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise TypeError(f"{name} must be a number between 0 and 1, got {value!r}")
    v = float(value)
    if not (0.0 <= v <= 1.0) or (open_low and v == 0.0):
        raise ValueError(f"{name} must be {'in (0, 1]' if open_low else 'in [0, 1]'}, got {v!r}")
    return v


@dataclass(frozen=True)
class ReproductionSettings:
    """How a species makes its children (defaults: the NEAT paper's and neat-python's).

    ``elite`` e members per species copied unchanged when the species has at least
    ``elite_min_size`` members (the champion is always copied); ``survival_rate`` r and
    ``min_parents``: the top ceil(r |S|), at least min(``min_parents``, |S|), may be parents;
    ``crossover_rate`` c: the share of children that are crossed before being mutated;
    ``disable_rate``: crossover's rate for keeping a switched-off gene off; ``stagnation_limit`` L
    and ``protected_species``; ``mutation``: the 9B.3 mutation settings.
    """

    elite: int = 1
    elite_min_size: int = 5
    survival_rate: float = 0.2
    min_parents: int = 2
    crossover_rate: float = 0.75
    disable_rate: float = 0.75
    stagnation_limit: int = 15
    protected_species: int = 2
    mutation: MutationSettings = field(default_factory=MutationSettings)

    def __post_init__(self) -> None:
        object.__setattr__(self, "elite", _whole(self.elite, "elite", 0))
        object.__setattr__(self, "elite_min_size", _whole(self.elite_min_size, "elite_min_size", 1))
        object.__setattr__(
            self, "survival_rate", _rate(self.survival_rate, "survival_rate", open_low=True)
        )
        object.__setattr__(self, "min_parents", _whole(self.min_parents, "min_parents", 1))
        object.__setattr__(self, "crossover_rate", _rate(self.crossover_rate, "crossover_rate"))
        object.__setattr__(self, "disable_rate", _rate(self.disable_rate, "disable_rate"))
        object.__setattr__(
            self, "stagnation_limit", _whole(self.stagnation_limit, "stagnation_limit", 1)
        )
        object.__setattr__(
            self, "protected_species", _whole(self.protected_species, "protected_species", 1)
        )
        if not isinstance(self.mutation, MutationSettings):
            raise TypeError("mutation must be MutationSettings")


# ------------------------------------------------------------------------------- allocation


def allocate_offspring(scores: ArrayLike, n: int) -> tuple[int, ...]:
    """Share n seats among species in proportion to their scores (largest remainder).

    1. Quotas q_k = n * score_k / sum of scores (n / K each if every score is 0).
    2. Every species gets floor(q_k).
    3. The seats still missing go one each to the largest fractional parts q_k - floor(q_k),
       ties to the lower position.
    The result adds up to exactly n, and every count is floor(q_k) or floor(q_k) + 1.
    Example: scores (0.6, 0.5, 0.4), n = 10 -> quotas (4.0, 3.333, 2.667) -> (4, 3, 3).
    """
    s = np.asarray(scores, dtype=np.float64)
    n = _whole(n, "the number of seats", 0)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("need a non-empty list of scores")
    if not np.isfinite(s).all() or (s < 0).any():
        raise ValueError("scores must be finite and >= 0")
    total = float(s.sum())
    quotas = s * (n / total) if total > 0 else np.full(s.size, n / s.size)
    seats = np.floor(quotas).astype(np.int64)
    missing = n - int(seats.sum())  # between 0 and K - 1: the floors lose less than 1 each
    remainders = quotas - seats
    order = sorted(range(s.size), key=lambda k: (-remainders[k], k))
    for k in order[:missing]:
        seats[k] += 1
    return tuple(int(x) for x in seats)


def quotas_of(scores: ArrayLike, n: int) -> tuple[float, ...]:
    """The unrounded quotas q_k = n * score_k / sum (equal shares if the sum is 0)."""
    s = np.asarray(scores, dtype=np.float64)
    total = float(s.sum())
    q = s * (n / total) if total > 0 else np.full(s.size, n / s.size)
    return tuple(float(x) for x in q)


# ------------------------------------------------------------------------------- generators

_GENERATOR_NAMES = ("selection", "crossover", "mutation")


@dataclass
class NeatGenerators:
    """One seeded generator per random operator ("selection": crossover-or-not and the parents;
    "crossover"; "mutation"), so changing one rate never changes another operator's numbers."""

    selection: Rng
    crossover: Rng
    mutation: Rng

    @classmethod
    def from_master(cls, rng: Rng) -> "NeatGenerators":
        """The named children "selection", "crossover" and "mutation" of ``rng``."""
        return cls(*(child_rng(rng, name) for name in _GENERATOR_NAMES))

    def state(self) -> dict[str, Any]:
        """Every generator's state as plain JSON values."""
        return {name: generator_state(getattr(self, name)) for name in _GENERATOR_NAMES}

    def set_state(self, state: dict[str, Any]) -> None:
        """Put every generator back to ``state``."""
        for name in _GENERATOR_NAMES:
            set_generator_state(getattr(self, name), state[name])


# ----------------------------------------------------------------------------------- records


@dataclass(frozen=True)
class SpeciesReport:
    """One species in generation g and what it was given.

    ``members`` (genome indices), ``representative`` (index), ``mean_fitness`` m_S (= the sum of
    its shared fitness), ``best_member`` (index) and ``best_fitness`` (this generation),
    ``best_ever`` and ``last_improved`` (after this generation), ``stagnant``, ``protected``,
    ``quota`` q_S (0 when it may not reproduce), ``seats`` n_S, ``elites`` (how many of the seats
    are unchanged copies) and ``survivors`` (the members that could be parents, best first).
    """

    id: int
    created: int
    members: tuple[int, ...]
    representative: int
    mean_fitness: float
    best_member: int
    best_fitness: float
    best_ever: float
    last_improved: int
    stagnant: bool
    protected: bool
    quota: float
    seats: int
    elites: int
    survivors: tuple[int, ...]

    @property
    def size(self) -> int:
        """|S|."""
        return len(self.members)


Origin = Literal["elite", "crossover", "mutation"]


@dataclass(frozen=True)
class NeatOffspring:
    """How one row of the next generation came about: its parent ``species``, its ``origin``
    ("elite": an unchanged copy; "crossover": crossed, then mutated; "mutation": a mutated copy),
    its ``parents`` (rows of generation g: one, or a and b) and the 9B.3 records."""

    species: int
    origin: Origin
    parents: tuple[int, ...]
    crossover: NeatCrossover | None = None
    mutation: NeatMutation | None = None


@dataclass(frozen=True)
class NeatBreeding:
    """The next generation and how it was made: ``genomes`` (N, species by id, each species'
    elites first), ``offspring`` (one record per row), ``speciation`` and ``species`` (generation
    g's species and their seats), ``champion`` (the best genome of generation g) and ``state``
    (what the next speciation starts from)."""

    genomes: tuple[Genome, ...]
    offspring: tuple[NeatOffspring, ...]
    speciation: Speciation
    species: tuple[SpeciesReport, ...]
    champion: int
    state: SpeciationState


# ---------------------------------------------------------------------------- the generation


def _check_fitness(fitness: ArrayLike, n: int) -> np.ndarray:
    f = np.asarray(fitness, dtype=np.float64)
    if f.shape != (n,):
        raise ValueError(f"need one fitness per genome ({n}), got shape {f.shape}")
    if not np.isfinite(f).all():
        raise ValueError("fitness must be finite")
    if (f < 0).any():
        raise ValueError("fitness must be >= 0 for fitness sharing (seats are proportional to it)")
    return f


def _pick(u: float, k: int) -> int:
    """Index floor(u k) of a uniform choice among k items, kept below k."""
    return min(int(u * k), k - 1)


def next_generation(
    genomes: Sequence[Genome],
    fitness: ArrayLike,
    state: SpeciationState,
    generation: int,
    tracker: InnovationTracker,
    generators: NeatGenerators,
    speciation_settings: SpeciationSettings | None = None,
    settings: ReproductionSettings | None = None,
) -> NeatBreeding:
    """Make generation g + 1 from generation g's genomes and fitness (the module docstring's six
    steps). ``state`` is what the previous call returned (``SpeciationState.initial`` for the
    first generation); ``generation`` is g. Only the tracker and the generators change.
    Raises ``ValueError`` for an empty generation or invalid fitness (NaN, infinite, negative).
    """
    sp_settings = speciation_settings or SpeciationSettings()
    s = settings or ReproductionSettings()
    g = _whole(generation, "generation", 0)
    pop = tuple(genomes)
    n = len(pop)
    if n == 0:
        raise ValueError("cannot breed from an empty generation")
    f = _check_fitness(fitness, n)
    champion = int(np.argsort(-f, kind="stable")[0])

    # 1. Speciate.
    speciation = speciate(pop, state, sp_settings)
    previous = {sp.id: sp for sp in state.species}

    # 2. Stagnation.
    rows = []
    for group in speciation.groups:
        members = list(group.members)
        ranked = sorted(members, key=lambda i: (-f[i], i))
        best_member = ranked[0]
        best_now = float(f[best_member])
        old = previous.get(group.id)
        if old is None:
            created, best_ever, last_improved = g, best_now, g
        elif best_now > old.best_fitness:
            created, best_ever, last_improved = old.created, best_now, g
        else:
            created, best_ever, last_improved = old.created, old.best_fitness, old.last_improved
        rows.append(
            {
                "group": group,
                "ranked": ranked,
                "mean": float(f[members].mean()),
                "best_member": best_member,
                "best_now": best_now,
                "created": created,
                "best_ever": best_ever,
                "last_improved": last_improved,
                "stagnant": g - last_improved >= s.stagnation_limit,
                "protected": False,
            }
        )
    # Best member first; on equal fitness the lower member index, so the champion's is first.
    by_best = sorted(range(len(rows)), key=lambda k: (-rows[k]["best_now"], rows[k]["best_member"]))
    for k in by_best[: s.protected_species]:
        rows[k]["protected"] = True
        rows[k]["stagnant"] = False

    # 3. Seats.
    eligible = [k for k, row in enumerate(rows) if not row["stagnant"]]
    scores = [rows[k]["mean"] for k in eligible]
    eligible_seats = allocate_offspring(scores, n)
    eligible_quotas = quotas_of(scores, n)
    seats = [0] * len(rows)
    quotas = [0.0] * len(rows)
    for k, seat, quota in zip(eligible, eligible_seats, eligible_quotas, strict=True):
        seats[k], quotas[k] = seat, quota
    home = next(k for k, row in enumerate(rows) if champion in row["group"].members)
    if seats[home] == 0:
        donor = max(range(len(rows)), key=lambda k: (seats[k], -rows[k]["group"].id))
        seats[donor] -= 1
        seats[home] += 1

    # 4. Next threshold.
    threshold = adjust_threshold(state.threshold, len(speciation.groups), sp_settings)

    # 5. Children, species by id.
    children: list[Genome] = []
    records: list[NeatOffspring] = []
    reports: list[SpeciesReport] = []
    for k, row in enumerate(rows):
        group, ranked = row["group"], row["ranked"]
        size = group.size
        elites = s.elite if size >= s.elite_min_size else 0
        if k == home:
            elites = max(elites, 1)
        elites = min(elites, seats[k], size)
        n_survivors = max(math.ceil(s.survival_rate * size - 1e-9), min(s.min_parents, size))
        survivors = ranked[:n_survivors]
        for i in ranked[:elites]:
            children.append(pop[i])
            records.append(NeatOffspring(group.id, "elite", (i,)))
        for _ in range(seats[k] - elites):
            u_cross, u_a, u_b = generators.selection.random(3)
            a = survivors[_pick(float(u_a), len(survivors))]
            b = survivors[_pick(float(u_b), len(survivors))]
            if u_cross < s.crossover_rate:
                crossed = crossover(
                    pop[a], pop[b], float(f[a]), float(f[b]), generators.crossover, s.disable_rate
                )
                mutated = mutate(crossed.genome, tracker, generators.mutation, s.mutation)
                records.append(NeatOffspring(group.id, "crossover", (a, b), crossed, mutated))
            else:
                mutated = mutate(pop[a], tracker, generators.mutation, s.mutation)
                records.append(NeatOffspring(group.id, "mutation", (a,), None, mutated))
            children.append(mutated.genome)
        reports.append(
            SpeciesReport(
                id=group.id,
                created=row["created"],
                members=group.members,
                representative=group.representative,
                mean_fitness=row["mean"],
                best_member=row["best_member"],
                best_fitness=row["best_now"],
                best_ever=row["best_ever"],
                last_improved=row["last_improved"],
                stagnant=row["stagnant"],
                protected=row["protected"],
                quota=quotas[k],
                seats=seats[k],
                elites=elites,
                survivors=tuple(survivors),
            )
        )

    # 6. The species that live on.
    living = tuple(
        Species(r.id, pop[r.representative], r.created, r.best_ever, r.last_improved)
        for r in reports
        if r.seats > 0
    )
    return NeatBreeding(
        genomes=tuple(children),
        offspring=tuple(records),
        speciation=speciation,
        species=tuple(reports),
        champion=champion,
        state=SpeciationState(living, threshold, speciation.next_id),
    )
