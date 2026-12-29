"""The genetic algorithm, part 1 (task 7.2, ADR-055): scoring and ranking a whole generation.

A generation is a genome matrix G of shape (N, P): row i is network i's genome (task 7.1,
``learn/evolution/genome.py``). Evaluating it means driving every network from every evaluation
start and turning each drive into one number, its fitness, because selection (7.3) and elitism
(7.5) only ever compare those numbers.

Fitness (fitness v2, docs/ARCHITECTURE.md §6.7; the same as random search, ADR-040). Per start,
with L the track length, T its time limit (ADR-022) and 2 target laps:

    f = p + c * (1 - t / T)

where p = progress / (2 L) kept in [0, 1], c = 1 for a finish (else 0) and t its time. A
network's fitness F is the mean of f over its S starts, so 0 <= F < 2: progress counts up to 1,
and a finisher gets up to 1 more for time left over. Example: a network that finishes one start
at 60 s (f = 1 + (1 - 60/92) = 1.348) and runs out of time on another at 99 % (f = 0.99) has
F = 1.169; one that finishes both at 90 s has F = 1.022, so speed on one start can outweigh a
near miss.

Evaluation starts (ADR-055 D2A, as random search's): the Driving Exam's 10 starts on a training
track (5 places x lateral offsets 0 and +1.5 m), the same every generation, so a network's
fitness never changes between generations and elitism can keep the best for sure.

**Fresh starts** (limitation L7.1, ADR-123; ``starts="fresh"``, off by default). Before each
generation is scored, S new starts are drawn from the run's own generator "starts" (a named child
of the seed): for start k a share u_k of the road's length, uniform in [0, 1), a sideways offset
y_k uniform in [-1.5, 1.5] m and a turn theta_k uniform in [-0.1, 0.1] rad, in that order (S of
each). Every network of the generation drives those same S starts (start k on road k mod K), so
the ranking within a generation stays fair, but a network's fitness now changes between
generations: the elites are scored again on the new starts and their elite drift is no longer 0.
The starts are saved with the generation (``start_fraction``, ``start_lateral``,
``start_heading``) so it can be raced again. Example: u = (0.25, 0.70), y = (0.4, -1.0) m and
theta = (0.05, -0.02) rad on ``train_loop_01`` (731 m) start the cars at 182.75 m, 0.4 m to the
left, turned 0.05 rad, and at 511.70 m, 1.0 m to the right, turned -0.02 rad.

**Practice under change** (limitation L12.2, ADR-147; ``disturb``, off by default). Before each
generation is scored, S conditions are drawn from the run's own generator "disturb": for start k
a grip, a drag and a brakes factor and a sensor error sigma, each uniform in its range
(``env.disturb.draw_conditions``). Every network's car at start k drives that car and meets the
same sensor errors, drawn from the same generator step by step (``random_search.Disturbance``),
so the ranking within a generation stays fair; the elites are scored again under the new draws
and their elite drift is no longer 0. The conditions are saved with the generation
(``disturb_grip``, ``disturb_drag``, ``disturb_brakes``, ``disturb_sigma``).

All N x S cars drive in one world (``random_search.evaluate``: the same code, so the GA and
random search measure exactly the same thing): car j belongs to network j // S, and every step
computes the sensors of the running cars, one population forward pass and one physics step.

Ranking: networks sorted by F, largest first; equal F keeps the lower index first (a stable
sort), so the ranking is deterministic. ``ranks[i]`` is network i's place (0 = best).

**The generation loop** (task 7.5, ADR-056). Symbols: N networks of P genes, E elites
(0 <= E < N), the ranking r (best first), c, p and sigma the crossover rate, mutation rate and
mutation strength (``variation.py``), k the tournament size and s the rank pressure
(``selection.py``). One step from generation g (matrix G_g, fitness F) to g + 1:

1. Elite: rows 0 .. E - 1 of G_{g+1} are rows r_0 .. r_{E-1} of G_g, copied exactly;
2. Parents: 2 (N - E) picks by tournament or rank selection; child j has parents a = pick 2j
   and b = pick 2j + 1;
3. Crossover (rate c), then Gaussian mutation (rate p, strength sigma) of the children only;
4. Rows E .. N - 1 of G_{g+1} are the children.

The evaluation is the same every generation and deterministic, so an elite scores again exactly
what it scored before (its *elite drift*, the largest change, is 0) and, with E >= 1, the best
fitness of a generation never falls below the previous generation's best. The old champion sits
in row 0 and ties go to the lower row, so an equally good child never displaces it.

Worked example (N = 4, E = 1, P = 2, c = 0.5, p = 0.5, sigma = 0.1): genomes (0, 0), (0.5, -0.5),
(1, 1), (0.2, 0.4) with F = (0.3, 1.2, 0.3, 1.9). The elite is row 3. Tournaments give the pairs
(3, 1), (1, 0), (3, 3). Child 1 is crossed (w = 0.3) with coins u = (0.7, 0.2): (0.5, 0.4), then
gene 0 is mutated (v = 0.1, z = 1.0): (0.6, 0.4). Child 2 is not crossed (w = 0.8): a copy of row
1, and v = (0.7, 0.6) mutates nothing. Child 3 is row 3 with itself; v = (0.2, 0.3) and
z = (-2, 1) give (0.0, 0.5). Generation g + 1 = ((0.2, 0.4), (0.6, 0.4), (0.5, -0.5), (0.0, 0.5)).

*Diversity* D is the mean Euclidean distance between the genomes of all N (N - 1) / 2 pairs:
(0, 0), (3, 4), (0, 4) are 5, 3 and 4 apart, so D = 4.

Every unit also hands back the genome matrix it scored (``UnitResult.arrays["generations"]``,
task 7.6, ADR-057): the runner saves it as ``extra/generations/unit_<g>.npz``, row i being the
network whose fitness is entry i of that unit's ``extra/population.jsonl`` line, so any
generation can race again in the live view. Next to the genomes it keeps how every network drove
from every evaluation start (task 7.7 follow-up, ADR-059), each an array (N, S): ``start_fitness``
f_ik (so F_i is the mean of row i), ``status`` the ``Status`` code of the drive, ``progress`` the
share of the target distance covered and ``finish_time`` the seconds to the finish (NaN where it
did not finish). The evolution charts read them to show one start at a time.

**Lineage** (task 7.8, ADR-060). Every unit also writes line g of ``extra/lineage.jsonl``: how
each row of generation g came about from generation g - 1. A row's record is ``{"origin":
"random"}`` in generation 1; ``{"origin": "elite", "parents": [r]}`` for an exact copy of row r;
``{"origin": "child", "parents": [a, b], "crossed": ..., "from_b": B, "mutated": M}`` for a child,
where B lists the genes taken from parent b (empty when not crossed; every other gene is a's) and
M the genes mutation nudged. The record of generation g + 1 is made when it is bred (end of unit
g) and kept in the learner's state until unit g + 1 writes it, so a resumed run writes the same
lines. The *main parent* of a child is the parent that gave more genes: a when P - |B| >= |B|.
A run that starts from a pretrained network (task 11.2, ADR-089) has ``{"origin": "pretrained",
"mutated": M}`` in generation 1 instead of "random".
In the worked example above, generation g + 1's records are: row 0 elite of row 3; row 1 child of
(3, 1), crossed, B = M = [0]; row 2 child of (1, 0), B = M = []; row 3 child of (3, 3), M = [0, 1].
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.nn.blind import blind_genes, blind_rows, check_blind
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import Rng, child_rng
from neurodrive.env.car import ACTION_SIZE
from neurodrive.env.disturb import DisturbRanges, draw_conditions
from neurodrive.env.sensors import OBSERVATION_SIZE
from neurodrive.env.world import Status
from neurodrive.learn.base import LearnerState, UnitResult, generator_state, set_generator_state
from neurodrive.learn.evolution.genome import networks_of, random_genomes
from neurodrive.learn.evolution.random_search import (
    Disturbance,
    Evaluation,
    RandomSearchSettings,
    Roads,
    StartPoses,
    evaluate,
    road_of_start,
    training_roads,
)
from neurodrive.learn.evolution.selection import rank_selection, tournament_selection
from neurodrive.learn.evolution.variation import (
    CrossoverResult,
    MutationResult,
    gaussian_mutation,
    uniform_crossover,
)

Array = NDArray[np.float64]

SELECTIONS = ("tournament", "rank")
STARTS = ("fixed", "fresh")  # how a generation's starts are chosen (limitation L7.1, ADR-123)
FRESH_LATERAL_M = 1.5  # a fresh start's sideways offset is uniform in [-1.5, 1.5] m (D4)
FRESH_HEADING_RAD = 0.1  # and its turn uniform in [-0.1, 0.1] rad


def draw_fresh_starts(rng: Rng, starts: int) -> StartPoses:
    """S fresh starts from ``rng``: S shares u in [0, 1), then S offsets y in [-1.5, 1.5] m, then
    S turns theta in [-0.1, 0.1] rad (always in this order, so the same generator state gives the
    same starts)."""
    fraction = rng.random(starts)
    lateral = rng.uniform(-FRESH_LATERAL_M, FRESH_LATERAL_M, starts)
    heading = rng.uniform(-FRESH_HEADING_RAD, FRESH_HEADING_RAD, starts)
    return StartPoses(fraction, lateral, heading)


def _whole(value: Any, name: str, low: int) -> None:
    """Check: a whole number of at least ``low`` (booleans are refused)."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < low:
        raise ValueError(f"{name} must be a whole number of at least {low}, got {value!r}")


def _between(value: Any, name: str, low: float, high: float) -> None:
    """Check: a number between ``low`` and ``high`` (booleans are refused)."""
    if isinstance(value, bool) or not isinstance(value, int | float | np.number):
        raise ValueError(f"the {name} must be a number between {low} and {high}, got {value!r}")
    if not low <= float(value) <= high:
        raise ValueError(f"the {name} must be between {low} and {high}, got {value!r}")


@dataclass(frozen=True)
class BreedingSettings:
    """How one generation makes the next: the elite E, the selection operator and its setting
    (tournament size k or rank pressure s), the crossover rate c, the mutation rate p, the
    mutation strength sigma and the relative mutation strength r (limitation L7.4, ADR-126: each
    nudged gene's standard deviation is sqrt(sigma^2 + (r g)^2); 0, the default, gives every gene
    sigma, as before). The defaults are the shipped ``configs/ga.yaml`` (ADR-056, D3B)."""

    elite: int = 2
    selection: str = "tournament"
    tournament_size: int = 3
    rank_pressure: float = 1.5
    crossover_rate: float = 0.5
    mutation_rate: float = 0.02
    mutation_strength: float = 0.05
    mutation_relative: float = 0.0

    def __post_init__(self) -> None:
        _whole(self.elite, "the elite", 0)
        if self.selection not in SELECTIONS:
            raise ValueError(
                f"unknown selection {self.selection!r}; valid: {', '.join(SELECTIONS)}"
            )
        _whole(self.tournament_size, "the tournament size", 1)
        _between(self.rank_pressure, "rank selection pressure", 1.0, 2.0)
        _between(self.crossover_rate, "crossover rate", 0.0, 1.0)
        _between(self.mutation_rate, "mutation rate", 0.0, 1.0)
        sigma = self.mutation_strength
        if isinstance(sigma, bool) or not np.isfinite(float(sigma)) or float(sigma) < 0:
            raise ValueError(f"the mutation strength must be a finite number >= 0, got {sigma!r}")
        r = self.mutation_relative
        if isinstance(r, bool) or not np.isfinite(float(r)) or float(r) < 0:
            raise ValueError(
                f"the relative mutation strength must be a finite number >= 0, got {r!r}"
            )


@dataclass(frozen=True)
class GASettings:
    """What a GA generation is, how it is scored and how it breeds.

    ``population`` is N, the number of networks per generation; ``start_fractions`` and
    ``lateral_offsets`` give the evaluation starts exactly as for random search (every offset with
    every fraction of the track length, offsets in the outer loop: the exam's layout); ``breeding``
    makes the next generation (task 7.5); ``fitness_formula`` picks f (time_bonus, finish_bonus or
    progress, task 7.9; true_speed, limitation L7.2); ``blind_inputs`` the inputs (counted from 0)
    the networks must not see: their first-layer genes start at 0 and are never mutated (limitation
    L2.1, ADR-111; empty: every input seen, as before); ``starts`` "fixed" (the same starts every
    generation, as before) or "fresh" (new starts every generation, limitation L7.1, ADR-123);
    ``disturb`` the ranges of the practice conditions (limitation L12.2, ADR-147; None: the
    normal car and exact sensors, as before).
    """

    spec: NetworkSpec = field(default_factory=NetworkSpec)
    population: int = 50
    init_scheme: str = "xavier"
    start_fractions: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
    lateral_offsets: tuple[float, ...] = (0.0, 1.5)
    target_laps: int = 2
    breeding: BreedingSettings = field(default_factory=BreedingSettings)
    fitness_formula: str = "time_bonus"  # random search's FITNESS_FORMULAS (task 7.9, ADR-062)
    blind_inputs: tuple[int, ...] = ()
    starts: str = "fixed"  # STARTS (limitation L7.1, ADR-123)
    disturb: DisturbRanges | None = None  # practice under change (limitation L12.2, ADR-147)

    def __post_init__(self) -> None:
        object.__setattr__(self, "blind_inputs", check_blind(self.spec, self.blind_inputs))
        if self.starts not in STARTS:
            raise ValueError(f"unknown starts {self.starts!r}; valid: {', '.join(STARTS)}")
        if isinstance(self.population, bool) or not isinstance(self.population, int):
            raise ValueError(f"population must be a whole number, got {self.population!r}")
        if self.population < 2:
            raise ValueError("a population needs at least 2 networks")
        # elite < population is checked where a generation is bred (GALearner, next_generation),
        # so settings used only to score a generation (task 7.2) may have any population
        if (self.spec.n_inputs, self.spec.n_outputs) != (OBSERVATION_SIZE, ACTION_SIZE):
            raise ValueError(
                f"a driving network needs {OBSERVATION_SIZE} inputs and {ACTION_SIZE} outputs, "
                f"got {list(self.spec.layer_sizes)}"
            )
        # random search's settings check the starts and the target laps
        self.evaluation()

    @property
    def starts_per_network(self) -> int:
        """S, the number of evaluation starts each network drives."""
        return len(self.start_fractions) * len(self.lateral_offsets)

    def evaluation(self) -> RandomSearchSettings:
        """The same evaluation expressed as random search's settings (its ``evaluate`` runs it)."""
        return RandomSearchSettings(
            spec=self.spec,
            init_scheme=self.init_scheme,
            candidates=self.population,
            start_fractions=self.start_fractions,
            lateral_offsets=self.lateral_offsets,
            target_laps=self.target_laps,
            fitness_formula=self.fitness_formula,
        )


@dataclass(frozen=True)
class GenerationEvaluation:
    """One generation's scores. ``evaluation`` holds random search's per-network and per-start
    arrays (fitness F, per-start f, progress, status, finish times, env steps); ``ranking`` lists
    network indices best first and ``ranks[i]`` is network i's place in it (0 = best)."""

    evaluation: Evaluation
    ranking: NDArray[np.intp]
    ranks: NDArray[np.intp]

    @property
    def fitness(self) -> Array:
        """F, one number per network, shape (N,)."""
        return self.evaluation.fitness

    @property
    def env_steps(self) -> int:
        """Car-steps driven: the generation's environment budget."""
        return self.evaluation.env_steps

    @property
    def best(self) -> int:
        """Index of the best network (the lowest index among equals)."""
        return int(self.ranking[0])


def ranking(fitness: ArrayLike) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """The order of the networks by fitness, best first, and each network's place in it.

    A stable sort of -F: equal fitness keeps the lower index first. Example: F = (0.3, 1.2, 0.3,
    1.9) gives the order (3, 1, 0, 2) and the places (2, 1, 3, 0).
    """
    f = np.asarray(fitness, dtype=np.float64)
    if f.ndim != 1:
        raise ValueError(f"fitness must be 1-D, got shape {f.shape}")
    if np.isnan(f).any():
        raise ValueError("fitness contains NaN")
    order = np.argsort(-f, kind="stable").astype(np.intp)
    places = np.empty_like(order)
    places[order] = np.arange(len(order))
    return order, places


def evaluate_genomes(
    genomes: ArrayLike,
    track: Roads,
    settings: GASettings,
    poses: StartPoses | None = None,
    disturbance: Disturbance | None = None,
) -> GenerationEvaluation:
    """Score and rank one generation (genome matrix (N, P)) on a training track, or on several
    training roads (start k on road k mod K, limitation L5.1a). ``poses``: the generation's fresh
    starts, the same for every network (limitation L7.1); None for the settings' fixed starts.
    ``disturbance``: the generation's practice conditions (limitation L12.2); None for the normal
    car and exact sensors.

    1. Check the matrix: one row per network of the settings' population, P columns.
    2. Turn the rows into networks (``networks_of``).
    3. Drive all N x S cars in one world and score them (``random_search.evaluate``).
    4. Rank the networks by their fitness.

    Raises ``ValueError`` for a wrong matrix or a held-out track (protocol rule 7: fitness may
    only use training tracks).
    """
    g = np.asarray(genomes, dtype=np.float64)
    want = (settings.population, settings.spec.n_parameters)
    if g.shape != want:
        raise ValueError(f"genomes must have shape {want}, got {g.shape}")
    roads = training_roads(track)
    networks, scoring = networks_of(settings.spec, g), settings.evaluation()
    if poses is None and disturbance is None:  # exactly the call made before limitation L7.1
        result = evaluate(networks, roads, scoring)
    else:
        result = evaluate(networks, roads, scoring, poses, disturbance)
    order, places = ranking(result.fitness)
    return GenerationEvaluation(result, order, places)


# ── the generation loop (task 7.5, ADR-056) ──────────────────────────────────────────────────

_GENERATOR_NAMES = ("selection", "crossover", "mutation")


@dataclass
class GAGenerators:
    """One seeded generator per random operator, so changing one setting (say the mutation rate)
    never changes the numbers another operator draws."""

    selection: Rng
    crossover: Rng
    mutation: Rng

    @classmethod
    def from_master(cls, rng: Rng) -> "GAGenerators":
        """The named children "selection", "crossover" and "mutation" of ``rng`` (``child_rng``)."""
        return cls(*(child_rng(rng, name) for name in _GENERATOR_NAMES))

    def state(self) -> dict[str, Any]:
        """Every generator's state as plain JSON values."""
        return {name: generator_state(getattr(self, name)) for name in _GENERATOR_NAMES}

    def set_state(self, state: dict[str, Any]) -> None:
        """Put every generator back to ``state``."""
        for name in _GENERATOR_NAMES:
            set_generator_state(getattr(self, name), state[name])


@dataclass(frozen=True)
class Breeding:
    """The next generation and how it was made.

    ``genomes`` (N, P): rows 0 .. E - 1 the elite, then the N - E children. ``elite`` (E,): the
    old rows the elite was copied from, best first. ``parents_a`` / ``parents_b`` (N - E,): each
    child's parents (old rows). ``crossover`` and ``mutation``: the operators' records for the
    children (which parent each gene came from, which genes were mutated).
    """

    genomes: NDArray[np.float64]
    elite: NDArray[np.intp]
    parents_a: NDArray[np.intp]
    parents_b: NDArray[np.intp]
    crossover: CrossoverResult
    mutation: MutationResult


def next_generation(
    genomes: ArrayLike,
    fitness: ArrayLike,
    breeding: BreedingSettings,
    generators: GAGenerators,
    frozen: NDArray[np.bool_] | None = None,
) -> Breeding:
    """Make generation g + 1 from generation g's genome matrix (N, P) and fitness (N,).

    1. Rank the rows by fitness (best first, ties to the lower row) and copy the best E rows,
       unchanged, into rows 0 .. E - 1.
    2. Pick 2 (N - E) parents by the chosen selection operator ("selection" generator) and pair
       them in pick order: child j gets picks 2j and 2j + 1.
    3. Cross each pair (rate c, "crossover" generator), then mutate the children (rate p,
       strength sigma, "mutation" generator). The elite is never mutated.
    4. Stack the elite on top of the children.

    ``frozen`` (P,), optional: genes that never move (limitation L2.1, a blind input's weights).
    Mutation still draws for them, so the generators stay where they would be without it, but a
    frozen gene keeps its value after crossover and is not listed as mutated. Example, 6 genes,
    genes 2 and 5 frozen, p = 0.02 and draws v = 0.01, 0.5, 0.015, 0.7, 0.3, 0.005: the draws
    would move genes 0, 2 and 5; only gene 0 moves.

    Only the fitness order matters, never driving: any fitness works (the tests use a quadratic).
    Raises ``ValueError`` for mismatched shapes or E >= N.
    """
    g = np.asarray(genomes, dtype=np.float64)
    f = np.asarray(fitness, dtype=np.float64)
    if g.ndim != 2 or f.shape != (g.shape[0],):
        raise ValueError(
            f"need a genome matrix (N, P) and N fitness values, got {g.shape} and {f.shape}"
        )
    n, e = g.shape[0], breeding.elite
    if e >= n:
        raise ValueError(f"the elite ({e}) must be smaller than the population ({n})")
    order, _ = ranking(f)
    elite = order[:e]
    picks_needed = 2 * (n - e)
    if breeding.selection == "tournament":
        picks = tournament_selection(
            f, picks_needed, generators.selection, size=breeding.tournament_size
        )
    else:
        picks = rank_selection(
            f, picks_needed, generators.selection, pressure=breeding.rank_pressure
        )
    a, b = picks[0::2], picks[1::2]
    crossed = uniform_crossover(g[a], g[b], generators.crossover, rate=breeding.crossover_rate)
    mutated = gaussian_mutation(
        crossed.genomes,
        generators.mutation,
        rate=breeding.mutation_rate,
        strength=breeding.mutation_strength,
        relative=breeding.mutation_relative,
    )
    if frozen is not None and np.any(frozen):
        mutated = MutationResult(
            genomes=np.where(frozen, crossed.genomes, mutated.genomes),
            mutated=mutated.mutated & ~frozen,
        )
    children = np.vstack([g[elite], mutated.genomes])
    return Breeding(children, elite, a, b, crossed, mutated)


def first_lineage(n: int) -> list[dict[str, Any]]:
    """The lineage records of generation 1: every one of the n rows is a random genome."""
    return [{"origin": "random"} for _ in range(n)]


@dataclass(frozen=True)
class Founders:
    """A first generation made elsewhere (task 11.2, ADR-089): ``genomes`` (N, P) and one lineage
    record per row saying where it came from."""

    genomes: NDArray[np.float64]
    lineage: list[dict[str, Any]]


def lineage_record(bred: Breeding) -> list[dict[str, Any]]:
    """How every row of a bred generation came about, as plain JSON values (task 7.8).

    Rows 0 .. E - 1 are elites copying ``bred.elite[j]``; row E + n is a child of
    ``parents_a[n]`` and ``parents_b[n]``: ``crossed`` from the crossover record, ``from_b`` the
    genes where ``from_a`` is False, ``mutated`` the genes where the mutation mask is True (both
    as sorted gene indices).
    """
    rows: list[dict[str, Any]] = [{"origin": "elite", "parents": [int(r)]} for r in bred.elite]
    for n, (a, b) in enumerate(zip(bred.parents_a, bred.parents_b, strict=True)):
        rows.append(
            {
                "origin": "child",
                "parents": [int(a), int(b)],
                "crossed": bool(bred.crossover.crossed[n]),
                "from_b": np.flatnonzero(~bred.crossover.from_a[n]).tolist(),
                "mutated": np.flatnonzero(bred.mutation.mutated[n]).tolist(),
            }
        )
    return rows


def main_parent(record: dict[str, Any], n_genes: int) -> int | None:
    """The row of the previous generation a lineage record descends from most.

    None for a random or pretrained genome (generation 1); the copied row for an elite;
    for a child the parent that gave more genes: a gave P - |B| and b gave |B|, so a when
    P - |B| >= |B| (ties to a; always a when not crossed). Example: P = 2, B = [0] is a tie, so a.
    """
    origin = record["origin"]
    if origin in ("random", "pretrained"):
        return None
    parents = record["parents"]
    if origin == "elite":
        return int(parents[0])
    n_b = len(record["from_b"])
    return int(parents[0]) if n_genes - n_b >= n_b else int(parents[1])


def diversity(genomes: ArrayLike) -> float:
    """D, the mean Euclidean distance between the genomes of every pair of rows i < j.

    Row by row (the distances from row i to every later row), so memory stays N x P. A single
    genome has no pairs: D = 0. Example: (0, 0), (3, 4), (0, 4) give (5 + 3 + 4) / 3 = 4.
    """
    g = np.asarray(genomes, dtype=np.float64)
    if g.ndim != 2:
        raise ValueError(f"genomes must be a matrix (N, P), got shape {g.shape}")
    n = g.shape[0]
    if n < 2:
        return 0.0
    total = 0.0
    for i in range(n - 1):
        total += float(np.sqrt(((g[i + 1 :] - g[i]) ** 2).sum(axis=1)).sum())
    return total / (n * (n - 1) / 2)


class GALearner:
    """The genetic algorithm as a learner (learner v1, resumable; task 7.5, ADR-056).

    One unit is one generation: score the current generation (``evaluate_genomes``), note its
    best network (the checkpoint) and statistics, then breed the next generation
    (``next_generation``). Generation 1 is N Xavier genomes from the "init" child generator, or
    the ``founders`` given (task 11.2: a pretrained network and its mutated copies); before it is
    scored, the network to checkpoint (unit 0) is its row 0. The elites are scored again every
    generation (ADR-056, D1A): their change in fitness, the *elite drift*, must be 0.
    """

    name = "ga"
    feedback_kind = "episode_score"

    def __init__(
        self, settings: GASettings, track: Roads, rng: Rng, founders: Founders | None = None
    ) -> None:
        self.tracks = training_roads(track)  # one road or several (limitation L5.1a)
        road_of_start(settings.evaluation().starts_per_network, len(self.tracks))
        if settings.breeding.elite >= settings.population:
            raise ValueError(
                f"the elite ({settings.breeding.elite}) must be smaller than the population "
                f"({settings.population}), or no child is ever made"
            )
        self.settings, self.track = settings, self.tracks[0]
        self.generators = GAGenerators.from_master(rng)
        # fresh starts only (L7.1): its own named child, so no other generator's numbers change
        self.start_rng = child_rng(rng, "starts") if settings.starts == "fresh" else None
        # practice under change only (L12.2): its own named child as well
        self.disturb_rng = child_rng(rng, "disturb") if settings.disturb is not None else None
        if founders is None:
            founders = Founders(
                random_genomes(
                    settings.spec, settings.population, child_rng(rng, "init"), settings.init_scheme
                ),
                first_lineage(settings.population),
            )
        want = (settings.population, settings.spec.n_parameters)
        if founders.genomes.shape != want or len(founders.lineage) != want[0]:
            raise ValueError(
                f"the first generation must have shape {want} and a lineage record per row, got "
                f"{founders.genomes.shape} and {len(founders.lineage)} records"
            )
        self.blind = blind_genes(settings.spec, settings.blind_inputs)  # (P,), L2.1
        # the blind genes zeroed after the same draw (a twin with every input starts the same)
        self.genomes = founders.genomes
        if self.blind.any():
            self.genomes = blind_rows(founders.genomes, settings.spec, settings.blind_inputs)
        self.champion = self.genomes[0].copy()  # the generation's best; row 0 before unit 1
        self.champion_fitness: float | None = None
        self.best_fitness: float | None = None  # the best of every generation so far
        self.best_unit = 0
        self.units = 0
        self.elite_fitness: Array | None = None  # rows 0 .. E - 1's fitness when they were kept
        # how the current generation was made (task 7.8); None = unknown (a state from before 7.8)
        self.lineage: list[dict[str, Any]] | None = founders.lineage

    def train_unit(self) -> UnitResult:
        """Score this generation, record its best and statistics, breed the next one."""
        self.units += 1
        poses = None  # the settings' fixed starts
        if self.start_rng is not None:  # this generation's fresh starts (limitation L7.1)
            poses = draw_fresh_starts(self.start_rng, self.settings.starts_per_network)
        disturbance = None  # the normal car and exact sensors
        if self.disturb_rng is not None and self.settings.disturb is not None:  # L12.2
            conditions = draw_conditions(
                self.disturb_rng, self.settings.starts_per_network, self.settings.disturb
            )
            disturbance = Disturbance(conditions, self.disturb_rng)
        scored = evaluate_genomes(self.genomes, self.tracks, self.settings, poses, disturbance)
        f, ev = scored.fitness, scored.evaluation
        e = self.settings.breeding.elite
        drift = None
        if self.elite_fitness is not None and e > 0:
            drift = float(np.max(np.abs(f[:e] - self.elite_fitness)))
        champion = scored.best
        self.champion = self.genomes[champion].copy()
        self.champion_fitness = float(f[champion])
        improved = self.best_fitness is None or self.champion_fitness > self.best_fitness
        if improved:
            self.best_fitness, self.best_unit = self.champion_fitness, self.units
        finished = (ev.status == Status.FINISHED).sum(axis=1)
        crashed = (ev.status == Status.CRASHED).sum(axis=1)
        drives = f.size * self.settings.starts_per_network
        metrics: dict[str, Any] = {
            "best_fitness": self.best_fitness,
            "generation_best_fitness": self.champion_fitness,
            "mean_fitness": float(f.mean()),
            "median_fitness": float(np.median(f)),
            "worst_fitness": float(f.min()),
            "fitness_std": float(f.std()),
            "zero_fitness": int((f == 0.0).sum()),
            "finished_share": float(finished.sum() / drives),
            "crashed_share": float(crashed.sum() / drives),
            "finishers": int((finished == self.settings.starts_per_network).sum()),
            "diversity": diversity(self.genomes),
            "elite_drift": drift,
            "improved": improved,
            "best_unit": self.best_unit,
        }
        line: dict[str, Any] = {
            "fitness": f.tolist(),
            "finished": finished.tolist(),
            "crashed": crashed.tolist(),
            "elite": list(range(e)) if self.elite_fitness is not None else [],
            "champion": champion,
        }
        scored_genomes = self.genomes  # generation g, the matrix just scored (task 7.6)
        bred = next_generation(
            scored_genomes, f, self.settings.breeding, self.generators, frozen=self.blind
        )
        lineage = {"rows": self.lineage}  # how generation g was made (task 7.8)
        self.genomes, self.elite_fitness = bred.genomes, f[bred.elite].copy()
        self.lineage = lineage_record(bred)  # how generation g + 1 was made, written next unit
        generation = {
            "genomes": scored_genomes.copy(),
            "start_fitness": ev.per_start.copy(),  # (N, S), task 7.7 follow-up, ADR-059
            "status": ev.status.astype(np.int8),
            "progress": ev.progress_frac.copy(),
            "finish_time": ev.finish_time.copy(),
        }
        if self.settings.fitness_formula == "true_speed":  # what that score is made from (L7.2)
            generation["distance"] = ev.distance.copy()
        if poses is not None:  # the starts this generation drove (L7.1), so it can race again
            generation["start_fraction"] = poses.fraction.copy()
            generation["start_lateral"] = poses.lateral.copy()
            generation["start_heading"] = poses.heading.copy()
        if disturbance is not None:  # the conditions this generation met (L12.2)
            c = disturbance.conditions
            generation["disturb_grip"] = c.factors.grip.copy()
            generation["disturb_drag"] = c.factors.drag.copy()
            generation["disturb_brakes"] = c.factors.brakes.copy()
            generation["disturb_sigma"] = c.sigma_m.copy()
        return UnitResult(
            metrics=metrics,
            env_steps=scored.env_steps,
            new_best=improved,
            extra={"population": line, "lineage": lineage},
            arrays={"generations": generation},
        )

    def current_networks(self) -> list[Network]:
        """The best network of the latest scored generation (row 0 before the first)."""
        return [Network.unflatten(self.settings.spec, self.champion)]

    def state(self) -> LearnerState:
        """The next generation, the champion, the elites' fitness, counters, generators and how the
        next generation was made (its lineage records, task 7.8)."""
        known = self.elite_fitness is not None
        info: dict[str, Any] = {
            "units": self.units,
            "champion_fitness": self.champion_fitness,
            "best_fitness": self.best_fitness,
            "best_unit": self.best_unit,
            "elite_fitness_known": known,
            "generators": self.generators.state(),
            "lineage": self.lineage,
        }
        if self.start_rng is not None:  # fresh starts only (L7.1): a fixed run's state as before
            info["start_generator"] = generator_state(self.start_rng)
        if self.disturb_rng is not None:  # practice under change only (L12.2)
            info["disturb_generator"] = generator_state(self.disturb_rng)
        return LearnerState(
            arrays={
                "genomes": self.genomes,
                "champion": self.champion,
                "elite_fitness": self.elite_fitness if known else np.zeros(0),
            },
            info=info,
        )

    def restore(self, state: LearnerState) -> None:
        """Become exactly the learner that produced ``state``."""
        arrays, info = state.arrays, state.info
        self.genomes = np.array(arrays["genomes"], dtype=np.float64)
        self.champion = np.array(arrays["champion"], dtype=np.float64)
        known = info["elite_fitness_known"]
        self.elite_fitness = np.array(arrays["elite_fitness"], dtype=np.float64) if known else None
        self.units, self.champion_fitness = info["units"], info["champion_fitness"]
        self.best_fitness, self.best_unit = info["best_fitness"], info["best_unit"]
        self.generators.set_state(info["generators"])
        if self.start_rng is not None:  # the next generation draws the starts it would have drawn
            set_generator_state(self.start_rng, info["start_generator"])
        if self.disturb_rng is not None:  # the next generation meets the cars it would have met
            set_generator_state(self.disturb_rng, info["disturb_generator"])
        # a state saved before task 7.8 has no record: the next lineage line says "unknown"
        self.lineage = info.get("lineage")
