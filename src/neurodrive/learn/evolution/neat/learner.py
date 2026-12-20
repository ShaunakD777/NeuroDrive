"""The NEAT learner (task 9B.4a, ADR-080): NEAT's generation loop on the track, under the learner
contract, resumable exactly.

Tasks 9B.1-9B.4 built NEAT's parts as pure functions. This module joins them into a learner the
runner can train, checkpoint, examine and resume, like the GA (``ga.py``) and ES (``es.py``).

Symbols: N genomes per generation; S evaluation starts (the Driving Exam's 10 starts on a
training track); for genome i and start k, p_ik the share of the target distance covered, c_ik = 1
for a finish, t_ik its time and T the track's time limit; the fitness (the GA's, fitness v2 by
default, or the formula the settings name) f_ik = p_ik + c_ik (1 - t_ik / T) and
F_i = the mean of f_ik over the S starts; P_i = enabled wires + hidden nodes + outputs, the size of
network i.

**One unit = one generation g:**

1. Every genome becomes its network (``genome_to_network``: the phenotype, a ``DagNetwork``).
2. All N * S cars drive in one world (car j belongs to network j // S), each step one
   ``DagPopulation`` pass for every car, and are scored by random search's ``drive_population``:
   literally the code the GA, ES and random search use, so the four methods measure the same
   thing. The environment steps are the car-steps of every car (ADR-070).
3. The champion is the genome with the best F (the lowest index on ties). The checkpoint of unit g
   is its network; a better champion than any before is a new best (the runner then checkpoints
   and examines it).
4. The elites copied unchanged into generation g (by 9B.4, the champion always among them) are
   scored again; their *elite drift*, the largest change of their fitness, must be 0, because the
   evaluation is deterministic. So the best fitness never falls.
5. ``next_generation`` (9B.4) speciates generation g, shares the seats and breeds generation
   g + 1 with the "selection", "crossover" and "mutation" generators and the run's innovation
   tracker.

Worked example (N = 3, S = 2, T = 92 s): genome 0 crashes at 30 % and 50 % (F = 0.4); genome 1
finishes one start at 69 s (f = 1 + (1 - 69/92) = 1.25) and reaches 75 % on the other (F = 1.0);
genome 2 reaches 60 % and 40 % (F = 0.5). Genome 1 is the champion and the checkpoint; it is kept
unchanged and must score exactly 1.0 again in the next generation.

**What it writes** (``UnitResult.extra``): ``population`` (per genome: F, finished and crashed
starts, species id, hidden nodes, enabled wires and P; the champion's index and genome as a
genome v1 dict) and ``species`` (the threshold used, the next threshold, and each species' 9B.4
report). Per-generation genome files (to race a whole generation, as the GA's 7.6) are not
written (ADR-080, D2).

**Exact resume** (``state`` / ``restore``): the genomes of the next generation, the champion, the
best so far, the innovation tracker, the speciation state (species with their representatives,
best ever and last improvement, the threshold and the next id), the three generators and the
elites' rows and fitness. Genomes travel as genome v1 dicts in the JSON part of the state (floats
are written exactly), so a resumed run hands out the same innovation numbers and draws the same
random numbers as one that never stopped.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from neurodrive.core.activations import get_activation
from neurodrive.core.nn.dag import DagNetwork, DagPopulation
from neurodrive.core.rng import Rng, child_rng
from neurodrive.env.car import ACTION_SIZE
from neurodrive.env.policies import DagPopulationPolicy
from neurodrive.env.sensors import OBSERVATION_SIZE
from neurodrive.env.world import Status
from neurodrive.learn.base import LearnerState, UnitResult
from neurodrive.learn.evolution.neat.genome import (
    DEFAULT_OUTPUT_ACTIVATION,
    Genome,
    genome_from_dict,
    genome_to_dict,
    minimal_genome,
)
from neurodrive.learn.evolution.neat.innovation import InnovationTracker
from neurodrive.learn.evolution.neat.phenotype import genome_to_network
from neurodrive.learn.evolution.neat.reproduction import (
    NeatBreeding,
    NeatGenerators,
    ReproductionSettings,
    next_generation,
)
from neurodrive.learn.evolution.neat.speciation import (
    SpeciationSettings,
    SpeciationState,
    Species,
)
from neurodrive.learn.evolution.random_search import (
    Evaluation,
    RandomSearchSettings,
    Roads,
    drive_population,
    road_of_start,
    training_roads,
)

Array = NDArray[np.float64]

STATE_VERSION = 1  # the layout of NeatLearner.state()'s info


@dataclass(frozen=True)
class NeatSettings:
    """What a NEAT generation is, how it is scored and how it breeds.

    ``population`` is N; ``start_fractions``, ``lateral_offsets``, ``target_laps`` and
    ``fitness_formula`` give the evaluation exactly as for random search, the GA and ES;
    ``output_activation`` is the output nodes' activation in the starting genome; ``speciation``
    and ``reproduction`` are 9B.4's settings (``reproduction.mutation.weight_limit`` is also the
    range of the first generation's weights, Xavier's when ``None``). The defaults are
    ``configs/neat.yaml``'s: N = 50, the GA's (ADR-080, D3A), and the paper's values elsewhere.
    """

    population: int = 50
    start_fractions: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
    lateral_offsets: tuple[float, ...] = (0.0, 1.5)
    target_laps: int = 2
    fitness_formula: str = "time_bonus"
    output_activation: str = DEFAULT_OUTPUT_ACTIVATION
    speciation: SpeciationSettings = field(default_factory=SpeciationSettings)
    reproduction: ReproductionSettings = field(default_factory=ReproductionSettings)

    def __post_init__(self) -> None:
        n = self.population
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 2:
            raise ValueError(f"the population must be a whole number of at least 2, got {n!r}")
        get_activation(self.output_activation)  # raises ValueError for an unknown name
        if not isinstance(self.speciation, SpeciationSettings):
            raise TypeError("speciation must be SpeciationSettings")
        if not isinstance(self.reproduction, ReproductionSettings):
            raise TypeError("reproduction must be ReproductionSettings")
        self.evaluation()  # random search's settings check the starts, laps and formula

    @property
    def starts_per_network(self) -> int:
        """S, the number of evaluation starts each network drives."""
        return len(self.start_fractions) * len(self.lateral_offsets)

    def evaluation(self) -> RandomSearchSettings:
        """The evaluation as random search's settings (its network spec is not used)."""
        return RandomSearchSettings(
            candidates=self.population,
            start_fractions=self.start_fractions,
            lateral_offsets=self.lateral_offsets,
            target_laps=self.target_laps,
            fitness_formula=self.fitness_formula,
        )


def evaluate_dag_networks(
    networks: list[DagNetwork], track: Roads, settings: RandomSearchSettings
) -> Evaluation:
    """Drive every DAG network from every start of ``settings`` on ``track`` in one world, and
    score them with random search's ``drive_population``: one ``DagPopulation`` holding each
    network S times (car j is network j // S). A network drives exactly as it would alone
    (ADR-077), so its fitness does not depend on the other networks of the generation."""
    if not networks:
        raise ValueError("need at least one network to evaluate")
    s = settings.starts_per_network
    cars = [net for net in networks for _ in range(s)]
    policy = DagPopulationPolicy(DagPopulation(cars))
    return drive_population(policy, len(networks), track, settings)


# ---------------------------------------------------------------- the speciation state as JSON


def speciation_state_to_dict(state: SpeciationState) -> dict[str, Any]:
    """The speciation state as JSON-friendly values: every species (id, representative genome as
    a genome v1 dict, created, best fitness, last improved), the threshold and the next id."""
    return {
        "species": [
            {
                "id": sp.id,
                "representative": genome_to_dict(sp.representative),
                "created": sp.created,
                "best_fitness": sp.best_fitness,
                "last_improved": sp.last_improved,
            }
            for sp in state.species
        ],
        "threshold": state.threshold,
        "next_id": state.next_id,
    }


def speciation_state_from_dict(data: dict[str, Any]) -> SpeciationState:
    """Rebuild a speciation state from :func:`speciation_state_to_dict`."""
    species = tuple(
        Species(
            int(sp["id"]),
            genome_from_dict(sp["representative"]),
            int(sp["created"]),
            float(sp["best_fitness"]),
            int(sp["last_improved"]),
        )
        for sp in data["species"]
    )
    return SpeciationState(species, float(data["threshold"]), int(data["next_id"]))


def genome_sizes(genome: Genome) -> tuple[int, int, int]:
    """(hidden nodes, enabled wires, P = enabled wires + hidden nodes + outputs) of a genome."""
    return genome.n_hidden, genome.n_enabled, genome.n_parameters


def _species_line(bred: NeatBreeding, threshold: float) -> dict[str, Any]:
    """The ``extra/species.jsonl`` record of a generation: the threshold its speciation used, the
    next one, and every species' report (members are in the ``population`` line's ``species``)."""
    return {
        "threshold": threshold,
        "next_threshold": bred.state.threshold,
        "species": [
            {
                "id": r.id,
                "created": r.created,
                "size": r.size,
                "representative": r.representative,
                "mean_fitness": r.mean_fitness,
                "best_member": r.best_member,
                "best_fitness": r.best_fitness,
                "best_ever": r.best_ever,
                "last_improved": r.last_improved,
                "stagnant": r.stagnant,
                "protected": r.protected,
                "quota": r.quota,
                "seats": r.seats,
                "elites": r.elites,
            }
            for r in bred.species
        ],
    }


class NeatLearner:
    """NEAT as a learner (learner v1, resumable; task 9B.4a, ADR-080).

    One unit is one generation (see the module docstring). Generation 1 is N minimal genomes
    (every input wired to every output, no hidden node) drawn from the "init" child generator;
    breeding uses the "selection", "crossover" and "mutation" children (``NeatGenerators``).
    Before unit 1 the checkpoint is genome 0 of generation 1; after unit g it is generation g's
    champion. ``current_networks`` returns ``DagNetwork``s, which the runner saves as DAG files.
    """

    name = "neat"
    feedback_kind = "episode_score"

    def __init__(self, settings: NeatSettings, track: Roads, rng: Rng) -> None:
        self.tracks = training_roads(track)  # one road or several (limitation L5.1a)
        road_of_start(settings.evaluation().starts_per_network, len(self.tracks))
        self.settings, self.track = settings, self.tracks[0]
        self.tracker = InnovationTracker(OBSERVATION_SIZE, ACTION_SIZE)
        init = child_rng(rng, "init")
        limit = settings.reproduction.mutation.weight_limit
        self.genomes: tuple[Genome, ...] = tuple(
            minimal_genome(self.tracker, init, limit, settings.output_activation)
            for _ in range(settings.population)
        )
        self.generators = NeatGenerators.from_master(rng)
        self.species_state = SpeciationState.initial(settings.speciation)
        self.champion: Genome = self.genomes[0]  # generation 1's row 0 before unit 1
        self.champion_fitness: float | None = None
        self.best_fitness: float | None = None  # the best champion of every generation so far
        self.best_unit = 0
        self.units = 0
        # the rows of the current generation that are unchanged copies, and what they scored
        self.elite_rows: list[int] = []
        self.elite_fitness: list[float] = []

    def train_unit(self) -> UnitResult:
        """Score this generation, record its champion and statistics, breed the next one."""
        st = self.settings
        self.units += 1
        g = self.units
        genomes = self.genomes
        networks = [genome_to_network(x) for x in genomes]
        ev = evaluate_dag_networks(networks, self.tracks, st.evaluation())
        f = ev.fitness
        drift = None
        if self.elite_rows:
            drift = float(np.max(np.abs(f[self.elite_rows] - np.asarray(self.elite_fitness))))
        champion = int(np.argsort(-f, kind="stable")[0])
        self.champion, self.champion_fitness = genomes[champion], float(f[champion])
        improved = self.best_fitness is None or self.champion_fitness > self.best_fitness
        if improved:
            self.best_fitness, self.best_unit = self.champion_fitness, g

        threshold = self.species_state.threshold
        bred = next_generation(
            genomes,
            f,
            self.species_state,
            g,
            self.tracker,
            self.generators,
            st.speciation,
            st.reproduction,
        )
        sizes = np.array([genome_sizes(x) for x in genomes], dtype=np.int64)  # (N, 3)
        finished = (ev.status == Status.FINISHED).sum(axis=1)
        crashed = (ev.status == Status.CRASHED).sum(axis=1)
        drives = f.size * st.starts_per_network
        hidden, wires, params = genome_sizes(self.champion)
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
            "finishers": int((finished == st.starts_per_network).sum()),
            "elite_drift": drift,
            "improved": improved,
            "best_unit": self.best_unit,
            "species": len(bred.species),
            "threshold": threshold,
            "champion_hidden": hidden,
            "champion_wires": wires,
            "champion_parameters": params,
            "mean_hidden": float(sizes[:, 0].mean()),
            "max_hidden": int(sizes[:, 0].max()),
            "mean_parameters": float(sizes[:, 2].mean()),
            "innovations": self.tracker.n_innovations,
        }
        line: dict[str, Any] = {
            "fitness": f.tolist(),
            "finished": finished.tolist(),
            "crashed": crashed.tolist(),
            "species": list(bred.speciation.assignment),
            "hidden": sizes[:, 0].tolist(),
            "wires": sizes[:, 1].tolist(),
            "parameters": sizes[:, 2].tolist(),
            "elite": list(self.elite_rows),
            "champion": champion,
            "champion_genome": genome_to_dict(self.champion),
        }
        species_line = _species_line(bred, threshold)

        # Generation g + 1 and which of its rows are unchanged copies of generation g.
        self.elite_rows = [r for r, o in enumerate(bred.offspring) if o.origin == "elite"]
        self.elite_fitness = [float(f[bred.offspring[r].parents[0]]) for r in self.elite_rows]
        self.genomes, self.species_state = bred.genomes, bred.state
        return UnitResult(
            metrics=metrics,
            env_steps=ev.env_steps,
            new_best=improved,
            extra={"population": line, "species": species_line},
        )

    def current_networks(self) -> list[DagNetwork]:
        """The champion of the latest scored generation (generation 1's row 0 before it)."""
        return [genome_to_network(self.champion)]

    def state(self) -> LearnerState:
        """Everything the next unit needs (module docstring), as JSON values (no arrays)."""
        return LearnerState(
            arrays={},
            info={
                "version": STATE_VERSION,
                "units": self.units,
                "genomes": [genome_to_dict(x) for x in self.genomes],
                "champion": genome_to_dict(self.champion),
                "champion_fitness": self.champion_fitness,
                "best_fitness": self.best_fitness,
                "best_unit": self.best_unit,
                "elite_rows": list(self.elite_rows),
                "elite_fitness": list(self.elite_fitness),
                "tracker": self.tracker.state(),
                "speciation": speciation_state_to_dict(self.species_state),
                "generators": self.generators.state(),
            },
        )

    def restore(self, state: LearnerState) -> None:
        """Become exactly the learner that produced ``state``."""
        info = state.info
        if info.get("version") != STATE_VERSION:
            raise ValueError(f"unknown NEAT learner state version {info.get('version')!r}")
        genomes = tuple(genome_from_dict(d) for d in info["genomes"])
        if len(genomes) != self.settings.population:
            raise ValueError(
                f"the state holds {len(genomes)} genomes, "
                f"the settings say {self.settings.population}"
            )
        tracker = InnovationTracker.from_state(info["tracker"])
        for genome in genomes:
            tracker.check(genome)
        self.genomes, self.tracker = genomes, tracker
        self.champion = genome_from_dict(info["champion"])
        self.champion_fitness = info["champion_fitness"]
        self.best_fitness, self.best_unit = info["best_fitness"], info["best_unit"]
        self.units = info["units"]
        self.elite_rows = [int(r) for r in info["elite_rows"]]
        self.elite_fitness = [float(v) for v in info["elite_fitness"]]
        self.species_state = speciation_state_from_dict(info["speciation"])
        self.generators.set_state(info["generators"])
