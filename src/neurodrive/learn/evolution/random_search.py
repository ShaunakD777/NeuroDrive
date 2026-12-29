"""Random search (task 5.7, ADR-040): try fresh random networks, keep the best one so far.

The simplest gradient-free learner and the null model for every later one: it uses nothing but
a score per network (its *fitness*) and selection by that score. It has no memory of where good
networks were: every candidate is a fresh draw from the initial distribution (Xavier), like a
new lottery ticket. A genetic algorithm (Phase 7) must beat it at an equal budget of
environment steps, or mutation and crossover bought nothing.

**Fitness** (one number per network, from fixed starts on a training track). For one start,
with L the track length, T the time limit, p = progress / (laps · L) kept in [0, 1], c = 1 if the
car finished the target laps (else 0) and t its finishing time:

    f = p + c · (1 − t / T)

so progress counts up to 1 and a finisher gets a bonus for the time left over. The fitness F is
the mean of f over the starts; 0 ≤ F < 2. Two starts, one finishing at t = 69 s of T = 92 s
(f = 1.25) and one crashing at 30 % (f = 0.30), give F = 0.775.

**Fitness formulas** (task 7.9, ADR-062; Study S6's ablations). ``time_bonus`` is the formula
above (fitness v2, the default). Two simpler ones take a part away: ``finish_bonus`` f = p + c
(finishing counts, its time does not) and ``progress`` f = p (only the distance counts). A start
finished at 69 s of 92 s scores 1.25, 2.0 and 1.0 under the three; a crash at 30 % scores 0.30
under all of them.

**A score for real speed** (limitation L7.2, ADR-124). Progress is measured along the centreline, so
a car that keeps to the inside of a loop finishes sooner without driving faster. ``true_speed``
takes that away. With l the metres the car really drove, counted as at most 2L (two laps along the
centreline, the target distance), the corrected time is

    t' = t * 2L / l,    f = p + c * max(0, 1 - t' / T):

the time the car would have needed for all of 2L at the average speed it really drove. Example with
2L = 1,462 m and T = 92 s: 1,433 m on the inside at 20.8 m/s take t = 68.89 s, so f = 1.251 under
``time_bonus``; t' = 1,462 / 20.8 = 70.29 s gives 1.236. A car on the centreline at 21.0 m/s scores
1.243 under both. Metres beyond 2L (weaving) earn nothing, and a finish never scores below 1.

**One unit**: draw N networks; drive every network from every start in one batched world
(N · S cars, car j belongs to network j // S); score them; if the best of the batch beats the
best fitness so far (strictly), keep it. The evaluation is fixed and deterministic, so the best
fitness so far never decreases. The environment steps of a unit are the car-steps driven.

Sensors are computed only for cars still running (a stopped car's actions are ignored), which
gives the same readings and about 9× less work: most random networks stop within seconds.

**Several training roads** (limitation L5.1a, ADR-106). Given K roads instead of one, start k is
driven on road k mod K, at its fraction of *that* road's length and against *that* road's time
limit, so a network still drives each of its S starts once and F is still the mean over S. Every
road gets its own world; the worlds are stepped together, with one call of the policy per step
for all cars. With K = 1 this is the one-road evaluation exactly. Example, S = 4 and K = 2 (road
A 1,000 m, T = 125 s; road B 800 m, T = 100 s): starts 0 and 2 drive A, 1 and 3 drive B; a finish
at 100 s on A gives f = 1.2, a crash at 30 % on B 0.3, a crash at 50 % on A 0.5 and a finish at
80 s on B 1.2, so F = 3.2 / 4 = 0.8.

**Given starts** (limitation L7.1, ADR-123). By default the starts are the settings' fixed ones.
``drive_population`` can instead be handed :class:`StartPoses`: for each start k a share u_k of
its road's length, a sideways offset y_k (metres, left positive) and a turn theta_k (radians)
added to the road's heading. Start k then begins at arc length u_k · L of its own road k mod K.
The GA's fresh starts use this; every network still drives the same S starts.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.population import Population
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import Rng
from neurodrive.env.disturb import N_RAYS, Conditions, noisy_rays
from neurodrive.env.policies import Policy, PopulationPolicy
from neurodrive.env.sensors import OBSERVATION_SIZE, build_observation, edge_grid, road_grids
from neurodrive.env.track import Track
from neurodrive.env.world import Status, World, WorldConfig, WorldGroup
from neurodrive.learn.base import LearnerState, UnitResult, generator_state, set_generator_state

Array = NDArray[np.float64]

# task 7.9, ADR-062; true_speed: limitation L7.2, ADR-124
FITNESS_FORMULAS = ("time_bonus", "finish_bonus", "progress", "true_speed")

Roads = Track | Sequence[Track]  # one training road, or several (limitation L5.1a)


def as_roads(roads: Roads) -> tuple[Track, ...]:
    """One road or several, as a tuple of at least one road."""
    out = (roads,) if isinstance(roads, Track) else tuple(roads)
    if not out:
        raise ValueError("need at least one road")
    return out


def training_roads(roads: Roads) -> tuple[Track, ...]:
    """The roads as a tuple, refusing any road whose split is not ``train`` (EXPERIMENT_PROTOCOL
    rule 7: validation roads and held-out tracks are never trained on)."""
    out = as_roads(roads)
    for road in out:
        if road.split != "train":
            kind = "a validation road" if road.split == "validation" else "a held-out track"
            raise ValueError(f"{road.name!r} is {kind}; fitness may only use training tracks")
    return out


def road_of_start(starts: int, roads: int) -> NDArray[np.intp]:
    """Which road each of S starts is driven on: start k on road k mod K (K <= S)."""
    if not 1 <= roads <= starts:
        raise ValueError(f"{roads} roads but {starts} starts: every road needs at least one start")
    return np.arange(starts) % roads


@dataclass(frozen=True)
class RandomSearchSettings:
    """Everything random search needs besides the track and the generator.

    ``start_fractions`` and ``lateral_offsets`` give the evaluation starts: every offset with
    every fraction of the track length, offsets in the outer loop (the Driving Exam's layout).
    """

    spec: NetworkSpec = field(default_factory=NetworkSpec)
    init_scheme: str = "xavier"
    candidates: int = 20
    start_fractions: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
    lateral_offsets: tuple[float, ...] = (0.0, 1.5)
    target_laps: int = 2
    fitness_formula: str = "time_bonus"  # see FITNESS_FORMULAS (task 7.9, ADR-062)

    def __post_init__(self) -> None:
        if self.fitness_formula not in FITNESS_FORMULAS:
            raise ValueError(
                f"unknown fitness formula {self.fitness_formula!r}; "
                f"valid: {', '.join(FITNESS_FORMULAS)}"
            )
        if self.candidates < 1:
            raise ValueError("candidates must be at least 1")
        if not self.start_fractions or not self.lateral_offsets:
            raise ValueError("need at least one start fraction and one lateral offset")
        if self.target_laps < 1:
            raise ValueError("target_laps must be at least 1")

    @property
    def starts_per_network(self) -> int:
        """S, the number of evaluation starts each network drives."""
        return len(self.start_fractions) * len(self.lateral_offsets)

    def starts(self, length: float) -> tuple[Array, Array]:
        """Arc lengths and sideways offsets of the evaluation starts on a track ``length`` long."""
        fractions = np.asarray(self.start_fractions, dtype=np.float64)
        s0 = np.tile(fractions * length, len(self.lateral_offsets))
        lateral = np.repeat(np.asarray(self.lateral_offsets, dtype=np.float64), len(fractions))
        return s0, lateral


def start_fitness(
    progress_frac: ArrayLike,
    completed: ArrayLike,
    finish_time: ArrayLike,
    time_limit: float,
    formula: str = "time_bonus",
    distance: ArrayLike | None = None,
    target_distance: float | None = None,
) -> Array:
    """f per start (see the module docstring); t is ignored when c = 0.

    ``time_bonus``: f = p + c · (1 − t / T); ``finish_bonus``: f = p + c; ``progress``: f = p;
    ``true_speed``: f = p + c · max(0, 1 − t' / T) with t' = t · 2L / min(l, 2L), which needs l,
    the metres driven (``distance``), and 2L, the target laps along the centreline
    (``target_distance``); the other formulas ignore both.
    """
    p = np.clip(np.asarray(progress_frac, dtype=np.float64), 0.0, 1.0)
    c = np.asarray(completed, dtype=bool)
    if formula == "progress":
        return p
    if formula == "finish_bonus":
        return p + c * 1.0
    if formula == "true_speed":
        if distance is None or target_distance is None:
            raise ValueError("true_speed needs the distance driven and the target distance")
        # a car that did not finish gets t' = T, so no bonus (and no division by its distance)
        driven = np.minimum(np.asarray(distance, dtype=np.float64), target_distance)
        t = np.where(c, np.asarray(finish_time, dtype=np.float64), time_limit)
        corrected = t * (target_distance / np.where(c, driven, target_distance))
        return p + c * np.maximum(0.0, 1.0 - corrected / time_limit)
    if formula != "time_bonus":
        raise ValueError(
            f"unknown fitness formula {formula!r}; valid: {', '.join(FITNESS_FORMULAS)}"
        )
    t = np.where(c, np.asarray(finish_time, dtype=np.float64), time_limit)
    return p + c * (1.0 - t / time_limit)


@dataclass(frozen=True)
class StartPoses:
    """S evaluation starts given explicitly (limitation L7.1, ADR-123), one entry per start:
    ``fraction`` u_k in [0, 1) of the road's length, ``lateral`` y_k metres left of the centreline
    and ``heading`` theta_k radians added to the road's direction. Start speed is 0.

    Example: u = (0.25, 0.70) on a road of 731 m start at 182.75 m and 511.70 m."""

    fraction: Array
    lateral: Array
    heading: Array

    def __post_init__(self) -> None:
        arrays = [
            np.asarray(a, dtype=np.float64) for a in (self.fraction, self.lateral, self.heading)
        ]
        if any(a.ndim != 1 for a in arrays) or len({len(a) for a in arrays}) != 1:
            raise ValueError("fraction, lateral and heading need one number per start each")
        if np.any((arrays[0] < 0.0) | (arrays[0] >= 1.0)):
            raise ValueError("start fractions must lie in [0, 1)")
        for name, a in zip(("fraction", "lateral", "heading"), arrays, strict=True):
            object.__setattr__(self, name, a)

    def __len__(self) -> int:
        return len(self.fraction)

    def on(self, length: float) -> tuple[Array, Array, Array]:
        """Arc lengths, sideways offsets and turns of the starts on a road ``length`` long."""
        return self.fraction * length, self.lateral, self.heading


@dataclass(frozen=True)
class Evaluation:
    """How a batch of networks drove: per network F, per start f, outcomes, and car-steps."""

    fitness: Array  # (N,): mean of f over the starts
    per_start: Array  # (N, S): f of every start
    progress_frac: Array  # (N, S)
    status: NDArray[np.int8]  # (N, S): Status values
    finish_time: Array  # (N, S): seconds, NaN where the car did not finish
    env_steps: int  # car-steps driven (cars running at the start of each step)
    distance: Array  # (N, S): metres really driven (limitation L7.2)


@dataclass(frozen=True)
class Disturbance:
    """One generation's practice conditions (limitation L12.2, ADR-147): ``conditions`` holds one
    car and one sensor error sigma per start, the same for every network; ``rng`` draws the sensor
    errors, S x 5 bell-curve numbers every step, row k for every network's car at start k, so
    every network meets the same car and the same errors at each start."""

    conditions: Conditions
    rng: Rng


def evaluate(
    networks: list[Network],
    track: Roads,
    settings: RandomSearchSettings,
    poses: StartPoses | None = None,
    disturbance: Disturbance | None = None,
) -> Evaluation:
    """Drive every network from every start of ``settings`` on ``track`` (one road, or several:
    start k on road k mod K) and score. ``poses``, if given, replaces the settings' fixed starts
    (limitation L7.1); ``disturbance`` changes every start's car and sensors (limitation L12.2).

    Builds one layered population with every network repeated S times (car j is network j // S)
    and hands it to :func:`drive_population`.
    """
    s = settings.starts_per_network
    genomes = np.stack([net.flatten() for net in networks])
    policy = PopulationPolicy(Population.from_genomes(settings.spec, np.repeat(genomes, s, 0)))
    return drive_population(policy, len(networks), track, settings, poses, disturbance)


def drive_population(
    policy: Policy,
    n: int,
    track: Roads,
    settings: RandomSearchSettings,
    poses: StartPoses | None = None,
    disturbance: Disturbance | None = None,
) -> Evaluation:
    """Drive n networks from every start of ``settings`` and score them.

    ``track`` is one road or several; with K roads, start k is driven on road k mod K. ``policy``
    gives the N · S cars their actions; car j must belong to network j // S (each network's S
    starts side by side). The GA, ES and random search pass a layered population; NEAT (task
    9B.4a) passes one of DAG networks, so every method's fitness is measured by this same code.
    Steps: deal the starts to the roads; place every road's cars in its own world (network by
    network, as car j = network j // S orders them); each step, compute the sensors of the cars
    still running on every road still running, let the policy act once for all N · S cars, step
    each of those worlds and note when a car finishes; when no car runs any more, turn each car's
    progress, finish and time into fitness on its own road's time limit. With several roads the
    sensors of all running cars are computed in one call (:class:`neurodrive.env.sensors.RoadGrids`)
    and the worlds are stepped as one :class:`neurodrive.env.world.WorldGroup` (limitation L7.6),
    which gives exactly the numbers of doing it road by road, in about 60 % of the time.
    ``poses`` (limitation L7.1, ADR-123): S given starts instead of the settings' fixed ones, the
    same for every network; without them the code path is exactly the one before.
    ``disturbance`` (limitation L12.2, ADR-147): every car of start k drives start k's car (grip,
    drag and brakes factors), and before every decision its five ray readings get start k's error
    row of that step, scaled by start k's sigma (``disturb.noisy_rays``); the world keeps the
    exact readings. Without it, again exactly the code path before.
    """
    roads = as_roads(track)
    s = settings.starts_per_network
    if poses is not None and len(poses) != s:
        raise ValueError(f"{len(poses)} given starts, but the settings have {s} starts per network")
    if disturbance is not None and disturbance.conditions.n != s:
        raise ValueError(
            f"{disturbance.conditions.n} conditions, but the settings have {s} starts per network"
        )
    deal = road_of_start(s, len(roads))
    total = n * s
    worlds: list[World] = []
    cars_of: list[NDArray[np.intp]] = []  # the global car indices of each world's cars
    for r, road in enumerate(roads):
        starts = np.flatnonzero(deal == r)
        world = World(road, WorldConfig.for_track(road, settings.target_laps))
        factors = None  # every car the normal one, unless the generation is disturbed (L12.2)
        if disturbance is not None:
            factors = disturbance.conditions.take(np.tile(starts, n)).factors
        if poses is None:
            s0_all, lateral_all = settings.starts(road.length)
            world.reset(
                s0=np.tile(s0_all[starts], n),
                lateral=np.tile(lateral_all[starts], n),
                factors=factors,
            )
        else:  # the same given starts for every network (limitation L7.1)
            s0_all, lateral_all, heading_all = poses.on(road.length)
            world.reset(
                s0=np.tile(s0_all[starts], n),
                lateral=np.tile(lateral_all[starts], n),
                heading_offset=np.tile(heading_all[starts], n),
                factors=factors,
            )
        worlds.append(world)
        cars_of.append((np.arange(n)[:, None] * s + starts[None, :]).ravel())
    # One road: its own grid and world. Several: their grids joined and their worlds stepped as
    # one group, so each step makes one call for all roads' cars instead of one per road
    # (limitation L7.6; every number is the same).
    segments = edge_grid(roads[0]) if len(roads) == 1 else road_grids(roads)
    group = WorldGroup(worlds) if len(roads) > 1 else None
    obs = np.zeros((total, OBSERVATION_SIZE))
    finish_step = np.full(total, -1)
    env_steps = 0
    if disturbance is not None:  # car j drives start j mod S (L12.2)
        start_of_car = np.arange(total) % s
        sigma_of_car = disturbance.conditions.sigma_m[start_of_car]
    while not all(world.done for world in worlds):
        active = [r for r, world in enumerate(worlds) if not world.done]
        picked = []
        for r in active:
            world = worlds[r]
            run = np.flatnonzero(world.running)
            env_steps += len(run)
            state = world.cars
            picked.append(
                (
                    cars_of[r][run],
                    np.full(len(run), r),
                    state.x[run],
                    state.y[run],
                    state.psi[run],
                    state.v[run],
                    world.road_heading[run],
                )
            )
        cars, road, x, y, psi, v, heading = (np.concatenate(c) for c in zip(*picked, strict=True))
        obs[cars] = build_observation(
            segments, x, y, psi, v, heading, worlds[0].params.v_max, road=road
        )
        if disturbance is None:
            action = np.clip(policy.act(obs), -1.0, 1.0)
        else:  # one error row per start, shared by every network's car there (L12.2)
            z = disturbance.rng.standard_normal((s, N_RAYS))
            seen = noisy_rays(obs, sigma_of_car, z[start_of_car])
            action = np.clip(policy.act(seen), -1.0, 1.0)
        if group is None:
            worlds[0].step(action[cars_of[0], 0], action[cars_of[0], 1])
        else:  # every road's world in one batch (limitation L7.6; the same numbers)
            group.step(
                active,
                [action[cars_of[r], 0] for r in active],
                [action[cars_of[r], 1] for r in active],
            )
        for r in active:
            world, cars = worlds[r], cars_of[r]
            finished = (world.status == Status.FINISHED) & (finish_step[cars] < 0)
            finish_step[cars[finished]] = world.step_count
    progress_frac = np.zeros(total)
    status = np.zeros(total, dtype=np.int8)
    finish_time = np.full(total, np.nan)
    distance = np.zeros(total)
    per_start = np.zeros(total)
    for road, world, cars in zip(roads, worlds, cars_of, strict=True):
        frac = np.clip(world.progress / (settings.target_laps * road.length), 0.0, 1.0)
        completed = world.status == Status.FINISHED
        time = np.where(completed, finish_step[cars] * world.dt, np.nan)
        progress_frac[cars], status[cars], finish_time[cars] = frac, world.status, time
        distance[cars] = world.distance
        per_start[cars] = start_fitness(
            frac,
            completed,
            time,
            world.config.time_limit,
            settings.fitness_formula,
            world.distance,
            settings.target_laps * road.length,
        )
    shape = (n, s)
    return Evaluation(
        fitness=per_start.reshape(shape).mean(axis=1),
        per_start=per_start.reshape(shape),
        progress_frac=progress_frac.reshape(shape),
        status=status.reshape(shape),
        finish_time=finish_time.reshape(shape),
        env_steps=env_steps,
        distance=distance.reshape(shape),
    )


class RandomSearchLearner:
    """Random search as a learner (learner v1, resumable).

    The unit-0 network is the learner's first draw, not yet evaluated: with seed k it is the
    random-network baseline of seed k. Each unit draws ``settings.candidates`` new networks.
    ``track`` is one training road or several (limitation L5.1a); ``self.track`` is the first.
    """

    name = "random_search"
    feedback_kind = "episode_score"

    def __init__(self, settings: RandomSearchSettings, track: Roads, rng: Rng) -> None:
        self.tracks = training_roads(track)
        road_of_start(settings.starts_per_network, len(self.tracks))  # every road needs a start
        self.settings, self.track, self.rng = settings, self.tracks[0], rng
        self.best = init_network(settings.spec, rng, settings.init_scheme)
        self.best_fitness: float | None = None  # None until the first unit evaluated anything
        self.best_unit = 0
        self.units = 0
        self.candidates_total = 0

    def train_unit(self) -> UnitResult:
        self.units += 1
        n, spec, scheme = self.settings.candidates, self.settings.spec, self.settings.init_scheme
        batch = [init_network(spec, self.rng, scheme) for _ in range(n)]
        result = evaluate(batch, self.tracks, self.settings)
        self.candidates_total += n
        winner = int(np.argmax(result.fitness))  # the first of equal bests
        unit_best = float(result.fitness[winner])
        improved = self.best_fitness is None or unit_best > self.best_fitness
        if improved:
            self.best, self.best_fitness, self.best_unit = batch[winner], unit_best, self.units
        metrics: dict[str, Any] = {
            "best_fitness": self.best_fitness,
            "unit_best_fitness": unit_best,
            "unit_median_fitness": float(np.median(result.fitness)),
            "improved": improved,
            "best_unit": self.best_unit,
            "candidates_total": self.candidates_total,
        }
        return UnitResult(metrics=metrics, env_steps=result.env_steps, new_best=improved)

    def current_networks(self) -> list[Network]:
        return [self.best]

    def state(self) -> LearnerState:
        return LearnerState(
            arrays={"best_genome": self.best.flatten()},
            info={
                "units": self.units,
                "best_fitness": self.best_fitness,
                "best_unit": self.best_unit,
                "candidates_total": self.candidates_total,
                "rng": generator_state(self.rng),
            },
        )

    def restore(self, state: LearnerState) -> None:
        self.best = Network.unflatten(self.settings.spec, state.arrays["best_genome"])
        info = state.info
        self.units, self.best_fitness = info["units"], info["best_fitness"]
        self.best_unit, self.candidates_total = info["best_unit"], info["candidates_total"]
        set_generator_state(self.rng, info["rng"])
