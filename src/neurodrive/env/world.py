"""The World: N cars on one track, with progress, crashes and episode termination (§6.6).

A *world* owns a track and a batch of N cars. ``reset`` puts the cars on the road; each ``step``
moves them (car physics), then finds where each car now is relative to the road, and from that
updates:

* **Progress.** Each car's arc length ``s`` (distance along the road) is compared with its value
  one step ago. The difference ``ds`` is wrapped into (-L/2, L/2], where L is the loop length, so
  crossing the start line does not look like a jump of L metres. Cumulative progress ``P`` is the
  running total of ``ds``: driving forward adds to it, driving backwards subtracts from it.
  Completed laps are floor(P / L), never below 0.
* **Distance driven.** The metres the car really covered, whatever line it took: its speed after
  each step times the step's length, added up while it was running. On the inside of a bend a car
  drives fewer metres than it makes progress (limitation L7.2, ADR-124).
* **Crash.** A car crashes when its lateral offset ``e`` (sideways distance from the centreline)
  satisfies |e| > width/2 - car half-width, i.e. the car's side has reached a road edge.
* **Termination.** A car stops running (it freezes) for the first of these reasons:
  crashed; finished the target number of laps; stalled (progress over the last ``stall_window``
  seconds below ``stall_distance`` metres, checked only after ``stall_grace`` seconds); or the
  time limit was reached.

A car's *status* says which happened. Cars that are no longer running never move or accumulate
progress, but the other cars keep going. The world uses no randomness: the same start and the same
actions always give the same trajectories.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.rng import Rng
from neurodrive.env.car import DEFAULT_PARAMS, DT, CarFactors, CarParams, CarState, step_cars
from neurodrive.env.track import RoadSet, Track

Array = NDArray[np.float64]

WINDOW_HALF_SEGMENTS = 15  # projection search window: +-15 segments (about 15 m) round the last one


class Status(IntEnum):
    """Why a car is (or is not) still running. Lower numbers win when several apply at once."""

    RUNNING = 0
    CRASHED = 1
    FINISHED = 2
    STALLED = 3
    TIMEOUT = 4


@dataclass(frozen=True)
class WorldConfig:
    """Episode rules. Defaults follow ARCHITECTURE §6.6."""

    time_limit: float = 90.0  # seconds
    target_laps: int = 2  # the episode ends successfully after this many completed laps
    stall_distance: float = 2.0  # metres of progress required ...
    stall_window: float = 3.0  # ... in every window of this many seconds ...
    stall_grace: float = 2.0  # ... checked only once this many seconds have passed

    def __post_init__(self) -> None:
        if not (self.time_limit > 0 and self.stall_window > 0 and self.stall_grace >= 0):
            raise ValueError("time_limit and stall_window must be positive, stall_grace >= 0")
        if self.target_laps < 1:
            raise ValueError("target_laps must be at least 1")

    @classmethod
    def for_track(cls, track: Track, target_laps: int = 2) -> "WorldConfig":
        """Rules for ``track`` with the per-track limit of :func:`time_limit_for` (ADR-022)."""
        return cls(time_limit=time_limit_for(track.length, target_laps), target_laps=target_laps)


DEFAULT_CONFIG = WorldConfig()

LIMIT_MEAN_SPEED = 16.0  # m/s: the average speed the per-track time limit asks for (ADR-022)


def time_limit_for(
    length: float, target_laps: int = 2, mean_speed: float = LIMIT_MEAN_SPEED
) -> float:
    """Per-track time limit in seconds: ceil(target_laps * L / mean_speed) (ADR-022).

    L is the lap length in metres and mean_speed the average speed a car must hold to finish in
    time, 16 m/s by default. Example: a 2,900 m track and 2 laps give ceil(5800 / 16) =
    ceil(362.5) = 363 s.
    """
    if not (length > 0 and mean_speed > 0 and target_laps >= 1):
        raise ValueError("length and mean_speed must be positive, target_laps at least 1")
    return float(math.ceil(target_laps * length / mean_speed))


def _wrap_ds(ds: Array, length: float) -> Array:
    """Wrap arc-length differences into (-length/2, length/2]."""
    return ds - length * np.ceil((ds - length / 2.0) / length)


def _updated(old: NDArray, at: NDArray[np.intp], new: NDArray) -> NDArray:
    """A copy of ``old`` with ``new`` written at the positions ``at`` (``old`` is untouched)."""
    out = old.copy()
    out[at] = new
    return out


class World:
    """N cars on a track. Call :meth:`reset`, then :meth:`step` repeatedly.

    After ``reset``/``step`` these hold one value per car: ``cars`` (the :class:`CarState`),
    ``progress`` (P, metres), ``distance`` (metres really driven), ``laps`` (completed laps),
    ``status`` (a :class:`Status` value per car), ``s`` (arc length), ``lateral_offset`` (e),
    ``road_heading`` (tangent angle at the car's nearest centreline point), and ``last_ds``
    (progress made in the latest step). ``start`` holds the arguments of the latest ``reset`` after
    any randomness was applied, so ``reset(**world.start)`` recreates that start exactly.
    ``step_count`` and ``time`` count steps and seconds since reset.
    """

    def __init__(
        self,
        track: Track,
        config: WorldConfig = DEFAULT_CONFIG,
        params: CarParams = DEFAULT_PARAMS,
        dt: float = DT,
    ) -> None:
        self.track = track
        self.config = config
        self.params = params
        self.dt = dt
        self.limit_steps = round(config.time_limit / dt)
        self.stall_steps = round(config.stall_window / dt)
        self.grace_steps = round(config.stall_grace / dt)
        self.crash_offset = track.width / 2.0 - params.half_width
        self.factors: CarFactors | None = None  # per-car grip, drag and brakes (L12.2)
        self._ready = False

    # ── reading the state ───────────────────────────────────────────────────────────────────

    @property
    def n(self) -> int:
        """Number of cars."""
        return self.cars.n

    @property
    def ready(self) -> bool:
        """True once :meth:`reset` has been called."""
        return self._ready

    @property
    def running(self) -> NDArray[np.bool_]:
        """True for cars still driving (equals ``cars.alive``)."""
        return self.cars.alive

    @property
    def laps(self) -> NDArray[np.intp]:
        """Completed laps, floor(P / L_track), never below 0."""
        return np.maximum(np.floor(self.progress / self.track.length), 0).astype(np.intp)

    @property
    def time(self) -> float:
        """Seconds since reset."""
        return self.step_count * self.dt

    @property
    def done(self) -> bool:
        """True when no car is running any more."""
        return not bool(self.cars.alive.any())

    # ── reset ───────────────────────────────────────────────────────────────────────────────

    def reset(
        self,
        n: int | None = None,
        s0: ArrayLike | None = None,
        lateral: ArrayLike = 0.0,
        heading_offset: ArrayLike = 0.0,
        speed: ArrayLike = 0.0,
        rng: Rng | None = None,
        random_s0: bool = False,
        lateral_jitter: float = 0.0,
        heading_jitter: float = 0.0,
        factors: CarFactors | None = None,
    ) -> None:
        """Place N cars on the road and clear all progress.

        Car i starts at arc length ``s0[i]`` (default: the track's start, ``s0`` in the file),
        shifted sideways by ``lateral[i]`` metres (positive = left of the centreline), with
        heading equal to the road direction plus ``heading_offset[i]`` radians, and speed
        ``speed[i]``. Scalars apply to every car; ``n`` defaults to the length of the longest
        array argument (1 if all are scalars).

        Seeded random starts: pass a generator ``rng`` (from ``core/rng.py``) and any of

        * ``random_s0=True``: every car (that was not given an explicit ``s0``) starts at an
          arc length drawn uniformly from [0, L_track);
        * ``lateral_jitter`` (j, metres): a number drawn uniformly from [-j, +j] is added to
          each car's sideways offset;
        * ``heading_jitter`` (h, radians): likewise added to each car's heading offset.

        Draws happen in that order (arc length, lateral, heading), N numbers each, only for the
        options used, so the same seed and arguments always give the same start. Asking for
        randomness without an ``rng`` raises an error.

        ``factors`` (limitation L12.2, ADR-147): one :class:`CarFactors` entry per car, kept until
        the next reset: each car its own grip, drag and brakes. Without them every car is the
        world's ``params`` car, as before.
        """
        wants_random = random_s0 or lateral_jitter != 0.0 or heading_jitter != 0.0
        if wants_random and rng is None:
            raise ValueError("random_s0 / jitter need an rng (a seeded generator from core/rng)")
        if lateral_jitter < 0.0 or heading_jitter < 0.0:
            raise ValueError("jitter ranges must not be negative")
        explicit_s0 = s0 is not None
        arrays = [
            np.atleast_1d(np.asarray(a, float))
            for a in (self.track.start_s0 if s0 is None else s0, lateral, heading_offset, speed)
        ]
        count = n if n is not None else max(len(a) for a in arrays)
        if factors is not None and factors.n != count:
            raise ValueError(f"factors for {factors.n} cars, but {count} are placed")
        s_start, lat, dpsi, v = (np.broadcast_to(a, (count,)).copy() for a in arrays)
        if rng is not None:
            if random_s0 and not explicit_s0:
                s_start = rng.uniform(0.0, self.track.length, size=count)
            if lateral_jitter > 0.0:
                lat = lat + rng.uniform(-lateral_jitter, lateral_jitter, size=count)
            if heading_jitter > 0.0:
                dpsi = dpsi + rng.uniform(-heading_jitter, heading_jitter, size=count)

        # The start actually used (after any random draws), so a recording can recreate it exactly.
        self.start = {
            "s0": s_start.copy(),
            "lateral": lat.copy(),
            "heading_offset": dpsi.copy(),
            "speed": v.copy(),
        }

        x, y, road = self.track.point_at(s_start)
        x = x - lat * np.sin(road)  # the left normal of heading h is (-sin h, cos h)
        y = y + lat * np.cos(road)
        psi = np.pi - np.mod(np.pi - (road + dpsi), 2.0 * np.pi)
        self.cars = CarState.from_pose(x, y, psi, v)

        proj = self.track.project(np.stack([x, y], axis=1))  # global search: no previous position
        self._index = proj.index
        self._s_prev = proj.s
        self.s, self.lateral_offset, self.road_heading = proj.s, proj.e, proj.heading
        self.progress = np.zeros(count)
        self.distance = np.zeros(count)
        self.last_ds = np.zeros(count)
        self.status = np.full(count, Status.RUNNING, dtype=np.int8)
        self.step_count = 0
        self._history = np.zeros((self.stall_steps + 1, count))  # ring buffer of past P values
        self.factors = factors
        self._ready = True

    def place(self, x: ArrayLike, y: ArrayLike, psi: ArrayLike, v: ArrayLike) -> None:
        """Put one car at every given pose: position (``x``, ``y``) in metres, heading ``psi`` in
        radians, speed ``v`` in m/s (limitation L6.7, ADR-121).

        :meth:`reset` places cars by road coordinates; this takes world coordinates, exactly as a
        recording stored them, so that what a car would see or an expert would do there can be
        asked again. Progress, step count and endings start afresh: it is a set of separate
        moments, not the rest of a drive, and ``start`` does not describe it.
        """
        cars = CarState.from_pose(x, y, psi, v)
        self.reset(n=len(cars.x))
        self.cars = cars
        proj = self.track.project(np.stack([cars.x, cars.y], axis=1))
        self._index, self._s_prev = proj.index, proj.s
        self.s, self.lateral_offset, self.road_heading = proj.s, proj.e, proj.heading

    # ── step ────────────────────────────────────────────────────────────────────────────────

    def step(self, steer: ArrayLike, throttle: ArrayLike) -> Array:
        """Advance every running car by one time step; return the progress ``ds`` each made.

        1. Move the cars with :func:`step_cars` (cars not running stay frozen).
        2. Find each car's new arc length ``s`` and lateral offset ``e`` with a windowed search
           around its previous position.
        3. ``ds`` = wrapped difference of ``s``; add it to progress ``P`` (running cars only).
        4. Crash if |e| > width/2 - half-width.
        5. Otherwise finish if laps >= target; stall if after the grace period progress over the
           last window is below the required distance; time out at the time limit.
        """
        if not self._ready:
            raise RuntimeError("call reset() before step()")
        was_running = self.cars.alive
        self.cars = step_cars(self.cars, steer, throttle, self.params, self.dt, self.factors)
        self.step_count += 1

        # Only the cars that were running moved: the rest keep their last place on the road, so
        # searching for it again would cost time and change nothing (task 12.3).
        moving = np.flatnonzero(was_running)
        here = np.stack([self.cars.x[moving], self.cars.y[moving]], axis=1)
        proj = self.track.project_window(here, self._index[moving], WINDOW_HALF_SEGMENTS)
        ds = np.zeros(self.n)
        ds[moving] = _wrap_ds(proj.s - self._s_prev[moving], self.track.length)
        self.progress = self.progress + ds
        self.distance = self.distance + np.where(was_running, self.cars.v, 0.0) * self.dt
        self.last_ds = ds
        self._index = _updated(self._index, moving, proj.index)
        self._s_prev = _updated(self._s_prev, moving, proj.s)
        self.s = self._s_prev
        self.lateral_offset = _updated(self.lateral_offset, moving, proj.e)
        self.road_heading = _updated(self.road_heading, moving, proj.heading)

        self._history[self.step_count % len(self._history)] = self.progress
        reference = self._history[
            (self.step_count - min(self.step_count, self.stall_steps)) % len(self._history)
        ]

        # Each rule overrides the one before it, so the priority is crash > finished > stalled
        # > timeout when several apply in the same step.
        ended = np.full(self.n, Status.RUNNING, dtype=np.int8)
        if self.step_count >= self.limit_steps:
            ended[:] = Status.TIMEOUT
        if self.step_count >= self.grace_steps:
            stalled = self.progress - reference < self.config.stall_distance
            ended = np.where(stalled, Status.STALLED, ended)
        ended = np.where(self.laps >= self.config.target_laps, Status.FINISHED, ended)
        ended = np.where(np.abs(self.lateral_offset) > self.crash_offset, Status.CRASHED, ended)

        newly_ended = was_running & (ended != Status.RUNNING)
        self.status = np.where(newly_ended, ended, self.status).astype(np.int8)
        self.cars = self.cars.with_alive(was_running & ~newly_ended)
        return ds


class WorldGroup:
    """Several worlds, each on its own road, stepped as one batch (limitation L7.6).

    A GA generation on ten roads has ten worlds of 50 cars. Stepping them one by one pays the
    fixed cost of every NumPy call ten times per step. :meth:`step` does what :meth:`World.step`
    does, for the cars of several worlds at once: the physics in one call, the projection onto
    each car's own road in one call (:class:`RoadSet`), and the endings with each world's own
    time limit, loop length and crash offset per car. Then each world gets its own part of
    every result back, so it can be read exactly as if it had stepped itself, and every number
    is the same, bit for bit (the tests compare both on stored generations).

    Each world's per-car factors (limitation L12.2) are joined like its cars. Every world must
    have been reset, and all must share the car parameters, the time step and
    the stall and lap rules (only the time limit may differ, as it does between roads of
    different lengths).
    """

    def __init__(self, worlds: Sequence[World]) -> None:
        self.worlds = tuple(worlds)
        if not self.worlds or not all(w.ready for w in self.worlds):
            raise ValueError("need at least one world, each reset")
        first = self.worlds[0]
        for w in self.worlds:
            same = (
                w.params == first.params
                and w.dt == first.dt
                and w.stall_steps == first.stall_steps
                and w.grace_steps == first.grace_steps
                and w.config.stall_distance == first.config.stall_distance
                and w.config.target_laps == first.config.target_laps
            )
            if not same:
                raise ValueError("the worlds must share car parameters, time step and rules")
        self.roads = RoadSet([w.track for w in self.worlds], WINDOW_HALF_SEGMENTS)

    def step(
        self, which: Sequence[int], steer: Sequence[ArrayLike], throttle: Sequence[ArrayLike]
    ) -> None:
        """Advance every running car of the worlds ``which`` by one time step.

        ``steer[j]`` and ``throttle[j]`` are the actions of world ``which[j]``'s cars (a scalar
        applies to all of them). The worlds must all be at the same step count. The steps are
        those of :meth:`World.step`, on the joined cars.
        """
        worlds = [self.worlds[k] for k in which]
        if not worlds:
            return
        count = worlds[0].step_count + 1
        if any(w.step_count + 1 != count for w in worlds):
            raise ValueError("the worlds stepped together must be at the same step count")
        sizes = [w.n for w in worlds]
        ends = np.cumsum(sizes)
        parts = [slice(e - n, e) for e, n in zip(ends, sizes, strict=True)]
        road = np.repeat(np.asarray(which, dtype=np.intp), sizes)

        def join(get: Callable[[World], ArrayLike]) -> NDArray:
            return np.concatenate([np.asarray(get(w)) for w in worlds])

        cars = CarState(
            join(lambda w: w.cars.x),
            join(lambda w: w.cars.y),
            join(lambda w: w.cars.psi),
            join(lambda w: w.cars.v),
            join(lambda w: w.cars.alive),
        )
        steer_all = np.concatenate(
            [np.broadcast_to(np.asarray(a, float), (n,)) for a, n in zip(steer, sizes, strict=True)]
        )
        throttle_all = np.concatenate(
            [
                np.broadcast_to(np.asarray(a, float), (n,))
                for a, n in zip(throttle, sizes, strict=True)
            ]
        )
        first = worlds[0]
        was_running = cars.alive
        factors = None  # per-car factors (L12.2): joined only when a world has them
        if any(w.factors is not None for w in worlds):
            factors = CarFactors.join(
                [w.factors if w.factors is not None else CarFactors.ones(w.n) for w in worlds]
            )
        cars = step_cars(cars, steer_all, throttle_all, first.params, first.dt, factors)

        index, s_prev = join(lambda w: w._index), join(lambda w: w._s_prev)
        lateral, heading = join(lambda w: w.lateral_offset), join(lambda w: w.road_heading)
        length = self.roads.length[road]
        moving = np.flatnonzero(was_running)
        here = np.stack([cars.x[moving], cars.y[moving]], axis=1)
        proj = self.roads.project_window(road[moving], here, index[moving])
        ds = np.zeros(len(road))
        ds[moving] = _wrap_ds(proj.s - s_prev[moving], length[moving])
        progress = join(lambda w: w.progress) + ds
        driven = np.where(was_running, cars.v, 0.0) * first.dt
        distance = join(lambda w: w.distance) + driven
        index = _updated(index, moving, proj.index)
        s_prev = _updated(s_prev, moving, proj.s)
        lateral = _updated(lateral, moving, proj.e)
        heading = _updated(heading, moving, proj.heading)

        rows = len(first._history)
        for w, part in zip(worlds, parts, strict=True):
            w._history[count % rows] = progress[part]
        at = (count - min(count, first.stall_steps)) % rows
        reference = join(lambda w: w._history[at])

        limit = np.repeat([w.limit_steps for w in worlds], sizes)
        crash = np.repeat([w.crash_offset for w in worlds], sizes)
        ended = np.where(count >= limit, Status.TIMEOUT, Status.RUNNING).astype(np.int8)
        if count >= first.grace_steps:
            stalled = progress - reference < first.config.stall_distance
            ended = np.where(stalled, Status.STALLED, ended)
        laps = np.maximum(np.floor(progress / length), 0).astype(np.intp)
        ended = np.where(laps >= first.config.target_laps, Status.FINISHED, ended)
        ended = np.where(np.abs(lateral) > crash, Status.CRASHED, ended)

        newly_ended = was_running & (ended != Status.RUNNING)
        status = np.where(newly_ended, ended, join(lambda w: w.status)).astype(np.int8)
        alive = was_running & ~newly_ended

        for w, part in zip(worlds, parts, strict=True):
            w.cars = CarState(cars.x[part], cars.y[part], cars.psi[part], cars.v[part], alive[part])
            w.step_count = count
            w.progress = progress[part]
            w.distance = distance[part]
            w.last_ds = ds[part]
            w._index = index[part]
            w._s_prev = w.s = s_prev[part]
            w.lateral_offset = lateral[part]
            w.road_heading = heading[part]
            w.status = status[part]
