"""The scripted expert: a hand-written driver with privileged state (ADR-009, ARCHITECTURE §6.7).

The expert reads what no network is given: each car's arc length ``s`` along the centreline and
the shape of the road ahead. It drives with two rules.

* **Steering, pure pursuit.** Aim at the centreline point a look-ahead distance
  ell = 8 m + 0.5 s * v ahead. With alpha the angle from the car's heading to that point
  (positive = to the left) and d the straight distance to it, the circle that leaves the car
  along its heading and passes through the point has curvature kappa = 2 sin(alpha) / d. The
  car follows curvature kappa with its wheels at delta = atan(kappa * Lw), so
  steer = -delta / delta_max (positive steer turns right), clipped to [-1, 1].
  Example: car at (0, 0) heading east, target (10, 5): alpha = 26.57 deg, d = 11.18 m,
  kappa = 0.08 /m (a 12.5 m circle), delta = atan(0.2) = 0.1974 rad, steer = -0.395.
* **Throttle, curvature speed control.** A speed profile v_ref(s) is built once per track: the
  bend speed min(v_max, sqrt(grip_share * a_lat / kappa)) with kappa averaged over 9 m, then a
  backward pass v_ref(s) <= sqrt(v_ref(s + ds)^2 + 2 * brake_share * a_brk * ds) so that the car
  starts slowing in time. Each step, throttle = speed_gain * (v_ref(s) - v), clipped.
  Example: a 13 m hairpin gives sqrt(0.8 * 9 * 13) = 9.67 m/s; braking at 0.7 * 16 = 11.2 m/s^2
  from 30 m/s starts (900 - 93.6) / 22.4 = 36.0 m before it.

The Policy protocol hands a policy only the 7 observations, which do not hold this state, so a
:class:`ScriptedExpert` is bound to the :class:`~neurodrive.env.world.World` it drives and reads
the state from it. ``label()`` is the teacher-label tap (any state, for imitation and DAgger);
``act(observations)`` makes it a Policy for ``run_episode`` and the exam.

Since limitation L5.3 (ADR-112) there are two more, :class:`RacingExpert` with two settings. They
use the same two rules along the *racing line* (``env/driving_line.py``: the straightest path that
stays within h metres of the centreline) instead of the centreline:

* ``racing_expert`` (``RACING_EXPERT``) plans with the first expert's shares of grip and braking,
  so what differs is the line (and the shorter look-ahead that following it needs);
* ``racing_expert_full`` (``FULL_RACING_EXPERT``) drives at the limit: all of the grip, all of the
  brakes, a sharper pedal and more of the road.

Example: the training loop's sharpest bend has a centreline radius of 22.5 m, so the first expert
takes it at sqrt(0.8 * 9 * 22.5) = 12.7 m/s; the racing line's sharpest bend is about 36 m, which
allows sqrt(0.8 * 9 * 36) = 16.1 m/s, and the full-power expert's about 34.6 m, sqrt(9 * 34.6) =
17.7 m/s with all of the grip.
``EXPERTS`` lists the three by the name datasets and baselines use.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.env.car import DEFAULT_PARAMS, CarParams
from neurodrive.env.driving_line import racing_line
from neurodrive.env.sensors import OBSERVATION_SIZE
from neurodrive.env.track import Track
from neurodrive.env.world import World

Array = NDArray[np.float64]


@dataclass(frozen=True)
class ExpertParams:
    """The expert's settings (see the module docstring for the formulas they enter)."""

    look_base: float = 8.0  # look-ahead at standstill, metres
    look_per_speed: float = 0.5  # extra look-ahead per m/s of speed, seconds
    grip_share: float = 0.8  # share of the grip limit the speed profile plans to use
    brake_share: float = 0.7  # share of full braking the speed profile plans to use
    speed_gain: float = 0.5  # throttle per m/s of speed error
    curvature_window: int = 9  # samples (about metres) the curvature is averaged over

    def __post_init__(self) -> None:
        if self.look_base <= 0 or self.look_per_speed < 0:
            raise ValueError("look-ahead must be positive")
        if not (0 < self.grip_share <= 1 and 0 < self.brake_share <= 1):
            raise ValueError("grip_share and brake_share must be in (0, 1]")
        if self.speed_gain <= 0:
            raise ValueError("speed_gain must be positive")
        if self.curvature_window < 1 or self.curvature_window % 2 == 0:
            raise ValueError("curvature_window must be a positive odd number of samples")


DEFAULT_EXPERT = ExpertParams()


@dataclass(frozen=True)
class RacingParams(ExpertParams):
    """A racing expert's settings: the first expert's, plus how much of the road it may use.

    The look-ahead is shorter than the first expert's: a car aiming far ahead cuts across a
    line that runs close to the edge. h and the look-ahead were chosen on the 12 training-split
    roads only (limitation L5.3's Brief).
    """

    look_base: float = 5.0
    look_per_speed: float = 0.25
    max_offset: float = 3.5  # h: the line stays within this many metres of the centreline

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.max_offset >= 0:
            raise ValueError("max_offset must be 0 or more")


RACING_EXPERT = RacingParams()
FULL_RACING_EXPERT = RacingParams(
    look_base=4.0,
    look_per_speed=0.2,
    grip_share=1.0,
    brake_share=1.0,
    speed_gain=2.0,
    max_offset=4.0,
)
# Every scripted expert by its name: the teacher kind of its datasets and, except for the first
# (whose baseline is called scripted_expert), its baseline run's method.
EXPERTS: dict[str, ExpertParams] = {
    "expert": DEFAULT_EXPERT,
    "racing_expert": RACING_EXPERT,
    "racing_expert_full": FULL_RACING_EXPERT,
}


def expert_kind(params: ExpertParams) -> str:
    """The name of the expert these settings make (settings not in ``EXPERTS`` count as the
    plain expert of their line)."""
    for name, known in EXPERTS.items():
        if type(known) is type(params) and known == params:
            return name
    return "racing_expert" if isinstance(params, RacingParams) else "expert"


def speed_profile(
    track: Track, car: CarParams = DEFAULT_PARAMS, params: ExpertParams = DEFAULT_EXPERT
) -> Array:
    """Target speed v_ref (m/s) at every centreline sample of ``track``.

    1. Curvature at sample i: kappa_i = |turn angle to the next sample| / spacing, averaged over
       ``curvature_window`` samples centred on i (wrapping round the loop).
    2. Bend speed: min(v_max, sqrt(grip_share * a_lat / kappa_i)).
    3. Backward pass: walking round the loop backwards, v_i <= sqrt(v_(i+1)^2 + 2 b ds_i) with
       b = brake_share * a_brk, so the car can slow down in time for every bend. Two rounds let
       the start line's wrap-round settle.
    """
    return _profile(track.heading, np.diff(np.append(track.s, track.length)), car, params)


def _profile(heading: Array, ds: Array, car: CarParams, params: ExpertParams) -> Array:
    """:func:`speed_profile` for any closed path, given the direction of travel at every sample
    and the distance from each sample to the next."""
    turn = np.angle(np.exp(1j * np.diff(np.append(heading, heading[0]))))
    kappa = np.abs(turn) / ds
    half = params.curvature_window // 2
    padded = np.concatenate([kappa[len(kappa) - half :], kappa, kappa[:half]])
    window = np.ones(params.curvature_window) / params.curvature_window
    kappa = np.convolve(padded, window, mode="valid")
    v = np.minimum(car.v_max, np.sqrt(params.grip_share * car.a_lat_max / np.maximum(kappa, 1e-12)))
    brake = params.brake_share * car.a_brk
    n = len(v)
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            v[i] = min(v[i], np.sqrt(v[(i + 1) % n] ** 2 + 2.0 * brake * ds[i]))
    return v


def pursuit_steer(
    x: ArrayLike,
    y: ArrayLike,
    psi: ArrayLike,
    target_x: ArrayLike,
    target_y: ArrayLike,
    car: CarParams = DEFAULT_PARAMS,
) -> Array:
    """Pure-pursuit steering towards (target_x, target_y) for cars at (x, y) with heading psi.

    alpha = wrap(atan2(target - car) - psi) and d = |target - car|; the arc through the target
    tangent to the heading has curvature kappa = 2 sin(alpha) / d; the wheel angle that drives
    it is atan(kappa * Lw); steer = -angle / delta_max (positive steer turns right), clipped.
    """
    dx = np.asarray(target_x, dtype=np.float64) - np.asarray(x, dtype=np.float64)
    dy = np.asarray(target_y, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    alpha = np.angle(np.exp(1j * (np.arctan2(dy, dx) - np.asarray(psi, dtype=np.float64))))
    distance = np.maximum(np.hypot(dx, dy), 1e-9)
    kappa = 2.0 * np.sin(alpha) / distance
    return np.clip(-np.arctan(kappa * car.wheelbase) / car.delta_max, -1.0, 1.0)


class ScriptedExpert:
    """The expert driver for every car of one world (privileged: it reads the world's state)."""

    def __init__(self, world: World, params: ExpertParams = DEFAULT_EXPERT) -> None:
        self.world = world
        self.params = params
        self.v_ref = speed_profile(world.track, world.params, params)

    def label(self) -> Array:
        """The expert's (steer, throttle) for every car in the world's current state, (N, 2)."""
        world, track, p = self.world, self.world.track, self.params
        cars = world.cars
        ahead = p.look_base + p.look_per_speed * cars.v
        target_x, target_y = self._target(world.s + ahead)
        steer = pursuit_steer(cars.x, cars.y, cars.psi, target_x, target_y, world.params)
        sample = np.clip(np.searchsorted(track.s, world.s, side="right") - 1, 0, len(track.s) - 1)
        throttle = np.clip(p.speed_gain * (self.v_ref[sample] - cars.v), -1.0, 1.0)
        return np.stack([steer, throttle], axis=1)

    def _target(self, s: Array) -> tuple[Array, Array]:
        """The point to aim at for arc length ``s``: here on the centreline."""
        x, y, _ = self.world.track.point_at(s)
        return x, y

    def act(self, observations: Array) -> Array:
        """Policy protocol: the expert's actions. The observations are checked, not used."""
        obs = np.asarray(observations, dtype=np.float64)
        expected = (self.world.n, OBSERVATION_SIZE)
        if obs.shape != expected:
            raise ValueError(f"observations must have shape {expected}, got {obs.shape}")
        return self.label()


class RacingExpert(ScriptedExpert):
    """The first expert's two rules along the racing line (limitation L5.3, ADR-112).

    Places on the line are named by the centreline's arc length s, as everywhere else: the line's
    point i sits beside centreline sample i, and between two samples the line runs straight. With
    ``max_offset`` 0 and the first expert's look-ahead it is the first expert, apart from rounding.
    """

    def __init__(self, world: World, params: RacingParams = RACING_EXPERT) -> None:
        self.world = world
        self.params = params
        track, car = world.track, world.params
        if params.max_offset >= world.crash_offset:
            raise ValueError(
                f"max_offset must be below {world.crash_offset:g} m, where a car crashes"
            )
        self.line = racing_line(track, params.max_offset)
        self._piece = np.roll(self.line, -1, axis=0) - self.line
        self._spacing = np.diff(np.append(track.s, track.length))  # along the centreline
        # The line's direction at sample i runs from the sample before it to the one after it,
        # as the centreline's does; distances are measured along the line itself.
        chord = np.roll(self.line, -1, axis=0) - np.roll(self.line, 1, axis=0)
        chord = chord / np.linalg.norm(chord, axis=1, keepdims=True)
        heading = np.arctan2(chord[:, 1], chord[:, 0])
        self.v_ref = _profile(heading, np.hypot(*self._piece.T), car, params)

    def _target(self, s: Array) -> tuple[Array, Array]:
        """The point of the line beside centreline arc length ``s``."""
        track = self.world.track
        s_ = np.asarray(s, dtype=np.float64) % track.length
        i = np.clip(np.searchsorted(track.s, s_, side="right") - 1, 0, len(track.s) - 1)
        u = (s_ - track.s[i]) / self._spacing[i]
        point = self.line[i] + u[:, None] * self._piece[i]
        return point[:, 0], point[:, 1]


def make_expert(world: World, params: ExpertParams = DEFAULT_EXPERT) -> ScriptedExpert:
    """The scripted expert with these settings, driving ``world``."""
    if isinstance(params, RacingParams):
        return RacingExpert(world, params)
    return ScriptedExpert(world, params)
