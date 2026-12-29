"""Changed conditions for robustness tests (task 12.2, ADR-093): noisy sensors and a changed car.

A driver is trained under observation v1 and physics v1. These helpers change the *conditions of a
test drive* and nothing else: the contracts, the world's rules and the driver stay as they are.

* **Noisy sensors** (:class:`NoisySensors`). Before every decision each of the five ray readings
  gets its own random error: reading' = clip(reading + (sigma / 50) * z, 0, 1), where sigma is the
  typical error in metres, 50 m the range of a ray, and z a fresh draw from the bell curve with mean
  0 and spread 1. Example: a wall at 10 m reads 0.20; with sigma = 2 m and z = +1.5 the driver sees
  0.20 + 0.04 * 1.5 = 0.26, as if the wall were at 13 m. Speed and heading error stay exact.
* **A changed car** (:func:`changed_car`). One or more constants of physics v1 times a factor.
  Example: a bend of radius r can be driven at most at v = sqrt(a_lat_max * r): 14.2 m/s for
  r = 22.5 m, and 10.1 m/s with half the grip.

Practice under change (limitation L12.2, ADR-147): :class:`DisturbRanges` and
:func:`draw_conditions` draw a condition per practice drive (sensor noise sigma, grip, drag and
brakes factors, each uniform in its range), and :func:`noisy_rays` applies the noise rule above
with one sigma per row. Learners use them only when their config's ``disturb`` section is given.
"""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from neurodrive.core.rng import Rng, child_rng, make_rng
from neurodrive.env.car import DEFAULT_PARAMS, CarFactors, CarParams
from neurodrive.env.policies import Policy
from neurodrive.env.sensors import RAY_ANGLES, RAY_RANGE

Array = NDArray[np.float64]

N_RAYS = len(RAY_ANGLES)  # the first five entries of an observation
# What can be changed about the car, by its everyday name: the constant of CarParams it scales.
CAR_CHANGES = {"grip": "a_lat_max", "drag": "drag", "brakes": "a_brk"}
# What the live view can change (limitation LV.10, ADR-155): also the top speed, a ceiling, and the
# engine, the push. A list of its own, because the studies take their test conditions from
# CAR_CHANGES, which must stay as it was when they ran.
LIVE_CAR_CHANGES = {**CAR_CHANGES, "top_speed": "v_max", "engine": "a_acc"}


class NoisySensors:
    """A driver whose distance sensors are noisy: it hands ``policy`` the observations with a
    fresh error on every ray reading, and returns the policy's actions.

    ``sigma_m`` is the typical error in metres. Every step draws 5 numbers for every car, also for
    cars that have stopped, so a car's errors never depend on how the other cars are doing, and two
    drivers given the same generator state meet the same errors. With ``keep`` true, ``seen`` holds
    the observations as the policy saw them, one (N, 7) array per step.
    """

    def __init__(self, policy: Policy, sigma_m: float, rng: Rng, keep: bool = False) -> None:
        if not sigma_m >= 0:
            raise ValueError(f"sigma_m must not be negative, got {sigma_m}")
        self.policy = policy
        self.sigma = sigma_m / RAY_RANGE
        self.rng = rng
        self.keep = keep
        self.seen: list[Array] = []

    def see(self, observations: Array) -> Array:
        """The observations as the driver sees them: a copy with a fresh error on every ray
        reading (one draw of N x 5 numbers). The live view uses it on its own (limitation L12.8),
        so the Network view shows what the driver was shown."""
        noisy = np.array(observations, dtype=np.float64)  # a copy: the world's own stays exact
        errors = self.sigma * self.rng.standard_normal((len(noisy), N_RAYS))
        noisy[:, :N_RAYS] = np.clip(noisy[:, :N_RAYS] + errors, 0.0, 1.0)
        if self.keep:
            self.seen.append(noisy)
        return noisy

    def act(self, observations: Array) -> Array:
        return self.policy.act(self.see(observations))


def noise_rng(seed: int, sigma_m: float, repeat: int = 0) -> Rng:
    """The generator of the sensor errors of one noisy drive, named as Study S12 named it: the
    child stream "sigma <sigma_m> repeat <repeat>" of ``make_rng(seed)``. Seed 122 (S12's), sigma
    4 and repeat 2 give the errors of S12's drives "noise 4 #2", draw for draw."""
    return child_rng(make_rng(seed), f"sigma {sigma_m:g} repeat {repeat}")


def changed_car(factors: dict[str, float], base: CarParams = DEFAULT_PARAMS) -> CarParams:
    """``base`` with the named constants multiplied: ``{"grip": 0.5}`` is a car with half the grip.

    Names are the keys of :data:`LIVE_CAR_CHANGES`. Factors must be positive (CarParams checks it).
    """
    unknown = sorted(set(factors) - set(LIVE_CAR_CHANGES))
    if unknown:
        raise ValueError(
            f"unknown change {', '.join(unknown)}; choose from {', '.join(LIVE_CAR_CHANGES)}"
        )
    fields = {LIVE_CAR_CHANGES[name]: factor for name, factor in factors.items()}
    return replace(base, **{f: getattr(base, f) * factor for f, factor in fields.items()})


@dataclass(frozen=True)
class DisturbRanges:
    """The ranges practice conditions are drawn from (limitation L12.2, ADR-147), each a pair
    (lo, hi): ``noise_m`` the sensor error sigma in metres, ``grip``, ``drag`` and ``brakes`` the
    factors of :class:`~neurodrive.env.car.CarFactors`. Defaults: the phase 12 Brief's D5 ranges.
    """

    noise_m: tuple[float, float] = (0.0, 2.0)
    grip: tuple[float, float] = (0.7, 1.0)
    drag: tuple[float, float] = (0.75, 1.5)
    brakes: tuple[float, float] = (0.5, 1.0)

    def __post_init__(self) -> None:
        for name in ("noise_m", "grip", "drag", "brakes"):
            lo, hi = (float(x) for x in getattr(self, name))
            if not lo <= hi:
                raise ValueError(f"{name}: the low end {lo} is above the high end {hi}")
            if name == "noise_m" and lo < 0:
                raise ValueError("noise_m must not be negative")
            if name != "noise_m" and lo <= 0:
                raise ValueError(f"{name} factors must be positive")
            object.__setattr__(self, name, (lo, hi))


@dataclass(frozen=True)
class Conditions:
    """n drawn conditions: each entry's car (``factors``) and its sensor error sigma in metres."""

    factors: CarFactors
    sigma_m: Array

    @property
    def n(self) -> int:
        """Number of conditions."""
        return self.factors.n

    def take(self, index: NDArray[np.intp]) -> "Conditions":
        """The conditions at ``index``, in that order (for example one per car from one per
        start)."""
        f = self.factors
        return Conditions(
            CarFactors(f.grip[index], f.drag[index], f.brakes[index]), self.sigma_m[index]
        )


def draw_conditions(rng: Rng, n: int, ranges: DisturbRanges) -> Conditions:
    """n conditions from ``rng``: n grip factors, then n drag, then n brakes, then n sigma, each
    uniform in its range (lo + (hi - lo) * w, w uniform in [0, 1)). Example: drag in
    [0.75, 1.5] with w = 0.25 gives 0.75 + 0.75 * 0.25 = 0.9375."""
    grip, drag, brakes, sigma = (
        rng.uniform(lo, hi, size=n)
        for lo, hi in (ranges.grip, ranges.drag, ranges.brakes, ranges.noise_m)
    )
    return Conditions(CarFactors(grip, drag, brakes), sigma)


def noisy_rays(observations: Array, sigma_m: Array, z: Array) -> Array:
    """A copy of ``observations`` (rows of 7) whose five ray readings carry the errors
    (sigma_m[i] / 50) * z[i, j], clipped to [0, 1]: :class:`NoisySensors`' rule with one sigma per
    row. ``z`` holds one bell-curve number per row and ray. Example: a reading 0.20, sigma 2 m and
    z = +1.5 give 0.20 + 0.04 * 1.5 = 0.26."""
    noisy = np.array(observations, dtype=np.float64)
    errors = (np.asarray(sigma_m, dtype=np.float64)[:, None] / RAY_RANGE) * z
    noisy[:, :N_RAYS] = np.clip(noisy[:, :N_RAYS] + errors, 0.0, 1.0)
    return noisy
