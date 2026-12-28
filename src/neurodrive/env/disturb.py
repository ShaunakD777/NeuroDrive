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
"""

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from neurodrive.core.rng import Rng, child_rng, make_rng
from neurodrive.env.car import DEFAULT_PARAMS, CarParams
from neurodrive.env.policies import Policy
from neurodrive.env.sensors import RAY_ANGLES, RAY_RANGE

Array = NDArray[np.float64]

N_RAYS = len(RAY_ANGLES)  # the first five entries of an observation
# What can be changed about the car, by its everyday name: the constant of CarParams it scales.
CAR_CHANGES = {"grip": "a_lat_max", "drag": "drag", "brakes": "a_brk"}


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

    Names are the keys of :data:`CAR_CHANGES`. Factors must be positive (CarParams checks it).
    """
    unknown = sorted(set(factors) - set(CAR_CHANGES))
    if unknown:
        raise ValueError(
            f"unknown change {', '.join(unknown)}; choose from {', '.join(CAR_CHANGES)}"
        )
    fields = {CAR_CHANGES[name]: factor for name, factor in factors.items()}
    return replace(base, **{f: getattr(base, f) * factor for f, factor in fields.items()})
