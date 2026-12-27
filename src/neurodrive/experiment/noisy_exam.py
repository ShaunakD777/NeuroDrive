"""The noisy exam card of a reinforcement-learning checkpoint (limitation L10.1b, ADR-134).

An RL policy has two drivers. The *mean driver* is the network's own output mu, with no noise:
the Driving Exam drives it (ADR-085, ADR-087) and its card is ``exams/unit_<n>.json``. The
*noisy driver* is the policy that learned: every action is

    a = clip(mu + sigma * eps, -1, 1),   eps ~ N(0, 1), one draw per action,

with sigma = (sigma_steer, sigma_throttle) the policy's spread. Its card, the **noisy card**, is
the same exam (exam v1: the same tracks, starts, rules and scoring) driven by the noisy driver,
saved as ``noisy_exams/unit_<n>.json``. No selection rule reads it.

Which sigma: checkpoint u is the network update u produced, and metrics line u records the sigma
that drove update u, so checkpoint u drives with the ``std`` of line max(1, u)
(:func:`checkpoint_std`; checkpoint 0 takes line 1's, the starting sigma). Example: lines 1, 2
with ``std`` [0.5, 0.5], [0.49, 0.52]: checkpoint 0 and 1 drive with [0.5, 0.5], checkpoint 2
with [0.49, 0.52].

Which nudges: each track has its own generator, the child of the run's seed named
``s9-noise-<unit>-0-<track>`` (:func:`noise_rng` with repeat 0). These are Study S9's names: S9
drove five seeded repeats of every checkpoint it read, and repeat 0 is exactly this card, so every
stored S9 first repeat can be checked against a card (ADR-134, D3c). Each track's 10 starts are
one batch, as in the mean exam, and every step draws one (10, 2) block of eps in start order.

Example, one car and one step: mu = (0.30, 0.90), sigma = (0.05, 0.40), eps = (-1.2, 0.6) gives
steer 0.30 - 0.06 = 0.24 and throttle 0.90 + 0.24 = 1.14, clipped to 1.00.

A run trained with squashed noise (``policy.squash``, limitation L10.6, ADR-135) practised with
a = tanh(z + sigma * eps), z the network's output-layer weighted sum; its noisy driver draws the
same way (the same eps), so nothing is clipped, and its card's ``policy`` says ``"squash": true``
(only then, so every other card is as before). Example: z = (0.31, 1.47) (mu as above) with the
same sigma and eps gives tanh(0.25) = 0.245 and tanh(1.71) = 0.937.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from neurodrive.core.nn.network import Network
from neurodrive.core.rng import Rng, child_rng, make_rng
from neurodrive.env.policies import MLPPolicy
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, EXAM_V1, ExamResult, ExamSpec, run_exam
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy

NOISY_METHODS = ("reinforce", "actor_critic", "ppo")  # the methods whose metrics carry ``std``
NOISY_KIND = "noisy_checkpoint"
NOISE_REPEAT = 0  # the card is S9's first repeat


class NoisyDriver(MLPPolicy):
    """The policy as it trained: the network gives the mean action mu, each action gets sigma
    times a seeded draw from N(0, 1) on top and is clipped to [-1, 1]. This is not the Driving
    Exam's driver, which is mu alone (EXPERIMENT_PROTOCOL section 3).

    It is an :class:`MLPPolicy` of the same network, so every view of a network driver (traces,
    explanations, what-if) shows the mean network; only ``act`` adds the noise. The draw is
    :class:`GaussianPolicy`'s (sigma = exp(ln sigma), one (N, 2) block of eps per call), exactly
    as Study S9 drove it."""

    def __init__(self, network: Network, std: ArrayLike, rng: Rng, squash: bool = False) -> None:
        super().__init__(network)
        log_std = np.log(np.asarray(std, dtype=np.float64))
        self.policy = GaussianPolicy(network, log_std, rng=rng, squash=squash)

    def act(self, observations: np.ndarray) -> np.ndarray:
        actions = self.policy.act(observations)
        sample = self.policy.last_sample
        assert sample is not None
        self.last_trace = sample.trace  # the mean network's forward pass of this call
        return np.clip(actions, -1.0, 1.0)


def run_squashes(config: dict[str, Any]) -> bool:
    """Whether a run's stored config trained with squashed noise (``policy.squash``, L10.6)."""
    policy = config.get("policy")
    return bool(isinstance(policy, dict) and policy.get("squash", False))


def noise_stream(unit: int, repeat: int, track: str) -> str:
    """The name of one noisy drive's generator (Study S9's names)."""
    return f"s9-noise-{unit}-{repeat}-{track}"


def noise_rng(seed: int, unit: int, repeat: int, track: str) -> Rng:
    """The generator of one noisy drive: fixed by the run's seed, the unit, repeat and track."""
    return child_rng(make_rng(seed), noise_stream(unit, repeat, track))


def checkpoint_std(metrics: Sequence[dict[str, Any]], unit: int) -> list[float]:
    """The policy's spread [steer, throttle] that goes with checkpoint ``unit``: the sigma that
    drove update ``unit`` (checkpoint 0 is the network that also drove update 1)."""
    want = max(1, unit)
    line = next((m for m in metrics if m["unit"] == want), None)
    if line is None or "std" not in line:
        raise ValueError(f"no metrics line {want} with the policy's std for checkpoint {unit}")
    return [float(s) for s in line["std"]]


def noisy_policy_ref(
    run: str, unit: int, std: Sequence[float], squash: bool = False
) -> dict[str, Any]:
    """What a noisy card says it examined (``squash`` only when true, ADR-135)."""
    ref: dict[str, Any] = {
        "kind": NOISY_KIND,
        "run": run,
        "unit": unit,
        "std": [float(s) for s in std],
        "noise": noise_stream(unit, NOISE_REPEAT, "<track>"),
    }
    if squash:
        ref["squash"] = True
    return ref


def noisy_driver_for(
    network: Network,
    std: Sequence[float],
    seed: int,
    unit: int,
    track: str,
    squash: bool = False,
) -> NoisyDriver:
    """The noisy driver of checkpoint ``unit`` on ``track``, with that track's generator."""
    return NoisyDriver(network, std, noise_rng(seed, unit, NOISE_REPEAT, track), squash)


def run_noisy_exam(
    network: Network,
    std: Sequence[float],
    seed: int,
    unit: int,
    run: str,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    spec: ExamSpec = EXAM_V1,
    squash: bool = False,
) -> ExamResult:
    """The noisy card of checkpoint ``unit`` of run ``run`` (its config's ``seed``): the exam,
    every track's starts driven as one batch by the noisy driver with that track's generator
    (squashed when the run trained so, ``squash``)."""
    if not isinstance(network, Network):
        raise ValueError("a noisy card needs a layered network (an RL checkpoint)")
    if len(std) != network.spec.n_outputs or min(std) <= 0:
        raise ValueError(f"std must be {network.spec.n_outputs} positive numbers, got {std}")
    return run_exam(
        lambda world: noisy_driver_for(network, std, seed, unit, world.track.name, squash),
        noisy_policy_ref(run, unit, std, squash),
        tracks_dir,
        spec,
    )
