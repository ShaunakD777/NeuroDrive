"""Rollouts: let a stochastic policy drive N cars and keep everything it saw and did (task 10.5).

A **rollout** is the experience of one batch of episodes, one episode per car: for every step a
car was running, its observation s_t, the action a_t the policy drew (before the world clipped
it), log pi(a_t | s_t), the reward r_t and the two ending flags of ``env/feedback.py``
(terminated: nothing more could be earned; truncated: the time limit stopped it). Policy-gradient
learners (REINFORCE here, actor-critic in 10.6, PPO in 10.7) all start from one.

Three worlds speak the same small interface (:class:`RLEnv`): :class:`CorridorEnv`, the toy
corridor of 10.4; :class:`TrackEnv`, a batched ``World`` on a training track whose rewards and
flags come from ``env/feedback.step_with_feedback`` (reward v1, ADR-083); and
:class:`MultiTrackEnv`, one ``TrackEnv`` per training road with car i on road i mod K
(limitation L5.1a, ADR-106).

:func:`collect`, step by step:

1. reset the N cars (``start_rng`` draws their starts), all running;
2. until no car runs: draw actions for **all N** cars from ``action_rng`` (always N x A numbers,
   so the random stream does not depend on who has crashed); step the world with them; keep a row
   for every car that was running before the step;
3. put the rows car by car (each car's steps in time order), so the rows of one episode are
   contiguous and its last row carries its ending flag; ``learn/rl/returns.returns_to_go`` can
   then run over all rows at once without one episode's return leaking into the next;
4. keep each car's **final observation**, the state after its last step (task 10.6): a critic
   completes the return of an episode the clock cut with its guess V(s_end) (ADR-083).

The rows are the budget: every row is one environment step (a car-step driven while running,
the ledger of ARCHITECTURE §6.12).
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.rng import Rng
from neurodrive.env.car import ACTION_SIZE
from neurodrive.env.disturb import N_RAYS, Conditions, DisturbRanges, draw_conditions, noisy_rays
from neurodrive.env.feedback import REWARD_V1, RewardParams, StepFeedback, step_with_feedback
from neurodrive.env.sensors import OBSERVATION_SIZE, build_observation, edge_grid
from neurodrive.env.track import Track
from neurodrive.env.world import World, WorldConfig
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy
from neurodrive.learn.rl.toy_env import CORRIDOR_V1, Corridor, CorridorParams

Array = NDArray[np.float64]

TRACK_START_LATERAL = 1.0  # metres: random starts moved sideways by up to this (ADR-044's recipe)
TRACK_START_HEADING = 0.1  # radians: and turned by up to this


class RLEnv(Protocol):
    """N worlds stepped together, as a policy-gradient learner sees them.

    ``n`` cars, ``n_observations`` numbers in, ``n_actions`` out. ``reset`` starts a new episode
    in every car and returns the observations (N, n_observations); ``step`` takes actions
    (N, n_actions) and returns the step's feedback; ``rng`` serves any randomness of the step.
    """

    n: int
    n_observations: int
    n_actions: int

    @property
    def running(self) -> NDArray[np.bool_]: ...

    @property
    def done(self) -> bool: ...

    @property
    def status(self) -> NDArray[np.int8]: ...

    def reset(self, rng: Rng | None = None) -> Array: ...

    def observe(self) -> Array: ...

    def step(self, actions: ArrayLike, rng: Rng | None = None) -> StepFeedback: ...


class CorridorEnv:
    """The toy corridor (10.4) as an :class:`RLEnv`: 1 observation (x / W), 1 action.

    ``starts`` (fractions of W, N numbers) fixes every episode's starts; without it every reset
    draws N starts from the generator. ``step``'s generator serves the random push (only used
    when ``params.push_std`` > 0).
    """

    n_observations = 1
    n_actions = 1

    def __init__(
        self, n: int, params: CorridorParams = CORRIDOR_V1, starts: ArrayLike | None = None
    ) -> None:
        self.corridor = Corridor(n, params)
        self.n = self.corridor.n
        self.params = params
        self.starts = None if starts is None else np.asarray(starts, dtype=np.float64)

    @property
    def running(self) -> NDArray[np.bool_]:
        """True for every corridor still running."""
        return self.corridor.running

    @property
    def done(self) -> bool:
        """True when every corridor has ended."""
        return self.corridor.done

    @property
    def status(self) -> NDArray[np.int8]:
        """The world's ``Status`` value of every corridor."""
        return self.corridor.status

    def reset(self, rng: Rng | None = None) -> Array:
        """New episodes: the fixed starts, or N starts drawn from ``rng``."""
        if self.starts is not None:
            return self.corridor.reset(starts=self.starts)
        return self.corridor.reset(rng=rng)

    def observe(self) -> Array:
        """x / W of every corridor, (N, 1)."""
        return self.corridor.observe()

    def step(self, actions: ArrayLike, rng: Rng | None = None) -> StepFeedback:
        """Step every corridor (10.4's ``Corridor.step``)."""
        return self.corridor.step(actions, rng)


class TrackEnv:
    """N cars on a training track as an :class:`RLEnv`: observation v1 (7), action v1 (2).

    One ``World`` with the per-track rules for ``target_laps`` (ADR-022). Every reset places the
    N cars at random starts drawn from the generator, DAgger's recipe (ADR-044): arc length
    uniform on the lap, sideways uniform on +-``lateral_m``, heading offset uniform on
    +-``heading_rad``, at rest. ``starts`` = (arc lengths, sideways offsets) fixes them instead
    (for example the Driving Exam's). Each step clips the actions to [-1, 1] (as every driver of
    the world does) and returns ``step_with_feedback``'s rewards and flags. Held-out tracks are
    refused (EXPERIMENT_PROTOCOL rule 7).

    Practice under change (limitation L12.2, ADR-147; :meth:`set_disturbance`, off until called):
    every reset then draws each car its own condition (grip, drag and brakes factors and a sensor
    error sigma, ``disturb.draw_conditions``), and every observation after a reset or a step gets
    N x 5 fresh errors on its ray readings (``disturb.noisy_rays``), the world keeping the exact
    ones. A car that has stopped keeps the observation it was last shown.
    """

    n_observations = OBSERVATION_SIZE
    n_actions = ACTION_SIZE

    def __init__(
        self,
        track: Track,
        n: int,
        target_laps: int = 2,
        lateral_m: float = TRACK_START_LATERAL,
        heading_rad: float = TRACK_START_HEADING,
        reward: RewardParams = REWARD_V1,
        starts: tuple[ArrayLike, ArrayLike] | None = None,
    ) -> None:
        if track.split != "train":
            kind = "a validation road" if track.split == "validation" else "a held-out track"
            raise ValueError(
                f"{track.name!r} is {kind}; reinforcement learning may only drive "
                "training tracks (EXPERIMENT_PROTOCOL rule 7)"
            )
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
            raise ValueError(f"n must be a whole number >= 1, got {n!r}")
        if lateral_m < 0.0 or heading_rad < 0.0:
            raise ValueError("start ranges must not be negative")
        self.track, self.n = track, int(n)
        self.lateral_m, self.heading_rad, self.reward = lateral_m, heading_rad, reward
        self.world = World(track, WorldConfig.for_track(track, target_laps))
        self.segments = edge_grid(track)
        self.starts = None
        if starts is not None:
            s0, lateral = (np.asarray(a, dtype=np.float64) for a in starts)
            if s0.shape != (self.n,) or lateral.shape != (self.n,):
                raise ValueError(f"starts need {self.n} arc lengths and {self.n} offsets")
            self.starts = (s0, lateral)
        self._obs = np.zeros((self.n, OBSERVATION_SIZE))
        self._stepped = np.ones(self.n, dtype=bool)  # cars that moved in the last step
        self._ready = False
        self._disturb: tuple[DisturbRanges, Rng] | None = None  # practice under change (L12.2)
        self.conditions: Conditions | None = None  # this episode's, one per car
        self._fresh = False  # a reset or step since the last observation (L12.2)

    def set_disturbance(self, ranges: DisturbRanges, rng: Rng) -> None:
        """From the next reset on, draw every car's condition and its sensor errors from ``rng``
        within ``ranges`` (limitation L12.2, ADR-147)."""
        self._disturb = (ranges, rng)

    @property
    def running(self) -> NDArray[np.bool_]:
        """True for every car still driving."""
        return self.world.running

    @property
    def done(self) -> bool:
        """True when every car has stopped (crashed, finished, stalled or timed out)."""
        return bool(self._ready and self.world.done)

    @property
    def status(self) -> NDArray[np.int8]:
        """The world's ``Status`` of every car."""
        return self.world.status

    def reset(self, rng: Rng | None = None) -> Array:
        """New episodes from fixed or random starts (random ones need ``rng``)."""
        factors = None  # every car the normal one, unless practising under change (L12.2)
        if self._disturb is not None:
            ranges, disturb_rng = self._disturb
            self.conditions = draw_conditions(disturb_rng, self.n, ranges)
            factors = self.conditions.factors
        if self.starts is not None:
            self.world.reset(s0=self.starts[0], lateral=self.starts[1], factors=factors)
        else:
            if rng is None:
                raise ValueError("random track starts need a generator")
            self.world.reset(
                n=self.n,
                rng=rng,
                random_s0=True,
                lateral_jitter=self.lateral_m,
                heading_jitter=self.heading_rad,
                factors=factors,
            )
        self._obs = np.zeros((self.n, OBSERVATION_SIZE))
        self._stepped = np.ones(self.n, dtype=bool)
        self._ready = True
        self._fresh = True
        return self.observe()

    def set_crash_penalty(self, penalty: float) -> None:
        """Use the crash fine C = ``penalty`` from the next step on (a growing fine, L10.2)."""
        self.reward = replace(self.reward, crash_penalty=float(penalty))

    def observe(self) -> Array:
        """The 7 observations of every car, (N, 7).

        Built for every car that moved in the last step, the ones that stopped in it included, so
        a car that has stopped keeps the observation of the moment it stopped (its final
        observation, task 10.6).
        """
        run = self._stepped
        cars = self.world.cars
        if self._disturb is not None:  # shown with sensor errors, once per reset or step (L12.2)
            if not self._fresh:
                return self._obs.copy()
            self._fresh = False
            z = self._disturb[1].standard_normal((self.n, N_RAYS))
        if run.any():
            built = build_observation(
                self.segments,
                cars.x[run],
                cars.y[run],
                cars.psi[run],
                cars.v[run],
                self.world.road_heading[run],
                self.world.params.v_max,
            )
            if self._disturb is not None and self.conditions is not None:
                built = noisy_rays(built, self.conditions.sigma_m[run], z[run])
            self._obs[run] = built
        return self._obs.copy()

    def step(self, actions: ArrayLike, rng: Rng | None = None) -> StepFeedback:
        """Clip the actions to [-1, 1], step the world, return reward v1 and the flags."""
        if not self._ready:
            raise RuntimeError("call reset before step")
        a = np.asarray(actions, dtype=np.float64)
        if a.shape != (self.n, ACTION_SIZE):
            raise ValueError(f"actions must have shape ({self.n}, {ACTION_SIZE}), got {a.shape}")
        a = np.clip(a, -1.0, 1.0)
        self._stepped = self.world.running.copy()
        self._fresh = True
        return step_with_feedback(self.world, a[:, 0], a[:, 1], self.reward)


class MultiTrackEnv:
    """N cars spread over K training roads as an :class:`RLEnv` (limitation L5.1a, ADR-106).

    Car i drives road i mod K: with N = 20 and K = 10, cars 0 and 10 drive road 0, cars 1 and 11
    road 1, and so on. Each road is a :class:`TrackEnv` of its own cars (so each refuses a road
    that is not a training road), with the same start ranges, laps and reward. Every reset draws
    the roads' random starts from the one generator, road after road. Each step hands every road
    still running the actions of its cars; a road whose cars have all stopped is not stepped, and
    its cars get reward 0 and no ending flag, as a stopped car does in one world. The learners see
    N cars, exactly as with one road.
    """

    n_observations = OBSERVATION_SIZE
    n_actions = ACTION_SIZE

    def __init__(
        self,
        tracks: Sequence[Track],
        n: int,
        target_laps: int = 2,
        lateral_m: float = TRACK_START_LATERAL,
        heading_rad: float = TRACK_START_HEADING,
        reward: RewardParams = REWARD_V1,
    ) -> None:
        roads = tuple(tracks)
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
            raise ValueError(f"n must be a whole number >= 1, got {n!r}")
        if not 1 <= len(roads) <= n:
            raise ValueError(f"{len(roads)} roads but {n} cars: every road needs at least one car")
        self.n, self.tracks, self.track = int(n), roads, roads[0]
        self.cars_of = [np.arange(r, self.n, len(roads)) for r in range(len(roads))]
        self.envs = [
            TrackEnv(road, len(cars), target_laps, lateral_m, heading_rad, reward)
            for road, cars in zip(roads, self.cars_of, strict=True)
        ]

    @property
    def reward(self) -> RewardParams:
        """The step reward every road uses (the same on every road)."""
        return self.envs[0].reward

    def set_crash_penalty(self, penalty: float) -> None:
        """Use the crash fine C = ``penalty`` on every road from the next step on (L10.2)."""
        for env in self.envs:
            env.set_crash_penalty(penalty)

    def set_disturbance(self, ranges: DisturbRanges, rng: Rng) -> None:
        """Practice under change on every road (limitation L12.2): one generator for all, drawn
        from road after road (each road's cars' conditions at a reset, their errors at a step)."""
        for env in self.envs:
            env.set_disturbance(ranges, rng)

    def _gather(self, parts: Sequence[np.ndarray], fill: np.ndarray) -> np.ndarray:
        """Put each road's per-car values into ``fill`` at its cars' places."""
        for cars, values in zip(self.cars_of, parts, strict=True):
            fill[cars] = values
        return fill

    @property
    def running(self) -> NDArray[np.bool_]:
        """True for every car still driving, on any road."""
        return self._gather([env.running for env in self.envs], np.zeros(self.n, dtype=bool))

    @property
    def done(self) -> bool:
        """True when every car on every road has stopped."""
        return all(env.done for env in self.envs)

    @property
    def status(self) -> NDArray[np.int8]:
        """The world's ``Status`` of every car."""
        return self._gather([env.status for env in self.envs], np.zeros(self.n, dtype=np.int8))

    def reset(self, rng: Rng | None = None) -> Array:
        """New episodes on every road, random starts drawn from ``rng`` road after road."""
        if rng is None:
            raise ValueError("random track starts need a generator")
        for env in self.envs:
            env.reset(rng)
        return self.observe()

    def observe(self) -> Array:
        """The 7 observations of every car, (N, 7) (see :meth:`TrackEnv.observe`)."""
        return self._gather(
            [env.observe() for env in self.envs], np.zeros((self.n, OBSERVATION_SIZE))
        )

    def step(self, actions: ArrayLike, rng: Rng | None = None) -> StepFeedback:
        """Step every road that still runs with its cars' actions; reward v1 and the flags."""
        a = np.asarray(actions, dtype=np.float64)
        if a.shape != (self.n, ACTION_SIZE):
            raise ValueError(f"actions must have shape ({self.n}, {ACTION_SIZE}), got {a.shape}")
        reward = np.zeros(self.n)
        terminated = np.zeros(self.n, dtype=bool)
        truncated = np.zeros(self.n, dtype=bool)
        for env, cars in zip(self.envs, self.cars_of, strict=True):
            if env.done:
                continue
            feedback = env.step(a[cars])
            reward[cars] = feedback.reward
            terminated[cars] = feedback.terminated
            truncated[cars] = feedback.truncated
        return StepFeedback(reward=reward, terminated=terminated, truncated=truncated)


@dataclass(frozen=True)
class Rollout:
    """One batch of episodes, one per car, rows car by car and in time order within a car.

    Per row (R rows): ``observations`` (R, D), ``actions`` (R, A) as drawn (for a squashed
    policy the draws u before the tanh, L10.6; the world drove tanh(u)), ``log_probs`` (R,)
    log pi(a | s) under the policy that drove, ``rewards``, ``terminated``, ``truncated`` (R,),
    ``episode`` (R,) the car. Per episode (M = N): ``returns`` (the undiscounted sum of its
    rewards), ``lengths`` (its rows), ``status`` (how it ended, the world's ``Status``) and
    ``final_observations`` (M, D), the observation after its last step (task 10.6).
    """

    observations: Array
    actions: Array
    log_probs: Array
    rewards: Array
    terminated: NDArray[np.bool_]
    truncated: NDArray[np.bool_]
    episode: NDArray[np.int64]
    returns: Array
    lengths: NDArray[np.int64]
    status: NDArray[np.int8]
    final_observations: Array

    @property
    def n_rows(self) -> int:
        """R, the rows: the environment steps this rollout cost."""
        return len(self.rewards)

    @property
    def n_episodes(self) -> int:
        """M, the episodes (one per car)."""
        return len(self.returns)

    @property
    def first_rows(self) -> NDArray[np.int64]:
        """The row where each episode starts."""
        return np.concatenate([[0], np.cumsum(self.lengths)[:-1]]).astype(np.int64)


def collect(
    policy: GaussianPolicy,
    env: RLEnv,
    action_rng: Rng,
    start_rng: Rng | None = None,
    step_rng: Rng | None = None,
) -> Rollout:
    """Drive one episode in each of ``env``'s N cars with ``policy`` and keep every running step.

    ``action_rng`` draws the actions (N x A numbers every step), ``start_rng`` the starts (when the
    world draws them), ``step_rng`` any randomness of the world's step (the corridor's push). See
    the module docstring for the steps.
    """
    if (policy.spec.n_inputs, policy.n_actions) != (env.n_observations, env.n_actions):
        raise ValueError(
            f"the policy maps {policy.spec.n_inputs} -> {policy.n_actions} but the world needs "
            f"{env.n_observations} -> {env.n_actions}"
        )
    obs = env.reset(start_rng)
    keep: dict[str, list[np.ndarray]] = {
        k: [] for k in ("obs", "act", "logp", "rew", "term", "trunc", "car")
    }
    cars = np.arange(env.n)
    while not env.done:
        run = env.running.copy()
        sample = policy.sample(obs, action_rng)
        feedback = env.step(sample.actions, step_rng)
        keep["obs"].append(obs[run])
        keep["act"].append(sample.draws[run])  # what log pi belongs to (u when squashed, L10.6)
        keep["logp"].append(sample.log_probs[run])
        keep["rew"].append(feedback.reward[run])
        keep["term"].append(feedback.terminated[run])
        keep["trunc"].append(feedback.truncated[run])
        keep["car"].append(cars[run])
        obs = env.observe()
    car = np.concatenate(keep["car"]).astype(np.int64)
    order = np.argsort(car, kind="stable")  # rows were kept step by step: regroup by car
    rewards = np.concatenate(keep["rew"])[order]
    episode = car[order]
    lengths = np.bincount(episode, minlength=env.n).astype(np.int64)
    return Rollout(
        observations=np.concatenate(keep["obs"])[order],
        actions=np.concatenate(keep["act"])[order],
        log_probs=np.concatenate(keep["logp"])[order],
        rewards=rewards,
        terminated=np.concatenate(keep["term"])[order],
        truncated=np.concatenate(keep["trunc"])[order],
        episode=episode,
        returns=np.bincount(episode, weights=rewards, minlength=env.n),
        lengths=lengths,
        status=env.status.copy(),
        final_observations=obs,  # observe() after the last step: every car's final state
    )
