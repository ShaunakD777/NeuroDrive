"""The toy corridor: a one-dimensional "stay in the centre" task for reinforcement learning (10.4).

A small **Markov decision process** whose four parts each fit on one line, so a learner can be
checked here, where the best answer is known, before it drives the track. N corridors run at once
(a single one is N = 1). Symbols, for one corridor:

* ``x_t``: the car's sideways position in metres; 0 is the centre, the walls are at +-W;
* ``W``: the half-width, ``half_width`` = 1 m;
* state / observation ``s_t = x_t / W``, in [-1, 1] (one number: the policy has one input);
* action ``a_t``: a sideways speed command, clipped to [-1, 1] (as the world clips, §6.5);
* ``v``: the top sideways speed, ``max_speed`` = 1 m/s; ``dt``: the step, 0.1 s, so one step
  moves at most v * dt = 0.1 m;
* ``d``: a steady drift (crosswind), ``drift`` m/s, default 0; ``sigma_p``: a random push per
  step, ``push_std`` metres, default 0, drawn from a generator passed in;
* ``C``: the crash penalty, 5 (the track's value); ``T``: the time limit, ``max_steps`` = 100.

Transition::

    x_{t+1} = x_t + dt * (v * clip(a_t) + d) + sigma_p * eps_t

Ending: |x_{t+1}| >= W is a crash (**terminated**: nothing more can be earned); otherwise step T
is a timeout (**truncated**: the car could have gone on). Each flag is raised once, in the step
the corridor ends, never both; an ended corridor stays put, earns 0 and raises nothing more.

Reward::

    r_t = 1 - min(1, (x_{t+1} / W)**2) - C * crashed_t

1 at the centre, 0.75 halfway to a wall, 0 at the wall, -5 in the crash step; at most T = 100 per
episode. (Not "-x**2": that would make crashing early cheaper than staying near a wall.)

The optimal action lands as close to the centre as one step allows,
a* = clip(-(x / dt + d) / v, -1, 1): full speed towards the middle, then hold.

Worked example (W = 1, v = 1, dt = 0.1, d = 0): from 0.5 with a = -1, x' = 0.4, r = 0.84; from
0.95 with a = +1, x' = 1.05, crashed, r = -5; doing nothing from 0.5 for 100 steps earns 75; the
optimal driver from 0.5 earns 0.84 + 0.91 + 0.96 + 0.99 + 1 + 95 = 99.70. On the nine
``EVAL_STARTS`` it averages 99.53, doing nothing 73.33.

The feedback is ``env/feedback.StepFeedback`` and the statuses are the world's ``Status`` values,
so a learner treats corridor and track alike. Randomness only from generators passed in.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.rng import Rng
from neurodrive.env.feedback import StepFeedback
from neurodrive.env.policies import Policy
from neurodrive.env.world import Status

Array = NDArray[np.float64]

EVAL_STARTS: tuple[float, ...] = (-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8)
"""The mini-exam's starts, as fractions of the half-width W."""


@dataclass(frozen=True)
class CorridorParams:
    """The corridor's settings (symbols as in the module docstring).

    ``half_width`` W, ``dt``, ``max_speed`` v and ``max_steps`` T must be positive;
    ``start_range`` (random starts are drawn from [-start_range * W, start_range * W]) must be in
    [0, 1); ``drift`` d may have either sign; ``push_std`` and ``crash_penalty`` C must not be
    negative.
    """

    half_width: float = 1.0
    dt: float = 0.1
    max_speed: float = 1.0
    drift: float = 0.0
    push_std: float = 0.0
    max_steps: int = 100
    start_range: float = 0.8
    crash_penalty: float = 5.0

    def __post_init__(self) -> None:
        for name in ("half_width", "dt", "max_speed"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive")
        if not np.isfinite(self.drift):
            raise ValueError("drift must be finite")
        if not self.push_std >= 0.0:
            raise ValueError("push_std must not be negative")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int | np.integer):
            raise ValueError("max_steps must be a whole number")
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if not 0.0 <= self.start_range < 1.0:
            raise ValueError("start_range must be in [0, 1)")
        if not self.crash_penalty >= 0.0:
            raise ValueError("crash_penalty must not be negative")


CORRIDOR_V1 = CorridorParams()


class Corridor:
    """N corridors stepped together. Call :meth:`reset` before the first :meth:`step`.

    ``x`` (N,) positions in metres, ``steps`` (N,) steps taken this episode, ``status`` (N,) the
    world's ``Status`` values (RUNNING, CRASHED or TIMEOUT).
    """

    def __init__(self, n: int, params: CorridorParams = CORRIDOR_V1) -> None:
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
            raise ValueError(f"n must be a whole number >= 1, got {n!r}")
        self.n = int(n)
        self.params = params
        self.x: Array = np.zeros(self.n)
        self.steps: NDArray[np.int64] = np.zeros(self.n, dtype=np.int64)
        self.status: NDArray[np.int8] = np.full(self.n, Status.RUNNING, dtype=np.int8)
        self._ready = False

    @property
    def running(self) -> NDArray[np.bool_]:
        """True for every corridor whose episode has not ended."""
        return self.status == Status.RUNNING

    @property
    def done(self) -> bool:
        """True when every corridor's episode has ended."""
        return bool(self._ready and not self.running.any())

    def reset(self, rng: Rng | None = None, starts: ArrayLike | None = None) -> Array:
        """Start a new episode in every corridor and return the observations, shape (N, 1).

        ``starts``: N positions as fractions of W (each inside (-1, 1)); without them N positions
        are drawn uniformly from [-start_range, start_range] with ``rng``, one draw per corridor.
        """
        p = self.params
        if starts is None:
            if rng is None:
                raise ValueError("reset needs starts or a generator to draw them")
            frac = rng.uniform(-p.start_range, p.start_range, size=self.n)
        else:
            frac = np.asarray(starts, dtype=np.float64)
            if frac.shape != (self.n,):
                raise ValueError(f"starts must hold {self.n} numbers, got shape {frac.shape}")
            if not np.all(np.abs(frac) < 1.0):
                raise ValueError("starts must lie strictly between the walls (-1, 1)")
        self.x = frac * p.half_width
        self.steps = np.zeros(self.n, dtype=np.int64)
        self.status = np.full(self.n, Status.RUNNING, dtype=np.int8)
        self._ready = True
        return self.observe()

    def observe(self) -> Array:
        """The observation s = x / W of every corridor, shape (N, 1)."""
        return (self.x / self.params.half_width)[:, None]

    def step(self, actions: ArrayLike, rng: Rng | None = None) -> StepFeedback:
        """Move every running corridor by its action and return the step's feedback.

        ``actions``: shape (N, 1) or (N,), clipped to [-1, 1]. ``rng`` is needed only when
        ``push_std`` > 0; it then draws N numbers every step, whoever is still running.

        1. remember which corridors were running;
        2. x += dt * (v * clip(a) + d) + sigma_p * eps, for running corridors only, steps += 1;
        3. a running corridor with |x| >= W has crashed; one still running at step T timed out;
        4. reward = 1 - min(1, (x / W)**2) - C * crashed for the corridors that were running,
           0 for the rest; terminated = crashed now, truncated = timed out now.
        """
        if not self._ready:
            raise RuntimeError("call reset before step")
        p = self.params
        a = np.asarray(actions, dtype=np.float64)
        if a.shape == (self.n, 1):
            a = a[:, 0]
        if a.shape != (self.n,):
            raise ValueError(f"actions must have shape ({self.n}, 1) or ({self.n},), got {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError("actions must be finite")
        push = np.zeros(self.n)
        if p.push_std > 0.0:
            if rng is None:
                raise ValueError("push_std > 0 needs a generator")
            push = p.push_std * rng.standard_normal(self.n)

        was_running = self.running
        move = p.dt * (p.max_speed * np.clip(a, -1.0, 1.0) + p.drift) + push
        self.x = np.where(was_running, self.x + move, self.x)
        self.steps = self.steps + was_running

        crashed = was_running & (np.abs(self.x) >= p.half_width)
        timed_out = was_running & ~crashed & (self.steps >= p.max_steps)
        self.status = np.where(crashed, Status.CRASHED, self.status).astype(np.int8)
        self.status = np.where(timed_out, Status.TIMEOUT, self.status).astype(np.int8)

        centred = 1.0 - np.minimum(1.0, (self.x / p.half_width) ** 2)
        reward = np.where(was_running, centred - p.crash_penalty * crashed, 0.0)
        return StepFeedback(reward=reward, terminated=crashed, truncated=timed_out)


class CentringPolicy:
    """The optimal corridor driver: land as close to the centre as one step allows.

    a* = clip(-(x / dt + d) / v, -1, 1) with x = s * W: full speed towards the middle, then the
    exact speed that cancels the drift and holds the centre. Optimal without random pushes.
    """

    def __init__(self, params: CorridorParams = CORRIDOR_V1) -> None:
        self.params = params

    def act(self, observations: ArrayLike) -> Array:
        """The action for every observation, shape (N, 1) -> (N, 1)."""
        obs = np.asarray(observations, dtype=np.float64)
        if obs.ndim != 2 or obs.shape[1] != 1:
            raise ValueError(f"observations must have shape (N, 1), got {obs.shape}")
        p = self.params
        x = obs * p.half_width
        return np.clip(-(x / p.dt + p.drift) / p.max_speed, -1.0, 1.0)


@dataclass(frozen=True)
class CorridorResult:
    """What :func:`evaluate` found: per corridor the undiscounted return (sum of rewards), the
    episode length in steps and the final status (CRASHED or TIMEOUT)."""

    returns: Array
    lengths: NDArray[np.int64]
    status: NDArray[np.int8]

    @property
    def mean_return(self) -> float:
        """The mean of ``returns``: the mini-exam's score."""
        return float(np.mean(self.returns))


def evaluate(
    policy: Policy,
    params: CorridorParams = CORRIDOR_V1,
    starts: ArrayLike = EVAL_STARTS,
    rng: Rng | None = None,
) -> CorridorResult:
    """Drive one episode from each start (fractions of W) and add up the rewards.

    1. reset one corridor per start;
    2. until none is running: actions = policy.act(observations of every corridor), step, add
       each corridor's reward to its total (ended corridors earn 0);
    3. return the totals, the lengths and the statuses.

    ``rng`` is passed to every step (needed only with ``push_std`` > 0). A deterministic policy
    without push gives the same result every time.
    """
    s = np.asarray(starts, dtype=np.float64)
    corridor = Corridor(len(s), params)
    obs = corridor.reset(starts=s)
    total = np.zeros(corridor.n)
    while not corridor.done:
        feedback = corridor.step(policy.act(obs), rng)
        total += feedback.reward
        obs = corridor.observe()
    return CorridorResult(
        returns=total, lengths=corridor.steps.copy(), status=corridor.status.copy()
    )
