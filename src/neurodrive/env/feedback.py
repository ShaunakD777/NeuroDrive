"""The step-reward tap: a reward for every car after every step, and how its episode ended (§6.7).

The environment offers three kinds of feedback ("taps"): the teacher label (``experts.py``), the
episode summary (``experiment/metrics.py``) and, here, the **step reward** that reinforcement
learning learns from.

**Reward v1** (confirmed in task 10.1, ADR-083). For car i in step t:

    r_t = k * ds_t - C * crashed_t

* ``ds_t``: metres of forward progress the car made in this step (the world's ``last_ds``;
  negative when it drives backwards, 0 for a car that is no longer running);
* ``k``: reward per metre, ``progress_scale`` = 0.1;
* ``C``: the crash penalty, ``crash_penalty`` = 5, given once, in the step the car crashes;
* ``crashed_t``: 1 if the car crashed in this step, else 0.

Example: at 20 m/s with a step of 1/30 s a car moves 0.667 m, r = 0.1 * 0.667 = 0.0667; in the
step it crashes it moves 0.5 m, r = 0.1 * 0.5 - 5 = -4.95. Over a whole drive the rewards add up
to k * P - C * (crashed), with P the drive's total progress.

**The centring penalty** (task 10.9, ADR-087, Study S9's reward ablation). An optional third term,
off by default, so reward v1 is unchanged:

    r_t = k * ds_t - C * crashed_t - b * |e_t|

* ``e_t``: the car's sideways distance from the centreline after the step, metres (the world's
  ``lateral_offset``; left and right cost the same);
* ``b``: ``centre_penalty``, the price per metre off-centre per step (default 0). Only a car that
  was running pays it.

Example: k = 0.1 with ds = 5 m gives 0.5 a step; with b = 0.1 at e = 0, 2 and -1 m the rewards are
0.5, 0.3 and 0.4, and with gamma = 0.9 the return is 0.5 + 0.27 + 0.324 = 1.094 (1.355 without b).

**The finishing bonus** (limitation L10.4, ADR-137). An optional fourth term, off by default:

    r_t = k * ds_t - C * crashed_t - b * |e_t| + beta * k * n * L * (1 - t / T) * finished_t

* ``finished_t``: 1 if the car finished its target laps in this step, else 0;
* ``n``: the target laps, ``L``: the track's centreline length, m, so k * n * L is the progress
  reward of the whole drive;
* ``t``: the world's clock after the step, s; ``T``: the world's time limit, s;
* ``beta``: ``finish_bonus``, how large the bonus is against the drive's progress reward
  (default 0).

Example on ``train_loop_01`` (n = 2, 2L = 1,462 m, T = 92 s) with beta = 1: B = 0.1 * 1,462 =
146.2; finishing at 60 s gives 146.2 * (1 - 60 / 92) = 50.9, at 58 s 54.0. Two seconds sooner
earn 3.2 more.

**The finish-only reward** (limitation L11.3, ADR-142). Off by default. With ``finish_only`` the
first three terms are dropped and only the finishing bonus is paid:

    r_t = beta * k * n * L * (1 - t / T) * finished_t

so every step of a drive pays 0 except the step a car finishes, the reward a racer really has: the
lap time. k is then only the bonus's unit (k * n * L = 146.2 on ``train_loop_01``); C and b must be
0 and beta above 0. Example with beta = 1: a car finishing at 60 s earns 50.9 in that step and 0 in
every other; a car that crashes earns 0 in every step, as does one that times out.

**How the episode ended.** Reinforcement learning has to know whether more reward was still
possible when a car stopped:

* **terminated**: the drive really ended and nothing more can be earned: the car *crashed*,
  *finished* its target laps, or *stalled* (the world ends a car that is not moving);
* **truncated**: the time limit cut off a car that could have kept earning (*timeout*). The car
  sees no clock, so the cut-off is ours, not the road's; a critic may bootstrap from it.

Each flag is raised once per car, in the step its status changes, and never both. The module uses
no randomness and changes nothing in the world.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.env.world import Status, World

Array = NDArray[np.float64]

TERMINAL_STATUSES = (Status.CRASHED, Status.FINISHED, Status.STALLED)
TRUNCATING_STATUSES = (Status.TIMEOUT,)


@dataclass(frozen=True)
class RewardParams:
    """The settings of the step reward r = k * ds - C * crashed - b * |e| (+ the finishing bonus).

    ``progress_scale`` is k, the reward per metre of forward progress (must be > 0);
    ``crash_penalty`` is C, subtracted once in the step a car crashes (must be >= 0);
    ``centre_penalty`` is b, subtracted every step per metre from the centreline (must be >= 0;
    0, the default, is reward v1); ``finish_bonus`` is beta, the finishing bonus beta * k * n * L
    * (1 - t / T) in the step a car finishes (must be >= 0; 0, the default, is reward v1).
    ``finish_only`` (limitation L11.3, ADR-142): pay only the finishing bonus, no progress reward;
    then C and b must be 0 and beta above 0 (default False, reward v1).
    """

    progress_scale: float = 0.1
    crash_penalty: float = 5.0
    centre_penalty: float = 0.0
    finish_bonus: float = 0.0
    finish_only: bool = False

    def __post_init__(self) -> None:
        if not self.progress_scale > 0.0:
            raise ValueError("progress_scale must be positive")
        if not self.crash_penalty >= 0.0:
            raise ValueError("crash_penalty must not be negative")
        if not self.centre_penalty >= 0.0:
            raise ValueError("centre_penalty must not be negative")
        if not self.finish_bonus >= 0.0:
            raise ValueError("finish_bonus must not be negative")
        if self.finish_only:
            if not self.finish_bonus > 0.0:
                raise ValueError("finish_only needs a finish_bonus above 0")
            if self.crash_penalty != 0.0 or self.centre_penalty != 0.0:
                raise ValueError("finish_only needs crash_penalty and centre_penalty 0")


REWARD_V1 = RewardParams()


@dataclass(frozen=True)
class StepFeedback:
    """What one step gave each of the N cars.

    ``reward``: r for each car (0 for a car that was not running); ``terminated``: True for a car
    whose drive really ended in this step (crashed, finished or stalled); ``truncated``: True for
    a car the time limit stopped in this step.
    """

    reward: Array
    terminated: NDArray[np.bool_]
    truncated: NDArray[np.bool_]


def step_feedback(
    world: World, was_running: ArrayLike, params: RewardParams = REWARD_V1
) -> StepFeedback:
    """The feedback of the step the world has just taken.

    ``was_running`` is ``world.running`` copied *before* that step. Then:

    1. a car *ended now* if it was running before the step and is not running after it;
    2. reward = k * ds for every car (ds is 0 for cars that were not running), minus C for each
       car that ended now with status crashed, minus b * |e| for each car that was running, plus
       the finishing bonus for each car that ended now with status finished; with
       ``finish_only`` only that bonus, every other step 0;
    3. terminated = ended now with status crashed, finished or stalled; truncated = ended now with
       status timeout.
    """
    before = np.asarray(was_running, dtype=bool)
    if before.shape != (world.n,):
        raise ValueError(f"was_running must hold one value per car ({world.n})")
    ended = before & ~world.running
    status = world.status
    crashed = ended & (status == Status.CRASHED)
    if params.finish_only:  # the lap time alone (ADR-142): no progress, no fines
        reward = np.zeros(world.n)
    else:
        reward = np.where(before, params.progress_scale * world.last_ds, 0.0)
        reward = reward - params.crash_penalty * crashed
    if params.centre_penalty > 0.0:
        off_centre = np.where(before, np.abs(world.lateral_offset), 0.0)
        reward = reward - params.centre_penalty * off_centre
    if params.finish_bonus > 0.0:
        finished = ended & (status == Status.FINISHED)
        whole = params.progress_scale * world.config.target_laps * world.track.length
        share_left = 1.0 - world.time / world.config.time_limit
        reward = reward + params.finish_bonus * whole * share_left * finished
    return StepFeedback(
        reward=reward,
        terminated=ended & np.isin(status, TERMINAL_STATUSES),
        truncated=ended & np.isin(status, TRUNCATING_STATUSES),
    )


def step_with_feedback(
    world: World, steer: ArrayLike, throttle: ArrayLike, params: RewardParams = REWARD_V1
) -> StepFeedback:
    """Step the world with these actions and return the step's feedback.

    The same as copying ``world.running``, calling ``world.step(steer, throttle)`` and then
    :func:`step_feedback`, in one call so the copy cannot be forgotten.
    """
    was_running = world.running.copy()
    world.step(steer, throttle)
    return step_feedback(world, was_running, params)
