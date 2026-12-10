"""Returns and discounting: how much reward is still to come from each step (task 10.2).

Symbols (one sequence of T steps, t = 0 ... T - 1, for each of N cars):

* ``r_t``: the step reward after step t (``env/feedback.py``);
* ``gamma``: the discount factor, 0 <= gamma <= 1: a reward n steps ahead counts gamma**n times
  as much as one now;
* ``G_t``: the **return** from step t, r_t + gamma r_{t+1} + gamma**2 r_{t+2} + ... up to the
  end of the episode. Worked backwards from the end it is the recursion
  G_t = r_t + gamma * G_{t+1}, so one pass gives every G_t (the **reward-to-go**);
* ``terminated_t``: the episode really ended at step t (crash, finish, stall, ADR-083): nothing
  follows, G_t = r_t;
* ``truncated_t``: the clock cut the episode at step t. More reward was possible, so the sum
  continues with a guess V(s_{t+1}) of the return from the next state (**bootstrapping**):
  G_t = r_t + gamma * V(s_{t+1}). With no guess (REINFORCE, before a critic exists) V = 0;
* the last step of a sequence whose episode has not ended there counts as a truncation: the
  recording stopped, not the road. After either ending the next step starts a new episode.

Example: rewards 1, 0, 2 and gamma = 0.5, terminated at the end: G_2 = 2, G_1 = 0 + 0.5 * 2 = 1,
G_0 = 1 + 0.5 * 1 = 1.5, the same as the forward sum 1 + 0.5 * 0 + 0.25 * 2.

How far ahead a gamma looks: the **effective horizon** H = 1 / (1 - gamma) steps (the sum
1 + gamma + gamma**2 + ...) and the **half-life** h = ln 0.5 / ln gamma steps (gamma**h = 0.5).
At gamma = 0.99 and 30 steps per second: H = 100 steps (3.3 s), h = 69 steps (2.3 s).

Only plain arrays go in, so the module serves the track and the toy tasks alike. No randomness.
"""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def _check_gamma(gamma: float) -> float:
    gamma = float(gamma)
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must lie in [0, 1], got {gamma}")
    return gamma


def _as_rewards(rewards: ArrayLike) -> Array:
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim not in (1, 2):
        raise ValueError("rewards must have shape (T,) or (T, N)")
    return r


def _like(values: ArrayLike | None, shape: tuple[int, ...], name: str, dtype: type) -> NDArray:
    if values is None:
        return np.zeros(shape, dtype=dtype)
    a = np.asarray(values, dtype=dtype)
    if a.shape != shape:
        raise ValueError(f"{name} must have the rewards' shape {shape}, got {a.shape}")
    return a


def discounted_return(rewards: ArrayLike, gamma: float) -> Array | float:
    """G_0 of one episode: the sum of r_t * gamma**t for t = 0 ... T - 1.

    ``rewards`` has shape (T,) (one value is returned) or (T, N) (one value per car). The sum is
    taken forwards, with the powers of gamma written out: a different route to G_0 from the
    backward recursion of :func:`returns_to_go`. An empty sequence returns 0.
    """
    gamma = _check_gamma(gamma)
    r = _as_rewards(rewards)
    weights = gamma ** np.arange(r.shape[0], dtype=np.float64)  # 0.0 ** 0 == 1.0
    g0 = np.tensordot(weights, r, axes=(0, 0))
    return float(g0) if r.ndim == 1 else np.asarray(g0, dtype=np.float64)


def returns_to_go(
    rewards: ArrayLike,
    gamma: float,
    terminated: ArrayLike | None = None,
    truncated: ArrayLike | None = None,
    next_values: ArrayLike | None = None,
) -> Array:
    """Every return G_t of a sequence, by the backward recursion G_t = r_t + gamma * follow_t.

    ``rewards`` has shape (T,) or (T, N); ``terminated``, ``truncated`` and ``next_values`` have
    the same shape (default: no ending inside the sequence, no bootstrap values).
    ``next_values[t]`` is V(s_{t+1}), the guess of the return from the state after step t; it is
    read only where the sum is cut. Going from the last step to the first:

    1. follow_t = G_{t+1}, the return of the next step;
    2. if step t is truncated, or it is the last step, follow_t = next_values[t] (0 by default):
       the sum beyond here was not seen;
    3. if step t is terminated, follow_t = 0: nothing follows a real end;
    4. G_t = r_t + gamma * follow_t.

    A step may not be both terminated and truncated (``env/feedback.py`` never raises both).
    Returns an array of the rewards' shape.
    """
    gamma = _check_gamma(gamma)
    r = _as_rewards(rewards)
    term = _like(terminated, r.shape, "terminated", bool)
    trunc = _like(truncated, r.shape, "truncated", bool)
    values = _like(next_values, r.shape, "next_values", np.float64)
    if (term & trunc).any():
        raise ValueError("a step cannot be both terminated and truncated")

    returns = np.empty_like(r)
    following = np.zeros(r.shape[1:], dtype=np.float64)  # G_{t+1}; nothing after the last step
    last = r.shape[0] - 1
    for t in range(last, -1, -1):
        cut = trunc[t] | (t == last)
        following = np.where(cut, values[t], following)
        following = np.where(term[t], 0.0, following)
        returns[t] = r[t] + gamma * following
        following = returns[t]
    return returns


def effective_horizon(gamma: float) -> float:
    """H = 1 / (1 - gamma): about how many steps of reward a return adds up (infinite at 1).

    It is the value of a reward of 1 at every step for ever: 1 + gamma + gamma**2 + ...
    Example: gamma = 0.99 gives 100 steps, 3.3 s at 30 steps per second.
    """
    gamma = _check_gamma(gamma)
    return math.inf if gamma == 1.0 else 1.0 / (1.0 - gamma)


def discount_half_life(gamma: float) -> float:
    """h = ln 0.5 / ln gamma: after how many steps a reward counts half (infinite at 1, 0 at 0).

    Example: gamma = 0.99 gives 68.97 steps (0.99**68.97 = 0.5), 2.3 s at 30 steps per second.
    """
    gamma = _check_gamma(gamma)
    if gamma == 1.0:
        return math.inf
    if gamma == 0.0:
        return 0.0
    return math.log(0.5) / math.log(gamma)
