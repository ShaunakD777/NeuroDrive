"""Tests for learn/rl/returns.py: returns G_t = r_t + gamma G_{t+1}, endings, bootstrapping."""

import math
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.env.experts import ScriptedExpert
from neurodrive.env.feedback import step_with_feedback
from neurodrive.env.track import Track
from neurodrive.env.world import Status, World, WorldConfig
from neurodrive.experiment.exam import exam_starts
from neurodrive.learn.rl.returns import (
    discount_half_life,
    discounted_return,
    effective_horizon,
    returns_to_go,
)

TRACK_FILE = Path(__file__).resolve().parents[3] / "tracks" / "train_loop_01.json"


def power_sum_tails(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """G_t as the forward power sum of r_t ... r_{T-1}, one tail at a time (no recursion)."""
    return np.array([discounted_return(rewards[t:], gamma) for t in range(len(rewards))])


# ── the Brief's worked examples ─────────────────────────────────────────────────────────────


def test_example_1_one_episode_backwards_equals_forwards():
    g = returns_to_go([1.0, 0.0, 2.0], 0.5, terminated=[False, False, True])
    assert g == pytest.approx([1.5, 1.0, 2.0], abs=1e-12)
    assert discounted_return([1.0, 0.0, 2.0], 0.5) == pytest.approx(1.5, abs=1e-12)


def test_example_2_the_crash_reaches_back():
    g = returns_to_go([1.0, 1.0, -5.0], 0.9, terminated=[False, False, True])
    assert g == pytest.approx([-2.15, -3.5, -5.0], abs=1e-12)


def test_example_3_truncation_bootstraps_from_the_guess():
    trunc = [False, False, True]
    g = returns_to_go([1.0, 1.0, 1.0], 0.9, truncated=trunc, next_values=[0.0, 0.0, 10.0])
    assert g == pytest.approx([10.0, 10.0, 10.0], abs=1e-12)
    # Without a guess the same drive is undervalued.
    assert returns_to_go([1.0, 1.0, 1.0], 0.9, truncated=trunc) == pytest.approx(
        [2.71, 1.9, 1.0], abs=1e-12
    )


def test_example_4_episodes_in_one_sequence_do_not_leak():
    g = returns_to_go([1.0, 2.0, 3.0], 0.5, terminated=[False, True, False])
    assert g == pytest.approx([2.0, 2.0, 3.0], abs=1e-12)


# ── the recursion against the power sum ─────────────────────────────────────────────────────


@pytest.mark.parametrize("gamma", [0.0, 0.3, 0.9, 0.99, 1.0])
def test_recursion_equals_power_sum_on_every_tail(gamma):
    rng = make_rng(7)
    rewards = rng.normal(size=40)
    g = returns_to_go(rewards, gamma)
    assert g == pytest.approx(power_sum_tails(rewards, gamma), rel=1e-12, abs=1e-12)
    assert g[0] == pytest.approx(discounted_return(rewards, gamma), rel=1e-12, abs=1e-12)


def test_gamma_zero_is_the_reward_and_gamma_one_the_plain_sum():
    r = np.array([0.5, -1.0, 2.0, 0.25])
    assert returns_to_go(r, 0.0) == pytest.approx(r, abs=0)
    assert returns_to_go(r, 1.0) == pytest.approx([1.75, 1.25, 2.25, 0.25], abs=1e-12)


def test_constant_reward_tends_to_the_effective_horizon():
    for gamma in (0.5, 0.9, 0.99):
        g0 = returns_to_go(np.ones(5000), gamma)[0]
        assert g0 == pytest.approx(effective_horizon(gamma), rel=1e-9)


def test_constant_reward_with_its_value_as_bootstrap_is_exact_at_every_step():
    # A reward of 1 for ever is worth 1/(1 - gamma) everywhere; bootstrapping the tail with that
    # value makes every G_t exact, however short the sequence.
    gamma, n = 0.95, 6
    g = returns_to_go(np.ones(n), gamma, next_values=np.full(n, 20.0))
    assert g == pytest.approx(np.full(n, 20.0), abs=1e-12)


# ── batching and boundaries ─────────────────────────────────────────────────────────────────


def test_columns_are_independent_and_equal_single_calls():
    rng = make_rng(3)
    t_len, n = 30, 4
    rewards = rng.normal(size=(t_len, n))
    term = np.zeros((t_len, n), bool)
    trunc = np.zeros((t_len, n), bool)
    term[9, 0] = term[20, 0] = True  # car 0: three episodes
    trunc[14, 1] = True  # car 1: truncated mid-sequence
    term[29, 2] = True  # car 2: one episode ending at the last step
    values = rng.normal(size=(t_len, n))
    batch = returns_to_go(rewards, 0.9, term, trunc, values)
    assert batch.shape == (t_len, n)
    for i in range(n):
        one = returns_to_go(rewards[:, i], 0.9, term[:, i], trunc[:, i], values[:, i])
        assert batch[:, i] == pytest.approx(one, abs=0)


def test_each_episode_equals_its_own_power_sum():
    rng = make_rng(11)
    rewards = rng.normal(size=25)
    term = np.zeros(25, bool)
    term[[4, 12, 24]] = True
    g = returns_to_go(rewards, 0.8, terminated=term)
    for start, end in ((0, 5), (5, 13), (13, 25)):
        assert g[start:end] == pytest.approx(power_sum_tails(rewards[start:end], 0.8), abs=1e-12)


def test_terminated_ignores_what_follows_and_its_bootstrap_value():
    g = returns_to_go([1.0, 100.0], 0.9, terminated=[True, False], next_values=[50.0, 0.0])
    assert g[0] == pytest.approx(1.0, abs=0)


def test_terminated_last_step_ignores_its_bootstrap_value():
    # The sequence ends where the episode really ended: the guess V must not be added.
    g = returns_to_go([1.0, 2.0], 0.5, terminated=[False, True], next_values=[0.0, 40.0])
    assert g == pytest.approx([2.0, 2.0], abs=1e-12)


def test_truncated_uses_its_value_and_nothing_after_it():
    g = returns_to_go([1.0, 100.0], 0.9, truncated=[True, False], next_values=[50.0, 0.0])
    assert g[0] == pytest.approx(1.0 + 0.9 * 50.0, abs=1e-12)
    assert g[1] == pytest.approx(100.0, abs=0)


def test_bootstrap_values_on_uncut_steps_are_ignored():
    r = [1.0, 2.0, 3.0]
    plain = returns_to_go(r, 0.5)
    noisy = returns_to_go(r, 0.5, next_values=[99.0, -99.0, 0.0])
    assert noisy == pytest.approx(plain, abs=0)


def test_last_step_bootstraps_when_the_episode_goes_on():
    # The recording stopped, not the road: the last step reads its next value.
    g = returns_to_go([1.0, 1.0], 0.5, next_values=[0.0, 4.0])
    assert g == pytest.approx([1.0 + 0.5 * 3.0, 3.0], abs=1e-12)


def test_empty_sequence_gives_empty_returns_and_zero_return():
    assert returns_to_go(np.zeros(0), 0.9).shape == (0,)
    assert returns_to_go(np.zeros((0, 3)), 0.9).shape == (0, 3)
    assert discounted_return(np.zeros(0), 0.9) == 0.0


def test_discounted_return_gives_one_value_per_car():
    r = np.array([[1.0, 0.0], [2.0, 4.0]])
    assert discounted_return(r, 0.5) == pytest.approx([2.0, 2.0], abs=1e-12)


def test_inputs_are_not_modified():
    r = np.array([1.0, 2.0, 3.0])
    v = np.array([0.0, 0.0, 5.0])
    returns_to_go(r, 0.9, next_values=v)
    assert list(r) == [1.0, 2.0, 3.0] and list(v) == [0.0, 0.0, 5.0]


# ── rejections ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("gamma", [-0.1, 1.01, float("nan")])
def test_gamma_outside_zero_to_one_is_rejected(gamma):
    with pytest.raises(ValueError, match="gamma"):
        returns_to_go([1.0], gamma)
    with pytest.raises(ValueError, match="gamma"):
        discounted_return([1.0], gamma)
    with pytest.raises(ValueError, match="gamma"):
        effective_horizon(gamma)


def test_bad_shapes_and_double_endings_are_rejected():
    with pytest.raises(ValueError, match="shape"):
        returns_to_go(np.zeros((2, 2, 2)), 0.9)
    with pytest.raises(ValueError, match="terminated"):
        returns_to_go([1.0, 2.0], 0.9, terminated=[True])
    with pytest.raises(ValueError, match="next_values"):
        returns_to_go(np.zeros((3, 2)), 0.9, next_values=np.zeros(3))
    with pytest.raises(ValueError, match="both"):
        returns_to_go([1.0, 2.0], 0.9, terminated=[True, False], truncated=[True, False])


# ── horizons ────────────────────────────────────────────────────────────────────────────────


def test_horizon_and_half_life():
    assert effective_horizon(0.99) == pytest.approx(100.0, rel=1e-12)
    assert effective_horizon(0.0) == 1.0
    assert effective_horizon(1.0) == math.inf
    assert discount_half_life(0.99) == pytest.approx(68.97, abs=0.005)
    assert 0.99 ** discount_half_life(0.99) == pytest.approx(0.5, rel=1e-12)
    assert discount_half_life(0.995) == pytest.approx(138.28, abs=0.005)
    assert discount_half_life(0.0) == 0.0
    assert discount_half_life(1.0) == math.inf


# ── real drives: the 10.1 review's numbers from the project's own code ───────────────────────


def test_expert_exam_drives_reproduce_the_reward_review():
    loop = Track.from_json(TRACK_FILE)
    world = World(loop, WorldConfig.for_track(loop))
    s0, lateral = exam_starts(loop.length)
    world.reset(s0=s0, lateral=lateral)
    expert = ScriptedExpert(world)
    rewards, terminated, truncated = [], [], []
    while not world.done:
        fb = step_with_feedback(world, *expert.label().T)
        rewards.append(fb.reward)
        terminated.append(fb.terminated)
        truncated.append(fb.truncated)
    rewards, terminated, truncated = map(np.array, (rewards, terminated, truncated))
    assert (world.status == Status.FINISHED).all()

    # Rewards after a car's end are 0 and it has no flags any more, so the whole column is that
    # car's one episode.
    review = {0.99: 4.86, 0.995: 12.01, 0.999: 61.83, 1.0: 146.18}
    for gamma, expected in review.items():
        g = returns_to_go(rewards, gamma, terminated, truncated)
        assert g[0].mean() == pytest.approx(expected, abs=0.005)
        assert g[0] == pytest.approx(discounted_return(rewards, gamma), rel=1e-10)
    # At gamma = 1 the first return is the whole drive: a tenth of its progress.
    g = returns_to_go(rewards, 1.0, terminated, truncated)
    assert g[0] == pytest.approx(0.1 * world.progress, abs=1e-9)
