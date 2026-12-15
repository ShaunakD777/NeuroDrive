"""Tests for the RL views' numbers (task 10.8, ADR-086): the Brief's worked examples, the returns
against ``returns_to_go``, a run's own reward and discount, and which critic goes with a
checkpoint."""

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.feedback import REWARD_V1
from neurodrive.env.world import Status
from neurodrive.experiment.config import parse_config, resolved
from neurodrive.experiment.rl_view import (
    DEFAULT_FEEDBACK,
    checkpoint_critic,
    return_view,
    run_feedback,
)
from neurodrive.experiment.store import RunStore
from neurodrive.learn.rl.returns import returns_to_go

CRITIC = NetworkSpec((7, 16, 16, 1), output_activation="linear")


def test_worked_example_1_a_crash():
    view = return_view([0.05, 0.05, -4.96], Status.CRASHED, 0.9, [-1.0, -3.0, -4.5], next_value=7.0)
    assert np.allclose(view.returns, [-3.9226, -4.414, -4.96], rtol=0, atol=1e-12)
    assert np.allclose(view.advantages, [-2.9226, -1.414, -0.46], rtol=0, atol=1e-12)
    assert view.tail == "ended" and view.provisional_from is None  # the 7.0 is never read


def test_worked_example_2_still_driving():
    view = return_view([0.05, 0.05], Status.RUNNING, 0.9, [0.0, 0.0], next_value=2.0)
    assert np.allclose(view.returns, [1.715, 1.85], rtol=0, atol=1e-12)
    assert view.tail == "bootstrapped" and view.provisional_from == 0
    alone = return_view([0.05, 0.05], Status.RUNNING, 0.9)
    assert np.allclose(alone.returns, [0.095, 0.05], rtol=0, atol=1e-12)
    assert alone.tail == "cut" and alone.advantages is None


@pytest.mark.parametrize("status", [Status.CRASHED, Status.FINISHED, Status.STALLED])
def test_nothing_follows_a_real_end(status):
    assert return_view([1.0], status, 0.9, [0.0], next_value=5.0).returns[0] == 1.0


def test_a_timeout_continues_with_the_critics_guess():
    view = return_view([1.0], Status.TIMEOUT, 0.9, [0.0], next_value=5.0)
    assert view.returns[0] == 5.5 and view.tail == "bootstrapped"


def test_the_returns_are_the_learners_own():
    rng = make_rng(3)
    for length in (1, 2, 50, 400):
        r, v = rng.normal(size=length), rng.normal(size=length)
        follow = np.zeros(length)
        follow[-1] = 1.5
        view = return_view(r, Status.RUNNING, 0.99, v, next_value=1.5)
        expected = returns_to_go(r, 0.99, next_values=follow)
        assert np.array_equal(view.returns, expected)
        assert np.array_equal(view.advantages, expected - v)
        assert view.provisional_from == max(0, length - 100)  # H = 1 / (1 - 0.99) = 100 steps


def test_edges():
    empty = return_view([], Status.RUNNING, 0.99, [], next_value=1.0)
    assert empty.returns.size == 0 and empty.provisional_from == 0
    assert return_view([1.0, 1.0], Status.RUNNING, 1.0).provisional_from == 0  # never settles
    with pytest.raises(ValueError, match="one car"):
        return_view([[1.0]], Status.RUNNING, 0.9)
    with pytest.raises(ValueError, match="values needs 2"):
        return_view([1.0, 1.0], Status.RUNNING, 0.9, [1.0])


def rl_config(method: str, **sections) -> dict:
    return resolved(parse_config({"method": method, "budget": {"units": 3}, **sections}))


@pytest.mark.parametrize("method", ["reinforce", "actor_critic", "ppo"])
def test_an_rl_run_brings_its_own_reward_and_discount(method):
    config = rl_config(
        method,
        reward={"progress_scale": 0.2, "crash_penalty": 1.0},
        returns={"gamma": 0.95},
    )
    feedback = run_feedback(config)
    assert (feedback.reward.progress_scale, feedback.reward.crash_penalty) == (0.2, 1.0)
    assert feedback.gamma == 0.95 and feedback.from_run


def test_every_other_run_gets_the_defaults():
    for config in ({"method": "ga"}, {"method": "random_search"}, {}):
        assert run_feedback(config) == DEFAULT_FEEDBACK
    assert DEFAULT_FEEDBACK.reward == REWARD_V1 and DEFAULT_FEEDBACK.gamma == 0.99
    assert not DEFAULT_FEEDBACK.from_run


def store_with_critics(tmp_path, method: str, config: dict):
    store = RunStore.create(tmp_path, method, "t", config)
    critics = {u: init_network(CRITIC, make_rng(u), "xavier") for u in (1, 2, 3)}
    for u, critic in critics.items():
        store.save_unit_arrays("critic", u, {"theta": critic.flatten()})
    return store, critics


@pytest.mark.parametrize("method", ["actor_critic", "ppo"])
def test_a_checkpoint_gets_the_critic_that_judged_it(tmp_path, method):
    store, critics = store_with_critics(tmp_path, method, rl_config(method))
    for unit, judge in ((0, 1), (1, 1), (2, 2), (3, 3)):
        critic = checkpoint_critic(store, unit)
        assert np.array_equal(critic.flatten(), critics[judge].flatten())
        assert critic.spec == CRITIC
    assert checkpoint_critic(store, 4) is None  # not written yet


def test_methods_without_a_critic_have_none(tmp_path):
    store, _ = store_with_critics(tmp_path, "reinforce", rl_config("reinforce"))
    assert checkpoint_critic(store, 2) is None


def test_the_check_scripts_run_folders_are_read_too(tmp_path):
    """Tasks 10.5-10.7 trained the learners directly: their settings sit under the method's name."""
    config = {
        "method": "ppo",
        "seed": 1,
        "track": "train_loop_01",
        "ppo": {"gamma": 0.97, "critic_spec": [7, 16, 16, 1]},
        "budget": {"units": 3},
    }
    feedback = run_feedback(config)
    assert feedback.gamma == 0.97 and feedback.reward == REWARD_V1 and feedback.from_run
    store, critics = store_with_critics(tmp_path, "ppo", config)
    assert np.array_equal(checkpoint_critic(store, 2).flatten(), critics[2].flatten())
