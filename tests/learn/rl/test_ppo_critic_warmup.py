"""PPO's critic warm-up: the first k updates teach only the critic (limitation L11.2, ADR-141)."""

from dataclasses import replace

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.learn.rl.ppo import CORRIDOR_PPO_SETTINGS, KeepFrames, PPOLearner, PPOSettings
from neurodrive.learn.rl.rollout import CorridorEnv


def learner(k: int, seed: int = 5) -> PPOLearner:
    return PPOLearner(
        replace(CORRIDOR_PPO_SETTINGS, critic_warmup=k), CorridorEnv(4), make_rng(seed)
    )


def test_k_0_is_plain_ppo_bit_for_bit() -> None:
    plain = PPOLearner(CORRIDOR_PPO_SETTINGS, CorridorEnv(4), make_rng(5))
    zero = learner(0)
    for _ in range(3):
        a, b = plain.train_unit(), zero.train_unit()
        assert "actor_frozen" not in b.metrics  # old metrics lines keep their keys
        assert a.metrics == b.metrics and a.env_steps == b.env_steps
    assert np.array_equal(plain.policy.flatten(), zero.policy.flatten())
    assert np.array_equal(plain.critic.flatten(), zero.critic.flatten())
    assert plain.state().info == zero.state().info


def test_the_actor_waits_while_the_critic_learns_as_plain_ppo_does() -> None:
    plain, warm = learner(0), learner(2)
    start, start_std = warm.policy.flatten(), warm.policy.std.tolist()
    shuffles = warm.minibatch_rng.bit_generator.state
    a, b = plain.train_unit(), warm.train_unit()
    # update 1: the same rollout (driven before any step) and the same critic afterwards
    for key in ("mean_return", "mean_length", "value_loss", "mean_value", "mean_target"):
        assert a.metrics[key] == b.metrics[key]
    assert np.array_equal(plain.critic.flatten(), warm.critic.flatten())
    assert b.metrics["actor_frozen"] is True
    assert b.metrics["step_norm"] == 0.0 and b.metrics["minibatch_steps"] == 0
    assert np.array_equal(warm.policy.flatten(), start)  # network and l, bit for bit
    assert warm.policy.std.tolist() == start_std
    assert warm.minibatch_rng.bit_generator.state == shuffles  # no minibatch was shuffled
    assert warm.optimizer.t == 0  # Adam took no step
    assert warm.train_unit().metrics["actor_frozen"] is True
    assert np.array_equal(warm.policy.flatten(), start)
    third = warm.train_unit()
    assert third.metrics["actor_frozen"] is False
    assert third.metrics["minibatch_steps"] > 0 and third.metrics["step_norm"] > 0.0
    assert not np.array_equal(warm.policy.flatten(), start)
    assert warm.optimizer.t == third.metrics["minibatch_steps"]


def test_every_warm_up_checkpoint_is_the_start_network() -> None:
    warm = learner(3)
    start = warm.current_networks()[0].flatten()
    for _ in range(4):  # updates 1-4 are driven by the start network
        warm.train_unit()
        assert np.array_equal(warm.current_networks()[0].flatten(), start)
    warm.train_unit()  # update 5 is driven by the network update 4 made
    assert not np.array_equal(warm.current_networks()[0].flatten(), start)


def test_a_run_resumed_inside_its_warm_up_continues_exactly() -> None:
    a = learner(3)
    for _ in range(2):
        a.train_unit()
    b = learner(3)
    b.restore(a.state())
    for _ in range(3):  # update 3 still frozen, then 4 and 5 move
        ma, mb = a.train_unit().metrics, b.train_unit().metrics
        assert ma == mb
    assert np.array_equal(a.policy.flatten(), b.policy.flatten())
    assert np.array_equal(a.critic.flatten(), b.critic.flatten())


def test_with_kept_frames_no_frame_is_drawn_while_frozen() -> None:
    x = make_rng(3).uniform(-1.0, 1.0, (20, 1))
    settings = replace(CORRIDOR_PPO_SETTINGS, critic_warmup=1, keep_frames=KeepFrames(1.0, 8))
    warm = PPOLearner(settings, CorridorEnv(4), make_rng(5), demos=(x, np.full((20, 1), 0.5)))
    drawn = warm.demos_rng.bit_generator.state
    first = warm.train_unit()
    assert first.metrics["keep_frames_loss"] is None and first.demo_frames == 20
    assert warm.demos_rng.bit_generator.state == drawn
    assert warm.train_unit().metrics["keep_frames_loss"] is not None


@pytest.mark.parametrize("bad", [-1, 1.5, True, "2"])
def test_a_bad_warm_up_is_refused(bad) -> None:
    with pytest.raises(ValueError, match="critic_warmup"):
        PPOSettings(critic_warmup=bad)
