"""PPO keeping a teacher's frames in its actor's loss (limitation L11.1, ADR-140)."""

from dataclasses import replace

import numpy as np
import pytest

from neurodrive.core.nn.gradcheck import numeric_gradient, relative_error
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.learn.rl.ppo import (
    CORRIDOR_PPO_SETTINGS,
    KeepFrames,
    PPOLearner,
    imitation_term,
)
from neurodrive.learn.rl.rollout import CorridorEnv

IDENTITY = NetworkSpec(layer_sizes=(2, 2), output_activation="linear")


def frames(n: int = 40, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """n corridor frames (1 observation, 1 action) whose label is always 0.5."""
    x = make_rng(seed).uniform(-1.0, 1.0, (n, 1))
    return x, np.full((n, 1), 0.5)


def learner(coef: float | None, seed: int = 5, n: int = 40) -> PPOLearner:
    keep = None if coef is None else KeepFrames(coef, batch_size=8)
    settings = replace(CORRIDOR_PPO_SETTINGS, keep_frames=keep)
    demos = None if coef is None else frames(n)
    return PPOLearner(settings, CorridorEnv(4), make_rng(seed), demos=demos)


def test_the_worked_example_of_the_brief() -> None:
    """lambda 1, labels (0.2, 1.0), (-0.1, 0.8), answers (0.3, 0.9), (-0.1, 0.6): L_im = 0.015.
    An identity network answers its observation, so its bias gradient is the summed push on the
    answers: steer 2 (0.1 + 0) / 4 = 0.05, throttle 2 (-0.1 - 0.2) / 4 = -0.15."""
    net = Network(IDENTITY, [np.eye(2)], [np.zeros(2)])
    answers = np.array([[0.3, 0.9], [-0.1, 0.6]])
    labels = np.array([[0.2, 1.0], [-0.1, 0.8]])
    loss, grads = imitation_term(net, answers, labels)
    assert loss == pytest.approx(0.015)
    np.testing.assert_allclose(grads[1], [0.05, -0.15])  # d L_im / d b: to descend
    # the climb's push on the second throttle answer, -2 (0.6 - 0.8) / 4, is +0.1
    assert -2.0 * (0.6 - 0.8) / 4 == pytest.approx(0.1)


def test_the_gradient_matches_finite_differences() -> None:
    spec = NetworkSpec(layer_sizes=(7, 5, 2))
    net = init_network(spec, make_rng(1))
    rng = make_rng(2)
    x, y = rng.uniform(-1, 1, (6, 7)), rng.uniform(-1, 1, (6, 2))
    _, grads = imitation_term(net, x, y)
    analytic = np.concatenate([g.ravel() for g in grads])
    numeric = numeric_gradient(
        lambda theta: imitation_term(Network.unflatten(spec, theta), x, y)[0], net.flatten()
    )
    assert relative_error(analytic, numeric) < 1e-6


def test_lambda_0_steps_exactly_as_plain_ppo() -> None:
    plain, kept = learner(None), learner(0.0)
    for _ in range(3):
        a, b = plain.train_unit(), kept.train_unit()
        loss = b.metrics.pop("keep_frames_loss")
        assert loss is not None and "keep_frames_loss" not in a.metrics
        assert a.metrics == b.metrics
        assert a.env_steps == b.env_steps
    assert np.array_equal(plain.policy.flatten(), kept.policy.flatten())
    assert np.array_equal(plain.critic.flatten(), kept.critic.flatten())


def test_a_strong_pull_brings_the_answers_toward_the_labels() -> None:
    x, y = frames()
    pulled = learner(50.0)
    losses = [pulled.train_unit().metrics["keep_frames_loss"] for _ in range(6)]
    assert losses[-1] < 0.5 * losses[0]
    final = imitation_term(pulled.policy.network, x, y)[0]
    plain = learner(None)
    for _ in range(6):
        plain.train_unit()
    assert final < imitation_term(plain.policy.network, x, y)[0]


def test_the_frames_are_counted_once_in_update_1() -> None:
    kept = learner(1.0, n=40)
    assert [kept.train_unit().demo_frames for _ in range(3)] == [40, 0, 0]
    assert learner(None).train_unit().demo_frames == 0


def test_a_restored_learner_draws_the_same_frames() -> None:
    a = learner(1.0)
    a.train_unit()
    a.train_unit()
    b = learner(1.0)
    b.restore(a.state())
    assert "demos_rng" in a.state().info
    ma, mb = a.train_unit().metrics, b.train_unit().metrics
    assert ma == mb and np.array_equal(a.policy.flatten(), b.policy.flatten())
    assert "demos_rng" not in learner(None).state().info  # old state files stay as they were


def test_refusals() -> None:
    with pytest.raises(ValueError, match="coef"):
        KeepFrames(-1.0)
    with pytest.raises(ValueError, match="batch_size"):
        KeepFrames(1.0, batch_size=0)
    settings = replace(CORRIDOR_PPO_SETTINGS, keep_frames=KeepFrames(1.0))
    with pytest.raises(ValueError, match="needs frames"):
        PPOLearner(settings, CorridorEnv(2), make_rng(0))
    with pytest.raises(ValueError, match="needs frames"):
        PPOLearner(CORRIDOR_PPO_SETTINGS, CorridorEnv(2), make_rng(0), demos=frames())
    with pytest.raises(ValueError, match="observations"):
        PPOLearner(
            settings, CorridorEnv(2), make_rng(0), demos=(np.zeros((4, 3)), np.zeros((4, 1)))
        )
    with pytest.raises(ValueError, match="labels"):
        PPOLearner(
            settings, CorridorEnv(2), make_rng(0), demos=(np.zeros((4, 1)), np.zeros((3, 1)))
        )
