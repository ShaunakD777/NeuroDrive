"""Learning-rate decay and decoupled weight decay (limitation L4.2, ADR-103): worked examples."""

import numpy as np
import pytest

from neurodrive.core.optim import (
    OPTIMIZERS,
    SGD,
    Adam,
    DecayedOptimizer,
    make_optimizer,
    with_decay,
)
from neurodrive.core.optim.decay import decayed_rate


def arr(*values):
    return np.array(values, dtype=np.float64)


def test_half_life_worked_example():
    """η₀ = 0.01, h = 1,000: step 1 uses 0.01, step 1,001 uses 0.005, step 2,001 uses 0.0025."""
    assert decayed_rate(0.01, 1000, 1) == 0.01
    assert decayed_rate(0.01, 1000, 1001) == pytest.approx(0.005, rel=1e-12)
    assert decayed_rate(0.01, 1000, 2001) == pytest.approx(0.0025, rel=1e-12)
    assert decayed_rate(0.01, None, 5000) == 0.01


def test_sgd_steps_use_the_decayed_rate():
    """SGD with gradient 1 moves θ by exactly −η_t at step t."""
    opt = make_optimizer("sgd", 0.01, {"lr_half_life": 1000})
    theta = [arr(0.0)]
    moves = {}
    for t in range(1, 2002):
        new = opt.step(theta, [arr(1.0)])
        moves[t] = float(theta[0][0] - new[0][0])
        theta = new
    assert moves[1] == pytest.approx(0.01, rel=1e-12)
    assert moves[1001] == pytest.approx(0.005, rel=1e-12)
    assert moves[2001] == pytest.approx(0.0025, rel=1e-12)
    assert opt.t == 2001


def test_weight_decay_worked_example():
    """θ = 2, gradient 0, η = 0.1, λ = 0.5: θ → 1.9, then 1.805 (a factor 0.95 a step)."""
    opt = make_optimizer("sgd", 0.1, {"weight_decay": 0.5})
    theta = [arr(2.0)]
    theta = opt.step(theta, [arr(0.0)])
    assert theta[0][0] == pytest.approx(1.9, abs=1e-15)
    theta = opt.step(theta, [arr(0.0)])
    assert theta[0][0] == pytest.approx(1.805, abs=1e-15)


def test_sgd_weight_decay_equals_an_l2_penalty():
    """For SGD, θ − η g − η λ θ is SGD on the gradient g + λ θ of loss + (λ/2)‖θ‖²."""
    theta = [arr(1.0, -3.0), arr(0.5)]
    grads = [arr(0.2, 0.4), arr(-1.0)]
    lam = 0.3
    decayed = make_optimizer("sgd", 0.05, {"weight_decay": lam}).step(theta, grads)
    penalised = SGD(0.05).step(theta, [g + lam * p for g, p in zip(grads, theta, strict=True)])
    for a, b in zip(decayed, penalised, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-15)


def test_adam_weight_decay_is_decoupled():
    """AdamW: Adam's own update, then −η λ θ with the θ from before the step (not rescaled)."""
    theta = [arr(2.0, -1.0)]
    grads = [arr(0.5, 0.25)]
    plain = Adam(0.1).step(theta, grads)
    decayed = make_optimizer("adam", 0.1, {"weight_decay": 0.5}).step(theta, grads)
    # Adam's first step moves every weight by about η against its gradient's sign: 2 → 1.9,
    # −1 → −1.1; the decay then subtracts 0.1 × 0.5 × θ: 1.9 − 0.1 = 1.8, −1.1 + 0.05 = −1.05.
    np.testing.assert_allclose(plain[0], [1.9, -1.1], atol=1e-6)
    np.testing.assert_allclose(decayed[0], plain[0] - 0.05 * theta[0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(decayed[0], [1.8, -1.05], atol=1e-6)


def test_decay_and_weight_decay_together_use_the_same_rate():
    """With both on, step t shrinks by η_t λ θ: η₀ = 0.1, h = 1, λ = 1, gradient 0, θ = 1:
    step 1 (η 0.1) → 0.9, step 2 (η 0.05) → 0.9 − 0.045 = 0.855."""
    opt = make_optimizer("sgd", 0.1, {"lr_half_life": 1, "weight_decay": 1.0})
    theta = opt.step([arr(1.0)], [arr(0.0)])
    assert theta[0][0] == pytest.approx(0.9, abs=1e-15)
    theta = opt.step(theta, [arr(0.0)])
    assert theta[0][0] == pytest.approx(0.855, abs=1e-15)


@pytest.mark.parametrize("name", sorted(OPTIMIZERS))
def test_defaults_give_the_plain_optimizer(name):
    """Off by default: the very same optimizer class, so old runs compute exactly as before."""
    for settings in ({}, {"lr_half_life": None, "weight_decay": 0.0}):
        opt = make_optimizer(name, 0.01, settings)
        assert type(opt) is OPTIMIZERS[name]
    plain = OPTIMIZERS[name](0.01)
    assert with_decay(plain) is plain


@pytest.mark.parametrize("name", sorted(OPTIMIZERS))
def test_every_optimizer_takes_both_settings(name):
    opt = make_optimizer(name, 0.01, {"lr_half_life": 50, "weight_decay": 0.1})
    assert isinstance(opt, DecayedOptimizer)
    assert type(opt.inner) is OPTIMIZERS[name]
    assert opt.learning_rate == 0.01
    opt.step([arr(1.0)], [arr(1.0)])
    assert opt.learning_rate == pytest.approx(0.01 * 2 ** (-1 / 50))


def test_inputs_are_not_modified():
    theta, grads = [arr(1.0, 2.0)], [arr(0.5, 0.5)]
    make_optimizer("momentum", 0.1, {"lr_half_life": 10, "weight_decay": 0.2}).step(theta, grads)
    np.testing.assert_array_equal(theta[0], [1.0, 2.0])
    np.testing.assert_array_equal(grads[0], [0.5, 0.5])


@pytest.mark.parametrize("name", sorted(OPTIMIZERS))
def test_save_and_restore_continues_the_schedule(name):
    """A learner saves the buffers by name and ``t``; a new optimizer given them continues
    exactly as the old one would have (the schedule and Adam's bias correction together)."""
    settings = {"lr_half_life": 3, "weight_decay": 0.1}
    rng = np.random.default_rng(0)
    grads = [[rng.normal(size=3)] for _ in range(8)]
    a = make_optimizer(name, 0.05, settings)
    theta = [arr(1.0, -2.0, 0.5)]
    for g in grads[:5]:
        theta = a.step(theta, g)
    buffers = ("velocities", "square_averages", "first_moments", "second_moments")
    saved = {b: getattr(a, b, None) for b in buffers}
    saved_t = getattr(a, "t", None)
    assert saved_t == 5
    b = make_optimizer(name, 0.05, settings)
    for name_, values in saved.items():
        if values is not None:
            setattr(b, name_, [v.copy() for v in values])
    b.t = saved_t
    if hasattr(b.inner, "t"):
        assert b.inner.t == 5
    ta, tb = theta, theta
    for g in grads[5:]:
        ta, tb = a.step(ta, g), b.step(tb, g)
    np.testing.assert_array_equal(ta[0], tb[0])


def test_adam_step_count_stays_in_step():
    opt = make_optimizer("adam", 0.01, {"lr_half_life": 100})
    for _ in range(4):
        opt.step([arr(1.0)], [arr(1.0)])
    assert opt.t == opt.inner.t == 4
    opt.reset()
    assert opt.t == opt.inner.t == 0 and opt.first_moments is None


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"lr_half_life": 0}, "lr_half_life"),
        ({"lr_half_life": -5}, "lr_half_life"),
        ({"lr_half_life": float("inf")}, "lr_half_life"),
        ({"weight_decay": -0.1}, "weight_decay"),
        ({"weight_decay": float("nan")}, "weight_decay"),
    ],
)
def test_bad_values_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        make_optimizer("sgd", 0.1, settings)
