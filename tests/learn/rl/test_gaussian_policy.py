"""Tests for learn/rl/gaussian_policy.py: sampling, log-probability, its gradient, entropy."""

import math

import numpy as np
import pytest

from neurodrive.core.nn.gradcheck import numeric_gradient, relative_error
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.optim.sgd import SGD
from neurodrive.core.rng import make_rng
from neurodrive.env.policies import MLPPolicy, Policy
from neurodrive.learn.rl.gaussian_policy import (
    DEFAULT_STD,
    GaussianPolicy,
    PolicyGradients,
)

LN_HALF = math.log(0.5)


def example_policy() -> GaussianPolicy:
    """The Brief's worked example: input x = 1, weights 0, biases atanh(mu), so mu = (0.2, 0.5)."""
    spec = NetworkSpec(layer_sizes=(1, 2))
    network = Network(spec, [np.zeros((2, 1))], [np.arctanh([0.2, 0.5])])
    return GaussianPolicy(network, [LN_HALF, 0.0])


def driving_policy(seed: int = 0, log_std: object = (-0.4, -1.1)) -> GaussianPolicy:
    network = init_network(NetworkSpec(), make_rng(seed))
    return GaussianPolicy(network, log_std)


def gaussian_log_density(a: float, mu: float, sigma: float) -> float:
    """The bell-curve density written out directly, then its log (an independent route)."""
    p = math.exp(-((a - mu) ** 2) / (2 * sigma**2)) / (sigma * math.sqrt(2 * math.pi))
    return math.log(p)


# ── the Brief's worked example ──────────────────────────────────────────────────────────────


def test_worked_example_log_prob() -> None:
    policy = example_policy()
    obs, act = np.array([[1.0]]), np.array([[1.2, 0.5]])
    means, _ = policy.mean(obs)
    np.testing.assert_allclose(means, [[0.2, 0.5]], atol=1e-12)
    assert policy.log_prob(obs, act)[0] == pytest.approx(-3.144730, abs=1e-6)


def test_worked_example_gradients() -> None:
    policy = example_policy()
    grads = policy.log_prob_gradient(np.array([[1.0]]), np.array([[1.2, 0.5]]))
    # d log pi / d mu = (4, 0); through tanh (1 - mu^2 = 0.96, 0.75): d/db = (3.84, 0)
    np.testing.assert_allclose(grads.network.deltas[0], [[3.84, 0.0]], atol=1e-12)
    np.testing.assert_allclose(grads.network.biases[0], [3.84, 0.0], atol=1e-12)
    np.testing.assert_allclose(grads.network.weights[0], [[3.84], [0.0]], atol=1e-12)
    np.testing.assert_allclose(grads.log_std, [3.0, -1.0], atol=1e-12)


def test_worked_example_entropy() -> None:
    assert example_policy().entropy() == pytest.approx(2.144730, abs=1e-6)


# ── log-probability ─────────────────────────────────────────────────────────────────────────


def test_log_prob_is_the_sum_of_bell_curve_log_densities() -> None:
    policy = driving_policy(3)
    obs = make_rng(1).uniform(0, 1, size=(6, 7))
    actions = make_rng(2).uniform(-1.5, 1.5, size=(6, 2))
    means, _ = policy.mean(obs)
    expected = [
        sum(gaussian_log_density(actions[n, i], means[n, i], policy.std[i]) for i in range(2))
        for n in range(6)
    ]
    np.testing.assert_allclose(policy.log_prob(obs, actions), expected, rtol=1e-12)


def test_log_prob_falls_as_the_action_moves_away_from_the_mean() -> None:
    policy = example_policy()
    obs = np.array([[1.0]] * 4)
    actions = np.array([[0.2, 0.5], [0.4, 0.5], [0.7, 0.5], [1.2, 0.5]])
    lp = policy.log_prob(obs, actions)
    assert np.all(np.diff(lp) < 0)


def test_batch_rows_equal_single_rows() -> None:
    policy = driving_policy(4)
    obs = make_rng(5).uniform(0, 1, size=(5, 7))
    actions = make_rng(6).normal(0, 1, size=(5, 2))
    batch = policy.log_prob(obs, actions)
    singles = [policy.log_prob(obs[n : n + 1], actions[n : n + 1])[0] for n in range(5)]
    np.testing.assert_allclose(batch, singles, rtol=0, atol=1e-14)
    g_batch = policy.log_prob_gradient(obs, actions).flatten()
    g_sum = sum(
        policy.log_prob_gradient(obs[n : n + 1], actions[n : n + 1]).flatten() for n in range(5)
    )
    np.testing.assert_allclose(g_batch, g_sum, atol=1e-12)


# ── the gradient check (EXPERIMENT_PROTOCOL: relative error < 1e-6) ─────────────────────────


@pytest.mark.parametrize(
    ("layer_sizes", "log_std"),
    [((7, 16, 16, 2), (-0.4, -1.1)), ((1, 4, 1), (0.3,))],
)
def test_gradient_check_every_parameter(layer_sizes: tuple[int, ...], log_std: tuple) -> None:
    spec = NetworkSpec(layer_sizes=layer_sizes)
    policy = GaussianPolicy(init_network(spec, make_rng(11)), log_std)
    n = 5
    obs = make_rng(12).uniform(0, 1, size=(n, spec.n_inputs))
    actions = policy.sample(obs, make_rng(13)).actions
    weights = np.array([1.5, -0.7, 2.0, 0.0, -1.2])  # mixed signs, as returns can be

    def objective(theta: np.ndarray) -> float:
        p = GaussianPolicy.unflatten(spec, theta)
        return float(np.dot(weights, p.log_prob(obs, actions)))

    analytic = policy.log_prob_gradient(obs, actions, weights).flatten()
    numeric = numeric_gradient(objective, policy.flatten())
    assert analytic.shape == (policy.n_parameters,)
    assert relative_error(analytic, numeric) < 1e-6


def test_gradient_with_the_sampling_trace_equals_a_fresh_pass() -> None:
    policy = driving_policy(7)
    obs = make_rng(8).uniform(0, 1, size=(4, 7))
    sample = policy.sample(obs, make_rng(9))
    with_trace = policy.log_prob_gradient(obs, sample.actions, trace=sample.trace).flatten()
    fresh = policy.log_prob_gradient(obs, sample.actions).flatten()
    np.testing.assert_array_equal(with_trace, fresh)


def test_entropy_gradient_is_one_per_log_std() -> None:
    policy = driving_policy(log_std=(-0.4, -1.1))

    def entropy_of(ell: np.ndarray) -> float:
        return GaussianPolicy(policy.network, ell).entropy()

    np.testing.assert_allclose(numeric_gradient(entropy_of, policy.log_std), [1.0, 1.0], atol=1e-8)


# ── sampling ────────────────────────────────────────────────────────────────────────────────


def test_sampling_is_seeded() -> None:
    policy = driving_policy(1)
    obs = make_rng(2).uniform(0, 1, size=(8, 7))
    a = policy.sample(obs, make_rng(42)).actions
    b = policy.sample(obs, make_rng(42)).actions
    c = policy.sample(obs, make_rng(43)).actions
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_sampling_uses_exactly_one_draw_per_action() -> None:
    policy = driving_policy(1)
    obs = make_rng(2).uniform(0, 1, size=(8, 7))
    rng, twin = make_rng(5), make_rng(5)
    sample = policy.sample(obs, rng)
    eps = twin.standard_normal((8, 2))
    np.testing.assert_array_equal(sample.actions, sample.means + policy.std * eps)
    assert rng.standard_normal() == twin.standard_normal()  # both advanced by the same amount


def test_sample_statistics_match_mu_and_sigma() -> None:
    policy = example_policy()
    n = 200_000
    sample = policy.sample(np.ones((n, 1)), make_rng(0))
    se_mean = policy.std / math.sqrt(n)
    se_std = policy.std / math.sqrt(2 * n)
    assert np.all(np.abs(sample.actions.mean(axis=0) - [0.2, 0.5]) < 4 * se_mean)
    assert np.all(np.abs(sample.actions.std(axis=0) - policy.std) < 4 * se_std)
    np.testing.assert_allclose(sample.log_probs, policy.log_prob(np.ones((n, 1)), sample.actions))


def test_score_function_averages_to_zero() -> None:
    """E[d log pi / d mu] = 0 and E[d log pi / d l] = 0: the gradient alone carries no signal."""
    policy = example_policy()
    n = 200_000
    sample = policy.sample(np.ones((n, 1)), make_rng(1))
    z = (sample.actions - sample.means) / policy.std
    d_mu = z / policy.std  # (a - mu) / sigma^2
    d_ell = z**2 - 1.0
    # standard errors: sd(d_mu) = 1 / sigma, sd(z^2 - 1) = sqrt(2)
    assert np.all(np.abs(d_mu.mean(axis=0)) < 4 / policy.std / math.sqrt(n))
    assert np.all(np.abs(d_ell.mean(axis=0)) < 4 * math.sqrt(2) / math.sqrt(n))
    g = policy.log_prob_gradient(np.ones((n, 1)), sample.actions, trace=sample.trace)
    np.testing.assert_allclose(g.log_std, d_ell.sum(axis=0), rtol=1e-9)


# ── the policy protocol (§6.10) ─────────────────────────────────────────────────────────────


def test_deterministic_mode_drives_exactly_like_the_network() -> None:
    network = init_network(NetworkSpec(), make_rng(3))
    obs = make_rng(4).uniform(0, 1, size=(10, 7))
    policy = GaussianPolicy(network, deterministic=True)
    assert isinstance(policy, Policy)
    np.testing.assert_array_equal(policy.act(obs), MLPPolicy(network).act(obs))


def test_stochastic_act_matches_sample_and_keeps_it() -> None:
    network = init_network(NetworkSpec(), make_rng(3))
    obs = make_rng(4).uniform(0, 1, size=(10, 7))
    policy = GaussianPolicy(network, rng=make_rng(77))
    actions = policy.act(obs)
    expected = GaussianPolicy(network).sample(obs, make_rng(77))
    np.testing.assert_array_equal(actions, expected.actions)
    assert policy.last_sample is not None
    np.testing.assert_array_equal(policy.last_sample.log_probs, expected.log_probs)
    assert not np.array_equal(policy.act(obs), actions)  # the generator moved on


def test_act_without_rng_is_refused() -> None:
    with pytest.raises(ValueError, match="rng"):
        driving_policy().act(np.zeros((1, 7)))


# ── parameters ──────────────────────────────────────────────────────────────────────────────


def test_default_std_and_parameter_count() -> None:
    policy = GaussianPolicy(init_network(NetworkSpec(), make_rng(0)))
    np.testing.assert_allclose(policy.std, [DEFAULT_STD, DEFAULT_STD])
    assert policy.n_parameters == 434 + 2


def test_parameters_round_trip() -> None:
    policy = driving_policy(9)
    again = GaussianPolicy.unflatten(policy.spec, policy.flatten())
    np.testing.assert_array_equal(again.flatten(), policy.flatten())
    rebuilt = policy.with_parameters(policy.parameters())
    np.testing.assert_array_equal(rebuilt.flatten(), policy.flatten())
    grads = policy.log_prob_gradient(np.zeros((1, 7)), np.zeros((1, 2)))
    assert [g.shape for g in grads.as_list()] == [p.shape for p in policy.parameters()]
    assert isinstance(grads, PolicyGradients)


def test_a_gradient_step_makes_the_drawn_action_more_likely() -> None:
    policy = driving_policy(2)
    obs = make_rng(3).uniform(0, 1, size=(3, 7))
    actions = policy.sample(obs, make_rng(4)).actions
    before = policy.log_prob(obs, actions).sum()
    grads = policy.log_prob_gradient(obs, actions)
    # SGD descends; ascending log pi means stepping along minus its negative
    stepped = SGD(1e-3).step(policy.parameters(), [-g for g in grads.as_list()])
    after = policy.with_parameters(stepped).log_prob(obs, actions).sum()
    assert after > before


# ── rejections ──────────────────────────────────────────────────────────────────────────────


def test_bad_inputs_are_refused() -> None:
    network = init_network(NetworkSpec(), make_rng(0))
    with pytest.raises(ValueError, match="log_std"):
        GaussianPolicy(network, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        GaussianPolicy(network, [0.0, math.inf])
    policy = GaussianPolicy(network)
    with pytest.raises(ValueError, match="observations"):
        policy.log_prob(np.zeros(7), np.zeros((1, 2)))
    with pytest.raises(ValueError, match="actions"):
        policy.log_prob(np.zeros((2, 7)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="weights"):
        policy.log_prob_gradient(np.zeros((2, 7)), np.zeros((2, 2)), weights=np.ones(3))
    with pytest.raises(ValueError, match="vector"):
        GaussianPolicy.unflatten(NetworkSpec(), np.zeros(434))
    with pytest.raises(ValueError, match="parameter arrays"):
        policy.with_parameters(policy.parameters()[:-1])


# ── squashed noise (limitation L10.6, ADR-135) ──────────────────────────────────────────────


def squash_example() -> GaussianPolicy:
    """The L10.6 Brief's worked example: one action, z = 1 (bias 1, weight 0), sigma 0.5."""
    spec = NetworkSpec(layer_sizes=(1, 1))
    network = Network(spec, [np.zeros((1, 1))], [np.array([1.0])])
    return GaussianPolicy(network, [LN_HALF], squash=True)


def test_squash_worked_example() -> None:
    from neurodrive.learn.rl.gaussian_policy import log_one_minus_tanh_squared

    policy = squash_example()
    obs, u = np.ones((1, 1)), np.array([[1.4]])  # eps = 0.8
    assert math.tanh(1.4) == pytest.approx(0.885352, abs=1e-6)
    assert float(log_one_minus_tanh_squared(1.4)) == pytest.approx(-1.531771, abs=1e-6)
    direct = math.log(1 - math.tanh(1.4) ** 2)
    assert float(log_one_minus_tanh_squared(1.4)) == pytest.approx(direct)
    assert policy.log_prob(obs, u)[0] == pytest.approx(0.985980, abs=1e-6)
    grads = policy.log_prob_gradient(obs, u)
    assert grads.network.biases[0][0] == pytest.approx(1.6)  # d/dz, no tanh slope
    assert grads.log_std[0] == pytest.approx(-0.36)


def test_squashed_log_prob_is_the_change_of_variables_density() -> None:
    """log pi(a) = log N(atanh a; z, sigma) - ln(1 - a^2), written out the long way."""
    policy = squash_example()
    for u in (-2.0, -0.3, 0.0, 0.7, 2.5):
        a = math.tanh(u)
        long_way = gaussian_log_density(u, 1.0, 0.5) - math.log(1 - a * a)
        assert policy.log_prob(np.ones((1, 1)), np.array([[u]]))[0] == pytest.approx(long_way)


def test_squashed_draws_stay_in_range_and_use_the_same_eps() -> None:
    plain = driving_policy(3, (0.0, 0.0))  # sigma 1: plain draws often leave [-1, 1]
    squashed = GaussianPolicy(plain.network, plain.log_std, squash=True)
    obs = make_rng(4).uniform(0, 1, size=(500, 7))
    p, s = plain.sample(obs, make_rng(5)), squashed.sample(obs, make_rng(5))
    assert np.any(np.abs(p.actions) > 1.0)
    assert np.all(np.abs(s.actions) <= 1.0)
    np.testing.assert_array_equal(s.actions, np.tanh(s.draws))
    z = s.trace.weighted_sums[-1]
    eps_plain = (p.actions - p.means) / plain.std
    np.testing.assert_allclose((s.draws - z) / squashed.std, eps_plain, atol=1e-12)
    np.testing.assert_array_equal(s.means, p.means)  # mu = tanh z, the exam's driver
    assert p.draws is p.actions  # the plain path keeps one array, as before


def test_squashed_log_prob_is_finite_where_tanh_saturates() -> None:
    policy = squash_example()
    u = np.array([[-50.0], [-20.0], [20.0], [50.0]])
    assert np.all(np.abs(np.tanh(u)) == 1.0)
    log_probs = policy.log_prob(np.ones((4, 1)), u)
    assert np.all(np.isfinite(log_probs))
    assert np.all(np.isfinite(policy.log_prob_gradient(np.ones((4, 1)), u).flatten()))


@pytest.mark.parametrize(
    ("layer_sizes", "log_std"),
    [((7, 16, 16, 2), (-0.4, -1.1)), ((1, 4, 1), (0.3,))],
)
def test_squashed_gradient_check_every_parameter(
    layer_sizes: tuple[int, ...], log_std: tuple
) -> None:
    spec = NetworkSpec(layer_sizes=layer_sizes)
    policy = GaussianPolicy(init_network(spec, make_rng(11)), log_std, squash=True)
    n = 5
    obs = make_rng(12).uniform(0, 1, size=(n, spec.n_inputs))
    draws = policy.sample(obs, make_rng(13)).draws
    weights = np.array([1.5, -0.7, 2.0, 0.0, -1.2])

    def objective(theta: np.ndarray) -> float:
        p = GaussianPolicy.unflatten(spec, theta, squash=True)
        return float(np.dot(weights, p.log_prob(obs, draws)))

    analytic = policy.log_prob_gradient(obs, draws, weights).flatten()
    numeric = numeric_gradient(objective, policy.flatten())
    assert relative_error(analytic, numeric) < 1e-6


def test_squashed_act_and_parameters_keep_the_flag() -> None:
    base = driving_policy(8)
    policy = GaussianPolicy(base.network, base.log_std, rng=make_rng(9), squash=True)
    obs = make_rng(10).uniform(0, 1, size=(3, 7))
    a = policy.act(obs)
    assert np.all(np.abs(a) <= 1.0)
    np.testing.assert_array_equal(a, np.tanh(policy.last_sample.draws))
    assert policy.with_parameters(policy.parameters()).squash
    assert GaussianPolicy.unflatten(NetworkSpec(), policy.flatten(), squash=True).squash
    exam = GaussianPolicy(base.network, base.log_std, deterministic=True, squash=True)
    np.testing.assert_array_equal(exam.act(obs), MLPPolicy(base.network).act(obs))


def test_squash_needs_a_tanh_output() -> None:
    spec = NetworkSpec(layer_sizes=(2, 1), output_activation="linear")
    with pytest.raises(ValueError, match="tanh output"):
        GaussianPolicy(Network.zeros(spec), squash=True)
