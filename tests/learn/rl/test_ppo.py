"""Tests for learn/rl/ppo.py: GAE, the clipped objective, the learner, the corridor check."""

import math
from dataclasses import replace

import numpy as np
import pytest

from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.gradcheck import numeric_gradient, relative_error
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.track import Track
from neurodrive.env.world import Status
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.experiment.runner import Budget, resume, run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.rl.actor_critic import (
    CORRIDOR_AC_SETTINGS,
    ActorCriticLearner,
    advantages,
    critic_values,
    value_targets,
)
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy
from neurodrive.learn.rl.ppo import (
    CORRIDOR_PPO_SETTINGS,
    PPOLearner,
    PPOSettings,
    approximate_kl,
    clipped_surrogate,
    gae_advantages,
    normalized,
    ppo_gradient,
)
from neurodrive.learn.rl.rollout import CorridorEnv, Rollout, TrackEnv, collect
from neurodrive.learn.rl.toy_env import evaluate

TRACK = Track.from_json(DEFAULT_TRACKS_DIR / "train_loop_01.json")
BIAS_ONLY = NetworkSpec(layer_sizes=(1, 1), output_activation="linear")


class Mean:
    """Drives a network's output (the deterministic mode, for the corridor's mini-exam)."""

    def __init__(self, network: Network) -> None:
        self.network = network

    def act(self, observations: np.ndarray) -> np.ndarray:
        return forward(self.network, observations).output


def bias_policy(b: float = 0.0, std: float = 0.5) -> GaussianPolicy:
    return GaussianPolicy(Network(BIAS_ONLY, [np.zeros((1, 1))], [np.array([b])]), math.log(std))


def hand_rollout(rewards, terminated, truncated, episode) -> Rollout:
    """A rollout written by hand: observations and actions 0."""
    rewards = np.asarray(rewards, dtype=np.float64)
    episode = np.asarray(episode, dtype=np.int64)
    m, r = int(episode.max()) + 1, len(rewards)
    return Rollout(
        observations=np.zeros((r, 1)),
        actions=np.zeros((r, 1)),
        log_probs=np.zeros(r),
        rewards=rewards,
        terminated=np.asarray(terminated, dtype=bool),
        truncated=np.asarray(truncated, dtype=bool),
        episode=episode,
        returns=np.bincount(episode, weights=rewards, minlength=m),
        lengths=np.bincount(episode, minlength=m).astype(np.int64),
        status=np.full(m, Status.CRASHED, dtype=np.int8),
        final_observations=np.zeros((m, 1)),
    )


# ── the Brief's worked examples ─────────────────────────────────────────────────────────────

CRASH = hand_rollout([1.0, -5.0], [False, True], [False, False], [0, 0])
CUT = hand_rollout([1.0, 1.0], [False, False], [False, True], [0, 0])


def test_worked_example_1_gae_on_the_crash_episode() -> None:
    values, v_end = [-2.0, -4.0], [123.0]  # a terminated end ignores V(s_end)
    expected = {0.0: [-0.6, -1.0], 0.5: [-1.05, -1.0], 1.0: [-1.5, -1.0]}
    for lam, adv in expected.items():
        np.testing.assert_allclose(gae_advantages(CRASH, 0.9, lam, values, v_end), adv, atol=1e-12)
    targets = gae_advantages(CRASH, 0.9, 0.5, values, v_end) + values
    np.testing.assert_allclose(targets, [-3.05, -5.0], atol=1e-12)
    np.testing.assert_allclose(
        gae_advantages(CRASH, 0.9, 1.0, values, v_end), advantages(CRASH, 0.9, values, v_end)
    )


def test_worked_example_2_gae_at_the_time_limit() -> None:
    values, v_end = [3.0, 5.0], [10.0]
    expected = {0.0: [2.5, 5.0], 0.5: [4.75, 5.0], 1.0: [7.0, 5.0]}
    for lam, adv in expected.items():
        np.testing.assert_allclose(gae_advantages(CUT, 0.9, lam, values, v_end), adv, atol=1e-12)
    full = gae_advantages(CUT, 0.9, 1.0, values, v_end) + values
    np.testing.assert_allclose(full, [10.0, 10.0], atol=1e-12)
    np.testing.assert_allclose(full, value_targets(CUT, 0.9, v_end), atol=1e-12)
    np.testing.assert_allclose(
        gae_advantages(CUT, 0.9, 0.5, values, v_end) + values, [7.75, 10.0], atol=1e-12
    )


def test_advantages_never_cross_episodes() -> None:
    """Episode 0 (cut by the clock) keeps its advantages whatever episode 1 holds."""
    first = hand_rollout(
        [1.0, 1.0, 2.0, -5.0], [False, False, False, True], [False, True, False, False],
        [0, 0, 1, 1],
    )  # fmt: skip
    other = hand_rollout(
        [1.0, 1.0, 70.0, 9.0], [False, False, False, False], [False, True, False, True],
        [0, 0, 1, 1],
    )  # fmt: skip
    a = gae_advantages(first, 0.9, 0.8, [3.0, 5.0, 1.0, 2.0], [10.0, 0.0])
    b = gae_advantages(other, 0.9, 0.8, [3.0, 5.0, -40.0, 8.0], [10.0, 50.0])
    np.testing.assert_allclose(a[:2], b[:2], atol=1e-12)
    np.testing.assert_allclose(a[:2], [2.5 + 0.72 * 5.0, 5.0], atol=1e-12)


def test_lambda_one_is_the_actor_critics_advantage_and_zero_the_td_error() -> None:
    gamma = 0.97
    critic = init_network(
        NetworkSpec(layer_sizes=(1, 6, 1), output_activation="linear"), make_rng(1)
    )
    policy = GaussianPolicy(init_network(NetworkSpec(layer_sizes=(1, 4, 1)), make_rng(2)), 0.0)
    env = CorridorEnv(6)  # sigma 1: some corridors crash, the others time out
    ro = collect(policy, env, make_rng(3), make_rng(4))
    assert ro.terminated.any() and ro.truncated.any()
    v, v_end = critic_values(critic, ro.observations), critic_values(critic, ro.final_observations)
    np.testing.assert_allclose(
        gae_advantages(ro, gamma, 1.0, v, v_end), advantages(ro, gamma, v, v_end), atol=1e-9
    )
    td = gae_advantages(ro, gamma, 0.0, v, v_end)
    last = ro.first_rows + ro.lengths - 1
    following = np.append(v[1:], 0.0)
    following[last] = np.where(ro.terminated[last], 0.0, v_end)
    np.testing.assert_allclose(td, ro.rewards + gamma * following - v, atol=1e-12)


# one action, sigma 0.5: the policy that drove had mu 0, the trained one has mu 0.1
CLIP_ACTIONS = np.array([[1.0], [-1.0], [0.25], [-1.0]])
CLIP_ADV = np.array([2.0, 1.0, -1.0, -1.0])
CLIP_OBS = np.zeros((4, 1))


def test_worked_example_3_the_clip() -> None:
    old = bias_policy(0.0).log_prob(CLIP_OBS, CLIP_ACTIONS)
    step = ppo_gradient(bias_policy(0.1), CLIP_OBS, CLIP_ACTIONS, old, CLIP_ADV, 0.2)
    np.testing.assert_allclose(np.log(step.ratios), [0.38, -0.42, 0.08, -0.42], atol=1e-12)
    np.testing.assert_allclose(step.ratios, [1.4623, 0.6570, 1.0833, 0.6570], atol=1e-4)
    assert step.surrogate.value == pytest.approx(0.2934, abs=1e-4)
    assert step.surrogate.active.tolist() == [False, True, True, False]
    assert step.surrogate.clip_fraction == 0.5
    assert step.gradients.network.biases[0][0] == pytest.approx(-0.8852, abs=1e-4)
    assert step.objective == step.surrogate.value  # no entropy bonus
    new = bias_policy(0.1).log_prob(CLIP_OBS, CLIP_ACTIONS)
    assert approximate_kl(old, new) == pytest.approx(0.0599, abs=1e-4)
    assert approximate_kl(old, old) == 0.0


def test_worked_example_4_the_entropy_bonus_adds_c_to_each_log_sigma() -> None:
    old = bias_policy(0.0).log_prob(CLIP_OBS, CLIP_ACTIONS)
    plain = ppo_gradient(bias_policy(0.1), CLIP_OBS, CLIP_ACTIONS, old, CLIP_ADV, 0.2)
    bonus = ppo_gradient(bias_policy(0.1), CLIP_OBS, CLIP_ACTIONS, old, CLIP_ADV, 0.2, 0.01)
    assert bonus.gradients.log_std[0] == plain.gradients.log_std[0] + 0.01
    assert np.array_equal(bonus.gradients.network.flatten(), plain.gradients.network.flatten())
    assert bonus.objective == pytest.approx(plain.objective + 0.01 * bias_policy(0.1).entropy())


def test_rows_clipped_in_the_improving_direction_give_nothing() -> None:
    old = bias_policy(0.0).log_prob(CLIP_OBS, CLIP_ACTIONS)
    a = ppo_gradient(bias_policy(0.1), CLIP_OBS, CLIP_ACTIONS, old, CLIP_ADV, 0.2)
    louder = CLIP_ADV * np.array([50.0, 1.0, 1.0, 50.0])  # rows 1 and 4 are clipped
    b = ppo_gradient(bias_policy(0.1), CLIP_OBS, CLIP_ACTIONS, old, louder, 0.2)
    assert np.array_equal(a.gradients.flatten(), b.gradients.flatten())
    s = clipped_surrogate([0.5, 1.5, 0.5, 1.5], [1.0, 1.0, -1.0, -1.0], 0.2)
    assert s.active.tolist() == [True, False, False, True]  # the pessimistic min


def test_at_ratio_one_it_is_the_advantage_weighted_policy_gradient() -> None:
    policy = GaussianPolicy(init_network(NetworkSpec(layer_sizes=(3, 5, 2)), make_rng(7)), -0.5)
    rng = make_rng(8)
    obs = rng.uniform(-1, 1, (9, 3))
    sample = policy.sample(obs, rng)
    adv = rng.normal(0, 1, 9)
    step = ppo_gradient(policy, obs, sample.actions, sample.log_probs, adv, 0.2)
    np.testing.assert_allclose(step.ratios, 1.0, atol=1e-12)
    expected = policy.log_prob_gradient(obs, sample.actions, adv / 9).flatten()
    np.testing.assert_allclose(step.gradients.flatten(), expected, atol=1e-12)
    assert step.surrogate.value == pytest.approx(adv.mean())


def test_the_gradient_matches_finite_differences() -> None:
    """L_clip + c_H H over every parameter of a [3, 5, 2] policy, away from the clip's corners."""
    spec = NetworkSpec(layer_sizes=(3, 5, 2))
    old_policy = GaussianPolicy(init_network(spec, make_rng(9)), np.array([-0.4, -0.9]))
    rng = make_rng(10)
    obs = rng.uniform(-1, 1, (16, 3))
    sample = old_policy.sample(obs, rng)
    moved = old_policy.flatten() + rng.normal(0, 0.15, old_policy.n_parameters)
    policy = GaussianPolicy.unflatten(spec, moved)
    adv = rng.normal(0, 1, 16)
    clip, c = 0.2, 0.03
    step = ppo_gradient(policy, obs, sample.actions, sample.log_probs, adv, clip, c)
    corners = np.abs(np.abs(step.ratios - 1.0) - clip)
    assert corners.min() > 1e-3 and 0.0 < step.surrogate.clip_fraction < 1.0

    def objective(theta: np.ndarray) -> float:
        p = GaussianPolicy.unflatten(spec, theta)
        return ppo_gradient(p, obs, sample.actions, sample.log_probs, adv, clip, c).objective

    numeric = numeric_gradient(objective, moved)
    assert relative_error(step.gradients.flatten(), numeric) < 1e-6


def test_normalized() -> None:
    np.testing.assert_allclose(normalized([1.0, 3.0]), [-1.0, 1.0])
    assert normalized([2.0, 2.0]).tolist() == [0.0, 0.0]


def test_refusals() -> None:
    with pytest.raises(ValueError, match="values needs"):
        gae_advantages(CRASH, 0.9, 0.5, [0.0], [0.0])
    with pytest.raises(ValueError, match="final_values"):
        gae_advantages(CRASH, 0.9, 0.5, [0.0, 0.0], [0.0, 0.0])
    with pytest.raises(ValueError, match="lambda"):
        gae_advantages(CRASH, 0.9, 1.5, [0.0, 0.0], [0.0])
    for bad in (
        {"gae_lambda": -0.1},
        {"clip_epsilon": 0.0},
        {"clip_epsilon": math.nan},
        {"epochs": 0},
        {"epochs": True},
        {"minibatches": 2.5},
        {"entropy_coef": -0.01},
        {"entropy_coef": math.inf},
        {"normalize_advantages": 1},
        {"weighting": "episode"},
        {"critic_steps": 0},
    ):
        with pytest.raises(ValueError):
            PPOSettings(**bad)


# ── the learner ─────────────────────────────────────────────────────────────────────────────


def ppo_learner(seed: int = 0, n: int = 8, **changes) -> PPOLearner:
    return PPOLearner(replace(CORRIDOR_PPO_SETTINGS, **changes), CorridorEnv(n), make_rng(seed))


def test_ppo_starts_and_drives_as_the_actor_critic_with_the_same_seed() -> None:
    ppo = ppo_learner(4)
    ac = ActorCriticLearner(CORRIDOR_AC_SETTINGS, CorridorEnv(8), make_rng(4))
    assert ppo.current_networks()[0].equals(ac.current_networks()[0])
    assert ppo.critic.equals(ac.critic)
    a, b = ppo.train_unit(), ac.train_unit()
    assert a.extra == b.extra and a.env_steps == b.env_steps
    for key in ("mean_return", "mean_length", "std", "entropy", "mean_value", "bootstrapped"):
        assert a.metrics[key] == b.metrics[key]
    assert np.array_equal(a.arrays["critic"]["theta"], b.arrays["critic"]["theta"])


def test_a_unit_judges_with_the_critic_from_before_its_update() -> None:
    learner, twin = ppo_learner(5), ppo_learner(5)
    judge = learner.critic
    result = learner.train_unit()
    ro = collect(twin.policy, twin.env, twin.action_rng, twin.start_rng, twin.step_rng)
    v, v_end = critic_values(judge, ro.observations), critic_values(judge, ro.final_observations)
    adv = gae_advantages(ro, 0.99, 0.95, v, v_end)
    adv_hat = normalized(adv)
    start = ppo_gradient(twin.policy, ro.observations, ro.actions, ro.log_probs, adv_hat, 0.2)
    m = result.metrics
    assert m["mean_advantage"] == float(adv.mean())
    assert m["grad_norm"] == pytest.approx(float(np.linalg.norm(start.gradients.flatten())))
    assert m["mean_target"] == pytest.approx(float((adv + v).mean()))
    assert np.array_equal(result.arrays["critic"]["theta"], judge.flatten())
    assert m["minibatch_steps"] == 10 * 32 and m["approx_kl"] > 0.0
    assert m["value_loss_after"] < m["value_loss"]
    assert not learner.critic.equals(judge)
    assert not learner.policy.network.equals(twin.policy.network)


def test_the_clip_keeps_one_update_close() -> None:
    """At a large eta, 10 epochs on one rollout move the policy less with the clip than without."""
    kl = {}
    for clip in (0.2, 1e6):
        learner = ppo_learner(3, n=16, learning_rate=0.03, clip_epsilon=clip)
        kl[clip] = learner.train_unit().metrics["approx_kl"]
    assert kl[0.2] < 0.5 * kl[1e6], kl


def test_same_seed_same_learning_other_seed_other_learning() -> None:
    def thetas(seed: int) -> tuple[np.ndarray, np.ndarray]:
        learner = ppo_learner(seed)
        for _ in range(3):
            learner.train_unit()
        return learner.policy.flatten(), learner.critic.flatten()

    a, b, c = thetas(1), thetas(1), thetas(2)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[0], c[0])


def test_the_minibatches_come_from_their_own_generator() -> None:
    """Same seed, other shuffles: the rollout of unit 1 is the same, the update is not."""
    a, b = ppo_learner(2), ppo_learner(2)
    b.minibatch_rng = make_rng(99)
    ra, rb = a.train_unit(), b.train_unit()
    assert ra.extra == rb.extra
    assert not np.array_equal(a.policy.flatten(), b.policy.flatten())


def test_state_and_restore_continue_bit_for_bit() -> None:
    straight = ppo_learner(6)
    lines = [straight.train_unit().metrics for _ in range(4)]
    first = ppo_learner(6)
    for _ in range(2):
        first.train_unit()
    state = first.state()
    second = ppo_learner(6)
    second.restore(state)
    later = [second.train_unit().metrics for _ in range(2)]
    assert later == lines[2:]
    assert np.array_equal(second.policy.flatten(), straight.policy.flatten())
    assert np.array_equal(second.critic.flatten(), straight.critic.flatten())


def test_a_step_that_is_not_finite_changes_nothing() -> None:
    learner = ppo_learner(0)
    learner.train_unit()
    policy, critic, t = learner.policy.flatten(), learner.critic.flatten(), learner.optimizer.t

    def broken(params, grads):
        return [np.full(np.shape(p), np.nan) for p in params]

    learner.critic_optimizer.step = broken
    result = learner.train_unit()
    m = result.metrics
    assert result.diverged and m["value_loss_after"] is None and m["approx_kl"] is None
    assert np.array_equal(learner.policy.flatten(), policy)  # neither network changed
    assert np.array_equal(learner.critic.flatten(), critic)
    assert learner.optimizer.t == t  # nor the actor's optimizer, which had stepped 320 times


# ── the corridor ────────────────────────────────────────────────────────────────────────────


@pytest.mark.slow  # 5 seeds x 100 updates of 16 corridors
def test_ppo_learns_the_corridor_in_every_seed() -> None:
    """The mini-exam reaches 95 (optimal 99.53) after 100 updates in seeds 0-4."""
    for seed in range(5):
        learner = ppo_learner(seed, n=16)
        for _ in range(100):
            learner.train_unit()
        score = evaluate(Mean(learner.policy.network)).mean_return
        assert score >= 95.0, (seed, score)


@pytest.mark.slow  # 5 seeds x 100 updates of 16 corridors
def test_squashed_ppo_still_learns_the_corridor() -> None:
    """L10.6: with the noise before the tanh the corridor is still solved in seeds 0-4."""
    for seed in range(5):
        learner = ppo_learner(seed, n=16, squash=True)
        for _ in range(100):
            result = learner.train_unit()
        assert 0.0 <= result.metrics["saturated_share"] <= 1.0
        score = evaluate(Mean(learner.policy.network)).mean_return
        assert score >= 95.0, (seed, score)


def test_squash_starts_from_the_same_networks_and_restores_bit_for_bit() -> None:
    plain, squashed = ppo_learner(6), ppo_learner(6, squash=True)
    assert plain.current_networks()[0].equals(squashed.current_networks()[0])
    assert plain.critic.equals(squashed.critic)
    assert "saturated_share" not in plain.train_unit().metrics  # old lines keep their keys
    lines = [squashed.train_unit().metrics for _ in range(3)]
    again = ppo_learner(6, squash=True)
    again.train_unit()
    state = again.state()
    other = ppo_learner(6, squash=True)
    other.restore(state)
    assert other.policy.squash
    assert [other.train_unit().metrics for _ in range(2)] == lines[1:]


def test_squash_refuses_a_linear_output() -> None:
    with pytest.raises(ValueError, match="tanh"):
        PPOSettings(squash=True, spec=BIAS_ONLY)


# ── through the runner (learner v1) ─────────────────────────────────────────────────────────


@pytest.mark.slow  # trains and resumes a run through the runner
def test_a_failed_run_resumes_exactly_through_the_runner(tmp_path, monkeypatch) -> None:
    def learner() -> PPOLearner:
        return PPOLearner(CORRIDOR_PPO_SETTINGS, CorridorEnv(4), make_rng(5))

    def train(folder) -> RunStore:
        store = RunStore.create(tmp_path / folder, "ppo", "t", {"seed": 5})
        run(learner(), store, Budget(units=4), exams=False, mirror=False)
        return store

    reference = train("a")
    original = PPOLearner.train_unit

    def fails_in_unit_3(self):
        if self.units == 2:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(PPOLearner, "train_unit", fails_in_unit_3)
    with pytest.raises(RuntimeError):
        train("b")
    monkeypatch.undo()
    (folder,) = [p for p in (tmp_path / "b").iterdir() if p.is_dir()]
    store = RunStore.open(folder)
    assert resume(learner(), store, mirror=False) == "completed"

    def metrics(s: RunStore) -> list[dict]:
        return [{k: v for k, v in m.items() if k != "wall_clock_s"} for m in s.read_metrics()]

    assert metrics(store) == metrics(reference) and len(metrics(store)) == 4
    assert store.unit_array_units("critic") == [1, 2, 3, 4]
    for unit in (1, 2, 3, 4):
        a = store.load_unit_arrays("critic", unit)["theta"]
        assert np.array_equal(a, reference.load_unit_arrays("critic", unit)["theta"])
    for unit in store.checkpoint_units():
        assert store.load_checkpoint(unit).equals(reference.load_checkpoint(unit))


@pytest.mark.slow  # two track updates and their Driving Exams
def test_on_the_track_the_runner_checkpoints_the_mean_network(tmp_path) -> None:
    learner = PPOLearner(PPOSettings(), TrackEnv(TRACK, 4), make_rng(0))
    critic0 = learner.critic.flatten()
    store = RunStore.create(tmp_path, "ppo", "t", {"seed": 0})
    assert run(learner, store, Budget(units=2), exams=True, mirror=False) == "completed"
    assert store.checkpoint_units() == [0, 1, 2]
    assert store.load_checkpoint(2).equals(learner.current_networks()[0])
    assert (store.path / "exams" / "unit_2.json").is_file()
    assert np.array_equal(store.load_unit_arrays("critic", 1)["theta"], critic0)
    lines = store.read_metrics()
    assert all(m["approx_kl"] is not None and len(m["std"]) == 2 for m in lines)
