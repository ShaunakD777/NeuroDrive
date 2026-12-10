"""Tests for learn/rl/actor_critic.py: advantages, the critic, the learner, the corridor check."""

import math
from dataclasses import replace

import numpy as np
import pytest

from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.gradcheck import numeric_gradient, relative_error
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.optim import make_optimizer
from neurodrive.core.rng import make_rng
from neurodrive.env.track import Track
from neurodrive.env.world import Status
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.experiment.runner import Budget, resume, run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.rl.actor_critic import (
    CORRIDOR_AC_SETTINGS,
    ActorCriticLearner,
    ActorCriticSettings,
    advantages,
    critic_loss_gradient,
    critic_values,
    explained_variance,
    value_targets,
)
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy
from neurodrive.learn.rl.reinforce import CORRIDOR_SETTINGS, ReinforceLearner, policy_gradient
from neurodrive.learn.rl.rollout import CorridorEnv, Rollout, TrackEnv, collect
from neurodrive.learn.rl.toy_env import evaluate

TRACK = Track.from_json(DEFAULT_TRACKS_DIR / "train_loop_01.json")
BIAS_ONLY = NetworkSpec(layer_sizes=(1, 1), output_activation="linear")
LINE = NetworkSpec(layer_sizes=(1, 1), output_activation="linear")


class Mean:
    """Drives a network's output (the deterministic mode, for the corridor's mini-exam)."""

    def __init__(self, network: Network) -> None:
        self.network = network

    def act(self, observations: np.ndarray) -> np.ndarray:
        return forward(self.network, observations).output


def bias_policy(b: float = 0.0, std: float = 0.5) -> GaussianPolicy:
    return GaussianPolicy(Network(BIAS_ONLY, [np.zeros((1, 1))], [np.array([b])]), math.log(std))


def hand_rollout(actions, rewards, terminated, truncated, episode, observations=None) -> Rollout:
    """A rollout written by hand (observations 0 unless given)."""
    actions = np.asarray(actions, dtype=np.float64).reshape(-1, 1)
    rewards = np.asarray(rewards, dtype=np.float64)
    episode = np.asarray(episode, dtype=np.int64)
    m = int(episode.max()) + 1
    obs = np.zeros((len(rewards), 1)) if observations is None else np.asarray(observations, float)
    return Rollout(
        observations=obs.reshape(-1, 1),
        actions=actions,
        log_probs=np.zeros(len(rewards)),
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

# sigma 0.5, eps 0.4 and 0.6 around mu = 0; rewards 1, -5 (a crash, terminated)
CRASH = hand_rollout([0.2, 0.3], [1.0, -5.0], [False, True], [False, False], [0, 0])


def test_worked_example_1_advantages_and_the_smaller_push() -> None:
    adv = advantages(CRASH, 0.9, [-2.0, -4.0], [123.0])  # a terminated end ignores V(s_end)
    np.testing.assert_allclose(adv, [-1.5, -1.0], atol=1e-12)
    g = bias_policy().log_prob_gradient(CRASH.observations, CRASH.actions, adv / 1)
    assert g.network.biases[0][0] == pytest.approx(-2.4, abs=1e-12)  # REINFORCE: -8.8
    assert g.log_std[0] == pytest.approx(1.90, abs=1e-12)  # REINFORCE: 6.14
    reinforce = policy_gradient(bias_policy(), CRASH, 0.9)
    assert reinforce.network.biases[0][0] == pytest.approx(-8.8, abs=1e-12)


def test_worked_example_2_one_critic_step() -> None:
    critic = Network(LINE, [np.array([[-2.0]])], [np.array([-2.0])])
    obs, targets = np.array([[0.0], [1.0]]), np.array([-3.5, -5.0])
    np.testing.assert_allclose(critic_values(critic, obs), [-2.0, -4.0])
    loss, grads = critic_loss_gradient(critic, obs, targets)
    assert loss == pytest.approx(1.625, abs=1e-12)
    assert grads.biases[0][0] == pytest.approx(2.5, abs=1e-12)
    assert grads.weights[0][0, 0] == pytest.approx(1.0, abs=1e-12)
    w, b = make_optimizer("sgd", 0.1).step(
        [critic.weights[0], critic.biases[0]], [grads.weights[0], grads.biases[0]]
    )
    stepped = Network(LINE, [w], [b])
    np.testing.assert_allclose(critic_values(stepped, obs), [-2.25, -4.35], atol=1e-12)
    assert critic_loss_gradient(stepped, obs, targets)[0] == pytest.approx(0.9925, abs=1e-12)


def test_worked_example_3_bootstrapping_at_the_time_limit_only() -> None:
    cut = hand_rollout([0.0, 0.0], [1.0, 1.0], [False, False], [False, True], [0, 0])
    np.testing.assert_allclose(value_targets(cut, 0.9, [10.0]), [10.0, 10.0], atol=1e-12)
    np.testing.assert_allclose(value_targets(cut, 0.9, [0.0]), [1.9, 1.0], atol=1e-12)
    ended = hand_rollout([0.0, 0.0], [1.0, 1.0], [False, True], [False, False], [0, 0])
    np.testing.assert_allclose(value_targets(ended, 0.9, [10.0]), [1.9, 1.0], atol=1e-12)


def test_each_episode_bootstraps_only_from_its_own_end() -> None:
    """Episode 0 cut by the clock (V_end 10), episode 1 crashed (its V_end 100 is ignored)."""
    ro = hand_rollout(
        [0.0] * 4, [1.0, 1.0, 2.0, -5.0], [False, False, False, True],
        [False, True, False, False], [0, 0, 1, 1],
    )  # fmt: skip
    g = value_targets(ro, 0.5, [10.0, 100.0])
    np.testing.assert_allclose(g, [1 + 0.5 * 6, 1 + 0.5 * 10, 2 - 2.5, -5.0], atol=1e-12)


@pytest.mark.slow  # 200,000 draws, four baselines
def test_worked_example_4_a_constant_baseline_keeps_the_mean_and_changes_the_spread() -> None:
    """Bandit r(a) = -(a - 1)^2, b = 0, sigma = 0.5: E g = 2 for every c, and
    Var g = 4 (3.9375 + k^2 - 1.5 k) - 4 with k = -1 - c: 21.75, 10.5, 9.5, 191.75."""
    m, sigma = 200_000, 0.5
    eps = make_rng(11).standard_normal(m)
    a = sigma * eps
    r = -((a - 1.0) ** 2)
    ro = hand_rollout(a, r, np.ones(m, bool), np.zeros(m, bool), np.arange(m))
    exact = {0.0: 21.75, -1.25: 10.5, -1.75: 9.5, 5.0: 191.75}
    for c, var in exact.items():
        k = -1.0 - c
        assert 4 * (3.9375 + k * k - 1.5 * k) - 4 == pytest.approx(var)
        adv = advantages(ro, 0.99, np.full(m, c), np.zeros(m))
        per_b = adv * eps / sigma  # one estimate per episode
        g = bias_policy(0.0, sigma).log_prob_gradient(ro.observations, ro.actions, adv / m)
        assert g.network.biases[0][0] == pytest.approx(per_b.mean(), rel=1e-9)
        assert abs(per_b.mean() - 2.0) < 4 * per_b.std() / math.sqrt(m), c
        assert per_b.var() == pytest.approx(var, rel=0.03), c


def test_the_critics_gradient_matches_finite_differences() -> None:
    spec = NetworkSpec(layer_sizes=(7, 5, 4, 1), output_activation="linear")
    critic = init_network(spec, make_rng(2))
    rng = make_rng(3)
    obs, targets = rng.uniform(-1, 1, (12, 7)), rng.normal(0, 2, 12)
    _, grads = critic_loss_gradient(critic, obs, targets)

    def loss(theta: np.ndarray) -> float:
        return critic_loss_gradient(Network.unflatten(spec, theta), obs, targets)[0]

    numeric = numeric_gradient(loss, critic.flatten())
    assert relative_error(grads.flatten(), numeric) < 1e-6


def test_explained_variance() -> None:
    g = np.array([1.0, 2.0, 3.0, 4.0])
    assert explained_variance(g, g) == 1.0
    assert explained_variance(g, np.full(4, 2.5)) == 0.0
    assert explained_variance(g, g + 0.5) == 1.0  # a constant offset is not spread
    assert explained_variance(g, g[::-1]) == pytest.approx(-3.0)
    assert explained_variance(np.ones(3), np.zeros(3)) is None


def test_refusals() -> None:
    with pytest.raises(ValueError, match="values needs"):
        advantages(CRASH, 0.9, [0.0], [0.0])
    with pytest.raises(ValueError, match="final_values"):
        value_targets(CRASH, 0.9, [0.0, 0.0])
    with pytest.raises(ValueError, match="1 value"):
        ActorCriticSettings(critic_spec=NetworkSpec(layer_sizes=(7, 2)))
    with pytest.raises(ValueError, match="1 value"):
        ActorCriticSettings(critic_spec=NetworkSpec(layer_sizes=(1, 1)))
    with pytest.raises(ValueError, match="advantage"):
        ActorCriticSettings(weighting="episode")
    with pytest.raises(ValueError, match="critic_steps"):
        ActorCriticSettings(critic_steps=0)
    with pytest.raises(ValueError):
        ActorCriticSettings(critic_optimizer="newton")
    with pytest.raises(ValueError, match="gamma"):
        ActorCriticSettings(gamma=1.5)


# ── the learner ─────────────────────────────────────────────────────────────────────────────


def ac_learner(seed: int = 0, n: int = 8, **changes) -> ActorCriticLearner:
    settings = replace(CORRIDOR_AC_SETTINGS, **changes)
    return ActorCriticLearner(settings, CorridorEnv(n), make_rng(seed))


def test_the_actor_starts_and_drives_as_reinforce_with_the_same_seed() -> None:
    ac = ac_learner(4)
    rf = ReinforceLearner(CORRIDOR_SETTINGS, CorridorEnv(8), make_rng(4))
    assert ac.current_networks()[0].equals(rf.current_networks()[0])
    a, b = ac.train_unit(), rf.train_unit()
    assert a.extra == b.extra and a.env_steps == b.env_steps
    for key in ("mean_return", "mean_discounted_return", "mean_length", "std", "entropy"):
        assert a.metrics[key] == b.metrics[key]
    assert a.metrics["grad_norm"] != b.metrics["grad_norm"]  # the weights differ
    assert ac.current_networks()[0].equals(rf.current_networks()[0])  # the network that drove


def test_a_unit_judges_with_the_critic_from_before_its_update() -> None:
    learner, twin = ac_learner(5), ac_learner(5)
    judge = learner.critic
    result = learner.train_unit()
    ro = collect(twin.policy, twin.env, twin.action_rng, twin.start_rng, twin.step_rng)
    values, v_end = (
        critic_values(judge, ro.observations),
        critic_values(judge, ro.final_observations),
    )
    adv = advantages(ro, 0.99, values, v_end)
    grads = twin.policy.log_prob_gradient(ro.observations, ro.actions, adv / ro.n_episodes)
    assert result.metrics["mean_advantage"] == float(adv.mean())
    assert result.metrics["mean_value"] == float(values.mean())
    assert result.metrics["grad_norm"] == pytest.approx(float(np.linalg.norm(grads.flatten())))
    assert result.metrics["bootstrapped"] == int(ro.truncated.sum())
    assert np.array_equal(result.arrays["critic"]["theta"], judge.flatten())
    assert not learner.critic.equals(judge)  # then the critic learned
    m = result.metrics
    assert m["value_loss_after"] < m["value_loss"]
    assert m["explained_variance"] == explained_variance(value_targets(ro, 0.99, v_end), values)


def test_same_seed_same_learning_other_seed_other_learning() -> None:
    def thetas(seed: int) -> tuple[np.ndarray, np.ndarray]:
        learner = ac_learner(seed)
        for _ in range(3):
            learner.train_unit()
        return learner.policy.flatten(), learner.critic.flatten()

    a, b, c = thetas(1), thetas(1), thetas(2)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[1], c[1])


def test_state_and_restore_continue_bit_for_bit() -> None:
    straight = ac_learner(6)
    lines = [straight.train_unit().metrics for _ in range(4)]
    first = ac_learner(6)
    for _ in range(2):
        first.train_unit()
    state = first.state()
    second = ac_learner(6)
    second.restore(state)
    later = [second.train_unit().metrics for _ in range(2)]
    assert later == lines[2:]
    assert np.array_equal(second.policy.flatten(), straight.policy.flatten())
    assert np.array_equal(second.critic.flatten(), straight.critic.flatten())


def test_a_step_that_is_not_finite_is_not_taken() -> None:
    learner = ac_learner(0)
    learner.train_unit()
    policy, critic = learner.policy.flatten(), learner.critic.flatten()

    def broken(params, grads):
        return [np.full(np.shape(p), np.nan) for p in params]

    learner.critic_optimizer.step = broken
    result = learner.train_unit()
    assert result.diverged and result.metrics["value_loss_after"] is None
    assert np.array_equal(learner.policy.flatten(), policy)  # neither network changed
    assert np.array_equal(learner.critic.flatten(), critic)


# ── the corridor: the baseline is unbiased and quieter, and the learner solves it ──────────


@pytest.mark.slow  # a fitted critic, then 400 corridor rollouts
def test_on_the_corridor_the_critic_keeps_the_mean_and_cuts_the_spread() -> None:
    """For a fixed policy and a critic fitted on other rollouts, sum A grad log pi / M and
    sum G grad log pi / M (the same bootstrapped G) agree on average; the first is quieter."""
    gamma = 0.9
    learner = ac_learner(0, n=16, gamma=gamma, critic_steps=50)
    policy = learner.policy  # held fixed: only the critic learns below
    rng, starts = make_rng(20), make_rng(21)
    for _ in range(40):
        ro = collect(policy, CorridorEnv(16), rng, starts)
        g = value_targets(ro, gamma, critic_values(learner.critic, ro.final_observations))
        learner.critic, _ = learner._critic_steps(ro.observations, g)
    critic = learner.critic
    plain, based = [], []
    for _ in range(400):
        ro = collect(policy, CorridorEnv(4), rng, starts)
        v, v_end = (
            critic_values(critic, ro.observations),
            critic_values(critic, ro.final_observations),
        )
        g = value_targets(ro, gamma, v_end)
        w = ro.n_episodes
        plain.append(policy.log_prob_gradient(ro.observations, ro.actions, g / w).flatten())
        based.append(policy.log_prob_gradient(ro.observations, ro.actions, (g - v) / w).flatten())
    plain, based = np.array(plain), np.array(based)
    se = np.sqrt(plain.var(0) / len(plain) + based.var(0) / len(based))
    assert np.all(np.abs(plain.mean(0) - based.mean(0)) < 4 * se)
    assert based.var(0).sum() < 0.5 * plain.var(0).sum()


@pytest.mark.slow  # 5 seeds x 100 updates of 16 corridors
def test_the_actor_critic_learns_the_corridor_in_every_seed() -> None:
    """The mini-exam reaches 95 (optimal 99.53) after 100 updates in seeds 0-4, and the critic
    then predicts the returns to a squared error below 1 (returns near 99)."""
    for seed in range(5):
        learner = ac_learner(seed, n=16)
        for _ in range(100):
            m = learner.train_unit().metrics
        score = evaluate(Mean(learner.policy.network)).mean_return
        assert score >= 95.0, (seed, score)
        assert m["value_loss_after"] < 1.0, (seed, m["value_loss_after"])


# ── through the runner (learner v1) ─────────────────────────────────────────────────────────


@pytest.mark.slow  # trains and resumes a run through the runner
def test_a_failed_run_resumes_exactly_through_the_runner(tmp_path, monkeypatch) -> None:
    def learner() -> ActorCriticLearner:
        return ActorCriticLearner(CORRIDOR_AC_SETTINGS, CorridorEnv(4), make_rng(5))

    def train(folder) -> RunStore:
        store = RunStore.create(tmp_path / folder, "actor_critic", "t", {"seed": 5})
        run(learner(), store, Budget(units=4), exams=False, mirror=False)
        return store

    reference = train("a")
    original = ActorCriticLearner.train_unit

    def fails_in_unit_3(self):
        if self.units == 2:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(ActorCriticLearner, "train_unit", fails_in_unit_3)
    with pytest.raises(RuntimeError):
        train("b")
    monkeypatch.undo()
    (folder,) = [p for p in (tmp_path / "b").iterdir() if p.is_dir()]
    store = RunStore.open(folder)
    assert resume(learner(), store, mirror=False) == "completed"

    def metrics(s: RunStore) -> list[dict]:
        return [{k: v for k, v in m.items() if k != "wall_clock_s"} for m in s.read_metrics()]

    assert metrics(store) == metrics(reference) and len(metrics(store)) == 4
    assert store.unit_array_units("critic") == reference.unit_array_units("critic") == [1, 2, 3, 4]
    for unit in (1, 2, 3, 4):
        a = store.load_unit_arrays("critic", unit)["theta"]
        assert np.array_equal(a, reference.load_unit_arrays("critic", unit)["theta"])
    for unit in store.checkpoint_units():
        assert store.load_checkpoint(unit).equals(reference.load_checkpoint(unit))


@pytest.mark.slow  # two track updates and their Driving Exams
def test_on_the_track_the_runner_checkpoints_the_mean_network_and_keeps_the_critic(
    tmp_path,
) -> None:
    learner = ActorCriticLearner(ActorCriticSettings(), TrackEnv(TRACK, 4), make_rng(0))
    critic0 = learner.critic.flatten()
    store = RunStore.create(tmp_path, "actor_critic", "t", {"seed": 0})
    assert run(learner, store, Budget(units=2), exams=True, mirror=False) == "completed"
    assert store.checkpoint_units() == [0, 1, 2]
    assert store.load_checkpoint(2).equals(learner.current_networks()[0])
    assert (store.path / "exams" / "unit_2.json").is_file()
    assert np.array_equal(store.load_unit_arrays("critic", 1)["theta"], critic0)
    lines = store.read_metrics()
    assert all(m["value_loss"] is not None and len(m["std"]) == 2 for m in lines)
