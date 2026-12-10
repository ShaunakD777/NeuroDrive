"""Tests for learn/rl/reinforce.py: the REINFORCE estimator, its learner, and the corridor check."""

import math
from dataclasses import replace

import numpy as np
import pytest

from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.track import Track
from neurodrive.env.world import Status
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.experiment.runner import Budget, resume, run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy
from neurodrive.learn.rl.reinforce import (
    CORRIDOR_SETTINGS,
    ReinforceLearner,
    ReinforceSettings,
    policy_gradient,
    reinforce_weights,
)
from neurodrive.learn.rl.rollout import CorridorEnv, Rollout, TrackEnv, collect
from neurodrive.learn.rl.toy_env import EVAL_STARTS, evaluate

TRACK = Track.from_json(DEFAULT_TRACKS_DIR / "train_loop_01.json")
BIAS_ONLY = NetworkSpec(layer_sizes=(1, 1), output_activation="linear")


class Mean:
    """Drives a network's output (the deterministic mode, for the corridor's mini-exam)."""

    def __init__(self, network: Network) -> None:
        self.network = network

    def act(self, observations: np.ndarray) -> np.ndarray:
        return forward(self.network, observations).output


def exam_score(learner: ReinforceLearner) -> float:
    return evaluate(Mean(learner.policy.network)).mean_return


def bias_policy(b: float = 0.0, std: float = 0.5) -> GaussianPolicy:
    network = Network(BIAS_ONLY, [np.zeros((1, 1))], [np.array([b])])
    return GaussianPolicy(network, math.log(std))


def hand_rollout(actions, rewards, terminated, truncated, episode) -> Rollout:
    """A rollout written by hand (observations 0, so a bias-only mean ignores them)."""
    actions = np.asarray(actions, dtype=np.float64).reshape(-1, 1)
    rewards = np.asarray(rewards, dtype=np.float64)
    episode = np.asarray(episode, dtype=np.int64)
    m = int(episode.max()) + 1
    return Rollout(
        observations=np.zeros((len(rewards), 1)),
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


# ── the Brief's worked example 1 ────────────────────────────────────────────────────────────

# sigma 0.5, eps 0.4 and 0.6, so a = mu + sigma * eps = 0.2 and 0.3 around mu = 0
CRASH = hand_rollout([0.2, 0.3], [1.0, -5.0], [False, True], [False, False], [0, 0])


def test_worked_example_returns_and_weights() -> None:
    np.testing.assert_allclose(reinforce_weights(CRASH, 0.9), [-3.5, -5.0], atol=1e-12)


def test_worked_example_signals_gradient_and_log_std() -> None:
    policy = bias_policy()
    weights = reinforce_weights(CRASH, 0.9)
    signals = [
        policy.log_prob_gradient(
            CRASH.observations[i : i + 1], CRASH.actions[i : i + 1], weights[i : i + 1]
        ).network.biases[0][0]
        for i in range(2)
    ]
    np.testing.assert_allclose(signals, [-2.8, -6.0], atol=1e-12)
    g = policy_gradient(policy, CRASH, 0.9)
    assert g.network.biases[0][0] == pytest.approx(-8.8, abs=1e-12)
    assert g.network.weights[0][0, 0] == 0.0  # the observation is 0
    assert g.log_std[0] == pytest.approx(6.14, abs=1e-12)


def test_worked_example_one_plain_step() -> None:
    """theta + eta * g_hat with eta 0.01: b 0 -> -0.088, sigma 0.5 -> 0.5317."""
    policy = bias_policy()
    learner = ReinforceLearner(
        ReinforceSettings(spec=BIAS_ONLY, optimizer="sgd", learning_rate=0.01, max_std=1.0),
        CorridorEnv(1, starts=[0.0]),
        make_rng(0),
    )
    learner.policy = policy
    grads = policy_gradient(policy, CRASH, 0.9).as_list()
    new = learner.optimizer.step(policy.parameters(), [-g for g in grads])
    assert new[1][0] == pytest.approx(-0.088, abs=1e-12)
    assert math.exp(new[2][0]) == pytest.approx(
        math.exp(math.log(0.5) + 0.0614), abs=1e-12
    )  # 0.531662


def test_worked_example_contrast_without_the_crash() -> None:
    calm = hand_rollout([0.2, 0.3], [1.0, 1.0], [False, True], [False, False], [0, 0])
    np.testing.assert_allclose(reinforce_weights(calm, 0.9), [1.9, 1.0], atol=1e-12)
    g = policy_gradient(bias_policy(), calm, 0.9)
    assert g.network.biases[0][0] == pytest.approx(1.52 + 1.2, abs=1e-12)
    assert g.log_std[0] == pytest.approx(-2.236, abs=1e-12)


def test_returns_never_leak_between_episodes_and_are_divided_by_m() -> None:
    ro = hand_rollout(
        [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 2.0, 3.0], [False, False, False, True],
        [False, True, False, False], [0, 0, 1, 1],
    )  # fmt: skip
    np.testing.assert_allclose(reinforce_weights(ro, 0.9), [0.95, 0.5, 2.35, 1.5], atol=1e-12)
    np.testing.assert_allclose(
        reinforce_weights(ro, 0.9, "episode"), [0.95, 0.95, 2.35, 2.35], atol=1e-12
    )


# ── the Brief's worked example 2: the estimate averages to the true gradient ────────────────


def test_the_estimate_is_unbiased_on_a_one_step_bandit() -> None:
    """r(a) = -(a - 1)^2, mu = b = 0, sigma = 0.5: dJ/db = 2, dJ/dl = -2 sigma^2 = -0.5."""
    m, sigma = 200_000, 0.5
    eps = make_rng(11).standard_normal(m)
    a = sigma * eps
    r = -((a - 1.0) ** 2)
    ro = hand_rollout(a, r, np.ones(m, bool), np.zeros(m, bool), np.arange(m))
    g = policy_gradient(bias_policy(0.0, sigma), ro, 0.99)
    per_b, per_l = r * eps / sigma, r * (eps**2 - 1.0)  # one estimate per episode
    assert g.network.biases[0][0] == pytest.approx(per_b.mean(), rel=1e-9)
    assert g.log_std[0] == pytest.approx(per_l.mean(), rel=1e-9)
    assert abs(per_b.mean() - 2.0) < 4 * per_b.std() / math.sqrt(m)
    assert abs(per_l.mean() + 0.5) < 4 * per_l.std() / math.sqrt(m)
    assert (per_b < 0).mean() > 0.1  # single estimates often point the wrong way


@pytest.mark.slow  # 400 corridor rollouts
def test_reward_to_go_and_the_whole_episode_form_agree_on_average_but_not_in_spread() -> None:
    """With gamma = 1 both estimate the same gradient; reward-to-go is less noisy."""
    policy = GaussianPolicy(Network.unflatten(NetworkSpec(layer_sizes=(1, 2, 1)), np.array(
        [0.3, -0.5, 0.0, 0.0, -0.4, 0.6, 0.1])), math.log(0.5))  # fmt: skip
    rng, starts = make_rng(0), make_rng(1)
    rtg, ep = [], []
    for _ in range(400):
        ro = collect(policy, CorridorEnv(4), rng, starts)
        rtg.append(policy_gradient(policy, ro, 1.0).flatten())
        ep.append(policy_gradient(policy, ro, 1.0, "episode").flatten())
    rtg, ep = np.array(rtg), np.array(ep)
    se = np.sqrt(rtg.var(0) / len(rtg) + ep.var(0) / len(ep))
    assert np.all(np.abs(rtg.mean(0) - ep.mean(0)) < 4 * se)
    assert ep.var(0).sum() > 1.5 * rtg.var(0).sum()


# ── the learner ─────────────────────────────────────────────────────────────────────────────


def corridor_learner(seed: int = 0, **changes) -> ReinforceLearner:
    return ReinforceLearner(replace(CORRIDOR_SETTINGS, **changes), CorridorEnv(8), make_rng(seed))


def test_a_unit_reports_its_rollout_and_its_budget() -> None:
    learner = corridor_learner(3)
    r = learner.train_unit()
    line = r.extra["episodes"]
    assert len(line["returns"]) == 8 and r.env_steps == sum(line["lengths"])
    assert r.metrics["mean_return"] == pytest.approx(np.mean(line["returns"]), abs=1e-12)
    assert r.metrics["crashed_share"] + r.metrics["timeout_share"] == pytest.approx(1.0)
    assert set(line["status"]) <= {"crashed", "timeout"}
    assert r.metrics["std"] == [0.5] and r.new_best and r.metrics["best_unit"] == 1
    assert r.metrics["entropy"] == pytest.approx(0.5 * math.log(2 * math.pi * math.e * 0.25))
    assert not r.diverged and r.metrics["step_norm"] > 0


def test_the_checkpoint_is_the_network_that_drove_the_units_rollout() -> None:
    learner = corridor_learner(1)
    start = learner.current_networks()[0]
    learner.train_unit()
    assert learner.current_networks()[0].equals(start)  # units 0 and 1 hold the same network
    moved = learner.policy.network
    assert not moved.equals(start)
    learner.train_unit()
    assert learner.current_networks()[0].equals(moved)


def test_the_update_is_ascent_along_g_hat() -> None:
    """With plain SGD the new parameters are exactly theta + eta * g_hat of the unit's rollout."""
    eta = 0.003
    learner = ReinforceLearner(
        replace(CORRIDOR_SETTINGS, optimizer="sgd", learning_rate=eta),
        CorridorEnv(5, starts=EVAL_STARTS[:5]),
        make_rng(2),
    )
    policy = learner.policy
    twin_rng = make_rng(2)  # rebuild the unit's rollout with the same child generators
    from neurodrive.core.rng import child_rng

    ro = collect(policy, CorridorEnv(5, starts=EVAL_STARTS[:5]), child_rng(twin_rng, "actions"))
    g = policy_gradient(policy, ro, CORRIDOR_SETTINGS.gamma).flatten()
    before = policy.flatten()
    learner.train_unit()
    np.testing.assert_allclose(learner.policy.flatten(), before + eta * g, rtol=0, atol=1e-12)


def test_same_seed_same_learning_other_seed_other_learning() -> None:
    a, b, c = corridor_learner(4), corridor_learner(4), corridor_learner(5)
    for _ in range(3):
        ra, rb, rc = a.train_unit(), b.train_unit(), c.train_unit()
    assert ra.metrics == rb.metrics and np.array_equal(a.policy.flatten(), b.policy.flatten())
    assert ra.metrics != rc.metrics


def test_state_and_restore_continue_bit_for_bit() -> None:
    straight = corridor_learner(6)
    for _ in range(4):
        last = straight.train_unit()
    first = corridor_learner(6)
    first.train_unit()
    first.train_unit()
    second = corridor_learner(6)
    second.restore(first.state())
    second.train_unit()
    resumed = second.train_unit()
    assert resumed.metrics == last.metrics and resumed.extra == last.extra
    assert np.array_equal(second.policy.flatten(), straight.policy.flatten())
    assert second.current_networks()[0].equals(straight.current_networks()[0])


def test_a_fixed_sigma_stays_fixed() -> None:
    learner = corridor_learner(0, learn_std=False)
    for _ in range(3):
        learner.train_unit()
    np.testing.assert_array_equal(learner.policy.log_std, [math.log(0.5)])


def test_sigma_is_kept_inside_its_range() -> None:
    learner = corridor_learner(0, min_std=0.5, max_std=0.5)
    r = learner.train_unit()
    assert r.metrics["std_clipped"] and r.metrics["next_std"] == [0.5]
    np.testing.assert_array_equal(learner.policy.std, [0.5])


def test_a_step_that_is_not_finite_is_not_taken() -> None:
    class Broken:
        def step(self, params, grads):
            return [np.full_like(p, np.nan) for p in params]

    learner = corridor_learner(0)
    before = learner.policy.flatten()
    learner.optimizer = Broken()
    r = learner.train_unit()
    assert r.diverged and r.metrics["step_norm"] is None
    assert np.array_equal(learner.policy.flatten(), before)


def test_settings_refusals() -> None:
    for bad in (
        {"gamma": 1.5},
        {"learn_std": 1},
        {"min_std": 0.0},
        {"initial_std": 2.0},
        {"weighting": "baseline"},
        {"optimizer": "lbfgs"},
        {"learning_rate": -1.0},
    ):
        with pytest.raises(ValueError):
            ReinforceSettings(**bad)
    with pytest.raises(ValueError, match="world needs"):
        ReinforceLearner(ReinforceSettings(), CorridorEnv(2), make_rng(0))
    with pytest.raises(ValueError, match="weighting"):
        reinforce_weights(CRASH, 0.9, "baseline")


# ── the sanity check: REINFORCE solves the corridor ─────────────────────────────────────────


@pytest.mark.slow  # 5 seeds x 100 updates of 16 corridors, about 15 s
def test_reinforce_learns_the_corridor_in_every_seed() -> None:
    """From wherever the random [1, 4, 1] network starts, 100 updates of 16 episodes reach a
    deterministic mini-exam score of at least 95 (optimal 99.53), and the two seeds that start
    by steering into the walls climb by more than 70."""
    for seed in range(5):
        learner = ReinforceLearner(CORRIDOR_SETTINGS, CorridorEnv(16), make_rng(seed))
        before = exam_score(learner)
        for _ in range(100):
            learner.train_unit()
        after = exam_score(learner)
        assert after >= 95.0, (seed, before, after)
        if before < 50.0:
            assert after - before > 70.0, (seed, before, after)


@pytest.mark.slow
def test_reinforce_learns_the_corridor_with_a_fixed_sigma() -> None:
    learner = ReinforceLearner(
        replace(CORRIDOR_SETTINGS, learn_std=False), CorridorEnv(16), make_rng(0)
    )
    assert exam_score(learner) < 20.0  # seed 0 starts by steering into a wall
    for _ in range(100):
        learner.train_unit()
    assert exam_score(learner) >= 95.0


# ── through the runner (learner v1) ─────────────────────────────────────────────────────────


@pytest.mark.slow  # trains and resumes a run through the runner
def test_a_failed_run_resumes_exactly_through_the_runner(tmp_path, monkeypatch) -> None:
    def learner() -> ReinforceLearner:
        return ReinforceLearner(CORRIDOR_SETTINGS, CorridorEnv(4), make_rng(5))

    def train(folder) -> RunStore:
        store = RunStore.create(tmp_path / folder, "reinforce", "t", {"seed": 5})
        run(learner(), store, Budget(units=4), exams=False, mirror=False)
        return store

    reference = train("a")
    original = ReinforceLearner.train_unit

    def fails_in_unit_3(self):
        if self.units == 2:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(ReinforceLearner, "train_unit", fails_in_unit_3)
    with pytest.raises(RuntimeError):
        train("b")
    monkeypatch.undo()
    (folder,) = [p for p in (tmp_path / "b").iterdir() if p.is_dir()]
    store = RunStore.open(folder)
    assert store.read_meta()["status"] == "failed"
    assert resume(learner(), store, mirror=False) == "completed"

    def metrics(s: RunStore) -> list[dict]:
        return [{k: v for k, v in m.items() if k != "wall_clock_s"} for m in s.read_metrics()]

    assert metrics(store) == metrics(reference) and len(metrics(store)) == 4
    assert store.read_extra_lines("episodes") == reference.read_extra_lines("episodes")
    for unit in store.checkpoint_units():
        assert store.load_checkpoint(unit).equals(reference.load_checkpoint(unit))


@pytest.mark.slow  # two track updates and their Driving Exams
def test_on_the_track_the_runner_checkpoints_and_examines_the_mean_network(tmp_path) -> None:
    learner = ReinforceLearner(ReinforceSettings(), TrackEnv(TRACK, 4), make_rng(0))
    store = RunStore.create(tmp_path, "reinforce", "t", {"seed": 0})
    assert run(learner, store, Budget(units=2), exams=True, mirror=False) == "completed"
    lines = store.read_metrics()
    episodes = store.read_extra_lines("episodes")
    totals = [m["env_steps_total"] for m in lines]
    assert np.diff([0, *totals]).tolist() == [sum(e["lengths"]) for e in episodes]
    assert store.checkpoint_units() == [0, 1, 2]
    assert store.load_checkpoint(2).equals(learner.current_networks()[0])
    assert (store.path / "exams" / "unit_2.json").is_file()
    assert all(len(m["std"]) == 2 for m in lines)  # sigma per action in every line (ADR-084)
