"""Tests for learn/rl/toy_env.py: the one-dimensional corridor, its optimal driver and mini-exam."""

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.world import Status
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy
from neurodrive.learn.rl.returns import discounted_return, returns_to_go
from neurodrive.learn.rl.toy_env import (
    CORRIDOR_V1,
    EVAL_STARTS,
    CentringPolicy,
    Corridor,
    CorridorParams,
    evaluate,
)


class Constant:
    """A policy that always gives the same action."""

    def __init__(self, a: float) -> None:
        self.a = a

    def act(self, observations: np.ndarray) -> np.ndarray:
        return np.full((len(observations), 1), self.a)


class Perturbed:
    """The optimal driver plus a fixed offset per step index (a near-miss of the optimum)."""

    def __init__(self, offsets: np.ndarray) -> None:
        self.offsets, self.t, self.best = offsets, 0, CentringPolicy()

    def act(self, observations: np.ndarray) -> np.ndarray:
        a = self.best.act(observations) + self.offsets[min(self.t, len(self.offsets) - 1)]
        self.t += 1
        return a


def one(start: float, params: CorridorParams = CORRIDOR_V1) -> Corridor:
    corridor = Corridor(1, params)
    corridor.reset(starts=[start])
    return corridor


# ── the Brief's worked example ──────────────────────────────────────────────────────────────


def test_worked_example_step_towards_centre() -> None:
    corridor = one(0.5)
    fb = corridor.step([[-1.0]])
    assert corridor.x[0] == pytest.approx(0.4, abs=1e-12)
    assert fb.reward[0] == pytest.approx(0.84, abs=1e-12)
    assert not fb.terminated[0] and not fb.truncated[0]
    assert corridor.status[0] == Status.RUNNING
    np.testing.assert_allclose(corridor.observe(), [[0.4]], atol=1e-12)


def test_worked_example_crash_step() -> None:
    corridor = one(0.95)
    fb = corridor.step([1.0])
    assert corridor.x[0] == pytest.approx(1.05, abs=1e-12)
    assert fb.reward[0] == pytest.approx(-5.0, abs=1e-12)
    assert fb.terminated[0] and not fb.truncated[0]
    assert corridor.status[0] == Status.CRASHED and corridor.done


def test_worked_example_do_nothing_is_truncated_at_100() -> None:
    result = evaluate(Constant(0.0), starts=[0.5])
    assert result.returns[0] == pytest.approx(75.0, abs=1e-9)
    assert result.lengths[0] == 100 and result.status[0] == Status.TIMEOUT


def test_worked_example_optimal_from_half() -> None:
    result = evaluate(CentringPolicy(), starts=[0.5])
    assert result.returns[0] == pytest.approx(99.70, abs=1e-9)
    assert result.lengths[0] == 100 and result.status[0] == Status.TIMEOUT


def test_worked_example_mini_exam_means() -> None:
    best = evaluate(CentringPolicy())
    np.testing.assert_allclose(
        best.returns, [98.60, 99.45, 99.86, 99.99, 100.0, 99.99, 99.86, 99.45, 98.60], atol=1e-9
    )
    assert best.mean_return == pytest.approx(895.8 / 9, abs=1e-9)  # 99.533
    assert evaluate(Constant(0.0)).mean_return == pytest.approx(100 * (1 - 2.4 / 9), abs=1e-9)


def test_reward_shape_over_positions() -> None:
    """1 at the centre, 0.75 halfway, 0 at or beyond a wall (before the penalty)."""
    for start, a, want in [(0.05, -0.5, 1.0), (0.4, 1.0, 0.75), (-0.4, -1.0, 0.75)]:
        assert one(start).step([a]).reward[0] == pytest.approx(want, abs=1e-12)
    no_penalty = CorridorParams(crash_penalty=0.0)
    assert one(0.95, no_penalty).step([1.0]).reward[0] == 0.0


# ── endings ─────────────────────────────────────────────────────────────────────────────────


def test_every_ending_flagged_once_and_never_both() -> None:
    corridor = Corridor(5)
    corridor.reset(starts=[0.9, -0.9, 0.0, 0.5, -0.3])
    actions = np.array([1.0, -1.0, 0.0, 0.3, -0.1])  # two walls, three that may time out
    term_count, trunc_count = np.zeros(5, int), np.zeros(5, int)
    for _ in range(150):
        fb = corridor.step(actions)
        assert not np.any(fb.terminated & fb.truncated)
        term_count += fb.terminated
        trunc_count += fb.truncated
    np.testing.assert_array_equal(term_count + trunc_count, 1)
    np.testing.assert_array_equal(term_count, (corridor.status == Status.CRASHED).astype(int))
    np.testing.assert_array_equal(trunc_count, (corridor.status == Status.TIMEOUT).astype(int))
    assert corridor.status[0] == Status.CRASHED and corridor.status[1] == Status.CRASHED
    assert corridor.status[2] == Status.TIMEOUT
    assert corridor.steps.max() == 100


def test_ended_corridors_stay_put_and_earn_nothing() -> None:
    corridor = Corridor(2)
    corridor.reset(starts=[0.95, 0.0])
    corridor.step([1.0, 0.0])  # corridor 0 crashes
    x0, steps0 = corridor.x[0], corridor.steps[0]
    for _ in range(5):
        fb = corridor.step([-1.0, 0.0])
        assert fb.reward[0] == 0.0 and not fb.terminated[0] and not fb.truncated[0]
        assert fb.reward[1] == 1.0
    assert corridor.x[0] == x0 and corridor.steps[0] == steps0
    assert not corridor.done


def test_constant_push_to_a_wall_crashes() -> None:
    result = evaluate(Constant(1.0))
    assert np.all(result.status == Status.CRASHED)
    assert np.all(result.lengths <= 19)  # at most 1.8 m to cover at 0.1 m per step (+ rounding)
    assert result.mean_return < 10.0


def test_actions_are_clipped() -> None:
    a, b = one(0.0), one(0.0)
    a.step([7.0])
    b.step([[1.0]])
    assert a.x[0] == b.x[0] == pytest.approx(0.1)


def test_reset_starts_a_fresh_episode() -> None:
    corridor = one(0.95)
    corridor.step([1.0])
    obs = corridor.reset(starts=[-0.2])
    np.testing.assert_allclose(obs, [[-0.2]])
    assert corridor.running.all() and corridor.steps[0] == 0


# ── batch, seeds, drift and push ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("params", [CORRIDOR_V1, CorridorParams(drift=0.3, push_std=0.02)])
def test_batch_equals_single_corridors(params: CorridorParams) -> None:
    starts = np.array([-0.7, -0.1, 0.3, 0.6])
    actions = make_rng(5).uniform(-1.5, 1.5, size=(120, 4))
    noise = make_rng(9).standard_normal((120, 4))  # the pushes, replayed one column at a time

    class Replay:
        def __init__(self, column: slice) -> None:
            self.column, self.t = column, 0

        def standard_normal(self, n: int) -> np.ndarray:
            out = noise[self.t, self.column]
            self.t += 1
            assert out.shape == (n,)
            return out

    batch = Corridor(4, params)
    batch.reset(starts=starts)
    singles = [Corridor(1, params) for _ in range(4)]
    for i, c in enumerate(singles):
        c.reset(starts=starts[i : i + 1])
    batch_rng, single_rngs = Replay(slice(None)), [Replay(slice(i, i + 1)) for i in range(4)]
    for t in range(120):
        fb = batch.step(actions[t], batch_rng)  # type: ignore[arg-type]
        for i, c in enumerate(singles):
            fs = c.step(actions[t, i : i + 1], single_rngs[i])  # type: ignore[arg-type]
            assert fb.reward[i] == fs.reward[0]
            assert fb.terminated[i] == fs.terminated[0] and fb.truncated[i] == fs.truncated[0]
            assert batch.x[i] == c.x[0]


def test_random_starts_are_seeded_and_in_range() -> None:
    a, b, c = Corridor(1000), Corridor(1000), Corridor(1000)
    xa, xb, xc = a.reset(make_rng(3)), b.reset(make_rng(3)), c.reset(make_rng(4))
    np.testing.assert_array_equal(xa, xb)
    assert not np.array_equal(xa, xc)
    assert np.all(np.abs(xa) <= 0.8) and xa.min() < -0.7 and xa.max() > 0.7
    # one draw per corridor, nothing else
    rng, twin = make_rng(3), make_rng(3)
    Corridor(10).reset(rng)
    twin.uniform(-0.8, 0.8, size=10)
    assert rng.bit_generator.state == twin.bit_generator.state


def test_push_draws_n_numbers_every_step() -> None:
    params = CorridorParams(push_std=0.05)
    corridor = Corridor(3, params)
    corridor.reset(starts=[0.95, 0.0, 0.0])
    rng, twin = make_rng(1), make_rng(1)
    for _ in range(10):  # corridor 0 crashes in the first step; the stream still draws 3 a step
        corridor.step([1.0, 0.0, 0.0], rng)
        twin.standard_normal(3)
    assert rng.bit_generator.state == twin.bit_generator.state
    a, b = Corridor(3, params), Corridor(3, params)
    a.reset(starts=[0.0, 0.1, 0.2])
    b.reset(starts=[0.0, 0.1, 0.2])
    a.step([0.0, 0.0, 0.0], make_rng(2))
    b.step([0.0, 0.0, 0.0], make_rng(2))
    np.testing.assert_array_equal(a.x, b.x)
    assert np.all(a.x != [0.0, 0.1, 0.2])


def test_drift_moves_an_idle_car_and_the_optimal_driver_cancels_it() -> None:
    windy = CorridorParams(drift=0.3)
    corridor = one(0.0, windy)
    corridor.step([0.0])
    assert corridor.x[0] == pytest.approx(0.03)
    idle = evaluate(Constant(0.0), windy)
    assert np.all(idle.status == Status.CRASHED)
    best = evaluate(CentringPolicy(windy), windy)
    assert np.all(best.status == Status.TIMEOUT)
    # against the wind it closes only 0.07 m a step (0.13 m with it), so a little below 99.53
    assert 99.4 < best.mean_return < evaluate(CentringPolicy()).mean_return
    corridor = Corridor(9, windy)
    obs = corridor.reset(starts=EVAL_STARTS)
    for _ in range(30):
        corridor.step(CentringPolicy(windy).act(obs))
        obs = corridor.observe()
    np.testing.assert_allclose(corridor.x, 0.0, atol=1e-12)  # all held on the centre line


# ── the optimal driver ──────────────────────────────────────────────────────────────────────


def test_centring_action_values() -> None:
    policy = CentringPolicy()
    np.testing.assert_allclose(
        policy.act(np.array([[0.5], [0.05], [0.0], [-0.03], [-0.9]])),
        [[-1.0], [-0.5], [0.0], [0.3], [1.0]],
        atol=1e-12,
    )
    assert CentringPolicy(CorridorParams(drift=0.3)).act(np.array([[0.0]]))[0, 0] == (
        pytest.approx(-0.3)
    )


def test_centring_beats_every_other_policy_tried() -> None:
    best = evaluate(CentringPolicy()).returns
    for other in (Constant(0.0), Constant(1.0), Constant(-1.0), Constant(0.2)):
        assert np.all(best >= evaluate(other).returns - 1e-12)
    rng = make_rng(11)
    for _ in range(50):
        near = evaluate(Perturbed(rng.normal(0.0, 0.3, size=100))).returns
        assert np.all(best >= near - 1e-12)


# ── it plugs into the rest of Phase 10 ──────────────────────────────────────────────────────


def drive_gaussian(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A [1, 4, 1] Gaussian policy (sigma 0.5) drives 6 random starts; per-step arrays (T, N)."""
    network = init_network(NetworkSpec(layer_sizes=(1, 4, 1)), make_rng(0))
    policy = GaussianPolicy(network, rng=make_rng(seed))
    corridor = Corridor(6)
    obs = corridor.reset(make_rng(seed + 100))
    rewards, terms, truncs, actions = [], [], [], []
    while not corridor.done:
        a = policy.act(obs)
        fb = corridor.step(a)
        rewards.append(fb.reward)
        terms.append(fb.terminated)
        truncs.append(fb.truncated)
        actions.append(a[:, 0])
        obs = corridor.observe()
    return np.array(rewards), np.array(terms), np.array(truncs), np.array(actions)


def test_gaussian_policy_drives_it_reproducibly() -> None:
    first, again, other = drive_gaussian(7), drive_gaussian(7), drive_gaussian(8)
    for x, y in zip(first, again, strict=True):
        np.testing.assert_array_equal(x, y)
    assert not np.array_equal(first[3][:5], other[3][:5])


def test_rewards_feed_returns_to_go() -> None:
    rewards, terms, truncs, _ = drive_gaussian(7)
    g = returns_to_go(rewards, 0.9, terms, truncs)
    for i in range(rewards.shape[1]):
        end = int(np.flatnonzero(terms[:, i] | truncs[:, i])[0])
        assert g[0, i] == pytest.approx(discounted_return(rewards[: end + 1, i], 0.9), abs=1e-12)
        # nothing is earned after a corridor's episode has ended
        assert np.all(rewards[end + 1 :, i] == 0.0)


# ── refusals ────────────────────────────────────────────────────────────────────────────────


def test_refusals() -> None:
    with pytest.raises(RuntimeError, match="reset"):
        Corridor(2).step([0.0, 0.0])
    corridor = Corridor(2)
    with pytest.raises(ValueError, match="generator"):
        corridor.reset()
    with pytest.raises(ValueError, match="2 numbers"):
        corridor.reset(starts=[0.1])
    with pytest.raises(ValueError, match="between the walls"):
        corridor.reset(starts=[0.1, 1.0])
    corridor.reset(starts=[0.1, 0.2])
    with pytest.raises(ValueError, match="shape"):
        corridor.step([0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        corridor.step([np.nan, 0.0])
    pushy = Corridor(1, CorridorParams(push_std=0.1))
    pushy.reset(starts=[0.0])
    with pytest.raises(ValueError, match="generator"):
        pushy.step([0.0])
    with pytest.raises(ValueError):
        Corridor(0)
    with pytest.raises(ValueError, match="shape"):
        CentringPolicy().act(np.zeros((3, 2)))


@pytest.mark.parametrize(
    "bad",
    [
        {"half_width": 0.0},
        {"dt": -0.1},
        {"max_speed": 0.0},
        {"push_std": -1.0},
        {"max_steps": 0},
        {"max_steps": 2.5},
        {"start_range": 1.0},
        {"crash_penalty": -1.0},
        {"drift": float("inf")},
    ],
)
def test_bad_params_are_refused(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        CorridorParams(**bad)  # type: ignore[arg-type]


def test_eval_starts() -> None:
    np.testing.assert_allclose(EVAL_STARTS, np.linspace(-0.8, 0.8, 9), atol=1e-15)
