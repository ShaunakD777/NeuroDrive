"""Tests for learn/rl/rollout.py: the corridor and track worlds as RL environments, and collect."""

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.feedback import step_with_feedback
from neurodrive.env.sensors import build_observation, edge_grid
from neurodrive.env.track import Track
from neurodrive.env.world import Status, World, WorldConfig
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, exam_starts
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy
from neurodrive.learn.rl.rollout import CorridorEnv, TrackEnv, collect
from neurodrive.learn.rl.toy_env import EVAL_STARTS, Corridor, CorridorParams

TRACK = Track.from_json(DEFAULT_TRACKS_DIR / "train_loop_01.json")
HELD_OUT = Track.from_json(DEFAULT_TRACKS_DIR / "hairpins_01.json")


def corridor_policy(seed: int = 0, std: float = 0.5) -> GaussianPolicy:
    network = init_network(NetworkSpec(layer_sizes=(1, 4, 1)), make_rng(seed))
    return GaussianPolicy(network, np.log(std))


def track_policy(seed: int = 0) -> GaussianPolicy:
    return GaussianPolicy(init_network(NetworkSpec(), make_rng(seed)), np.log(0.5))


def rows_of(rollout, car: int) -> slice:
    first = rollout.first_rows[car]
    return slice(first, first + rollout.lengths[car])


# ── the rows ────────────────────────────────────────────────────────────────────────────────


def test_rows_are_grouped_by_car_and_each_episode_ends_on_its_last_row() -> None:
    env = CorridorEnv(9, starts=EVAL_STARTS)
    ro = collect(corridor_policy(3), env, make_rng(1))
    assert ro.n_episodes == 9 and ro.n_rows == ro.lengths.sum()
    assert np.array_equal(ro.episode, np.repeat(np.arange(9), ro.lengths))
    ended = ro.terminated | ro.truncated
    for car in range(9):
        rows = rows_of(ro, car)
        assert ended[rows][-1] and not ended[rows][:-1].any()  # one ending, on the last row
        assert ro.terminated[rows][-1] == (ro.status[car] == Status.CRASHED)
        assert ro.truncated[rows][-1] == (ro.status[car] == Status.TIMEOUT)
    assert not (ro.terminated & ro.truncated).any()
    assert ro.lengths.max() <= 100
    np.testing.assert_array_equal(ro.returns, np.bincount(ro.episode, weights=ro.rewards))
    assert ro.observations.shape == (ro.n_rows, 1) and ro.actions.shape == (ro.n_rows, 1)


def test_corridor_final_observations_are_the_states_after_the_last_step() -> None:
    """x / W after each car's last move: past a wall for a crash, inside for a timeout."""
    env = CorridorEnv(9, starts=EVAL_STARTS)
    ro = collect(corridor_policy(3), env, make_rng(1))
    np.testing.assert_array_equal(ro.final_observations, env.observe())
    p = env.params
    for car in range(9):
        last = ro.first_rows[car] + ro.lengths[car] - 1
        move = p.dt * p.max_speed * np.clip(ro.actions[last, 0], -1.0, 1.0) / p.half_width
        assert ro.final_observations[car, 0] == pytest.approx(ro.observations[last, 0] + move)
        crashed = ro.status[car] == Status.CRASHED
        assert (abs(ro.final_observations[car, 0]) >= 1.0) == crashed
    assert (ro.status == Status.TIMEOUT).any() and (ro.status == Status.CRASHED).any()


def test_replaying_each_cars_actions_alone_gives_its_rows_bit_for_bit() -> None:
    """Batch = single, and no running step is missing or out of order."""
    env = CorridorEnv(9, starts=EVAL_STARTS)
    ro = collect(corridor_policy(2), env, make_rng(4))
    for car, start in enumerate(EVAL_STARTS):
        rows = rows_of(ro, car)
        single = Corridor(1)
        obs = single.reset(starts=[start])
        for obs_row, action, reward in zip(
            ro.observations[rows], ro.actions[rows], ro.rewards[rows], strict=True
        ):
            assert np.array_equal(obs[0], obs_row)
            fb = single.step(action[None, :])
            assert fb.reward[0] == reward
            obs = single.observe()
        assert single.done and single.status[0] == ro.status[car]


def test_rows_keep_the_drawn_action_and_its_log_prob() -> None:
    """The action as drawn, a = mu + sigma * eps (the world clips its own copy), and its log pi."""
    policy = corridor_policy(1, std=1.0)
    starts = EVAL_STARTS[:5]
    ro = collect(policy, CorridorEnv(5, starts=starts), make_rng(0))
    np.testing.assert_allclose(
        ro.log_probs, policy.log_prob(ro.observations, ro.actions), rtol=0, atol=1e-12
    )
    assert (np.abs(ro.actions) > 1.0).any()  # sigma 1: some draws lie beyond the clip
    eps = make_rng(0).standard_normal((ro.lengths.max(), 5, 1))  # the same draws, step by step
    t = np.arange(ro.n_rows) - np.repeat(ro.first_rows, ro.lengths)
    means, _ = policy.mean(ro.observations)
    np.testing.assert_array_equal(ro.actions, means + 1.0 * eps[t, ro.episode])


def test_squashed_rows_keep_the_draws_and_the_world_gets_their_tanh() -> None:
    """L10.6: the rows keep u = z + sigma * eps (the same eps), the corridor moves by tanh(u)."""
    plain = corridor_policy(1, std=1.0)
    policy = GaussianPolicy(plain.network, plain.log_std, squash=True)
    starts = EVAL_STARTS[:5]
    ro = collect(policy, CorridorEnv(5, starts=starts), make_rng(0))
    np.testing.assert_allclose(
        ro.log_probs, policy.log_prob(ro.observations, ro.actions), rtol=0, atol=1e-12
    )
    eps = make_rng(0).standard_normal((ro.lengths.max(), 5, 1))
    t = np.arange(ro.n_rows) - np.repeat(ro.first_rows, ro.lengths)
    _, trace = policy.mean(ro.observations)
    np.testing.assert_array_equal(ro.actions, trace.weighted_sums[-1] + 1.0 * eps[t, ro.episode])
    assert (np.abs(ro.actions) > 1.0).any()  # draws beyond 1 ...
    seen: list[np.ndarray] = []
    env = CorridorEnv(5, starts=starts)
    step = env.step
    env.step = lambda a, rng=None: (seen.append(np.asarray(a)), step(a, rng))[1]  # type: ignore[method-assign]
    collect(policy, env, make_rng(0))
    world_actions = np.concatenate(seen)
    assert np.all(np.abs(world_actions) <= 1.0)  # ... but the world never gets one


def test_collect_is_seeded_and_draws_every_cars_action_every_step() -> None:
    policy = corridor_policy(0)
    a = collect(policy, CorridorEnv(6), make_rng(1), make_rng(2))
    b = collect(policy, CorridorEnv(6), make_rng(1), make_rng(2))
    for field in ("observations", "actions", "rewards", "terminated", "truncated", "episode"):
        assert np.array_equal(getattr(a, field), getattr(b, field))
    c = collect(policy, CorridorEnv(6), make_rng(9), make_rng(2))
    assert not np.array_equal(a.actions[:6], c.actions[:6]) or a.n_rows != c.n_rows
    # the start generator: 6 uniform draws per reset, nothing else
    starts = make_rng(2).uniform(-0.8, 0.8, size=6)
    np.testing.assert_allclose(a.observations[a.first_rows, 0], starts, atol=1e-15)
    # the action generator: N x A standard normals in every step, whoever is still running
    used, twin = make_rng(1), make_rng(1)
    collect(policy, CorridorEnv(6), used, make_rng(2))
    for _ in range(a.lengths.max()):
        twin.standard_normal((6, 1))
    assert used.bit_generator.state == twin.bit_generator.state


def test_the_corridor_push_comes_from_the_step_generator() -> None:
    params = CorridorParams(push_std=0.02)
    policy = corridor_policy(0)
    env = lambda: CorridorEnv(4, params, starts=[0.0, 0.1, -0.1, 0.5])  # noqa: E731
    a = collect(policy, env(), make_rng(1), step_rng=make_rng(5))
    b = collect(policy, env(), make_rng(1), step_rng=make_rng(5))
    c = collect(policy, env(), make_rng(1), step_rng=make_rng(6))
    assert np.array_equal(a.rewards, b.rewards) and not np.array_equal(a.rewards, c.rewards)
    with pytest.raises(ValueError, match="generator"):
        collect(policy, env(), make_rng(1))


def test_a_policy_of_the_wrong_size_is_refused() -> None:
    with pytest.raises(ValueError, match="world needs"):
        collect(track_policy(), CorridorEnv(2), make_rng(0), make_rng(0))


# ── the track ───────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def track_rollout():
    s0, lateral = exam_starts(TRACK.length)
    env = TrackEnv(TRACK, 10, starts=(s0, lateral))
    return collect(track_policy(1), env, make_rng(3)), (s0, lateral)


def test_track_rows_replay_through_step_with_feedback(track_rollout) -> None:
    ro, (s0, lateral) = track_rollout
    world = World(TRACK, WorldConfig.for_track(TRACK, 2))
    world.reset(s0=s0, lateral=lateral)
    actions = np.zeros((10, 2))
    rewards, done_at = [[] for _ in range(10)], np.zeros(10, dtype=int)
    t = 0
    while not world.done:
        for car in np.flatnonzero(world.running):
            actions[car] = np.clip(ro.actions[ro.first_rows[car] + t], -1.0, 1.0)
        running = world.running.copy()
        fb = step_with_feedback(world, actions[:, 0], actions[:, 1])
        for car in np.flatnonzero(running):
            rewards[car].append(fb.reward[car])
        t += 1
        done_at[running & ~world.running] = t
    np.testing.assert_array_equal(done_at, ro.lengths)
    np.testing.assert_array_equal(world.status, ro.status)
    np.testing.assert_array_equal(np.concatenate(rewards), ro.rewards)
    # reward v1 over a drive: 0.1 * progress - 5 * crashed (ADR-083)
    crashed = ro.status == Status.CRASHED
    np.testing.assert_allclose(ro.returns, 0.1 * world.progress - 5.0 * crashed, atol=1e-9)
    # each car's final observation is built where it stopped (stopped cars stay frozen)
    c = world.cars
    final = build_observation(
        edge_grid(TRACK), c.x, c.y, c.psi, c.v, world.road_heading, world.params.v_max
    )
    np.testing.assert_allclose(ro.final_observations, final, rtol=0, atol=1e-12)
    last_rows = ro.observations[ro.first_rows + ro.lengths - 1]
    assert not np.array_equal(ro.final_observations, last_rows)  # the state after, not before


def test_track_rows_are_whole_episodes(track_rollout) -> None:
    ro, _ = track_rollout
    assert ro.observations.shape == (ro.n_rows, 7) and ro.actions.shape == (ro.n_rows, 2)
    ended = ro.terminated | ro.truncated
    assert ended.sum() == 10 and np.array_equal(
        np.flatnonzero(ended), ro.first_rows + ro.lengths - 1
    )
    stopped = np.isin(ro.status, (Status.CRASHED, Status.FINISHED, Status.STALLED))
    assert np.array_equal(ro.terminated[ended], stopped)


def test_random_track_starts_are_seeded() -> None:
    env = TrackEnv(TRACK, 3)
    a, b = env.reset(make_rng(7)), env.reset(make_rng(7))
    assert np.array_equal(a, b) and not np.array_equal(a, env.reset(make_rng(8)))
    with pytest.raises(ValueError, match="generator"):
        env.reset()


def test_track_env_refusals() -> None:
    with pytest.raises(ValueError, match="held-out"):
        TrackEnv(HELD_OUT, 2)
    with pytest.raises(ValueError, match="whole number"):
        TrackEnv(TRACK, 0)
    with pytest.raises(ValueError, match="negative"):
        TrackEnv(TRACK, 2, lateral_m=-1.0)
    with pytest.raises(ValueError, match="arc lengths"):
        TrackEnv(TRACK, 2, starts=([0.0], [0.0]))
    env = TrackEnv(TRACK, 2)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros((2, 2)))
    env.reset(make_rng(0))
    with pytest.raises(ValueError, match="shape"):
        env.step(np.zeros((2, 1)))
