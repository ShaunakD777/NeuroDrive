"""N RL cars spread over several training roads (L5.1a, ADR-106): car i on road i mod K."""

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.track import load_tracks
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy
from neurodrive.learn.rl.rollout import MultiTrackEnv, Rollout, TrackEnv, collect

ROADS = load_tracks(
    ["training/train_gentle_01", "training/train_tight_01", "training/train_gentle_02"],
    DEFAULT_TRACKS_DIR,
)


def _policy(seed: int = 0) -> GaussianPolicy:
    return GaussianPolicy(init_network(NetworkSpec(), make_rng(seed)), np.log(0.5))


def _same(a: Rollout, b: Rollout) -> None:
    for field in Rollout.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)


def test_cars_are_dealt_round_the_roads():
    env = MultiTrackEnv(ROADS, 7)
    assert [cars.tolist() for cars in env.cars_of] == [[0, 3, 6], [1, 4], [2, 5]]
    assert [sub.n for sub in env.envs] == [3, 2, 2]
    assert [sub.track.name for sub in env.envs] == [road.name for road in ROADS]


def test_every_car_starts_on_its_own_road():
    env = MultiTrackEnv(ROADS, 6)
    env.reset(make_rng(1))
    for road, sub in zip(ROADS, env.envs, strict=True):
        cars = sub.world.cars
        offset = road.project(np.column_stack([cars.x, cars.y])).e
        assert np.all(np.abs(offset) <= 1.0 + 1e-9)  # within the start range, on this road


def test_one_road_in_a_multi_track_env_is_the_track_env():
    one = collect(_policy(), MultiTrackEnv(ROADS[:1], 5), make_rng(2), make_rng(3))
    plain = collect(_policy(), TrackEnv(ROADS[0], 5), make_rng(2), make_rng(3))
    _same(one, plain)


def test_a_car_on_a_road_drives_as_that_road_alone():
    """Road 1's cars (1 and 4) equal a TrackEnv of road 1 whose starts come from the same
    generator after road 0's two cars drew theirs, fed the same actions: step by step."""
    env = MultiTrackEnv(ROADS, 6)
    obs = env.reset(make_rng(4))
    rng = make_rng(4)
    TrackEnv(ROADS[0], 2).reset(rng)  # road 0's cars draw first
    alone = TrackEnv(ROADS[1], 2)
    alone_obs = alone.reset(rng)
    np.testing.assert_array_equal(obs[[1, 4]], alone_obs)
    steer = make_rng(0).uniform(-1, 1, (60, 6, 2))  # fixed actions, from a seeded generator
    for a in steer:
        feedback, mine = env.step(a), alone.step(a[[1, 4]])
        np.testing.assert_array_equal(feedback.reward[[1, 4]], mine.reward)
        np.testing.assert_array_equal(feedback.terminated[[1, 4]], mine.terminated)
        np.testing.assert_array_equal(env.observe()[[1, 4]], alone.observe())
    np.testing.assert_array_equal(env.status[[1, 4]], alone.status)


def test_rollouts_on_several_roads_are_deterministic_and_cover_every_road():
    a = collect(_policy(1), MultiTrackEnv(ROADS, 6), make_rng(5), make_rng(6))
    b = collect(_policy(1), MultiTrackEnv(ROADS, 6), make_rng(5), make_rng(6))
    _same(a, b)
    assert a.n_episodes == 6 and a.n_rows == int(a.lengths.sum())
    assert set(a.episode.tolist()) == set(range(6))


def test_a_stopped_road_is_not_stepped_and_its_cars_earn_nothing():
    env = MultiTrackEnv(ROADS[:2], 2)
    env.reset(make_rng(7))
    while not env.envs[0].done:  # car 0 brakes and turns hard until it stops
        feedback = env.step(np.array([[1.0, -1.0], [0.0, 0.3]]))
    steps_of_road_0 = env.envs[0].world.step_count
    feedback = env.step(np.array([[1.0, -1.0], [0.0, 0.3]]))
    assert env.envs[0].world.step_count == steps_of_road_0
    assert feedback.reward[0] == 0.0 and not feedback.terminated[0] and not feedback.truncated[0]


def test_bad_roads_and_counts_are_refused():
    test_road, validation_road = load_tracks(
        ["test/test_gentle_01", "validation/val_tight_01"], DEFAULT_TRACKS_DIR
    )
    with pytest.raises(ValueError, match="held-out track"):
        MultiTrackEnv([*ROADS, test_road], 8)
    with pytest.raises(ValueError, match="validation road"):
        MultiTrackEnv([validation_road], 8)
    with pytest.raises(ValueError, match="every road needs at least one car"):
        MultiTrackEnv(ROADS, 2)
    with pytest.raises(ValueError, match="random track starts need a generator"):
        MultiTrackEnv(ROADS, 3).reset()
