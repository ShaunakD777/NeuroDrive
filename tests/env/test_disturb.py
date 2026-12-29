"""Changed test conditions (task 12.2): noisy rays and a changed car, checked on the Brief's worked
examples, and that nothing but the named thing changes."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.env.car import DEFAULT_PARAMS, DT, CarState, step_cars
from neurodrive.env.disturb import (
    DisturbRanges,
    NoisySensors,
    changed_car,
    draw_conditions,
    noisy_rays,
)
from neurodrive.env.episode import run_episode
from neurodrive.env.policies import ConstantPolicy
from neurodrive.env.track import Track
from neurodrive.env.world import World

ROOT = Path(__file__).resolve().parents[2]


class Spy:
    """Remembers what it was shown."""

    def __init__(self):
        self.seen = []

    def act(self, observations):
        self.seen.append(observations.copy())
        return np.zeros((len(observations), 2))


class FixedDraws:
    """A stand-in generator that returns the draws it is given."""

    def __init__(self, z):
        self.z = np.asarray(z, dtype=float)

    def standard_normal(self, shape):
        assert shape == self.z.shape
        return self.z


def test_the_briefs_example_a_wall_at_10_m_seen_at_13():
    spy = Spy()
    obs = np.array([[0.20, 0.5, 0.5, 0.5, 0.5, 0.4, -0.1]])
    NoisySensors(spy, 2.0, FixedDraws([[1.5, 0, 0, 0, -1.0]])).act(obs)
    np.testing.assert_allclose(spy.seen[0], [[0.26, 0.5, 0.5, 0.5, 0.46, 0.4, -0.1]], atol=1e-12)
    assert obs[0, 0] == 0.20  # the caller's observation is untouched


def test_noise_touches_the_rays_only_and_keeps_them_in_range():
    spy, obs = Spy(), np.tile([0.0, 1.0, 0.5, 0.5, 0.5, 0.7, 0.3], (400, 1))
    NoisySensors(spy, 5.0, make_rng(1)).act(obs)
    seen = spy.seen[0]
    assert np.array_equal(seen[:, 5:], obs[:, 5:])
    assert seen[:, :5].min() == 0.0 and seen[:, :5].max() == 1.0
    assert np.std(seen[:, 2:5]) == pytest.approx(5.0 / 50.0, rel=0.05)
    assert abs(np.mean(seen[:, 2:5]) - 0.5) < 0.01


def test_no_noise_changes_nothing_and_negative_noise_is_refused():
    spy, obs = Spy(), make_rng(3).uniform(0, 1, (6, 7))
    NoisySensors(spy, 0.0, make_rng(1)).act(obs)
    assert np.array_equal(spy.seen[0], obs)
    with pytest.raises(ValueError, match="sigma_m"):
        NoisySensors(spy, -1.0, make_rng(1))


def test_two_drivers_with_the_same_seed_meet_the_same_errors_whatever_they_do():
    track = Track.from_json(ROOT / "tracks" / "train_loop_01.json")
    errors = []
    for throttle in (0.2, 1.0):  # the fast one crashes its cars early
        world = World(track)
        world.reset(s0=np.array([0.0, 150.0, 300.0]))
        noisy = NoisySensors(ConstantPolicy(0.0, throttle), 0.5, make_rng(7), keep=True)
        rec = run_episode(world, noisy, max_steps=200)
        seen, true = np.stack(noisy.seen), rec.observation[: rec.n_steps]
        inside = (seen[:, :, :5] > 0) & (seen[:, :, :5] < 1)
        errors.append((np.where(inside, seen[:, :, :5] - true[:, :, :5], np.nan), rec.n_steps))
    n = min(steps for _, steps in errors)
    a, b = errors[0][0][:n], errors[1][0][:n]
    both = ~np.isnan(a) & ~np.isnan(b)
    assert n > 30 and both.sum() > 200
    np.testing.assert_allclose(a[both], b[both], atol=1e-12)


def test_the_briefs_bend_speeds_with_full_and_half_grip():
    assert np.sqrt(DEFAULT_PARAMS.a_lat_max * 22.5) == pytest.approx(14.2, abs=0.05)
    assert np.sqrt(changed_car({"grip": 0.5}).a_lat_max * 22.5) == pytest.approx(10.1, abs=0.05)


@pytest.mark.parametrize(("factor", "speed"), [(1.0, 19.2), (0.75, 25.6)])
def test_the_briefs_top_speeds_of_the_neurons_throttle(factor, speed):
    state = CarState.from_pose(0.0, 0.0, 0.0)
    for _ in range(round(120 / DT)):
        state = step_cars(state, 0.0, 0.24, changed_car({"drag": factor}))
    assert state.v[0] == pytest.approx(speed, abs=0.01)


@pytest.mark.parametrize(
    ("factors", "start", "after"),
    [
        ({}, 30.0, 30.0),  # 30 + (8 - 3) / 30 = 30.17, cut back to the ceiling
        ({"top_speed": 1.5}, 30.0, 30.0 + 5 / 30),
        ({"top_speed": 1.5, "engine": 1.5}, 30.0, 30.3),  # 30 + (12 - 3) / 30
        ({"top_speed": 1.5}, 45.0, 45.0),  # the new ceiling holds
    ],
)
def test_a_faster_car_step_by_hand(factors, start, after):
    """LV.10's worked example: one step at full throttle, v <- min(m V, v + (e A - k v) dt)."""
    state = step_cars(CarState.from_pose(0.0, 0.0, 0.0, start), 0.0, 1.0, changed_car(factors))
    assert state.v[0] == pytest.approx(after, abs=1e-12)


def test_drag_is_a_second_ceiling():
    """Top speed x 3 allows 90 m/s, but the normal engine balances drag at 8 / 0.1 = 80 m/s."""
    state = CarState.from_pose(0.0, 0.0, 0.0)
    for _ in range(round(120 / DT)):
        state = step_cars(state, 0.0, 1.0, changed_car({"top_speed": 3.0}))
    assert state.v[0] == pytest.approx(80.0, abs=0.01)


def test_only_the_named_constant_changes():
    base = asdict(DEFAULT_PARAMS)
    fields = {
        "grip": "a_lat_max",
        "drag": "drag",
        "brakes": "a_brk",
        "top_speed": "v_max",
        "engine": "a_acc",
    }
    for name, field in fields.items():
        made = asdict(changed_car({name: 0.5}))
        assert {k for k in base if made[k] != base[k]} == {field}
        assert made[field] == 0.5 * base[field]
    assert changed_car({}) == DEFAULT_PARAMS
    with pytest.raises(ValueError, match="unknown change tyres"):
        changed_car({"tyres": 0.5})
    with pytest.raises(ValueError, match="must be positive"):
        changed_car({"grip": 0.0})


# ── practice under change (limitation L12.2, ADR-147) ──────────────────────────────────────


def test_conditions_are_drawn_in_their_ranges_and_order():
    ranges = DisturbRanges()
    c = draw_conditions(make_rng(4), 500, ranges)
    for values, (lo, hi) in (
        (c.factors.grip, ranges.grip),
        (c.factors.drag, ranges.drag),
        (c.factors.brakes, ranges.brakes),
        (c.sigma_m, ranges.noise_m),
    ):
        assert values.shape == (500,) and lo <= values.min() and values.max() < hi
        assert values.max() - values.min() > 0.9 * (hi - lo)  # the whole range is used
    rng = make_rng(4)  # the order: n grip, n drag, n brakes, n sigma
    want = [rng.uniform(lo, hi, 500) for lo, hi in ((0.7, 1.0), (0.75, 1.5), (0.5, 1.0), (0, 2))]
    got = [c.factors.grip, c.factors.drag, c.factors.brakes, c.sigma_m]
    for w, g in zip(want, got, strict=True):
        np.testing.assert_array_equal(w, g)


def test_the_briefs_draw_example():
    assert 0.75 + (1.5 - 0.75) * 0.25 == 0.9375


def test_bad_ranges_are_refused():
    with pytest.raises(ValueError, match="above the high end"):
        DisturbRanges(grip=(1.0, 0.7))
    with pytest.raises(ValueError, match="positive"):
        DisturbRanges(brakes=(0.0, 1.0))
    with pytest.raises(ValueError, match="not be negative"):
        DisturbRanges(noise_m=(-1.0, 1.0))


def test_noisy_rays_is_noisy_sensors_rule_with_one_sigma_per_row():
    obs = make_rng(1).uniform(0, 1, (6, 7))
    z = make_rng(2).standard_normal((6, 5))
    seen = noisy_rays(obs, np.full(6, 2.0), z)
    sensors = NoisySensors(ConstantPolicy(0.0, 0.0), 2.0, make_rng(2))
    np.testing.assert_array_equal(seen, sensors.see(obs))  # the same rule, the same numbers
    np.testing.assert_array_equal(seen[:, 5:], obs[:, 5:])  # speed and heading stay exact
    per_row = noisy_rays(obs, np.array([0, 2, 0, 2, 0, 2.0]), z)
    np.testing.assert_array_equal(per_row[0::2], obs[0::2])  # sigma 0: the readings unchanged
    np.testing.assert_array_equal(per_row[1::2], seen[1::2])
    example = noisy_rays(np.array([[0.2, 0, 0, 0, 0, 0, 0]]), np.array([2.0]), np.full((1, 5), 1.5))
    assert example[0, 0] == pytest.approx(0.26)  # the Brief's worked example
