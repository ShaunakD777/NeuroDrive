"""Smooth steering of the keyboard driver (limitation L6.6, ADR-125): the wheel moves toward the
held key by at most 0.1 a step, and plain steering is exactly what it was."""

import numpy as np
import pytest

from neurodrive.env.policies import SMOOTH_STEER_RATE, KeyboardPolicy

OBS = np.zeros((1, 7))


def wheel_after(policy: KeyboardPolicy, directions: list[float]) -> list[float]:
    """The steering the car receives at each step, the key direction being ``directions[k]``."""
    out = []
    for d in directions:
        policy.set_input(d, 0.5)
        out.append(float(policy.act(OBS)[0, 0]))
    return out


def test_worked_example_a_three_step_tap_gives_back_what_it_took():
    """Right key for 3 steps, then released: 0.1, 0.2, 0.3, then 0.2, 0.1, 0.0 and it stays."""
    keys = KeyboardPolicy(steering="smooth")
    got = wheel_after(keys, [1, 1, 1, 0, 0, 0, 0])
    assert got == pytest.approx([0.1, 0.2, 0.3, 0.2, 0.1, 0.0, 0.0], abs=1e-12)


def test_the_rate_is_a_tenth_a_step_which_is_three_a_second_at_30_steps():
    assert SMOOTH_STEER_RATE == 0.1
    assert SMOOTH_STEER_RATE * 30 == pytest.approx(3.0)


def test_a_held_key_reaches_full_lock_in_ten_steps_and_stays():
    got = wheel_after(KeyboardPolicy(steering="smooth"), [1] * 14)
    assert got[9] == pytest.approx(1.0) and max(got) <= 1.0
    assert got[10:] == [1.0] * 4


def test_a_swing_from_full_right_to_full_left_takes_twenty_steps():
    keys = KeyboardPolicy(steering="smooth")
    wheel_after(keys, [1] * 10)
    got = wheel_after(keys, [-1] * 20)
    assert got[0] == pytest.approx(0.9) and got[2] == pytest.approx(0.7)  # crossing: 0.9, 0.8, 0.7
    assert got[9] == pytest.approx(0.0, abs=1e-12) and got[19] == pytest.approx(-1.0)
    assert np.max(np.abs(np.diff([1.0, *got]))) <= SMOOTH_STEER_RATE + 1e-12


def test_it_never_moves_past_the_key_direction_and_never_leaves_the_range():
    keys = KeyboardPolicy(steering="smooth")
    got = wheel_after(keys, [0.25] * 6)  # a half-pressed key (the API allows any value)
    assert got == pytest.approx([0.1, 0.2, 0.25, 0.25, 0.25, 0.25])
    assert all(-1.0 <= v <= 1.0 for v in wheel_after(keys, [1] * 30 + [-1] * 30))


def test_the_throttle_is_never_smoothed():
    keys = KeyboardPolicy(steering="smooth")
    keys.set_input(1.0, -1.0)
    assert keys.act(OBS).tolist() == [[pytest.approx(0.1), -1.0]]


def test_reset_straightens_the_wheel_and_keeps_the_keys():
    keys = KeyboardPolicy(steering="smooth")
    wheel_after(keys, [1] * 5)
    keys.reset()
    assert keys.steer == 1.0  # the key is still held
    assert keys.act(OBS)[0, 0] == pytest.approx(0.1)  # but the wheel starts again from straight


def test_plain_steering_is_the_key_direction_itself_as_before():
    keys = KeyboardPolicy()
    assert keys.steering == "plain"
    assert wheel_after(keys, [0, 1, 1, -1, 0]) == [0.0, 1.0, 1.0, -1.0, 0.0]
    assert wheel_after(KeyboardPolicy(steering="plain"), [1, 1]) == [1.0, 1.0]


def test_every_car_gets_the_same_wheel_and_one_step_moves_it_once():
    keys = KeyboardPolicy(steering="smooth")
    keys.set_input(1.0, 0.0)
    assert keys.act(np.zeros((3, 7)))[:, 0].tolist() == [pytest.approx(0.1)] * 3
    assert keys.act(np.zeros((3, 7)))[0, 0] == pytest.approx(0.2)


def test_bad_modes_and_rates_are_refused():
    with pytest.raises(ValueError, match="steering"):
        KeyboardPolicy(steering="wobbly")
    with pytest.raises(ValueError, match="rate"):
        KeyboardPolicy(steering="smooth", rate=0.0)
