"""Tests for env/driving_line.py (limitation L5.3, ADR-112): the worked examples of the bend sum,
the line's limits, its symmetry, and that it bends less than the centreline."""

from pathlib import Path

import numpy as np
import pytest

from neurodrive.env.driving_line import bends, racing_line, racing_offsets, total_bend
from neurodrive.env.generate import tightest_radius
from neurodrive.env.track import Track

TRACKS_DIR = Path(__file__).resolve().parents[2] / "tracks"


def load(name: str) -> Track:
    return Track.from_json(TRACKS_DIR / f"{name}.json")


def circle(radius: float = 50.0) -> Track:
    angles = 2 * np.pi * np.arange(24) / 24
    return Track("circle", "train", [[radius * np.cos(a), radius * np.sin(a)] for a in angles])


def sharpest_radius(path: np.ndarray) -> float:
    """The smallest radius of a closed path, its curvature averaged over 9 points."""
    step = np.roll(path, -1, axis=0) - path
    angle = np.arctan2(step[:, 1], step[:, 0])
    turn = np.abs(np.angle(np.exp(1j * (angle - np.roll(angle, 1)))))
    kappa = turn / np.hypot(*step.T)
    return float(1.0 / np.mean([np.roll(kappa, k) for k in range(-4, 5)], axis=0).max())


@pytest.fixture(scope="module")
def loop() -> Track:
    return load("train_loop_01")


def test_the_bend_of_three_points():
    # (0, 0), (1, 0), (2, 1): the middle one's bend is (0 - 2 + 2, 0 - 0 + 1) = (0, 1).
    path = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
    assert bends(path)[1].tolist() == [0.0, 1.0]


def test_spreading_a_bend_halves_its_cost():
    # Both paths turn from direction (1, 0) to (1, 1). At once: one bend of size 1, J = 1. Over
    # two points: two bends of size 0.5, J = 0.25 + 0.25 = 0.5. Read at the inner points only.
    at_once = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 2.0]])
    spread = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.5], [3.0, 1.5]])
    cost = [float(np.sum(bends(p)[1:-1] ** 2)) for p in (at_once, spread)]
    assert cost == pytest.approx([1.0, 0.5])


def test_no_room_gives_the_centreline(loop):
    assert np.array_equal(racing_offsets(loop, 0.0), np.zeros(len(loop.points)))
    assert np.array_equal(racing_line(loop, 0.0), loop.points)


def test_on_a_circle_the_line_is_the_inner_limit():
    # Nothing can be straightened on a circle; the smallest circle turns as much over fewer
    # metres per sample, so every bend b_i is shorter there. The left side is the inside.
    assert racing_offsets(circle(), 3.5) == pytest.approx(3.5, abs=0.01)


@pytest.mark.parametrize("h", [3.5, 4.0])
def test_the_line_stays_inside_its_limits_and_bends_less(loop, h):
    offsets = racing_offsets(loop, h)
    assert np.abs(offsets).max() <= h
    assert offsets.max() > 0.9 * h and offsets.min() < -0.9 * h  # it uses both sides
    line = racing_line(loop, h)
    assert total_bend(line) < 0.75 * total_bend(loop.points)  # 0.104 against 0.142
    assert tightest_radius(loop) < 23 and sharpest_radius(loop.points) < 26
    assert sharpest_radius(line) > 34  # the Brief's 35.9 m


def test_a_mirrored_road_gets_the_mirrored_line(loop):
    mirror = load("train_loop_01_mirror")
    assert racing_offsets(mirror, 3.5) == pytest.approx(-racing_offsets(loop, 3.5), abs=0.02)


def test_the_same_road_gives_the_same_line_and_it_cannot_be_changed(loop):
    ours = racing_offsets(loop, 3.5)
    assert racing_offsets(loop, 3.5) is ours  # remembered for this track object
    assert np.array_equal(racing_offsets(load("train_loop_01"), 3.5), ours)  # and found again
    with pytest.raises(ValueError):
        ours[0] = 1.0


def test_a_limit_outside_the_road_is_refused(loop):
    for bad in (-0.1, 6.0):
        with pytest.raises(ValueError, match="max_offset"):
            racing_offsets(loop, bad)
