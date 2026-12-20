"""Guards for Study S5h (limitation L6.5): the 300 starts, a moving start's pose and speed, the
Brief's worked examples (shares, the heading gap and its two parts), the verdicts on made-up numbers
and the rule that picks the failure."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.env.experts import ScriptedExpert
from neurodrive.env.track import Track

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s5h", ROOT / "scripts" / "study_s5h.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── the starts ──────────────────────────────────────────────────────────────────────────────


def test_the_300_starts_are_s5bs(study):
    t = study.start_table()
    assert {len(v) for v in t.values()} == {300}
    assert (t["delta"][0], t["theta"][0], t["exam_start"][0]) == (-4.5, -30.0, 0)
    assert (t["delta"][47], t["theta"][47], t["exam_start"][47]) == (-4.5, 30.0, 7)
    assert study.CONDITIONS[:2] == (("train_loop_01", 0.0), ("train_loop_01", 5.0))


def test_a_car_starts_moving_where_it_points(study):
    """From 10 m/s, 1.5 m left of the exam's start and turned 15 degrees left."""
    track = Track.from_json(ROOT / "tracks" / "train_loop_01.json")
    rec = study.drive_shift(track, ScriptedExpert, 1.5, 15.0, 10.0)
    assert np.all(rec.v[0] == 10.0)
    np.testing.assert_allclose(rec.start_lateral, [1.5] * 5 + [3.0] * 5)
    np.testing.assert_allclose(rec.start_heading_offset, np.radians(15.0))
    moved = np.hypot(rec.x[1] - rec.x[0], rec.y[1] - rec.y[0])
    np.testing.assert_allclose(moved, 10.0 / 30, rtol=0.05)  # 10 m/s for one step of 1/30 s


# ── the measures ────────────────────────────────────────────────────────────────────────────


def test_only_counted_starts_count(study):
    finished, counted = np.array([1, 0, 1, 1], bool), np.array([1, 1, 1, 0], bool)
    assert study.share(finished, counted) == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="no start"):
        study.share(finished, np.zeros(4, bool))


def test_the_gap_of_the_worked_example(study):
    theta = np.repeat([-30.0, 0.0, 30.0], 10)
    finished = np.array([1] * 7 + [0] * 3 + [1] * 10 + [1] + [0] * 9, bool)
    c = study.by_heading(finished, np.ones(30, bool), theta)
    assert c == {"-30": 0.7, "+0": 1.0, "+30": 0.1}
    assert study.gap(c) == pytest.approx(0.6)  # positive: weaker when turned left


def test_mirroring_the_road_splits_the_gap(study):
    assert study.parts(0.6, 0.2) == pytest.approx({"own": 0.4, "road": 0.2})
    assert study.parts(0.6, 0.6) == pytest.approx({"own": 0.6, "road": 0.0})  # only the network
    assert study.parts(0.6, -0.6) == pytest.approx({"own": 0.0, "road": 0.6})  # only the road


# ── the verdicts and the failure ────────────────────────────────────────────────────────────


def test_the_verdicts(study):
    def d(sign: int) -> dict:
        return {"sign": sign, "estimate": 0.1 * sign, "ci": [0.0, 0.0]}

    def held(p1: int, positive: int, p3: int) -> list[str]:
        gaps = [0.1] * positive + [0.0] * (10 - positive)  # no gap is not a positive gap
        return [n for n, p in study.judge(d(p1), gaps, d(p3)).items() if p["holds"]]

    assert held(-1, 8, -1) == ["P1", "P2", "P3"]
    assert held(0, 7, 0) == []
    assert held(1, 10, 1) == ["P2"]  # clearly more starts finished when moving fails P1


def test_the_failure_is_the_mildest_start_of_the_largest_drop(study):
    table = {
        "delta": np.array([-3.0, 0.0, 1.5, 0.0]),
        "theta": np.array([0.0, 15.0, 0.0, 0.0]),
    }
    rest = np.array([[1, 1, 1, 1], [1, 1, 1, 0]], bool)
    crashed = np.array([[1, 1, 1, 1], [1, 1, 1, 1]], bool)
    f = study.pick_failure({3: 0.25, 5: 0.5}, rest, crashed, table)
    assert (f["seed"], f["start"], f["candidates"]) == (5, 1, 3)  # sizes 2, 1, 1: the first of 1
    assert study.pick_failure({3: 0.5, 5: 0.5}, rest, crashed, table)["seed"] == 3
    with pytest.raises(SystemExit, match="no start"):
        study.pick_failure({3: 0.5}, rest[:1], ~crashed[:1], table)


def test_a_lessons_two_sides(study):
    assert study.lesson_sides(np.array([0.2, -0.3, -0.2, 0.0])) == {"right": 0.25, "left": 0.5}


def test_a_car_that_never_left_is_not_a_crash(study):
    drive = {
        "status": np.array(["finished", "crashed", "stalled", "timeout"]),
        "progress_frac": np.array([2.0, 0.01, 0.01, 1.5]),
    }
    expert = {"status": np.array(["finished"] * 4), "progress_frac": np.full(4, 2.0)}
    drives = {}
    for road, speed in study.CONDITIONS:
        drives["expert", road, speed] = expert
        drives |= {(f"{kind}-s0", road, speed): drive for kind in study.KINDS}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study, "LESSONS", ())
        made = study.post_hoc(drives, {kind: [0] for kind in study.KINDS})
    assert made["endings"]["early"]["train_loop_01@0"] == {
        "finished": 0.25,
        "crashed": 0.25,
        "never_left": 0.25,
    }


def test_the_lessons_throttle_to_each_side(study):
    heading = np.array([0.02, 0.02, -0.02, 0.05, 0.0])
    made = study.lesson_throttle(heading, np.array([1.0, 0.0, 0.8, -1.0, -1.0]))
    assert made == {"turned_left": 0.5, "turned_right": 0.8}
