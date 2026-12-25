"""Tests for short recovery drives in recorded datasets (limitation L6.1a, ADR-120)."""

import numpy as np
import pytest

from neurodrive.core.rng import child_rng, make_rng
from neurodrive.env.car import DT
from neurodrive.env.experts import EXPERTS, make_expert, speed_profile
from neurodrive.env.track import Track
from neurodrive.env.world import World, WorldConfig
from neurodrive.learn.supervised.demos import (
    DemoDataset,
    _start_too_fast,
    planned_speeds,
    record_driver,
    record_expert,
    road_file,
    save_dataset,
)
from neurodrive.learn.supervised.imitation import ImitationLearner, ImitationSettings

ROADS = ("train_gentle_01", "train_tight_01")
WIDE = {"random_lateral_m": 3.0, "random_heading_rad": float(np.deg2rad(20.0))}
NO_EXAM = {"start_fractions": (), "lateral_offsets": ()}


def road(name: str) -> Track:
    return Track.from_json(road_file(name))


def recovery(roads=ROADS, *, starts=40, seed=0, cut=2.0, over=8.0, **kwargs) -> DemoDataset:
    """Random starts only: short drives, wide and too fast."""
    options = {**NO_EXAM, **WIDE, "random_starts": starts, "seed": seed, **kwargs}
    return record_expert(
        [road(r) for r in roads], random_overspeed_mps=over, random_cut_s=cut, **options
    )


@pytest.fixture(scope="module")
def wide_fast() -> DemoDataset:
    return recovery()


class ThreeQuarters:
    """Stands in for the generator: every draw lies three quarters of the way up its range."""

    def uniform(self, low: float, high: float, size: int) -> np.ndarray:
        return np.full(size, low + 0.75 * (high - low))


# ── the start speed (Brief §4) ──────────────────────────────────────────────────────────────


def test_the_worked_example_starts_six_above_the_plan_and_brakes_fully():
    """The training loop's slowest bend is planned at 13.6 m/s. X = 8 and u = 0.75 give
    13.6 + 6 = 19.6 m/s, and the expert's throttle 0.5 x (13.6 - 19.6) = -3 is clipped to -1."""
    loop = road("train_loop_01")
    slowest = float(loop.s[np.argmin(speed_profile(loop))])
    world = World(loop, WorldConfig.for_track(loop))
    world.reset(s0=[slowest])
    assert planned_speeds(world)[0] == pytest.approx(13.6, abs=0.05)
    _start_too_fast(world, ThreeQuarters(), 8.0)
    assert world.cars.v[0] == pytest.approx(19.6, abs=0.05)
    assert world.start["speed"][0] == world.cars.v[0]
    assert make_expert(world).label()[0, 1] == -1.0


def test_the_start_speed_never_exceeds_the_cars_top_speed():
    """Planned at about 27 m/s, 6 more would be 33: the car starts at 30."""
    loop = road("train_loop_01")
    plan = speed_profile(loop)
    at = int(np.argmin(np.abs(plan - 27.0)))
    world = World(loop, WorldConfig.for_track(loop))
    world.reset(s0=[float(loop.s[at])])
    assert 25.0 < planned_speeds(world)[0] < 29.0
    _start_too_fast(world, ThreeQuarters(), 8.0)
    assert world.cars.v[0] == 30.0 == world.params.v_max


def test_the_extra_speed_is_one_more_draw_per_car_after_the_roads_other_draws(wide_fast):
    rng = child_rng(make_rng(0), "starts")
    expected = np.zeros((40, 4))
    for r, name in enumerate(ROADS):
        world = World(road(name), WorldConfig.for_track(road(name)))
        world.reset(
            n=20,
            rng=rng,
            random_s0=True,
            lateral_jitter=WIDE["random_lateral_m"],
            heading_jitter=WIDE["random_heading_rad"],
        )
        speed = np.minimum(30.0, planned_speeds(world) + rng.uniform(0.0, 8.0, size=20))
        pose = (world.start["s0"], world.start["lateral"], world.start["heading_offset"], speed)
        expected[r::2] = np.stack(pose, axis=1)
    keys = ("start_s0_m", "start_lateral_m", "start_heading_offset_rad", "start_speed_mps")
    got = np.array([[e[k] for k in keys] for e in wide_fast.meta["episodes"]])
    assert np.array_equal(got, expected)
    first = wide_fast.step == 0
    assert np.array_equal(wide_fast.v[first], expected[:, 3])  # the car really drove that fast


def test_every_teacher_gets_the_same_starts(wide_fast):
    """The plan is the first expert's, whoever drives."""
    racing = recovery(params=EXPERTS["racing_expert_full"])
    assert racing.meta["teacher"]["kind"] == "racing_expert_full"
    keys = ("track", "start_s0_m", "start_lateral_m", "start_heading_offset_rad", "start_speed_mps")
    mine, theirs = ([[e[k] for k in keys] for e in d.meta["episodes"]] for d in (wide_fast, racing))
    assert mine == theirs


# ── the cut ─────────────────────────────────────────────────────────────────────────────────


def test_two_seconds_keep_sixty_frames_and_a_crash_keeps_its_own(wide_fast):
    episodes = wide_fast.meta["episodes"]
    outcomes = {e["status"] for e in episodes}
    assert outcomes == {"truncated", "crashed"}  # some starts are too hard even for the expert
    for e in episodes:
        assert e["frames"] == 60 if e["status"] == "truncated" else 1 <= e["frames"] <= 60
        assert e["frames"] == np.count_nonzero(wide_fast.episode == e["index"])
    assert wide_fast.n_frames == sum(e["frames"] for e in episodes) == wide_fast.meta["demo_frames"]


def test_a_cut_drive_is_the_beginning_of_the_whole_drive(wide_fast):
    """Cutting changes nothing about the steps before the cut."""
    whole = recovery(cut=None)
    for e in wide_fast.meta["episodes"]:
        a, b = wide_fast.episode == e["index"], whole.episode == e["index"]
        for name in ("observation", "label", "x", "y", "psi", "v"):
            kept = getattr(whole, name)[b][: e["frames"]]
            assert np.array_equal(getattr(wide_fast, name)[a], kept)
    longest = max(e["frames"] for e in whole.meta["episodes"])
    assert longest > 1000 and "random_cut_s" not in whole.meta["starts"]


@pytest.mark.slow
def test_the_exam_like_starts_stay_whole_laps_from_rest():
    data = recovery(
        ["train_gentle_01"], starts=4, start_fractions=(0.0, 0.5), lateral_offsets=(0.0,)
    )
    exam, short = data.meta["episodes"][:2], data.meta["episodes"][2:]
    assert [e["status"] for e in exam] == ["finished"] * 2
    assert [e["start_speed_mps"] for e in exam] == [0.0] * 2
    assert all(e["start_kind"] == "random" and e["frames"] <= 60 for e in short)
    assert all(e["start_speed_mps"] > 0.0 for e in short)
    plain = record_expert(
        road("train_gentle_01"),
        start_fractions=(0.0, 0.5),
        lateral_offsets=(0.0,),
        random_starts=0,
        seed=0,
    )
    n = plain.n_frames  # the whole laps come first and are what a plain recording gives
    assert np.array_equal(data.observation[:n], plain.observation)
    assert np.array_equal(data.label[:n], plain.label)


# ── files: what is written, and what stays as it was ────────────────────────────────────────


def test_the_same_options_give_the_same_file(wide_fast, tmp_path):
    again = recovery()
    assert again.identical_to(wide_fast)
    a = save_dataset(recovery(), tmp_path / "a", "r")
    b = save_dataset(again, tmp_path / "b", "r")
    assert (a / "dataset.npz").read_bytes() == (b / "dataset.npz").read_bytes()
    assert DemoDataset.load(a).meta["starts"]["random_overspeed_mps"] == 8.0


def test_the_settings_are_written_only_when_used(wide_fast):
    starts = wide_fast.meta["starts"]
    assert starts["random_overspeed_mps"] == 8.0 and starts["random_cut_s"] == 2.0
    plain = record_expert(
        road("train_gentle_01"), **NO_EXAM, random_starts=2, seed=0, target_laps=1
    )
    assert sorted(plain.meta["starts"]) == [
        "lateral_offsets",
        "random_heading_rad",
        "random_lateral_m",
        "random_starts",
        "seed",
        "start_fractions",
    ]


def test_without_the_extra_speed_nothing_more_is_drawn():
    """On two roads an extra draw on the first would move every start of the second."""
    rng = child_rng(make_rng(0), "starts")
    poses = []
    for name in ROADS:
        world = World(road(name), WorldConfig.for_track(road(name)))
        world.reset(n=3, rng=rng, random_s0=True, lateral_jitter=1.0, heading_jitter=0.1)
        poses.append(world.start["s0"])
    data = recovery(starts=6, over=None, random_lateral_m=1.0, random_heading_rad=0.1)
    episodes = data.meta["episodes"]
    assert [e["start_s0_m"] for e in episodes[0::2]] == list(poses[0])
    assert [e["start_s0_m"] for e in episodes[1::2]] == list(poses[1])
    assert {e["start_speed_mps"] for e in episodes} == {0.0}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"over": -1.0}, "0 or more"),
        ({"over": float("nan")}, "0 or more"),
        ({"over": float("inf")}, "0 or more"),
        ({"cut": 0.0}, "at least one step"),
        ({"cut": float("nan")}, "at least one step"),
        ({"starts": 0, "start_fractions": (0.0, 0.5), "lateral_offsets": (0.0,)}, "random starts"),
    ],
)
def test_impossible_settings_are_refused(options, message):
    with pytest.raises(ValueError, match=message):
        recovery(**options)


# ── the data does what it is for ────────────────────────────────────────────────────────────


def test_short_wide_drives_show_hard_steering_and_fast_ones_hard_braking(wide_fast):
    """What whole laps hardly show: |steer| beyond 0.29, and the full brake."""
    at_rest = recovery(over=None)
    assert np.mean(np.abs(at_rest.label[:, 0]) > 0.29) > 0.05
    assert np.mean(wide_fast.label[:, 1] == -1.0) > 0.01
    assert not np.any(at_rest.label[:, 1] == -1.0)


def test_a_network_teacher_and_imitation_work_with_short_drives(wide_fast):
    class Straight:
        def act(self, observations):
            return np.tile([0.0, 0.2], (len(observations), 1))

    data = record_driver(
        road("train_gentle_01"),
        lambda world: Straight(),
        {"kind": "network", "params": {}},
        **NO_EXAM,
        random_starts=3,
        seed=0,
        random_overspeed_mps=2.0,
        random_cut_s=3 * DT,
    )
    assert [e["frames"] for e in data.meta["episodes"]] == [3, 3, 3]

    learner = ImitationLearner(ImitationSettings(), wide_fast, make_rng(0))
    losses = [learner.train_unit().metrics["loss"] for _ in range(5)]
    assert losses[-1] < losses[0]
