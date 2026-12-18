"""Tests for demonstration datasets on several roads (dataset v2, limitation L5.1b, ADR-108)."""

import json
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.rng import child_rng, make_rng
from neurodrive.env.track import Track
from neurodrive.env.world import World, WorldConfig
from neurodrive.learn.supervised.demos import (
    DemoDataset,
    dataset_roads,
    episode_roads,
    record_expert,
    record_expert_from_starts,
    road_file,
    save_dataset,
    world_configs,
)
from neurodrive.learn.supervised.imitation import ImitationLearner, ImitationSettings

TRACKS = Path(__file__).resolve().parents[3] / "tracks"
A, B = "train_gentle_01", "train_gentle_02"  # 966 m and 870 m
STARTS = {"start_fractions": (0.0, 0.5), "lateral_offsets": (0.0, 1.5), "seed": 3}


def road(name: str) -> Track:
    return Track.from_json(road_file(name))


@pytest.fixture(scope="module")
def two_roads() -> DemoDataset:
    """The Brief's worked example: roads A and B, 4 exam-like starts and 2 random ones."""
    data = record_expert([road(A), road(B)], random_starts=2, **STARTS)
    data.meta["dataset_id"] = "20261218-000000-expert-two"
    return data


# ── dealing the starts (Brief §4) ───────────────────────────────────────────────────────────


def test_the_worked_example_deals_start_k_to_road_k_mod_k(two_roads):
    meta = two_roads.meta
    assert meta["dataset_version"] == 2
    assert meta["tracks"] == [A, B] == dataset_roads(meta) == two_roads.roads
    episodes = meta["episodes"]
    assert [e["index"] for e in episodes] == [0, 1, 2, 3, 4, 5]
    assert [e["track"] for e in episodes] == [A, B, A, B, A, B] == episode_roads(meta)
    assert [e["start_kind"] for e in episodes] == ["exam"] * 4 + ["random"] * 2
    assert [e["start_lateral_m"] for e in episodes[:4]] == [0.0, 0.0, 1.5, 1.5]
    half_b = 0.5 * road(B).length  # start 1: fraction 0.5 of B's length, about 435 m
    assert episodes[1]["start_s0_m"] == pytest.approx(half_b)
    assert episodes[3]["start_s0_m"] == pytest.approx(half_b)
    assert episodes[0]["start_s0_m"] == episodes[2]["start_s0_m"] == 0.0


def test_each_road_keeps_its_own_time_limit(two_roads):
    rules = world_configs(two_roads.meta)
    assert rules[A]["time_limit"] == 121.0  # ceil(2 x 966 / 16) = ceil(120.75)
    assert rules[B]["time_limit"] == 109.0  # ceil(2 x 870 / 16) = ceil(108.75)
    assert "world_config" not in two_roads.meta and "track" not in two_roads.meta


def test_the_random_starts_are_drawn_road_after_road(two_roads):
    """Random start 0 (on A) is the generator's first draw, random start 1 (on B) the second."""
    starts = child_rng(make_rng(3), "starts")
    poses = []
    for name in (A, B):
        world = World(road(name), WorldConfig.for_track(road(name)))
        world.reset(n=1, rng=starts, random_s0=True, lateral_jitter=1.0, heading_jitter=0.1)
        poses.append(tuple(world.start[k][0] for k in ("s0", "lateral", "heading_offset")))
    got = [
        (e["start_s0_m"], e["start_lateral_m"], e["start_heading_offset_rad"])
        for e in two_roads.meta["episodes"][4:]
    ]
    assert np.allclose(got, poses)


def test_frames_count_as_on_one_road_and_rows_are_in_episode_order(two_roads):
    frames = [e["frames"] for e in two_roads.meta["episodes"]]
    assert two_roads.n_frames == sum(frames) == two_roads.meta["demo_frames"]
    assert np.array_equal(two_roads.episode, np.repeat(np.arange(6), frames))
    starts = np.flatnonzero(np.diff(two_roads.episode)) + 1
    assert np.all(two_roads.step[starts] == 0) and two_roads.step[0] == 0


def test_the_same_options_record_the_same_dataset(two_roads):
    again = record_expert([road(A), road(B)], random_starts=2, **STARTS)
    again.meta["dataset_id"] = two_roads.meta["dataset_id"]
    assert again.identical_to(two_roads)


def test_one_road_is_still_a_dataset_v1():
    one = record_expert(
        road(A), random_starts=1, start_fractions=(0.0,), lateral_offsets=(0.0,), seed=0
    )
    listed = record_expert(
        [road(A)], random_starts=1, start_fractions=(0.0,), lateral_offsets=(0.0,), seed=0
    )
    assert one.identical_to(listed)
    assert one.meta["dataset_version"] == 1 and one.meta["track"] == A
    assert "tracks" not in one.meta and "track" not in one.meta["episodes"][0]
    assert dataset_roads(one.meta) == [A] and episode_roads(one.meta) == [A, A]


# ── refusals ────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("val_gentle_01", "validation road"),
        ("test_tight_01", "held-out"),
        ("circuit_monaco", "held-out"),
        ("hairpins_01", "held-out"),
    ],
)
def test_a_road_that_is_not_a_training_road_is_refused(name, kind):
    with pytest.raises(ValueError, match=kind):
        record_expert([road(A), road(name)], random_starts=0, **STARTS)


def test_a_road_twice_and_too_few_starts_are_refused():
    with pytest.raises(ValueError, match="twice"):
        record_expert([road(A), road(A)], random_starts=0, **STARTS)
    three = [road(A), road(B), road("train_tight_01")]
    with pytest.raises(ValueError, match="every road needs at least one start"):
        record_expert(
            three, random_starts=2, start_fractions=(0.0,), lateral_offsets=(0.0,), seed=0
        )
    with pytest.raises(ValueError, match="at least one training road"):
        record_expert([], random_starts=1, **STARTS)


# ── saving and loading ──────────────────────────────────────────────────────────────────────


def test_a_dataset_v2_saves_and_loads(two_roads, tmp_path):
    folder = save_dataset(two_roads, tmp_path, "two")
    assert DemoDataset.load(folder).identical_to(two_roads)


@pytest.mark.parametrize(
    "break_it",
    [
        lambda m: m["episodes"][0].update(track="nowhere"),
        lambda m: m["world_configs"].pop(B),
        lambda m: m.update(tracks=[A, A]),
    ],
)
def test_a_broken_dataset_v2_is_refused(two_roads, tmp_path, break_it):
    folder = save_dataset(two_roads, tmp_path, "two")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    break_it(meta)
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        DemoDataset.load(folder)


def test_a_road_file_is_found_by_its_name():
    assert road_file(A) == TRACKS / "training" / f"{A}.json"
    assert road_file("train_loop_01") == TRACKS / "train_loop_01.json"
    with pytest.raises(FileNotFoundError):
        road_file("no_such_road")
    with pytest.raises(ValueError):
        road_file("../secrets")


# ── the expert from a v2 dataset's starts; imitation learns from it ─────────────────────────


def test_the_expert_drives_each_source_episode_on_its_own_road(two_roads):
    again = record_expert_from_starts([road(A), road(B)], two_roads, match_frames=True)
    assert again.meta["dataset_version"] == 2
    assert episode_roads(again.meta) == episode_roads(two_roads.meta)
    poses = ("start_s0_m", "start_lateral_m", "start_heading_offset_rad")
    for mine, theirs in zip(again.meta["episodes"], two_roads.meta["episodes"], strict=True):
        assert [mine[k] for k in poses] == pytest.approx([theirs[k] for k in poses])
    # the same expert from the same poses: the same drives
    assert np.array_equal(again.observation, two_roads.observation)
    with pytest.raises(ValueError, match="recorded on"):
        record_expert_from_starts([road(B), road(A)], two_roads, match_frames=False)


def test_imitation_learns_from_a_dataset_v2_deterministically(two_roads):
    settings = ImitationSettings(batch_size=512)

    def one_epoch():
        learner = ImitationLearner(settings, two_roads, make_rng(0))
        learner.train_unit()
        return learner.network

    a, b = one_epoch(), one_epoch()
    assert all(np.array_equal(x, y) for x, y in zip(a.weights, b.weights, strict=True))
