"""Tests for the road generator (task 12.1, ADR-092) and the 40 roads it made for Study S11."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.env import generate
from neurodrive.env.generate import (
    BANDS,
    HAIRPIN_BANDS,
    LENGTH_RANGE,
    band_of,
    generate_roads,
    tightest_radius,
)
from neurodrive.env.track import Track
from neurodrive.env.world import time_limit_for

ROOT = Path(__file__).resolve().parents[2]
GENERATED = ROOT / "tracks" / "generated"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    return _load(ROOT / "scripts" / "make_generated_tracks.py")


@pytest.fixture(scope="module")
def roads(script):
    """[(road, its track), ...] of the study's set."""
    return [(road, Track.from_dict(road.track)) for road in script.study_roads()]


def _turns(track: Track) -> np.ndarray:
    return np.angle(np.exp(1j * np.diff(np.append(track.heading, track.heading[0]))))


# ── the measure and the bands ───────────────────────────────────────────────────────────────


def test_the_briefs_example_the_training_loops_sharpest_bend():
    loop = Track.from_json(ROOT / "tracks" / "train_loop_01.json")
    assert 1 / 0.0444 == pytest.approx(22.5, abs=0.05)
    assert tightest_radius(loop) == pytest.approx(22.5, abs=0.05)
    # it is the largest turn of any single metre, 0.0444 rad
    assert np.max(np.abs(_turns(loop)) / loop._seg_len) == pytest.approx(0.0444, abs=1e-4)


def test_a_circle_has_its_own_radius():
    angles = 2 * np.pi * np.arange(24) / 24
    circle = Track("c", "heldout", [[30 * np.cos(a), 30 * np.sin(a)] for a in angles])
    # the sharpest single metre reads up to 4 % too sharp: the curve is sampled every metre
    assert 0.96 * 30.0 < tightest_radius(circle) <= 30.0


def test_the_bands_leave_a_gap_and_include_their_lower_end():
    cases = {10.9: None, 11.0: "tight", 17.9: "tight", 18.0: None, 22.4: None, 22.5: "gentle",
             34.9: "gentle", 35.0: None}  # fmt: skip
    assert {r: band_of(r) for r in cases} == cases


# ── the generator ───────────────────────────────────────────────────────────────────────────


def test_the_same_seed_draws_the_same_roads_and_another_seed_does_not():
    a, b, c = (generate_roads(make_rng(seed), 1) for seed in (5, 5, 6))
    assert a == b and a != c
    assert [r.name for r in a] == ["gentle_01", "gentle_01_mirror", "tight_01", "tight_01_mirror"]
    with pytest.raises(ValueError, match="at least 1"):
        generate_roads(make_rng(5), 0)


def test_corners_go_round_once_and_have_the_drawn_outline():
    rng = make_rng(0)
    for _ in range(50):
        corners = generate.draw_corners(rng)
        assert 8 <= len(corners) <= 14
        angle = np.unwrap(np.arctan2(corners[:, 1], corners[:, 0]))
        assert np.all(np.diff(angle) > 0) and angle[-1] - angle[0] < 2 * np.pi
        outline = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1).sum()
        assert LENGTH_RANGE[0] - 1 <= outline <= LENGTH_RANGE[1] + 1


def test_a_band_that_cannot_be_filled_stops(monkeypatch):
    monkeypatch.setattr(generate, "MAX_DRAWS", 3)
    with pytest.raises(RuntimeError, match="3 draws"):
        generate_roads(make_rng(0), 10)


# ── the hairpin band (limitation L12.1, ADR-146) ──────────────────────────────────────────────


def test_the_hairpin_band_lies_below_the_tight_one_and_the_old_bands_are_unchanged():
    assert BANDS == {"gentle": (22.5, 35.0), "tight": (11.0, 18.0)}
    assert HAIRPIN_BANDS == {**BANDS, "hairpin": (8.0, 11.0)}
    cases = {7.9: None, 8.0: "hairpin", 10.9: "hairpin", 11.0: "tight", 22.5: "gentle"}
    assert {r: band_of(r, HAIRPIN_BANDS) for r in cases} == cases
    assert band_of(9.0) is None  # without the option a hairpin is thrown away, as before


def test_the_briefs_example_a_hairpin_allows_8_5_metres_a_second():
    assert np.sqrt(9.0 * 8.0) == pytest.approx(8.485, abs=1e-3)
    assert np.sqrt(9.0 * 11.0) == pytest.approx(9.950, abs=1e-3)


def test_hairpin_roads_are_in_their_band_and_the_other_bands_keep_their_draws():
    roads = generate_roads(
        make_rng(5), {"gentle": 1, "tight": 1, "hairpin": 2}, bands=HAIRPIN_BANDS
    )
    assert [r.name for r in roads][-4:] == [
        "hairpin_01",
        "hairpin_01_mirror",
        "hairpin_02",
        "hairpin_02_mirror",
    ]
    for road in roads:
        radius = tightest_radius(Track.from_dict(road.track))
        low, high = HAIRPIN_BANDS[road.band]
        assert low <= radius < high
    # Accepting a draw into gentle or tight does not depend on a hairpin band existing: with
    # the same seed the first gentle and tight roads are the same as without it.
    old = generate_roads(make_rng(5), 1)
    assert [r.track for r in roads if r.band != "hairpin"] == [r.track for r in old]


def test_bands_that_overlap_or_are_empty_are_refused():
    for bad in ({"a": (8.0, 12.0), "b": (11.0, 18.0)}, {"a": (12.0, 12.0)}, {}):
        with pytest.raises(ValueError, match="band"):
            generate_roads(make_rng(0), 1, bands=bad)


# ── the 40 roads of Study S11 ───────────────────────────────────────────────────────────────


def test_the_committed_files_are_what_the_script_writes(script):
    built = script.build()
    assert len(built) == 40
    assert set(built) == {p.name for p in GENERATED.glob("*.json")}
    for name, text in built.items():
        assert (GENERATED / name).read_text(encoding="utf-8") == text, name


def test_every_road_is_in_its_band_and_held_out(roads):
    for road, track in roads:
        low, high = BANDS[road.band]
        # a mirror image is the same road up to rounding in the last digits
        assert low - 1e-6 <= tightest_radius(track) < high, road.name
        assert LENGTH_RANGE[0] <= track.length <= LENGTH_RANGE[1]
        assert (track.split, track.width) == ("heldout", 12.0)
    for band in BANDS:
        assert sum(road.band == band for road, _ in roads) == 20


def test_originals_turn_left_like_the_training_loop_and_mirrors_right(roads):
    for (road, track), (other, mirror) in zip(roads[::2], roads[1::2], strict=True):
        assert (road.mirrored, other.mirrored) == (False, True)
        assert other.road_id == road.road_id == road.name and other.band == road.band
        assert _turns(track).sum() == pytest.approx(2 * np.pi)
        assert mirror.length == pytest.approx(track.length, abs=1e-9)
        assert _turns(mirror) == pytest.approx(-_turns(track), abs=1e-9)


def test_every_road_can_be_driven_well_inside_its_time_limit(roads):
    ideal = _load(Path(__file__).with_name("test_track_set.py")).ideal_lap_time
    for road, track in roads[::2]:
        ratio = 2.0 * ideal(track) / time_limit_for(track.length)
        assert ratio <= 0.75, road.name


def test_the_exam_does_not_see_the_generated_roads():
    assert not {p.name for p in (ROOT / "tracks").glob("*.json")} & {
        p.name for p in GENERATED.glob("*.json")
    }
