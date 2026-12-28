"""Tests for track v2 and the training, validation and test road sets (L5.1a, ADR-105)."""

import importlib.util
from pathlib import Path

import pytest

from neurodrive.core.rng import make_rng
from neurodrive.env.generate import band_counts, generate_roads, tightest_radius, track_fields
from neurodrive.env.track import TRACK_SPLITS, TRACK_VERSION, Track, load_tracks

ROOT = Path(__file__).resolve().parents[2]
TRACKS = ROOT / "tracks"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script():
    return _load(ROOT / "scripts" / "make_road_sets.py")


def _square(version: int, split: str) -> dict:
    return {
        "name": "square",
        "version": version,
        "split": split,
        "width": 12,
        "start": {"s0": 0.0, "direction": 1},
        "centerline": [[0, 0], [100, 0], [100, 100], [0, 100]],
    }


# ── track v2 ───────────────────────────────────────────────────────────────────────────────


def test_track_v2_adds_the_validation_split_and_v1_does_not_have_it():
    assert TRACK_VERSION == 2
    assert TRACK_SPLITS == {1: ("train", "heldout"), 2: ("train", "validation", "heldout")}
    assert Track.from_dict(_square(2, "validation")).split == "validation"
    with pytest.raises(ValueError, match="split of a track v1 must be one of train, heldout"):
        Track.from_dict(_square(1, "validation"))
    for split in ("train", "heldout"):  # v1 and v2 load both of the old splits
        assert Track.from_dict(_square(1, split)).split == split
        assert Track.from_dict(_square(2, split)).version == 2


def test_every_old_track_file_is_still_v1_and_loads():
    files = sorted(TRACKS.glob("*.json")) + sorted((TRACKS / "generated").glob("*.json"))
    assert len(files) == 6 + 40
    for path in files:
        assert Track.from_json(path).version == 1


def test_load_tracks_reads_names_with_a_folder_in_order(script):
    names = ["training/train_tight_01", "train_loop_01", "training/train_gentle_01"]
    roads = load_tracks(names, TRACKS)
    assert [road.name for road in roads] == ["train_tight_01", "train_loop_01", "train_gentle_01"]


# ── the generator's count per band ─────────────────────────────────────────────────────────


def test_one_count_means_both_bands_and_a_bad_count_is_refused():
    assert band_counts(4) == {"gentle": 4, "tight": 4}
    assert band_counts({"gentle": 3, "tight": 2}) == {"gentle": 3, "tight": 2}
    for bad in ({"gentle": 3}, {"gentle": 0, "tight": 2}, {"gentle": 1, "tight": True}, 0):
        with pytest.raises(ValueError):
            band_counts(bad)


def test_the_same_counts_written_two_ways_draw_the_same_roads():
    one = generate_roads(make_rng(7), 2)
    two = generate_roads(make_rng(7), {"gentle": 2, "tight": 2})
    assert [r.track for r in one] == [r.track for r in two]


def test_a_count_per_band_gives_that_many_roads_with_split_version_and_prefix():
    roads = generate_roads(make_rng(7), {"gentle": 1, "tight": 2}, "validation", 2, "val_")
    assert [r.name for r in roads] == [
        "val_gentle_01",
        "val_gentle_01_mirror",
        "val_tight_01",
        "val_tight_01_mirror",
        "val_tight_02",
        "val_tight_02_mirror",
    ]
    assert {(r.track["split"], r.track["version"]) for r in roads} == {("validation", 2)}
    with pytest.raises(ValueError, match="cannot have split"):
        track_fields("x", [[0, 0], [1, 0], [1, 1], [0, 1]], split="validation", version=1)


# ── the three sets ─────────────────────────────────────────────────────────────────────────


def test_the_committed_files_are_what_the_script_writes(script):
    files = script.build()
    assert len(files) == 10 + 8 + 40 + 60
    on_disk = {
        path.relative_to(TRACKS).as_posix(): path.read_text(encoding="utf-8")
        for folder in ("training", "validation", "test", "final")
        for path in sorted((TRACKS / folder).glob("*.json"))
    }
    assert on_disk == files


@pytest.mark.parametrize(
    ("folder", "split", "gentle", "tight", "hairpin"),
    [
        ("training", "train", 3, 2, 0),
        ("validation", "validation", 2, 2, 0),
        ("test", "heldout", 10, 10, 0),
        ("final", "heldout", 10, 10, 10),  # limitation L12.1, ADR-146
    ],
)
def test_each_set_has_its_split_counts_bands_and_mirrors(folder, split, gentle, tight, hairpin):
    roads = [Track.from_json(p) for p in sorted((TRACKS / folder).glob("*.json"))]
    assert {(r.split, r.version) for r in roads} == {(split, 2)}
    names = [r.name for r in roads]
    assert sum("_gentle_" in n for n in names) == 2 * gentle
    assert sum("_tight_" in n for n in names) == 2 * tight
    assert sum("_hairpin_" in n for n in names) == 2 * hairpin
    assert sum(n.endswith("_mirror") for n in names) == gentle + tight + hairpin
    band = {"_gentle_": (22.5, 35.0), "_tight_": (11.0, 18.0), "_hairpin_": (8.0, 11.0)}
    for road in roads:
        low, high = next(b for key, b in band.items() if key in road.name)
        assert low <= tightest_radius(road) < high
        assert 600.0 <= road.length <= 1200.0


def test_no_road_name_is_in_two_sets_and_the_sets_share_no_shape():
    by_set = {
        folder: [Track.from_json(p) for p in sorted((TRACKS / folder).glob("*.json"))]
        for folder in ("training", "validation", "test", "final", "generated")
    }
    names = [r.name for roads in by_set.values() for r in roads]
    assert len(names) == len(set(names))
    shapes = [tuple(map(tuple, r.corners)) for roads in by_set.values() for r in roads]
    assert len(shapes) == len(set(shapes))


def test_the_exam_and_the_app_do_not_see_the_road_sets():
    top = {p.stem for p in TRACKS.glob("*.json")}
    assert not any(n.startswith(("train_gentle", "val_", "test_", "final_")) for n in top)
