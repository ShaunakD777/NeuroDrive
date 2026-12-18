"""Tests for the 23 real circuits in tracks/circuits/ (limitation L5.1a, ADR-107)."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neurodrive.env.experts import ScriptedExpert
from neurodrive.env.track import TRACK_VERSION, Track
from neurodrive.experiment.exam import EXAM_V1, exam_track
from neurodrive.learn.evolution.random_search import training_roads

ROOT = Path(__file__).resolve().parents[2]
CIRCUITS = ROOT / "tracks" / "circuits"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCRIPT = _load(ROOT / "scripts" / "make_circuits.py")
SLUGS = [c.slug for c in SCRIPT.CIRCUITS]


def test_there_are_23_circuits_each_with_its_source_and_the_notice():
    assert len(SLUGS) == 23 == len(set(SLUGS))
    assert "suzuka" not in SLUGS  # dropped by the phase decision
    assert sorted(p.stem for p in CIRCUITS.glob("circuit_*.json")) == sorted(
        f"circuit_{s}" for s in SLUGS
    )
    for circuit in SCRIPT.CIRCUITS:
        source = json.loads((SCRIPT.SOURCE_DIR / f"{circuit.source}.geojson").read_text("utf-8"))
        assert source["features"][0]["geometry"]["type"] == "LineString"
    notice = (CIRCUITS / "NOTICE.md").read_text(encoding="utf-8")
    assert "MIT License" in notice and "Copyright (c) 2019-2025 Tomislav Bacinger" in notice
    commit = SCRIPT.SOURCE.split("commit ")[1].split()[0]  # the pinned source commit
    assert len(commit) == 40 and commit in notice


@pytest.mark.parametrize("slug", SLUGS)
def test_every_circuit_is_a_v2_test_road_12_m_wide_starting_at_s0_0(slug):
    track = Track.from_json(CIRCUITS / f"circuit_{slug}.json")
    assert track.name == f"circuit_{slug}"
    assert (track.version, track.split, track.width) == (TRACK_VERSION, "heldout", 12.0)
    assert track.start_s0 == 0.0 and track.start_direction == 1
    assert 3000.0 < track.length < 7500.0  # real size: Monaco is 3.3 km, Spa 7.0 km


@pytest.mark.parametrize("slug", SLUGS)
def test_every_circuit_passes_the_shape_checks(slug):
    track = Track.from_json(CIRCUITS / f"circuit_{slug}.json")
    radius, gap = SCRIPT.check(track)
    assert radius >= SCRIPT.MIN_RADIUS  # 9 m: the tightest bend
    assert gap >= SCRIPT.MIN_GAP  # 14 m between parts more than 100 m apart along the road


def test_the_check_finds_a_bend_too_tight_and_two_parts_too_close():
    # A stadium: two 200 m straights joined by half circles of radius r, so its straights are
    # 2r apart (more than 100 m apart along the road) and its tightest bend is about r.
    # r = 6.9 m fails both checks (bend 6.9 < 9 m, gap 13.8 < 14 m); r = 20 m passes both.
    def stadium(r: float) -> Track:
        turn = np.radians(np.arange(0, 181, 15))
        right = np.column_stack([200 + r * np.sin(turn), r - r * np.cos(turn)])
        left = np.column_stack([-r * np.sin(turn), r + r * np.cos(turn)])
        straight = np.arange(20, 200, 20.0)
        corners = np.vstack(
            [
                np.column_stack([np.r_[0.0, straight], np.zeros(10)]),
                right,
                np.column_stack([straight[::-1], np.full(9, 2 * r)]),
                left[:-1],
            ]
        )
        return Track.from_dict(
            {
                "name": "stadium",
                "version": 2,
                "split": "heldout",
                "width": 12,
                "start": {"s0": 0.0, "direction": 1},
                "centerline": corners.tolist(),
            }
        )

    radius, gap = SCRIPT.check(stadium(6.9))
    assert radius < SCRIPT.MIN_RADIUS and gap < SCRIPT.MIN_GAP
    radius, gap = SCRIPT.check(stadium(20.0))
    assert radius >= SCRIPT.MIN_RADIUS and gap >= SCRIPT.MIN_GAP


def test_step_3_turns_the_line_round_and_starts_it_where_asked():
    # The same closed line rolled to a start, or turned round, holds the same points.
    marina = next(c for c in SCRIPT.CIRCUITS if c.slug == "marina_bay")
    assert marina.reverse and sum(c.reverse for c in SCRIPT.CIRCUITS) == 1
    line, _ = SCRIPT.source_line(marina)
    dense, _ = SCRIPT.resample(line, 1.0)
    turned = np.roll(dense[::-1], 1, axis=0)
    assert np.array_equal(turned[0], dense[0]) and np.array_equal(turned[1], dense[-1])


def test_a_circuit_is_refused_for_training():
    track = Track.from_json(CIRCUITS / "circuit_monaco.json")
    with pytest.raises(ValueError, match="circuit_monaco' is a held-out track"):
        training_roads([track])


@pytest.mark.slow
def test_the_committed_files_are_what_the_script_writes():
    files = SCRIPT.build()
    assert sorted(files) == sorted(p.name for p in CIRCUITS.glob("circuit_*.json"))
    for name, text in files.items():
        assert (CIRCUITS / name).read_text(encoding="utf-8") == text, name


@pytest.mark.slow
@pytest.mark.parametrize("slug", SLUGS)
def test_the_expert_finishes_one_lap_from_all_five_starts(slug):
    track = Track.from_json(CIRCUITS / f"circuit_{slug}.json")
    spec = replace(EXAM_V1, target_laps=1, lateral_offsets=(0.0,))
    part, _ = exam_track(track, ScriptedExpert, spec)
    assert [e["completed"] for e in part.episodes] == [True] * 5
