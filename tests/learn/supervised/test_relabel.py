"""Relabelling a dataset (limitation L6.7, ADR-121): the states stay, every label becomes the
expert's answer to that state, and a dataset whose readings cannot be recomputed is refused."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.env.experts import EXPERTS, make_expert
from neurodrive.env.track import Track
from neurodrive.env.world import World, WorldConfig
from neurodrive.learn.hybrid.distill import total_experience
from neurodrive.learn.supervised.demos import (
    ARRAY_FIELDS,
    DemoDataset,
    record_expert,
    relabel_dataset,
    save_dataset,
)

TRACKS = Path(__file__).resolve().parents[3] / "tracks"
LOOP = Track.from_json(TRACKS / "train_loop_01.json")


def drives(tracks, n: int = 2, params=EXPERTS["expert"]) -> DemoDataset:
    """``n`` drives of 4 s from crooked starts."""
    return record_expert(
        tracks,
        start_fractions=(),
        lateral_offsets=(),
        random_starts=n,
        seed=5,
        random_lateral_m=3.0,
        random_heading_rad=0.3,
        random_overspeed_mps=8.0,
        random_cut_s=4.0,
        params=params,
    )


@pytest.fixture(scope="module")
def recorded() -> DemoDataset:
    return drives(LOOP)


# ── placing cars ────────────────────────────────────────────────────────────────────────────


def test_cars_are_placed_exactly_where_they_were_recorded(recorded):
    world = World(LOOP, WorldConfig.for_track(LOOP))
    world.place(recorded.x, recorded.y, recorded.psi, recorded.v)
    assert world.n == recorded.n_frames
    for mine, stored in (
        (world.cars.x, recorded.x),
        (world.cars.y, recorded.y),
        (world.cars.psi, recorded.psi),
        (world.cars.v, recorded.v),
    ):
        np.testing.assert_array_equal(mine, stored)
    assert np.all(world.progress == 0) and world.step_count == 0
    ds = world.step(np.zeros(world.n), np.ones(world.n))  # and they can drive on from there
    moving = recorded.v > 1.0
    np.testing.assert_allclose(ds[moving], recorded.v[moving] / 30, rtol=0.35)


# ── the labels ──────────────────────────────────────────────────────────────────────────────


def test_the_experts_own_drives_get_the_experts_labels_back(recorded):
    made = relabel_dataset(LOOP, recorded)
    np.testing.assert_allclose(made.label, recorded.label, atol=1e-9)
    for name in ARRAY_FIELDS:
        if name != "label":
            np.testing.assert_array_equal(getattr(made, name), getattr(recorded, name))


def test_every_wrong_label_is_replaced(recorded):
    """Somebody who always steers full left with the accelerator down."""
    wrong = replace(recorded, label=np.tile([-1.0, 1.0], (recorded.n_frames, 1)))
    made = relabel_dataset(LOOP, wrong)
    np.testing.assert_allclose(made.label, recorded.label, atol=1e-9)
    assert np.all(wrong.label == [-1.0, 1.0])  # the source is left as it was


def test_the_worked_example(recorded):
    """18.7 m/s where the expert plans 12.7: 0.5 x (12.7 - 18.7) = -3, limited to -1."""
    world = World(LOOP, WorldConfig.for_track(LOOP))
    expert = EXPERTS["expert"]
    plan = make_expert(world, expert).v_ref
    i = int(np.argmin(np.abs(plan - 12.7)))
    x, y, psi = LOOP.point_at(LOOP.s[i : i + 1])
    for speed, answer in ((plan[i] + 6.0, -1.0), (plan[i] + 1.0, -0.5), (plan[i] - 6.0, 1.0)):
        world.place(x, y, psi, np.array([speed]))
        label = np.clip(make_expert(world, expert).label(), -1.0, 1.0)
        assert label[0, 1] == pytest.approx(answer, abs=0.05)


def test_several_roads_and_another_expert():
    roads = [
        Track.from_json(TRACKS / "training" / f"{n}.json")
        for n in ("train_gentle_01", "train_tight_01")
    ]
    mild, racing = drives(roads, n=4), EXPERTS["racing_expert"]
    made = relabel_dataset(roads, mild, racing)
    assert made.roads == mild.roads and made.meta["dataset_version"] == 2
    assert made.meta["teacher"]["labeller"] == "racing_expert"
    assert np.abs(made.label - mild.label).max() > 0.5  # it answers differently
    back = relabel_dataset(roads, made)  # and the first expert can be asked again
    np.testing.assert_allclose(back.label, mild.label, atol=1e-9)
    assert back.meta["teacher"]["driver"] == mild.meta["teacher"]  # who drove, not who answered


# ── the metadata and what is refused ────────────────────────────────────────────────────────


def test_the_metadata_names_both_teachers(recorded, tmp_path):
    folder = save_dataset(recorded, tmp_path, "mine", provenance={"merged_from": ["a", "b"]})
    source = DemoDataset.load(folder)
    meta = relabel_dataset(LOOP, source).meta
    assert meta["teacher"]["kind"] == "relabelled" and meta["teacher"]["labeller"] == "expert"
    assert meta["teacher"]["driver"]["kind"] == "expert"
    assert meta["relabelled_from"] == folder.name
    assert meta["teacher_queries"] == meta["demo_frames"] == source.n_frames
    assert not {"dataset_id", "tag", "created_at", "merged_from"} & set(meta)
    assert meta["episodes"] == source.meta["episodes"]


def test_other_readings_are_refused(recorded):
    seen = recorded.observation.copy()
    seen[-1, 3] += 1e-6  # one ray of one frame, 50 micrometres
    with pytest.raises(ValueError, match="differ from the stored ones"):
        relabel_dataset(LOOP, replace(recorded, observation=seen))


def test_other_roads_are_refused(recorded):
    mirror = Track.from_json(TRACKS / "train_loop_01_mirror.json")
    with pytest.raises(ValueError, match="held-out track"):
        relabel_dataset(mirror, recorded)
    with pytest.raises(ValueError, match="was recorded on"):
        relabel_dataset(Track.from_json(TRACKS / "monza_cw.json"), recorded)


# ── the command ─────────────────────────────────────────────────────────────────────────────


def test_the_command_writes_a_new_dataset(recorded, tmp_path):
    source = save_dataset(recorded, tmp_path, "mine")
    args = ["demo-relabel", "expert-mine", "--datasets-dir", str(tmp_path)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "every sensor reading as recorded" in result.stdout
    (made,) = [p for p in tmp_path.iterdir() if p != source]
    assert made.name.endswith("-relabelled-mine")
    assert DemoDataset.load(made).meta["relabelled_from"] == source.name
    result = CliRunner().invoke(app, [*args, "--expert", "nobody"])
    assert result.exit_code == 2 and "unknown expert" in result.output
    result = CliRunner().invoke(
        app, ["demo-relabel", "keyboard-x", "--datasets-dir", str(tmp_path)]
    )
    assert result.exit_code == 2 and "no dataset" in result.output


def test_a_trained_drivers_cost_is_still_counted(recorded):
    cost = {"env_steps": 1000, "demo_frames": 200, "teacher_queries": 0}
    meta = recorded.meta | {"teacher": {"kind": "network", "params": {"cost": cost}}}
    made = relabel_dataset(LOOP, replace(recorded, meta=meta))
    assert total_experience(made) == 1200 + recorded.n_frames
    assert total_experience(relabel_dataset(LOOP, recorded)) == recorded.n_frames
