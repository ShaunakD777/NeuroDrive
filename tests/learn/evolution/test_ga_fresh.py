"""Tests for fresh starts in the GA (limitation L7.1, ADR-123): ``fitness.starts: fresh``.

Every generation draws S new starts from the run's own "starts" generator, the same for every
network of it; the starts are saved with the generation; a fixed run is as before; a killed fresh
run resumes exactly; the config stores the setting only when fresh and refuses it for the other
evolution methods; a race of a fresh generation starts where the generation drove.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from neurodrive.core.rng import child_rng, make_rng
from neurodrive.env.track import Track
from neurodrive.experiment.config import ConfigError, parse_config, resolved, to_ga_settings
from neurodrive.experiment.runner import learner_from_config, resume, train_ga_run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.evolution.ga import (
    FRESH_HEADING_RAD,
    FRESH_LATERAL_M,
    BreedingSettings,
    GALearner,
    GASettings,
    draw_fresh_starts,
    evaluate_genomes,
)
from neurodrive.learn.evolution.genome import random_genomes
from neurodrive.learn.evolution.random_search import StartPoses
from neurodrive.server.live import LiveSession, TrackLibrary
from neurodrive.server.runs import RunLibrary

REPO = Path(__file__).resolve().parents[3]
TRACK = Track.from_json(REPO / "tracks" / "train_loop_01.json")
FRESH = GASettings(
    population=4,
    start_fractions=(0.0, 0.5),
    lateral_offsets=(0.0,),
    target_laps=1,
    breeding=BreedingSettings(elite=1, mutation_rate=0.1, mutation_strength=0.2),
    starts="fresh",
)


def small_config(**fitness) -> dict:
    """A small GA config: 4 networks, 2 starts, 1 lap, exams off."""
    return {
        "method": "ga",
        "tag": "fresh",
        "population": {"size": 4, "elite": 1},
        "variation": {"mutation_rate": 0.1, "mutation_strength": 0.2},
        "fitness": {
            "start_fractions": [0.0, 0.5],
            "lateral_offsets": [0.0],
            "target_laps": 1,
            **fitness,
        },
        "budget": {"units": 3},
        "exams": False,
    }


# ── the starts ──────────────────────────────────────────────────────────────────────────────


def test_the_briefs_worked_example_places_the_starts():
    poses = StartPoses(np.array([0.25, 0.70]), np.array([0.4, -1.0]), np.array([0.05, -0.02]))
    s0, lateral, heading = poses.on(731.0)
    assert s0 == pytest.approx([182.75, 511.70])
    assert lateral.tolist() == [0.4, -1.0] and heading.tolist() == [0.05, -0.02]


def test_bad_start_poses_are_refused():
    with pytest.raises(ValueError, match="one number per start"):
        StartPoses(np.zeros(2), np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        StartPoses(np.array([1.0]), np.zeros(1), np.zeros(1))


def test_fresh_starts_lie_in_their_ranges_and_follow_the_generator():
    poses = draw_fresh_starts(make_rng(3), 1000)
    assert 0.0 <= poses.fraction.min() and poses.fraction.max() < 1.0
    assert np.abs(poses.lateral).max() <= FRESH_LATERAL_M
    assert np.abs(poses.heading).max() <= FRESH_HEADING_RAD
    again = draw_fresh_starts(make_rng(3), 1000)
    assert np.array_equal(poses.fraction, again.fraction)
    # the order of the draws: S shares, then S offsets, then S turns
    rng = make_rng(3)
    assert np.array_equal(rng.random(1000), poses.fraction)


def test_every_network_drives_the_same_fresh_starts():
    """Two identical rows score identically, and every network's start k equals that network
    driven alone from start k (a planted bug drawing starts per network fails here)."""
    genomes = random_genomes(FRESH.spec, 4, make_rng(1))
    genomes[2] = genomes[0]
    poses = draw_fresh_starts(make_rng(7), 2)
    both = evaluate_genomes(genomes, TRACK, FRESH, poses)
    assert np.array_equal(both.evaluation.per_start[0], both.evaluation.per_start[2])
    for k in range(2):
        alone = StartPoses(
            np.full(2, poses.fraction[k]),
            np.full(2, poses.lateral[k]),
            np.full(2, poses.heading[k]),
        )
        single = evaluate_genomes(genomes, TRACK, FRESH, alone)
        assert np.array_equal(single.evaluation.per_start[:, 0], both.evaluation.per_start[:, k])


def test_given_fixed_poses_score_as_the_fixed_starts():
    """The fixed starts handed over as poses (turn 0) give the fixed evaluation exactly."""
    fixed = GASettings(**{**FRESH.__dict__, "starts": "fixed"})
    genomes = random_genomes(fixed.spec, 4, make_rng(2))
    plain = evaluate_genomes(genomes, TRACK, fixed)
    poses = StartPoses(np.array([0.0, 0.5]), np.zeros(2), np.zeros(2))
    given = evaluate_genomes(genomes, TRACK, fixed, poses)
    assert np.array_equal(plain.fitness, given.fitness)
    assert np.array_equal(plain.evaluation.per_start, given.evaluation.per_start)


def test_each_generation_gets_new_starts_and_saves_them():
    learner = GALearner(FRESH, TRACK, make_rng(0))
    first, second = learner.train_unit(), learner.train_unit()
    a, b = first.arrays["generations"], second.arrays["generations"]
    assert not np.array_equal(a["start_fraction"], b["start_fraction"])
    expected = child_rng(make_rng(0), "starts")
    want = [draw_fresh_starts(expected, 2) for _ in range(2)]
    for got, poses in zip((a, b), want, strict=True):
        assert np.array_equal(got["start_fraction"], poses.fraction)
        assert np.array_equal(got["start_lateral"], poses.lateral)
        assert np.array_equal(got["start_heading"], poses.heading)
    # the elite is scored again on the new starts, so its fitness may change (drift recorded)
    assert second.metrics["elite_drift"] is not None


def test_fresh_starts_change_no_other_generator():
    """The first generation and the breeding draws are those of the fixed run (same seed)."""
    fixed = GALearner(GASettings(**{**FRESH.__dict__, "starts": "fixed"}), TRACK, make_rng(4))
    fresh = GALearner(FRESH, TRACK, make_rng(4))
    assert np.array_equal(fixed.genomes, fresh.genomes)
    assert fixed.generators.state() == fresh.generators.state()
    assert "start_generator" not in fixed.state().info
    assert "start_fraction" not in fixed.train_unit().arrays["generations"]


# ── runs, resume and the config ─────────────────────────────────────────────────────────────


def test_a_killed_fresh_run_resumes_exactly(tmp_path, monkeypatch):
    config = parse_config(small_config(starts="fresh"))
    reference = train_ga_run(config, tmp_path / "a").store
    original = GALearner.train_unit

    def dies_in_generation_2(self):
        if self.units == 1:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(GALearner, "train_unit", dies_in_generation_2)
    with pytest.raises(RuntimeError):
        train_ga_run(config, tmp_path / "b")
    monkeypatch.undo()
    (folder,) = [p for p in (tmp_path / "b").iterdir() if p.is_dir()]
    store = RunStore.open(folder)
    resume(learner_from_config(store.read_config()), store)
    assert store.read_extra_lines("population") == reference.read_extra_lines("population")
    for unit in (1, 2, 3):
        mine = store.load_unit_arrays("generations", unit)
        theirs = reference.load_unit_arrays("generations", unit)
        assert sorted(mine) == sorted(theirs)
        assert all(np.array_equal(mine[k], theirs[k], equal_nan=True) for k in theirs)


def test_the_config_stores_starts_only_when_fresh(tmp_path):
    fixed = parse_config(small_config())
    assert fixed.fitness.starts == "fixed" and "starts" not in resolved(fixed)["fitness"]
    assert to_ga_settings(fixed).starts == "fixed"
    fresh = parse_config(small_config(starts="fresh"))
    assert resolved(fresh)["fitness"]["starts"] == "fresh"
    assert to_ga_settings(fresh).starts == "fresh"
    store = train_ga_run(fixed, tmp_path).store
    assert "starts" not in yaml.safe_load((store.path / "config.yaml").read_text())["fitness"]


@pytest.mark.parametrize(
    ("method", "extra"),
    [
        ("random_search", {}),
        ("es", {}),
        ("neat", {}),
    ],
)
def test_only_the_ga_draws_fresh_starts(method, extra):
    data = {"method": method, "fitness": {"starts": "fresh"}, "budget": {"units": 1}, **extra}
    with pytest.raises(ConfigError, match="only the GA draws fresh starts"):
        parse_config(data)


def test_unknown_starts_are_refused():
    with pytest.raises(ConfigError, match="unknown fitness starts"):
        parse_config(small_config(starts="random"))
    with pytest.raises(ValueError, match="unknown starts"):
        GASettings(starts="random")


# ── the live view ───────────────────────────────────────────────────────────────────────────


def test_a_fresh_generation_races_from_its_saved_starts(tmp_path):
    """Every car of a raced fresh generation ends exactly as the GA scored it from that start."""
    store = train_ga_run(parse_config(small_config(starts="fresh")), tmp_path).store
    run = store.path.name
    library = RunLibrary(tmp_path)
    saved = store.load_unit_arrays("generations", 2)
    gen = library.ga_generation(run, 2)
    assert gen.poses is not None
    s0, lateral, heading = gen.start_pose(1, TRACK.length)
    assert s0 == saved["start_fraction"][1] * TRACK.length
    assert (lateral, heading) == (saved["start_lateral"][1], saved["start_heading"][1])
    grid = library.generation_starts(run, 2)
    assert grid.start_lateral_m == pytest.approx(saved["start_lateral"].tolist(), rel=1e-5)
    session = LiveSession(TrackLibrary(REPO / "tracks"), library)
    population = {"run": run, "unit": 2, "start": 1, "ghost_unit": None}
    command = {"type": "load_scenario", "track": "train_loop_01", "policy": "population"}
    session.handle_text(json.dumps({**command, "population": population}))
    world = session._world
    while not world.done:
        session._advance(500)
        session._frame_and_end()
    for car in range(world.n):
        assert int(world.status[car]) == int(saved["status"][car, 1])
        progress = np.clip(world.progress[car] / TRACK.length, 0.0, 1.0)
        assert progress == saved["progress"][car, 1]  # to the last digit


def test_a_fixed_generation_keeps_the_settings_starts(tmp_path):
    store = train_ga_run(parse_config(small_config()), tmp_path).store
    gen = RunLibrary(tmp_path).ga_generation(store.path.name, 1)
    assert gen.poses is None
    assert gen.start_pose(1, TRACK.length) == (0.5 * TRACK.length, 0.0, 0.0)
