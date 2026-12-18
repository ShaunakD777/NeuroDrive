"""A config's list of training roads (limitation L5.1a, ADR-106): ``fitness.tracks`` and
``environment.tracks``, what a run folder stores, and what the runner builds from it."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from neurodrive.experiment.compare import (
    Checkpoint,
    RunSeries,
    select_checkpoint,
    selection_steps,
    trained_on_several_roads,
)
from neurodrive.experiment.config import ConfigError, load_config, parse_config, resolved
from neurodrive.experiment.runner import learner_from_config, rl_env
from neurodrive.learn.rl.rollout import MultiTrackEnv, TrackEnv

ROOT = Path(__file__).resolve().parents[2]
TEN = [f"training/{p.stem}" for p in sorted((ROOT / "tracks" / "training").glob("*.json"))]
SCORE = ("random_search", "ga", "es", "neat")
REWARD = ("reinforce", "actor_critic", "ppo")


def shipped(method: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"{method}.yaml").read_text(encoding="utf-8"))


def with_roads(method: str, roads: list[str]) -> dict:
    data = shipped(method)
    section = "environment" if method in REWARD else "fitness"
    del data[section]["track"]
    data[section]["tracks"] = roads
    return data


def test_the_ten_training_roads_exist():
    assert len(TEN) == 10


@pytest.mark.parametrize("method", SCORE + REWARD)
def test_a_config_lists_its_roads_and_stores_them(method):
    config = parse_config(with_roads(method, TEN))
    section = config.environment if method in REWARD else config.fitness
    assert section.track is None and section.tracks == TEN and section.roads == TEN
    stored = resolved(config)
    again = parse_config(stored)
    assert resolved(again) == stored  # the run folder's config reads back the same


@pytest.mark.parametrize("method", SCORE + REWARD)
def test_a_one_road_config_is_stored_as_before(method):
    stored = resolved(load_config(ROOT / "configs" / f"{method}.yaml"))
    section = stored["environment" if method in REWARD else "fitness"]
    assert section["track"] == "train_loop_01" and "tracks" not in section


@pytest.mark.parametrize("method", ("ga", "ppo"))
def test_track_and_tracks_together_are_refused(method):
    data = with_roads(method, TEN)
    data["environment" if method == "ppo" else "fitness"]["track"] = "train_loop_01"
    with pytest.raises(ConfigError, match="either track"):
        parse_config(data)


@pytest.mark.parametrize(
    ("road", "word"),
    [
        ("validation/val_gentle_01", "validation road"),
        ("test/test_tight_03", "held-out track"),
        ("monza_ccw", "held-out track"),
        ("generated/gentle_01", "held-out track"),
        ("circuits/circuit_monaco", "held-out track"),
    ],
)
@pytest.mark.parametrize("method", ("random_search", "ga", "es", "neat", "ppo"))
def test_a_road_that_is_not_for_training_is_refused(method, road, word):
    with pytest.raises(ConfigError, match=word):
        parse_config(with_roads(method, [*TEN[:2], road]))


def test_a_road_twice_too_many_roads_and_bad_names_are_refused():
    with pytest.raises(ConfigError, match="twice"):
        parse_config(with_roads("ga", [TEN[0], TEN[0]]))
    too_few_starts = with_roads("ga", TEN)
    too_few_starts["fitness"]["lateral_offsets"] = [0.0]  # 5 starts for 10 roads
    with pytest.raises(ConfigError, match="every road needs at least one"):
        parse_config(too_few_starts)
    few_cars = with_roads("ppo", TEN)
    few_cars["environment"]["cars"] = 8
    with pytest.raises(ConfigError, match="every road needs at least one"):
        parse_config(few_cars)
    for bad in ("../train_loop_01", "training\\train_gentle_01", "nope/none"):
        with pytest.raises(ConfigError):
            parse_config(with_roads("ga", [bad]))
    with pytest.raises(ConfigError):
        parse_config(with_roads("ga", []))


@pytest.mark.parametrize("method", SCORE)
def test_the_runner_gives_a_score_learner_every_road(method):
    learner = learner_from_config(with_roads(method, TEN))
    assert [road.name for road in learner.tracks] == [name.split("/")[1] for name in TEN]
    assert learner.track is learner.tracks[0]


def test_the_runner_builds_one_world_or_one_per_road():
    one = rl_env(parse_config(shipped("ppo")))
    several = rl_env(parse_config(with_roads("ppo", TEN)))
    assert isinstance(one, TrackEnv) and isinstance(several, MultiTrackEnv)
    assert [len(cars) for cars in several.cars_of] == [2] * 10  # 20 cars, two per road


@pytest.mark.slow
@pytest.mark.parametrize("method", REWARD)
def test_an_rl_learner_on_ten_roads_is_deterministic(method):
    data = with_roads(method, TEN)

    def run():
        learner = learner_from_config(data)
        results = [learner.train_unit() for _ in range(2)]
        return results, learner.state()

    (first, s1), (second, s2) = run(), run()
    assert [r.metrics for r in first] == [r.metrics for r in second]
    assert [r.env_steps for r in first] == [r.env_steps for r in second]
    for key in s1.arrays:
        np.testing.assert_array_equal(s1.arrays[key], s2.arrays[key])


def test_the_training_rule_of_a_multi_road_run_reads_its_own_training_roads():
    """Limitation L5.2: the exam's training row is a road such a run never saw, so the rule reads
    (T, G) from its training-road drives, and asks for them when they are missing."""
    assert trained_on_several_roads({"fitness": {"tracks": TEN}})
    assert trained_on_several_roads({"environment": {"track": None, "tracks": TEN}})
    assert not trained_on_several_roads({"fitness": {"track": "train_loop_01"}})
    assert not trained_on_several_roads({"method": "imitation"})
    a = Checkpoint(0, {}, {"training_completion": 1.0, "training_progress": 1.0})
    b = Checkpoint(5, {}, {"training_completion": 0.0, "training_progress": 0.1})
    series = RunSeries("r", "ga", "r", 0, 1, (a, b), None)
    assert select_checkpoint(series, "training") == a  # the exam's training row
    several = replace(series, several_roads=True)
    with pytest.raises(ValueError, match="nd validate --run r"):
        select_checkpoint(several, "training")
    assert select_checkpoint(several, "last") == b
    roads = replace(
        several,
        checkpoints=(
            replace(a, roads_training=(0.8, 1.0), roads_training_steps=100),
            replace(b, roads_training=(0.9, 0.95), roads_training_steps=50),
        ),
    )
    assert select_checkpoint(roads, "training").unit == 5  # its own roads, not the exam's row
    assert selection_steps(roads, "training") == 150
    one = replace(several, checkpoints=(a,))
    assert select_checkpoint(one, "training") == a  # nothing to choose from
