"""Tests for DAgger on several training roads (limitation L5.1b, ADR-108): car c collects on road
c mod K, each road's starts drawn from the "collect" generator in turn."""

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.rng import make_rng
from neurodrive.env.track import Track
from neurodrive.env.world import World, WorldConfig
from neurodrive.experiment.compare import trained_on_several_roads
from neurodrive.experiment.config import ConfigError, parse_config, resolved
from neurodrive.learn.supervised.dagger import (
    DaggerLearner,
    DaggerSettings,
    collect,
    collected_dataset,
)
from neurodrive.learn.supervised.demos import DemoDataset, episode_roads, record_expert, road_file
from neurodrive.learn.supervised.imitation import ImitationSettings

A, B = "train_gentle_01", "train_gentle_02"
IMITATION = ImitationSettings(batch_size=512)
SETTINGS = DaggerSettings(imitation=IMITATION, epochs_per_round=1, random_starts=4)


def road(name: str) -> Track:
    return Track.from_json(road_file(name))


@pytest.fixture(scope="module")
def roads() -> list[Track]:
    return [road(A), road(B)]


@pytest.fixture(scope="module")
def demo(roads) -> DemoDataset:
    """A small expert dataset on both roads: 2 exam-like and 2 random starts, one lap."""
    data = record_expert(
        roads,
        start_fractions=(0.0, 0.5),
        lateral_offsets=(0.0,),
        random_starts=2,
        seed=0,
        target_laps=1,
    )
    data.meta["dataset_id"] = "20261218-000000-expert-roads"
    return data


def test_four_cars_on_two_roads_the_worked_example(roads):
    """Cars 0 and 2 on A, 1 and 3 on B; A's two starts are drawn first; M is the frames' sum."""
    network = init_network(IMITATION.spec, make_rng(0))
    found = collect(network, roads, make_rng(7), n_starts=4, target_laps=1, first_episode=10)
    assert [e["index"] for e in found.episodes] == [10, 11, 12, 13]
    assert [e["track"] for e in found.episodes] == [A, B, A, B]
    rng, drawn = make_rng(7), {}
    for name in (A, B):
        world = World(road(name), WorldConfig.for_track(road(name), 1))
        world.reset(n=2, rng=rng, random_s0=True, lateral_jitter=1.0, heading_jitter=0.1)
        drawn[name] = world.start["s0"]
    got = [e["start_s0_m"] for e in found.episodes]
    assert np.allclose(got, [drawn[A][0], drawn[B][0], drawn[A][1], drawn[B][1]])
    assert found.n_frames == sum(e["frames"] for e in found.episodes)
    assert np.array_equal(
        found.frames["episode"], np.repeat([10, 11, 12, 13], [e["frames"] for e in found.episodes])
    )


def test_a_list_of_one_road_collects_what_the_road_alone_collects(roads):
    network = init_network(IMITATION.spec, make_rng(1))
    alone = collect(network, roads[0], make_rng(3), n_starts=3, target_laps=1)
    listed = collect(network, roads[:1], make_rng(3), n_starts=3, target_laps=1)
    assert alone.episodes == listed.episodes and "track" not in alone.episodes[0]
    for name, values in alone.frames.items():
        assert np.array_equal(values, listed.frames[name])
    assert np.array_equal(alone.action, listed.action)


def test_fewer_cars_than_roads_and_other_roads_are_refused(roads, demo):
    network = init_network(IMITATION.spec, make_rng(0))
    with pytest.raises(ValueError, match="every road needs at least one car"):
        collect(network, roads, make_rng(0), n_starts=1, target_laps=1)
    with pytest.raises(ValueError, match="every road needs at least one car"):
        DaggerLearner(
            DaggerSettings(imitation=IMITATION, random_starts=1), demo, roads, make_rng(0)
        )
    with pytest.raises(ValueError, match="validation road"):
        DaggerLearner(SETTINGS, demo, [roads[0], road("val_tight_01")], make_rng(0))


def test_dagger_on_two_roads_is_deterministic_and_saves_a_dataset_v2(roads, demo):
    def two_rounds() -> DaggerLearner:
        learner = DaggerLearner(SETTINGS, demo, roads, make_rng(5))
        learner.train_unit()
        learner.train_unit()
        return learner

    a, b = two_rounds(), two_rounds()
    for name, values in a.collected.items():
        assert np.array_equal(values, b.collected[name])
    assert all(
        np.array_equal(x, y) for x, y in zip(a.network.weights, b.network.weights, strict=True)
    )
    saved = collected_dataset(a)
    assert saved is not None
    assert saved.meta["dataset_version"] == 2 and saved.roads == [A, B]
    assert episode_roads(saved.meta) == [A, B, A, B]
    assert {e["round"] for e in saved.meta["episodes"]} == {2}
    assert set(saved.meta["world_configs"]) == {A, B}


# ── the config and Compare's rule ───────────────────────────────────────────────────────────


def dagger_config(**dagger) -> dict:
    return {
        "method": "dagger",
        "data": {"dataset": "expert-default"},
        "dagger": {"rounds": 2, **dagger},
        "optimizer": {"name": "adam", "learning_rate": 0.003},
    }


def test_dagger_tracks_in_the_config():
    one = parse_config(dagger_config())
    assert one.dagger.roads == ["train_loop_01"] and "tracks" not in resolved(one)["dagger"]
    roads = [f"training/{A}", f"training/{B}"]
    several = parse_config(dagger_config(tracks=roads))
    assert several.dagger.roads == roads and several.dagger.track is None
    assert resolved(several)["dagger"]["tracks"] == roads
    for bad, why in [
        ({"track": "train_loop_01", "tracks": roads}, "not both"),
        ({"tracks": [roads[0], roads[0]]}, "twice"),
        ({"tracks": [roads[0], "validation/val_gentle_01"]}, "validation road"),
        ({"tracks": roads, "random_starts": 1}, "every road needs at least one"),
    ]:
        with pytest.raises(ConfigError, match=why):
            parse_config(dagger_config(**bad))


def test_compare_sees_dagger_tracks_and_a_dataset_on_several_roads():
    assert not trained_on_several_roads({"dagger": {"track": "train_loop_01"}}, {})
    assert trained_on_several_roads({"dagger": {"track": None, "tracks": [A, B]}}, {})
    meta = {"dataset": {"id": "x", "tracks": [A, B]}}
    assert trained_on_several_roads({"method": "imitation"}, meta)
    assert not trained_on_several_roads({"method": "imitation"}, {"dataset": {"id": "x"}})
