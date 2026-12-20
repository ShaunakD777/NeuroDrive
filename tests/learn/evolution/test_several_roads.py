"""Fitness on several training roads (limitation L5.1a, ADR-106): start k on road k mod K."""

from dataclasses import replace

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.rng import make_rng
from neurodrive.env.track import Track, load_tracks
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.learn.evolution.es import ESLearner, ESSettings
from neurodrive.learn.evolution.ga import GALearner, GASettings, evaluate_genomes
from neurodrive.learn.evolution.neat.learner import NeatLearner, NeatSettings
from neurodrive.learn.evolution.random_search import (
    RandomSearchLearner,
    RandomSearchSettings,
    evaluate,
    road_of_start,
    start_fitness,
    training_roads,
)

TRAINING = [f"training/train_{b}_{i:02d}" for b, i in (("gentle", 1), ("tight", 1))]


@pytest.fixture(scope="module")
def two_roads() -> tuple[Track, ...]:
    return load_tracks(TRAINING, DEFAULT_TRACKS_DIR)


@pytest.fixture(scope="module")
def other_roads() -> dict[str, Track]:
    names = {"validation": "validation/val_gentle_01", "test": "test/test_tight_01"}
    return {k: load_tracks([v], DEFAULT_TRACKS_DIR)[0] for k, v in names.items()}


def test_the_briefs_worked_example():
    """S = 4, K = 2: road A (T = 125 s) gets starts 0 and 2, road B (T = 100 s) starts 1 and 3."""
    assert road_of_start(4, 2).tolist() == [0, 1, 0, 1]
    on_a = start_fitness([1.0, 0.5], [True, False], [100.0, np.nan], 125.0)
    on_b = start_fitness([0.3, 1.0], [False, True], [np.nan, 80.0], 100.0)
    assert on_a == pytest.approx([1.2, 0.5])
    assert on_b == pytest.approx([0.3, 1.2])
    assert np.mean([on_a[0], on_b[0], on_a[1], on_b[1]]) == pytest.approx(0.8)


def test_starts_are_dealt_round_the_roads_and_every_road_needs_one():
    assert road_of_start(10, 10).tolist() == list(range(10))
    assert road_of_start(10, 3).tolist() == [0, 1, 2, 0, 1, 2, 0, 1, 2, 0]
    assert road_of_start(5, 1).tolist() == [0] * 5
    for starts, roads in ((4, 5), (4, 0)):
        with pytest.raises(ValueError, match="every road needs at least one start"):
            road_of_start(starts, roads)


def test_each_start_drives_its_own_road_exactly_as_alone(two_roads):
    """Several roads change nothing about one car: start k's result equals that start driven
    alone on road k mod K."""
    settings = RandomSearchSettings(start_fractions=(0.0, 0.3, 0.6), lateral_offsets=(0.0, 1.5))
    rng = make_rng(4)
    networks = [init_network(settings.spec, rng) for _ in range(5)]
    both = evaluate(networks, two_roads, settings)
    s0_by_start = list(zip(*settings.starts(1.0), strict=True))  # (fraction, offset) per start
    for k, (fraction, offset) in enumerate(s0_by_start):
        alone = evaluate(
            networks,
            two_roads[k % 2],
            replace(settings, start_fractions=(fraction,), lateral_offsets=(offset,)),
        )
        np.testing.assert_array_equal(both.per_start[:, k], alone.per_start[:, 0])
        np.testing.assert_array_equal(both.status[:, k], alone.status[:, 0])
        np.testing.assert_array_equal(both.progress_frac[:, k], alone.progress_frac[:, 0])
    np.testing.assert_array_equal(both.fitness, both.per_start.mean(axis=1))


def test_one_road_in_a_list_is_the_one_road(two_roads):
    settings = RandomSearchSettings()
    rng = make_rng(5)
    networks = [init_network(settings.spec, rng) for _ in range(4)]
    alone, listed = (
        evaluate(networks, two_roads[0], settings),
        evaluate(networks, [two_roads[0]], settings),
    )
    for field in ("fitness", "per_start", "progress_frac", "status", "finish_time"):
        np.testing.assert_array_equal(getattr(alone, field), getattr(listed, field))
    assert alone.env_steps == listed.env_steps


def test_only_training_roads_are_accepted_by_every_score_learner(two_roads, other_roads):
    assert training_roads(two_roads) == two_roads
    rng = make_rng(0)
    makers = [
        lambda roads: RandomSearchLearner(RandomSearchSettings(), roads, rng),
        lambda roads: GALearner(GASettings(population=4), roads, rng),
        lambda roads: ESLearner(ESSettings(population=4), roads, rng),
        lambda roads: NeatLearner(NeatSettings(population=4), roads, rng),
        lambda roads: evaluate_genomes(np.zeros((4, 434)), roads, GASettings(population=4)),
    ]
    for make in makers:
        for kind, road in other_roads.items():
            word = "validation road" if kind == "validation" else "held-out track"
            with pytest.raises(ValueError, match=word):
                make([*two_roads, road])


def test_more_roads_than_starts_is_refused(two_roads):
    settings = RandomSearchSettings(start_fractions=(0.0,), lateral_offsets=(0.0,))
    with pytest.raises(ValueError, match="every road needs at least one start"):
        RandomSearchLearner(settings, two_roads, make_rng(0))


@pytest.mark.slow
@pytest.mark.parametrize("method", ["random_search", "ga", "es", "neat"])
def test_a_learner_on_ten_roads_is_deterministic(method):
    roads = load_tracks(
        [f"training/{p.stem}" for p in sorted((DEFAULT_TRACKS_DIR / "training").glob("*.json"))],
        DEFAULT_TRACKS_DIR,
    )
    assert len(roads) == 10

    def run():
        rng = make_rng(3)
        learner = {
            "random_search": lambda: RandomSearchLearner(
                RandomSearchSettings(candidates=4), roads, rng
            ),
            "ga": lambda: GALearner(
                GASettings(population=4, breeding=replace(GASettings().breeding, elite=1)),
                roads,
                rng,
            ),
            "es": lambda: ESLearner(ESSettings(population=4), roads, rng),
            "neat": lambda: NeatLearner(NeatSettings(population=4), roads, rng),
        }[method]()
        results = [learner.train_unit() for _ in range(2)]
        return results, learner.state()

    (first, s1), (second, s2) = run(), run()
    assert [r.metrics for r in first] == [r.metrics for r in second]
    assert [r.env_steps for r in first] == [r.env_steps for r in second]
    assert s1.arrays.keys() == s2.arrays.keys()
    for key in s1.arrays:
        np.testing.assert_array_equal(s1.arrays[key], s2.arrays[key])
