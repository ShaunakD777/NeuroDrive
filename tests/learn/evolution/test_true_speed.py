"""Tests for the ``true_speed`` score (limitation L7.2, ADR-124).

A finish is timed as if the car had driven two full centreline laps at the average speed it really
drove, so a shorter way round earns nothing. The old formulas, and the files of runs that use them,
stay as they were.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.network import Network
from neurodrive.env.track import Track
from neurodrive.env.world import Status
from neurodrive.experiment.baselines import hand_neuron_network, load_hand_neuron
from neurodrive.experiment.config import parse_config, to_ga_settings
from neurodrive.experiment.runner import train_ga_run
from neurodrive.learn.evolution.random_search import (
    FITNESS_FORMULAS,
    RandomSearchSettings,
    evaluate,
    start_fitness,
)

REPO = Path(__file__).resolve().parents[3]
TRACK = Track.from_json(REPO / "tracks" / "train_loop_01.json")
TWO_LAPS, LIMIT = 1462.0, 92.0


def score(distance, t, formula="true_speed", p=1.0, done=True) -> float:
    return float(start_fitness([p], [done], [t], LIMIT, formula, [distance], TWO_LAPS)[0])


def test_the_briefs_worked_example():
    middle, inside = 1462.0 / 21.0, 1433.0 / 20.8  # seconds: 69.62 and 68.89
    # today the slower car on the inside wins ...
    assert score(1462.0, middle, "time_bonus") == pytest.approx(1.243, abs=5e-4)
    assert score(1433.0, inside, "time_bonus") == pytest.approx(1.251, abs=5e-4)
    # ... with the correction the faster car does: t' = 1462 / 20.8 = 70.29 s
    assert score(1462.0, middle) == score(1462.0, middle, "time_bonus")
    assert score(1433.0, inside) == pytest.approx(1.0 + 1.0 - (1462.0 / 20.8) / 92.0)
    assert score(1433.0, inside) == pytest.approx(1.236, abs=5e-4)


def test_weaving_earns_nothing():
    # 1,500 m in 71 s: the metres beyond two laps do not count, so t' = t
    assert score(1500.0, 71.0) == score(1462.0, 71.0) == score(1500.0, 71.0, "time_bonus")


def test_a_finish_never_scores_below_one():
    # a slow car on the inside at the very limit: t' = 92 * 1462 / 1400 > 92 s
    assert score(1400.0, 92.0) == 1.0


def test_an_unfinished_drive_scores_its_progress():
    assert score(400.0, np.nan, p=0.3, done=False) == 0.3
    assert score(0.0, np.nan, p=0.0, done=False) == 0.0  # never moved: no division by zero


def test_the_score_needs_the_distance():
    with pytest.raises(ValueError, match="distance"):
        start_fitness([1.0], [True], [69.0], LIMIT, "true_speed")
    # the other formulas do not look at it
    for formula in FITNESS_FORMULAS:
        if formula != "true_speed":
            plain = start_fitness([1.0], [True], [69.0], LIMIT, formula)
            assert score(1300.0, 69.0, formula) == plain[0]


@pytest.mark.slow
def test_the_evaluation_measures_the_distance_and_scores_with_it():
    """The hand-wired neuron drives a little more than two centreline laps, so its score does not
    change; with its steering biased to the left, the inside of the loop, it drives fewer metres
    and loses the seconds that saved."""
    neuron = hand_neuron_network(load_hand_neuron())
    genome = neuron.flatten()
    genome[-2] -= 0.4  # the steer bias: negative turns left
    left = Network.unflatten(neuron.spec, genome)
    settings = RandomSearchSettings(
        spec=neuron.spec, start_fractions=(0.0, 0.5), lateral_offsets=(0.0,)
    )
    old = evaluate([neuron, left], TRACK, settings)
    new = evaluate([neuron, left], TRACK, replace(settings, fitness_formula="true_speed"))
    assert (old.status == Status.FINISHED).all()
    for name in ("progress_frac", "status", "finish_time", "distance"):
        assert np.array_equal(getattr(old, name), getattr(new, name)), name
    assert old.env_steps == new.env_steps
    two_laps = 2 * TRACK.length
    assert (new.distance > 0.9 * two_laps).all() and (new.distance < 1.1 * two_laps).all()
    t = new.finish_time * two_laps / np.minimum(new.distance, two_laps)
    assert new.per_start == pytest.approx(1.0 + 1.0 - t / LIMIT)
    assert (new.distance[0] > two_laps).all() and np.array_equal(new.per_start[0], old.per_start[0])
    assert (new.distance[1] < two_laps).all() and (new.per_start[1] < old.per_start[1]).all()


def small_config(formula: str) -> dict:
    return {
        "method": "ga",
        "tag": "speed",
        "population": {"size": 4, "elite": 1},
        "fitness": {
            "start_fractions": [0.0, 0.5],
            "lateral_offsets": [0.0],
            "target_laps": 1,
            "formula": formula,
        },
        "budget": {"units": 2},
        "exams": False,
    }


@pytest.mark.slow
def test_only_a_true_speed_run_saves_distances(tmp_path):
    speed = train_ga_run(parse_config(small_config("true_speed")), tmp_path / "a").store
    plain = train_ga_run(parse_config(small_config("time_bonus")), tmp_path / "b").store
    a, b = speed.load_unit_arrays("generations", 2), plain.load_unit_arrays("generations", 2)
    assert set(a) - set(b) == {"distance"} and a["distance"].shape == (4, 2)
    assert (a["distance"] > 0).any()
    assert to_ga_settings(parse_config(speed.read_config())).fitness_formula == "true_speed"
    # no car finishes in two generations of four networks: both scores are the progress, so
    # everything else is the same
    assert not (a["status"] == Status.FINISHED).any()
    for key in b:
        assert np.array_equal(a[key], b[key], equal_nan=True), key
