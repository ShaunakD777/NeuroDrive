"""Practice under change in evolution (limitation L12.2, ADR-147): ``fitness.disturb``.

Each generation draws one condition per start (grip, drag and brakes factors and a sensor error
sigma) from the run's own "disturb" generator, the same for every network of it, and every step
one row of sensor errors per start, also shared. Off, the code path is the old one; conditions of
the normal car with sigma 0 score exactly as no conditions; a killed run resumes exactly; no other
generator's numbers change; the config stores the option only when given and refuses it for
random search and NEAT.
"""

from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.env.car import CarFactors
from neurodrive.env.disturb import Conditions, DisturbRanges, draw_conditions
from neurodrive.env.track import Track
from neurodrive.experiment.config import ConfigError, parse_config, resolved, to_ga_settings
from neurodrive.experiment.runner import learner_from_config, resume, train_es_run, train_ga_run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.evolution.es import ESLearner, ESSettings
from neurodrive.learn.evolution.ga import BreedingSettings, GALearner, GASettings, evaluate_genomes
from neurodrive.learn.evolution.genome import random_genomes
from neurodrive.learn.evolution.random_search import Disturbance

REPO = Path(__file__).resolve().parents[3]
TRACK = Track.from_json(REPO / "tracks" / "train_loop_01.json")
GA = GASettings(
    population=4,
    start_fractions=(0.0, 0.5),
    lateral_offsets=(0.0,),
    target_laps=1,
    breeding=BreedingSettings(elite=1, mutation_rate=0.1, mutation_strength=0.2),
)
DISTURBED = GASettings(**{**GA.__dict__, "disturb": DisturbRanges()})
ES = ESSettings(population=4, start_fractions=(0.0, 0.5), lateral_offsets=(0.0,), target_laps=1)


def small_config(method: str = "ga", disturb: dict | None = None, **top) -> dict:
    """A small GA or ES config: 4 networks, 2 starts, 1 lap, exams off."""
    config = {
        "method": method,
        "tag": "disturb",
        "fitness": {"start_fractions": [0.0, 0.5], "lateral_offsets": [0.0], "target_laps": 1},
        "budget": {"units": 3},
        "exams": False,
        **top,
    }
    if method == "ga":
        config["population"] = {"size": 4, "elite": 1}
        config["variation"] = {"mutation_rate": 0.1, "mutation_strength": 0.2}
    else:
        config["es"] = {"population": 4}
    if disturb is not None:
        config["fitness"]["disturb"] = disturb
    return config


def _genomes(seed: int = 0) -> np.ndarray:
    return random_genomes(GA.spec, 4, make_rng(seed), "xavier")


def _normal(s: int) -> Conditions:
    return Conditions(CarFactors.ones(s), np.zeros(s))


def _same(a, b) -> None:
    for name in ("fitness", "per_start", "progress_frac", "status", "finish_time", "env_steps"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


# ── one generation ──────────────────────────────────────────────────────────────────────────


def test_the_normal_car_with_exact_sensors_scores_as_no_disturbance():
    g = _genomes(1)
    plain = evaluate_genomes(g, TRACK, GA).evaluation
    normal = evaluate_genomes(g, TRACK, GA, None, Disturbance(_normal(2), make_rng(9))).evaluation
    _same(plain, normal)


def test_every_network_meets_the_same_car_and_errors_at_a_start():
    g = _genomes(2)
    g[3] = g[1]  # two copies of one network
    c = Conditions(
        CarFactors(np.array([0.7, 1.0]), np.array([1.5, 0.75]), np.array([0.5, 1.0])),
        np.array([2.0, 2.0]),
    )
    ev = evaluate_genomes(g, TRACK, GA, None, Disturbance(c, make_rng(5))).evaluation
    np.testing.assert_array_equal(ev.per_start[1], ev.per_start[3])
    np.testing.assert_array_equal(ev.finish_time[1], ev.finish_time[3])
    plain = evaluate_genomes(g, TRACK, GA).evaluation
    assert not np.array_equal(ev.per_start, plain.per_start)  # the conditions do change things


def test_a_generation_draws_its_conditions_and_saves_them():
    learner = GALearner(DISTURBED, TRACK, make_rng(3))
    first, second = learner.train_unit(), learner.train_unit()
    a, b = first.arrays["generations"], second.arrays["generations"]
    ranges = DisturbRanges()
    for key, (lo, hi) in (
        ("disturb_grip", ranges.grip),
        ("disturb_drag", ranges.drag),
        ("disturb_brakes", ranges.brakes),
        ("disturb_sigma", ranges.noise_m),
    ):
        assert a[key].shape == (2,) and lo <= a[key].min() and a[key].max() < hi
        assert not np.array_equal(a[key], b[key])  # every generation draws anew
    master = draw_conditions(make_rng(3), 2, ranges)  # not the master's numbers: its own child
    assert not np.array_equal(master.factors.grip, a["disturb_grip"])


def test_disturbance_changes_no_other_generator():
    """The first generation is the twin's, bit for bit; only its scores differ."""
    plain, disturbed = GALearner(GA, TRACK, make_rng(7)), GALearner(DISTURBED, TRACK, make_rng(7))
    np.testing.assert_array_equal(plain.genomes, disturbed.genomes)
    p, d = plain.train_unit(), disturbed.train_unit()
    np.testing.assert_array_equal(
        p.arrays["generations"]["genomes"], d.arrays["generations"]["genomes"]
    )
    assert "disturb_grip" not in p.arrays["generations"]
    assert "disturb_generator" not in plain.state().info
    es_plain, es_disturbed = (
        ESLearner(ES, TRACK, make_rng(7)),
        ESLearner(ESSettings(**{**ES.__dict__, "disturb": DisturbRanges()}), TRACK, make_rng(7)),
    )
    np.testing.assert_array_equal(es_plain.theta, es_disturbed.theta)
    assert "disturb_rng" not in es_plain.state().info


def test_es_scores_the_centre_and_its_nudges_under_the_same_draws():
    settings = ESSettings(**{**ES.__dict__, "disturb": DisturbRanges()})
    theta = ESLearner(settings, TRACK, make_rng(4)).theta.copy()
    zero = ESSettings(**{**settings.__dict__, "sigma": 1e-300})  # nudges equal to the centre
    same = ESLearner(zero, TRACK, make_rng(4))
    np.testing.assert_array_equal(same.theta, theta)
    result = same.train_unit()
    line = result.extra["population"]
    assert len(set(line["fitness"])) == 1  # centre and nudges drove the same cars and errors
    assert line["fitness"][0] == result.metrics["centre_fitness"]


# ── runs ────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["ga", "es"])
def test_a_killed_disturbed_run_resumes_exactly(tmp_path, monkeypatch, method):
    config = parse_config(small_config(method, {}))
    train = train_ga_run if method == "ga" else train_es_run
    learner_class = GALearner if method == "ga" else ESLearner
    reference = train(config, tmp_path / "a").store
    original = learner_class.train_unit

    def dies_in_generation_2(self):
        if self.units == 1:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(learner_class, "train_unit", dies_in_generation_2)
    with pytest.raises(RuntimeError):
        train(config, tmp_path / "b")
    monkeypatch.undo()
    (folder,) = [p for p in (tmp_path / "b").iterdir() if p.is_dir()]
    store = RunStore.open(folder)
    resume(learner_from_config(store.read_config()), store)
    assert store.read_extra_lines("population") == reference.read_extra_lines("population")
    if method == "ga":
        for unit in (1, 2, 3):
            mine = store.load_unit_arrays("generations", unit)
            theirs = reference.load_unit_arrays("generations", unit)
            assert sorted(mine) == sorted(theirs)
            assert all(np.array_equal(mine[k], theirs[k], equal_nan=True) for k in theirs)


def test_checkpoint_every_saves_every_generation(tmp_path):
    every = train_ga_run(parse_config(small_config("ga", {}, checkpoint_every=1)), tmp_path).store
    assert every.checkpoint_units() == [0, 1, 2, 3]
    assert every.read_config()["checkpoint_every"] == 1
    assert every.read_meta()["checkpoint_every"] == 1  # a resumed run keeps it


# ── the config ──────────────────────────────────────────────────────────────────────────────


def test_the_config_stores_disturb_only_when_given():
    plain = resolved(parse_config(small_config()))
    assert "disturb" not in plain["fitness"] and "checkpoint_every" not in plain
    assert to_ga_settings(parse_config(small_config())).disturb is None
    on = parse_config(small_config("ga", {"grip": [0.8, 0.9]}, checkpoint_every=2))
    stored = resolved(on)
    assert stored["fitness"]["disturb"] == {
        "noise_m": [0.0, 2.0],
        "grip": [0.8, 0.9],
        "drag": [0.75, 1.5],
        "brakes": [0.5, 1.0],
    }
    assert stored["checkpoint_every"] == 2
    assert to_ga_settings(on).disturb == DisturbRanges(grip=(0.8, 0.9))
    assert resolved(parse_config(stored)) == stored  # a run folder's config reads back the same


@pytest.mark.parametrize(
    ("method", "extra"),
    [
        ("random_search", {"search": {"candidates_per_unit": 4}}),
        ("neat", {"population": {"size": 4}}),
    ],
)
def test_only_the_ga_and_es_practise_under_change(method, extra):
    config = {
        "method": method,
        "budget": {"units": 1},
        "fitness": {"disturb": {}},
        **extra,
    }
    with pytest.raises(ConfigError, match="disturb"):
        parse_config(config)


def test_bad_disturb_ranges_are_refused():
    with pytest.raises(ConfigError):
        parse_config(small_config("ga", {"grip": [1.0, 0.7]}))
    with pytest.raises(ConfigError):
        parse_config(small_config("ga", {"drag": [0.0, 1.0]}))
    with pytest.raises(ConfigError):
        parse_config(small_config("ga", {"noise_m": [1.0]}))
