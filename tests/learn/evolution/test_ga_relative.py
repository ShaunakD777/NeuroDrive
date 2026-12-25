"""Tests for relative mutation in the GA (limitation L7.4, ADR-126): `mutation_relative`.

r = 0 (the default) is the old rule and is not stored in a run's config; r > 0 reaches the
breeding and the pretrained founders, changes only the size of the nudges (the same genes are
mutated, the first generation is the same), and a killed run resumes exactly.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.track import Track
from neurodrive.experiment.config import ConfigError, parse_config, resolved, to_ga_settings
from neurodrive.experiment.runner import learner_from_config, resume, train_ga_run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.evolution.ga import BreedingSettings, GALearner, GASettings
from neurodrive.learn.evolution.genome import random_genomes
from neurodrive.learn.hybrid.pretrain_finetune import pretrained_founders


def small_config(**variation) -> dict:
    """A small GA config: 4 networks, 2 starts, 1 lap, exams off."""
    return {
        "method": "ga",
        "tag": "relative",
        "population": {"size": 4, "elite": 1},
        "variation": {"mutation_rate": 0.3, "mutation_strength": 0.05, **variation},
        "fitness": {"start_fractions": [0.0, 0.5], "lateral_offsets": [0.0], "target_laps": 1},
        "budget": {"units": 3},
        "exams": False,
    }


def test_the_config_stores_mutation_relative_only_when_above_0(tmp_path):
    old = parse_config(small_config())
    assert old.variation.mutation_relative == 0.0
    assert "mutation_relative" not in resolved(old)["variation"]
    assert to_ga_settings(old).breeding.mutation_relative == 0.0
    new = parse_config(small_config(mutation_relative=0.5))
    assert resolved(new)["variation"]["mutation_relative"] == 0.5
    assert to_ga_settings(new).breeding.mutation_relative == 0.5
    store = train_ga_run(old, tmp_path).store
    stored = yaml.safe_load((store.path / "config.yaml").read_text())
    assert "mutation_relative" not in stored["variation"]


@pytest.mark.parametrize("value", [-0.1, "big"])
def test_bad_relative_strengths_are_refused_by_the_config(value):
    with pytest.raises(ConfigError, match="variation.mutation_relative"):
        parse_config(small_config(mutation_relative=value))


@pytest.mark.parametrize("value", [-0.5, float("inf"), float("nan"), True])
def test_bad_relative_strengths_are_refused_by_the_settings(value):
    with pytest.raises(ValueError, match="relative mutation strength"):
        BreedingSettings(mutation_relative=value)


def test_explicit_0_is_the_old_run_bit_for_bit(tmp_path):
    a = train_ga_run(parse_config(small_config()), tmp_path / "a").store
    b = train_ga_run(parse_config(small_config(mutation_relative=0.0)), tmp_path / "b").store
    assert a.read_extra_lines("population") == b.read_extra_lines("population")
    for unit in (1, 2, 3):
        assert np.array_equal(
            a.load_unit_arrays("generations", unit)["genomes"],
            b.load_unit_arrays("generations", unit)["genomes"],
        )


def test_relative_mutation_changes_only_the_size_of_the_nudges():
    """Same seed: the first generation, the picks and the mutated genes are equal; the children
    differ (planted bug: a setting that never reaches the breeding would leave them equal)."""
    track = Track.from_json(Path(__file__).resolve().parents[3] / "tracks" / "train_loop_01.json")
    base = dict(population=6, start_fractions=(0.0,), lateral_offsets=(0.0,), target_laps=1)
    plain = GALearner(
        GASettings(**base, breeding=BreedingSettings(elite=1, mutation_rate=0.3)),
        track,
        make_rng(11),
    )
    scaled = GALearner(
        GASettings(
            **base, breeding=BreedingSettings(elite=1, mutation_rate=0.3, mutation_relative=1.0)
        ),
        track,
        make_rng(11),
    )
    assert np.array_equal(plain.genomes, scaled.genomes)
    plain.train_unit()
    scaled.train_unit()
    assert not np.array_equal(plain.genomes, scaled.genomes)
    assert np.array_equal(plain.genomes[0], scaled.genomes[0])  # the elite, unchanged


def test_a_killed_relative_run_resumes_exactly(tmp_path, monkeypatch):
    config = parse_config(small_config(mutation_relative=0.8))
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
        assert np.array_equal(
            store.load_unit_arrays("generations", unit)["genomes"],
            reference.load_unit_arrays("generations", unit)["genomes"],
        )


def test_pretrained_founders_use_the_relative_strength():
    spec = NetworkSpec()
    theta = random_genomes(spec, 1, make_rng(2))[0]
    net = Network.unflatten(spec, theta)

    def settings(r: float) -> GASettings:
        return GASettings(
            spec=spec,
            population=5,
            breeding=BreedingSettings(
                mutation_rate=0.5, mutation_strength=0.05, mutation_relative=r
            ),
        )

    plain = pretrained_founders(net, settings(0.0), make_rng(3))
    scaled = pretrained_founders(net, settings(1.0), make_rng(3))
    assert np.array_equal(plain.genomes[0], scaled.genomes[0])
    assert [row["mutated"] for row in plain.lineage] == [row["mutated"] for row in scaled.lineage]
    assert not np.array_equal(plain.genomes[1:], scaled.genomes[1:])
