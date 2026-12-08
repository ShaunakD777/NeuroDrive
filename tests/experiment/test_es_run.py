"""Tests for ES runs (task 9A.2, ADR-074): the config, a short run folder with one line of
``extra/population.jsonl`` per generation, an exact resume through ``nd resume``, and the
command line."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.experiment.config import (
    ConfigError,
    ESRunConfig,
    load_config,
    parse_config,
    resolved,
    to_es_settings,
)
from neurodrive.experiment.runner import learner_from_config, sweep_seeds, train_es_run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.evolution.es import ESLearner, ESSettings

REPO = Path(__file__).resolve().parents[2]
ADAM_DEFAULTS = {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}  # written out by the config
runner = CliRunner()


def config_data(**overrides) -> dict:
    """A small ES config: 4 nudged networks, 1 start, 1 lap, 3 generations, exams off."""
    data = {
        "method": "es",
        "tag": "small",
        "es": {"population": 4, "sigma": 0.1},
        "optimizer": {"name": "adam", "learning_rate": 0.05},
        "fitness": {"start_fractions": [0.0], "lateral_offsets": [0.0], "target_laps": 1},
        "budget": {"units": 3},
        "exams": False,
    }
    return {**data, **overrides}


def metrics_of(store: RunStore) -> list[dict]:
    return [{k: v for k, v in m.items() if k != "wall_clock_s"} for m in store.read_metrics()]


# ── the config ──────────────────────────────────────────────────────────────────────────────


def test_the_shipped_config_is_the_pilots_choice():
    config = load_config(REPO / "configs" / "es.yaml")
    assert isinstance(config, ESRunConfig) and config.budget.units == 100
    settings = to_es_settings(config)
    assert settings.population == 50 and settings.starts_per_network == 10
    assert (settings.sigma, settings.learning_rate) == (0.05, 0.05)  # the pilot's winner (ADR-074)
    assert (settings.antithetic, settings.shaping, settings.optimizer) == (
        True,
        "centered_ranks",
        "adam",
    )
    # the learner's defaults are the same values (the config writes Adam's own settings out)
    assert settings == replace(ESSettings(), optimizer_settings=ADAM_DEFAULTS)
    assert load_config(REPO / "configs" / "es.yaml", units=7).budget.units == 7


def test_an_es_config_gets_its_defaults():
    config = parse_config({"method": "es", "budget": {"units": 2}})
    settings = to_es_settings(config)
    assert settings == replace(ESSettings(), optimizer_settings=ADAM_DEFAULTS)
    assert config.fitness.track == "train_loop_01" and config.exams is True
    assert parse_config(resolved(config)) == config  # the run folder's config re-creates it


def test_every_setting_reaches_the_learner():
    config = parse_config(
        config_data(
            network={"layer_sizes": [7, 8, 2], "init_scheme": "uniform"},
            es={"population": 5, "sigma": 0.3, "antithetic": False, "shaping": "raw"},
            optimizer={"name": "momentum", "learning_rate": 0.1, "beta": 0.5},
            fitness={
                "start_fractions": [0.1, 0.6],
                "lateral_offsets": [0.5],
                "target_laps": 3,
                "formula": "progress",
            },
        )
    )
    s = to_es_settings(config)
    assert s.spec.layer_sizes == (7, 8, 2) and s.init_scheme == "uniform"
    assert (s.population, s.sigma, s.antithetic, s.shaping) == (5, 0.3, False, "raw")
    assert (s.optimizer, s.learning_rate, s.optimizer_settings) == ("momentum", 0.1, {"beta": 0.5})
    assert (s.start_fractions, s.lateral_offsets) == ((0.1, 0.6), (0.5,))
    assert (s.target_laps, s.fitness_formula) == (3, "progress")


@pytest.mark.parametrize(
    "change, message",
    [
        ({"es": {"population": 5}}, "must be even with antithetic pairs"),
        ({"es": {"population": 1, "antithetic": False}}, "es.population"),
        ({"es": {"sigma": 0.0}}, "es.sigma"),
        ({"es": {"sigma": -0.1}}, "es.sigma"),
        ({"es": {"shaping": "zscore"}}, "unknown fitness shaping 'zscore'"),
        ({"es": {"mutation_strength": 0.1}}, "unknown field"),
        ({"optimizer": {"name": "lion", "learning_rate": 0.1}}, "unknown optimizer 'lion'"),
        ({"optimizer": {"name": "adam", "learning_rate": 0.0}}, "optimizer.learning_rate"),
        ({"fitness": {"track": "hairpins_01"}}, "held-out track"),
        ({"budget": {}}, "give at least one of"),
    ],
)
def test_bad_es_configs_are_refused(change, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(config_data(**change))


def test_epochs_are_not_for_es():
    with pytest.raises(ConfigError, match="--epochs is for toy and imitation configs"):
        parse_config(config_data(), epochs=3)
    assert parse_config(config_data(), units=9).budget.units == 9


# ── a short run ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_a_short_run_writes_one_population_line_per_generation(tmp_path):
    result = train_es_run(parse_config(config_data(exams=True, budget={"units": 2})), tmp_path)
    store = result.store
    assert result.status == "completed" and result.units_done == 2
    assert store.path.name.endswith("-es-small")
    metrics, lines = store.read_metrics(), store.read_extra_lines("population")
    assert [m["unit"] for m in metrics] == [1, 2] == [line["unit"] for line in lines]
    assert all(len(line["fitness"]) == 4 for line in lines)
    assert [line["centre_fitness"] for line in lines] == [m["centre_fitness"] for m in metrics]
    assert 0 < metrics[0]["env_steps_total"] < metrics[1]["env_steps_total"]
    assert result.best_fitness == metrics[-1]["best_fitness"]
    assert result.best_fitness == max(m["centre_fitness"] for m in metrics)
    # units 0, 1 (a new best: the first) and 2 (the last), each with an exam card
    assert store.checkpoint_units() == [0, 1, 2] == store.exam_units()
    # the one-generation lag (ADR-073, D2A): unit 1 checkpoints the centre it scored, theta_0
    assert store.load_checkpoint(0).equals(store.load_checkpoint(1))
    assert not store.load_checkpoint(1).equals(store.load_checkpoint(2))
    assert store.unit_array_names() == []  # ES writes no per-generation arrays (ADR-073, D4A)
    learner = learner_from_config(store.read_config())
    assert isinstance(learner, ESLearner) and learner.settings.population == 4
    assert parse_config(store.read_config()) == parse_config(
        config_data(exams=True, budget={"units": 2})
    )


def test_a_failed_run_resumes_exactly_through_nd_resume(tmp_path, monkeypatch):
    config = parse_config(config_data(budget={"units": 4}))
    reference = train_es_run(config, tmp_path / "a").store
    original = ESLearner.train_unit

    def fails_in_generation_3(self):
        if self.units == 2:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(ESLearner, "train_unit", fails_in_generation_3)
    with pytest.raises(RuntimeError):
        train_es_run(config, tmp_path / "b")
    monkeypatch.undo()
    (folder,) = [p for p in (tmp_path / "b").iterdir() if p.is_dir()]
    store = RunStore.open(folder)
    assert store.read_meta()["status"] == "failed" and len(store.read_metrics()) == 2
    # a line that a kill left behind after the saved state must be cut away on resume
    store.append_extra_line("population", {"unit": 3, "fitness": [9.9]})
    answer = runner.invoke(app, ["resume", "--run", str(folder)])
    assert answer.exit_code == 0, answer.output
    assert "status: completed after 4 units (2 were kept)" in answer.output
    assert "best fitness:" in answer.output
    assert metrics_of(store) == metrics_of(reference)
    assert store.read_extra_lines("population") == reference.read_extra_lines("population")
    assert store.checkpoint_units() == reference.checkpoint_units()
    for unit in store.checkpoint_units():
        assert store.load_checkpoint(unit).equals(reference.load_checkpoint(unit))
    (state_a, _), (state_b, _) = store.load_state(), reference.load_state()
    assert state_a.info == state_b.info
    assert all(np.array_equal(state_a.arrays[k], state_b.arrays[k]) for k in state_b.arrays)


@pytest.mark.slow
def test_the_same_config_twice_gives_the_same_run(tmp_path):
    config = parse_config(config_data())
    a = train_es_run(config, tmp_path / "a").store
    b = train_es_run(config, tmp_path / "b").store
    assert metrics_of(a) == metrics_of(b)
    assert a.read_extra_lines("population") == b.read_extra_lines("population")
    other = train_es_run(parse_config(config_data(seed=1)), tmp_path / "c").store
    assert other.read_extra_lines("population") != a.read_extra_lines("population")


# ── the command line ────────────────────────────────────────────────────────────────────────


def test_nd_train_and_sweep(tmp_path):
    config_file = tmp_path / "small.yaml"
    config_file.write_text(yaml.safe_dump(config_data()), encoding="utf-8")
    answer = runner.invoke(
        app,
        ["train", "--config", str(config_file), "--units", "2", "--runs-dir", str(tmp_path / "r")],
    )
    assert answer.exit_code == 0, answer.output
    assert "-es-small" in answer.output and "status: completed after 2 generations" in answer.output
    assert "best fitness:" in answer.output
    refused = runner.invoke(app, ["train", "--config", str(config_file), "--epochs", "2"])
    assert refused.exit_code == 2 and "--epochs is for toy and imitation" in refused.output
    sweep = runner.invoke(
        app,
        ["sweep", "--config", str(config_file), "--seeds", "0-1", "--units", "1"]
        + ["--runs-dir", str(tmp_path / "s")],
    )
    assert sweep.exit_code == 0, sweep.output
    assert "-es-small" in sweep.output and "best fitness: median" in sweep.output


def test_a_sweep_tags_every_seed_and_trains_es(tmp_path):
    _, results = sweep_seeds(parse_config(config_data(budget={"units": 1})), [0, 1], tmp_path)
    assert [r.store.read_config()["tag"] for r in results] == ["small-s0", "small-s1"]
    assert [r.store.read_meta()["method"] for r in results] == ["es", "es"]
    assert all(len(r.store.read_extra_lines("population")) == 1 for r in results)
