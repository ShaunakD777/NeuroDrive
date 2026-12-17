"""Tests for experiment/config.py: the toy config file (config v1, ADR-032)."""

import inspect
from pathlib import Path

import pytest
import yaml

from neurodrive.core.optim import DECAY_SETTINGS, OPTIMIZER_SETTINGS, OPTIMIZERS, with_decay
from neurodrive.experiment.config import (
    OPTIMIZER_SECTIONS,
    ConfigError,
    load_config,
    parse_config,
    resolved,
    resolved_from_toy_config,
    to_toy_config,
    toy_config_from_run,
)
from neurodrive.learn.supervised.train_toy import DEFAULTS, ToyConfig

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def minimal(**changes) -> dict:
    """The smallest valid toy config (XOR), with top-level ``changes``."""
    data = {
        "method": "toy",
        "task": "xor",
        "network": {"layer_sizes": [2, 4, 1]},
        "training": {"epochs": 10},
        "optimizer": {"name": "sgd", "learning_rate": 1.0},
    }
    data.update(changes)
    return data


def problems(data: dict) -> list[str]:
    with pytest.raises(ConfigError) as info:
        parse_config(data)
    return info.value.problems


@pytest.mark.parametrize("task", sorted(DEFAULTS))
def test_shipped_configs_load_and_equal_the_task_defaults(task):
    config = load_config(CONFIGS / f"toy_{task}.yaml")
    assert to_toy_config(config) == ToyConfig.for_task(task)


def test_minimal_config_fills_defaults():
    toy = to_toy_config(parse_config(minimal()))
    assert (toy.seed, toy.tag, toy.loss, toy.init_scheme) == (0, "default", "mse", "xavier")
    assert (toy.batch_size, toy.val_fraction) == (None, 0.0)
    assert (toy.hidden_activation, toy.output_activation) == ("tanh", "linear")


def test_he_init_scheme_is_accepted_and_reaches_the_learner():
    toy = to_toy_config(
        parse_config(minimal(network={"layer_sizes": [2, 4, 1], "init_scheme": "he"}))
    )
    assert toy.init_scheme == "he"
    assert any(
        "init scheme" in p
        for p in problems(minimal(network={"layer_sizes": [2, 4, 1], "init_scheme": "kaiming"}))
    )


def test_optimizer_settings_reach_the_learner_with_defaults_filled():
    config = parse_config(minimal(optimizer={"name": "adam", "learning_rate": 0.01, "beta1": 0.8}))
    toy = to_toy_config(config)
    assert toy.optimizer == "adam" and toy.learning_rate == 0.01
    assert toy.optimizer_settings == {"beta1": 0.8, "beta2": 0.999, "eps": 1e-8}


def test_optimizer_sections_match_the_optimizers():
    """Each section's settings and defaults are exactly the optimizer constructor's."""
    assert set(OPTIMIZER_SECTIONS) == set(OPTIMIZERS)
    for name, section in OPTIMIZER_SECTIONS.items():
        fields = section.model_fields
        settings = set(fields) - {"name", "learning_rate"} - set(DECAY_SETTINGS)
        assert settings == set(OPTIMIZER_SETTINGS[name])
        params = inspect.signature(OPTIMIZERS[name]).parameters
        for s in settings:
            assert fields[s].default == params[s].default
        # Every section also has the two decay settings, with with_decay's defaults (ADR-103).
        decay = inspect.signature(with_decay).parameters
        assert fields["lr_half_life"].default == decay["half_life"].default
        assert fields["weight_decay"].default == decay["weight_decay"].default


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"learning_rat": 0.1}, "learning_rat: unknown field"),
        (
            {"optimizer": {"name": "adma", "learning_rate": 0.1}},
            "optimizer.name: unknown optimizer",
        ),
        ({"optimizer": {"learning_rate": 0.1}}, "optimizer.name: Field required"),
        ({"optimizer": {"name": "sgd", "learning_rate": -0.1}}, "optimizer.learning_rate"),
        ({"optimizer": {"name": "sgd", "learning_rate": 0.1, "beta1": 0.9}}, "optimizer.beta1"),
        ({"optimizer": {"name": "adam", "learning_rate": 0.1, "beta2": 1.0}}, "optimizer.beta2"),
        ({"network": {"layer_sizes": [2, 4, 1], "hidden_activation": "tahn"}}, "tahn"),
        ({"network": {"layer_sizes": [3, 4, 1]}}, "do not fit the xor data"),
        ({"network": {"layer_sizes": [2]}}, "network.layer_sizes"),
        ({"training": {"epochs": 0}}, "training.epochs"),
        ({"training": {"epochs": 2.5}}, "training.epochs"),
        ({"training": {"epochs": 10, "batch_size": 0}}, "training.batch_size"),
        ({"training": {"epochs": 10, "val_fraction": 1.0}}, "training.val_fraction"),
        ({"training": {"epochs": 10, "loss": "hinge"}}, "unknown loss"),
        ({"task": "circle"}, "unknown toy task"),
        ({"method": "evolution"}, "method"),
        ({"seed": -1}, "seed"),
        ({"tag": "my run"}, "tag"),
    ],
)
def test_bad_configs_name_the_field(change, expected):
    found = problems(minimal(**change))
    assert any(expected in p for p in found), found


def test_every_problem_is_listed_at_once():
    found = problems(minimal(seed=-1, tag="a b", training={"epochs": 0}))
    assert len(found) == 3


def test_missing_sections_are_reported():
    found = problems({"method": "toy", "task": "xor"})
    assert {p.split(":")[0] for p in found} == {"network", "training", "optimizer"}


def test_overrides():
    config = parse_config(minimal(), seed=7, tag="sweep_a", epochs=99)
    assert (config.seed, config.tag, config.training.epochs) == (7, "sweep_a", 99)
    with pytest.raises(ConfigError, match="training.epochs"):
        parse_config(minimal(), epochs=0)


def test_resolved_round_trips_through_yaml():
    config = parse_config(minimal(optimizer={"name": "rmsprop", "learning_rate": 0.01}))
    data = yaml.safe_load(yaml.safe_dump(resolved(config), sort_keys=False))
    assert data["optimizer"] == {"name": "rmsprop", "learning_rate": 0.01, "rho": 0.9, "eps": 1e-8}
    assert parse_config(data) == config
    assert list(data) == ["method", "task", "seed", "tag", "network", "training", "optimizer"]


def test_decay_settings_reach_the_learner_and_the_run_folder():
    """ADR-103: lr_half_life and weight_decay pass through when on and are left out when off."""
    opt = {"name": "adam", "learning_rate": 0.01, "lr_half_life": 500, "weight_decay": 0.001}
    config = parse_config(minimal(optimizer=opt))
    toy = to_toy_config(config)
    assert toy.optimizer_settings == {
        "beta1": 0.9,
        "beta2": 0.999,
        "eps": 1e-8,
        "lr_half_life": 500.0,
        "weight_decay": 0.001,
    }
    data = yaml.safe_load(yaml.safe_dump(resolved(config), sort_keys=False))
    assert data["optimizer"]["lr_half_life"] == 500 and data["optimizer"]["weight_decay"] == 0.001
    assert parse_config(data) == config
    assert to_toy_config(parse_config(resolved_from_toy_config(toy))) == toy
    # Only one of the two on: the other stays out of both.
    one = parse_config(
        minimal(optimizer={"name": "sgd", "learning_rate": 1.0, "weight_decay": 0.1})
    )
    assert to_toy_config(one).optimizer_settings == {"weight_decay": 0.1}
    assert "lr_half_life" not in resolved(one)["optimizer"]
    # Off written out explicitly is the same config as not written.
    off = {"name": "sgd", "learning_rate": 1.0, "lr_half_life": None, "weight_decay": 0.0}
    assert resolved(parse_config(minimal(optimizer=off))) == resolved(parse_config(minimal()))
    bad = {"name": "sgd", "learning_rate": 1.0, "lr_half_life": 0, "weight_decay": -1}
    found = problems(minimal(optimizer=bad))
    assert any("lr_half_life" in p for p in found) and any("weight_decay" in p for p in found)


def test_val_split_reaches_the_learner_and_the_run_folder_only_when_balanced():
    """ADR-104: training.val_split passes through; the run folder stores it only when balanced."""
    balanced = minimal(training={"epochs": 10, "val_fraction": 0.5, "val_split": "balanced"})
    config = parse_config(balanced)
    toy = to_toy_config(config)
    assert (toy.val_split, toy.val_fraction) == ("balanced", 0.5)
    data = yaml.safe_load(yaml.safe_dump(resolved(config), sort_keys=False))
    assert data["training"]["val_split"] == "balanced"
    assert parse_config(data) == config
    assert to_toy_config(parse_config(resolved_from_toy_config(toy))) == toy
    random = parse_config(minimal(training={"epochs": 10, "val_split": "random"}))
    assert "val_split" not in resolved(random)["training"]
    assert resolved(random) == resolved(parse_config(minimal(training={"epochs": 10})))
    regression = minimal(task="sine", network={"layer_sizes": [1, 16, 1]})
    regression["training"] = {"epochs": 10, "val_fraction": 0.25, "val_split": "balanced"}
    assert any("class labels" in p for p in problems(regression))
    assert any(
        "val_fraction > 0" in p
        for p in problems(minimal(training={"epochs": 10, "val_split": "balanced"}))
    )
    assert any(
        "val_split" in p
        for p in problems(minimal(training={"epochs": 10, "val_split": "stratified"}))
    )


@pytest.mark.parametrize("name", ["es", "imitation", "dagger", "reinforce", "actor_critic", "ppo"])
def test_shipped_driving_configs_store_no_decay_settings(name):
    """Every shipped config resolves without the two keys: old and new run folders agree."""
    text = yaml.safe_dump(resolved(load_config(CONFIGS / f"{name}.yaml")))
    assert "lr_half_life" not in text and "weight_decay" not in text


@pytest.mark.parametrize("task", sorted(DEFAULTS))
def test_resolved_from_toy_config_is_the_inverse(task):
    toy = ToyConfig.for_task(task, optimizer="momentum", optimizer_settings={"beta": 0.5})
    assert to_toy_config(parse_config(resolved_from_toy_config(toy))) == toy


def test_phase3_flat_run_configs_still_read():
    flat = ToyConfig.for_task("sine", learning_rate=0.1, tag="old").to_dict()
    for key in ("optimizer", "optimizer_settings", "batch_size", "val_fraction", "val_split"):
        del flat[key]
    expected = ToyConfig.for_task("sine", learning_rate=0.1, tag="old")
    assert toy_config_from_run(flat) == expected
    assert to_toy_config(parse_config(flat)) == expected  # nd train accepts it too
    assert toy_config_from_run(resolved_from_toy_config(expected)) == expected


def test_file_errors(tmp_path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("method: toy\ntask: [xor\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML at line"):
        load_config(bad_yaml)
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="empty"):
        load_config(empty)
    listing = tmp_path / "list.yaml"
    listing.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(listing)
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")


def test_validation_example_config():
    toy = to_toy_config(load_config(CONFIGS / "toy_sine_val.yaml"))
    assert (toy.task, toy.val_fraction, toy.batch_size) == ("sine", 0.25, 16)
    assert (toy.optimizer, toy.learning_rate, toy.tag) == ("adam", 0.01, "val")


# ── random search (task 5.7) ────────────────────────────────────────────────────────────────


def test_the_random_search_config_loads_and_converts():
    from neurodrive.experiment.config import RandomSearchRunConfig, to_random_search_settings

    config = load_config(CONFIGS / "random_search.yaml")
    assert isinstance(config, RandomSearchRunConfig)
    assert config.budget.units == 100 and config.exams is True
    settings = to_random_search_settings(config)
    assert settings.spec.layer_sizes == (7, 16, 16, 2) and settings.candidates == 20
    assert settings.start_fractions == (0.0, 0.2, 0.4, 0.6, 0.8)
    assert settings.lateral_offsets == (0.0, 1.5) and settings.target_laps == 2
    again = parse_config(resolved(config))  # the run folder's config re-creates the run
    assert again == config
    assert load_config(CONFIGS / "random_search.yaml", units=7, seed=4).budget.units == 7


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"fitness": {"track": "hairpins_01"}}, "fitness.track: 'hairpins_01' is a held-out track"),
        ({"fitness": {"track": "nowhere"}}, "fitness.track: no track 'nowhere'"),
        ({"search": {"candidates_per_unit": 0}}, "search.candidates_per_unit"),
        ({"network": {"layer_sizes": [2, 4, 1]}}, "a driving network needs 7 inputs"),
        ({"budget": {}}, "budget: give at least one of units"),
        ({"fitness": {"start_fractions": [1.0]}}, "fitness.start_fractions.0"),
        ({"surprise": 1}, "surprise: unknown field"),
    ],
)
def test_broken_random_search_configs_name_the_field(change, problem):
    data = {**resolved(load_config(CONFIGS / "random_search.yaml")), **change}
    with pytest.raises(ConfigError) as err:
        parse_config(data)
    assert any(p.startswith(problem) or problem in p for p in err.value.problems), err.value


def test_the_fitness_formula_is_an_added_field_with_the_old_default():
    # task 7.9 (ADR-062): configs written before it have no formula and read as time_bonus
    from neurodrive.experiment.config import to_ga_settings, to_random_search_settings

    for name, convert in (("random_search", to_random_search_settings), ("ga", to_ga_settings)):
        data = resolved(load_config(CONFIGS / f"{name}.yaml"))
        assert data["fitness"]["formula"] == "time_bonus"  # the run folder writes it out
        del data["fitness"]["formula"]
        assert convert(parse_config(data)).fitness_formula == "time_bonus"
        for formula in ("finish_bonus", "progress"):
            data["fitness"]["formula"] = formula
            config = parse_config(data)
            assert convert(config).fitness_formula == formula
            assert parse_config(resolved(config)) == config
        data["fitness"]["formula"] = "speed"
        with pytest.raises(ConfigError) as err:
            parse_config(data)
        assert any(p.startswith("fitness.formula") for p in err.value.problems), err.value


def test_epochs_and_units_belong_to_their_own_method():
    with pytest.raises(ConfigError, match="--epochs is for toy and imitation configs"):
        load_config(CONFIGS / "random_search.yaml", epochs=5)
    with pytest.raises(
        ConfigError,
        match="--units is for random_search, ga, es, neat, reinforce, actor_critic, ppo and dagger",
    ):
        load_config(CONFIGS / "toy_xor.yaml", units=5)
