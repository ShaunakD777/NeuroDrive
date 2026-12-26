"""The helpers of Studies S8c, S8d and S8e (limitations L9.1, L9.5, L9.2)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s8c, s8d, s8e = load("study_s8c"), load("study_s8d"), load("study_s8e")


def test_fallen_share_is_the_docstring_example():
    lines = [{"centre_fitness": v} for v in (0.4, 0.9, 0.85, 0.7, 0.9)]
    assert s8c.fallen_share(lines) == 0.25
    assert s8c.fallen_share(lines + [{"centre_fitness": 0.1, "closing": True}]) == 0.25


def test_an_arm_config_changes_only_what_it_may():
    twin = {
        "method": "neat",
        "seed": 20,
        "tag": "s13-neat-s20",
        "budget": {"units": None, "env_steps": 10_000_000, "wall_clock_s": None},
        "mutation": {"add_node_rate": 0.03, "add_connection_rate": 0.05},
    }
    data = s8c.arm_config(twin, "neat_fixed", 20)
    assert data["mutation"] == {"add_node_rate": 0.0, "add_connection_rate": 0.0}
    assert data["budget"]["env_steps"] == 40_000_000 and data["tag"] == "s8c-neat_fixed-s20"
    with pytest.raises(ValueError):
        s8c.arm_config(twin, "neat", 21)  # another seed's twin
    with pytest.raises(ValueError):
        s8c.arm_config(twin, "es", 20)  # another method's twin


def test_ranks_spearman_and_the_drop_are_the_docstring_examples():
    assert s8d.ranks(np.array([3, 1, 3])).tolist() == [2.5, 1.0, 2.5]
    assert s8d.spearman(np.array([0.1, 0.5, 0.9]), np.array([0.8, 0.6, 0.3])) == pytest.approx(-1)
    assert s8d.drop(1.20, [1.10, 1.00, 1.30]) == pytest.approx(0.0667, abs=1e-4)
    assert s8d.directions(16).shape == (20, 16)
    assert np.array_equal(s8d.directions(16), s8d.directions(16))  # the same for every network


def test_a_tuning_config_changes_only_its_setting():
    twin = {
        "method": "neat",
        "seed": 20,
        "tag": "s13-neat-s20",
        "budget": {"units": None, "env_steps": 10_000_000, "wall_clock_s": None},
        "population": {"size": 50},
        "speciation": {"target_species": 10, "threshold": 3.0},
    }
    data = s8e.config_of(twin, "tune", "n150_target20", 41)
    assert data["population"]["size"] == 150 and data["speciation"]["target_species"] == 20
    assert data["seed"] == 41 and data["budget"]["env_steps"] == 10_000_000
    fixed = s8e.config_of(twin, "tune", "fixed1", 40)["speciation"]
    assert fixed == {"target_species": None, "threshold": 1.0}
