"""Guards for Study S6b part 2 (docs/studies/S6b.md, Part 2; limitation L7.2): each new config is
its twin's with only the tag and the score changed; the distance share and the true speed; the twin
check accepts a true pair and catches one changed number; E6 and E7 on numbers built to hold and to
fail."""

import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from neurodrive.experiment.baselines import hand_neuron_network, load_hand_neuron
from neurodrive.experiment.config import parse_config
from neurodrive.experiment.runner import train_ga_run

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    name = "study_s6b_part2"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


TWIN = {
    "method": "ga",
    "seed": 23,
    "tag": "s8a-ga-s23",
    "fitness": {"track": "train_loop_01", "formula": "time_bonus"},
    "budget": {"units": None, "env_steps": 40_000_000, "wall_clock_s": None},
}


def test_each_config_changes_only_the_tag_and_the_score(study):
    mine = study.arm_config(TWIN, 23)
    assert mine["tag"] == "s6b-one_speed-s23" and mine["fitness"]["formula"] == "true_speed"
    assert study.part1().s13().changed_keys(TWIN, mine) == {"tag", "fitness.formula"}
    assert TWIN["fitness"]["formula"] == "time_bonus"  # the twin's own dict is untouched
    with pytest.raises(ValueError, match="seed"):
        study.arm_config(TWIN, 24)
    changed = copy.deepcopy(mine)
    changed["budget"]["env_steps"] = 10_000_000
    with pytest.raises(ValueError, match="more than the score"):
        study.check_config(TWIN, changed)


def test_the_distance_share_and_the_true_speed(study):
    far = np.array([1433.0, 1462.0, 1433.0, 300.0])
    t = np.array([68.89, 69.62, 68.89, np.nan])  # the last car crashed: not counted
    out = study.distance_and_speed(far, t, 1462.0)
    assert out["finished_drives"] == 3
    assert out["distance_share"] == pytest.approx(0.980, abs=5e-4)
    assert out["true_speed"] == pytest.approx(20.8, abs=5e-3)
    assert out["lap_s"] == pytest.approx(34.445)
    none = study.distance_and_speed(far, np.full(4, np.nan), 1462.0)
    assert none["finished_drives"] == 0 and none["true_speed"] is None


def records(study, speed, q, share) -> dict:
    keys = ("true_speed", "Q", "distance_share")
    return {
        arm: {
            20 + i: {k: 0.5 + 0.01 * i + (d[i] if arm == "true_speed" else 0.0)
                     for k, d in zip(keys, (speed, q, share), strict=True)}
            for i in range(10)
        }
        for arm in study.ARMS
    }  # fmt: skip


def test_the_predictions_hold_and_fail_as_written(study):
    noise = [0.01 * (-1) ** i for i in range(10)]
    up, down = [0.02 + 0.001 * i for i in range(10)], [-0.02] * 10
    made = study.predictions(records(study, noise, noise, up))
    assert made["E6"]["holds"] and made["E7"]["holds"]
    assert not study.predictions(records(study, up, noise, up))["E6"]["holds"]  # speed changed
    assert not study.predictions(records(study, noise, down, up))["E6"]["holds"]  # Q changed
    assert not study.predictions(records(study, noise, noise, noise))["E7"]["holds"]
    assert not study.predictions(records(study, noise, noise, down))["E7"]["holds"]


def test_the_first_finish(study):
    rows = [{"unit": u, "finished_share": s} for u, s in ((1, 0.0), (2, 0.0), (3, 0.1), (4, 0.0))]
    assert study.first_finish(rows) == 3 and study.first_finish(rows[:2]) is None


@pytest.mark.slow
def test_the_twin_check_accepts_a_true_pair_and_catches_a_change(study, tmp_path, monkeypatch):
    """Two GA runs from the hand-wired neuron (which finishes the loop) and its mutated copies,
    one per score: identical up to the first finish, every score following from its distance."""
    import neurodrive.learn.evolution.ga as ga

    neuron = hand_neuron_network(load_hand_neuron()).flatten()

    def founders(spec, n, rng, scheme):
        return np.stack(
            [neuron, *(neuron + rng.normal(0, 0.05, neuron.shape) for _ in range(n - 1))]
        )

    monkeypatch.setattr(ga, "random_genomes", founders)

    def run(formula, folder, seed=0):
        config = {
            "method": "ga",
            "seed": seed,
            "tag": formula,
            "network": {"layer_sizes": [7, 2]},
            "population": {"size": 3, "elite": 1},
            "fitness": {
                "start_fractions": [0.0],
                "lateral_offsets": [0.0],
                "target_laps": 1,
                "formula": formula,
            },
            "budget": {"units": 2},
            "exams": False,
        }
        return train_ga_run(parse_config(config), tmp_path / folder).store

    twin, mine = run("time_bonus", "a"), run("true_speed", "b")
    made = study.twin_check(twin.path, mine.path)
    assert made["first_finish"] == [1, 1] and made["same"] and made["scores_follow"]
    assert not study.twin_check(twin.path, run("true_speed", "c", seed=1).path)["same"]
    arrays = dict(mine.load_unit_arrays("generations", 1))
    arrays["distance"] = arrays["distance"] - 20.0  # less than driven
    mine.save_unit_arrays("generations", 1, arrays)
    assert not study.twin_check(twin.path, mine.path)["scores_follow"]
    # post hoc: the two runs start alike and part once a finish is scored differently, if ever
    parted = study.parting(twin.path, mine.path)
    assert parted["networks"] != 1 and parted["champions"] != 1
    assert study.parting(twin.path, twin.path) == {"networks": None, "champions": None}


def test_the_seconds_the_correction_adds(study):
    assert study.corrected_seconds({"distance_share": 0.98, "lap_s": 34.4}) == pytest.approx(
        1.404, abs=1e-3
    )
    assert study.corrected_seconds({"distance_share": 1.02, "lap_s": 34.4}) == 0.0
