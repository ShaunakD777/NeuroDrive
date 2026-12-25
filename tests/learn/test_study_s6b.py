"""Guards for Study S6b part 1 (docs/studies/S6b.md): the 30 runs are three arms with seeds 20-29,
each its twin's config with only the tag, budget and starts changed; the schedule reads every
second generation and the last; the pick takes the highest V, the earliest among equals; the late
loss; the predictions E1-E5 on numbers built to hold and to fail; the prefix check catches a
changed number."""

import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from neurodrive.experiment.config import parse_config
from neurodrive.experiment.runner import train_ga_run

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s6b", ROOT / "scripts" / "study_s6b.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["study_s6b"] = module
    spec.loader.exec_module(module)
    return module


TWIN_ONE = {
    "method": "ga",
    "seed": 23,
    "tag": "s8a-ga-s23",
    "fitness": {"track": "train_loop_01", "formula": "time_bonus"},
    "budget": {"units": None, "env_steps": 40_000_000, "wall_clock_s": None},
}
TWIN_TEN = {
    **TWIN_ONE,
    "tag": "s13-ga-s23",
    "pretrained": None,
    "fitness": {"track": None, "tracks": ["training/train_gentle_01"], "formula": "time_bonus"},
    "budget": {"units": None, "env_steps": 10_000_000, "wall_clock_s": None},
}


def test_the_runs_are_three_arms_with_seeds_20_to_29(study):
    jobs = study.wanted()
    assert len(jobs) == 30 and len(set(jobs)) == 30
    assert {a for a, _ in jobs} == {"one_fresh", "ten_fixed", "ten_fresh"}
    assert {s for _, s in jobs} == set(range(20, 30))
    assert jobs[0][0] == "ten_fresh"  # the longest first
    assert study.ARMS == ("one_fixed", "one_fresh", "ten_fixed", "ten_fresh")
    assert study.tag_of("one_fresh", 21) == "s6b-one_fresh-s21"
    assert study.twin_kind("one_fresh") == "s8a" and study.twin_kind("ten_fresh") == "s13"


def test_each_config_changes_only_what_its_arm_may(study):
    one = study.arm_config(TWIN_ONE, "one_fresh", 23)
    assert one["fitness"]["starts"] == "fresh" and one["budget"]["env_steps"] == 40_000_000
    assert study.s13().changed_keys(TWIN_ONE, one) == {"tag", "fitness.starts"}
    ten = study.arm_config(TWIN_TEN, "ten_fixed", 23)
    assert "starts" not in ten["fitness"] and ten["budget"]["env_steps"] == 40_000_000
    assert study.s13().changed_keys(TWIN_TEN, ten) == {"tag", "budget.env_steps"}
    fresh = study.arm_config(TWIN_TEN, "ten_fresh", 23)
    assert study.s13().changed_keys(TWIN_TEN, fresh) == {
        "tag",
        "budget.env_steps",
        "fitness.starts",
    }
    assert TWIN_TEN["fitness"] == {
        "track": None,
        "tracks": ["training/train_gentle_01"],
        "formula": "time_bonus",
    }
    with pytest.raises(ValueError, match="seed"):
        study.arm_config(TWIN_ONE, "one_fresh", 24)
    with pytest.raises(ValueError, match="not an arm"):
        study.arm_config(TWIN_ONE, "one_fixed", 23)
    changed = copy.deepcopy(one)
    changed["population"] = {"size": 20}
    with pytest.raises(ValueError, match="changes more"):
        study.check_config(TWIN_ONE, changed, "one_fresh")


def test_the_schedule_reads_every_second_generation_and_the_last(study):
    assert study.schedule(7) == [2, 4, 6, 7]
    assert study.schedule(6) == [2, 4, 6]
    assert study.schedule(1) == [1]
    assert study.schedule(2) == [2]
    with pytest.raises(ValueError):
        study.schedule(0)


def test_the_pick_and_the_late_loss(study):
    v = {2: 0.2, 4: 0.7, 6: 0.7, 7: 0.5}
    assert study.validation_pick(v) == 4  # the earliest among equals
    assert study.late_loss({2: 0.40, 4: 0.62, 6: 0.70, 7: 0.58}) == pytest.approx(0.12)
    assert study.late_loss({2: 0.4, 4: 0.6}) == 0.0
    with pytest.raises(ValueError):
        study.validation_pick({})


def records(q: dict[str, list[float]], loss: dict[str, list[float]], finished: int) -> dict:
    out = {}
    for arm in q:
        out[arm] = {
            20 + i: {
                "Q": q[arm][i],
                "late_loss": loss[arm][i],
                "finished_all": arm == "ten_fixed" and i < finished,
            }
            for i in range(10)
        }
    return out


def test_the_predictions_hold_on_numbers_built_to_hold(study):
    base = [0.30 + 0.01 * i for i in range(10)]
    noise = [0.01 * (-1) ** i for i in range(10)]
    q = {
        "one_fixed": base,
        "one_fresh": [b + n for b, n in zip(base, noise, strict=True)],
        "ten_fixed": [b + 0.3 for b in base],
        "ten_fresh": [b + 0.3 - n for b, n in zip(base, noise, strict=True)],
    }
    loss = {
        "one_fixed": [0.2] * 10,
        "one_fresh": [0.2] * 10,
        "ten_fixed": [0.02 + 0.001 * i for i in range(10)],
        "ten_fresh": [0.02] * 10,
    }
    made = study.predictions(records(q, loss, finished=6))
    assert all(made[e]["holds"] for e in ("E1", "E2", "E3", "E4", "E5")), made


def test_the_predictions_fail_on_numbers_built_to_fail(study):
    base = [0.30 + 0.01 * i for i in range(10)]
    q = {
        "one_fixed": base,
        "one_fresh": [b + 0.1 for b in base],  # fresh clearly better on one road: E1 fails
        "ten_fixed": [b - 0.05 for b in base],  # ten roads clearly worse: E2 fails
        "ten_fresh": [b - 0.15 for b in base],  # fresh clearly worse on ten: E4 fails
    }
    loss = {arm: [0.1] * 10 for arm in q}  # no difference: E3 fails
    made = study.predictions(records(q, loss, finished=4))  # E5 fails
    assert not any(made[e]["holds"] for e in ("E1", "E2", "E3", "E4", "E5")), made


def small(seed: int, units: int, tag: str) -> dict:
    return {
        "method": "ga",
        "seed": seed,
        "tag": tag,
        "population": {"size": 4, "elite": 1},
        "fitness": {"start_fractions": [0.0], "lateral_offsets": [0.0], "target_laps": 1},
        "budget": {"units": units},
        "exams": False,
    }


def test_the_prefix_check_accepts_a_longer_twin_and_catches_a_change(study, tmp_path):
    short = train_ga_run(parse_config(small(0, 2, "short")), tmp_path / "a").store
    long = train_ga_run(parse_config(small(0, 3, "long")), tmp_path / "b").store
    assert study.same_prefix(short.path, long.path)["same"]
    other = train_ga_run(parse_config(small(1, 3, "other")), tmp_path / "c").store
    assert not study.same_prefix(short.path, other.path)["same"]
    # one changed number in a saved generation is caught
    arrays = dict(long.load_unit_arrays("generations", 2))
    arrays["genomes"] = np.array(arrays["genomes"])
    arrays["genomes"][0, 0] += 1e-12
    long.save_unit_arrays("generations", 2, arrays)
    check = study.same_prefix(short.path, long.path)
    assert not check["same"] and not check["generations"] and check["metrics"]


def test_the_champion_network_is_the_row_the_population_line_names(study, tmp_path):
    store = train_ga_run(parse_config(small(2, 2, "champ")), tmp_path).store
    line = store.read_extra_lines("population")[1]
    genomes = store.load_unit_arrays("generations", 2)["genomes"]
    network = study.champion_network(store, 2)
    assert np.array_equal(network.flatten(), genomes[line["champion"]])
    # the checkpoint of an improving generation is that same network
    if 2 in store.checkpoint_units():
        assert np.array_equal(store.load_checkpoint(2).flatten(), network.flatten())
