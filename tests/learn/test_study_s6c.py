"""Guards for Study S6c (docs/studies/S6c.md): the 40 runs are S6's eight arms with seeds 5-9 and
S6's configs; the predictions K1-K4 hold on numbers built to hold and fail on numbers built to
fail; S6's rules are re-paired without being changed; the validation pick takes the highest V,
the earliest among equals; the reproduction check catches a changed number."""

import copy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s6c", ROOT / "scripts" / "study_s6c.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_runs_are_s6s_eight_arms_with_seeds_5_to_9(study):
    jobs = study.wanted()
    assert len(jobs) == 40 and len(set(jobs)) == 40
    assert {a for a, _ in jobs} == {
        "n20",
        "n100",
        "p005",
        "p01",
        "s002",
        "s02",
        "finish_bonus",
        "progress",
    }
    assert {s for _, s in jobs} == {5, 6, 7, 8, 9}
    assert study.SEEDS == tuple(range(10))
    assert study.tag_of("s02", 7) == "s6-s02-s7"  # S6's tag, so S6's reader names the arm


def test_every_run_is_s6s_config_of_its_arm_with_only_the_seed_changed(study):
    s6 = study.s6()
    for arm, seed in study.wanted():
        new, old = s6.study_config(arm, seed), s6.study_config(arm, 0)
        a, b = new.model_dump(), old.model_dump()
        assert a.pop("seed") == seed and b.pop("seed") == 0
        assert a.pop("tag") == f"{s6.ARMS[arm]['tag']}-s{seed}"
        b.pop("tag")
        assert a == b


def _pair(est, lo, hi, n=10):
    return {
        "testable": True,
        "estimate": est,
        "ci": [lo, hi],
        "clear": lo > 0 or hi < 0,
        "n_seeds": n,
    }


def _against(s02, p01, n20, n100, lap):
    return {
        "s02": {"best_fitness": s02},
        "p01": {"best_fitness": p01},
        "n20": {"best_fitness": n20},
        "n100": {"best_fitness": n100},
        "finish_bonus": {"L": lap},
    }


def test_the_predictions_hold_on_numbers_built_to_hold(study):
    k = study.predictions(
        _against(
            _pair(0.06, 0.02, 0.10),
            _pair(0.03, 0.01, 0.08),
            _pair(0.01, -0.03, 0.04),
            _pair(-0.02, -0.08, 0.05),
            _pair(6.0, 2.0, 8.0),
        )
    )
    assert all(v["holds"] for v in k.values())


def test_the_predictions_fail_on_numbers_built_to_fail(study):
    k = study.predictions(
        _against(
            _pair(0.06, -0.01, 0.10),  # holds 0: K1 fails
            _pair(-0.05, -0.09, -0.01),  # clearly below: K2 fails
            _pair(0.04, 0.01, 0.07),  # N 20 clear: K3 fails
            _pair(-0.02, -0.08, 0.05),
            _pair(1.0, -0.5, 3.0),  # holds 0: K4 fails
        )
    )
    assert not any(v["holds"] for v in k.values())
    untestable = {"testable": False, "n_seeds": 2}
    k = study.predictions(_against(untestable, untestable, untestable, untestable, untestable))
    assert not any(v["holds"] for v in k.values())


def test_s6s_rules_are_re_paired_without_being_changed(study):
    s6 = study.s6()
    before = s6.SEEDS_B
    with study.pairing(study.SEEDS):
        assert s6.SEEDS_B == tuple(range(10))
    assert s6.SEEDS_B == before == tuple(range(5))
    with pytest.raises(RuntimeError), study.pairing((5, 6)):
        raise RuntimeError
    assert s6.SEEDS_B == before


def test_the_validation_pick_is_the_highest_v_and_the_earliest_among_equals(study):
    assert study.validation_pick({0: 0.2, 4: 0.7, 9: 0.7, 12: 0.5}) == 4
    assert study.validation_pick({12: 0.7, 9: 0.7, 4: 0.6}) == 9
    with pytest.raises(ValueError):
        study.validation_pick({})


def test_only_seeds_keeps_the_asked_seeds_of_every_arm(study):
    records = {"ga": {0: "a", 5: "b"}, "n20": {4: "c", 9: "d"}}
    assert study.only_seeds(records, (5, 6, 7, 8, 9)) == {"ga": {5: "b"}, "n20": {9: "d"}}


def test_verdict_changes_sort_each_comparison(study):
    rows = [
        {"arm": "s02", "key": "L", "s6": _pair(-1, -2, -0.5, 5), "s6c": _pair(-1, -2, -0.4)},
        {"arm": "p01", "key": "L", "s6": _pair(-1, -3, 0.5, 5), "s6c": _pair(-1, -2, -0.1)},
        {"arm": "s002", "key": "P", "s6": _pair(0.02, 0.01, 0.1, 5), "s6c": _pair(0, -1, 1)},
        {"arm": "n20", "key": "P", "s6": _pair(0, -1, 1, 5), "s6c": _pair(0, -1, 1)},
        {"arm": "n20", "key": "T", "s6": {"testable": False}, "s6c": _pair(0, -1, 1)},
    ]
    out = study.verdict_changes(rows)
    assert out["counts"] == {
        "stayed_clear": 1,
        "became_clear": 1,
        "became_unclear": 1,
        "stayed_unclear": 1,
    }
    assert out["became_clear"] == ["p01 L"]


def test_the_reproduction_check_catches_a_changed_number(study, monkeypatch):
    record = {"run_id": "r", "T": 1.0, "best_fitness": 1.25, "curve": {"3": {"T": 1.0}}}
    stored = {
        "records": {"ga": {"0": record}},
        "expert": {"racing_line": {"e_in": 0.63}},
        "hypotheses": {"H": 1},
        "against_default": {"A": 2},
        "finish_bonus_vs_default_at_first_T1": {"F": 3},
    }
    judged = {
        "hypotheses": {"H": 1},
        "against_default": {"A": 2},
        "finish_bonus_vs_default_at_first_T1": {"F": 3},
    }
    monkeypatch.setattr(study, "judged", lambda *a, **k: copy.deepcopy(judged))
    expert = {"racing_line": {"e_in": 0.63}}
    same = study.reproduction({"ga": {0: copy.deepcopy(record)}}, expert, stored)
    assert same["same"] and same["records_compared"] == 1
    changed = copy.deepcopy(record)
    changed["curve"]["3"]["T"] = 0.9
    out = study.reproduction({"ga": {0: changed}}, expert, stored)
    assert not out["same"] and "curve" in out["differences"][0]
    judged["against_default"] = {"A": 2.5}
    out = study.reproduction({"ga": {0: copy.deepcopy(record)}}, expert, stored)
    assert not out["same"] and out["differences"][0].startswith("against_default")
