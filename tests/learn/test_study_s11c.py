"""Guards for Study S11c (limitation L12.1): the Brief's worked examples, the clear-or-not rule,
the paired and unpaired bootstraps and the order's rho on made-up numbers, the arm list and the
pre-stated failure rule."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.rng import make_rng

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s11c", ROOT / "scripts" / "study_s11c.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_briefs_example_rho_of_four_arms_is_0_80(study):
    assert study.s11b().spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.80)


def test_the_briefs_example_a_band_of_two_pairs(study):
    # road A 1.0 and its mirror 0.6 make a pair of 0.8; road B 0.5 and 0.5 a pair of 0.5
    pairs = np.array([[1.0, 0.6], [0.5, 0.5]]).mean(axis=1)[None]
    assert study.value_of(pairs, [range(0, 2)])[0] == pytest.approx(0.65)
    # two bands count alike: (0.65 + 1.0) / 2
    both = np.array([[0.8, 0.5, 1.0, 1.0]])
    assert study.value_of(both, [range(0, 2), range(2, 4)])[0] == pytest.approx(0.825)


def test_scores_read_the_right_pair_columns(study):
    assert [list(g) for g in study.groups_of("Q_hairpin")] == [list(range(20, 30))]
    assert [list(g) for g in study.groups_of("Q_fresh")] == [list(range(10)), list(range(10, 20))]
    assert [list(g) for g in study.groups_of("Q_test_tight")] == [list(range(10, 20))]
    final = np.zeros((30, 2))
    final[20:, :] = 1.0  # only the hairpins finished
    final[:10, 0] = 1.0  # and the gentle layouts, not their mirrors
    s = study.scores_of(final, np.ones((20, 2)))
    assert s["Q_hairpin"] == 1.0 and s["Q_fresh_tight"] == 0.0 and s["Q_test"] == 1.0
    assert s["Q_fresh_gentle"] == 0.5 and s["M_fresh"] == 0.5 and s["M_hairpin"] == 0.0


def test_clear_needs_both_intervals_on_the_same_side(study):
    assert study.verdict([0.1, 0.3], [0.05, 0.4], 0.2)["sign"] == 1
    assert study.verdict([0.1, 0.3], [-0.05, 0.4], 0.2)["sign"] == 0
    assert study.verdict([-0.3, -0.1], [-0.4, -0.01], -0.2)["sign"] == -1


def test_a_clear_paired_drop_and_a_tie(study, monkeypatch):
    monkeypatch.setattr(study.s11(), "RESAMPLES", 500)
    rng = make_rng(0)  # made-up numbers
    tight = rng.uniform(0.8, 1.0, (10, 30))
    lower = tight.copy()
    lower[:, 20:] = tight[:, 10:20] - 0.3  # every hairpin pair 0.3 below the tight ones
    d = study.paired(lower, "Q_hairpin", lower, "Q_fresh_tight")
    assert d["sign"] == -1 and d["estimate"] == pytest.approx(-0.3)
    same = study.paired(tight, "Q_fresh", tight, "Q_fresh")
    assert same["sign"] == 0 and same["estimate"] == 0.0


def test_an_unpaired_difference_on_the_same_roads(study, monkeypatch):
    monkeypatch.setattr(study.s11(), "RESAMPLES", 500)
    rng = make_rng(1)
    a = rng.uniform(0.85, 0.95, (10, 30))
    b = rng.uniform(0.35, 0.45, (10, 30))
    assert study.unpaired(a, b, "Q_hairpin")["sign"] == 1
    assert study.unpaired(a, a.copy(), "Q_hairpin")["sign"] == 0


def test_the_rho_interval_contains_one_when_the_order_is_far_apart(study, monkeypatch):
    monkeypatch.setattr(study.s11(), "RESAMPLES", 200)
    tables = {}
    for i, arm in enumerate(study.ARMS):  # arms 0.05 apart, the same on both sets
        level = np.full((10, 30), 0.05 * i)
        tables[arm] = {"final": level, "test": level[:, :20]}
    low, high = study.rho_interval(tables, "Q_test", "Q_fresh")
    assert low == pytest.approx(1.0) and high == pytest.approx(1.0)


def test_the_arms_and_the_six_best_setups(study):
    assert len(study.ARMS) == 15 and set(study.BEST) <= set(study.ARMS)
    assert study.ARMS["ga_tuned"] == ("S6e", "s6e-p005_s040-s{seed}")
    assert study.ONE_ROAD == ("ga_ppo_warm",)
    assert study.SEEDS == tuple(range(20, 30))
    names = [f.name for f in study.final_files()]
    assert len(names) == 60 and names[0] == "final_gentle_01.json"
    assert (
        names[-1] == "final_hairpin_10_mirror.json" and names[41] == "final_hairpin_01_mirror.json"
    )


def test_the_failure_is_the_lowest_hairpin_q_among_the_best_then_seed_then_arm(study):
    rows = [
        {"arm": "random_search", "seed": 20, "run_id": "r", "unit": 1, "Q_hairpin": 0.0},
        {"arm": "ppo", "seed": 21, "run_id": "p", "unit": 2, "Q_hairpin": 0.4},
        {"arm": "dagger", "seed": 21, "run_id": "d", "unit": 3, "Q_hairpin": 0.4},
        {"arm": "ga_tuned", "seed": 22, "run_id": "g", "unit": 4, "Q_hairpin": 0.6},
    ]
    picked = study.pick_failure(rows)
    assert (
        picked["arm"] == "dagger" and picked["run_id"] == "d"
    )  # random search is not a best setup
