"""Guards for Study S3b (docs/studies/S3b.md, limitations L4.1 to L4.3): its runs are S3's runs
when nothing changes, and its measurements give the worked examples' numbers."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def study():
    scripts = str(ROOT / "scripts")
    sys.path.insert(0, scripts)  # the script imports study_s3 beside it
    try:
        return _load("study_s3b")
    finally:
        sys.path.remove(scripts)


# Long runs round differently on other processors (NumPy picks its SIMD code by CPU), so these
# guards compare S3b's code with S3's code on the same machine; the comparison with S3's stored
# numbers is the study's own check (H1, H5, H16, H23), run where S3 was made.


def test_the_s3_comparison_rule(study):
    """``same_as_s3`` accepts a record rounded as S3 stored it and refuses a 1 % different one
    (RMSProp 0.001, seed 0, the record made here)."""
    run = study.run_sine(("rmsprop", 0.001, 0))
    old = {k: study.sig(run[k]) for k in ("final", "diverged_at", "first_below")}
    assert study.same_as_s3(run, old)
    assert not study.same_as_s3({**run, "final": run["final"] * 1.01}, old)


def test_cell_counts(study):
    """Three runs: 0.005 (solved), 0.02, a divergence (+inf): 1 solved, 1 diverged, median 0.02."""
    rows = [
        {"final": 0.005, "diverged_at": None, "first_below": 40},
        {"final": 0.02, "diverged_at": None, "first_below": None},
        {"final": math.inf, "diverged_at": 7, "first_below": None},
    ]
    c = study.cell(rows)
    assert (c["solved"], c["diverged"], c["final"]["median"]) == (1, 1, 0.02)


def test_paired_difference_is_in_log10(study):
    """a is 10 times b on every seed: the difference in medians of log10 is exactly -1 (a - b
    with a ten times smaller)."""
    b = [{"seed": s, "final": 0.01 * (s + 1)} for s in range(5)]
    a = [{"seed": s, "final": 0.001 * (s + 1)} for s in range(5)]
    d = study.paired(a, b)
    assert d["difference_log10"] == pytest.approx(-1.0)
    assert d["ci95"][0] == pytest.approx(-1.0) and d["ci95"][1] == pytest.approx(-1.0)


# ── part 2 (L4.2) ──────────────────────────────────────────────────────────────────────────


def test_a_fixed_rate_decay_run_is_s3s_run(study):
    """With no half-life, ``run_decay`` is S3's ``run_sine``: every record equal (Adam 0.01, seed
    5). Compared on this machine, not with S3's stored numbers: a 3,000-epoch Adam run rounds
    differently on Linux (CI) in its last digits; the study's H5 compares with S3's record."""
    run = study.run_decay(("adam", 0.01, None, 5))
    same = study.run_sine(("adam", 0.01, 5))
    for key in ("final", "diverged_at", "first_below"):
        assert run[key] == same[key]
    assert run["curve"] == [same["curve"][e] for e in study.CURVE_EPOCHS]


def test_hovering_rule_on_s3s_sweep(study):
    """The rule picks RMSProp from 0.1 up and Adam from 1 up; SGD and Momentum diverge instead."""
    got = study.hovering_conditions(study.s3()["analysis"]["sweep"])
    assert got == [
        ("rmsprop", 0.1),
        ("rmsprop", 0.3),
        ("rmsprop", 1.0),
        ("rmsprop", 3.0),
        ("adam", 1.0),
        ("adam", 3.0),
    ]


def test_tail_range_and_norm_worked_examples(study):
    """Tail 0.1 ... 1 → log10(1 / 0.1) = 1; a settled tail → 0. Weights [[3]], bias [4] → 5."""
    assert study.tail_range([5.0] * 50 + [0.1, 1.0] * 50) == pytest.approx(1.0)
    assert study.tail_range([0.2] * 200) == 0.0

    class Net:
        weights = [np.array([[3.0]])]
        biases = [np.array([4.0])]

    assert study.parameter_norm(Net()) == pytest.approx(5.0)


@pytest.mark.slow
def test_no_weight_decay_is_s3s_overfitting_run(study):
    """λ = 0, seed 0 is S3's ``run_overfit`` of the big network, number for number (about 4 s)."""
    run = study.run_weight_decay((0.0, 0))
    same = sys.modules["study_s3"].run_overfit(("big", 0))
    for key in ("best_val_epoch", "best_val", "final_val", "final_train", "ratio"):
        assert run[key] == same[key]


def test_pinned_units_worked_example(study):
    """Inputs -1, 0, 1. Unit 1: w 0, b 5 → tanh 5 = 0.9999 everywhere: pinned. Unit 2: w 1, b 0
    → −0.76, 0, 0.76: not pinned. Unit 3: w 0, b 0 → 0 everywhere: flat but not pinned."""

    class Net:
        weights = [np.array([[0.0], [1.0], [0.0]])]
        biases = [np.array([5.0, 0.0, 0.0])]

    x = np.array([[-1.0], [0.0], [1.0]])
    assert study.pinned_units(Net(), x) == 1


# ── part 3 (L4.3) ──────────────────────────────────────────────────────────────────────────


def test_spirals_between_points(study):
    """99 midpoints per arm, label 0 on one arm and 1 on the other, the second arm turned 180°."""
    x, y = study.spirals_between()
    assert x.shape == (198, 2) and y.shape == (198, 1)
    assert y[:99].sum() == 0 and y[99:].sum() == 99
    assert x[99:] == pytest.approx(-x[:99])


def test_spirals_score_worked_example(study):
    """Outputs 0.02, 0.97, 0.45 for labels 0, 1, 1: 2 of 3 right, MSE 0.101, not solved."""

    class Net:
        pass

    y = np.array([[0.0], [1.0], [1.0]])
    out = np.array([[0.02], [0.97], [0.45]])
    original = study.forward
    study.forward = lambda net, x: type("T", (), {"output": out})()
    try:
        score = study.spirals_score(Net(), np.zeros((3, 2)), y)
    finally:
        study.forward = original
    assert score["accuracy"] == pytest.approx(2 / 3)
    assert score["loss"] == pytest.approx((0.0004 + 0.0009 + 0.3025) / 3)
    assert not score["solved"]


@pytest.mark.slow
def test_extra_validation_leaves_s3s_training_unchanged(study):
    """Measuring on 192 extra points changes nothing S3's ``run_overfit`` records (small network,
    seed 1)."""
    run = study.run_overfit_extra(("small", 1))
    same = sys.modules["study_s3"].run_overfit(("small", 1))
    for key in ("best_val_epoch", "best_val", "final_val", "final_train", "ratio"):
        assert run[key] == same[key]
    assert len(run["val192_curve"]) == len(run["val_curve"])
