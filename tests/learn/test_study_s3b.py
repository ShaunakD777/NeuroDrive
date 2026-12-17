"""Guards for Study S3b (docs/studies/S3b.md, limitations L4.1 to L4.3): its runs are S3's runs
when nothing changes, and its measurements give the worked examples' numbers."""

import importlib.util
import math
import sys
from pathlib import Path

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


def test_a_rerun_matches_s3s_record(study):
    """RMSProp at 0.001 on seed 0 is S3's stored run, and the comparison rule sees it."""
    run = study.run_sine(("rmsprop", 0.001, 0))
    old = {(r["optimizer"], r["lr"], r["seed"]): r for r in study.s3()["runs"]["sweep"]}
    assert study.same_as_s3(run, old[("rmsprop", 0.001, 0)])
    assert not study.same_as_s3({**run, "final": run["final"] * 1.01}, old[("rmsprop", 0.001, 0)])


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
