"""Guards for Study S5f part 1 (limitation L6.2): the four stopping rules on the Brief's worked
example and on the special cases, the gain's worked example, what each rule costs, the verdicts on
made-up numbers, and the rule that picks the failure."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.experiment.compare import BUDGETS, EXAM_METRICS, Checkpoint, RunSeries
from neurodrive.experiment.config import load_config, resolved

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s5f", ROOT / "scripts" / "study_s5f.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_of(laps: list[float], v: list[float], progress: list[float] | None = None) -> RunSeries:
    """A run with T(u) = laps[u] and V(u) = v[u]; its training drives take 100 car-steps per
    checkpoint and its validation drives 1,000."""
    progress = laps if progress is None else progress
    checkpoints = tuple(
        Checkpoint(
            u,
            dict.fromkeys(BUDGETS, 0.0),
            {
                **dict.fromkeys(EXAM_METRICS, 0.0),
                "training_completion": t,
                "training_progress": g,
            },
            training_steps=100,
            validation=score,
            validation_steps=1000,
        )
        for u, (t, g, score) in enumerate(zip(laps, progress, v, strict=True))
    )
    return RunSeries("made-up", "imitation", "g", 0, 1, checkpoints, None)


# ── the rules ───────────────────────────────────────────────────────────────────────────────


def test_the_rules_on_the_worked_example(study):
    run = run_of([0, 0.6, 1, 1, 1, 1], [0.02, 0.50, 0.70, 0.75, 0.82, 0.90])
    assert study.first_lap(run) == 2
    assert study.picks(run) == {"first": 2, "plus2": 4, "valid": 5, "last": 5}


def test_two_epochs_are_counted_from_the_first_lap_even_if_the_network_stops_lapping(study):
    run = run_of([0, 1, 0, 0, 1, 1], [0.0, 0.9, 0.3, 0.2, 0.5, 0.6])
    assert study.picks(run) == {"first": 1, "plus2": 3, "valid": 1, "last": 5}


def test_a_first_lap_at_the_very_end_cannot_go_past_the_last_epoch(study):
    assert study.picks(run_of([0, 0.9, 1], [0.1, 0.2, 0.3]))["plus2"] == 2
    assert study.picks(run_of([0, 1, 1], [0.1, 0.2, 0.3]))["plus2"] == 2


def test_a_run_that_never_laps_gives_both_rules_the_training_pick(study):
    run = run_of([0, 0.4, 0.8, 0.8, 0.2], [0.1] * 5, progress=[0.1, 0.5, 0.7, 0.9, 0.3])
    assert study.first_lap(run) is None
    assert study.picks(run) == {"first": 3, "plus2": 3, "valid": 0, "last": 4}


def test_what_each_rule_drives_to_choose(study):
    run = run_of([0, 0.6, 1, 1, 1, 1], [0.1] * 6)
    steps = study.selection_steps(run.checkpoints, study.first_lap(run))
    assert steps == {"first": 300, "plus2": 300, "valid": 6000, "last": 0}  # epochs 0, 1 and 2
    assert study.selection_steps(run.checkpoints, None)["first"] == 600  # never lapped: all


# ── the runs ────────────────────────────────────────────────────────────────────────────────


def test_a_config_is_the_shipped_one_with_a_fresh_seed(study):
    shipped = resolved(load_config(ROOT / "configs" / "imitation.yaml"))
    changed = study.script("study_s13").changed_keys(shipped, study.s5f_config(30))
    assert changed == {"seed", "tag", "data.dataset"}
    assert len(study.SEEDS) == 20 and not set(study.SEEDS) & set(range(30))


# ── the gain and the verdicts ───────────────────────────────────────────────────────────────


def tables(scores: list[float]) -> np.ndarray:
    """Every road of seed i scores scores[i]: (seeds, 20 pairs of roads, 2)."""
    return np.tile(np.array(scores)[:, None, None], (1, 20, 2))


def test_the_gain_of_the_worked_example(study):
    quality = study.s11().quality
    gain = quality(tables([0.75, 0.72, 0.80])) - quality(tables([0.60, 0.70, 0.65]))
    c = study.s11().contrast(gain, study.s11().BANDS["all"])
    assert c["estimate"] == pytest.approx(0.15)
    assert c["sign"] == 1  # all three gained


def test_the_verdicts(study):
    def gains(first: int, last: int, valid: int) -> dict:
        return {"first": {"sign": first}, "last": {"sign": last}, "valid": {"sign": valid}}

    def held(made: dict) -> list[str]:
        return [name for name, p in study.judge(made).items() if p["holds"]]

    assert held(gains(1, 1, 0)) == ["W1", "W2", "W3"]
    assert held(gains(0, 0, 0)) == ["W3"]  # nothing clear: W3 holds without showing equality
    assert held(gains(-1, 1, -1)) == ["W2"]
    assert held(gains(1, -1, 1)) == ["W1"]  # clearly better than the validation rule fails W3


def test_the_epochs_after_the_first_lap(study):
    rows = [
        {"first_lap": 2, "V_of": [0.0, 0.5, 0.7, 0.75, 0.82], "T_of": [0, 0.6, 1, 1, 1]},
        {"first_lap": 1, "V_of": [0.0, 0.5, 0.6, 0.9, 0.1], "T_of": [0, 1, 1, 0.9, 0]},
        {"first_lap": None, "V_of": [0.0] * 5, "T_of": [0.0] * 5},
    ]
    made = study.after_the_lap([*rows, rows[0] | {"V_of": [0.3] * 60, "T_of": [1.0] * 60}])
    assert len(made) == study.WINDOW + 1
    two = made[study.AFTER]
    assert two["runs"] == 3 and two["still_lap"] == 2  # epochs 4, 3 and 4
    assert two["V"]["median"] == pytest.approx(0.82)
    assert two["gain"] == pytest.approx(0.12)  # of 0.12, 0.40 and 0
    assert made[-1]["runs"] == 1  # the short runs have ended


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def test_the_failure_is_the_largest_loss_or_else_the_lowest_score(study):
    def row(seed: int, first: float, plus2: float) -> dict:
        return {
            "seed": seed,
            "run_id": f"r{seed}",
            "first": {"unit": 1, "Q_test": first},
            "plus2": {"unit": 3, "Q_test": plus2},
        }

    lost = study.pick_failure([row(30, 0.5, 0.8), row(31, 0.75, 0.5), row(32, 0.75, 0.5)])
    assert (lost["seed"], lost["lost"], lost["lost_any"]) == (31, 0.25, True)
    none = study.pick_failure([row(30, 0.5, 0.8), row(31, 0.4, 0.5), row(32, 0.5, 0.5)])
    assert (none["seed"], none["lost_any"]) == (31, False)
