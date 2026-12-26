"""Guards for Study S7b (limitation L8.1): every config is S7's with only the roads, the dataset,
the seed and the tag changed; the Brief's worked examples; the predictions judged on made-up
numbers; the failure rule."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.experiment.compare import BUDGETS, Checkpoint, RunSeries, candidates
from neurodrive.experiment.config import parse_config

ROOT = Path(__file__).resolve().parents[2]
DATASET = "20261218-151336-expert-s13"


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s7b", ROOT / "scripts" / "study_s7b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("arm", ["imitation", "dagger", "ga", "random_search"])
def test_each_config_is_s7s_with_only_the_roads_dataset_seed_and_tag_changed(study, arm):
    data = study.s7b_config(arm, 50, DATASET)
    study.check_config(arm, 50, data)  # refuses anything else
    changed = study.s13().changed_keys(study.s7_config(arm, 50), data)
    assert changed <= study.ALLOWED and "tag" in changed
    assert data["seed"] == 50 and data["tag"] == f"s7b-{arm}-s50"
    config = parse_config(data, source=data["tag"])
    if arm in study.TEACHER_ARMS:
        assert data["data"]["dataset"] == DATASET
    section = study.ROAD_SECTION[arm]
    if section is not None:
        assert data[section]["track"] is None
        assert data[section]["tracks"] == study.s13().training_roads()
        assert len(data[section]["tracks"]) == 10
    if arm in study.EVOLUTION_ARMS:
        assert config.budget.env_steps == 40_000_000 and config.budget.units is None
    if arm == "imitation":
        assert data["training"]["epochs"] == 300 and data["checkpoint_every"] == 3
    if arm == "dagger":
        assert data["dagger"]["start_lateral_m"] == 3.0  # S7's wide starts


def test_a_config_that_changes_more_is_refused(study):
    data = study.s7b_config("ga", 50, DATASET)
    data["variation"]["mutation_rate"] = 0.5
    with pytest.raises(ValueError, match="changes more than allowed"):
        study.check_config("ga", 50, data)


def test_the_seeds_are_fresh_and_twenty(study):
    assert study.SEEDS == tuple(range(50, 70))
    used = set(range(0, 50))  # S5-S13 and the limitation studies used seeds 0-49
    assert not used & set(study.SEEDS)


def test_the_worked_examples(study):
    assert study.x_lap([(2e6, 0.7), (4e6, 0.9), (6e6, 1.0)]) == 6e6
    assert math.isinf(study.x_lap([(2e6, 0.7)]))
    assert study.low_group([0.9, 0.85, 0.8, 0.5, 0.3]) == 2
    assert study.finite_median([1.0, None, None]) == math.inf
    assert study.finite_median([1.0, 3.0, None]) == 3.0


def test_the_primary_pick_reads_ten_chances(study):
    checkpoints = tuple(
        Checkpoint(
            u,
            dict.fromkeys(BUDGETS, float(u)),
            dict.fromkeys(("training_completion", "training_progress"), 1.0),
            validation=1.0 if u == 3 else 0.5,
            roads_training=(1.0, 1.0),
        )
        for u in range(0, 301, 1)
    )
    run = RunSeries("r", "imitation", "g", 50, 1, checkpoints, None, several_roads=True)
    picks = study.picks_of(run)
    assert picks["all"].unit == 3 and picks["equal"].unit == 1 and picks["last"].unit == 300
    assert len(candidates(run, "equal")) == 10


def _tables(level: float, n: int = 20, spread: float = 0.01) -> np.ndarray:
    """Test tables (n, 20, 2) of made-up seeds around ``level``."""
    rng = make_rng(int(level * 1000))
    return np.clip(level + spread * rng.standard_normal((n, 20, 2)), 0.0, 1.0)


def test_the_predictions_on_made_up_numbers(study):
    tables = {
        "imitation": _tables(0.68),
        "dagger": _tables(0.98),
        "ga": _tables(0.80),
        "random_search": _tables(0.80),
    }
    q = {a: {p: [float(t.mean()) for t in tables[a]] for p in study.PICKS} for a in tables}
    q["imitation"]["last"] = [v - 0.3 for v in q["imitation"]["last"]]
    circuits = {"imitation": [0.3] * 20, "dagger": [0.75] * 20, "ga": [0.3] * 20,
                "random_search": [0.3] * 20}  # fmt: skip
    laps = {"imitation": [None] * 20, "dagger": [1e5] * 20, "ga": [None] * 18 + [3e7, 3e7],
            "random_search": [None] * 20}  # fmt: skip
    h = study.judge(tables, circuits, q, laps)
    assert h["X1"]["holds"] and h["X1"]["laps"]["ga"] == 2
    assert not h["G1"]["holds"] and h["G1"]["Q imitation - Q ga"]["sign"] == -1
    assert h["G2"]["holds"] and h["G3"]["holds"] and h["G4"]["holds"]
    assert h["C1"]["holds"] and h["B1"]["holds"]
    assert h["E1"]["holds"]  # the same pick under both schedules
    assert h["R1"]["holds"] and not h["R2"]["holds"]


def test_the_failure_rule(study):
    rows = [
        {"arm": "dagger", "seed": 51, "run_id": "d", "Q": {"equal": 0.4}, "equal": {"unit": 3}},
        {"arm": "imitation", "seed": 51, "run_id": "i", "Q": {"equal": 0.4}, "equal": {"unit": 7}},
        {"arm": "ga", "seed": 50, "run_id": "g", "Q": {"equal": 0.1}, "equal": {"unit": 9}},
    ]
    f = study.pick_failure(rows)
    assert f["run_id"] == "i" and f["unit"] == 7  # GA left out; tie at 0.4 goes to imitation
