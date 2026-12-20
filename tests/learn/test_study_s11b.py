"""Guards for Study S11b (limitation L5.2, ADR-109): V2's sample and Spearman's rho on the Brief's
example, what counts as a tie, the five predictions on made-up numbers and the failure pick."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.experiment.store import RunStore

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s11b", ROOT / "scripts" / "study_s11b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_v2_sample_spreads_six_checkpoints_evenly(study):
    assert study.sample_units(list(range(11))) == [0, 2, 4, 6, 8, 10]
    assert study.sample_units([3, 5, 9]) == [3, 5, 9]
    assert study.sample_units(list(range(109))) == [0, 22, 43, 65, 86, 108]


def test_spearman_on_the_briefs_example(study):
    assert study.spearman([0.62, 0.81, 0.74, 0.50], [0.55, 0.70, 0.72, 0.40]) == pytest.approx(0.8)
    assert study._ranks([0.5, 0.2, 0.5, 0.9]).tolist() == [2.5, 1.0, 2.5, 4.0]  # average ranks
    assert study.spearman([1.0, 1.0, 1.0, 1.0], [0.1, 0.2, 0.3, 0.4]) is None  # V constant
    assert study.spearman([0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]) == pytest.approx(-1.0)


def test_one_network_saved_twice_is_not_a_tie(study, tmp_path):
    store = RunStore.create(tmp_path, "ga", "t", {"method": "ga", "seed": 0})
    a, b = (init_network(NetworkSpec(), make_rng(s)) for s in (1, 2))
    for unit, net in ((0, a), (1, a), (2, b)):
        store.save_checkpoint(unit, net)
    assert not study.tie(store.path, [0, 1])
    assert study.tie(store.path, [0, 1, 2])
    assert not study.tie(store.path, [2])


def _row(arm: str, seed: int, lost: float, q_valid: float, laps=True, tie=False, rho=0.7):
    return {
        "arm": arm,
        "seed": seed,
        "run_id": f"{arm}-{seed}",
        "lost": lost,
        "laps": laps,
        "tie_validation": tie,
        "tie_training": True,
        "rho": {"rho": rho},
        "train": {"unit": 1},
        "valid": {"unit": 2, "Q_test": q_valid},
    }


def test_the_predictions_on_made_up_numbers(study):
    rows = [_row("ga", s, -0.1, 0.5, tie=s == 20) for s in range(20, 30)]
    rows.append(_row("ppo", 20, -0.1, 0.5, laps=False, tie=True, rho=None))  # does not lap
    delta = np.full((10, 20), 0.1)
    delta[:, 10:] = 0.2  # tight roads gain more
    made = study.judge(rows, delta, [0.05] * 10)
    assert made["V1"]["runs_that_lap"] == 10
    assert made["V1"]["tie_share_validation"] == pytest.approx(0.1)
    assert made["V1"]["holds"]  # at most 10 %
    assert made["V1"]["tie_share_training"] == 1.0
    assert made["V2"]["median_rho"] == pytest.approx(0.7) and made["V2"]["holds"]
    assert made["V2"]["runs_without_rho"] == 1
    assert made["V3"]["holds"] and made["V3"]["delta"]["estimate"] == pytest.approx(0.15)
    assert made["V4"]["holds"]
    assert made["V5"]["holds"]
    flat = study.judge(rows, np.zeros((10, 20)), [0.0] * 10)
    assert not flat["V3"]["holds"] and not flat["V4"]["holds"] and not flat["V5"]["holds"]


def test_the_failure_pick(study):
    rows = [
        _row("ga", 21, 0.30, 0.4),
        _row("ppo", 20, 0.30, 0.5),  # the same loss, a lower seed: picked
        _row("imitation_ga", 20, 0.90, 0.1),  # a hybrid: never picked
        _row("es", 20, -0.20, 0.2),
    ]
    assert study.pick_failure(rows)["run_id"] == "ppo-20"
    gained = [_row("ga", 21, -0.1, 0.4), _row("es", 22, -0.2, 0.3), _row("ppo", 22, -0.1, 0.3)]
    f = study.pick_failure(gained)  # none lost: the lowest validation-pick Q, then the arm order
    assert not f["lost_any"] and f["run_id"] == "es-22"
