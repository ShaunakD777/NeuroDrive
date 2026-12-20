"""Guards for Study S5i part 1 (limitation L6.7): the only change a relabelled run may have, how the
two sets of answers are compared, the verdicts on made-up numbers and the rule that picks the
failure."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.experiment.config import load_config, resolved

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s5i", ROOT / "scripts" / "study_s5i.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def human_twin(study) -> dict:
    data = resolved(load_config(ROOT / "configs" / "imitation.yaml", seed=3))
    data["tag"] = "s5c-human-s3"
    data["data"] |= {"dataset": study.HUMAN, "sha256": "x"}
    return data


def test_a_run_changes_only_its_lesson(study):
    twin = human_twin(study)
    mine = study.relabelled_config(twin, 3, "new-dataset")
    study.check_config(twin, mine)
    assert mine["data"]["dataset"] == "new-dataset" and mine["tag"] == "s5i-relabelled-s3"
    assert twin["data"]["dataset"] == study.HUMAN  # the twin's own config is left alone
    mine["training"]["epochs"] += 1
    with pytest.raises(ValueError, match="training.epochs"):
        study.check_config(twin, mine)
    with pytest.raises(ValueError, match="only the dataset"):
        study.check_config(twin, twin)
    with pytest.raises(ValueError, match="seed 4"):
        study.relabelled_config(twin, 4, "new-dataset")


def test_how_the_answers_differ(study):
    human = np.array([[1.0, 1.0], [-1.0, 1.0], [0.0, -1.0], [1.0, 1.0]])
    expert = np.array([[0.2, 1.0], [-0.2, -1.0], [0.0, -1.0], [1.0, 0.0]])
    a = study.answers(human, expert)
    assert a["steer_mean_difference"] == pytest.approx((0.8 + 0.8) / 4)
    assert a["throttle_mean_difference"] == pytest.approx((2.0 + 1.0) / 4)
    assert a["throttle_opposite"] == 0.25  # coasting (0) is not the opposite of full throttle
    assert (a["human_full_lock"], a["expert_full_lock"]) == (0.75, 0.25)
    assert (a["human_brakes"], a["expert_brakes"]) == (0.25, 0.5)


def test_the_verdicts(study):
    def held(laps: int, sign: int) -> list[str]:
        made = study.judge(laps, {"sign": sign, "estimate": 0.1 * sign})
        return [name for name, p in made.items() if p["holds"]]

    assert held(5, 1) == ["R1", "R2"]
    assert held(4, 1) == ["R2"]
    assert held(10, 0) == ["R1"]


def test_the_failure_is_the_lowest_score(study):
    rows = [{"seed": k, "relabelled": {"Q_test": q}} for k, q in ((0, 0.5), (1, 0.25), (2, 0.25))]
    assert study.pick_failure(rows) == 1
