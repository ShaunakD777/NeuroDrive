"""Guards for Study S5i part 2 (limitation L6.6): the only change a run may have, how a recording
is described, the five verdicts on made-up numbers and the rule that picks the failure."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.experiment.config import load_config, resolved
from neurodrive.learn.supervised.demos import DemoDataset

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    path = ROOT / "scripts" / "study_s5i_part2.py"
    spec = importlib.util.spec_from_file_location("study_s5i_part2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def human_twin(study) -> dict:
    data = resolved(load_config(ROOT / "configs" / "imitation.yaml", seed=3))
    data["tag"] = "s5c-human-s3"
    data["data"] |= {"dataset": study.HUMAN, "sha256": "x"}
    return data


def test_a_run_changes_only_its_dataset_and_every_arm_has_its_own_tag(study):
    twin = human_twin(study)
    tags = set()
    for arm in study.ARMS:
        mine = study.arm_config(twin, arm, 3, f"data-of-{arm}")
        study.part1().check_config(twin, mine)
        assert mine["data"]["dataset"] == f"data-of-{arm}" and mine["data"]["sha256"] is None
        tags.add(mine["tag"])
    assert tags == {"s5i2-smooth-s3", "s5i2-smoothrel-s3", "s5i2-plain-s3", "s5i2-plainrel-s3"}
    assert twin["data"]["dataset"] == study.HUMAN  # the twin's own config is left alone
    with pytest.raises(ValueError, match="seed 4"):
        study.arm_config(twin, "smooth", 4, "x")


def fake_dataset(labels: np.ndarray, episodes: np.ndarray, status: list[str]) -> DemoDataset:
    n = len(labels)
    meta = {
        "dt": 0.1,
        "episodes": [
            {"status": s, "frames": int((episodes == k).sum())} for k, s in enumerate(status)
        ],
    }
    zeros = np.zeros(n)
    return DemoDataset(
        meta=meta,
        observation=np.zeros((n, 7)),
        label=labels,
        episode=episodes,
        step=np.arange(n),
        x=zeros,
        y=zeros,
        psi=zeros,
        v=np.full(n, 10.0),
    )


def test_how_a_recording_is_described(study):
    """Drive 0: steering 0, 1, 0, 1, 0 (3 reversals in 5 steps); drive 1: all straight."""
    steer = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    labels = np.stack([steer, np.array([1, 1, 1, 1, 1, -1, 1, 1.0])], axis=1)
    d = fake_dataset(labels, np.array([0] * 5 + [1] * 3), ["finished", "crashed"])
    got = study.describe(d)
    assert (got["frames"], got["drives"], got["finished"], got["crashed"]) == (8, 2, 1, 1)
    assert got["full_lock_share"] == 2 / 8 and got["nearly_straight_share"] == 6 / 8
    assert got["steering_reversals_per_s"] == pytest.approx(3 / (8 * 0.1))
    assert got["brake_share"] == 1 / 8 and got["mean_speed_mps"] == 10.0
    assert got["seconds_per_drive"] == pytest.approx(0.4)


def gains(**signs: int) -> dict:
    names = (
        "smooth_minus_human",
        "smooth_rel_minus_smooth",
        "plain_minus_human",
        "smooth_minus_plain",
    )
    return {n: {"all": {"sign": signs.get(n, 0), "estimate": 0.1 * signs.get(n, 0)}} for n in names}


def test_the_verdicts(study):
    rows = [{"seed": k, "smooth": {"first_lap": 5 if k < 3 else None}} for k in range(10)]

    def held(g: dict, rows=rows) -> list[str]:
        return [n for n, p in study.judge(rows, g).items() if p["holds"]]

    both = gains(smooth_minus_human=1, smooth_rel_minus_smooth=1, smooth_minus_plain=1)
    assert held(both) == ["N1", "N2", "N3", "N4", "N5"]  # N4: plain is no different from human
    assert held(gains(smooth_minus_human=1, plain_minus_human=1)) == ["N1", "N2"]
    few = [{"seed": k, "smooth": {"first_lap": 5 if k < 2 else None}} for k in range(10)]
    assert "N2" not in held(both, few)  # 2 of 10 is below 3
    assert "N1" not in held(gains(smooth_minus_human=-1))


def test_the_failure_is_the_lowest_smooth_score(study):
    rows = [{"seed": k, "smooth": {"Q_test": q}} for k, q in ((0, 0.5), (1, 0.25), (2, 0.25))]
    assert study.pick_failure(rows) == 1


def test_the_recording_layout_matches_s5c(study):
    assert sum(study.S5C_DRIVES) == 22 and len(study.S5C_DRIVES) == len(study.HUMAN_PARTS) == 8
    low, high = study.S5C_FRAMES * 0.8, study.S5C_FRAMES * 1.2
    assert (round(low), round(high)) == (27050, 40574)
    assert study.STEERING["plain"] == {} and study.STEERING["smooth"]["rate"] == 0.1
