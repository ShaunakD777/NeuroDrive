"""Guards for Study S11f (limitation L12.5): the mirror, the leans on the Brief's numbers, the
symmetrised driver, and the predictions' arithmetic."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.env.policies import NeuronPolicy

ROOT = Path(__file__).resolve().parents[2]
O = np.array([[0.2, 0.4, 1.0, 0.8, 0.9, 0.5, 0.1]])  # noqa: E741 - the Brief's name
O_MIRROR = np.array([[0.9, 0.8, 1.0, 0.4, 0.2, 0.5, -0.1]])


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s11f", ROOT / "scripts" / "study_s11f.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Example:
    """The Brief's network: (0.30, 0.50) on o and (-0.10, 0.30) on its mirror image."""

    def act(self, observations):
        left = observations[:, 6] > 0
        return np.where(left[:, None], [0.30, 0.50], [-0.10, 0.30])


def test_the_mirror_image_and_its_mirror_image(study):
    np.testing.assert_array_equal(study.mirrored(O), O_MIRROR)
    np.testing.assert_array_equal(study.mirrored(study.mirrored(O)), O)


def test_leans_match_the_worked_example(study):
    np.testing.assert_allclose(study.leans(Example(), O), [[0.10, 0.10]])


@pytest.mark.parametrize(
    ("variant", "action"),
    [
        ("none", [0.30, 0.50]),
        ("steer", [0.20, 0.50]),
        ("throttle", [0.30, 0.40]),
        ("both", [0.20, 0.40]),
    ],
)
def test_symmetrised_driver_on_the_worked_example(study, variant, action):
    driver = study.Symmetrised(Example(), variant)
    np.testing.assert_allclose(driver.act(O), [action])
    if variant == "both":  # no side is left
        np.testing.assert_allclose(study.leans(driver, O), [[0.0, 0.0]], atol=1e-15)


def test_a_neuron_with_opposite_weights_has_no_lean(study):
    neuron = NeuronPolicy()
    neuron.w_left, neuron.w_right, neuron.throttle = -2.0, 2.0, 0.3
    np.testing.assert_allclose(study.leans(neuron, O), [[0.0, 0.0]], atol=1e-15)


def test_an_unknown_variant_is_refused(study):
    with pytest.raises(ValueError, match="variant"):
        study.Symmetrised(Example(), "left")


def test_share_removed_and_the_larger_lean(study):
    assert study.share_removed(-0.4, -0.1) == pytest.approx(0.75)
    assert study.share_removed(-0.2, 0.3) == pytest.approx(-0.5)  # it grew, on the other side
    n = {"size_steer": 0.1, "size_throttle": 0.3, "mean_steer": 0.05, "mean_throttle": -0.2}
    assert study.larger_lean(n) == -0.2


def test_l2_needs_both_arms_and_the_throttle_ahead(study, monkeypatch):
    monkeypatch.setattr(study, "spearman_interval", lambda x, y: {"sign": 0})

    def groups(throttle_m: float):
        gaps = {"none": -0.4, "steer": -0.3, "throttle": throttle_m, "both": 0.0}
        row = {**dict.fromkeys(study.LEAN_KEYS, 0.1), "M": -0.4}
        row["drives"] = {v: {"M": m} for v, m in gaps.items()}
        return {g: [row] * 10 for g in study.GROUPS}

    assert study.judge(groups(-0.1), [])["L2"]["holds"]
    assert not study.judge(groups(-0.3), [])["L2"]["holds"]
    assert not study.judge(groups(-0.1), [])["L1"]["holds"]  # no lean is larger than normal's
