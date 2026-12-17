"""Guards for Study S2c (docs/studies/S2c.md, limitations L2.3 to L2.5): its brains are S2a's,
and its measurements give the worked examples' numbers."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.network import Network
from neurodrive.core.nn.population import Population
from neurodrive.core.nn.spec import NetworkSpec

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def study():
    scripts = str(ROOT / "scripts")
    sys.path.insert(0, scripts)  # the script imports study_s2a beside it
    try:
        return _load("study_s2c"), _load("study_s2a")
    finally:
        sys.path.remove(scripts)


def wired(steer_side: list[float]) -> Population:
    """A 7 -> 2 tanh network whose steer reads only the four side rays (+60, +30, -30, -60)."""
    w = np.zeros((2, 7))
    w[0, [0, 1, 3, 4]] = steer_side
    spec = NetworkSpec((7, 2), hidden_activation="tanh", output_activation="tanh")
    return Population.from_networks([Network(spec, [w], [np.zeros(2)])])


def test_tanh_xavier_brains_are_s2as_and_the_apps(study):
    s2c, s2a = study
    track = s2a.load_track()
    for seed in (0, 7):
        _, theirs = s2a.scenario(track, seed)
        ours = s2c.brains(seed)
        assert all(ours.network(i).equals(theirs.network(i)) for i in range(s2a.N_CARS))


def test_other_configurations_change_only_what_they_name(study):
    s2c, _ = study
    he, xavier = s2c.brains(3, "relu", "he"), s2c.brains(3, "relu", "xavier")
    assert he.network(0).spec.hidden_activation == "relu"
    assert he.network(0).spec.output_activation == "tanh"
    # same draws from the same stream, scaled by a different limit: He / Xavier = sqrt(23 / 7)
    ratio = he.network(0).weights[0] / xavier.network(0).weights[0]
    assert np.allclose(ratio, np.sqrt(23 / 7))


def test_side_sensitivity_worked_example(study):
    s2c, _ = study
    # At an observation where steer's sum is 0, tanh's slope is 1, so the sensitivities are the
    # weights themselves: mean of |-0.2|, |-0.4|, |0.4|, |0.2| = 0.3.
    pop = wired([-0.2, -0.4, 0.4, 0.2])
    obs = np.array([0.5, 0.5, 1.0, 0.5, 0.5, 0.0, 0.0])  # -0.1 - 0.2 + 0.2 + 0.1 = 0
    assert s2c.side_sensitivity(pop, 0, obs) == pytest.approx(0.3, abs=1e-12)
