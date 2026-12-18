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


def test_batched_steer_sensitivities_equal_the_views_one_at_a_time(study):
    from neurodrive.explain.sensitivity import sensitivity

    s2c, _ = study
    network = s2c.brains(4).network(5)
    obs = np.random.default_rng(0).uniform(0, 1, size=(6, 7))
    batched = s2c.steer_sensitivities(network, obs)
    for t in range(6):
        assert np.allclose(batched[t], sensitivity(network, obs[t])[0], atol=1e-12)


def test_whole_drive_wiring_worked_example(study):
    s2c, _ = study
    # steer = tanh(h1 - h2), h1 = tanh(x0), h2 = tanh(10 x0 - 5), x0 the +60 degree ray.
    # d steer / d x0 has the sign of (1 - h1^2) - 10 (1 - h2^2): at x0 = 0 it is
    # 1 - 10 * 0.00018 > 0 (wrong for a left ray), at x0 = 0.5 it is 0.79 - 10 < 0 (right).
    w1 = np.zeros((2, 7))
    w1[0, 0], w1[1, 0] = 1.0, 10.0
    w2 = np.array([[1.0, -1.0], [0.0, 0.0]])
    spec = NetworkSpec((7, 2, 2), hidden_activation="tanh", output_activation="tanh")
    network = Network(spec, [w1, w2], [np.array([0.0, -5.0]), np.zeros(2)])
    obs = np.zeros((5, 7))
    obs[:, 0] = [0.0, 0.0, 0.5, 0.5, 0.0]
    w = s2c.drive_wiring(network, obs)
    assert w["share_right"] == [0.4, 0.0, 0.0, 0.0]  # rays with s = 0 are not wired right
    assert w["flips"] == [2, 0, 0, 0] and not w["steady"]
    assert w["whole_drive_right"] == 0  # right at 2 of 5 steps is not "more than half"
    always = s2c.drive_wiring(wired([-0.2, -0.4, 0.4, 0.2]).network(0), obs)
    assert always["whole_drive_right"] == 4 and always["steady"]


def test_breakdown_worked_example(study):
    s2c, _ = study
    # S2a's example: steer's slope -0.5 to the centre ray, which grows by 0.3 (15 m, a jump),
    # and -0.01 to the +60 degree ray, which shrinks by 0.05: predicted -0.15 + 0.0005 = -0.1495.
    jac = np.zeros((2, 2, 7))
    jac[1, 0, 2], jac[1, 0, 0] = -0.5, -0.01  # the slopes at the later step b
    jac[0, 0, 2] = -0.3  # at a: the trapezoid uses (-0.3 - 0.5) / 2 = -0.4 for the centre ray
    obs = np.full((2, 7), 0.5)
    obs[1, 2] += 0.3
    obs[1, 0] -= 0.05
    actions = np.array([[0.2, 0.1], [0.04, 0.1]])
    b = s2c.breakdown(jac, obs, actions, 1)
    assert b["actual"][0, 0] == pytest.approx(-0.16)
    assert b["end"][0, 0] == pytest.approx(-0.1495)
    assert b["trapezoid"][0, 0] == pytest.approx(-0.4 * 0.3 + (-0.005) * -0.05)
    assert b["jumped"].tolist() == [True]


def test_recorded_actions_are_the_brains_outputs_and_jacobians_match(study):
    from neurodrive.core.nn.forward import forward
    from neurodrive.explain.sensitivity import sensitivity

    s2c, s2a = study
    rec, population, _ = s2c.drive(s2a.load_track(), 1)
    i = 11  # S2a's crash car (seed 1, car 12)
    obs = rec.observation[:50, i]
    assert np.allclose(rec.action[:50, i], forward(population.network(i), obs).output)
    jac = s2c.jacobians(population.network(i), obs)
    for t in (0, 25, 49):
        assert np.allclose(jac[t], sensitivity(population.network(i), obs[t]), atol=1e-12)
