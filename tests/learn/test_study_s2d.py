"""Guards for Study S2d (docs/studies/S2d.md, limitations L3.1 to L3.4): its runs are S2b's runs
when nothing is changed, and its measurements give the worked examples' numbers."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.init import init_network
from neurodrive.core.rng import make_rng
from neurodrive.learn.supervised.train_toy import ToyConfig

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def study():
    scripts = str(ROOT / "scripts")
    sys.path.insert(0, scripts)  # the script imports study_s2b beside it
    try:
        return _load("study_s2d"), _load("study_s2b")
    finally:
        sys.path.remove(scripts)


@pytest.mark.parametrize(
    ("task", "depth", "act", "lr", "seed"),
    [("xor", 3, "relu", 1.0, 0), ("sine", 1, "sigmoid", 0.3, 2), ("xor", 1, "tanh", 30.0, 0)],
)
def test_unchanged_settings_give_s2b_runs(study, task, depth, act, lr, seed):
    """With S2b's settings, S2d's run_one gives S2b's run_one numbers (the last case diverges)."""
    s2d, s2b = study
    new = s2d.run_one({"task": task, "depth": depth, "activation": act, "lr": lr, "seed": seed})
    old = s2b.run_one((task, depth, act, lr, seed))
    for field in (
        "final_loss",
        "solved",
        "epochs_to_threshold",
        "diverged_at",
        "rho",
        "saturated_start",
        "dead_start",
        "saturated_end",
        "dead_end",
    ):
        assert new[field] == old[field], field


def test_scale_factor_worked_example(study):
    """Sine [1, 16, 16, 16, 1]: K = sqrt(17) * sqrt(2) * sqrt(2) * sqrt(17/16) = 8.50."""
    s2d, _ = study
    assert s2d.scale_factor("sine", 3) == pytest.approx(8.50, abs=0.005)
    assert s2d.scale_factor("sine", 1) == pytest.approx(4.25, abs=0.005)
    assert s2d.scale_factor("xor", 1) == pytest.approx(2.37, abs=0.005)


def test_he_relu_network_is_the_xavier_one_scaled(study):
    """Same draws, zero biases, ReLU: the He network's output is exactly K times Xavier's."""
    s2d, _ = study
    spec = ToyConfig("sine", (1, 16, 16, 16, 1), "relu", "linear").spec
    x = np.linspace(-3, 3, 11).reshape(-1, 1)
    he = forward(init_network(spec, make_rng(5), scheme="he"), x).output
    xa = forward(init_network(spec, make_rng(5), scheme="xavier"), x).output
    np.testing.assert_allclose(he, s2d.scale_factor("sine", 3) * xa, rtol=1e-12, atol=1e-15)


def test_changed_settings_reach_the_learner(study):
    """init, width, batch and epochs are passed through to the toy config."""
    s2d, _ = study
    config = s2d.make_config(
        {
            "task": "sine",
            "depth": 3,
            "activation": "relu",
            "lr": 0.1,
            "seed": 4,
            "init": "he",
            "width": 32,
            "batch": 8,
            "epochs": 7,
        }
    )
    assert config.layer_sizes == (1, 32, 32, 32, 1)
    assert (config.init_scheme, config.batch_size, config.epochs) == ("he", 8, 7)
    run = s2d.run_one(
        {
            "task": "xor",
            "depth": 1,
            "activation": "tanh",
            "lr": 1.0,
            "seed": 0,
            "epochs": 20,
            "loss_at": (10, 20),
        }
    )
    assert set(run["loss_at"]) == {"10", "20"} and run["loss_at"]["20"] == run["final_loss"]


def test_kinks_worked_example(study):
    """Neurons 2x + 1 and -x + 1 switch on at x = -0.5 and x = 1."""
    s2d, _ = study
    spec = ToyConfig("sine", (1, 2, 1), "relu", "linear").spec
    net = init_network(spec, make_rng(0))
    net = type(net)(spec, [np.array([[2.0], [-1.0]]), net.weights[1]], [np.ones(2), net.biases[1]])
    np.testing.assert_allclose(s2d.kinks(net), [-0.5, 1.0])


def test_a_longer_run_passes_through_the_shorter_one(study):
    """Part 2 reads S2b's 3,000-epoch result at epoch 3,000 of a longer run: the same numbers."""
    s2d, _ = study
    key = {"task": "xor", "depth": 3, "activation": "sigmoid", "lr": 3.0, "seed": 1}
    short = s2d.run_one({**key, "epochs": 50})
    long = s2d.run_one({**key, "epochs": 120, "loss_at": (50, 120)})
    assert long["loss_at"]["50"] == short["final_loss"]
    assert long["rho"] == short["rho"]


def test_best_rate_at_a_checkpoint(study):
    """The lowest median at the chosen epoch wins; a tie goes to the smaller rate."""
    s2d, _ = study

    def cond(m3, m30):
        return {"loss_at": {"3000": {"median": m3}, "30000": {"median": m30}}}

    conditions = {"t|1|0.1": cond(0.5, 0.2), "t|1|1.0": cond(0.1, 0.2), "t|1|10.0": cond(0.3, 0.01)}
    assert s2d.best_rate_at(conditions, "t|1", (0.1, 1.0, 10.0), 3000) == 1.0
    assert s2d.best_rate_at(conditions, "t|1", (0.1, 1.0, 10.0), 30000) == 10.0
    conditions["t|1|10.0"] = cond(0.1, 0.01)
    assert s2d.best_rate_at(conditions, "t|1", (0.1, 1.0, 10.0), 3000) == 1.0


def test_per_layer_factor_and_stuck_rule(study):
    """S2b sine sigmoid: rho 0.39 at depth 1, 0.00078 at depth 5 -> (500) ** (1/4) = 4.73 per
    layer. A run is stuck when its final loss is at least 0.1 or it diverged."""
    s2d, _ = study
    assert s2d.per_layer_factor(0.39, 0.00078) == pytest.approx(4.729, abs=0.001)
    assert s2d.stuck_count([0.005, 0.05, 0.1, 0.2, float("inf")]) == 3
    assert s2d.num("inf") == float("inf") and s2d.num(0.5) == 0.5


def test_spirals_solved_rule_and_choice(study):
    """Outputs 0.02, 0.97, 0.45 for labels 0, 1, 1: the third is on the wrong side of 0.5, so not
    solved. The choice takes the fewest epochs that solve every tuning seed, then SGD."""
    s2d, _ = study
    spec = ToyConfig("xor", (2, 1), "tanh", "sigmoid").spec
    net = init_network(spec, make_rng(0))
    logit = np.log(np.array([0.02, 0.97, 0.45]) / (1 - np.array([0.02, 0.97, 0.45])))
    x = np.stack([logit, np.zeros(3)], axis=1)  # weight 1 on the first input, bias 0
    net = type(net)(spec, [np.array([[1.0, 0.0]])], [np.zeros(1)])
    score = s2d.spirals_score(net, x, np.array([[0.0], [1.0], [1.0]]))
    assert score["accuracy"] == pytest.approx(2 / 3) and not score["solved"]
    # 99 points exactly right and one at 0.45 for label 1: MSE 0.3025 / 100 = 0.003, below 0.01,
    # yet one point is on the wrong side, so still not solved.
    outs = np.array([0.0] * 50 + [1.0] * 49 + [0.45])
    labels = np.array([0.0] * 50 + [1.0] * 50).reshape(-1, 1)
    with np.errstate(divide="ignore"):
        logits = np.log(outs / (1 - outs))
    x = np.stack([np.clip(logits, -40, 40), np.zeros(100)], axis=1)
    score = s2d.spirals_score(net, x, labels)
    assert score["loss"] < 0.01 and score["accuracy"] == 0.99 and not score["solved"]

    def option(opt, solved_by):
        summary = {str(e): {"solved": 5 if e >= solved_by else 0} for e in s2d.SPIRALS_CHECKPOINTS}
        return {"setting": {"optimizer": opt, "lr": 0.01, "width": 16}, "summary": summary}

    chosen = s2d.choose_spirals(
        {"a": option("adam", 5000), "s": option("sgd", 5000), "b": option("adam", 2000)}
    )
    assert (chosen["name"], chosen["epochs"]) == ("b", 2000)
    del_b = s2d.choose_spirals({"a": option("adam", 5000), "s": option("sgd", 5000)})
    assert del_b["name"] == "s"
    x_mid, y_mid = s2d.spirals_between()
    assert x_mid.shape == (198, 2) and y_mid.sum() == 99
