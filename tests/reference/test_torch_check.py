"""The PyTorch cross-check (reference/torch_check.py) agrees with our maths, and its controls fail.

Skipped unless PyTorch is installed, which it is not in the normal environment. Run it with:

    uv run --with torch python -m pytest tests/reference
"""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location(
        "torch_check", ROOT / "reference" / "torch_check.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_worked_example_matches(check):
    numbers = check.worked_example()
    assert {name: ours for name, (ours, _) in numbers.items()} == {
        "loss": 9.0,
        "dL/dw": -18.0,
        "dL/db": -6.0,
        "dL/dx": -12.0,
    }
    assert all(ours == theirs for ours, theirs in numbers.values())


@pytest.mark.parametrize(
    "group",
    [
        "gradient_checks",
        "optimizer_checks",
        "training_checks",
        "minibatch_checks",
        "explanation_checks",
        "decay_checks",
        "policy_checks",
    ],
)
def test_every_case_agrees_with_pytorch(check, group):
    checks = getattr(check, group)()
    assert checks
    assert [c.case for c in checks if not c.passed] == []


def test_the_negative_controls_are_caught(check):
    controls = check.control_checks()
    assert len(controls) == 5
    assert not any(c.passed for c in controls)
    # Every control misses by far more than rounding (the pass rule allows about 1e-12).
    assert min(c.max_diff for c in controls) > 1e-6


def test_the_policy_check_covers_both_kinds_and_the_worked_example(check):
    """L10.6: plain and squashed cases, and the Brief's squashed example, 0.985980."""
    import numpy as np

    from neurodrive.core.nn.network import Network
    from neurodrive.core.nn.spec import NetworkSpec
    from neurodrive.learn.rl.gaussian_policy import GaussianPolicy

    names = [c.case for c in check.policy_checks()]
    assert any(n.startswith("plain") for n in names)
    assert any(n.startswith("squashed") for n in names)
    net = Network(NetworkSpec(layer_sizes=(1, 1)), [np.zeros((1, 1))], [np.array([1.0])])
    policy = GaussianPolicy(net, [np.log(0.5)], squash=True)
    theirs, _, _ = check.torch_log_probs(policy, np.ones((1, 1)), np.array([[1.4]]))
    assert float(theirs.detach()[0]) == pytest.approx(0.985980, abs=1e-6)


def test_the_compare_rule(check):
    assert check.compare([(1.0 + 1e-13, 1.0)]) == (pytest.approx(1e-13), True)
    assert check.compare([(1.0 + 1e-8, 1.0)])[1] is False
    assert check.compare([([1.0, 2.0], [1.0])]) == (float("inf"), False)


def test_the_recording_loader_deals_what_the_learner_trains_on(check):
    """The minibatch check sees every example once per epoch, in the learner's own batches."""
    import numpy as np

    pairs = check.minibatch_pair("xor", "sgd")
    losses_ours, losses_torch = pairs[0]
    assert len(losses_ours) == len(losses_torch) == check.minibatch_epochs("xor", "sgd")
    assert np.allclose(losses_ours, losses_torch, rtol=check.RTOL, atol=check.ATOL)
