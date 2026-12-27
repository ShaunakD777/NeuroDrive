"""Reference cross-check: do our from-scratch gradients and optimizer steps match PyTorch's?

Run from the repository root (PyTorch is fetched for this run only; it is not a dependency):

    uv run --with torch python reference/torch_check.py

NeuroDrive computes gradients with hand-written backpropagation (core/nn/backward.py) and updates
weights with hand-written optimizers (core/optim). PyTorch computes the same gradients with
*automatic differentiation* (it records the forward pass and applies the chain rule itself) and has
its own SGD, Momentum, RMSprop and Adam. If both agree on many random cases, our maths and our
conventions (MSE without a 1/2, Huber with one, PyTorch-style momentum, epsilon after the square
root) are right. Eight groups of checks:

1. Gradients: every hidden activation x every output activation x three losses x two batch shapes
   (96 random networks): the loss, the output, dL/dW, dL/db and dL/d(inputs).
2. Optimizer steps: each optimizer at two settings is fed the same 50 gradients (sizes from 1e-6
   to 100, so epsilon matters) as torch.optim; the parameters are compared after every step.
3. Training: a ToyLearner on sine and xor (full batch, 200 epochs; RMSProp 20) against a PyTorch
   loop that starts from the same weights and data; the loss of every epoch and the final weights.
   Over 200 epochs RMSProp amplifies rounding differences (see TRAIN_EPOCHS_RMSPROP); that drift
   is printed for information next to the drift between two orderings of our own RMSProp.
4. Minibatch training (limitation L4.5): a ToyLearner with minibatches (sine B = 16, xor B = 1)
   against a PyTorch loop fed exactly the batches our loader dealt, in the same order; the full
   training loss before every epoch and the final weights.
5. Explanations (L4.5): the sensitivity table (explain/sensitivity.py) of the outputs and of a
   hidden layer against PyTorch's Jacobian; the contributions' receipt (explain/contributions.py)
   against PyTorch's weighted sums; the straight-line prediction f(x) + J (x' - x) of the what-if
   breakdown against PyTorch's Jacobian-vector product; the DAG sensitivity (explain/dag.py) of
   random networks with skip wires against autograd through the same DAG built in PyTorch.
6. Decay (L4.2, ADR-103): the rate halving every h steps against torch.optim.lr_scheduler's
   ExponentialLR with gamma = 2^(-1/h), for every optimizer; weight decay against SGD's
   weight_decay (the same as ours for plain SGD) and AdamW; both together.
7. The RL policy (limitation L10.6, ADR-135): log pi of the Gaussian policy
   (learn/rl/gaussian_policy.py) and the gradient of sum_n w_n log pi(a_n | s_n) over every weight,
   bias and log sigma, plain (Normal(mu, sigma)) and squashed (PyTorch's
   TransformedDistribution(Normal(z, sigma), TanhTransform), the change-of-variables density), for
   random driving and corridor networks, against autograd.
8. Negative controls: deliberately wrong versions must FAIL their check, or the check could not
   see a mistake: Adam without bias correction and RMSProp with epsilon inside the square root
   (group 2), minibatches fed to PyTorch in another order (group 4), Adam's weight decay
   applied to the new instead of the old weights (group 6), and the squashed log pi without its
   tanh correction (group 7).

Pass rule (NumPy's allclose): |ours - torch| <= ATOL + RTOL * |torch| for every number, in
float64 (about 16 significant digits), so only rounding differences are allowed. The exit code is
0 only when every check passes and every control fails.

This folder may import PyTorch; nothing under src/ may import it or this folder (ADR-006,
tests/test_from_scratch.py).
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from neurodrive.core.losses import huber, huber_grad, mse, mse_grad
from neurodrive.core.nn.backward import backward
from neurodrive.core.nn.dag import DagNetwork, dag_forward
from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.optim import make_optimizer
from neurodrive.core.optim.adam import Adam
from neurodrive.core.optim.base import params_of
from neurodrive.core.optim.decay import DecayedOptimizer
from neurodrive.core.optim.rmsprop import RMSProp
from neurodrive.core.rng import child_rng, make_rng
from neurodrive.explain.contributions import layer_contributions
from neurodrive.explain.dag import dag_sensitivity
from neurodrive.explain.sensitivity import sensitivity
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy, log_one_minus_tanh_squared
from neurodrive.learn.supervised.train_toy import ToyConfig, ToyLearner

RTOL = 1e-10  # allowed gap relative to PyTorch's number
ATOL = 1e-12  # allowed gap for numbers close to 0
SEED = 2026

ACTIVATIONS = ("tanh", "sigmoid", "relu", "linear")
TORCH_ACTIVATIONS = {
    "tanh": torch.nn.Tanh,
    "sigmoid": torch.nn.Sigmoid,
    "relu": torch.nn.ReLU,
    "linear": torch.nn.Identity,
}
# (name, Huber delta or None): the same loss function on both sides.
LOSSES = (("mse", None), ("huber", 1.0), ("huber", 0.5))
GRAD_LAYERS = (3, 5, 4, 2)
GRAD_BATCH = 8

# (optimizer, learning rate, settings): defaults and a non-default set for each.
OPTIMIZER_CASES = (
    ("sgd", 0.1, {}),
    ("sgd", 0.003, {}),
    ("momentum", 0.05, {"beta": 0.9}),
    ("momentum", 0.01, {"beta": 0.5}),
    ("rmsprop", 0.01, {"rho": 0.9, "eps": 1e-8}),
    ("rmsprop", 0.001, {"rho": 0.99, "eps": 1e-6}),
    ("adam", 0.01, {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}),
    ("adam", 0.1, {"beta1": 0.8, "beta2": 0.99, "eps": 1e-6}),
)
OPTIMIZER_SHAPES = ((4, 3), (4,), (2, 4), (2,))
OPTIMIZER_STEPS = 50

TRAIN_TASKS = ("sine", "xor")
TRAIN_RATES = {"sgd": 0.1, "momentum": 0.05, "rmsprop": 0.003, "adam": 0.01}
TRAIN_EPOCHS = 200
# RMSProp is compared strictly for its first 20 epochs only. Later its parameters jitter by steps
# of about lr · sign(g), and which way a step goes depends on the last digit of a gradient close to
# 0, so two runs of the *same* maths in a different rounding order drift apart by up to about lr.
# rounding_sensitivity() measures that drift; it is information, not a check.
TRAIN_EPOCHS_RMSPROP = 20
TRAIN_SEED = 7


@dataclass(frozen=True)
class Check:
    """One compared case: its group and name, the largest |ours - torch|, and whether it passed."""

    group: str
    case: str
    max_diff: float
    passed: bool


def compare(pairs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, bool]:
    """The largest absolute difference over all (ours, torch) pairs, and whether all are close."""
    max_diff, passed = 0.0, True
    for ours, theirs in pairs:
        ours, theirs = np.asarray(ours, dtype=np.float64), np.asarray(theirs, dtype=np.float64)
        if ours.shape != theirs.shape:
            return float("inf"), False
        if ours.size:
            max_diff = max(max_diff, float(np.max(np.abs(ours - theirs))))
        passed = passed and bool(np.allclose(ours, theirs, rtol=RTOL, atol=ATOL))
    return max_diff, passed


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().numpy().copy()


def torch_model(network: Network) -> torch.nn.Sequential:
    """A PyTorch copy of ``network``: nn.Linear layers (weights (n_out, n_in), like ours)."""
    spec = network.spec
    layers: list[torch.nn.Module] = []
    for layer, (w, b) in enumerate(zip(network.weights, network.biases, strict=True)):
        n_out, n_in = w.shape
        linear = torch.nn.Linear(n_in, n_out, dtype=torch.float64)
        with torch.no_grad():
            linear.weight.copy_(torch.from_numpy(w))
            linear.bias.copy_(torch.from_numpy(b))
        layers += [linear, TORCH_ACTIVATIONS[spec.activation_name(layer)]()]
    return torch.nn.Sequential(*layers)


def linear_layers(model: torch.nn.Sequential) -> list[torch.nn.Linear]:
    return [m for m in model if isinstance(m, torch.nn.Linear)]


def our_loss(name: str, delta: float | None) -> tuple[Callable, Callable]:
    if name == "mse":
        return mse, mse_grad
    return (lambda p, t: huber(p, t, delta)), (lambda p, t: huber_grad(p, t, delta))


def torch_loss(name: str, delta: float | None, output: torch.Tensor, target: torch.Tensor):
    if name == "mse":
        return F.mse_loss(output, target)
    return F.huber_loss(output, target, delta=delta)


# --- 1. Gradients ---------------------------------------------------------------------------


def gradient_case(
    x: np.ndarray, y: np.ndarray, network: Network, loss: str, delta: float | None
) -> tuple[float, bool]:
    """Loss, output and every gradient of ``network`` on (x, y), ours against PyTorch's."""
    loss_fn, loss_grad = our_loss(loss, delta)
    trace = forward(network, x)
    ours_loss = loss_fn(trace.output, y)
    grads = backward(network, trace, loss_grad(trace.output, y))

    model = torch_model(network)
    x_t = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    out = model(x_t)
    torch_value = torch_loss(loss, delta, out, torch.from_numpy(y))
    torch_value.backward()
    layers = linear_layers(model)
    pairs = [(np.array(ours_loss), to_numpy(torch_value)), (trace.output, to_numpy(out))]
    for gw, gb, layer in zip(grads.weights, grads.biases, layers, strict=True):
        pairs += [(gw, to_numpy(layer.weight.grad)), (gb, to_numpy(layer.bias.grad))]
    pairs.append((grads.inputs, to_numpy(x_t.grad)))
    return compare(pairs)


def gradient_checks() -> list[Check]:
    """Group 1: 4 hidden x 4 output activations x 3 losses x (one example, a batch of 8)."""
    rng = make_rng(SEED)
    checks = []
    for hidden in ACTIVATIONS:
        for output in ACTIVATIONS:
            spec = NetworkSpec(GRAD_LAYERS, hidden_activation=hidden, output_activation=output)
            for loss, delta in LOSSES:
                for batch in (None, GRAD_BATCH):
                    loss_name = loss if delta is None else f"huber(d={delta})"
                    shape = "1 example" if batch is None else f"batch {batch}"
                    name = f"{hidden:>7} -> {output:<7} {loss_name:<12} {shape}"
                    case_rng = child_rng(rng, name)
                    network = init_network(spec, case_rng)
                    network = Network(
                        spec,
                        network.weights,
                        [case_rng.uniform(-0.5, 0.5, size=b.shape) for b in network.biases],
                    )
                    lead = () if batch is None else (batch,)
                    x = case_rng.normal(size=(*lead, spec.n_inputs))
                    y = case_rng.normal(size=(*lead, spec.n_outputs))
                    diff, ok = gradient_case(x, y, network, loss, delta)
                    checks.append(Check("gradients", name, diff, ok))
    return checks


def worked_example() -> dict[str, tuple[float, float]]:
    """The Brief's neuron: w = 2, b = 1, x = 3, y = 10, MSE. Returns {name: (ours, torch)}."""
    spec = NetworkSpec((1, 1), hidden_activation="linear", output_activation="linear")
    network = Network(spec, [np.array([[2.0]])], [np.array([1.0])])
    x, y = np.array([3.0]), np.array([10.0])
    trace = forward(network, x)
    grads = backward(network, trace, mse_grad(trace.output, y))
    model = torch_model(network)
    x_t = torch.tensor(x, requires_grad=True)
    out = model(x_t)
    value = F.mse_loss(out, torch.from_numpy(y))
    value.backward()
    layer = linear_layers(model)[0]
    return {
        "loss": (mse(trace.output, y), value.item()),
        "dL/dw": (float(grads.weights[0][0, 0]), layer.weight.grad.item()),
        "dL/db": (float(grads.biases[0][0]), layer.bias.grad.item()),
        "dL/dx": (float(grads.inputs[0]), x_t.grad.item()),
    }


# --- 2. Optimizer steps ---------------------------------------------------------------------


def torch_optimizer(name: str, params: list[torch.Tensor], lr: float, settings: dict):
    """The torch.optim counterpart of our optimizer ``name`` with the same settings."""
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr)
    if name == "momentum":  # dampening 0, no Nesterov: v = beta·v + g, theta -= lr·v
        return torch.optim.SGD(params, lr=lr, momentum=settings.get("beta", 0.9))
    if name == "rmsprop":  # PyTorch calls the decay rho "alpha"; epsilon after the square root
        return torch.optim.RMSprop(
            params, lr=lr, alpha=settings.get("rho", 0.9), eps=settings.get("eps", 1e-8)
        )
    if name == "adam":
        betas = (settings.get("beta1", 0.9), settings.get("beta2", 0.999))
        return torch.optim.Adam(params, lr=lr, betas=betas, eps=settings.get("eps", 1e-8))
    raise ValueError(f"no PyTorch counterpart for {name!r}")


def step_case(optimizer, name: str, lr: float, settings: dict, rng) -> tuple[float, bool]:
    """Feed the same gradient sequence to ``optimizer`` and to torch.optim; compare every step."""
    params = [rng.normal(size=shape) for shape in OPTIMIZER_SHAPES]
    tensors = [torch.tensor(p, requires_grad=True) for p in params]
    reference = torch_optimizer(name, tensors, lr, settings)
    max_diff, passed = 0.0, True
    for _ in range(OPTIMIZER_STEPS):
        # Entry sizes spread over 1e-6 ... 1e2, so epsilon's placement and RMSProp's / Adam's
        # per-parameter scaling are both exercised.
        grads = [
            rng.normal(size=shape) * 10.0 ** rng.uniform(-6.0, 2.0, size=shape)
            for shape in OPTIMIZER_SHAPES
        ]
        params = optimizer.step(params, grads)
        for tensor, g in zip(tensors, grads, strict=True):
            tensor.grad = torch.from_numpy(g.copy())
        reference.step()
        diff, ok = compare([(p, to_numpy(t)) for p, t in zip(params, tensors, strict=True)])
        max_diff, passed = max(max_diff, diff), passed and ok
    return max_diff, passed


def settings_label(settings: dict) -> str:
    return ", ".join(f"{k} {v:g}" for k, v in settings.items()) or "no settings"


def optimizer_checks() -> list[Check]:
    """Group 2: every optimizer case, 50 shared gradients each."""
    rng = make_rng(SEED)
    checks = []
    for name, lr, settings in OPTIMIZER_CASES:
        label = f"{name:<8} lr {lr:g}, {settings_label(settings)}"
        optimizer = make_optimizer(name, lr, settings)
        diff, ok = step_case(optimizer, name, lr, settings, child_rng(rng, label))
        checks.append(Check("optimizer steps", label, diff, ok))
    return checks


# --- 3. Training ----------------------------------------------------------------------------


def learner_for(task: str, optimizer: str) -> ToyLearner:
    """A fresh full-batch ToyLearner on ``task`` with ``optimizer`` at its TRAIN_RATES rate."""
    lr = TRAIN_RATES[optimizer]
    config = ToyConfig.for_task(task, optimizer=optimizer, learning_rate=lr, epochs=TRAIN_EPOCHS)
    return ToyLearner(config, make_rng(TRAIN_SEED))


def train_pair(task: str, optimizer: str, epochs: int) -> tuple[ToyLearner, list[np.ndarray], list]:
    """Train a ToyLearner and a PyTorch loop from the same weights and data for ``epochs``.

    Returns the trained learner, PyTorch's final parameters (W0, b0, W1, b1, ...) and the pairs
    to compare: the loss before every epoch, then every parameter array.
    """
    learner = learner_for(task, optimizer)
    model = torch_model(learner.network)
    x, y = torch.from_numpy(learner.x_train), torch.from_numpy(learner.y_train)
    reference = torch_optimizer(optimizer, list(model.parameters()), TRAIN_RATES[optimizer], {})
    ours_losses, torch_losses = [], []
    for _ in range(epochs):
        ours_losses.append(learner.train_unit().metrics["loss_before"])
        reference.zero_grad()
        value = F.mse_loss(model(x), y)
        value.backward()
        reference.step()
        torch_losses.append(value.item())
    torch_params = [to_numpy(p) for p in model.parameters()]
    pairs = [(np.array(ours_losses), np.array(torch_losses))]
    pairs += list(zip(params_of(learner.network), torch_params, strict=True))
    return learner, torch_params, pairs


def training_epochs(optimizer: str) -> int:
    return TRAIN_EPOCHS_RMSPROP if optimizer == "rmsprop" else TRAIN_EPOCHS


def training_checks() -> list[Check]:
    """Group 3: sine and xor, each with all four optimizers."""
    checks = []
    for task in TRAIN_TASKS:
        for optimizer in TRAIN_RATES:
            epochs = training_epochs(optimizer)
            diff, ok = compare(train_pair(task, optimizer, epochs)[2])
            label = f"{task:<5} {optimizer:<8} lr {TRAIN_RATES[optimizer]:g}, {epochs} epochs"
            checks.append(Check("training", label, diff, ok))
    return checks


class RMSPropRearranged(RMSProp):
    """The same maths as RMSProp in another rounding order: theta - (lr / (sqrt(s) + eps)) * g."""

    def step(self, params, grads):
        super().step(params, grads)  # only to update s
        return [
            p - (self.learning_rate / (np.sqrt(s) + self.eps)) * g
            for p, g, s in zip(params, grads, self.square_averages, strict=True)
        ]


def rounding_sensitivity(task: str) -> tuple[float, float]:
    """RMSProp over TRAIN_EPOCHS: the largest parameter gap to PyTorch, and to our own RMSProp
    with the same maths in another rounding order. Similar sizes mean the gap is rounding that
    RMSProp amplifies, not a difference in the maths."""
    learner, torch_params, _ = train_pair(task, "rmsprop", TRAIN_EPOCHS)
    twin = learner_for(task, "rmsprop")
    twin.optimizer = RMSPropRearranged(TRAIN_RATES["rmsprop"])
    for _ in range(TRAIN_EPOCHS):
        twin.train_unit()
    ours = params_of(learner.network)
    to_torch = compare(list(zip(ours, torch_params, strict=True)))[0]
    to_twin = compare(list(zip(ours, params_of(twin.network), strict=True)))[0]
    return to_torch, to_twin


# --- 4. Minibatch training (L4.5) -----------------------------------------------------------

MINIBATCH = {"sine": 16, "xor": 1}  # sine: 128 / 16 = 8 steps an epoch; xor: 4 steps
MINIBATCH_STEPS = 200  # about as many steps as the full-batch training checks
MINIBATCH_STEPS_RMSPROP = 20  # RMSProp amplifies rounding (TRAIN_EPOCHS_RMSPROP)


class RecordingLoader:
    """Our loader, unchanged, but keeping a copy of every batch it deals, in order."""

    def __init__(self, loader) -> None:
        self.loader = loader
        self.shuffle = loader.shuffle
        self.batches: list[list[tuple[np.ndarray, np.ndarray]]] = []

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        epoch = []
        self.batches.append(epoch)
        for xb, yb in self.loader:
            epoch.append((xb.copy(), yb.copy()))
            yield xb, yb


def minibatch_epochs(task: str, optimizer: str) -> int:
    steps = MINIBATCH_STEPS_RMSPROP if optimizer == "rmsprop" else MINIBATCH_STEPS
    per_epoch = -(-{"sine": 128, "xor": 4}[task] // MINIBATCH[task])
    return max(1, steps // per_epoch)


def minibatch_pair(task: str, optimizer: str, reverse: bool = False) -> list:
    """Train a minibatch ToyLearner, then a PyTorch loop from the same weights on the very
    batches our loader dealt (``reverse``: each epoch's batches backwards, a control). Returns the
    pairs to compare: the full training loss before every epoch, then every parameter array."""
    epochs = minibatch_epochs(task, optimizer)
    lr = TRAIN_RATES[optimizer]
    config = ToyConfig.for_task(
        task,
        optimizer=optimizer,
        learning_rate=lr,
        epochs=epochs,
        batch_size=MINIBATCH[task],
        optimizer_settings={},
    )
    learner = ToyLearner(config, make_rng(TRAIN_SEED))
    model = torch_model(learner.network)
    recorder = RecordingLoader(learner.loader)
    learner.loader = recorder
    ours_losses = [learner.train_unit().metrics["loss_before"] for _ in range(epochs)]
    reference = torch_optimizer(optimizer, list(model.parameters()), lr, {})
    x_all, y_all = torch.from_numpy(learner.x_train), torch.from_numpy(learner.y_train)
    torch_losses = []
    for epoch in recorder.batches:
        with torch.no_grad():
            torch_losses.append(F.mse_loss(model(x_all), y_all).item())
        for xb, yb in reversed(epoch) if reverse else epoch:
            reference.zero_grad()
            F.mse_loss(model(torch.from_numpy(xb)), torch.from_numpy(yb)).backward()
            reference.step()
    pairs = [(np.array(ours_losses), np.array(torch_losses))]
    pairs += list(
        zip(params_of(learner.network), [to_numpy(p) for p in model.parameters()], strict=True)
    )
    return pairs


def minibatch_checks() -> list[Check]:
    """Group 4: sine (B = 16) and xor (B = 1), each with all four optimizers."""
    checks = []
    for task in TRAIN_TASKS:
        for optimizer in TRAIN_RATES:
            diff, ok = compare(minibatch_pair(task, optimizer))
            epochs = minibatch_epochs(task, optimizer)
            lr, batch = TRAIN_RATES[optimizer], MINIBATCH[task]
            label = f"{task:<5} {optimizer:<8} lr {lr:g}, B {batch}, {epochs} epochs"
            checks.append(Check("minibatch training", label, diff, ok))
    return checks


# --- 5. Explanations (L4.5) -----------------------------------------------------------------

EXPLAIN_LAYERS = (7, 6, 5, 2)  # a driving-shaped network: 7 sensors in, steer and throttle out
EXPLAIN_CASES = 6  # random networks per activation pair


def random_network(spec: NetworkSpec, rng) -> Network:
    """Xavier weights and random biases (so no sum sits exactly at a ReLU corner)."""
    network = init_network(spec, rng)
    return Network(
        spec, network.weights, [rng.uniform(-0.5, 0.5, size=b.shape) for b in network.biases]
    )


def layered_explanation_case(
    network: Network, x: np.ndarray, x_tried: np.ndarray
) -> tuple[float, bool]:
    """Our sensitivity (outputs and first hidden layer), receipts and straight-line prediction
    against PyTorch's Jacobian, weighted sums and Jacobian-vector product."""
    model = torch_model(network)
    x_t = torch.from_numpy(x)
    pairs = []
    # Sensitivity of the outputs and of the first hidden layer: d a / d x.
    jac_out = torch.autograd.functional.jacobian(model, x_t)
    jac_hidden = torch.autograd.functional.jacobian(model[:2], x_t)
    pairs += [
        (sensitivity(network, x), to_numpy(jac_out)),
        (sensitivity(network, x, layer=1), to_numpy(jac_hidden)),
    ]
    # Receipts: every row of contributions plus the bias is the layer's weighted sum z.
    trace = forward(network, x)
    a = x_t
    for layer, linear in enumerate(linear_layers(model)):
        z_torch = linear(a)
        ours = layer_contributions(network, trace, layer).sum(axis=1) + network.biases[layer]
        pairs.append((ours, to_numpy(z_torch)))
        a = model[2 * layer + 1](z_torch)
    # The what-if breakdown's straight-line prediction for a tried observation x'.
    ours_prediction = trace.output + sensitivity(network, x) @ (x_tried - x)
    value, jvp = torch.autograd.functional.jvp(model, x_t, torch.from_numpy(x_tried - x))
    pairs.append((ours_prediction, to_numpy(value + jvp)))
    return compare(pairs)


DAG_HIDDEN = 5
DAG_WIRE_CHANCE = 0.6


def random_dag(rng) -> DagNetwork:
    """A 7 -> 2 DAG with hidden nodes 9..13 (evaluated first, in id order) and the outputs 7, 8;
    every allowed wire (input -> hidden or output, earlier hidden -> later hidden, hidden ->
    output) present with chance 0.6, so there are skip wires and paths of several lengths."""
    n_in, n_out = 7, 2
    hidden = list(range(n_in + n_out, n_in + n_out + DAG_HIDDEN))
    nodes = hidden + list(range(n_in, n_in + n_out))
    sources, targets = [], []
    for k, t in enumerate(nodes):
        for s in list(range(n_in)) + nodes[:k]:
            if s in hidden or s < n_in:
                if rng.uniform() < DAG_WIRE_CHANCE:
                    sources.append(s)
                    targets.append(t)
    return DagNetwork(
        n_in,
        n_out,
        nodes,
        rng.uniform(-0.5, 0.5, size=len(nodes)),
        [ACTIVATIONS[int(i)] for i in rng.integers(0, len(ACTIVATIONS), size=len(nodes))],
        sources,
        targets,
        rng.normal(0.0, 1.0, size=len(sources)),
    )


def torch_dag_outputs(network: DagNetwork, x: torch.Tensor) -> torch.Tensor:
    """The same DAG computed in PyTorch, node by node in evaluation order."""
    values: dict[int, torch.Tensor] = {i: x[i] for i in range(network.n_inputs)}
    incoming: dict[int, list[int]] = {}
    for e, t in enumerate(network.targets):
        incoming.setdefault(t, []).append(e)
    for k, node in enumerate(network.nodes):
        z = torch.tensor(float(network.biases[k]), dtype=torch.float64)
        for e in incoming.get(node, []):
            z = z + float(network.weights[e]) * values[network.sources[e]]
        values[node] = TORCH_ACTIVATIONS[network.activations[k]]()(z)
    return torch.stack([values[o] for o in network.output_ids])


def dag_explanation_case(network: DagNetwork, x: np.ndarray) -> tuple[float, bool]:
    """Our DAG sensitivity and outputs against PyTorch's Jacobian through the same DAG."""
    x_t = torch.from_numpy(x)
    jac = torch.autograd.functional.jacobian(lambda v: torch_dag_outputs(network, v), x_t)
    with torch.no_grad():
        out = torch_dag_outputs(network, x_t)
    return compare(
        [
            (dag_sensitivity(network, x), to_numpy(jac)),
            (dag_forward(network, x).output, to_numpy(out)),
        ]
    )


def explanation_checks() -> list[Check]:
    """Group 5: every hidden x output activation pair, EXPLAIN_CASES random networks and
    observations each (layered); 20 random DAGs."""
    rng = make_rng(SEED)
    checks = []
    for hidden in ACTIVATIONS:
        for output in ACTIVATIONS:
            spec = NetworkSpec(EXPLAIN_LAYERS, hidden_activation=hidden, output_activation=output)
            label = f"layered {hidden:>7} -> {output:<7} x {EXPLAIN_CASES}"
            case_rng = child_rng(rng, label)
            worst, all_ok = 0.0, True
            for _ in range(EXPLAIN_CASES):
                network = random_network(spec, case_rng)
                x = case_rng.uniform(-1.0, 1.0, size=spec.n_inputs)
                diff, ok = layered_explanation_case(
                    network, x, x + case_rng.normal(0, 0.3, size=x.shape)
                )
                worst, all_ok = max(worst, diff), all_ok and ok
            checks.append(Check("explanations", label, worst, all_ok))
    dag_rng = child_rng(rng, "dag")
    worst, all_ok, wires = 0.0, True, 0
    for _ in range(20):
        network = random_dag(dag_rng)
        wires += len(network.sources)
        diff, ok = dag_explanation_case(network, dag_rng.uniform(-1.0, 1.0, size=7))
        worst, all_ok = max(worst, diff), all_ok and ok
    checks.append(
        Check("explanations", f"DAG sensitivity, 20 random DAGs ({wires} wires)", worst, all_ok)
    )
    return checks


# --- 6. Learning-rate decay and weight decay (L4.2) -----------------------------------------

DECAY_HALF_LIFE = 10.0  # steps: over OPTIMIZER_STEPS = 50 the rate falls to 1/32
DECAY_CASES = (
    # (optimizer, lr, its settings, lr_half_life, weight_decay)
    ("sgd", 0.1, {}, None, 0.05),
    ("adam", 0.01, {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}, None, 0.1),
    ("sgd", 0.1, {}, DECAY_HALF_LIFE, 0.0),
    ("momentum", 0.05, {"beta": 0.9}, DECAY_HALF_LIFE, 0.0),
    ("rmsprop", 0.01, {"rho": 0.9, "eps": 1e-8}, DECAY_HALF_LIFE, 0.0),
    ("adam", 0.01, {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}, DECAY_HALF_LIFE, 0.0),
    ("sgd", 0.1, {}, DECAY_HALF_LIFE, 0.05),
    ("adam", 0.01, {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}, DECAY_HALF_LIFE, 0.1),
)
# Not compared: Momentum's and RMSProp's weight decay. PyTorch's weight_decay for them adds λθ to
# the gradient (coupled), which their momentum and scaling then change; ours is decoupled. Only
# for plain SGD are the two the same, and AdamW is PyTorch's decoupled Adam.


def torch_decayed(
    name: str, params: list[torch.Tensor], lr: float, settings: dict, half_life, weight_decay
):
    """PyTorch's counterpart: weight decay through SGD's weight_decay or AdamW, the half-life
    through ExponentialLR with gamma = 2^(-1/h), stepped after every optimizer step."""
    if weight_decay > 0 and name == "sgd":
        optimizer = torch.optim.SGD(params, lr=lr, weight_decay=weight_decay)
    elif weight_decay > 0 and name == "adam":
        betas = (settings["beta1"], settings["beta2"])
        optimizer = torch.optim.AdamW(
            params, lr=lr, betas=betas, eps=settings["eps"], weight_decay=weight_decay
        )
    elif weight_decay > 0:
        raise ValueError(f"PyTorch's {name} weight decay is coupled; no decoupled counterpart")
    else:
        optimizer = torch_optimizer(name, params, lr, settings)
    scheduler = None
    if half_life is not None:
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=2.0 ** (-1.0 / half_life)
        )
    return optimizer, scheduler


def decay_step_case(
    optimizer, name, lr, settings, half_life, weight_decay, rng
) -> tuple[float, bool]:
    """``step_case`` with PyTorch's decayed counterpart: the same 50 gradients, every step."""
    params = [rng.normal(size=shape) for shape in OPTIMIZER_SHAPES]
    tensors = [torch.tensor(p, requires_grad=True) for p in params]
    reference, scheduler = torch_decayed(name, tensors, lr, settings, half_life, weight_decay)
    max_diff, passed = 0.0, True
    for _ in range(OPTIMIZER_STEPS):
        grads = [
            rng.normal(size=shape) * 10.0 ** rng.uniform(-6.0, 2.0, size=shape)
            for shape in OPTIMIZER_SHAPES
        ]
        params = optimizer.step(params, grads)
        for tensor, g in zip(tensors, grads, strict=True):
            tensor.grad = torch.from_numpy(g.copy())
        reference.step()
        if scheduler is not None:
            scheduler.step()
        diff, ok = compare([(p, to_numpy(t)) for p, t in zip(params, tensors, strict=True)])
        max_diff, passed = max(max_diff, diff), passed and ok
    return max_diff, passed


def decay_checks() -> list[Check]:
    """Group 6: every DECAY_CASES entry, 50 shared gradients each."""
    rng = make_rng(SEED)
    checks = []
    for name, lr, settings, half_life, weight_decay in DECAY_CASES:
        h = "none" if half_life is None else f"{half_life:g}"
        label = f"{name:<8} lr {lr:g}, half-life {h}, weight decay {weight_decay:g}"
        optimizer = make_optimizer(
            name, lr, {**settings, "lr_half_life": half_life, "weight_decay": weight_decay}
        )
        diff, ok = decay_step_case(
            optimizer, name, lr, settings, half_life, weight_decay, child_rng(rng, label)
        )
        checks.append(Check("decay", label, diff, ok))
    return checks


# --- 7. The RL policy's log-probability and its gradient (L10.6) ---------------------------

POLICY_CASES = 4  # random networks per (shape, squash)
POLICY_BATCH = 12
POLICY_SHAPES = ((7, 16, 16, 2), (1, 4, 1))  # the driving network and the corridor's


def torch_log_probs(
    policy: GaussianPolicy, obs: np.ndarray, draws: np.ndarray
) -> tuple[torch.Tensor, torch.nn.Sequential, torch.Tensor]:
    """log pi per row by torch.distributions, with autograd on every weight and on log sigma."""
    model = torch_model(policy.network)
    body = torch.nn.Sequential(*list(model)[:-1])  # everything but the output tanh: z
    log_std = torch.tensor(policy.log_std, requires_grad=True)
    z = body(torch.from_numpy(obs))
    u = torch.from_numpy(draws)
    if policy.squash:
        tanh = torch.distributions.transforms.TanhTransform(cache_size=1)
        dist = torch.distributions.TransformedDistribution(
            torch.distributions.Normal(z, log_std.exp()), [tanh]
        )
        log_probs = dist.log_prob(tanh(u)).sum(-1)  # the cached inverse: atanh is u exactly
    else:
        log_probs = torch.distributions.Normal(torch.tanh(z), log_std.exp()).log_prob(u).sum(-1)
    return log_probs, model, log_std


def policy_case(policy: GaussianPolicy, obs: np.ndarray, rng) -> tuple[float, bool]:
    """Ours against PyTorch: log pi of drawn actions and the w-weighted gradient."""
    draws = policy.sample(obs, rng).draws
    weights = rng.normal(size=len(obs))
    ours = policy.log_prob(obs, draws)
    grads = policy.log_prob_gradient(obs, draws, weights)
    log_probs, model, log_std = torch_log_probs(policy, obs, draws)
    (torch.from_numpy(weights) * log_probs).sum().backward()
    pairs = [(ours, to_numpy(log_probs))]
    for gw, gb, layer in zip(
        grads.network.weights, grads.network.biases, linear_layers(model), strict=True
    ):
        pairs += [(gw, to_numpy(layer.weight.grad)), (gb, to_numpy(layer.bias.grad))]
    pairs.append((grads.log_std, to_numpy(log_std.grad)))
    return compare(pairs)


def policy_checks() -> list[Check]:
    """Group 7: plain and squashed, each shape, POLICY_CASES random networks and sigmas."""
    rng = make_rng(SEED)
    checks = []
    for squash in (False, True):
        for sizes in POLICY_SHAPES:
            for k in range(POLICY_CASES):
                label = f"{'squashed' if squash else 'plain':<8} {list(sizes)} case {k}"
                r = child_rng(rng, label)
                spec = NetworkSpec(layer_sizes=sizes)
                log_std = r.uniform(-2.0, 0.5, size=spec.n_outputs)
                policy = GaussianPolicy(init_network(spec, r), log_std, squash=squash)
                obs = r.uniform(-1.5, 1.5, size=(POLICY_BATCH, spec.n_inputs))
                diff, ok = policy_case(policy, obs, r)
                checks.append(Check("policy", label, diff, ok))
    return checks


# --- 8. Negative controls -------------------------------------------------------------------


class AdamWithoutBiasCorrection(Adam):
    """Wrong on purpose: uses m and v as they are, without dividing by 1 - beta1^t, 1 - beta2^t."""

    def step(self, params, grads):
        super().step(params, grads)  # only to update m, v and t
        return [
            p - self.learning_rate * m / (np.sqrt(v) + self.eps)
            for p, m, v in zip(params, self.first_moments, self.second_moments, strict=True)
        ]


class RMSPropEpsInside(RMSProp):
    """Wrong on purpose: divides by sqrt(s + eps) instead of sqrt(s) + eps."""

    def step(self, params, grads):
        super().step(params, grads)  # only to update s
        return [
            p - self.learning_rate * g / np.sqrt(s + self.eps)
            for p, g, s in zip(params, grads, self.square_averages, strict=True)
        ]


class AdamDecayOnNewWeights(DecayedOptimizer):
    """Wrong on purpose: the weight decay shrinks the weights *after* Adam's step, θ' − ηλθ',
    instead of using the weights before it, θ' − ηλθ."""

    def step(self, params, grads):
        lam, self.weight_decay = self.weight_decay, 0.0
        new = super().step(params, grads)
        self.weight_decay = lam
        rate = self.inner.learning_rate
        return [n - rate * lam * n for n in new]


def control_checks() -> list[Check]:
    """Group 7: the wrong variants against the correct PyTorch counterparts (must not pass)."""
    rng = make_rng(SEED)
    adam = {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}
    rmsprop = {"rho": 0.9, "eps": 1e-8}
    cases = (
        ("Adam without bias correction", AdamWithoutBiasCorrection(0.01, **adam), "adam", adam),
        ("RMSProp with eps inside the sqrt", RMSPropEpsInside(0.01, **rmsprop), "rmsprop", rmsprop),
    )
    checks = []
    for label, optimizer, name, settings in cases:
        diff, ok = step_case(optimizer, name, 0.01, settings, child_rng(rng, label))
        checks.append(Check("controls", label, diff, ok))
    # L4.5: the minibatch check must see the batch order ...
    diff, ok = compare(minibatch_pair("sine", "sgd", reverse=True))
    checks.append(Check("controls", "minibatches fed to PyTorch backwards", diff, ok))
    # ... and the decay check must see which weights are decayed.
    label = "Adam's weight decay on the new weights"
    wrong = AdamDecayOnNewWeights(Adam(0.01, **adam), None, 0.1)
    diff, ok = decay_step_case(wrong, "adam", 0.01, adam, None, 0.1, child_rng(rng, label))
    checks.append(Check("controls", label, diff, ok))
    # L10.6: the policy check must see the squash's change-of-variables correction.
    label = "squashed log pi without its tanh correction"
    r = child_rng(rng, label)
    policy = GaussianPolicy(init_network(NetworkSpec(), r), [-0.5, -1.0], squash=True)
    obs = r.uniform(-1.0, 1.0, size=(POLICY_BATCH, 7))
    draws = policy.sample(obs, r).draws
    wrong = policy.log_prob(obs, draws) + log_one_minus_tanh_squared(draws).sum(axis=1)
    diff, ok = compare([(wrong, to_numpy(torch_log_probs(policy, obs, draws)[0]))])
    checks.append(Check("controls", label, diff, ok))
    return checks


# --- Running --------------------------------------------------------------------------------


def run_all() -> list[Check]:
    torch.manual_seed(0)  # nn.Linear draws starting weights; ours overwrite them, but stay tidy
    return (
        gradient_checks()
        + optimizer_checks()
        + training_checks()
        + minibatch_checks()
        + explanation_checks()
        + decay_checks()
        + policy_checks()
        + control_checks()
    )


def verdict(check: Check) -> str:
    if check.group == "controls":
        return "FAIL (expected)" if not check.passed else "PASSED - control broken!"
    return "PASS" if check.passed else "FAIL"


def all_good(checks: list[Check]) -> bool:
    """Every real check passed and every control failed."""
    return all(c.passed != (c.group == "controls") for c in checks)


def main() -> int:
    print(f"PyTorch {torch.__version__}, NumPy {np.__version__}; float64; pass rule ", end="")
    print(f"|ours - torch| <= {ATOL:g} + {RTOL:g} * |torch|\n")
    print("Worked example (w = 2, b = 1, x = 3, y = 10, MSE):    ours        torch")
    for name, (ours, theirs) in worked_example().items():
        print(f"  {name:<6} {ours:>40.6g} {theirs:>12.6g}")

    checks = run_all()
    group = None
    for check in checks:
        if check.group != group:
            group = check.group
            print(f"\n{group}")
        print(f"  {check.case:<52} max |diff| {check.max_diff:9.2e}  {verdict(check)}")

    print(f"\nrounding sensitivity (information, not a check): RMSProp, {TRAIN_EPOCHS} epochs")
    for task in TRAIN_TASKS:
        to_torch, to_twin = rounding_sensitivity(task)
        print(
            f"  {task:<5} largest parameter gap: ours vs PyTorch {to_torch:.2e}, "
            f"ours vs ours in another rounding order {to_twin:.2e}"
        )

    print("\nSummary")
    for name in dict.fromkeys(c.group for c in checks):
        members = [c for c in checks if c.group == name]
        good = sum(c.passed != (name == "controls") for c in members)
        largest = max(c.max_diff for c in members)
        print(f"  {name:<18} {good}/{len(members)} as expected, largest |diff| {largest:.2e}")
    ok = all_good(checks)
    print("\nAll checks agree with PyTorch." if ok else "\nMISMATCH: see the lines above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
