"""The Gaussian policy: a network's output as the mean of a bell curve of actions (task 10.3).

A *stochastic policy* pi(a | s) gives, for a state s, a probability distribution over actions,
and the car draws its action from it; that is how a reinforcement learner tries actions it would
not otherwise take (exploration). Here the distribution is a Gaussian (normal) bell curve per
action, independent across actions (ARCHITECTURE §6.10, "Stochastic"). Symbols, for one state s
and A actions (2 for driving: steer, throttle):

* ``mu_i(s)``: the network's output i, the **mean action**, in [-1, 1] (tanh output layer);
* ``l_i = log sigma_i``: the learnable **log standard deviation** of action i, the same for every
  state; ``sigma_i = exp(l_i)`` is then positive whatever value l_i takes;
* ``eps_i``: a draw from the standard bell curve N(0, 1), from a seeded generator;
* ``a_i = mu_i + sigma_i * eps_i``: the drawn action. The world clips it to [-1, 1] (§6.5); the
  log-probability below is of the unclipped number the policy drew.

Log-probability (the log of the bell-curve density, summed over the independent actions)::

    log pi(a | s) = sum_i [ -(a_i - mu_i)**2 / (2 sigma_i**2) - l_i - 0.5 ln(2 pi) ]

Its gradient (the **score function**), per action:

* d log pi / d mu_i = (a_i - mu_i) / sigma_i**2: move the mean towards the drawn action;
* d log pi / d l_i = (a_i - mu_i)**2 / sigma_i**2 - 1: widen when the action landed more than one
  sigma away, narrow when closer;
* for the weights, d log pi / d mu is backpropagated through the network (``core/nn/backward.py``)
  in the place a loss gradient usually goes; the tanh output layer multiplies it by 1 - mu**2.

For a batch of N states with weights w_n (later the return or the advantage),
:meth:`GaussianPolicy.log_prob_gradient` gives the gradient of sum_n w_n log pi(a_n | s_n).

**Entropy** H = sum_i [0.5 ln(2 pi e) + l_i]: how spread out the distribution is; dH/dl_i = 1.

Worked example: mu = (0.2, 0.5), sigma = (0.5, 1), drawn a = (1.2, 0.5). Steer: -1 / 0.5 +
0.693147 - 0.918939 = -2.225791; throttle: -0.918939; log pi = -3.144730. d/dmu = (4, 0),
d/dl = (3, -1); entropy 2.144730.

**Squashed** (``squash=True``, limitation L10.6, ADR-135). The noise goes in *before* the network's
final tanh, so no action ever leaves (-1, 1) and the world never clips. With z_i the output
layer's weighted sum (so mu_i = tanh z_i, still the network's output and the exam's driver):

* ``u_i = z_i + sigma_i * eps_i``: the **draw**, which the learner keeps;
* ``a_i = tanh(u_i)``: the action the world drives;
* log pi(a | s) = sum_i [ log N(u_i; z_i, sigma_i) - ln(1 - tanh(u_i)**2) ]: the bell curve of u,
  corrected for how much tanh squeezes it there (change of variables, da/du = 1 - a**2). The
  correction is computed as 2 (ln 2 - u - softplus(-2u)), finite even where tanh(u) rounds to 1;
* the gradient is the plain one with (u, z) in place of (a, mu): d/dz_i = (u_i - z_i) / sigma_i**2,
  d/dl_i = (u_i - z_i)**2 / sigma_i**2 - 1. The correction depends on u alone (no gradient), and
  d/dz goes into the output layer *without* the tanh's slope (``backward(..., grad_is_sum=True)``);
* the entropy reported is the bell curve's of u (the same formula, D4b of the L10.6 Brief).

The learner's "actions" are then the draws u (``PolicySample.draws``, the rollout's ``actions``
column); ``PolicySample.actions`` is what the world gets. Without ``squash`` both are a.
Worked example (one action): z = 1, sigma = 0.5, eps = 0.8: u = 1.4, a = tanh 1.4 = 0.885352;
log N = -0.545791, correction +1.531771, log pi = 0.985980; d/dz = 1.6, d/dl = -0.36.

Randomness comes only from a generator passed in (``core/rng.py``). This module imports ``core``
only, so it serves the track and the toy task of 10.4 alike.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.nn.backward import NetworkGradients, backward
from neurodrive.core.nn.forward import ForwardTrace, forward
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import Rng

Array = NDArray[np.float64]

DEFAULT_STD = 0.5  # a starting width only; the RL configs (10.5) set their own
DEFAULT_LOG_STD = math.log(DEFAULT_STD)  # -0.693147
HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)  # 0.918939: the density's constant, log form
HALF_LOG_TWO_PI_E = 0.5 * math.log(2.0 * math.pi * math.e)  # 1.418939: entropy per action at l=0
LOG_TWO = math.log(2.0)


def log_one_minus_tanh_squared(u: ArrayLike) -> Array:
    """ln(1 - tanh(u)**2) = 2 (ln 2 - u - softplus(-2u)), finite for every finite u (L10.6).

    Example: u = 1.4 gives 2 (0.693147 - 1.4 - 0.059033) = -1.531771 = ln(1 - 0.885352**2)."""
    x = np.asarray(u, dtype=np.float64)
    return 2.0 * (LOG_TWO - x - np.logaddexp(0.0, -2.0 * x))


@dataclass(frozen=True)
class PolicySample:
    """What one call of :meth:`GaussianPolicy.sample` drew, for N states and A actions.

    ``actions`` (N, A): what the world gets, the drawn a = mu + sigma * eps, unclipped (or
    tanh(u) when squashed). ``means`` (N, A): mu. ``log_probs`` (N,): log pi per state.
    ``trace``: the network's forward trace for the observations, so
    :meth:`GaussianPolicy.log_prob_gradient` needs no second forward pass. ``draws`` (N, A): the
    numbers log pi belongs to, which a learner keeps: ``actions`` itself, or u when squashed.
    """

    actions: Array
    means: Array
    log_probs: Array
    trace: ForwardTrace
    draws: Array | None = None

    def __post_init__(self) -> None:
        if self.draws is None:
            object.__setattr__(self, "draws", self.actions)


@dataclass(frozen=True)
class PolicyGradients:
    """The gradient of sum_n w_n log pi(a_n | s_n) with respect to every parameter.

    ``network``: the weight and bias gradients (summed over the batch), as backpropagation gives
    them. ``log_std`` (A,): the gradient with respect to l = log sigma.
    """

    network: NetworkGradients
    log_std: Array

    def as_list(self) -> list[Array]:
        """[dW_0, db_0, dW_1, db_1, ..., dl]: the order of :meth:`GaussianPolicy.parameters`."""
        out: list[Array] = []
        for gw, gb in zip(self.network.weights, self.network.biases, strict=True):
            out += [gw, gb]
        return out + [self.log_std]

    def flatten(self) -> Array:
        """One vector: the network's gradient in genome order, then dl."""
        return np.concatenate([self.network.flatten(), self.log_std])


class GaussianPolicy:
    """A network gives the mean action, a learnable vector l gives log sigma per action.

    ``network``: any layered network (n_inputs observations -> A outputs). ``log_std``: l, one
    number for every action or one per action (default ln 0.5). ``rng`` and ``deterministic``
    serve only :meth:`act`, the policy protocol of §6.10: in deterministic mode (exams) it returns
    the mean, otherwise it draws from ``rng``. ``squash``: the noise goes in before the output
    tanh (L10.6, ADR-135); it needs a tanh output layer. The network is used as given, not copied.
    """

    def __init__(
        self,
        network: Network,
        log_std: ArrayLike = DEFAULT_LOG_STD,
        rng: Rng | None = None,
        deterministic: bool = False,
        squash: bool = False,
    ) -> None:
        if not isinstance(squash, bool):
            raise ValueError("squash must be true or false")
        if squash and network.spec.output_activation != "tanh":
            raise ValueError(
                "a squashed policy needs a tanh output layer, got "
                f"{network.spec.output_activation!r}"
            )
        self.network = network
        self.squash = squash
        n_actions = network.spec.n_outputs
        ell = np.array(log_std, dtype=np.float64)
        if ell.ndim == 0:
            ell = np.full(n_actions, float(ell))
        if ell.shape != (n_actions,):
            raise ValueError(
                f"log_std needs one number or {n_actions} (one per action), got shape {ell.shape}"
            )
        if not np.all(np.isfinite(ell)):
            raise ValueError("log_std must be finite")
        self.log_std: Array = ell
        self.rng = rng
        self.deterministic = deterministic
        self.last_sample: PolicySample | None = None

    # ----- parameters -------------------------------------------------------------------------

    @property
    def spec(self) -> NetworkSpec:
        """The network's spec."""
        return self.network.spec

    @property
    def n_actions(self) -> int:
        """A, the number of actions (the network's outputs)."""
        return self.network.spec.n_outputs

    @property
    def std(self) -> Array:
        """sigma = exp(l), one per action."""
        return np.exp(self.log_std)

    @property
    def n_parameters(self) -> int:
        """Every learnable number: the network's weights and biases plus the A log-sigmas."""
        return self.network.n_parameters + self.n_actions

    def parameters(self) -> list[Array]:
        """[W_0, b_0, W_1, b_1, ..., l] (the arrays themselves), the order ``core/optim`` takes."""
        out: list[Array] = []
        for w, b in zip(self.network.weights, self.network.biases, strict=True):
            out += [w, b]
        return out + [self.log_std]

    def with_parameters(self, params: list[ArrayLike]) -> "GaussianPolicy":
        """A new policy with this one's spec, generator and mode, and the parameters ``params``."""
        n = self.spec.n_layers
        if len(params) != 2 * n + 1:
            raise ValueError(f"expected {2 * n + 1} parameter arrays, got {len(params)}")
        network = Network(self.spec, list(params[0 : 2 * n : 2]), list(params[1 : 2 * n : 2]))
        return GaussianPolicy(network, params[-1], self.rng, self.deterministic, self.squash)

    def flatten(self) -> Array:
        """All parameters as one vector: the network's genome, then l."""
        return np.concatenate([self.network.flatten(), self.log_std])

    @classmethod
    def unflatten(
        cls, spec: NetworkSpec, vector: ArrayLike, squash: bool = False
    ) -> "GaussianPolicy":
        """The inverse of :meth:`flatten` (no generator, stochastic mode)."""
        v = np.asarray(vector, dtype=np.float64)
        k = Network.zeros(spec).n_parameters
        if v.shape != (k + spec.n_outputs,):
            raise ValueError(f"expected a vector of {k + spec.n_outputs} numbers, got {v.shape}")
        return cls(Network.unflatten(spec, v[:k]), v[k:], squash=squash)

    # ----- the distribution -------------------------------------------------------------------

    def _observations(self, observations: ArrayLike) -> Array:
        obs = np.asarray(observations, dtype=np.float64)
        n_in = self.spec.n_inputs
        if obs.ndim != 2 or obs.shape[1] != n_in:
            raise ValueError(f"observations must have shape (N, {n_in}), got {obs.shape}")
        return obs

    def _actions(self, actions: ArrayLike, n: int) -> Array:
        a = np.asarray(actions, dtype=np.float64)
        if a.shape != (n, self.n_actions):
            raise ValueError(f"actions must have shape ({n}, {self.n_actions}), got {a.shape}")
        return a

    def mean(self, observations: ArrayLike) -> tuple[Array, ForwardTrace]:
        """mu(s) for every row of ``observations`` (N, n_inputs), and the forward trace."""
        trace = forward(self.network, self._observations(observations))
        return trace.output, trace

    def _centre(self, trace: ForwardTrace) -> Array:
        """The bell curve's centre: mu, or the output layer's weighted sum z when squashed."""
        return trace.weighted_sums[-1] if self.squash else trace.output

    def _log_prob_of(self, draws: Array, centre: Array) -> Array:
        k = (draws - centre) / self.std  # how many sigmas each draw landed from the centre
        per_action = -0.5 * k**2 - self.log_std - HALF_LOG_TWO_PI
        if self.squash:
            per_action = per_action - log_one_minus_tanh_squared(draws)
        return per_action.sum(axis=1)

    def log_prob(self, observations: ArrayLike, actions: ArrayLike) -> Array:
        """log pi(a_n | s_n) for every row, shape (N,). Squashed: ``actions`` are the draws u."""
        means, trace = self.mean(observations)
        return self._log_prob_of(self._actions(actions, len(means)), self._centre(trace))

    def sample(self, observations: ArrayLike, rng: Rng) -> PolicySample:
        """Draw a = mu + sigma * eps for every row, with eps from ``rng`` (one call, (N, A));
        squashed: u = z + sigma * eps and a = tanh(u)."""
        means, trace = self.mean(observations)
        eps = rng.standard_normal(means.shape)
        if self.squash:
            centre = self._centre(trace)
            draws = centre + self.std * eps
            log_probs = self._log_prob_of(draws, centre)
            return PolicySample(np.tanh(draws), means, log_probs, trace, draws)
        actions = means + self.std * eps
        return PolicySample(actions, means, self._log_prob_of(actions, means), trace)

    def entropy(self) -> float:
        """H = sum_i [0.5 ln(2 pi e) + l_i]; the same for every state, so one number."""
        return float(np.sum(HALF_LOG_TWO_PI_E + self.log_std))

    def log_prob_gradient(
        self,
        observations: ArrayLike,
        actions: ArrayLike,
        weights: ArrayLike | None = None,
        trace: ForwardTrace | None = None,
    ) -> PolicyGradients:
        """The gradient of sum_n w_n log pi(a_n | s_n) with respect to every parameter.

        ``weights`` (N,): w_n, default 1 for every row. ``trace``: the forward trace of these
        observations for the *current* parameters (for example ``PolicySample.trace``), or None
        to compute it. Steps: g_mu = w (a - mu) / sigma**2 and g_l = w ((a - mu)**2 / sigma**2 - 1)
        per row and action; backpropagate g_mu through the network; sum g_l over the rows.
        Squashed: ``actions`` are the draws u, the same steps with z in place of mu, and g_z enters
        the output layer's weighted sums directly (``grad_is_sum``).
        """
        obs = self._observations(observations)
        if trace is None:
            trace = forward(self.network, obs)
        means = trace.output
        if means.shape != (len(obs), self.n_actions):
            raise ValueError("trace does not belong to these observations")
        a = self._actions(actions, len(obs))
        w = np.ones(len(obs)) if weights is None else np.asarray(weights, dtype=np.float64)
        if w.shape != (len(obs),):
            raise ValueError(f"weights must have shape ({len(obs)},), got {w.shape}")
        var = self.std**2
        diff = a - self._centre(trace)
        grad_centre = w[:, None] * diff / var
        grad_log_std = (w[:, None] * (diff**2 / var - 1.0)).sum(axis=0)
        network = backward(self.network, trace, grad_centre, grad_is_sum=self.squash)
        return PolicyGradients(network, grad_log_std)

    # ----- the policy protocol (§6.10) --------------------------------------------------------

    def act(self, observations: ArrayLike) -> Array:
        """Actions for every row: the mean in deterministic mode, else a draw from ``self.rng``.

        Not clipped: the world clips (§6.5), and a learner needs the drawn number (squashed: a =
        tanh(u), already inside [-1, 1]). Every call keeps its :class:`PolicySample` in
        ``last_sample`` (in deterministic mode the "drawn" actions are the means).
        """
        if self.deterministic:
            means, trace = self.mean(observations)
            centre = self._centre(trace)
            self.last_sample = PolicySample(
                means.copy(), means, self._log_prob_of(centre, centre), trace, centre.copy()
            )
            return means.copy()
        if self.rng is None:
            raise ValueError("a stochastic GaussianPolicy needs an rng to act")
        self.last_sample = self.sample(observations, self.rng)
        return self.last_sample.actions
