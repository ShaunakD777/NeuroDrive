"""REINFORCE: the first policy-gradient learner (task 10.5, ADR-084; Williams, 1992).

Let the Gaussian policy (10.3) drive, then make the actions that were followed by high returns
more likely. Symbols:

* theta: every learnable number of the policy, the network's weights and biases and the log
  standard deviations l (one per action), in the order of ``GaussianPolicy.parameters``;
* pi_theta(a | s): the policy, a = mu_theta(s) + sigma * eps with sigma = exp(l);
* r_t: the reward of step t; gamma: the discount;
* G_t = r_t + gamma r_{t+1} + gamma^2 r_{t+2} + ...: the **return-to-go** from step t to the
  episode's end (``returns_to_go``: it stops at a terminated step, and, with no critic, at a
  truncated one: Monte Carlo);
* J(theta): the expected discounted return of an episode; M: the episodes in one update.

The **score-function** (likelihood-ratio) identity grad E[G] = E[G grad log pi], which holds
because grad pi = pi grad log pi, gives the estimator of one update::

    g_hat = (1 / M) * sum_m sum_t G_t^m * grad_theta log pi_theta(a_t^m | s_t^m)

``GaussianPolicy.log_prob_gradient`` computes the inner sum with weights w = G_t / M (for the
mean (a - mu) / sigma^2, backpropagated; for each l, (a - mu)^2 / sigma^2 - 1). theta then moves
*up* g_hat: the optimizers of ``core/optim`` descend, so they are handed -g_hat. Each action is
weighted by the return *after* it (reward-to-go: an action cannot cause earlier rewards), and the
textbook factor gamma^t in front of G_t is dropped, as almost every implementation does.
``weighting="episode"`` gives every step its episode's G_0 instead (the 1992 form): also unbiased,
noisier.

Worked example (sigma 0.5, gamma 0.9): two steps with eps 0.4 and 0.6 and rewards 1, -5 (a crash):
G = (-3.5, -5); the mean's scores eps / sigma = (0.8, 1.2); the signals G * score = (-2.8, -6.0);
the log sigma score sum G (eps^2 - 1) = 2.94 + 3.2 = 6.14.

One update (:meth:`ReinforceLearner.train_unit`):

1. collect one rollout of N episodes with the current policy (``rollout.collect``);
2. G_t for every row (``returns_to_go``), weights w = G_t / M;
3. g_hat = ``log_prob_gradient(observations, actions, w)``, one backward pass over every row;
4. without ``learn_std`` the l part is zeroed; the optimizer steps with -g_hat; l is kept in
   [ln sigma_min, ln sigma_max] (reported when that bites);
5. a step that is not finite is not taken: the unit reports ``diverged``.
"""

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from neurodrive.core.nn.blind import blind_first, blinded, check_blind
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.optim import Optimizer, make_optimizer
from neurodrive.core.rng import Rng, child_rng
from neurodrive.env.world import Status
from neurodrive.learn.base import LearnerState, UnitResult, generator_state, set_generator_state
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy, PolicyGradients
from neurodrive.learn.rl.returns import returns_to_go
from neurodrive.learn.rl.rollout import RLEnv, Rollout, collect

Array = NDArray[np.float64]

WEIGHTINGS = ("reward_to_go", "episode")
_OPTIMIZER_BUFFERS = ("velocities", "square_averages", "first_moments", "second_moments")
_STATUS_NAMES = {s: s.name.lower() for s in Status if s != Status.RUNNING}


@dataclass(frozen=True)
class ReinforceSettings:
    """What one REINFORCE update is.

    ``spec`` and ``init_scheme``: the mean network (the shared [7, 16, 16, 2] by default) and how
    it starts. ``gamma``: the discount. ``initial_std``: sigma at the start, one value for every
    action. ``learn_std``: whether l is learned; ``min_std`` / ``max_std``: the range sigma is kept
    in. ``optimizer``, ``learning_rate``, ``optimizer_settings``: a ``core.optim`` optimizer.
    ``weighting``: ``reward_to_go`` (G_t) or ``episode`` (G_0 for every step). ``blind_inputs``:
    inputs (counted from 0) the mean network must not see; their first-layer weights start at 0
    and get gradient 0 at every step (limitation L2.1, ADR-111; the critic still sees every
    input). The defaults are the track's of the Brief; the corridor's are
    :data:`CORRIDOR_SETTINGS`.
    """

    spec: NetworkSpec = field(default_factory=NetworkSpec)
    init_scheme: str = "xavier"
    gamma: float = 0.99
    initial_std: float = 0.5
    learn_std: bool = True
    min_std: float = 0.05
    max_std: float = 1.0
    optimizer: str = "adam"
    learning_rate: float = 0.001
    optimizer_settings: dict[str, float] = field(default_factory=dict)
    weighting: str = "reward_to_go"
    blind_inputs: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "blind_inputs", check_blind(self.spec, self.blind_inputs))
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma must lie in [0, 1], got {self.gamma}")
        if not isinstance(self.learn_std, bool):
            raise ValueError(f"learn_std must be true or false, got {self.learn_std!r}")
        if not 0.0 < self.min_std <= self.initial_std <= self.max_std < math.inf:
            raise ValueError(
                "need 0 < min_std <= initial_std <= max_std, got "
                f"{self.min_std}, {self.initial_std}, {self.max_std}"
            )
        if self.weighting not in WEIGHTINGS:
            raise ValueError(
                f"unknown weighting {self.weighting!r}; valid: {', '.join(WEIGHTINGS)}"
            )
        object.__setattr__(self, "optimizer_settings", dict(self.optimizer_settings))
        make_optimizer(self.optimizer, self.learning_rate, self.optimizer_settings)  # validates


CORRIDOR_SETTINGS = ReinforceSettings(
    spec=NetworkSpec(layer_sizes=(1, 4, 1)), learning_rate=0.01, max_std=1.0
)
"""The corridor's defaults (Brief 10.5): a [1, 4, 1] network, Adam with eta 0.01."""


def reinforce_weights(rollout: Rollout, gamma: float, weighting: str = "reward_to_go") -> Array:
    """w for every row: G_t / M (``reward_to_go``) or the episode's G_0 / M (``episode``).

    G_t comes from ``returns_to_go`` over all rows at once: the rows of one episode are
    contiguous and its last row is terminated or truncated, so returns never cross episodes.
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"unknown weighting {weighting!r}; valid: {', '.join(WEIGHTINGS)}")
    g = returns_to_go(rollout.rewards, gamma, rollout.terminated, rollout.truncated)
    if weighting == "episode":
        g = np.repeat(g[rollout.first_rows], rollout.lengths)
    return g / rollout.n_episodes


def policy_gradient(
    policy: GaussianPolicy, rollout: Rollout, gamma: float, weighting: str = "reward_to_go"
) -> PolicyGradients:
    """g_hat = (1 / M) sum G * grad log pi(a | s) over every row of ``rollout``."""
    weights = reinforce_weights(rollout, gamma, weighting)
    return policy.log_prob_gradient(rollout.observations, rollout.actions, weights)


def _flat(arrays: list[Array]) -> Array:
    return np.concatenate([np.ravel(a) for a in arrays])


def _finite(arrays: list[Array]) -> bool:
    return all(np.isfinite(a).all() for a in arrays)


def optimizer_state(
    optimizer: Optimizer, prefix: str, info_key: str
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """An optimizer's memory as named arrays ``<prefix>_<buffer>_<i>`` and an info dict.

    The info holds ``<info_key>_buffers`` (how many arrays each buffer has) and
    ``<info_key>_t`` (Adam's step count, or None).
    """
    arrays: dict[str, np.ndarray] = {}
    buffers = {}
    for name in _OPTIMIZER_BUFFERS:
        values = getattr(optimizer, name, None)
        if values is not None:
            buffers[name] = len(values)
            arrays.update({f"{prefix}_{name}_{i}": v for i, v in enumerate(values)})
    info = {f"{info_key}_buffers": buffers, f"{info_key}_t": getattr(optimizer, "t", None)}
    return arrays, info


def restore_optimizer(
    optimizer: Optimizer,
    arrays: dict[str, np.ndarray],
    info: dict[str, Any],
    prefix: str,
    info_key: str,
) -> None:
    """Put back what :func:`optimizer_state` saved."""
    for name, count in info[f"{info_key}_buffers"].items():
        values = [np.array(arrays[f"{prefix}_{name}_{i}"], dtype=np.float64) for i in range(count)]
        setattr(optimizer, name, values)
    if info[f"{info_key}_t"] is not None:
        optimizer.t = info[f"{info_key}_t"]


class ReinforceLearner:
    """REINFORCE as a learner (learner v1, resumable; ADR-084).

    One unit is one policy update from one rollout of ``env``'s N episodes. Generators, all named
    children of ``rng``: "init" (the mean network), "actions" (the policy's draws), "starts" (the
    world's random starts) and "noise" (any randomness of the world's step). The checkpoint is
    the mean network of the policy that drove the unit's rollout (before unit 1 the starting
    network), so the Driving Exam drives the network whose return the unit measured, as for ES;
    ``new_best`` when the unit's mean undiscounted return beats every earlier unit's.

    ``start`` (task 11.2, ADR-089): a trained network to begin from instead of a fresh draw; every
    generator is the same with or without it.
    """

    name = "reinforce"
    feedback_kind = "step_reward"

    def __init__(
        self, settings: ReinforceSettings, env: RLEnv, rng: Rng, start: Network | None = None
    ) -> None:
        spec = settings.spec
        if (spec.n_inputs, spec.n_outputs) != (env.n_observations, env.n_actions):
            raise ValueError(
                f"the network maps {spec.n_inputs} -> {spec.n_outputs} but the world needs "
                f"{env.n_observations} -> {env.n_actions}"
            )
        self.settings, self.env = settings, env
        if start is not None and start.spec != spec:
            raise ValueError(f"the starting network is {start.spec}, the policy needs {spec}")
        if start is None:
            start = init_network(spec, child_rng(rng, "init"), settings.init_scheme)
        network = blinded(start, settings.blind_inputs)  # zeroed after the same draw (L2.1)
        self.policy = GaussianPolicy(network, math.log(settings.initial_std))
        self.action_rng = child_rng(rng, "actions")
        self.start_rng = child_rng(rng, "starts")
        self.step_rng = child_rng(rng, "noise")
        self.optimizer = make_optimizer(
            settings.optimizer, settings.learning_rate, settings.optimizer_settings
        )
        self.scored = network.flatten()  # the checkpoint: the mean network that drove last
        self.best_return: float | None = None
        self.best_unit = 0
        self.units = 0

    def train_unit(self) -> UnitResult:
        """Collect a rollout, estimate g_hat, step theta up it, report."""
        st = self.settings
        rollout, policy, improved = self._collect()
        weights = reinforce_weights(rollout, st.gamma, st.weighting)
        grads, new, std_clipped = self._actor_step(policy, rollout, weights)
        diverged = not _finite(new)
        if not diverged:
            self.policy = policy.with_parameters(new)
        return self._unit_result(rollout, policy, improved, grads, new, std_clipped, diverged)

    # ----- the pieces of one update, shared with the actor-critic (10.6) ----------------------

    def _collect(self) -> tuple[Rollout, GaussianPolicy, bool]:
        """Count the unit, drive one rollout, remember its mean network, note a new best."""
        self.units += 1
        policy = self.policy
        rollout = collect(policy, self.env, self.action_rng, self.start_rng, self.step_rng)
        self.scored = policy.network.flatten()
        mean_return = float(rollout.returns.mean())
        improved = self.best_return is None or mean_return > self.best_return
        if improved:
            self.best_return, self.best_unit = mean_return, self.units
        return rollout, policy, improved

    def _actor_step(
        self, policy: GaussianPolicy, rollout: Rollout, weights: Array
    ) -> tuple[list[Array], list[Array], bool]:
        """g_hat = sum w grad log pi; the optimizer steps with -g_hat; l kept in its range.

        Returns the gradient, the proposed parameters (not yet taken) and whether l was clipped.
        """
        st = self.settings
        grads = policy.log_prob_gradient(rollout.observations, rollout.actions, weights).as_list()
        grads = blind_first(grads, st.blind_inputs)  # the blind weights' gradient is 0 (L2.1)
        if not st.learn_std:
            grads[-1] = np.zeros_like(grads[-1])
        new = blind_first(
            self.optimizer.step(policy.parameters(), [-g for g in grads]), st.blind_inputs
        )
        low, high = math.log(st.min_std), math.log(st.max_std)
        std_clipped = bool(np.any((new[-1] < low) | (new[-1] > high)))
        new[-1] = np.clip(new[-1], low, high)
        return grads, new, std_clipped

    def _unit_result(
        self,
        rollout: Rollout,
        policy: GaussianPolicy,
        improved: bool,
        grads: list[Array],
        new: list[Array],
        std_clipped: bool,
        diverged: bool,
        more_metrics: dict[str, Any] | None = None,
        arrays: dict[str, dict[str, Array]] | None = None,
    ) -> UnitResult:
        """The unit's metrics line, its episodes line and its budget (``policy`` drove)."""
        st = self.settings
        g0 = returns_to_go(rollout.rewards, st.gamma, rollout.terminated, rollout.truncated)[
            rollout.first_rows
        ]
        metrics: dict[str, Any] = {
            "mean_return": float(rollout.returns.mean()),
            "best_return": self.best_return,
            "improved": improved,
            "best_unit": self.best_unit,
            "median_return": float(np.median(rollout.returns)),
            "min_return": float(rollout.returns.min()),
            "max_return": float(rollout.returns.max()),
            "mean_discounted_return": float(g0.mean()),
            "mean_length": float(rollout.lengths.mean()),
            **{
                f"{name}_share": float((rollout.status == s).mean())
                for s, name in _STATUS_NAMES.items()
            },
            "std": policy.std.tolist(),  # sigma of the policy that drove (ADR-084, D2A)
            "next_std": self.policy.std.tolist(),
            "std_clipped": std_clipped,
            "entropy": policy.entropy(),
            "grad_norm": float(np.linalg.norm(_flat(grads))),
            "step_norm": None
            if diverged
            else float(np.linalg.norm(_flat(new) - _flat(policy.parameters()))),
            "theta_norm": float(np.linalg.norm(self.policy.flatten())),
            **(more_metrics or {}),
        }
        line = {
            "returns": rollout.returns.tolist(),
            "lengths": rollout.lengths.tolist(),
            "status": [_STATUS_NAMES.get(Status(int(s)), "running") for s in rollout.status],
        }
        return UnitResult(
            metrics=metrics,
            env_steps=rollout.n_rows,
            diverged=diverged,
            new_best=improved,
            extra={"episodes": line},
            arrays=arrays or {},
        )

    def current_networks(self) -> list[Network]:
        """The mean network that drove the last rollout (the starting one before unit 1)."""
        return [Network.unflatten(self.settings.spec, self.scored)]

    def state(self) -> LearnerState:
        """theta (network and l), the checkpoint, the optimizer's memory, counters, generators."""
        arrays: dict[str, np.ndarray] = {"theta": self.policy.flatten(), "scored": self.scored}
        opt_arrays, opt_info = optimizer_state(self.optimizer, "opt", "optimizer")
        arrays.update(opt_arrays)
        return LearnerState(
            arrays=arrays,
            info={
                "units": self.units,
                "best_return": self.best_return,
                "best_unit": self.best_unit,
                **opt_info,
                "action_rng": generator_state(self.action_rng),
                "start_rng": generator_state(self.start_rng),
                "step_rng": generator_state(self.step_rng),
            },
        )

    def restore(self, state: LearnerState) -> None:
        """Become exactly the learner that produced ``state``."""
        arrays, info = state.arrays, state.info
        self.policy = GaussianPolicy.unflatten(
            self.settings.spec, np.array(arrays["theta"], dtype=np.float64)
        )
        self.scored = np.array(arrays["scored"], dtype=np.float64)
        restore_optimizer(self.optimizer, arrays, info, "opt", "optimizer")
        self.units, self.best_return = info["units"], info["best_return"]
        self.best_unit = info["best_unit"]
        set_generator_state(self.action_rng, info["action_rng"])
        set_generator_state(self.start_rng, info["start_rng"])
        set_generator_state(self.step_rng, info["step_rng"])
