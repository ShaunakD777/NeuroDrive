"""Actor-critic: REINFORCE with a learned baseline, the value network (task 10.6).

REINFORCE (10.5) weights every action by the return G_t that followed it. Any number b(s) that
does not look at the action may be subtracted from G_t without changing the gradient on average,
because E[b(s) grad log pi(a | s)] = b(s) grad sum_a pi(a | s) = b(s) grad 1 = 0; it changes only
how noisy one estimate is. The best practical choice is close to the **value** of the state.
Symbols:

* s_t, a_t, r_t: the state, the drawn action and the reward of step t; gamma: the discount;
  M: the episodes of one update (one per car); R: the rows (steps) of the rollout;
* pi_theta(a | s): the **actor**, 10.3's Gaussian policy (theta: weights, biases, log sigma);
* V_phi(s): the **critic**, a separate network with one linear output (any number), parameters
  phi: its guess of the discounted return still to come from s while the actor drives;
* G_t: the return-to-go (``returns_to_go``): r_t + gamma G_{t+1}; nothing follows a terminated
  step; after a truncated step (the clock ended the episode) the sum continues with the critic's
  guess V_phi(s_end) of the state after it (ADR-083);
* A_t = G_t - V_phi(s_t): the **advantage**, how much better than expected things went;
* the actor's estimate g_hat = (1 / M) sum_t A_t grad_theta log pi_theta(a_t | s_t);
* the critic's loss L(phi) = (1 / R) sum_t (V_phi(s_t) - G_t)^2 with the targets G_t held fixed;
  dL / dV_t = 2 (V_t - G_t) / R, backpropagated through the critic.

Worked example (the 10.5 crash episode: sigma 0.5, gamma 0.9, eps 0.4 and 0.6, rewards 1 and -5
terminated, G = (-3.5, -5)) with guesses V = (-2, -4): A = (-1.5, -1.0); the mean's signals
A eps / sigma = (-1.2, -1.2), REINFORCE's were (-2.8, -6.0). A straight-line critic
V(s) = w s + c (w = c = -2) on the states 0 and 1: L = 1.625, dL/dc = 2.5, dL/dw = 1.0; one
plain step of 0.1 gives guesses (-2.25, -4.35) and L = 0.9925. Rewards 1, 1, truncated, with
V(s_end) = 10 and gamma 0.9: G = (10, 10), where REINFORCE uses (1.9, 1).

One update (:meth:`ActorCriticLearner.train_unit`):

1. collect one rollout with the actor (10.5's ``collect``, the same generators as REINFORCE);
2. the critic guesses V(s_t) for every row and V(s_end) for every episode's final observation;
3. targets G_t (``value_targets``), advantages A_t = G_t - V(s_t), both with the critic as it
   was **before** this rollout taught it anything;
4. the actor steps exactly as REINFORCE's, with weights A_t / M;
5. the critic takes K full-batch steps of its own optimizer on L(phi), targets fixed;
6. if either network's new numbers are not finite, neither changes: the unit is ``diverged``.
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.losses import mse, mse_grad
from neurodrive.core.nn.backward import NetworkGradients, backward
from neurodrive.core.nn.forward import forward, predict
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.optim import make_optimizer
from neurodrive.core.rng import Rng, child_rng
from neurodrive.learn.base import LearnerState, UnitResult
from neurodrive.learn.rl.reinforce import (
    ReinforceLearner,
    ReinforceSettings,
    _finite,
    optimizer_state,
    restore_optimizer,
)
from neurodrive.learn.rl.returns import returns_to_go
from neurodrive.learn.rl.rollout import RLEnv, Rollout

Array = NDArray[np.float64]


def _default_critic() -> NetworkSpec:
    return NetworkSpec(layer_sizes=(7, 16, 16, 1), output_activation="linear")


@dataclass(frozen=True)
class ActorCriticSettings(ReinforceSettings):
    """REINFORCE's settings for the actor, plus the critic's.

    ``critic_spec``: the value network (default [7, 16, 16, 1], tanh hidden, linear output: a
    value may be any number); its inputs must be the actor's, its output a single number.
    ``critic_init``: how it starts. ``critic_optimizer``, ``critic_learning_rate``,
    ``critic_optimizer_settings``: its own ``core.optim`` optimizer. ``critic_steps``: K, the
    full-batch steps it takes on every rollout. ``weighting`` must stay ``reward_to_go``: an
    episode's G_0 has no state of its own to compare a guess with.
    """

    critic_spec: NetworkSpec = field(default_factory=_default_critic)
    critic_init: str = "xavier"
    critic_optimizer: str = "adam"
    critic_learning_rate: float = 0.003
    critic_optimizer_settings: dict[str, float] = field(default_factory=dict)
    critic_steps: int = 10

    def __post_init__(self) -> None:
        super().__post_init__()
        c = self.critic_spec
        if c.n_inputs != self.spec.n_inputs or c.n_outputs != 1:
            raise ValueError(
                f"the critic must map the actor's {self.spec.n_inputs} inputs to 1 value, "
                f"got {c.n_inputs} -> {c.n_outputs}"
            )
        if self.weighting != "reward_to_go":
            raise ValueError("the actor-critic weights every step by its own advantage")
        k = self.critic_steps
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"critic_steps must be a whole number >= 1, got {k!r}")
        object.__setattr__(self, "critic_optimizer_settings", dict(self.critic_optimizer_settings))
        make_optimizer(
            self.critic_optimizer, self.critic_learning_rate, self.critic_optimizer_settings
        )  # validates


CORRIDOR_AC_SETTINGS = ActorCriticSettings(
    spec=NetworkSpec(layer_sizes=(1, 4, 1)),
    learning_rate=0.01,
    critic_spec=NetworkSpec(layer_sizes=(1, 8, 1), output_activation="linear"),
    critic_learning_rate=0.05,
    critic_steps=20,
)
"""The corridor's defaults: REINFORCE's actor ([1, 4, 1], Adam 0.01) and a [1, 8, 1] critic."""


def value_targets(rollout: Rollout, gamma: float, final_values: ArrayLike) -> Array:
    """G_t for every row, completed with V(s_end) where the clock cut an episode.

    ``final_values`` (M,): the critic's guess for each episode's final observation. It is put on
    the episode's last row, where ``returns_to_go`` reads it only if that row is truncated (a
    terminated row is followed by nothing). Every episode's last row must carry its ending flag,
    as ``collect`` guarantees, so no return crosses into the next episode.
    """
    v_end = np.asarray(final_values, dtype=np.float64)
    if v_end.shape != (rollout.n_episodes,):
        raise ValueError(f"final_values needs {rollout.n_episodes} numbers, got {v_end.shape}")
    next_values = np.zeros(rollout.n_rows)
    next_values[rollout.first_rows + rollout.lengths - 1] = v_end
    return returns_to_go(rollout.rewards, gamma, rollout.terminated, rollout.truncated, next_values)


def advantages(rollout: Rollout, gamma: float, values: ArrayLike, final_values: ArrayLike) -> Array:
    """A_t = G_t - V(s_t) for every row; ``values`` (R,) are the critic's V(s_t)."""
    v = np.asarray(values, dtype=np.float64)
    if v.shape != (rollout.n_rows,):
        raise ValueError(f"values needs {rollout.n_rows} numbers, got {v.shape}")
    return value_targets(rollout, gamma, final_values) - v


def critic_values(critic: Network, observations: ArrayLike) -> Array:
    """V(s) for every row of ``observations``, shape (R,)."""
    return predict(critic, np.asarray(observations, dtype=np.float64))[:, 0]


def critic_loss_gradient(
    critic: Network, observations: ArrayLike, targets: ArrayLike
) -> tuple[float, NetworkGradients]:
    """L = mean (V(s_t) - G_t)^2 and its gradient for every weight and bias of the critic."""
    trace = forward(critic, np.asarray(observations, dtype=np.float64))
    g = np.asarray(targets, dtype=np.float64)[:, None]
    return mse(trace.output, g), backward(critic, trace, mse_grad(trace.output, g))


def explained_variance(targets: Array, values: Array) -> float | None:
    """1 - Var(G - V) / Var(G): the share of the returns' spread the critic predicts.

    1 is perfect, 0 no better than one constant guess, below 0 worse. None when every target is
    the same (nothing to explain).
    """
    spread = float(np.var(targets))
    if spread == 0.0:
        return None
    return 1.0 - float(np.var(targets - values)) / spread


def _parameters(network: Network) -> list[Array]:
    out: list[Array] = []
    for w, b in zip(network.weights, network.biases, strict=True):
        out += [w, b]
    return out


def _gradient_list(grads: NetworkGradients) -> list[Array]:
    out: list[Array] = []
    for w, b in zip(grads.weights, grads.biases, strict=True):
        out += [w, b]
    return out


class ActorCriticLearner(ReinforceLearner):
    """REINFORCE with the critic as its baseline (learner v1, resumable).

    Everything of :class:`ReinforceLearner` (one unit = one update from one rollout; generators
    "init", "actions", "starts", "noise"; the checkpoint is the mean network that drove the
    unit, ADR-084), plus the critic, started from its own named generator "critic", so that for
    the same seed the actor starts from REINFORCE's network and the first rollout is REINFORCE's,
    bit for bit. The critic that judged each unit's rollout goes to the run folder as
    ``extra/critic/unit_<u>.npz`` (``theta``, the flattened critic; ADR-057's mechanism).
    """

    name = "actor_critic"
    feedback_kind = "step_reward"
    settings: ActorCriticSettings

    def __init__(
        self, settings: ActorCriticSettings, env: RLEnv, rng: Rng, start: Network | None = None
    ) -> None:
        super().__init__(settings, env, rng, start)
        self.critic = init_network(
            settings.critic_spec, child_rng(rng, "critic"), settings.critic_init
        )
        self.critic_optimizer = make_optimizer(
            settings.critic_optimizer,
            settings.critic_learning_rate,
            settings.critic_optimizer_settings,
        )

    def _critic_steps(self, observations: Array, targets: Array) -> tuple[Network, list[float]]:
        """K optimizer steps on L(phi) with fixed targets; the new critic and L at every step."""
        spec = self.settings.critic_spec
        critic, losses = self.critic, []
        for _ in range(self.settings.critic_steps):
            loss, grads = critic_loss_gradient(critic, observations, targets)
            losses.append(loss)
            new = self.critic_optimizer.step(_parameters(critic), _gradient_list(grads))
            critic = Network(spec, list(new[0::2]), list(new[1::2]))
        return critic, losses

    def train_unit(self) -> UnitResult:
        """Collect, judge every step against the critic, step the actor, then teach the critic."""
        st = self.settings
        rollout, policy, improved = self._collect()
        judge = self.critic
        values = critic_values(judge, rollout.observations)
        final_values = critic_values(judge, rollout.final_observations)
        targets = value_targets(rollout, st.gamma, final_values)
        adv = targets - values
        grads, new, std_clipped = self._actor_step(policy, rollout, adv / rollout.n_episodes)
        critic, losses = self._critic_steps(rollout.observations, targets)
        diverged = not (_finite(new) and _finite(_parameters(critic)))
        if not diverged:
            self.policy = policy.with_parameters(new)
            self.critic = critic
        after = None
        if not diverged:
            after = mse(critic_values(critic, rollout.observations), targets)
        more = {
            "value_loss": losses[0],
            "value_loss_after": after,
            "explained_variance": explained_variance(targets, values),
            "mean_value": float(values.mean()),
            "mean_target": float(targets.mean()),
            "mean_advantage": float(adv.mean()),
            "advantage_std": float(adv.std()),
            "bootstrapped": int(rollout.truncated.sum()),
        }
        return self._unit_result(
            rollout,
            policy,
            improved,
            grads,
            new,
            std_clipped,
            diverged,
            more_metrics=more,
            arrays={"critic": {"theta": judge.flatten()}},
        )

    def state(self) -> LearnerState:
        """REINFORCE's state plus the critic and its optimizer's memory."""
        state = super().state()
        state.arrays["critic_theta"] = self.critic.flatten()
        opt_arrays, opt_info = optimizer_state(
            self.critic_optimizer, "critic_opt", "critic_optimizer"
        )
        state.arrays.update(opt_arrays)
        state.info.update(opt_info)
        return state

    def restore(self, state: LearnerState) -> None:
        """Become exactly the learner that produced ``state``."""
        super().restore(state)
        self.critic = Network.unflatten(
            self.settings.critic_spec, np.array(state.arrays["critic_theta"], dtype=np.float64)
        )
        restore_optimizer(
            self.critic_optimizer, state.arrays, state.info, "critic_opt", "critic_optimizer"
        )
