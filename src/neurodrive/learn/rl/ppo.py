"""PPO: the actor-critic with GAE advantages and a clipped objective reused for epochs (task 10.7).

Proximal Policy Optimisation (Schulman et al., 2017) keeps the actor-critic of 10.6 and changes
two things: how each step's advantage is estimated (GAE, Schulman et al., 2016) and how often a
rollout is used (several epochs of minibatch steps, made safe by clipping). Symbols:

* s_t, a_t, r_t: the state, the drawn action and the reward of step t; gamma: the discount;
  R: the rows (steps) of the rollout;
* V(s): the critic's guess of the discounted return to come from s, taken from the critic as it
  was **before** this rollout taught it; V(s_end): its guess for an episode's final observation;
* delta_t = r_t + gamma V(s_{t+1}) - V(s_t), the **TD error**: how much better one step went than
  the critic expected. After a terminated step V(s_{t+1}) is 0 (nothing follows a real end);
  after a truncated one it is V(s_end) (the clock stopped a car that could have gone on, ADR-083);
* lambda in [0, 1]: the GAE dial. The advantage A_t = delta_t + gamma lambda A_{t+1} within an
  episode (A = delta at its last step), i.e. A_t = sum_k (gamma lambda)^k delta_{t+k}. lambda = 0
  gives the TD error alone (little noise, biased by the critic's errors); lambda = 1 telescopes to
  G_t - V(s_t), 10.6's advantage (unbiased, noisy);
* value targets A_t + V(s_t) (the lambda-return), on which the critic regresses as in 10.6;
* A_hat: the advantages normalised over the rollout (mean 0, standard deviation 1);
* pi_old: the policy that drove (its log pi is kept in the rollout); pi_theta: the one training;
* rho_t = exp(log pi_theta(a_t | s_t) - log pi_old(a_t | s_t)), the **probability ratio**;
* epsilon: the clip range. The **clipped surrogate** of a minibatch of B rows is
  L_clip = (1 / B) sum min(rho A_hat, clip(rho, 1 - epsilon, 1 + epsilon) A_hat);
* c_H: the entropy coefficient; H = sum_i [0.5 ln(2 pi e) + l_i], so dH / dl_i = 1. Each
  minibatch step climbs L_clip + c_H H.

The gradient: where the min picks the unclipped term (the row is **active**),
d(rho A) / d theta = A rho grad log pi (because grad rho = rho grad log pi); where it picks the
clipped term the row is a constant and gives 0. A row is active when A >= 0 and
rho <= 1 + epsilon, or A < 0 and rho >= 1 - epsilon. So the gradient is 10.3's
``log_prob_gradient`` with weights A rho / B on active rows and 0 elsewhere, plus c_H on each l.

Worked examples (the task Brief): the 10.6 crash episode (gamma 0.9, rewards 1, -5 terminated,
V = (-2, -4)) gives delta = (-0.6, -1) and A_0 = -0.6, -1.05, -1.5 for lambda = 0, 0.5, 1. One
action, sigma 0.5, mu_old 0, mu 0.1, epsilon 0.2, rows (a, A_hat) = (1, 2), (-1, 1), (0.25, -1),
(-1, -1): rho = 1.4623, 0.6570, 1.0833, 0.6570; L_clip = 0.2934, rows 1 and 4 clipped (clip
fraction 0.5), dL / dmu = -0.8852, approximate KL 0.0599.

One update (:meth:`PPOLearner.train_unit`):

1. collect one rollout with the policy (10.5's ``collect``, the same generators as REINFORCE);
2. the critic guesses V(s_t) and V(s_end); GAE advantages; value targets A + V; A_hat;
3. K epochs: shuffle the rows (generator "minibatch"), cut them into M minibatches, and for each
   one step the optimizer with -(grad L_clip + c_H grad H); l is kept in [ln sigma_min,
   ln sigma_max] (or the shrinking range of ``settings.shrink``, L10.1a) after every step;
4. the critic takes 10.6's full-batch steps on the value targets;
5. if any new number is not finite, neither network nor optimizer changes: ``diverged``.
"""

import copy
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.nn.blind import blind_first
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import Rng, child_rng
from neurodrive.learn.base import LearnerState, UnitResult, generator_state, set_generator_state
from neurodrive.learn.rl.actor_critic import (
    ActorCriticLearner,
    ActorCriticSettings,
    _parameters,
    critic_values,
    explained_variance,
)
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy, PolicyGradients
from neurodrive.learn.rl.reinforce import _finite
from neurodrive.learn.rl.returns import returns_to_go
from neurodrive.learn.rl.rollout import RLEnv, Rollout

Array = NDArray[np.float64]


def _whole(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a whole number >= 1, got {value!r}")


@dataclass(frozen=True)
class PPOSettings(ActorCriticSettings):
    """The actor-critic's settings, plus PPO's.

    ``gae_lambda``: lambda. ``clip_epsilon``: epsilon. ``epochs``: K, the passes over one rollout.
    ``minibatches``: M, the parts each pass is cut into (fewer when the rollout has fewer rows).
    ``entropy_coef``: c_H. ``normalize_advantages``: A_hat = (A - mean) / std over the rollout.
    The actor's default eta is 3e-4: it now takes K x M steps per rollout, not 1. The critic
    keeps 10.6's settings and its ``critic_steps`` full-batch steps per rollout.
    """

    learning_rate: float = 0.0003
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    epochs: int = 10
    minibatches: int = 32
    entropy_coef: float = 0.0
    normalize_advantages: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError(f"gae_lambda must lie in [0, 1], got {self.gae_lambda}")
        if not self.clip_epsilon > 0.0:
            raise ValueError(f"clip_epsilon must be positive, got {self.clip_epsilon}")
        _whole(self.epochs, "epochs")
        _whole(self.minibatches, "minibatches")
        if not (math.isfinite(self.entropy_coef) and self.entropy_coef >= 0.0):
            raise ValueError(f"entropy_coef must be >= 0 and finite, got {self.entropy_coef}")
        if not isinstance(self.normalize_advantages, bool):
            raise ValueError("normalize_advantages must be true or false")


CORRIDOR_PPO_SETTINGS = PPOSettings(
    spec=NetworkSpec(layer_sizes=(1, 4, 1)),
    learning_rate=0.003,
    critic_spec=NetworkSpec(layer_sizes=(1, 8, 1), output_activation="linear"),
    critic_learning_rate=0.05,
    critic_steps=20,
)
"""The corridor's defaults: the actor-critic's networks and critic, the actor at eta 0.003."""


def gae_advantages(
    rollout: Rollout, gamma: float, lam: float, values: ArrayLike, final_values: ArrayLike
) -> Array:
    """A_t = sum_k (gamma lambda)^k delta_{t+k} within each episode, for every row.

    ``values`` (R,): V(s_t); ``final_values`` (M,): V(s_end) of each episode. Steps: the guess
    for the next state is the next row's V inside an episode and V(s_end) on its last row, 0 if
    that row is terminated; delta = r + gamma x guess - V; then ``returns_to_go`` over delta with
    gamma lambda and no bootstrap (the bootstrap is already inside the last delta), which restarts
    at every episode's end, so nothing crosses into the next episode.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lambda must lie in [0, 1], got {lam}")
    v = np.asarray(values, dtype=np.float64)
    v_end = np.asarray(final_values, dtype=np.float64)
    if v.shape != (rollout.n_rows,):
        raise ValueError(f"values needs {rollout.n_rows} numbers, got {v.shape}")
    if v_end.shape != (rollout.n_episodes,):
        raise ValueError(f"final_values needs {rollout.n_episodes} numbers, got {v_end.shape}")
    following = np.empty(rollout.n_rows)
    following[:-1] = v[1:]
    following[rollout.first_rows + rollout.lengths - 1] = v_end
    following = np.where(rollout.terminated, 0.0, following)
    deltas = rollout.rewards + gamma * following - v
    return returns_to_go(deltas, gamma * lam, rollout.terminated, rollout.truncated)


def normalized(advantages: ArrayLike) -> Array:
    """(A - mean) / standard deviation; only the mean removed when every A is the same."""
    a = np.asarray(advantages, dtype=np.float64)
    centred = a - a.mean()
    spread = float(a.std())
    return centred / spread if spread > 0.0 else centred


@dataclass(frozen=True)
class Surrogate:
    """L_clip of some rows: its ``value``, which rows are ``active`` (their gradient flows) and
    the ``clip_fraction``, the share of rows the clip switched off."""

    value: float
    active: NDArray[np.bool_]
    clip_fraction: float


def clipped_surrogate(ratios: ArrayLike, advantages: ArrayLike, clip: float) -> Surrogate:
    """(1 / B) sum min(rho A, clip(rho, 1 - epsilon, 1 + epsilon) A) and its active rows."""
    rho = np.asarray(ratios, dtype=np.float64)
    a = np.asarray(advantages, dtype=np.float64)
    unclipped = rho * a
    clipped = np.clip(rho, 1.0 - clip, 1.0 + clip) * a
    active = unclipped <= clipped  # the min is the unclipped term
    return Surrogate(
        value=float(np.minimum(unclipped, clipped).mean()),
        active=active,
        clip_fraction=float((~active).mean()),
    )


def approximate_kl(old_log_probs: ArrayLike, new_log_probs: ArrayLike) -> float:
    """The mean of (rho - 1) - log rho: how far the policy moved (0 when it did not; never < 0)."""
    log_rho = np.asarray(new_log_probs, dtype=np.float64) - np.asarray(old_log_probs, np.float64)
    return float(np.mean(np.expm1(log_rho) - log_rho))


@dataclass(frozen=True)
class PPOGradient:
    """One minibatch: the ``objective`` L_clip + c_H H, its ``surrogate`` part, the ``ratios`` and
    the ``gradients`` of the objective (to climb)."""

    objective: float
    surrogate: Surrogate
    ratios: Array
    gradients: PolicyGradients


def ppo_gradient(
    policy: GaussianPolicy,
    observations: ArrayLike,
    actions: ArrayLike,
    old_log_probs: ArrayLike,
    advantages: ArrayLike,
    clip: float,
    entropy_coef: float = 0.0,
) -> PPOGradient:
    """L_clip + c_H H for these rows under ``policy`` and its gradient.

    rho from the policy's log pi and the stored ones; weights A rho / B on active rows, 0 on the
    others; ``log_prob_gradient`` with those weights; c_H added to each l's gradient.
    """
    obs = np.asarray(observations, dtype=np.float64)
    act = np.asarray(actions, dtype=np.float64)
    a = np.asarray(advantages, dtype=np.float64)
    ratios = np.exp(policy.log_prob(obs, act) - np.asarray(old_log_probs, dtype=np.float64))
    surrogate = clipped_surrogate(ratios, a, clip)
    weights = np.where(surrogate.active, a * ratios, 0.0) / len(a)
    grads = policy.log_prob_gradient(obs, act, weights)
    grads = PolicyGradients(grads.network, grads.log_std + entropy_coef)
    return PPOGradient(
        objective=surrogate.value + entropy_coef * policy.entropy(),
        surrogate=surrogate,
        ratios=ratios,
        gradients=grads,
    )


class PPOLearner(ActorCriticLearner):
    """PPO as a learner (learner v1, resumable).

    Everything of :class:`ActorCriticLearner` (one unit = one update from one rollout; generators
    "init", "actions", "starts", "noise", "critic"; the checkpoint is the mean network that drove
    the unit, ADR-084; the critic that judged unit u in ``extra/critic/unit_<u>.npz``), plus the
    generator "minibatch" that shuffles the rows, so for the same seed the actor, the critic and
    the first rollout are the actor-critic's, bit for bit.
    """

    name = "ppo"
    feedback_kind = "step_reward"
    settings: PPOSettings

    def __init__(
        self, settings: PPOSettings, env: RLEnv, rng: Rng, start: Network | None = None
    ) -> None:
        super().__init__(settings, env, rng, start)
        self.minibatch_rng = child_rng(rng, "minibatch")

    def _epochs(
        self, policy: GaussianPolicy, rollout: Rollout, adv: Array
    ) -> tuple[GaussianPolicy, list[float], bool, bool]:
        """K epochs of minibatch steps: the trained policy, clip fractions, l clipped, failed."""
        st = self.settings
        low, high = self._log_std_range()  # the fixed range, or the shrink's (L10.1a)
        rows = rollout.n_rows
        parts = min(st.minibatches, rows)
        current, fractions, std_clipped = policy, [], False
        for _ in range(st.epochs):
            order = self.minibatch_rng.permutation(rows)
            for idx in np.array_split(order, parts):
                step = ppo_gradient(
                    current,
                    rollout.observations[idx],
                    rollout.actions[idx],
                    rollout.log_probs[idx],
                    adv[idx],
                    st.clip_epsilon,
                    st.entropy_coef,
                )
                fractions.append(step.surrogate.clip_fraction)
                grads = blind_first(step.gradients.as_list(), st.blind_inputs)  # L2.1
                if not st.learn_std:
                    grads[-1] = np.zeros_like(grads[-1])
                new = self.optimizer.step(current.parameters(), [-g for g in grads])
                new = blind_first(new, st.blind_inputs)
                std_clipped |= bool(np.any((new[-1] < low) | (new[-1] > high)))
                new[-1] = np.clip(new[-1], low, high)
                if not _finite(new):
                    return current, fractions, std_clipped, True
                current = current.with_parameters(new)
        return current, fractions, std_clipped, False

    def train_unit(self) -> UnitResult:
        """Collect, estimate GAE advantages with the critic, K epochs of clipped steps, critic."""
        st = self.settings
        rollout, policy, improved = self._collect()
        judge = self.critic
        values = critic_values(judge, rollout.observations)
        final_values = critic_values(judge, rollout.final_observations)
        adv = gae_advantages(rollout, st.gamma, st.gae_lambda, values, final_values)
        targets = adv + values
        used = normalized(adv) if st.normalize_advantages else adv
        start = ppo_gradient(
            policy,
            rollout.observations,
            rollout.actions,
            rollout.log_probs,
            used,
            st.clip_epsilon,
            st.entropy_coef,
        )
        saved = copy.deepcopy(self.optimizer), copy.deepcopy(self.critic_optimizer)
        trained, fractions, std_clipped, failed = self._epochs(policy, rollout, used)
        critic, losses = self._critic_steps(rollout.observations, targets)
        diverged = failed or not _finite(_parameters(critic))
        more: dict[str, float | int | None] = {
            "value_loss": losses[0],
            "value_loss_after": None,
            "explained_variance": explained_variance(targets, values),
            "mean_value": float(values.mean()),
            "mean_target": float(targets.mean()),
            "mean_advantage": float(adv.mean()),
            "advantage_std": float(adv.std()),
            "bootstrapped": int(rollout.truncated.sum()),
            "minibatch_steps": len(fractions),
            "clip_fraction": float(np.mean(fractions)) if fractions else None,
            "surrogate": None,
            "final_clip_fraction": None,
            "approx_kl": None,
            "ratio_min": None,
            "ratio_max": None,
        }
        if diverged:
            self.optimizer, self.critic_optimizer = saved
            new = trained.parameters()
        else:
            self.policy, self.critic = trained, critic
            new = trained.parameters()
            end = ppo_gradient(
                trained,
                rollout.observations,
                rollout.actions,
                rollout.log_probs,
                used,
                st.clip_epsilon,
            )
            new_log_probs = trained.log_prob(rollout.observations, rollout.actions)
            more.update(
                value_loss_after=float(
                    np.mean((critic_values(critic, rollout.observations) - targets) ** 2)
                ),
                surrogate=end.surrogate.value,
                final_clip_fraction=end.surrogate.clip_fraction,
                approx_kl=approximate_kl(rollout.log_probs, new_log_probs),
                ratio_min=float(end.ratios.min()),
                ratio_max=float(end.ratios.max()),
            )
        return self._unit_result(
            rollout,
            policy,
            improved,
            blind_first(start.gradients.as_list(), st.blind_inputs),
            new,
            std_clipped,
            diverged,
            more_metrics=more,
            arrays={"critic": {"theta": judge.flatten()}},
        )

    def state(self) -> LearnerState:
        """The actor-critic's state plus the minibatch generator."""
        state = super().state()
        state.info["minibatch_rng"] = generator_state(self.minibatch_rng)
        return state

    def restore(self, state: LearnerState) -> None:
        """Become exactly the learner that produced ``state``."""
        super().restore(state)
        set_generator_state(self.minibatch_rng, state.info["minibatch_rng"])
