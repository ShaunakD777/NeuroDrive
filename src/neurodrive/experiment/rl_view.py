"""What the reinforcement-learning views show (task 10.8, ADR-086). All numbers come from here or
from the learner's own functions; the browser only draws them (ADR-012).

While a car drives in the live view, three numbers belong to every step t:

* ``r_t``, the step reward r = k * ds - C * crashed (``env/feedback.py``), earned by the action
  chosen at step t;
* ``G_t``, the **return** the car really collected from step t on, r_t + gamma * G_{t+1}
  (``learn/rl/returns.py``);
* ``V(s_t)``, what the run's **critic** expected G_t to be, from the 7 observation numbers of
  step t (actor-critic and PPO runs only).

Their gap A_t = G_t - V(s_t) is the **advantage**: above 0, the drive went better than the critic
expected from there.

What follows the last step of a drive (the same rule the learner uses, ADR-083):

* the car crashed, finished or stalled: nothing, 0 (tail ``"ended"``);
* the clock stopped it, or it is still driving: the critic's guess V(s_end) for where it is now
  (tail ``"bootstrapped"``), or 0 without a critic (tail ``"cut"``: the returns near the end are
  then too small, because the rest of the drive is missing).

In the last two cases the returns of the last H = 1 / (1 - gamma) steps rest mostly on that guess;
``ReturnView.provisional_from`` says where they start.

Example 1, a crash: k = 0.1, C = 5, gamma = 0.9, ds = 0.5, 0.5, 0.4 with a crash in the third
step. r = 0.05, 0.05, -4.96; G = -3.9226, -4.414, -4.96. A critic that said -1, -3, -4.5 gives
A = -2.9226, -1.414, -0.46. Example 2, still driving: r = 0.05, 0.05 and V(s_now) = 2 give
G = 1.715, 1.85; without a critic 0.095, 0.05.

Which critic goes with checkpoint u: the one that judged unit u's rollout
(``extra/critic/unit_<u>.npz``), because checkpoint u is the mean network that drove unit u.
Checkpoint 0 is the untrained network, which also drove unit 1, so it takes unit 1's critic. The
critic was trained on the *noisy* policy's drives, while a replay drives the mean network without
noise: V is then a forecast for a slightly different driver.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.env.feedback import REWARD_V1, RewardParams
from neurodrive.env.world import Status
from neurodrive.experiment.config import RL_METHODS, parse_config, to_reward_params
from neurodrive.experiment.store import RunStore
from neurodrive.learn.rl.reinforce import ReinforceSettings
from neurodrive.learn.rl.returns import effective_horizon, returns_to_go

Array = NDArray[np.float64]
Tail = Literal["ended", "bootstrapped", "cut"]

CRITIC_METHODS = ("actor_critic", "ppo")


@dataclass(frozen=True)
class FeedbackSettings:
    """How a drive is scored step by step: the reward's k and C, and the discount gamma.

    ``from_run`` is True when they are a reinforcement-learning run's own settings, False for the
    defaults every other driver is shown with (reward v1 and the RL learners' default gamma).
    """

    reward: RewardParams = REWARD_V1
    gamma: float = ReinforceSettings().gamma
    from_run: bool = False


DEFAULT_FEEDBACK = FeedbackSettings()


def _direct_settings(config: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The learner's own settings in a run folder written by a ``scripts/check_*.py`` script.

    Those scripts (tasks 10.5-10.7) build the learner directly, so their ``config.yaml`` holds
    ``{method, seed, track, cars, <method>: {gamma, critic_spec, ...}, budget}`` and not the
    sections of config v1. They all used reward v1. None for a config v1 file.
    """
    section = config.get(str(config.get("method")))
    return section if isinstance(section, Mapping) and "gamma" in section else None


def run_feedback(
    config: Mapping[str, Any],
    metrics: Sequence[Mapping[str, Any]] | None = None,
    unit: int | None = None,
) -> FeedbackSettings:
    """The reward and discount to show a run's checkpoints with: an RL run's own, else the
    defaults. ``config`` is the run folder's config as read by ``RunStore.read_config``.

    A run whose crash fine grows (``reward.crash_growth``, limitation L10.2, ADR-136) is scored
    with the fine of the update checkpoint ``unit`` drove (update max(1, unit), as its sigma),
    read from its ``metrics`` lines; without them, with the full fine C.
    """
    if config.get("method") not in RL_METHODS:
        return DEFAULT_FEEDBACK
    direct = _direct_settings(config)
    if direct is not None:
        return FeedbackSettings(REWARD_V1, float(direct["gamma"]), from_run=True)
    run = parse_config(dict(config))
    reward = to_reward_params(run)
    if run.reward.crash_growth is not None and metrics is not None and unit is not None:
        want = max(1, unit)
        line = next((m for m in metrics if m.get("unit") == want), None)
        if line is not None and "crash_penalty" in line:
            reward = replace(reward, crash_penalty=float(line["crash_penalty"]))
    return FeedbackSettings(reward, run.returns.gamma, from_run=True)


def _critic_spec(config: Mapping[str, Any]) -> NetworkSpec:
    direct = _direct_settings(config)
    if direct is not None:
        return NetworkSpec(tuple(direct["critic_spec"]), output_activation="linear")
    critic = parse_config(dict(config)).critic
    return NetworkSpec(
        tuple(critic.layer_sizes),
        hidden_activation=critic.hidden_activation,
        output_activation=critic.output_activation,
    )


def critic_unit(unit: int) -> int:
    """The unit whose critic goes with checkpoint ``unit``: the same one, and 1 for checkpoint 0."""
    return max(1, unit)


def checkpoint_critic(store: RunStore, unit: int) -> Network | None:
    """The critic that judged the drives of checkpoint ``unit``'s policy.

    None for a method without a critic, and while that unit's file does not exist yet (checkpoint
    0 of a run that is still in its first update).
    """
    config = store.read_config()
    if config.get("method") not in CRITIC_METHODS:
        return None
    path = store.path / "extra" / "critic" / f"unit_{critic_unit(unit)}.npz"
    if not path.is_file():
        return None
    with np.load(path) as data:
        return Network.unflatten(_critic_spec(config), data["theta"])


@dataclass(frozen=True)
class ReturnView:
    """The returns of one car's drive so far, one entry per step.

    ``returns``: G_t. ``advantages``: A_t = G_t - V(s_t), None without a critic. ``tail``: what
    followed the last step (module docstring). ``provisional_from``: the index of the first step
    whose return rests mostly on a guess or a missing rest, None for an ended drive.
    """

    returns: Array
    advantages: Array | None
    tail: Tail
    provisional_from: int | None


def return_view(
    rewards: ArrayLike,
    status: int,
    gamma: float,
    values: ArrayLike | None = None,
    next_value: float | None = None,
) -> ReturnView:
    """G_t and A_t of one car's steps, oldest first.

    ``rewards`` (T,): r_t. ``status``: the car's ``Status`` after the last step. ``values`` (T,):
    the critic's V(s_t), or None. ``next_value``: V(s_end), the critic's guess for where the car
    is now; read only if the drive did not really end. Steps:

    1. choose what follows the last step: 0 after a real end, else ``next_value``, else 0;
    2. work G_t = r_t + gamma * G_{t+1} backwards (``returns_to_go``);
    3. A_t = G_t - V(s_t);
    4. unless the drive ended, mark the last H = 1 / (1 - gamma) steps as provisional.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError("rewards must have shape (T,): one car's steps")
    ended = status not in (Status.RUNNING, Status.TIMEOUT)
    tail: Tail = "ended" if ended else ("cut" if next_value is None else "bootstrapped")
    follow = np.zeros(r.shape)
    if tail == "bootstrapped" and r.size:
        follow[-1] = next_value
    g = returns_to_go(r, gamma, next_values=follow)
    advantages = None
    if values is not None:
        v = np.asarray(values, dtype=np.float64)
        if v.shape != r.shape:
            raise ValueError(f"values needs {r.size} numbers, got shape {v.shape}")
        advantages = g - v
    provisional = None
    if not ended:
        horizon = effective_horizon(gamma)
        provisional = 0 if math.isinf(horizon) else max(0, r.size - round(horizon))
    return ReturnView(g, advantages, tail, provisional)
