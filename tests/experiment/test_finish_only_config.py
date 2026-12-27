"""The finish-only reward in an RL config (limitation L11.3, ADR-142)."""

import pytest

from neurodrive.experiment.config import parse_config, resolved, to_reward_params
from neurodrive.experiment.rl_view import run_feedback

FINISH_ONLY = {"finish_only": True, "finish_bonus": 1.0, "crash_penalty": 0.0}


@pytest.mark.parametrize("method", ["reinforce", "actor_critic", "ppo"])
def test_finish_only_reaches_the_reward_and_is_stored_only_when_true(method):
    config = parse_config({"method": method, "budget": {"units": 3}, "reward": FINISH_ONLY})
    params = to_reward_params(config)
    assert params.finish_only and params.finish_bonus == 1.0 and params.crash_penalty == 0.0
    assert resolved(config)["reward"]["finish_only"] is True
    assert run_feedback(resolved(config)).reward.finish_only  # the live view scores with it
    plain = resolved(parse_config({"method": method, "budget": {"units": 3}}))
    assert "finish_only" not in plain["reward"]  # an old run's config stays as it was
    assert to_reward_params(parse_config(plain)).finish_only is False


@pytest.mark.parametrize(
    "change",
    [
        {"finish_bonus": 0.0},  # nothing would ever be paid
        {"crash_penalty": 5.0},  # a fine is not "finish only"
        {"centre_penalty": 0.01},
        {"crash_growth": 0.3},
    ],
)
def test_finish_only_refuses_other_terms(change):
    reward = {**FINISH_ONLY, **change}
    with pytest.raises(ValueError, match="finish_only"):
        parse_config({"method": "ppo", "budget": {"units": 3}, "reward": reward})
