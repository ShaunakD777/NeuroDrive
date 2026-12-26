"""The finishing bonus in an RL config (limitation L10.4, ADR-137)."""

import pytest

from neurodrive.experiment.config import parse_config, resolved, to_reward_params
from neurodrive.experiment.rl_view import run_feedback


@pytest.mark.parametrize("method", ["reinforce", "actor_critic", "ppo"])
def test_the_bonus_reaches_the_reward_and_is_stored_only_when_above_0(method):
    config = parse_config(
        {"method": method, "budget": {"units": 3}, "reward": {"finish_bonus": 1.0}}
    )
    assert to_reward_params(config).finish_bonus == 1.0
    assert resolved(config)["reward"]["finish_bonus"] == 1.0
    assert run_feedback(resolved(config)).reward.finish_bonus == 1.0  # the live view scores it
    plain = resolved(parse_config({"method": method, "budget": {"units": 3}}))
    assert "finish_bonus" not in plain["reward"]  # an old run's config stays as it was
    assert to_reward_params(parse_config(plain)).finish_bonus == 0.0
    with pytest.raises(ValueError):
        parse_config({"method": method, "budget": {"units": 3}, "reward": {"finish_bonus": -1}})
