"""``policy.squash`` in RL configs (limitation L10.6, ADR-135)."""

from pathlib import Path

import pytest

from neurodrive.experiment.config import (
    ConfigError,
    load_config,
    parse_config,
    resolved,
    to_actor_critic_settings,
    to_ppo_settings,
    to_reinforce_settings,
)

REPO = Path(__file__).resolve().parents[2]
METHODS = ("reinforce", "actor_critic", "ppo")
TO_SETTINGS = {
    "reinforce": to_reinforce_settings,
    "actor_critic": to_actor_critic_settings,
    "ppo": to_ppo_settings,
}


def data(method: str = "ppo", **policy) -> dict:
    return {"method": method, "policy": policy, "budget": {"units": 3}}


@pytest.mark.parametrize("method", METHODS)
def test_off_by_default_and_not_written_when_off(method):
    config = parse_config(data(method))
    assert config.policy.squash is False
    assert TO_SETTINGS[method](config).squash is False
    assert "squash" not in resolved(config)["policy"]  # a run folder stores what it stored before
    assert "squash" not in resolved(parse_config(data(method, squash=False)))["policy"]
    assert load_config(REPO / "configs" / f"{method}.yaml").policy.squash is False


@pytest.mark.parametrize("method", METHODS)
def test_squash_reaches_the_learner_and_reads_back(method):
    config = parse_config(data(method, squash=True))
    assert TO_SETTINGS[method](config).squash is True
    again = parse_config(resolved(config))
    assert resolved(again)["policy"]["squash"] is True
    assert TO_SETTINGS[method](again) == TO_SETTINGS[method](config)


def test_squash_needs_a_tanh_output_layer():
    bad = {**data("ppo", squash=True), "network": {"output_activation": "linear"}}
    with pytest.raises(ConfigError, match="output_activation tanh"):
        parse_config(bad)
