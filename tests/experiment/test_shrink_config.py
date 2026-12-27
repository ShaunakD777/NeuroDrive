"""``policy.shrink`` in RL configs (limitation L10.1a, ADR-133)."""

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
from neurodrive.learn.rl.reinforce import NoiseShrink

REPO = Path(__file__).resolve().parents[2]
METHODS = ("reinforce", "actor_critic", "ppo")
TO_SETTINGS = {
    "reinforce": to_reinforce_settings,
    "actor_critic": to_actor_critic_settings,
    "ppo": to_ppo_settings,
}
SHRINK = {"start": 0.5, "end": 0.9, "final_std": 0.01}


def data(method: str = "ppo", shrink=None, budget=None) -> dict:
    policy = {} if shrink is None else {"shrink": shrink}
    return {"method": method, "policy": policy, "budget": budget or {"units": 3}}


@pytest.mark.parametrize("method", METHODS)
def test_off_by_default_and_not_written_when_off(method):
    config = parse_config(data(method))
    assert config.policy.shrink is None
    assert TO_SETTINGS[method](config).shrink is None
    assert "shrink" not in resolved(config)["policy"]  # a run folder stores what it stored before
    shipped = load_config(REPO / "configs" / f"{method}.yaml")
    assert shipped.policy.shrink is None


@pytest.mark.parametrize("method", METHODS)
def test_the_shrink_reaches_the_learner_with_the_run_budget(method):
    budget = {"units": None, "env_steps": 10_000_000}
    config = parse_config(data(method, SHRINK, budget))
    assert TO_SETTINGS[method](config).shrink == NoiseShrink(
        start=0.5, end=0.9, final_std=0.01, budget_env_steps=10_000_000, budget_units=None
    )
    again = parse_config(resolved(config))  # the run folder's config.yaml reads back the same
    assert resolved(again)["policy"]["shrink"] == SHRINK
    assert TO_SETTINGS[method](again) == TO_SETTINGS[method](config)


def test_units_override_the_budget_the_shrink_measures():
    config = parse_config(data("ppo", {"start": 0.0, "end": 1.0}), units=40)
    shrink = to_ppo_settings(config).shrink
    assert shrink is not None and shrink.budget_units == 40 and shrink.final_std == 0.01


@pytest.mark.parametrize(
    ("shrink", "budget", "message"),
    [
        (SHRINK, {"wall_clock_s": 60.0}, "clock is not repeatable"),
        ({"start": 0.9, "end": 0.5}, None, "start < end"),
        ({"start": 1.0}, None, "start"),
        ({"final_std": 2.0}, None, "above max_std"),
        ({"final_std": 0.0}, None, "final_std"),
        ({"sigma_end": 0.01}, None, "sigma_end"),
    ],
)
def test_bad_shrinks_are_refused(shrink, budget, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(data("ppo", shrink, budget))
