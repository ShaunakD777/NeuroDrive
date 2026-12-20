"""The config key ``network.blind_inputs`` (limitation L2.1, ADR-111): names checked, passed to
the six learners that keep the weights at 0, refused by the others, and written into a run's
stored config only when it names an input."""

from pathlib import Path

import pytest

from neurodrive.experiment.config import (
    ConfigError,
    load_config,
    parse_config,
    resolved,
    to_actor_critic_settings,
    to_dagger_settings,
    to_ga_settings,
    to_imitation_settings,
    to_ppo_settings,
    to_reinforce_settings,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
CONVERT = {
    "imitation": lambda c: to_imitation_settings(c).blind_inputs,
    "dagger": lambda c: to_dagger_settings(c).imitation.blind_inputs,
    "ga": lambda c: to_ga_settings(c).blind_inputs,
    "reinforce": lambda c: to_reinforce_settings(c).blind_inputs,
    "actor_critic": lambda c: to_actor_critic_settings(c).blind_inputs,
    "ppo": lambda c: to_ppo_settings(c).blind_inputs,
}


def blind(name: str, inputs: list) -> dict:
    data = resolved(load_config(CONFIGS / f"{name}.yaml"))
    data["network"]["blind_inputs"] = inputs
    return data


@pytest.mark.parametrize("name", list(CONVERT))
def test_the_six_learners_get_the_inputs_as_indices(name):
    config = parse_config(blind(name, ["heading_error"]))
    assert CONVERT[name](config) == (6,)
    stored = resolved(config)
    assert stored["network"]["blind_inputs"] == ["heading_error"]
    assert parse_config(stored) == config  # the run folder's config re-creates the run
    assert CONVERT[name](parse_config(blind(name, ["heading_error", "ray_far_left"]))) == (0, 6)


@pytest.mark.parametrize("name", [*CONVERT, "random_search", "es", "neat"])
def test_without_the_key_the_stored_config_is_as_before(name):
    config = load_config(CONFIGS / f"{name}.yaml")
    assert "blind_inputs" not in resolved(config)["network"]
    if name in CONVERT:
        assert CONVERT[name](config) == ()
        assert resolved(parse_config(blind(name, []))) == resolved(config)


@pytest.mark.parametrize(
    ("inputs", "problem"),
    [
        (["compass"], "unknown observation input 'compass'"),
        (["speed", "speed"], "named twice"),
        (
            [
                "ray_far_left",
                "ray_left",
                "ray_centre",
                "ray_right",
                "ray_far_right",
                "speed",
                "heading_error",
            ],
            "could not see anything",
        ),
    ],
)
def test_bad_names_are_refused(inputs, problem):
    with pytest.raises(ConfigError) as err:
        parse_config(blind("ga", inputs))
    assert any(p.startswith("network.blind_inputs") and problem in p for p in err.value.problems)


@pytest.mark.parametrize(("name", "who"), [("random_search", "random search"), ("es", "ES")])
def test_methods_that_do_not_keep_the_weights_refuse_it(name, who):
    with pytest.raises(ConfigError) as err:
        parse_config(blind(name, ["heading_error"]))
    assert any(f"not supported by {who}" in p for p in err.value.problems), err.value


def test_neat_has_no_such_key():
    with pytest.raises(ConfigError) as err:
        parse_config(blind("neat", ["heading_error"]))
    assert any("network.blind_inputs: unknown field" in p for p in err.value.problems), err.value
