"""PPO's critic warm-up in a config and a run (limitation L11.2, ADR-141)."""

from pathlib import Path

import numpy as np
import pytest

from neurodrive.experiment.config import load_config, parse_config, resolved, to_ppo_settings
from neurodrive.experiment.runner import train_ppo_run

REPO = Path(__file__).resolve().parents[2]


def config_data(k: int | None = 2) -> dict:
    """A small PPO config: 2 cars, 3 updates of 2 epochs, exams off."""
    ppo: dict = {"epochs": 2, "minibatches": 4}
    if k is not None:
        ppo["critic_warmup"] = k
    return {
        "method": "ppo",
        "tag": "warm",
        "environment": {"cars": 2},
        "ppo": ppo,
        "budget": {"units": 3},
        "exams": False,
    }


def test_the_option_reaches_the_settings_and_is_stored_only_when_above_0() -> None:
    assert to_ppo_settings(parse_config(config_data(2))).critic_warmup == 2
    assert resolved(parse_config(config_data(2)))["ppo"]["critic_warmup"] == 2
    for k in (None, 0):  # an old run's config stays as it was
        plain = resolved(parse_config(config_data(k)))
        assert "critic_warmup" not in plain["ppo"]
        assert to_ppo_settings(parse_config(plain)).critic_warmup == 0
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError):
            parse_config(config_data(bad))  # type: ignore[arg-type]
    with pytest.raises(ValueError):  # only PPO warms its critic
        parse_config(
            {"method": "actor_critic", "budget": {"units": 1}, "ppo": {"critic_warmup": 2}}
        )


def test_the_shipped_fine_tuning_configs_leave_it_off() -> None:
    for name in ("ppo_finetune", "ppo_evolved"):
        config = load_config(REPO / "configs" / f"{name}.yaml")
        assert config.ppo.critic_warmup == 0
        assert "critic_warmup" not in resolved(config)["ppo"]


def test_a_run_keeps_its_first_checkpoints_and_says_so(tmp_path) -> None:
    store = train_ppo_run(parse_config(config_data(2)), tmp_path).store
    assert store.read_config()["ppo"]["critic_warmup"] == 2
    assert [m["actor_frozen"] for m in store.read_metrics()] == [True, True, False]
    assert [m["step_norm"] == 0.0 for m in store.read_metrics()] == [True, True, False]
    zero = store.load_checkpoint(0).flatten()
    for unit in (1, 2):  # the networks that drove the frozen updates: still the start network
        if (store.path / "checkpoints" / f"unit_{unit}.npz").is_file():
            assert np.array_equal(store.load_checkpoint(unit).flatten(), zero)
