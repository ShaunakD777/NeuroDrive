"""Tests for RL runs (task 10.7b, ADR-085): REINFORCE, the actor-critic and PPO from a config.

The configs and their defaults, the config route against the check scripts' direct construction
(bit for bit, so the 10.5-10.7 numbers describe what ``nd train`` makes), the reward section, a
short run folder, an exact resume through ``nd resume``, determinism, and the command line."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.core.rng import make_rng
from neurodrive.env.track import Track
from neurodrive.experiment.config import (
    ActorCriticRunConfig,
    ConfigError,
    PPORunConfig,
    ReinforceRunConfig,
    load_config,
    parse_config,
    resolved,
    to_actor_critic_settings,
    to_ppo_settings,
    to_reinforce_settings,
)
from neurodrive.experiment.runner import (
    learner_from_config,
    rl_env,
    sweep_seeds,
    train_ppo_run,
    train_rl_run,
)
from neurodrive.experiment.store import RunStore
from neurodrive.learn.rl.actor_critic import ActorCriticLearner, ActorCriticSettings
from neurodrive.learn.rl.ppo import PPOLearner, PPOSettings
from neurodrive.learn.rl.reinforce import ReinforceLearner, ReinforceSettings
from neurodrive.learn.rl.rollout import TrackEnv

REPO = Path(__file__).resolve().parents[2]
ADAM_DEFAULTS = {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}  # written out by the config
METHODS = ("reinforce", "actor_critic", "ppo")
LEARNERS = {"reinforce": ReinforceLearner, "actor_critic": ActorCriticLearner, "ppo": PPOLearner}
DEFAULTS = {
    "reinforce": replace(ReinforceSettings(), optimizer_settings=ADAM_DEFAULTS),
    "actor_critic": replace(
        ActorCriticSettings(),
        optimizer_settings=ADAM_DEFAULTS,
        critic_optimizer_settings=ADAM_DEFAULTS,
    ),
    "ppo": replace(
        PPOSettings(), optimizer_settings=ADAM_DEFAULTS, critic_optimizer_settings=ADAM_DEFAULTS
    ),
}
TO_SETTINGS = {
    "reinforce": to_reinforce_settings,
    "actor_critic": to_actor_critic_settings,
    "ppo": to_ppo_settings,
}
runner = CliRunner()


def config_data(method: str = "ppo", **overrides) -> dict:
    """A small RL config: 3 cars, 1 lap, 3 updates, exams off."""
    data = {
        "method": method,
        "tag": "small",
        "environment": {"cars": 3, "target_laps": 1},
        "budget": {"units": 3},
        "exams": False,
    }
    return {**data, **overrides}


def metrics_of(store: RunStore) -> list[dict]:
    return [{k: v for k, v in m.items() if k != "wall_clock_s"} for m in store.read_metrics()]


# ── the config ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", METHODS)
def test_the_shipped_config_is_the_checks_settings(method):
    config = load_config(REPO / "configs" / f"{method}.yaml")
    assert config.method == method and config.budget.units == 300 and config.exams
    # the learner's defaults, which the 10.5-10.7 checks ran (ADR-085, D4A)
    assert TO_SETTINGS[method](config) == DEFAULTS[method]
    env = config.environment
    assert (env.track, env.cars, env.target_laps) == ("train_loop_01", 20, 2)
    assert (env.start_lateral, env.start_heading) == (1.0, 0.1)
    assert (config.reward.progress_scale, config.reward.crash_penalty) == (0.1, 5.0)
    assert config.reward.centre_penalty == 0.0  # reward v1; Study S9 switches it on (ADR-087)
    assert load_config(REPO / "configs" / f"{method}.yaml", units=7).budget.units == 7


@pytest.mark.parametrize("method", METHODS)
def test_an_rl_config_gets_its_defaults(method):
    config = parse_config({"method": method, "budget": {"units": 2}})
    assert TO_SETTINGS[method](config) == DEFAULTS[method]
    assert parse_config(resolved(config)) == config  # the run folder's config re-creates it


def test_the_sections_belong_to_their_methods():
    kinds = [type(parse_config(config_data(m))) for m in METHODS]
    assert kinds == [ReinforceRunConfig, ActorCriticRunConfig, PPORunConfig]
    assert "critic" not in resolved(parse_config(config_data("reinforce")))
    assert "ppo" not in resolved(parse_config(config_data("actor_critic")))
    assert {"critic", "ppo"} <= set(resolved(parse_config(config_data("ppo"))))


@pytest.mark.slow  # the Monza world's wall lists take a few seconds to build
def test_every_setting_reaches_the_learner():
    config = parse_config(
        config_data(
            network={"layer_sizes": [7, 8, 2], "init_scheme": "uniform"},
            environment={
                "track": "monza_cw",
                "cars": 5,
                "target_laps": 3,
                "start_lateral": 0.5,
                "start_heading": 0.2,
            },
            reward={"progress_scale": 0.2, "crash_penalty": 1.0, "centre_penalty": 0.03},
            policy={"initial_std": 0.3, "learn_std": False, "min_std": 0.1, "max_std": 0.6},
            returns={"gamma": 0.9},
            optimizer={"name": "momentum", "learning_rate": 0.01, "beta": 0.5},
            critic={
                "layer_sizes": [7, 4, 1],
                "init_scheme": "zeros",
                "steps": 3,
                "optimizer": {"name": "sgd", "learning_rate": 0.02},
            },
            ppo={
                "gae_lambda": 0.9,
                "clip_epsilon": 0.1,
                "epochs": 2,
                "minibatches": 4,
                "entropy_coef": 0.01,
                "normalize_advantages": False,
            },
        )
    )
    s = to_ppo_settings(config)
    assert s.spec.layer_sizes == (7, 8, 2) and s.init_scheme == "uniform"
    assert (s.initial_std, s.learn_std, s.min_std, s.max_std, s.gamma) == (
        0.3,
        False,
        0.1,
        0.6,
        0.9,
    )
    assert (s.optimizer, s.learning_rate, s.optimizer_settings) == ("momentum", 0.01, {"beta": 0.5})
    assert s.critic_spec.layer_sizes == (7, 4, 1) and s.critic_init == "zeros"
    assert (s.critic_steps, s.critic_optimizer, s.critic_learning_rate) == (3, "sgd", 0.02)
    assert (s.gae_lambda, s.clip_epsilon, s.epochs, s.minibatches) == (0.9, 0.1, 2, 4)
    assert (s.entropy_coef, s.normalize_advantages) == (0.01, False)
    env = rl_env(config)
    assert (env.track.name, env.n, env.lateral_m, env.heading_rad) == (
        "monza_cw",
        5,
        0.5,
        0.2,
    )
    assert env.world.config.target_laps == 3
    assert (env.reward.progress_scale, env.reward.crash_penalty) == (0.2, 1.0)
    assert env.reward.centre_penalty == 0.03
    weighting = parse_config(config_data("reinforce", returns={"weighting": "episode"}))
    assert to_reinforce_settings(weighting).weighting == "episode"


@pytest.mark.parametrize(
    "method, change, message",
    [
        ("ppo", {"environment": {"track": "hairpins_01"}}, "held-out track"),
        ("ppo", {"environment": {"cars": 0}}, "environment.cars"),
        ("ppo", {"policy": {"min_std": 0.6}}, "need min_std <= initial_std <= max_std"),
        ("ppo", {"policy": {"max_std": 0.0}}, "policy.max_std"),
        ("ppo", {"returns": {"gamma": 1.5}}, "returns.gamma"),
        ("ppo", {"returns": {"weighting": "episode"}}, "unknown field"),
        ("reinforce", {"returns": {"weighting": "baseline"}}, "unknown weighting 'baseline'"),
        ("reinforce", {"critic": {"steps": 3}}, "critic: unknown field"),
        ("actor_critic", {"ppo": {"epochs": 3}}, "ppo: unknown field"),
        ("ppo", {"critic": {"layer_sizes": [7, 4, 2]}}, "a critic needs 7 inputs first and 1"),
        (
            "ppo",
            {"critic": {"optimizer": {"name": "adam", "learning_rate": -1}}},
            "critic.optimizer.learning_rate",
        ),
        ("ppo", {"ppo": {"clip_epsilon": 0.0}}, "ppo.clip_epsilon"),
        ("ppo", {"ppo": {"gae_lambda": 1.1}}, "ppo.gae_lambda"),
        ("ppo", {"reward": {"progress_scale": 0.0}}, "reward.progress_scale"),
        ("ppo", {"reward": {"crash_penalty": -1.0}}, "reward.crash_penalty"),
        ("ppo", {"reward": {"centre_penalty": -0.1}}, "reward.centre_penalty"),
        ("ppo", {"network": {"layer_sizes": [7, 4, 1]}}, "a driving network needs"),
        ("ppo", {"budget": {}}, "give at least one of"),
    ],
)
def test_bad_rl_configs_are_refused(method, change, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(config_data(method, **change))


def test_units_are_updates_and_epochs_are_refused():
    with pytest.raises(ConfigError, match="--epochs is for toy and imitation configs"):
        parse_config(config_data(), epochs=3)
    assert parse_config(config_data(), units=9).budget.units == 9


# ── the config route is the checks' route ───────────────────────────────────────────────────


@pytest.mark.slow
@pytest.mark.parametrize("method", METHODS)
def test_the_config_route_equals_the_check_scripts_construction(method):
    """``scripts/check_<method>.py`` built the learner from the default settings and
    ``TrackEnv(track, 20)``; the shipped config, read and resolved, must drive and learn bit for
    bit the same, so the 10.5-10.7 check numbers describe ``nd train``'s runs."""
    track = Track.from_json(REPO / "tracks" / "train_loop_01.json")
    plain = {
        "reinforce": ReinforceSettings,
        "actor_critic": ActorCriticSettings,
        "ppo": PPOSettings,
    }[method]
    direct = LEARNERS[method](plain(), TrackEnv(track, 20), make_rng(3))
    config = load_config(REPO / "configs" / f"{method}.yaml", seed=3)
    routed = learner_from_config(resolved(config))
    assert type(routed) is LEARNERS[method]
    for _ in range(2):
        a, b = direct.train_unit(), routed.train_unit()
        assert a.metrics == b.metrics and a.extra == b.extra and a.env_steps == b.env_steps
        assert a.arrays.keys() == b.arrays.keys()
        for name in a.arrays:
            assert all(np.array_equal(a.arrays[name][k], b.arrays[name][k]) for k in a.arrays[name])
        assert direct.current_networks()[0].equals(routed.current_networks()[0])
    sa, sb = direct.state(), routed.state()
    assert sa.info == sb.info
    assert all(np.array_equal(sa.arrays[k], sb.arrays[k]) for k in sa.arrays)


def test_the_reward_section_reaches_the_world():
    """k = 0.2 instead of 0.1 (no crash penalty in either) doubles every return of the first
    rollout: the same seed draws the same starts and actions, only the reward differs."""
    returns = []
    for k in (0.1, 0.2):
        config = parse_config(config_data(reward={"progress_scale": k, "crash_penalty": 0.0}))
        result = learner_from_config(resolved(config)).train_unit()
        returns.append(np.array(result.extra["episodes"]["returns"]))
    assert np.all(returns[0] != 0.0)
    np.testing.assert_allclose(returns[1], 2.0 * returns[0], rtol=1e-12)


def test_the_centring_penalty_reaches_the_world_and_old_run_folders_read_as_before():
    """The same seed drives the same first rollout, so b > 0 can only lower its returns; a config
    without the field (every run folder before task 10.9) means b = 0."""
    returns = {}
    for b in (None, 0.0, 0.01):
        reward = {} if b is None else {"centre_penalty": b}
        data = resolved(parse_config(config_data(reward=reward)))
        if b is None:
            del data["reward"]["centre_penalty"]  # as an older folder's config.yaml
        result = learner_from_config(data).train_unit()
        returns[b] = np.array(result.extra["episodes"]["returns"])
    assert np.array_equal(returns[None], returns[0.0])
    assert np.all(returns[0.01] < returns[0.0])


# ── a short run ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_a_short_ppo_run_writes_its_folder_with_exams(tmp_path):
    result = train_ppo_run(parse_config(config_data(exams=True, budget={"units": 2})), tmp_path)
    store = result.store
    assert result.status == "completed" and result.units_done == 2
    assert store.path.name.endswith("-ppo-small")
    metrics, lines = store.read_metrics(), store.read_extra_lines("episodes")
    assert [m["unit"] for m in metrics] == [1, 2] == [line["unit"] for line in lines]
    assert all(len(line["returns"]) == 3 for line in lines)
    means = [float(np.mean(line["returns"])) for line in lines]
    assert means == [m["mean_return"] for m in metrics]
    assert result.best_return == max(m["mean_return"] for m in metrics)
    assert result.last_return == metrics[-1]["mean_return"]
    assert store.unit_array_names() == ["critic"]
    # units 0, 1 (the first update is a new best) and 2 (the last), each with an exam card
    assert store.checkpoint_units() == [0, 1, 2] == store.exam_units()
    # the checkpoint is the mean network that drove the update: units 0 and 1 hold the same
    assert store.load_checkpoint(0).equals(store.load_checkpoint(1))
    assert not store.load_checkpoint(1).equals(store.load_checkpoint(2))
    learner = learner_from_config(store.read_config())
    assert isinstance(learner, PPOLearner) and learner.env.n == 3


@pytest.mark.slow
@pytest.mark.parametrize("method", METHODS)
def test_a_failed_run_resumes_exactly_through_nd_resume(method, tmp_path, monkeypatch):
    config = parse_config(config_data(method, budget={"units": 4}))
    reference = train_rl_run(config, tmp_path / "a").store
    cls = LEARNERS[method]
    original = cls.train_unit

    def fails_in_update_3(self):
        if self.units == 2:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(cls, "train_unit", fails_in_update_3)
    with pytest.raises(RuntimeError):
        train_rl_run(config, tmp_path / "b")
    monkeypatch.undo()
    (folder,) = [p for p in (tmp_path / "b").iterdir() if p.is_dir()]
    store = RunStore.open(folder)
    assert store.read_meta()["status"] == "failed" and len(store.read_metrics()) == 2
    # a line that a kill left behind after the saved state must be cut away on resume
    store.append_extra_line("episodes", {"unit": 3, "returns": [9.9]})
    answer = runner.invoke(app, ["resume", "--run", str(folder)])
    assert answer.exit_code == 0, answer.output
    assert "status: completed after 4 units (2 were kept)" in answer.output
    assert "best mean return:" in answer.output
    assert metrics_of(store) == metrics_of(reference)
    assert store.read_extra_lines("episodes") == reference.read_extra_lines("episodes")
    assert store.unit_array_names() == reference.unit_array_names()
    assert store.checkpoint_units() == reference.checkpoint_units()
    for unit in store.checkpoint_units():
        assert store.load_checkpoint(unit).equals(reference.load_checkpoint(unit))
    (state_a, _), (state_b, _) = store.load_state(), reference.load_state()
    assert state_a.info == state_b.info
    assert all(np.array_equal(state_a.arrays[k], state_b.arrays[k]) for k in state_b.arrays)


@pytest.mark.slow
def test_the_same_config_twice_gives_the_same_run(tmp_path):
    config = parse_config(config_data())
    a = train_rl_run(config, tmp_path / "a").store
    b = train_rl_run(config, tmp_path / "b").store
    assert metrics_of(a) == metrics_of(b)
    assert a.read_extra_lines("episodes") == b.read_extra_lines("episodes")
    other = train_rl_run(parse_config(config_data(seed=1)), tmp_path / "c").store
    assert other.read_extra_lines("episodes") != a.read_extra_lines("episodes")


# ── the command line ────────────────────────────────────────────────────────────────────────


def test_nd_train_and_sweep(tmp_path):
    config_file = tmp_path / "small.yaml"
    config_file.write_text(yaml.safe_dump(config_data("reinforce")), encoding="utf-8")
    answer = runner.invoke(
        app,
        ["train", "--config", str(config_file), "--units", "2", "--runs-dir", str(tmp_path / "r")],
    )
    assert answer.exit_code == 0, answer.output
    assert "-reinforce-small" in answer.output
    assert "status: completed after 2 updates" in answer.output
    assert "best mean return:" in answer.output
    refused = runner.invoke(app, ["train", "--config", str(config_file), "--epochs", "2"])
    assert refused.exit_code == 2 and "--epochs is for toy and imitation" in refused.output
    sweep = runner.invoke(
        app,
        ["sweep", "--config", str(config_file), "--seeds", "0-1", "--units", "1"]
        + ["--runs-dir", str(tmp_path / "s")],
    )
    assert sweep.exit_code == 0, sweep.output
    assert "-reinforce-small" in sweep.output and "best mean return: median" in sweep.output


@pytest.mark.parametrize("method", METHODS)
def test_a_sweep_tags_every_seed_and_trains_its_method(method, tmp_path):
    config = parse_config(config_data(method, budget={"units": 1}))
    _, results = sweep_seeds(config, [0, 1], tmp_path)
    assert [r.store.read_config()["tag"] for r in results] == ["small-s0", "small-s1"]
    assert [r.store.read_meta()["method"] for r in results] == [method, method]
    assert all(len(r.store.read_extra_lines("episodes")) == 1 for r in results)
