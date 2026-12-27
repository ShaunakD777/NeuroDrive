"""The growing crash fine of the RL learners (limitation L10.2, ADR-136)."""

from dataclasses import replace

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.env.track import load_tracks
from neurodrive.experiment.config import parse_config, resolved, to_ppo_settings
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.experiment.rl_view import run_feedback
from neurodrive.learn.base import LearnerState
from neurodrive.learn.rl.actor_critic import ActorCriticLearner, ActorCriticSettings
from neurodrive.learn.rl.ppo import PPOLearner, PPOSettings
from neurodrive.learn.rl.reinforce import (
    CORRIDOR_SETTINGS,
    CrashGrowth,
    ReinforceLearner,
    ReinforceSettings,
)
from neurodrive.learn.rl.rollout import CorridorEnv, MultiTrackEnv, TrackEnv

ROAD, OTHER = load_tracks(
    ["training/train_tight_01", "training/train_gentle_01"], DEFAULT_TRACKS_DIR
)
LEARNERS = {
    "reinforce": (ReinforceLearner, ReinforceSettings()),
    "actor_critic": (ActorCriticLearner, ActorCriticSettings()),
    "ppo": (PPOLearner, PPOSettings(epochs=1, minibatches=1)),
}


def learner(method: str, growth: CrashGrowth | None, seed: int = 0, cars: int = 3):
    cls, settings = LEARNERS[method]
    env = TrackEnv(ROAD, cars, target_laps=1)
    return cls(replace(settings, crash_growth=growth), env, make_rng(seed))


# ── the maths ───────────────────────────────────────────────────────────────────────────────


def test_the_worked_example_of_the_brief():
    """C = 5, p_g = 0.3, a budget of 10 M environment steps."""
    growth = CrashGrowth(0.3, budget_env_steps=10_000_000)
    fines = [growth.penalty(5.0, steps, 0) for steps in (0, 1_500_000, 3_000_000, 9_000_000)]
    assert fines == [0.0, pytest.approx(2.5), 5.0, 5.0]
    both = CrashGrowth(0.5, budget_env_steps=100, budget_units=10)
    assert both.penalty(4.0, 10, 4) == pytest.approx(3.2)  # max(0.1, 0.4) / 0.5 = 0.8 of C


@pytest.mark.parametrize("share", [0.0, -0.1, 1.5, float("nan")])
def test_a_share_outside_0_to_1_is_refused(share):
    with pytest.raises(ValueError, match="crash_growth"):
        CrashGrowth(share, budget_units=10)


def test_a_growth_without_a_budget_is_refused():
    with pytest.raises(ValueError, match="budget"):
        CrashGrowth(0.3)
    with pytest.raises(ValueError, match="world with a crash fine"):
        ReinforceLearner(
            replace(CORRIDOR_SETTINGS, crash_growth=CrashGrowth(0.3, budget_units=5)),
            CorridorEnv(4),
            make_rng(0),
        )


def test_every_road_of_a_multi_track_world_gets_the_fine():
    env = MultiTrackEnv([ROAD, OTHER], 4)
    env.set_crash_penalty(1.25)
    assert env.reward.crash_penalty == 1.25
    assert [sub.reward.crash_penalty for sub in env.envs] == [1.25, 1.25]
    assert env.reward.progress_scale == 0.1  # nothing else changes


# ── the learners ────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", list(LEARNERS))
def test_each_update_drives_with_the_fine_of_its_budget_share(method):
    """Budget 4 updates, p_g 0.5: the updates start at p 0, 0.25, 0.5 and 0.75."""
    run = learner(method, CrashGrowth(0.5, budget_units=4))
    lines = [run.train_unit().metrics for _ in range(4)]
    assert [m["crash_penalty"] for m in lines] == [0.0, 2.5, 5.0, 5.0]


def test_a_crash_costs_only_the_fine_of_its_update():
    """In update 1 (fine 0) no step reward falls below k * ds; in update 3 (fine 5) a crash
    step costs 5 more than its progress."""
    run = learner("reinforce", CrashGrowth(0.5, budget_units=4), seed=3, cars=6)
    seen = []
    original = run.env.step

    def spy(actions, rng=None):
        feedback = original(actions, rng)
        seen.append((run.env.reward.crash_penalty, feedback.reward.copy(), feedback.terminated))
        return feedback

    run.env.step = spy
    for _ in range(3):
        run.train_unit()
    crashes = {fine: r[t] for fine, r, t in seen if t.any()}
    assert 0.0 in crashes and 5.0 in crashes
    assert np.all(crashes[0.0] > -1.0)  # k * ds of one step is far below 1 in size
    assert np.any(crashes[5.0] < -4.0)


@pytest.mark.parametrize("method", list(LEARNERS))
def test_without_the_option_nothing_changes(method):
    run = learner(method, None)
    metrics = run.train_unit().metrics
    assert "crash_penalty" not in metrics
    assert "env_steps" not in run.state().info
    assert run.env.reward.crash_penalty == 5.0


def test_resuming_in_the_middle_of_the_growth_continues_bit_for_bit():
    growth = CrashGrowth(0.5, budget_units=4)
    whole = learner("ppo", growth)
    expected = [whole.train_unit().metrics for _ in range(3)]
    first = learner("ppo", growth)
    head = [first.train_unit().metrics]
    saved = first.state()
    second = learner("ppo", growth)
    second.restore(LearnerState(arrays=dict(saved.arrays), info=dict(saved.info)))
    tail = [second.train_unit().metrics for _ in range(2)]
    assert head + tail == expected


# ── the config and the view ─────────────────────────────────────────────────────────────────


def test_the_config_option_reaches_the_learner_and_is_stored_only_when_set():
    config = parse_config(
        {"method": "ppo", "budget": {"env_steps": 1000}, "reward": {"crash_growth": 0.3}}
    )
    growth = to_ppo_settings(config).crash_growth
    assert growth == CrashGrowth(0.3, budget_env_steps=1000)
    assert resolved(config)["reward"]["crash_growth"] == 0.3
    plain = resolved(parse_config({"method": "ppo", "budget": {"env_steps": 1000}}))
    assert "crash_growth" not in plain["reward"]  # an old run's config stays as it was
    assert to_ppo_settings(parse_config(plain)).crash_growth is None
    with pytest.raises(ValueError, match="crash_growth needs budget"):
        parse_config(
            {"method": "ppo", "budget": {"wall_clock_s": 60}, "reward": {"crash_growth": 0.3}}
        )
    with pytest.raises(ValueError):
        parse_config({"method": "ppo", "budget": {"units": 3}, "reward": {"crash_growth": 0.0}})


def test_the_view_scores_a_checkpoint_with_the_fine_it_drove_with():
    config = resolved(
        parse_config({"method": "ppo", "budget": {"units": 4}, "reward": {"crash_growth": 0.5}})
    )
    metrics = [{"unit": u, "crash_penalty": c} for u, c in ((1, 0.0), (2, 2.5), (3, 5.0))]
    fines = [run_feedback(config, metrics, unit).reward.crash_penalty for unit in (0, 1, 2, 3)]
    assert fines == [0.0, 0.0, 2.5, 5.0]  # checkpoint 0 drove update 1, as its sigma
    assert run_feedback(config).reward.crash_penalty == 5.0  # no metrics: the full fine
