"""The shrinking noise of the RL learners (limitation L10.1a, ADR-133)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.learn.rl.actor_critic import CORRIDOR_AC_SETTINGS, ActorCriticLearner
from neurodrive.learn.rl.ppo import CORRIDOR_PPO_SETTINGS, PPOLearner
from neurodrive.learn.rl.reinforce import (
    CORRIDOR_SETTINGS,
    NoiseShrink,
    ReinforceLearner,
    std_range,
)
from neurodrive.learn.rl.rollout import CorridorEnv

LEARNERS = {
    "reinforce": (ReinforceLearner, CORRIDOR_SETTINGS),
    "actor_critic": (ActorCriticLearner, CORRIDOR_AC_SETTINGS),
    "ppo": (PPOLearner, CORRIDOR_PPO_SETTINGS),
}


def learner(method: str, seed: int = 0, shrink: NoiseShrink | None = None, **changes):
    cls, settings = LEARNERS[method]
    return cls(replace(settings, shrink=shrink, **changes), CorridorEnv(8), make_rng(seed))


# ── the maths ───────────────────────────────────────────────────────────────────────────────


def test_the_worked_example_of_the_brief():
    """sigma_max 1, sigma_min 0.05, sigma_end 0.01, p1 0.5, p2 0.9."""
    shrink = NoiseShrink(budget_env_steps=10_000_000)
    at = {p: std_range(0.05, 1.0, shrink, p) for p in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)}
    assert at[0.0] == at[0.5] == (0.05, 1.0)  # exactly the fixed range until p1
    assert at[0.6][1] == pytest.approx(0.316228, abs=1e-6) and at[0.6][0] == 0.05
    assert at[0.7] == (0.05, pytest.approx(0.1))
    assert at[0.8][0] == at[0.8][1] == pytest.approx(0.031623, abs=1e-6)  # floor = ceiling
    assert at[0.9] == at[1.0] == (0.01, 0.01)
    # where the ceiling meets the old floor: 0.5 + 0.4 ln 0.05 / ln 0.01 = 0.7602
    meet = 0.5 + 0.4 * math.log(0.05) / math.log(0.01)
    assert std_range(0.05, 1.0, shrink, meet)[1] == pytest.approx(0.05)
    assert std_range(0.05, 1.0, None, 0.95) == (0.05, 1.0)


def test_the_ceiling_never_rises_and_the_floor_never_passes_it():
    shrink = NoiseShrink(start=0.2, end=0.7, final_std=0.02, budget_units=50)
    ranges = [std_range(0.05, 1.0, shrink, u / 50) for u in range(51)]
    ceilings = [c for _, c in ranges]
    assert all(a >= b for a, b in zip(ceilings, ceilings[1:], strict=False))
    assert all(f <= c for f, c in ranges)


def test_progress_is_the_larger_share_of_the_limits_given():
    both = NoiseShrink(budget_env_steps=10_000_000, budget_units=300)
    assert both.progress(6_000_000, 150) == 0.6  # the Brief's example: max(0.5, 0.6)
    assert both.progress(1_000_000, 240) == 0.8
    assert NoiseShrink(budget_units=10).progress(123_456, 3) == 0.3
    assert NoiseShrink(budget_env_steps=1000).progress(250, 99) == 0.25


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"start": 0.9, "end": 0.5}, "start < end"),
        ({"start": 0.5, "end": 0.5}, "start < end"),
        ({"end": 1.5}, "start < end"),
        ({"final_std": 0.0}, "final_std"),
        ({"budget_units": None}, "budget"),
        ({"budget_units": 0}, "budget"),
    ],
)
def test_bad_shrinks_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        NoiseShrink(**{"budget_units": 10, **changes})


def test_a_final_std_above_the_ceiling_is_refused():
    with pytest.raises(ValueError, match="above max_std"):
        replace(CORRIDOR_SETTINGS, max_std=0.5, shrink=NoiseShrink(final_std=0.6, budget_units=4))


# ── the learners ────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", LEARNERS)
def test_before_the_shrink_starts_a_run_is_the_same_bit_for_bit(method):
    """A shrink that starts after these units changes nothing but the extra key."""
    plain = learner(method, 3)
    shrunk = learner(method, 3, NoiseShrink(start=0.5, end=1.0, budget_units=10))
    for _ in range(5):  # p = 0.0 ... 0.4 before each update
        a, b = plain.train_unit(), shrunk.train_unit()
        assert b.metrics.pop("std_range") == [plain.settings.min_std, plain.settings.max_std]
        assert a.metrics == b.metrics and a.extra == b.extra
    assert np.array_equal(plain.policy.flatten(), shrunk.policy.flatten())
    assert "std_range" not in a.metrics
    state_a, state_b = plain.state(), shrunk.state()
    assert "env_steps" not in state_a.info
    assert state_b.info.pop("env_steps") == shrunk.env_steps == plain.env_steps > 0
    assert state_a.info == state_b.info


@pytest.mark.parametrize("method", LEARNERS)
def test_the_noise_that_drives_stays_inside_the_shrinking_range(method):
    shrink = NoiseShrink(start=0.0, end=0.5, final_std=0.01, budget_units=6)
    learn = learner(method, 1, shrink, initial_std=1.0)
    stds, ranges = [], []
    for u in range(6):
        m = learn.train_unit().metrics
        floor, ceiling = std_range(0.05, 1.0, shrink, u / 6)
        assert m["std_range"] == [floor, ceiling]
        assert all(floor * (1 - 1e-12) <= s <= ceiling * (1 + 1e-12) for s in m["std"])
        assert all(floor * (1 - 1e-12) <= s <= ceiling * (1 + 1e-12) for s in m["next_std"])
        stds.append(m["std"])
        ranges.append(m["std_range"])
    assert stds[0] == [1.0]  # p = 0: the starting sigma is allowed
    assert ranges[3] == [0.01, 0.01] and stds[3] == pytest.approx([0.01])  # p = 0.5 = end
    assert stds[5] == pytest.approx([0.01])


def test_resuming_in_the_middle_of_the_shrink_continues_bit_for_bit():
    shrink = NoiseShrink(start=0.2, end=0.8, budget_env_steps=4000)
    straight = learner("ppo", 6, shrink)
    lines = [straight.train_unit().metrics for _ in range(6)]
    first = learner("ppo", 6, shrink)
    for _ in range(3):
        first.train_unit()
    second = learner("ppo", 6, shrink)
    second.restore(first.state())
    assert second.env_steps == first.env_steps
    assert [second.train_unit().metrics for _ in range(3)] == lines[3:]
    assert np.array_equal(second.policy.flatten(), straight.policy.flatten())
    ceilings = [m["std_range"][1] for m in lines]
    assert ceilings[0] == 1.0 and ceilings[-1] < 1.0  # the shrink started inside these units
