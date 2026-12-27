"""Tests for env/feedback.py: the step reward r = 0.1 ds - 5 crashed and the ending flags."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurodrive.env.experts import ScriptedExpert
from neurodrive.env.feedback import (
    REWARD_V1,
    RewardParams,
    StepFeedback,
    step_feedback,
    step_with_feedback,
)
from neurodrive.env.track import Track
from neurodrive.env.world import Status, World, WorldConfig
from neurodrive.experiment.exam import exam_starts

TRACK_FILE = Path(__file__).resolve().parents[2] / "tracks" / "train_loop_01.json"


@pytest.fixture(scope="module")
def loop() -> Track:
    return Track.from_json(TRACK_FILE)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def steady(world: World, speed: float):
    """Steer back towards the centreline and hold a speed (the rule of tests/env/test_world.py)."""
    h = wrap(world.cars.psi - world.road_heading)
    steer = np.clip(1.5 * h + 0.15 * world.lateral_offset, -1.0, 1.0)
    throttle = np.clip((speed - world.cars.v) * 0.5, -1.0, 1.0)
    return steer, throttle


def drive_to_end(world: World, policy, max_steps: int = 20000):
    """Step until every car has stopped; return the per-step feedback arrays, shape (T, N)."""
    rewards, terminated, truncated = [], [], []
    for _ in range(max_steps):
        if world.done:
            break
        fb = step_with_feedback(world, *policy(world))
        rewards.append(fb.reward)
        terminated.append(fb.terminated)
        truncated.append(fb.truncated)
    assert world.done
    return np.array(rewards), np.array(terminated), np.array(truncated)


# ── the formula, on the Brief's worked example ──────────────────────────────────────────────


def test_brief_worked_example_reward_and_flags():
    # Four cars after one step: driving on at 0.667 m/step, crashing after 0.5 m, timed out after
    # 0.3 m, and one that had already crashed before this step.
    world = SimpleNamespace(
        n=4,
        last_ds=np.array([0.667, 0.5, 0.3, 0.0]),
        running=np.array([True, False, False, False]),
        status=np.array(
            [Status.RUNNING, Status.CRASHED, Status.TIMEOUT, Status.CRASHED], dtype=np.int8
        ),
    )
    fb = step_feedback(world, was_running=[True, True, True, False])
    assert fb.reward == pytest.approx([0.0667, -4.95, 0.03, 0.0])
    assert list(fb.terminated) == [False, True, False, False]
    assert list(fb.truncated) == [False, False, True, False]


def test_reward_is_a_tenth_of_the_progress_while_driving(loop):
    world = World(loop)
    world.reset(s0=20.0, speed=20.0)
    for _ in range(15):
        fb = step_with_feedback(world, *steady(world, 20.0))
        assert fb.reward[0] == pytest.approx(0.1 * world.last_ds[0], abs=1e-15)
        assert not fb.terminated[0] and not fb.truncated[0]
    assert fb.reward[0] == pytest.approx(0.1 * 20.0 / 30.0, abs=0.002)  # 0.0667 at 20 m/s


def test_driving_backwards_gives_a_negative_reward(loop):
    world = World(loop)
    world.reset(s0=20.0, heading_offset=np.pi, speed=5.0)
    fb = step_with_feedback(world, 0.0, 0.5)
    assert world.last_ds[0] < 0.0
    assert fb.reward[0] == pytest.approx(0.1 * world.last_ds[0]) and fb.reward[0] < 0.0


# ── each ending raises its flag once ────────────────────────────────────────────────────────


def test_crash_step_pays_the_penalty_once_then_nothing(loop):
    world = World(loop)
    world.reset(speed=8.0)
    rewards, terminated, truncated = drive_to_end(world, lambda w: (1.0, 0.3))
    assert world.status[0] == Status.CRASHED
    last = len(rewards) - 1
    assert rewards[last, 0] == pytest.approx(0.1 * world.last_ds[0] - 5.0)
    assert np.flatnonzero(terminated[:, 0]).tolist() == [last]
    assert not truncated.any()
    assert (rewards[:last, 0] > -1.0).all()  # the penalty only on the crash step
    after = step_with_feedback(world, 0.0, 1.0)  # a crashed car earns nothing and no new flag
    assert after.reward[0] == 0.0 and not after.terminated[0] and not after.truncated[0]


def test_finish_is_terminated_without_a_penalty(loop):
    world = World(loop, WorldConfig(target_laps=1, time_limit=120.0))
    world.reset()
    rewards, terminated, truncated = drive_to_end(world, lambda w: steady(w, 10.0))
    assert world.status[0] == Status.FINISHED
    assert np.flatnonzero(terminated[:, 0]).tolist() == [len(rewards) - 1]
    assert not truncated.any()
    assert rewards[:, 0].sum() == pytest.approx(0.1 * world.progress[0], abs=1e-9)


def test_stall_is_terminated_without_a_penalty(loop):
    world = World(loop)
    world.reset()
    rewards, terminated, truncated = drive_to_end(world, lambda w: (0.0, 0.0))
    assert world.status[0] == Status.STALLED
    assert len(rewards) == 60  # the 2 s grace period
    assert np.flatnonzero(terminated[:, 0]).tolist() == [59]
    assert not truncated.any() and (rewards == 0.0).all()


def test_timeout_is_truncated_not_terminated(loop):
    world = World(loop, WorldConfig(time_limit=5.0, target_laps=5))
    world.reset()
    rewards, terminated, truncated = drive_to_end(world, lambda w: steady(w, 8.0))
    assert world.status[0] == Status.TIMEOUT and len(rewards) == 150
    assert np.flatnonzero(truncated[:, 0]).tolist() == [149]
    assert not terminated.any()
    assert rewards[-1, 0] > 0.0  # the last step still pays its progress


def test_never_both_flags_and_each_car_flagged_exactly_once(loop):
    # Five cars in one world: one turns off the road, one stays put (stall), two drive on until
    # the time limit, and one starts outside the crash line.
    world = World(loop, WorldConfig(time_limit=4.0, target_laps=5))
    world.reset(lateral=[0.0, 0.0, 0.0, 5.5, 0.0], speed=[8.0, 0.0, 8.0, 0.0, 8.0])

    def policy(w):
        steer, throttle = steady(w, 8.0)
        steer[0], throttle[0] = 1.0, 0.3  # car 0 turns off the road
        throttle[1] = 0.0  # car 1 stays put
        steer[1] = 0.0
        return steer, throttle

    _, terminated, truncated = drive_to_end(world, policy)
    assert list(world.status) == [
        Status.CRASHED,
        Status.STALLED,
        Status.TIMEOUT,
        Status.CRASHED,
        Status.TIMEOUT,
    ]
    assert not (terminated & truncated).any()
    assert ((terminated | truncated).sum(axis=0) == 1).all()
    assert terminated[0, 3]  # the car outside the crash line ends in step 1


# ── batching, sums, the one-call route, settings ────────────────────────────────────────────


def test_batched_feedback_equals_separate_single_car_worlds(loop):
    s0 = np.array([10.0, 250.0, 500.0])
    lateral = np.array([0.0, 4.0, -1.0])
    batch = World(loop, WorldConfig(time_limit=6.0))
    batch.reset(s0=s0, lateral=lateral, speed=6.0)
    singles = [World(loop, WorldConfig(time_limit=6.0)) for _ in s0]
    for w, s, e in zip(singles, s0, lateral, strict=True):
        w.reset(s0=s, lateral=e, speed=6.0)
    while not batch.done:
        steer, throttle = steady(batch, 8.0)
        steer[1] = 0.6  # the second car drives off the road
        fb = step_with_feedback(batch, steer, throttle)
        for i, w in enumerate(singles):
            one = step_with_feedback(w, steer[i], throttle[i])
            assert fb.reward[i] == one.reward[0]
            assert fb.terminated[i] == one.terminated[0]
            assert fb.truncated[i] == one.truncated[0]
    assert list(batch.status) == [Status.TIMEOUT, Status.CRASHED, Status.TIMEOUT]


def test_expert_exam_drives_sum_to_a_tenth_of_progress(loop):
    # The review's first row: 10 finished drives, 146.18 each (2 laps of 730.7 m, times 0.1).
    world = World(loop, WorldConfig.for_track(loop))
    s0, lateral = exam_starts(loop.length)
    world.reset(s0=s0, lateral=lateral)
    expert = ScriptedExpert(world)
    rewards, terminated, truncated = drive_to_end(world, lambda w: tuple(expert.label().T))
    assert (world.status == Status.FINISHED).all()
    assert rewards.sum(axis=0) == pytest.approx(0.1 * world.progress, abs=1e-9)
    assert rewards.sum(axis=0).mean() == pytest.approx(146.18, abs=0.01)
    assert terminated.sum() == 10 and not truncated.any()


def test_crashing_drives_sum_to_progress_minus_the_penalty(loop):
    # The review's last row: full throttle, no steering, every exam start crashes.
    world = World(loop, WorldConfig.for_track(loop))
    s0, lateral = exam_starts(loop.length)
    world.reset(s0=s0, lateral=lateral)
    rewards, _, _ = drive_to_end(world, lambda w: (0.0, 1.0))
    assert (world.status == Status.CRASHED).all()
    assert rewards.sum(axis=0) == pytest.approx(0.1 * world.progress - 5.0, abs=1e-9)
    assert rewards.sum(axis=0).mean() == pytest.approx(-1.70, abs=0.01)


def test_one_call_route_equals_snapshot_step_and_feedback(loop):
    a, b = World(loop), World(loop)
    for w in (a, b):
        w.reset(lateral=[0.0, 4.5], speed=8.0)
    for _ in range(40):
        steer, throttle = np.array([0.0, 0.8]), np.array([0.5, 0.5])
        one = step_with_feedback(a, steer, throttle)
        was_running = b.running.copy()
        b.step(steer, throttle)
        two = step_feedback(b, was_running)
        for name in ("reward", "terminated", "truncated"):
            assert np.array_equal(getattr(one, name), getattr(two, name))


def test_custom_settings_scale_progress_and_penalty(loop):
    world = World(loop)
    world.reset(lateral=[0.0, 5.5], speed=5.0)
    params = RewardParams(progress_scale=1.0, crash_penalty=0.0)
    fb = step_with_feedback(world, 0.0, 0.0, params)
    assert fb.reward == pytest.approx(world.last_ds, abs=1e-15)  # no penalty, metres as reward
    assert fb.terminated[1]


# ── the centring penalty (task 10.9, ADR-087) ───────────────────────────────────────────────


def test_centring_penalty_on_the_s9_worked_example():
    # Three steps of 5 m at e = 0, +2 and -1 m: rewards 0.5, 0.3, 0.4; return 1.094 at gamma 0.9
    # (1.355 without the penalty). Left and right of the centre cost the same.
    def returns(b: float) -> float:
        total = 0.0
        for t, e in enumerate((0.0, 2.0, -1.0)):
            world = SimpleNamespace(
                n=1,
                running=np.array([True]),
                status=np.array([Status.RUNNING]),
                last_ds=np.array([5.0]),
                lateral_offset=np.array([e]),
            )
            fb = step_feedback(world, [True], RewardParams(0.1, 5.0, b))
            total += 0.9**t * fb.reward[0]
        return total

    assert returns(0.0) == pytest.approx(1.355, abs=1e-12)
    assert returns(0.1) == pytest.approx(1.094, abs=1e-12)


def test_only_cars_that_were_running_pay_the_centring_penalty():
    # driving on 3 m right, crashing in this step at 5.2 m, stopped long ago at 5.5 m
    world = SimpleNamespace(
        n=3,
        running=np.array([True, False, False]),
        status=np.array([Status.RUNNING, Status.CRASHED, Status.CRASHED]),
        last_ds=np.array([0.5, 0.5, 0.0]),
        lateral_offset=np.array([-3.0, 5.2, 5.5]),
    )
    fb = step_feedback(world, [True, True, False], RewardParams(0.1, 5.0, 0.01))
    np.testing.assert_allclose(fb.reward, [0.02, -5.002, 0.0], atol=1e-12)


def test_the_penalty_adds_up_over_a_real_drive_and_zero_is_reward_v1(loop):
    runs = {}
    for b in (0.0, 0.01):
        world = World(loop)
        world.reset(lateral=[0.0, 3.0], speed=8.0)
        rewards, offsets = [], []
        for _ in range(60):
            was = world.running.copy()
            params = RewardParams(0.1, 5.0, b)
            rewards.append(step_with_feedback(world, *steady(world, 10.0), params).reward)
            offsets.append(np.where(was, np.abs(world.lateral_offset), 0.0))
        runs[b] = np.array(rewards)
        offsets = np.array(offsets)
    np.testing.assert_allclose(runs[0.0] - runs[0.01], 0.01 * offsets, atol=1e-12)
    assert offsets.sum() > 0
    # b = 0 is reward v1 to the last bit
    world = World(loop)
    world.reset(lateral=[0.0, 3.0], speed=8.0)
    v1 = np.array([step_with_feedback(world, *steady(world, 10.0)).reward for _ in range(60)])
    assert np.array_equal(v1, runs[0.0])


def test_defaults_are_reward_v1_and_bad_settings_are_rejected(loop):
    assert REWARD_V1 == RewardParams(progress_scale=0.1, crash_penalty=5.0, centre_penalty=0.0)
    for bad in (
        {"progress_scale": 0.0},
        {"progress_scale": -0.1},
        {"crash_penalty": -1.0},
        {"centre_penalty": -0.01},
    ):
        with pytest.raises(ValueError):
            RewardParams(**bad)
    world = World(loop)
    world.reset(n=2)
    with pytest.raises(ValueError, match="one value per car"):
        step_feedback(world, [True, True, True])  # three flags for two cars


def test_feedback_is_deterministic(loop):
    def run():
        world = World(loop, WorldConfig(time_limit=3.0))
        world.reset(s0=[0.0, 300.0], speed=6.0)
        return drive_to_end(world, lambda w: steady(w, 9.0))

    for x, y in zip(run(), run(), strict=True):
        assert np.array_equal(x, y)
    world = World(loop)
    world.reset()
    assert isinstance(step_with_feedback(world, 0.0, 0.0), StepFeedback)


# ── the finishing bonus (limitation L10.4, ADR-137) ─────────────────────────────────────────


def _finishing_world(t: float, finished: bool = True) -> SimpleNamespace:
    """One car on train_loop_01's numbers (2 laps of 731 m, T = 92 s) ending in this step."""
    return SimpleNamespace(
        n=1,
        running=np.array([False]),
        status=np.array([Status.FINISHED if finished else Status.CRASHED]),
        last_ds=np.array([0.0]),
        time=t,
        config=SimpleNamespace(target_laps=2, time_limit=92.0),
        track=SimpleNamespace(length=731.0),
    )


def test_the_finish_bonus_on_the_briefs_worked_example():
    # B = 0.1 * 2 * 731 = 146.2; at 60 s: 146.2 * (1 - 60/92) = 50.9; at 58 s: 54.0
    bonus = RewardParams(finish_bonus=1.0)
    at = {t: step_feedback(_finishing_world(t), [True], bonus).reward[0] for t in (60.0, 58.0)}
    assert at[60.0] == pytest.approx(146.2 * (1 - 60 / 92), abs=1e-12)
    assert round(at[60.0], 1) == 50.9 and round(at[58.0], 1) == 54.0
    assert round(at[58.0] - at[60.0], 1) == 3.2
    # a crash gets no bonus, only the fine; beta 0 is reward v1
    assert step_feedback(_finishing_world(60.0, False), [True], bonus).reward[0] == -5.0
    assert step_feedback(_finishing_world(60.0), [True]).reward[0] == 0.0


def test_the_bonus_is_paid_once_in_the_finishing_step_of_a_real_drive(loop):
    """The expert's exam drives with beta 0 and 0.5: the same drives, and the rewards differ only
    in each car's finishing step, by beta * k * n * L * (1 - t / T)."""
    runs = {}
    for beta in (0.0, 0.5):
        world = World(loop, WorldConfig.for_track(loop))
        s0, lateral = exam_starts(loop.length)
        world.reset(s0=s0[:3], lateral=lateral[:3])
        expert = ScriptedExpert(world)
        params = RewardParams(finish_bonus=beta)
        rewards = []
        while not world.done:
            steer, throttle = expert.label().T
            rewards.append(step_with_feedback(world, steer, throttle, params).reward)
        assert (world.status == Status.FINISHED).all()
        runs[beta] = np.array(rewards)
    gap = runs[0.5] - runs[0.0]
    paid = np.argwhere(gap != 0)
    assert sorted(car for _, car in paid) == [0, 1, 2]  # once per car
    for step, car in paid:
        t = (step + 1) / 30.0
        expected = 0.5 * 0.1 * 2 * loop.length * (1 - t / 92.0)
        assert gap[step, car] == pytest.approx(expected, rel=1e-12)


# ── the finish-only reward (limitation L11.3, ADR-142) ──────────────────────────────────────

FINISH_ONLY = RewardParams(crash_penalty=0.0, finish_bonus=1.0, finish_only=True)


def test_finish_only_on_the_briefs_worked_example():
    # finishing at 60 s pays 146.2 * (1 - 60/92) = 50.9 and nothing else; a crash pays 0
    paid = step_feedback(_finishing_world(60.0), [True], FINISH_ONLY).reward[0]
    assert paid == pytest.approx(146.2 * (1 - 60 / 92), abs=1e-12) and round(paid, 1) == 50.9
    assert step_feedback(_finishing_world(60.0, False), [True], FINISH_ONLY).reward[0] == 0.0


def test_finish_only_pays_nothing_but_the_finish_in_real_drives(loop):
    """The expert's exam drives (all finish) and a crashing drive: every reward is 0 except each
    finishing car's last step, which is the bonus of its finishing time."""
    world = World(loop, WorldConfig.for_track(loop))
    s0, lateral = exam_starts(loop.length)
    world.reset(s0=s0[:3], lateral=lateral[:3])
    expert = ScriptedExpert(world)
    rewards = []
    while not world.done:
        steer, throttle = expert.label().T
        rewards.append(step_with_feedback(world, steer, throttle, FINISH_ONLY).reward)
    rewards = np.array(rewards)
    assert (world.status == Status.FINISHED).all()
    paid = np.argwhere(rewards != 0)
    assert sorted(car for _, car in paid) == [0, 1, 2]  # once per car
    for step, car in paid:
        t = (step + 1) / 30.0
        assert rewards[step, car] == pytest.approx(0.1 * 2 * loop.length * (1 - t / 92.0))
    crash = World(loop, WorldConfig.for_track(loop))
    crash.reset(s0=[0.0], lateral=[0.0])
    r = []
    while not crash.done:  # full lock and full throttle: off the road within seconds
        r.append(step_with_feedback(crash, 1.0, 1.0, FINISH_ONLY).reward)
    assert crash.status[0] == Status.CRASHED and len(r) > 10 and (np.array(r) == 0.0).all()


def test_finish_only_settings_are_checked():
    assert REWARD_V1.finish_only is False
    with pytest.raises(ValueError, match="finish_bonus"):
        RewardParams(crash_penalty=0.0, finish_only=True)
    with pytest.raises(ValueError, match="crash_penalty"):
        RewardParams(finish_bonus=1.0, finish_only=True)  # C = 5 left on
    with pytest.raises(ValueError, match="centre_penalty"):
        RewardParams(crash_penalty=0.0, centre_penalty=0.1, finish_bonus=1.0, finish_only=True)
