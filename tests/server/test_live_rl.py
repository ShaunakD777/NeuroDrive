"""Tests for rewards, values and returns in the live session (task 10.8, ADR-086, api v1.33): a
small PPO run's checkpoints are replayed and every number is checked against the environment's own
feedback and the learner's own functions."""

import json
from pathlib import Path

import numpy as np
import pytest

from neurodrive.env.feedback import RewardParams, step_with_feedback
from neurodrive.env.policies import MLPPolicy
from neurodrive.env.sensors import edge_grid, observe
from neurodrive.env.world import Status, World, WorldConfig
from neurodrive.experiment.config import parse_config
from neurodrive.experiment.exam import shifted_starts
from neurodrive.experiment.rl_view import checkpoint_critic
from neurodrive.experiment.runner import train_rl_run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.rl.actor_critic import critic_values
from neurodrive.learn.rl.returns import discounted_return
from neurodrive.server.live import LiveSession, TrackLibrary
from neurodrive.server.runs import RunLibrary

TRACKS = Path(__file__).resolve().parents[2] / "tracks"
TRACK = "train_loop_01"
REWARD = RewardParams(0.2, 3.0)  # not reward v1, so a view that ignored the run would be caught
GAMMA = 0.95


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> Path:
    """Three updates of PPO and of REINFORCE with their own reward and discount."""
    folder = tmp_path_factory.mktemp("rlruns")
    for method in ("ppo", "reinforce"):
        data = {
            "method": method,
            "tag": "live",
            "environment": {"cars": 4, "target_laps": 1},
            "reward": {"progress_scale": 0.2, "crash_penalty": 3.0},
            "returns": {"gamma": GAMMA},
            "budget": {"units": 3},
            "exams": False,
        }
        train_rl_run(parse_config(data), folder)
    return folder


def store_of(runs: Path, method: str) -> RunStore:
    (path,) = [p for p in runs.iterdir() if f"-{method}-" in p.name]
    return RunStore.open(path)


def send(session: LiveSession, **command) -> list:
    return session.handle_text(json.dumps(command))


def replay(runs: Path, method: str, unit: int, shift: dict | None = None):
    """A session with checkpoint ``unit`` loaded, and the replies to the load."""
    store = store_of(runs, method)
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
    ref = {"run": store.path.name, "unit": unit}
    command = {"track": TRACK, "policy": "checkpoint", "checkpoint": ref, "start_shift": shift}
    return store, session, send(session, type="load_scenario", **command)


def drive_again(store: RunStore, unit: int, lateral: float = 0.0, heading: float = 0.0):
    """The same drive made directly: rewards, running flags and observations of every step."""
    track = TrackLibrary(TRACKS).get(TRACK)
    world = World(track, WorldConfig.for_track(track, 2))
    s0, lat, head = shifted_starts(track.length, lateral, heading)
    world.reset(s0=s0, lateral=lat, heading_offset=head)
    policy, segments = MLPPolicy(store.load_checkpoint(unit)), edge_grid(track)
    rewards, running, observations = [], [], []
    while not world.done:
        obs = observe(world, segments)
        action = np.clip(policy.act(obs), -1.0, 1.0)
        running.append(world.running.copy())
        observations.append(obs)
        feedback = step_with_feedback(world, action[:, 0], action[:, 1], REWARD)
        rewards.append(feedback.reward)
    return world, np.array(rewards), np.array(running), np.array(observations)


# The exam starts, and the same turned by 1 rad. With these seeds both drives hold crashes and
# stalls at different steps, so the cars end one by one.
DRIVES = [(0.0, 0.0), (0.0, 1.0)]


@pytest.mark.slow
@pytest.mark.parametrize("lateral, heading", DRIVES)
def test_rewards_values_and_returns_of_a_replay(runs, lateral, heading):
    unit = 2
    shift = {"lateral_m": lateral, "heading_rad": heading} if heading else None
    store, session, _ = replay(runs, "ppo", unit, shift)
    world, rewards, running, observations = drive_again(store, unit, lateral, heading)
    session._advance(10**7)
    live, memory = session._world, session._memory
    assert live.done and live.step_count == world.step_count <= memory.capacity
    critic = checkpoint_critic(store, unit)
    for car in range(10):
        (*_, frame) = send(session, type="select_car", index=car)
        trail, returns = frame.selected.trail, frame.selected.returns
        mine = running[:, car]
        steps = np.flatnonzero(mine)
        assert trail.steps == returns.steps == steps.tolist()
        # bit for bit the environment's own rewards, at the step that earned them
        assert np.array_equal(memory.reward[: world.step_count, car], rewards[:, car])
        assert trail.reward == np.round(rewards[mine, car], 4).tolist()
        # over the drive: k P - C crashed
        crashed = live.status[car] == Status.CRASHED
        total = REWARD.progress_scale * live.progress[car] - REWARD.crash_penalty * crashed
        assert rewards[mine, car].sum() == pytest.approx(total, abs=1e-9)
        values = critic_values(critic, observations[mine, car])
        assert np.allclose(trail.value, values, rtol=0, atol=6e-5)
        if live.status[car] == Status.TIMEOUT:
            assert returns.tail == "bootstrapped"
            continue
        assert returns.tail == "ended" and returns.provisional_from is None
        g0 = discounted_return(rewards[mine, car], GAMMA)
        assert returns.returns[0] == pytest.approx(g0, abs=6e-5)
        assert np.allclose(
            returns.advantage, np.subtract(returns.returns, values), rtol=0, atol=2e-4
        )


@pytest.mark.slow
def test_a_crash_costs_its_penalty_on_the_last_trail_point(runs):
    _, session, _ = replay(runs, "ppo", 2)
    session._world.reset(s0=np.zeros(10), lateral=np.zeros(10), heading_offset=np.full(10, 1.5))
    session._world.cars.v[:] = 15.0  # straight at the road edge
    session._advance(10**7)
    assert (session._world.status == Status.CRASHED).all()
    (frame,) = send(session, type="pause")
    reward = frame.selected.trail.reward
    assert reward[-1] < -2.5 and min(reward[:-1]) > -0.5
    assert frame.selected.returns.returns[-1] == reward[-1]  # nothing follows the crash


@pytest.mark.slow
def test_returns_come_only_while_paused_and_lean_on_the_critic(runs):
    store, session, replies = replay(runs, "ppo", 2)
    assert replies[-1].selected.returns.steps == []  # nothing driven yet
    (frame,) = send(session, type="play")
    assert frame.playing and frame.selected.returns is None
    session.tick(0.0)
    frames = [m for k in range(1, 20) for m in session.tick(k / 30) if m.type == "frame"]
    assert frames and all(f.selected.returns is None for f in frames)
    assert all(len(f.selected.trail.value) == len(f.selected.trail.steps) for f in frames)
    (paused,) = send(session, type="pause")
    returns = paused.selected.returns
    memory, n = session._memory, session._memory.end
    assert returns.tail == "bootstrapped" and returns.steps == list(range(n))
    assert returns.provisional_from == max(0, n - 20)  # H = 1 / (1 - 0.95) = 20 steps
    now = critic_values(checkpoint_critic(store, 2), session._observe()[:1])[0]
    assert returns.returns[-1] == pytest.approx(memory.reward[n - 1, 0] + GAMMA * now, abs=6e-5)
    # one more step changes the returns: never the remembered answer of the step before
    (stepped,) = send(session, type="step")
    assert stepped.selected.returns.steps == list(range(n + 1))
    (reset,) = send(session, type="reset")
    assert reset.selected.returns.steps == []


@pytest.mark.slow
def test_the_scenario_says_how_the_drive_is_scored(runs):
    for method, unit, judge in (("ppo", 0, 1), ("ppo", 3, 3), ("reinforce", 3, None)):
        _, session, replies = replay(runs, method, unit)
        info = replies[0].feedback
        assert (info.progress_scale, info.crash_penalty, info.gamma) == (0.2, 3.0, GAMMA)
        assert info.from_run and info.critic_unit == judge
        (frame,) = send(session, type="step")
        assert (frame.selected.trail.value is None) == (judge is None)
        assert (frame.selected.returns.advantage is None) == (judge is None)
        assert frame.selected.returns.tail == ("cut" if judge is None else "bootstrapped")
    # another driver afterwards: the defaults again, and no critic left over
    replies = send(session, type="load_scenario", track=TRACK, policy="expert", n_cars=2)
    assert replies[0].feedback.gamma == 0.99 and not replies[0].feedback.from_run


def test_every_driver_is_scored_with_reward_v1():
    session = LiveSession(TrackLibrary(TRACKS))
    replies = send(session, type="load_scenario", track=TRACK, policy="expert", n_cars=2)
    info = replies[0].feedback
    assert (info.progress_scale, info.crash_penalty, info.gamma) == (0.1, 5.0, 0.99)
    assert not info.from_run and info.critic_unit is None
    session._advance(90)
    (frame,) = send(session, type="pause")
    trail = frame.selected.trail
    assert trail.value is None and len(trail.reward) == 90
    assert sum(trail.reward) == pytest.approx(0.1 * session._world.progress[0], abs=0.005)
    assert frame.selected.returns.tail == "cut"
