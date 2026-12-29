"""Practice under change in reinforcement learning (limitation L12.2, ADR-147):
``environment.disturb``.

Each reset draws every car its own condition (grip, drag and brakes factors and a sensor error
sigma) from the learner's own "disturb" generator, and every observation after a reset or step
gets fresh errors on its ray readings. The normal car with sigma 0 drives exactly as no
disturbance; a killed run resumes exactly; no other generator's numbers change; the config stores
the option only when given.
"""

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.disturb import DisturbRanges
from neurodrive.env.track import load_tracks
from neurodrive.experiment.config import parse_config, resolved, to_ppo_settings
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.experiment.runner import learner_from_config, resume, train_rl_run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.rl.gaussian_policy import GaussianPolicy
from neurodrive.learn.rl.ppo import PPOLearner
from neurodrive.learn.rl.rollout import MultiTrackEnv, Rollout, TrackEnv, collect

ROADS = load_tracks(["training/train_gentle_01", "training/train_tight_01"], DEFAULT_TRACKS_DIR)
NORMAL = DisturbRanges(noise_m=(0.0, 0.0), grip=(1.0, 1.0), drag=(1.0, 1.0), brakes=(1.0, 1.0))


def _policy(seed: int = 0) -> GaussianPolicy:
    return GaussianPolicy(init_network(NetworkSpec(), make_rng(seed)), np.log(0.5))


def _rollout(env, seed: int = 1) -> Rollout:
    return collect(_policy(), env, make_rng(seed), make_rng(seed + 1))


def _same(a: Rollout, b: Rollout) -> None:
    for field in Rollout.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)


def test_the_normal_car_with_exact_sensors_drives_as_no_disturbance():
    plain, normal = MultiTrackEnv(ROADS, 4), MultiTrackEnv(ROADS, 4)
    normal.set_disturbance(NORMAL, make_rng(5))
    _same(_rollout(plain), _rollout(normal))


def test_every_car_gets_its_own_condition_at_every_reset():
    env = TrackEnv(ROADS[0], 6)
    env.set_disturbance(DisturbRanges(), make_rng(2))
    env.reset(make_rng(1))
    first = env.conditions
    assert first is not None and env.world.factors is first.factors
    assert len(set(first.factors.grip.tolist())) == 6  # each car its own
    env.reset(make_rng(1))
    assert not np.array_equal(env.conditions.factors.drag, first.factors.drag)  # new episode
    ranges = DisturbRanges()
    for values, (lo, hi) in (
        (first.factors.grip, ranges.grip),
        (first.factors.brakes, ranges.brakes),
        (first.sigma_m, ranges.noise_m),
    ):
        assert lo <= values.min() and values.max() < hi


def test_only_the_ray_readings_get_errors_and_a_stopped_car_keeps_its_last():
    noisy = TrackEnv(ROADS[0], 3)
    noisy.set_disturbance(DisturbRanges(noise_m=(2.0, 2.0)), make_rng(2))
    exact = TrackEnv(ROADS[0], 3)
    a, b = noisy.reset(make_rng(1)), exact.reset(make_rng(1))
    np.testing.assert_array_equal(a[:, 5:], b[:, 5:])  # speed and heading exact
    assert not np.array_equal(a[:, :5], b[:, :5])
    np.testing.assert_array_equal(noisy.observe(), a)  # no step, no new errors
    for _ in range(400):
        if noisy.done:
            break
        before = noisy.observe()
        running = noisy.running.copy()
        noisy.step(np.tile([1.0, 1.0], (3, 1)))  # full right, full throttle: they crash
        after = noisy.observe()
        np.testing.assert_array_equal(after[~running], before[~running])
    assert noisy.done


def test_disturbance_changes_no_other_generator_and_resumes_exactly(tmp_path, monkeypatch):
    def config(disturb: bool) -> dict:
        env = {"tracks": [f"training/{r.name}" for r in ROADS], "cars": 4, "target_laps": 1}
        if disturb:
            env["disturb"] = {}
        return {
            "method": "ppo",
            "tag": "disturb",
            "environment": env,
            "budget": {"units": 3},
            "ppo": {"epochs": 1, "minibatches": 2},
            "critic": {"steps": 1},
            "exams": False,
        }

    plain = learner_from_config(resolved(parse_config(config(False))))
    on = learner_from_config(resolved(parse_config(config(True))))
    np.testing.assert_array_equal(plain.policy.flatten(), on.policy.flatten())  # the same start
    assert "disturb_rng" not in plain.state().info and "disturb_rng" in on.state().info
    assert to_ppo_settings(parse_config(config(True))).disturb == DisturbRanges()
    assert "disturb" not in resolved(parse_config(config(False)))["environment"]

    disturbed = parse_config(config(True))
    reference = train_rl_run(disturbed, tmp_path / "a").store
    original = PPOLearner.train_unit

    def dies_in_update_2(self):
        if self.units == 1:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(PPOLearner, "train_unit", dies_in_update_2)
    with pytest.raises(RuntimeError):
        train_rl_run(disturbed, tmp_path / "b")
    monkeypatch.undo()
    (folder,) = [p for p in (tmp_path / "b").iterdir() if p.is_dir()]
    store = RunStore.open(folder)
    resume(learner_from_config(store.read_config()), store)

    def numbers(s: RunStore) -> list[dict]:
        return [{k: v for k, v in m.items() if "wall" not in k} for m in s.read_metrics()]

    assert numbers(store) == numbers(reference)
    assert store.read_extra_lines("episodes") == reference.read_extra_lines("episodes")
