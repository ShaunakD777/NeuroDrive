"""Guards for Study S12 (task 12.2, ADR-093): the changed conditions, which starts count, R and B on
the Brief's examples, the five predictions, the two failure picks, and a real driver end to end."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.env.car import DEFAULT_PARAMS
from neurodrive.env.disturb import NoisySensors
from neurodrive.env.episode import run_episode
from neurodrive.env.policies import ConstantPolicy, network_policy
from neurodrive.experiment.baselines import hand_neuron_network, load_hand_neuron

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s12", ROOT / "scripts" / "study_s12.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _episode(progress: float, status: str = "crashed") -> dict:
    return {
        "progress_frac": progress, "status": status, "steps": 10, "end_s_m": 5.0,
        "best_lap_s": None,
    }  # fmt: skip


def _drives(study, progress: float, status: str = "crashed") -> dict:
    return {c.key: [_episode(progress, status) for _ in range(10)] for c in study.conditions()}


# ── the conditions ──────────────────────────────────────────────────────────────────────────


def test_the_conditions_are_the_briefs(study):
    by_kind = {}
    for c in study.conditions():
        by_kind.setdefault(c.kind, []).append(c)
    assert {k: len(v) for k, v in by_kind.items()} == {
        "nothing": 1, "noise": 25, "grip": 5, "drag": 4, "brakes": 3, "starts": 29,
    }  # fmt: skip
    assert len({c.key for c in study.conditions()}) == 67
    assert study.IN_R_ALL == ("noise", "grip", "drag", "starts")  # brakes stay out of R_all
    assert set(study.MILDEST) <= {(c.kind, c.size) for c in study.conditions()}


def test_a_condition_changes_one_thing(study):
    plain = study.world_for(study.NOTHING)
    assert plain.params == DEFAULT_PARAMS and plain.n == 10
    grip = study.world_for(study.Condition("grip", 0.5))
    assert grip.params.a_lat_max == 4.5 and grip.params.drag == DEFAULT_PARAMS.drag
    assert np.array_equal(grip.cars.x, plain.cars.x)
    moved = study.world_for(study.Condition("starts", lateral_m=-3.0, heading_deg=15.0))
    assert moved.params == DEFAULT_PARAMS
    np.testing.assert_allclose(moved.start["lateral"] - plain.start["lateral"], -3.0)
    np.testing.assert_allclose(moved.start["heading_offset"], np.radians(15.0))
    noisy = study.Condition("noise", 4.0, repeat=2)
    assert study.world_for(noisy).params == DEFAULT_PARAMS
    driver = ConstantPolicy()
    assert isinstance(study.sensing(driver, noisy), NoisySensors)
    assert study.sensing(driver, study.NOTHING) is driver
    draws = [
        study.sensing(driver, study.Condition("noise", s, repeat=r)).rng.standard_normal()
        for s, r in ((4.0, 2), (4.0, 2), (4.0, 3), (8.0, 2))
    ]
    assert draws[0] == draws[1] and len(set(draws)) == 3  # same errors for all, new per repeat


def test_every_place_counts_once_and_only_if_the_expert_finishes(study):
    expert = _drives(study, 1.0, "finished")
    places = study.counted_places(expert)
    # 7 sideways places x 5 headings x 5 positions, without the exam's own 10
    assert len(places) == 7 * 5 * 5 - 10
    where = {study.place(next(c for c in study.conditions() if c.key == k), i) for k, i in places}
    assert len(where) == len(places)
    assert not where & {study.place(study.NOTHING, car) for car in range(10)}
    key, car = places[0]
    expert[key][car] = _episode(0.1)
    assert (key, car) not in study.counted_places(expert)
    assert len(study.counted_places(expert)) == len(places) - 1


# ── the scores ──────────────────────────────────────────────────────────────────────────────


def test_the_briefs_robustness_score(study):
    assert study.robustness([1.0, 1.0, 0.5, 0.25, 0.25]) == pytest.approx(0.60)
    drives = _drives(study, 0.0)
    for size, value in zip(study.CAR["grip"], (1.0, 1.0, 0.5, 0.25, 0.25), strict=True):
        drives[f"grip {size:g}"] = [_episode(value) for _ in range(10)]
    for c in study.conditions():
        if c.kind == "starts":
            drives[c.key] = [_episode(0.4) for _ in range(10)]
        if c.kind == "brakes":
            drives[c.key] = [_episode(1.0, "finished") for _ in range(10)]
    places = study.counted_places(_drives(study, 1.0, "finished"))
    s = study.scores({"drives": drives, "easing_off": 0.25, "steering_shake": 0.1}, places)
    assert s["R_grip"] == pytest.approx(0.60) and s["R_noise"] == s["R_drag"] == 0.0
    assert s["R_starts"] == pytest.approx(0.4) and s["R_brakes"] == 1.0
    assert s["R_all"] == pytest.approx((0.0 + 0.6 + 0.0 + 0.4) / 4)
    assert s["T"] == 0.0 and s["finished_by_size"]["brakes"] == [1.0, 1.0, 1.0]


def test_the_briefs_easing_off(study):
    class EasesOff:
        """Throttle 0.60 at 15 m/s (input 0.5), 0.35 at 18 m/s (input 0.6)."""

        def act(self, obs):
            return np.stack([np.zeros(len(obs)), 0.60 - 2.5 * (obs[:, 5] - 0.5)], axis=1)

    views = np.full((4, 7), 0.5)
    assert study.easing_off(EasesOff(), views) == pytest.approx(0.25)
    neuron = network_policy(hand_neuron_network(load_hand_neuron()))
    assert study.easing_off(neuron, views) == 0.0  # it never looks at its speed


def test_only_networks_that_drive_the_unchanged_loop_count(study):
    rows = [{"T": 1.0, "seed": 20}, {"T": 0.9, "seed": 21}]
    assert [r["seed"] for r in study.counting(rows)] == [20]


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def _rows(study, **changes) -> dict:
    """Ten networks per method whose scores make every prediction hold; ``changes`` maps
    "<arm>__<score>" to another centre."""
    centre = {"R_noise": 0.8, "R_grip": 0.5, "R_drag": 0.5, "R_starts": 0.6}
    special = {
        "imitation__R_grip": 0.9, "imitation__R_drag": 0.95, "dagger__R_drag": 0.95,
        "ppo__R_starts": 0.9, **changes,
    }  # fmt: skip
    rows = {}
    for arm in study.ARMS:
        rows[arm] = []
        for i in range(10):
            row = {"seed": 20 + i, "arm": arm}
            for k, v in centre.items():
                row[k] = special.get(f"{arm}__{k}", v) + 0.005 * (i - 4.5)
            row["R_all"] = float(np.mean(list(row[k] for k in centre)))
            row["Q_gentle"] = row["R_all"]
            rows[arm].append(row)
    return rows


NEURON = {"R_noise": 0.3}


def _holds(study, rows) -> dict:
    return {k: h["holds"] for k, h in study.hypotheses(rows, NEURON).items()}


def test_each_prediction_can_hold_and_can_fail(study, monkeypatch):
    monkeypatch.setattr(study, "RESAMPLES", 300)
    good = _holds(study, _rows(study))
    assert good == dict.fromkeys(("H1", "H2", "H3", "H4", "H5"), True)
    for broken, change in (
        ("H1", {"reinforce__R_noise": 0.3}),  # no better than the neuron
        ("H2", {"neat__R_grip": 0.9}),
        ("H3", {"dagger__R_drag": 0.5}),
        ("H4", {"ga__R_starts": 0.9}),
    ):
        assert _holds(study, _rows(study, **change)) == {**good, broken: False}
    # rivals no prediction names do not decide it
    assert _holds(study, _rows(study, reinforce__R_grip=0.95))["H2"]
    assert _holds(study, _rows(study, ppo__R_drag=0.95))["H3"]
    assert _holds(study, _rows(study, es__R_starts=0.9))["H4"]


def test_the_correlation_ignores_differences_between_methods(study):
    up = np.arange(10.0)
    # inside each method x and y move against each other; the second method is higher on both
    against = [(up, -up), (up + 100, -up + 100)]
    assert study.rank_correlation(against, centre=True) == pytest.approx(-1.0)
    assert study.rank_correlation(against, centre=False) > 0.4
    assert study.rank_correlation([(up, up * 3.0)], centre=True) == pytest.approx(1.0)
    assert study._ranks(np.array([7.0, 5.0, 7.0])).tolist() == [2.5, 1.0, 2.5]


def test_the_partial_correlation_removes_what_the_third_number_explains(study):
    z = np.arange(40.0)
    a, b = make_rng(1).permutation(40), make_rng(2).permutation(40)
    # x and y both follow z and have nothing else in common
    follows = [(z + 0.2 * a, z + 0.2 * b, z)]
    assert study.rank_correlation([follows[0][:2]], centre=True) > 0.8
    assert abs(study.partial_rank_correlation(follows)) < 0.35
    # x and y share something that z does not have
    shares = [(a + 0.0, a + 0.1 * b, z)]
    assert study.partial_rank_correlation(shares) > 0.9


def test_the_neurons_steering_shakes_as_its_weights_say(study):
    """Both rays read 0.5, weights -12 and +12: an error of 1 m is 0.02, so z is off by about
    12 * 0.02 * sqrt(2) = 0.34 and the steering by about tanh(0.34), a third of its range."""
    neuron = network_policy(hand_neuron_network(load_hand_neuron()))
    views = np.full((4000, 7), 0.5)
    assert study.steering_shake(neuron, views) == pytest.approx(0.32, abs=0.02)
    assert study.steering_shake(ConstantPolicy(0.3, 0.5), views) == 0.0


# ── the failures ────────────────────────────────────────────────────────────────────────────


def _curves(study, value: float = 0.9) -> dict:
    return {k: [value] * len(v) for k, v in study.SIZES.items()}


def test_the_changed_world_pick_reads_only_the_mildest_sizes(study):
    rows = {
        a: [
            {"arm": a, "seed": s, "run_id": f"{a}{s}", "unit": 3, "by_size": _curves(study)}
            for s in (20, 21)
        ]
        for a in study.ARMS
    }
    rows["ga"][0]["by_size"]["grip"][-1] = 0.0  # the hardest grip: not a mild change
    rows["es"][1]["by_size"]["drag"][1] = 0.2  # drag x 0.75
    rows["ppo"][0]["by_size"]["drag"][1] = 0.2  # a tie: the lower seed wins
    f = study.pick_changed_world(rows)
    assert (f["arm"], f["seed"], f["kind"], f["size"]) == ("ppo", 20, "drag", 0.75)


def test_the_odd_start_pick_takes_the_smallest_shift_where_it_crashes(study):
    rows = {
        a: [{"arm": a, "seed": 20, "run_id": a, "unit": 1, "R_starts": 0.8}] for a in study.ARMS
    }
    rows["neat"][0]["R_starts"] = 0.3
    places = study.counted_places(_drives(study, 1.0, "finished"))
    drives = _drives(study, 1.0, "finished")
    drives["starts -4.5 m 30 deg"] = [_episode(0.1) for _ in range(10)]
    drives["starts -1.5 m 15 deg"] = [_episode(1.0, "finished")] * 7 + [_episode(0.1)] * 3
    drives["starts 1.5 m 0 deg"] = [_episode(0.1)] * 5 + [_episode(1.0, "finished")] * 5
    drives["starts 0 m -15 deg"] = [_episode(0.1, "stalled")] * 10  # a stall is no crash
    f = study.pick_odd_start(rows, lambda row: drives, places)
    # 1.5 m 0 deg is a smaller shift, but its first five cars stand on the exam's own starts
    assert (f["arm"], f["lateral_m"], f["heading_deg"]) == ("neat", -1.5, 15.0)
    key = "starts -1.5 m 15 deg"
    assert f["car_index"] == min(car for k, car in places if k == key and car >= 7)


# ── a real driver ───────────────────────────────────────────────────────────────────────────


def test_the_expert_that_is_not_told_plans_for_the_old_grip(study):
    world = study.world_for(study.Condition("grip", 0.5))
    told, not_told = study.ScriptedExpert(world), study.expert_not_told(world)
    assert told.v_ref.min() < 0.8 * not_told.v_ref.min()
    plain = study.world_for(study.NOTHING)
    assert np.array_equal(study.expert_not_told(plain).v_ref, study.ScriptedExpert(plain).v_ref)


@pytest.mark.slow
def test_a_failure_drive_is_the_saved_drive_and_shows_what_the_network_saw(study, tmp_path):
    """The hand-wired neuron under noise: saved, driven again with the expert watching, the same."""
    from neurodrive.experiment.baselines import make_baseline_run

    store = make_baseline_run("hand_neuron", tmp_path).store
    c = study.Condition("noise", 4.0, repeat=1)
    world = study.world_for(c)
    policy = study.driver_for(
        tmp_path, {"arm": "hand_neuron", "run_id": store.path.name, "unit": 0}
    )
    saved = study.kept_episodes(run_episode(world, study.sensing(policy(world), c)))
    f = {"run_id": store.path.name, "unit": 0}
    d = study.failure_drive(tmp_path, f, c, 3)
    assert d["episode"] == saved[3] and d["steps"] == saved[3]["steps"]
    assert len(d["view"]) == len(d["label"]) == d["steps"]
    assert np.array_equal(d["view"][:, 5:], d["truth"][:, 5:])
    assert np.std(d["view"][:, :5] - d["truth"][:, :5]) > 0.02
    study.check_unchanged(
        tmp_path,
        f,
        {"nothing": study.kept_episodes(_drive_plain(study, policy))},
    )


def _drive_plain(study, policy):
    world = study.world_for(study.NOTHING)
    return run_episode(world, policy(world))
