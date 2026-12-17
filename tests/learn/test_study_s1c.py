"""Guards for Study S1c part 1 (docs/studies/S1c.md, limitation L1.1): the throttle neuron's
worked example, the aim speed, the grid, the rule that chooses a setting, and the baseline file
the script writes."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from neurodrive.experiment.baselines import load_two_neurons

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    scripts = str(ROOT / "scripts")
    sys.path.insert(0, scripts)  # the script imports study_s1 and study_s1b beside it
    try:
        spec = importlib.util.spec_from_file_location(
            "study_s1c", ROOT / "scripts" / "study_s1c.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(scripts)
    return module


def test_the_worked_example_of_the_brief(study):
    # w_c = 4, w_v = -4, b = 0 at 19 m/s (v = 0.633)
    v = 19.0 / 30.0
    assert study.throttle_output(4.0, -4.0, 0.0, 1.0, v) == pytest.approx(0.90, abs=5e-3)
    assert study.throttle_output(4.0, -4.0, 0.0, 0.4, v) == pytest.approx(-0.73, abs=5e-3)
    assert study.throttle_output(4.0, -4.0, 0.0, 1.0, v) == pytest.approx(math.tanh(1.4667), 1e-4)


def test_the_aim_speed_is_where_the_throttle_is_zero(study):
    assert study.aim_speed(4.0, -4.0, 0.0, 0.4) == pytest.approx(12.0)  # 30 * c
    assert study.aim_speed(4.0, -4.0, 0.0, 1.0) == pytest.approx(30.0)
    assert study.aim_speed(8.0, -12.0, 1.0, 0.5) == pytest.approx(30.0 * 5.0 / 12.0)
    for c in (0.2, 0.7):  # at the aim speed the throttle neuron's sum is 0
        aim = study.aim_speed(6.0, -8.0, -1.0, c)
        assert study.throttle_output(6.0, -8.0, -1.0, c, aim / 30.0) == pytest.approx(
            0.0, abs=1e-12
        )
    with pytest.raises(ValueError):
        study.aim_speed(4.0, 0.0, 0.0, 0.5)  # no speed weight: no aim speed


def test_the_grid_has_180_settings_with_braking_signs(study):
    settings = study.grid_settings()
    assert len(settings) == 180 == len({tuple(s.values()) for s in settings})
    assert all(s["w_centre"] > 0 > s["w_speed"] for s in settings)


def row(loop_finished, loop_time, monza_finished, monza_time, monza_progress):
    return {
        "train_loop_01": {"finished": loop_finished, "median_finish_time_s": loop_time},
        "monza_cw": {
            "finished": monza_finished,
            "median_finish_time_s": monza_time,
            "progress_frac_median": monza_progress,
        },
    }


def test_the_rule_takes_the_fastest_full_finisher_then_the_most_finishes(study):
    rows = [
        row(10, 80.0, 9, 300.0, 1.0),  # 0: misses one Monza start
        row(10, 82.0, 10, 340.0, 1.0),  # 1: finishes everything, slower on Monza
        row(10, 85.0, 10, 330.0, 1.0),  # 2: finishes everything, fastest on Monza
        row(10, 81.0, 10, 330.0, 1.0),  # 3: as fast on Monza, faster on the loop
        row(8, 80.0, 10, 320.0, 1.0),  # 4: 18 finishes
        row(10, 80.0, 8, 330.0, 0.95),  # 5: 18 finishes, less Monza progress than 4
    ]
    assert study.choose(rows) == [3, 2, 1, 0, 4, 5]
    nothing = [row(0, None, 0, None, 0.4), row(0, None, 0, None, 0.6)]
    assert study.choose(nothing) == [1, 0]  # no finishes anywhere: Monza progress decides


def test_the_baseline_file_it_writes_reads_back_as_the_chosen_driver(study, tmp_path):
    chosen = {"w_centre": 6.0, "w_speed": -8.0, "bias": 1.0}
    path = tmp_path / "two_neurons.yaml"
    path.write_text(study.yaml_text(chosen), encoding="utf-8")
    loaded = load_two_neurons(path)
    assert loaded["throttle_neuron"] == chosen
    assert loaded["neuron"] == study.STEER
    assert "here 26.2 m/s" in path.read_text(encoding="utf-8")  # clear road: 30 * 7 / 8


def test_drives_are_counted_by_aim_speed_and_the_crashing_neighbour_is_found(study):
    def grid_row(wc, wv, b, monza_outcomes):
        return {
            "w_centre": wc,
            "w_speed": wv,
            "bias": b,
            "monza_cw": {"outcomes": monza_outcomes, "crashed": monza_outcomes.count("crashed")},
        }

    rows = [
        grid_row(4.0, -4.0, 0.0, ["finished"] * 10),  # aim at c = 0.3: 9 m/s
        grid_row(4.0, -4.0, 1.0, ["crashed"] * 10),  # 16.5 m/s
        grid_row(2.0, -16.0, -2.0, ["stalled"] * 10),  # negative: below 6 m/s
    ]
    bands = study.outcomes_by_aim_speed(rows)
    assert [b["settings"] for b in bands] == [1, 1, 0, 1, 0]
    assert bands[1]["finished"] == 10 and bands[3]["crashed"] == 10 and bands[0]["stalled"] == 10
    assert study.crashing_neighbour(rows, [0, 1, 2]) == 1  # bias one step up crashes everywhere
    assert study.crashing_neighbour(rows, [2]) is None


# ── part 2: the stretched sigmoid (limitation L1.2) ─────────────────────────────────────────


def test_the_stretch_turns_s1s_sigmoid_crash_into_a_left_turn(study):
    z = -12.0 * 0.467 + 12.0 * 0.020  # S1's sigmoid crash, step 121: z = -5.364
    assert z == pytest.approx(-5.364)
    assert 1.0 / (1.0 + math.exp(-z)) == pytest.approx(0.0047, abs=5e-5)  # plain: "straight"
    assert float(study.stretched_sigmoid(z)) == pytest.approx(-0.991, abs=5e-4)  # almost full left
    assert float(study.stretched_sigmoid(z)) == pytest.approx(math.tanh(z / 2.0), abs=1e-12)


def test_the_stretched_sigmoid_is_tanh_of_half_the_sum(study):
    check = study.identity_check()
    assert check["max_abs_gap"] < 1e-12
    assert check["worked_example"]["stretched"] == check["worked_example"]["tanh_half_z"]
    assert float(study.stretched_sigmoid(0.0)) == 0.0  # the middle moves from 0.5 to 0


def test_the_stretched_policy_steers_both_ways_and_keeps_the_throttle(study):
    obs = [[0.9, 1.0, 1.0, 1.0, 0.1, 0.6, 0.0], [0.1, 1.0, 1.0, 1.0, 0.9, 0.6, 0.0]]
    action = study.StretchedSigmoidPolicy(12.0, throttle=0.24).act(obs)
    # wall close on the right (d_right 0.1): z = -12 * 0.9 + 12 * 0.1 = -9.6, so steer left
    assert action[0, 0] == pytest.approx(math.tanh(-9.6 / 2.0), abs=1e-12)
    assert action[1, 0] == pytest.approx(math.tanh(9.6 / 2.0), abs=1e-12)  # and right
    assert action[0, 0] < -0.99 and action[1, 0] > 0.99
    assert list(action[:, 1]) == [0.24, 0.24]
    plain = study.plain(12.0, "sigmoid").act(obs)
    assert plain[0, 0] > 0.0  # the plain sigmoid cannot say "left"


# ── part 3: steering inputs, one at a time (limitation L1.3) ────────────────────────────────

# the Brief's worked example: 0.1 rad pointing left (h = 0.1 / pi), rays 0.5, 0.8, 0.6, 0.4, 0.3
EXAMPLE = [0.5, 0.8, 0.6, 0.4, 0.3, 0.6, 0.1 / math.pi]


def steer_of(study, addition, weight):
    from neurodrive.core.nn.forward import forward

    return float(forward(study.steering_network(addition, weight, 0.19), EXAMPLE).output[0])


def test_the_worked_example_of_the_l13_brief(study):
    assert steer_of(study, None, 0.0) == pytest.approx(-0.984, abs=5e-4)  # tanh(-2.4)
    assert steer_of(study, "rays_30", 4.0) == pytest.approx(-0.999, abs=5e-4)  # tanh(-4.0)
    assert steer_of(study, "centre_ray", 2.0) == pytest.approx(-0.834, abs=5e-4)  # tanh(-1.2)
    assert steer_of(study, "heading_error", 8.0) == pytest.approx(-0.973, abs=5e-4)
    assert steer_of(study, "bias", 0.4) == pytest.approx(math.tanh(-2.0), abs=1e-12)
    assert steer_of(study, "speed", -1.0) == pytest.approx(math.tanh(-3.0), abs=1e-12)


def test_the_reference_network_is_s1s_neuron_at_a_fixed_throttle(study):
    from neurodrive.core.nn.forward import forward

    for t in (0.18, 0.19, 0.2275):
        out = forward(study.steering_network(None, 0.0, t), EXAMPLE).output
        assert out[1] == pytest.approx(t, abs=1e-15)
        assert out[0] == pytest.approx(math.tanh(-12 * 0.5 + 12 * 0.3), abs=1e-15)
    with pytest.raises(ValueError):
        study.steering_network("no_such_input", 1.0, 0.19)


def test_the_fastest_safe_throttle_ignores_time_outs_and_picks_the_best_weight(study):
    def r(weight, throttle, crashed, stalled=0, progress=0.9, finished=0):
        return {
            "weight": weight,
            "throttle": throttle,
            "crashed": crashed,
            "stalled": stalled,
            "progress_frac_median": progress,
            "finished": finished,
        }

    rows = [
        r(1.0, 0.18, 0),
        r(1.0, 0.19, 0),
        r(1.0, 0.20, 3),  # safe up to 0.19
        r(2.0, 0.18, 0),
        r(2.0, 0.19, 0, stalled=1),
        r(2.0, 0.20, 10),  # a stall is not safe
        r(-4.0, 0.18, 0),
        r(-4.0, 0.19, 0, progress=0.95),
        r(-4.0, 0.20, 1),  # 0.19, more progress
    ]
    assert study.fastest_safe_of([x for x in rows if x["weight"] == 2.0]) == 0.18
    assert study.fastest_safe_of([r(1.0, 0.2, 5)]) is None
    best = study.best_of(rows)["best"]
    assert best["weight"] == -4.0 and best["fastest_safe"] == 0.19


# ── part 4: sensor noise (limitation L1.4) ──────────────────────────────────────────────────


def test_the_noise_of_a_seed_is_the_same_every_time_and_differs_between_seeds(study):
    a = study.noise_rng(1.0, 3).standard_normal(5)
    assert list(a) == list(study.noise_rng(1.0, 3).standard_normal(5))
    assert list(a) != list(study.noise_rng(1.0, 4).standard_normal(5))
    assert list(a) != list(study.noise_rng(2.0, 3).standard_normal(5))


def test_a_noisy_drive_repeats_exactly_and_sigma_zero_is_the_clean_drive(study):
    net = study.driver_network("hand_neuron")
    first = study.noisy_drive(net, "train_loop_01", 2.0, 0)[:2]
    assert first == study.noisy_drive(net, "train_loop_01", 2.0, 0)[:2]
    assert first != study.noisy_drive(net, "train_loop_01", 2.0, 1)[:2]
    endings, progress, _, _ = study.noisy_drive(net, "train_loop_01", 0.0, 0)
    assert endings == ["finished"] * 10 and progress == [1.0] * 10  # S1: 10 of 10 when clean


def test_the_largest_sigma_survived_needs_every_smaller_level(study):
    def level(sigma, finished):
        return {"sigma_m": sigma, "drives": 100, "finished": finished}

    assert study.survived([level(0.25, 95), level(0.5, 90), level(1.0, 89), level(2.0, 99)]) == 0.5
    assert study.survived([level(0.25, 80), level(0.5, 100)]) == 0.0
    assert study.survived([]) is None


def test_the_worked_example_of_the_l14_brief():
    one_ray = 0.5 / 50.0  # sigma 0.5 m on a 50 m ray
    assert one_ray == pytest.approx(0.01)
    assert 12 * one_ray * math.sqrt(2) == pytest.approx(0.17, abs=5e-3)  # the steering sum
    assert 16 * one_ray == pytest.approx(0.16)  # the throttle sum


# ── part 5: physics values (limitation L1.5) ────────────────────────────────────────────────


@pytest.mark.slow
def test_drive_with_the_default_car_is_the_evolution_scorer_and_a_changed_car_differs(study):
    from neurodrive.learn.evolution.random_search import RandomSearchSettings, evaluate

    nets = [study.steering_network(None, 0.0, t) for t in (0.24, 0.30)]
    rows = study.drive_with(nets, "train_loop_01", study.car_of(None))
    result = evaluate(nets, study.load("train_loop_01"), RandomSearchSettings(spec=study.SPEC))
    for i, row in enumerate(rows):
        same = study.track_row(result.status[i], result.progress_frac[i], result.finish_time[i])
        assert row == same
    assert rows[0]["finished"] == 10  # S1: the old neuron laps the loop at 0.24
    slippery = study.drive_with(nets[:1], "train_loop_01", study.car_of(("grip", 0.75)))
    assert slippery[0] != rows[0]


def test_the_window_of_a_throttle_sweep(study):
    def row(t, finished, crashed=0, time=None):
        return {
            "throttle": t,
            "finished": finished,
            "crashed": crashed,
            "stalled": 0,
            "median_finish_time_s": time,
        }

    rows = [row(0.20, 0), row(0.21, 10, time=90.0), row(0.22, 10, time=88.0), row(0.23, 4, 6)]
    summary = study.window_of(rows)
    assert summary["window"] == [0.21, 0.22] and summary["fastest_safe"] == 0.22
    assert summary["fastest_full_finish_s"] == 88.0
    assert study.window_of([row(0.2, 0, 10)])["window"] is None


def test_the_worked_examples_of_the_l15_brief(study):
    v1 = study.car_of(None)
    assert math.sqrt(v1.a_lat_max * 22.5) == pytest.approx(14.2, abs=0.05)
    assert math.sqrt(study.car_of(("grip", 0.75)).a_lat_max * 22.5) == pytest.approx(12.3, abs=0.05)
    assert math.sqrt(study.car_of(("grip", 1.25)).a_lat_max * 22.5) == pytest.approx(15.9, abs=0.05)
    assert 0.24 * v1.a_acc / v1.drag == pytest.approx(19.2)
    assert 0.24 * v1.a_acc / study.car_of(("drag", 2.0)).drag == pytest.approx(9.6)
    assert study.car_of(("brakes", 0.5)).a_brk == pytest.approx(8.0)


# ── part 6: starting speed (limitation L1.6) ────────────────────────────────────────────────


def test_the_worked_example_of_the_l16_brief(study):
    # the old neuron started at 30 m/s sheds its extra speed over 19.2 m/s by e^(-0.1 t)
    assert 19.2 + 10.8 * math.exp(-0.1) == pytest.approx(28.97, abs=5e-3)
    assert 19.2 + 10.8 * math.exp(-0.5) == pytest.approx(25.75, abs=5e-3)
    assert (1 - 0.1 / 30) ** 30 == pytest.approx(math.exp(-0.1), abs=2e-4)
    _, rec, _ = study.speed_run(study.driver_network("hand_neuron"), "train_loop_01", 30.0)
    assert rec.v[0, 0] == pytest.approx(30.0)
    alive = rec.alive[30]
    assert rec.v[30, alive] == pytest.approx(19.2 + 10.8 * (1 - 0.1 / 30) ** 30, abs=1e-9)


def test_starting_speed_zero_is_the_usual_start(study):
    net = study.driver_network("hand_neuron")
    summary, rec, _ = study.speed_run(net, "train_loop_01", 0.0)
    usual, _, _ = study.exam_run(study.load("train_loop_01"), study.MLPPolicy(net))
    assert summary == usual and rec.v[0, 0] == 0.0


# ── part 7: the radius the car really drove (limitation L1.7) ───────────────────────────────


def test_the_driven_radius_of_a_circle_is_its_radius(study):
    s = np.arange(0.0, 120.0, 0.6)  # metres driven, one point every 0.6 m
    for radius in (20.0, 39.3):
        psi = -s / radius  # a right-hand circle: the heading turns 1 / r radians per metre
        assert study.driven_radius(s, psi) == pytest.approx(radius, abs=0.1)
        assert study.last_metres_radius(s, psi) == pytest.approx(radius, abs=0.1)
    assert study.driven_radius(s, np.zeros_like(s)) > 1e6  # a straight


def test_the_worked_example_of_the_l17_brief():
    assert math.sqrt(9 * 17.5) == pytest.approx(12.5, abs=0.05)  # S1b's grip speed at T1-T2
    assert 18.8**2 / 9 == pytest.approx(39.3, abs=0.05)  # the widest-turning radius at 18.8 m/s


def test_the_measure_floor_holds_on_a_circle_at_its_grip_speed_and_not_above(study):
    s = np.arange(0.0, 100.0, 0.5)
    psi = -s / 20.0
    at_limit = np.full_like(s, math.sqrt(9 * 20.0))  # 13.4 m/s on 20 m: exactly the grip limit
    assert study.measure_floor_ok(s, psi, at_limit)
    assert not study.measure_floor_ok(s, psi, at_limit * 1.1)  # impossible in physics v1
