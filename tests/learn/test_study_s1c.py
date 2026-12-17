"""Guards for Study S1c part 1 (docs/studies/S1c.md, limitation L1.1): the throttle neuron's
worked example, the aim speed, the grid, the rule that chooses a setting, and the baseline file
the script writes."""

import importlib.util
import math
import sys
from pathlib import Path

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
