"""Guards for Study S5g (limitation L6.4): the mixed driver and the cause table on the Brief's
worked examples, which two networks of a run are compared, the expert's highest speed at a place,
V_late and the gain, the remedies' configs and worked decay numbers, the verdicts on made-up
numbers, and the rule that picks the failure."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.env.policies import MLPPolicy
from neurodrive.experiment.config import load_config, resolved

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s5g", ROOT / "scripts" / "study_s5g.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def always(steer: float, throttle: float) -> Network:
    """A network that gives this action whatever it sees: no weights, only output biases."""
    return Network(
        NetworkSpec((7, 2), hidden_activation="tanh", output_activation="tanh"),
        [np.zeros((2, 7))],
        [np.arctanh([steer, throttle])],
    )


# ── the swap test ───────────────────────────────────────────────────────────────────────────


def test_a_mixed_driver_takes_one_output_from_each_network(study):
    early, late, seen = always(0.1, 0.2), always(-0.3, 0.9), np.zeros((3, 7))
    acts = {name: p.act(seen) for name, p in study.mixes(early, late).items()}
    assert acts["early"][0] == pytest.approx([0.1, 0.2])
    assert acts["late"][0] == pytest.approx([-0.3, 0.9])
    assert acts["late_steer"][0] == pytest.approx([-0.3, 0.2])
    assert acts["late_throttle"][2] == pytest.approx([0.1, 0.9])
    assert np.array_equal(acts["late"], MLPPolicy(late).act(seen))  # unmixed: the network itself


def test_the_cause_table(study):
    def cause(late: int, late_steer: int, late_throttle: int) -> str:
        return study.cause_of(
            {"early": 10, "late": late, "late_steer": late_steer, "late_throttle": late_throttle}
        )

    assert cause(0, 9, 1) == "throttle"  # the Brief's worked example
    assert cause(0, 1, 9) == "steering"
    assert cause(0, 5, 5) == "both"  # 5 of 10 is not more than half
    assert cause(5, 6, 6) == "only together"
    assert cause(6, 10, 0) == "no collapse"


def test_which_two_networks_are_compared(study):
    training = {0: 1.0, 1: 0.6, 2: 1.0, 3: 1.0, 150: 0.0, 200: 0.4, 250: 0.0, 280: 0.0, 300: 1.0}
    loss = {1: 0.1, 2: 0.1, 3: 0.09, 150: 0.001, 200: 0.006, 250: 0.005, 280: 0.004, 300: 0.003}
    assert study.early_unit(training) == 2  # the untrained network never counts
    assert study.late_unit(training, loss) == 280  # the fewest finished, then the lowest loss


# ── arriving too fast ───────────────────────────────────────────────────────────────────────


def test_the_experts_top_speed_at_a_place(study):
    places = np.array([96.0, 100.0, 104.9, 105.1, 300.0, 999.0])
    speeds = np.array([19.0, 21.0, 24.0, 30.0, 28.0, 12.0])
    assert study.top_speed_near(100.0, places, speeds, 1000.0) == 24.0  # 28 is too fast, 23 not
    assert study.top_speed_near(2.0, places, speeds, 1000.0) == 12.0  # across the start line
    with pytest.raises(ValueError, match="never passed"):
        study.top_speed_near(600.0, places, speeds, 1000.0)


def test_a_seeds_reading(study):
    def drive(excess: float, status: str = "crashed") -> dict:
        return {
            "start_index": 0,
            "status": status,
            "end_s_m": 570.0,
            "speed_mps": 24.0 + excess,
            "excess_mps": excess,
            "too_fast": excess > 0,
            "action": [-0.2, 0.9],
            "expert": [-0.3, -1.0],
        }

    late = {"finished": dict(early=10, late=0, late_steer=9, late_throttle=1), "progress": {}}
    other = {"finished": dict(early=10, late=0, late_steer=2, late_throttle=1)}
    made = {
        **dict.fromkeys(("set", "seed", "run_id", "early_unit", "late_unit"), "x"),
        **dict.fromkeys(("val_loss", "weights_norm"), {}),
        "late": late,
        "others": [other, late],
        "failed_drives": [drive(4.0), drive(2.0), drive(-1.0), drive(-3.0, "stalled")],
    }
    row = study.cause_row(made)
    assert row["cause"] == "throttle" and row["other_epochs"] == {"both": 1, "throttle": 1}
    assert row["too_fast_share"] == 0.5 and row["median_excess_mps"] == 0.5
    assert row["statuses"] == {"crashed": 3, "stalled": 1}
    assert row["median_steer_error"] == pytest.approx(0.1)


# ── the remedies ────────────────────────────────────────────────────────────────────────────


def test_a_remedy_changes_one_setting_of_its_twin(study):
    twin = resolved(load_config(ROOT / "configs" / "imitation.yaml", seed=20))
    changed = study.script("study_s13").changed_keys
    made = {arm: study.s5g_config(twin, arm, 20) for arm in study.ARMS}
    assert changed(twin, made["decay01"]) == {"tag", "optimizer.weight_decay"}
    assert changed(twin, made["decay1"]) == {"tag", "optimizer.weight_decay"}
    assert changed(twin, made["falling"]) == {"tag", "optimizer.lr_half_life"}
    assert "weight_decay" not in twin["optimizer"]  # the twin itself is left alone


def test_the_worked_numbers_of_the_remedies(study):
    rate, arms = 0.003, study.ARMS
    steps_to_half = np.log(2) / (rate * arms["decay01"]["weight_decay"])
    assert steps_to_half == pytest.approx(2310, abs=1)
    assert steps_to_half / 123 == pytest.approx(19, abs=0.5)  # epochs
    after_100_epochs = rate * 2 ** (-12_300 / arms["falling"]["lr_half_life"])
    assert after_100_epochs == pytest.approx(0.0001, abs=2e-6)


def test_v_late_and_the_gain_of_the_worked_example(study):
    twin = study.late_mean({0: 0.0, 50: 0.9, 51: 0.5, 100: 0.3, 300: 0.1})
    remedy = study.late_mean({0: 0.0, 50: 0.9, 51: 0.8, 100: 0.7, 300: 0.6})
    assert twin == pytest.approx(0.30)
    assert remedy - twin == pytest.approx(0.40)


def test_v_of_a_checkpoint_is_the_mean_of_its_road_table(study):
    tracks = [{"episodes": [{"progress_frac": p}] * 5} for p in (1, 1, 1, 0.8, 0.4, 0.2, 0.4, 0)]
    table = study.road_table({"tracks": tracks})
    assert table.shape == (4, 2) and table[1, 1] == pytest.approx(0.8)
    bands = study.s11().BANDS
    value = study.s11().seed_values(study.s11().quality(table[None]), bands["all"])[0]
    assert value == pytest.approx(table.mean()) == pytest.approx(0.6)


# ── the verdicts and the failure ────────────────────────────────────────────────────────────


def test_the_verdicts(study):
    def held(shares: list[float], throttle: tuple[int, int], v_sign: int, q_sign: int) -> list[str]:
        causes = [
            {"set": name, "cause": "throttle" if i < n else "both", "too_fast_share": shares[k]}
            for k, (name, n) in enumerate(zip(study.SETS, throttle, strict=True))
            for i in range(10)
        ]
        gain = {"V_late": {"sign": v_sign}, "Q_test": {"all": {"sign": q_sign}}}
        return [k for k, p in study.judge(causes, {"decay01": gain}).items() if p["holds"]]

    assert held([0.9, 0.8], (10, 8), 1, 0) == ["C1", "C2", "C3", "C4"]
    assert held([0.5, 0.5], (10, 7), 0, 1) == ["C4"]  # half is not most; one set below 8
    assert held([0.6, 0.6], (7, 10), -1, -1) == ["C1"]


def test_the_failure_is_the_largest_fall_of_v(study):
    rows = [
        {"seed": 20, "V_best": 0.9, "V_last": 0.5},
        {"seed": 21, "V_best": 0.75, "V_last": 0.25},
        {"seed": 22, "V_best": 1.0, "V_last": 0.5},
    ]
    assert study.pick_failure(rows) == 21


# ── post hoc ────────────────────────────────────────────────────────────────────────────────


def test_the_control_pairs_are_evenly_spaced_healthy_epochs(study):
    healthy = {u: 1.0 for u in range(10, 19)}  # nine of them after E = 2
    training = {0: 0.0, 1: 0.5, 2: 1.0, 5: 0.9, **healthy, 300: 0.0}
    assert study.control_units(training, 2) == [10, 12, 14, 16, 18]
    assert study.control_units({2: 1.0, 5: 1.0, 8: 0.9, 11: 1.0}, 2) == [5, 11]
    assert study.control_units({2: 1.0, 5: 0.0}, 2) == []


def test_the_control_counts_the_mixes_that_lap(study):
    def pair(unit: int, steer: int, throttle: int) -> dict:
        return {"unit": unit, "finished": {"late_steer": steer, "late_throttle": throttle}}

    runs = [
        {"set": "S10", "seed": 20, "early_unit": 2, "pairs": [pair(5, 10, 10), pair(60, 9, 0)]},
        {"set": "S10", "seed": 21, "early_unit": 1, "pairs": [pair(90, 5, 6)]},
    ]
    made = study.control_summary(runs)
    assert made["all"] == {"pairs": 3, "late_steer": 2, "late_throttle": 2}
    assert made["from_v_from"] == {"pairs": 2, "late_steer": 1, "late_throttle": 1}
    assert made["per_run"][0]["pairs"] == [[5, 10, 10], [60, 9, 0]]


def test_one_output_beside_the_expert(study):
    class Expert:
        def act(self, seen):
            return np.tile([0.5, -0.5], (len(seen), 1))

    network, seen = always(0.1, 0.2), np.zeros((2, 7))
    assert study.BesideExpert(network, 0, Expert()).act(seen)[1] == pytest.approx([0.1, -0.5])
    assert study.BesideExpert(network, 1, Expert()).act(seen)[1] == pytest.approx([0.5, 0.2])


def test_a_test_beside_the_expert_counts_only_if_healthy_networks_pass_it(study):
    def pair(unit: int, steering: int, throttle: int) -> dict:
        return {"unit": unit, "beside_expert": {"steering": steering, "throttle": throttle}}

    late = {"late_unit": 300, "late_beside_expert": {"steering": 10, "throttle": 0}}
    run = {"set": "S10", "seed": 20, "late_finished": 0, **late}
    run["pairs"] = [pair(5, 0, 0)] + [pair(60 + i, 10, 10 if i < 8 else 0) for i in range(10)]
    made = study.expert_summary([run, run | {"late_finished": 9}])
    assert made["healthy_from_v_from"] == {"networks": 20, "steering": 20, "throttle": 16}
    assert made["counts"] == {"steering": True, "throttle": False}  # 16 of 20 is below 0.9
    assert made["late"] == {"networks": 1, "steering": 1, "throttle": 0}  # the one that laps is out


def test_a_remedy_is_compared_with_its_twin_at_the_same_loss(study):
    twin = {"units": [0, 20, 60, 300], "loss_of": [None, 0.06, 0.04, 0.005]}
    twin["V_of"] = [0.0, 0.8, 0.5, 0.2]
    remedy = {"units": [0, 20, 60, 300], "loss_of": [None, 0.07, 0.061, 0.052]}
    remedy["V_of"] = [0.0, 0.9, 0.7, 0.6]
    made = study.same_loss(remedy, twin)  # epochs 60 and 300, both nearest the twin's epoch 20
    assert made == pytest.approx({"remedy": 0.65, "twin": 0.8, "twin_epoch": 20.0})
