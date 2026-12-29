"""Guards for Study S12b part 2 (limitation L12.2): the configs change only the practice, the
Brief's worked examples (the lap difference, R3), the judging of U1-U4 and the failure pick."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(20, 30))


@pytest.fixture(scope="module")
def study():
    path = ROOT / "scripts" / "study_s12b_part2.py"
    spec = importlib.util.spec_from_file_location("study_s12b_part2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _twin(method: str) -> dict:
    section = "environment" if method == "ppo" else "fitness"
    return {"method": method, "seed": 20, "tag": f"s13-{method}-s20", section: {"tracks": ["a"]}}


@pytest.mark.parametrize("method", ["ga", "es", "ppo"])
def test_a_config_adds_only_the_practice(study, method):
    twin = _twin(method)
    mine = study.study_config(twin, method, 20)
    section = "environment" if method == "ppo" else "fitness"
    assert mine["tag"] == f"s12b-{method}-s20"
    assert mine[section]["disturb"] == {
        "noise_m": [0.0, 2.0],
        "grip": [0.7, 1.0],
        "drag": [0.75, 1.5],
        "brakes": [0.5, 1.0],
    }
    assert mine.get("checkpoint_every") == (None if method == "ppo" else 1)
    study.check_config(twin, mine)  # allowed
    assert "disturb" not in twin[section]  # the twin's config is not touched
    worse = {**mine, "seed": 21}
    with pytest.raises(ValueError, match="more than the practice"):
        study.check_config(twin, worse)


def test_the_briefs_lap_example(study):
    new = {"a#0": 36.0, "b#1": 37.0, "c#2": 40.0}
    old = {"a#0": 35.5, "b#1": 36.0}
    assert study.lap_difference(new, old) == pytest.approx(0.75)
    assert study.lap_difference({"a#0": 1.0}, {"b#1": 1.0}) is None


def test_the_briefs_r3_example():
    assert (0.90 + 0.70 + 0.80) / 3 == pytest.approx(0.80)


def _rows(new_b: float, new_r3: float, new_q: float, lap_slower: float) -> dict:
    """Ten seed pairs per method: the twin constant, the new runs offset by a little noise."""

    def row(b: float, r3: float, q: float, lap: float, seed: int) -> dict:
        return {
            "B": b,
            "R3": r3,
            "R3_share": r3,
            "Q_circuits": q,
            "laps": {"road#0": lap},
            "seed": seed,
            "run_id": f"r{seed}",
            "unit": 1,
            "by_size": {"noise": [r3] * 5, "grip": [r3] * 5, "drag": [r3] * 4},
        }

    wobble = [(-1) ** k * 0.001 * k for k in range(10)]
    return {
        "new": {
            a: {
                s: row(new_b + w, new_r3 + w, new_q + w, 40.0 + lap_slower + w, s)
                for s, w in zip(SEEDS, wobble, strict=True)
            }
            for a in ("ga", "es", "ppo")
        },
        "twin": {a: {s: row(0.1, 0.8, 0.4, 40.0, s) for s in SEEDS} for a in ("ga", "es", "ppo")},
    }


def test_the_predictions_are_judged_as_the_brief_says(study):
    up = study.judge(_rows(0.3, 0.9, 0.6, 0.5))
    assert up["U1"]["holds"] and up["U2"]["holds"] and up["U3"]["holds"]
    assert up["U3"]["clearly_higher"] == 3
    assert up["U4"]["judged"] and up["U4"]["holds"]
    same = study.judge(_rows(0.1, 0.8, 0.4, 1.5))
    assert not same["U1"]["holds"] and not same["U3"]["holds"]
    assert same["U4"]["judged"] and same["U4"]["holds"] is False  # 1.5 s slower is too much


def test_u4_with_too_few_pairs_is_not_judgeable(study):
    rows = _rows(0.3, 0.9, 0.6, 0.5)
    for s in SEEDS[:6]:  # ES keeps 4 pairs where both finish
        rows["new"]["es"][s]["laps"] = {"other#9": 40.0}
    u4 = study.judge(rows)["U4"]
    assert u4["by_method"]["es"]["pairs"] == 4 and u4["by_method"]["es"]["holds"] is None
    assert u4["by_method"]["ga"]["holds"] is True
    assert not u4["judged"] and u4["holds"] is None
    for s in SEEDS[:6]:  # one judged method failing makes U4 fail even so
        rows["new"]["ga"][s]["laps"] = {"road#0": 45.0}
    assert study.judge(rows)["U4"]["holds"] is False


def test_the_failure_is_the_largest_fall_in_r3(study):
    rows = _rows(0.3, 0.9, 0.6, 0.0)
    rows["new"]["es"][24]["R3"] = 0.5  # the largest fall below the twin's 0.8
    rows["new"]["es"][24]["by_size"]["grip"][3] = 0.1
    picked = study.pick_failure(rows)
    assert (picked["arm"], picked["seed"]) == ("es", 24)
    assert picked["kind"] == "grip" and picked["size"] == study.s12().SIZES["grip"][3]
    assert picked["R3_new_minus_twin"] == pytest.approx(-0.3)
