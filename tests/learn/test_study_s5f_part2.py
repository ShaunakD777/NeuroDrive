"""Guards for Study S5f part 2 (limitation L6.3): counting gradient steps on the Brief's worked
example, matching a clone's epochs to DAgger's rounds, the only config changes a clone may have,
the validation pick, the verdicts on made-up numbers, and the rule that picks the failure."""

import importlib.util
from pathlib import Path

import pytest

from neurodrive.experiment.config import load_config, resolved

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    path = ROOT / "scripts" / "study_s5f_part2.py"
    spec = importlib.util.spec_from_file_location("study_s5f_part2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── counting steps ──────────────────────────────────────────────────────────────────────────


def test_the_steps_of_the_worked_example(study):
    assert [study.batches(n) for n in (256, 257, 1000)] == [1, 2, 4]
    rounds = study.steps_by_round([25_600, 38_400, 51_200])  # 100, 150 and 200 batches an epoch
    assert rounds == [3_000, 7_500, 13_500]
    assert study.epochs_for(13_500, 100) == 135  # not 90


def test_an_epoch_is_matched_to_every_round(study):
    saved = list(range(0, 137, 3))
    assert study.matched_units([3_000, 7_500, 13_500], 100, saved) == [30, 75, 135]
    assert study.matched_units([3_000, 7_500], 100, list(range(0, 100, 4))) == [28, 76]
    assert study.matched_units([3_000], 700, [0, 1, 4, 5]) == [4]  # 2,800 is nearer than 3,500


# ── the configs ─────────────────────────────────────────────────────────────────────────────


def twin() -> dict:
    data = resolved(load_config(ROOT / "configs" / "imitation.yaml", seed=20))
    data["data"]["sha256"] = "x"
    return data


def test_a_clone_changes_only_its_training(study):
    for arm in study.ARMS:
        mine = study.clone_config(twin(), "ten", arm, 20, 831, "larger")
        study.check_config(twin(), mine, arm)
        assert mine["training"]["epochs"] == 831 and not mine["exams"]
        assert (mine["data"]["dataset"] == "larger") == (arm == "labels")
    mine["optimizer"]["learning_rate"] = 0.01
    with pytest.raises(ValueError, match="learning_rate"):
        study.check_config(twin(), mine, "labels")


def test_the_steps_clone_may_not_change_its_data(study):
    mine = study.clone_config(twin(), "ten", "labels", 20, 831, "larger")
    with pytest.raises(ValueError, match="data.dataset"):
        study.check_config(twin(), mine, "steps")


def test_a_wrong_twin_is_refused(study):
    with pytest.raises(ValueError, match="seed 21"):
        study.clone_config(twin(), "ten", "steps", 21, 831, "larger")


# ── the pick, the verdicts and the failure ──────────────────────────────────────────────────


def test_the_pick_is_the_earliest_of_the_best(study):
    assert study.best({0: 0.1, 3: 0.8, 6: 0.8, 9: 0.5}) == 3


def test_the_verdicts(study):
    def c(sign: int) -> dict:
        return {"estimate": 0.1 * sign, "sign": sign}

    def gains(one: tuple[int, int], ten: tuple[int, int]) -> dict:
        return {
            s: dict(zip(study.ARMS, map(c, signs), strict=True))
            for s, signs in (("one", one), ("ten", ten))
        }

    rounds = {"dagger": [0.1] * 3 + [0.9] * 8, "steps": [0.3] * 11, "labels": [0.5] * 11}

    def held(g: dict, v: dict = rounds) -> list[str]:
        return [name for name, p in study.judge(g, v).items() if p["holds"]]

    assert held(gains((0, 0), (1, 1))) == ["D1", "D2", "D3", "D4"]
    assert held(gains((0, 1), (1, 0))) == ["D1", "D4"]  # one clear difference on one road
    late = rounds | {"labels": [0.5] * 10 + [0.9]}  # level in the last round is not above
    assert held(gains((0, 0), (0, 0)), late) == ["D3"]
    assert study.judge(gains((0, 0), (0, 0)), late)["D4"]["rounds_above_both"] == list(range(3, 10))


def test_the_failure_is_the_clone_that_lost_most_on_ten_roads(study):
    def row(setting: str, seed: int, dagger: float, labels: float) -> dict:
        return {
            "setting": setting,
            "seed": seed,
            "dagger": {"Q_test": dagger},
            "labels": {"Q_test": labels},
        }

    rows = [row("one", 20, 1.0, 0.0), row("ten", 20, 1.0, 0.75), row("ten", 21, 0.75, 0.5)]
    assert study.pick_failure(rows) == {"seed": 20, "lost": 0.25, "lost_any": True}
    none = study.pick_failure([row("ten", 20, 0.5, 0.75), row("ten", 21, 0.5, 0.5)])
    assert (none["seed"], none["lost_any"]) == (21, False)
