"""Guards for Study S2e (limitation L2.1): the blind configs change only the blind input, every
blind run starts from its twin's network minus the heading error's 16 weights, and the Brief's
worked examples and predictions on made-up numbers."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.blind import blinded
from neurodrive.env.track import Track
from neurodrive.experiment.config import load_config, parse_config, resolved
from neurodrive.experiment.runner import learner_from_config
from neurodrive.learn.supervised.demos import record_expert, road_file, save_dataset

ROOT = Path(__file__).resolve().parents[2]
SEED = 20
ARMS = ("imitation", "ga", "ppo")


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s2e", ROOT / "scripts" / "study_s2e.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def twin_of(arm: str) -> dict:
    """A twin's config: the shipped YAML (each S11 twin of these three was made from it),
    resolved, with seed 20."""
    return resolved(load_config(ROOT / "configs" / f"{arm}.yaml", seed=SEED))


# ── the configs ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("arm", ARMS)
def test_a_config_changes_only_the_blind_input_budget_and_tag(study, arm):
    twin = twin_of(arm)
    mine = study.s2e_config(twin, arm, SEED)
    changed = study.s13().changed_keys(twin, mine)
    assert changed <= study.ALLOWED and "network.blind_inputs" in changed
    assert mine["tag"] == f"s2e-{arm}-s{SEED}"
    assert mine["network"]["blind_inputs"] == ["heading_error"]
    if "budget" in mine:
        assert mine["budget"]["env_steps"] == 10_000_000
    study.check_config(twin, mine)
    assert parse_config(mine).network.blind_indices == (6,)
    assert twin == twin_of(arm)  # the twin's config is not touched


def test_a_config_that_changes_anything_else_or_is_not_blind_is_refused(study):
    twin = twin_of("ga")
    mine = study.s2e_config(twin, "ga", SEED)
    mine["variation"]["mutation_rate"] = 0.05
    with pytest.raises(ValueError, match="variation.mutation_rate"):
        study.check_config(twin, mine)
    seeing = study.s2e_config(twin, "ga", SEED)
    seeing["network"]["blind_inputs"] = ["speed"]
    with pytest.raises(ValueError, match="blind to heading_error only"):
        study.check_config(twin, seeing)
    with pytest.raises(ValueError, match="the twin of ga seed 21"):
        study.s2e_config(twin, "ga", SEED + 1)


# ── a blind run starts from its twin's network minus 16 weights ─────────────────────────────


@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> tuple[Path, str]:
    """A small expert dataset on one training road (4 starts, 1 lap each)."""
    folder = tmp_path_factory.mktemp("demos")
    road = Track.from_json(road_file("train_gentle_01"))
    data = record_expert(road, start_fractions=(0.0, 0.25, 0.5, 0.75), lateral_offsets=(0.0,),
                         random_starts=0, target_laps=1, seed=0)  # fmt: skip
    return folder, save_dataset(data, folder, "one").name


@pytest.mark.parametrize("arm", ARMS)
def test_the_blind_run_starts_from_its_twins_network_without_the_heading_error(study, arm, dataset):
    folder, name = dataset
    twin = twin_of(arm)
    if arm == "imitation":
        twin["data"]["dataset"], twin["data"]["sha256"] = name, None
    mine = study.s2e_config(twin, arm, SEED)
    seeing = learner_from_config(twin, datasets_dir=folder).current_networks()[0]
    blind = learner_from_config(mine, datasets_dir=folder).current_networks()[0]
    assert np.array_equal(blind.flatten(), blinded(seeing, [6]).flatten())
    assert np.all(blind.weights[0][:, 6] == 0.0) and np.any(seeing.weights[0][:, 6] != 0.0)


# ── the worked examples ─────────────────────────────────────────────────────────────────────


def test_the_gain_on_the_briefs_example(study):
    s7 = study.script("study_s7")
    seeing, blind = [0.83, 0.80, 0.85], [0.80, 0.82, 0.70]
    d = s7.paired(blind, seeing, 2026)
    assert d["estimate"] == pytest.approx(-0.03)  # differences -0.03, +0.02, -0.15


def test_the_first_lap_in_experience_and_for_imitation_in_epochs(study):
    points = [
        {"unit": 2, "X": 2.0e6, "T": 0.7, "L": None},
        {"unit": 4, "X": 4.0e6, "T": 0.9, "L": None},
        {"unit": 6, "X": 6.0e6, "T": 1.0, "L": 33.0},
        {"unit": 9, "X": 9.0e6, "T": 1.0, "L": 31.5},
    ]
    assert study.first_lap(points, "ga") == 6.0e6
    assert study.first_lap(points, "imitation") == 6
    assert study.first_lap(points[:2], "ppo") == math.inf
    assert study.training_lap(points) == 31.5
    assert study.training_lap(points[:2]) is None


def test_the_briefs_median_with_never_above_everything():
    """Brief: blind X_lap 5, 7, 9, 12 M and never: the median is 9 M, above 2 x 4.26 M."""
    assert float(np.median([5e6, 7e6, 9e6, 12e6, math.inf])) == 9e6 > 2 * 4.26e6


# ── the predictions on made-up numbers ──────────────────────────────────────────────────────


def made_up(over: dict | None = None) -> tuple[dict, dict]:
    """Every method laps on all 10 seeds within twice its twin's cost; imitation loses 0.02,
    the GA 0.05, PPO 0.15 clearly; imitation stays clearly ahead of both."""

    def c(estimate: float, sign: int) -> dict:
        return {"estimate": estimate, "sign": sign}

    gains = {"imitation": c(-0.02, 0), "ga": c(-0.05, -1), "ppo": c(-0.15, -1)}
    with_cost = {"imitation": 2.0, "ga": 4.26e6, "ppo": 0.45e6}
    stats = {
        arm: {
            "delta_test": {"all": gains[arm]},
            "laps": {"blind": 10, "with": 10},
            "first_lap_raw": {"blind": [1.5 * with_cost[arm]] * 10, "with": [with_cost[arm]] * 10},
        }
        for arm in ARMS
    }
    for (arm, key), value in (over or {}).items():
        stats[arm][key] = value
    order = {"imitation_vs_blind": {a: c(0.2, 1) for a in ("ga", "ppo")}}
    return stats, order


def test_every_prediction_holds_on_the_made_up_numbers(study):
    verdict = study.judge(*made_up())
    assert {k: v["holds"] for k, v in verdict.items()} == {f"H{i}": True for i in range(1, 5)}
    assert verdict["H1"]["per_method"]["ga"]["limit"] == pytest.approx(8.52e6)


def test_h1_needs_eight_laps_and_at_most_twice_the_cost(study):
    stats, order = made_up()
    stats["ppo"]["laps"]["blind"] = 7
    assert not study.judge(stats, order)["H1"]["holds"]
    stats, order = made_up()
    stats["ga"]["first_lap_raw"]["blind"] = [8.0e6] * 4 + [math.inf] * 6
    verdict = study.judge(stats, order)
    assert not verdict["H1"]["holds"]  # the median is "never"
    assert verdict["H1"]["per_method"]["ga"]["median_first_lap_blind"] is None
    stats, order = made_up()
    stats["imitation"]["first_lap_raw"]["blind"] = [5.0] * 10  # epoch 5 > 2 x epoch 2
    assert not study.judge(stats, order)["H1"]["per_method"]["imitation"]["holds"]


def test_h2_allows_a_drop_of_at_most_a_tenth(study):
    stats, order = made_up()
    stats["imitation"]["delta_test"]["all"]["estimate"] = -0.10
    assert study.judge(stats, order)["H2"]["holds"]
    stats["imitation"]["delta_test"]["all"]["estimate"] = -0.11
    assert not study.judge(stats, order)["H2"]["holds"]


def test_h3_needs_ppo_below_imitation_and_clearly_below_zero(study):
    stats, order = made_up()
    stats["ppo"]["delta_test"]["all"] = {"estimate": -0.15, "sign": 0}
    assert not study.judge(stats, order)["H3"]["holds"]
    stats, order = made_up()
    stats["ppo"]["delta_test"]["all"] = {"estimate": -0.01, "sign": -1}  # above imitation's
    assert not study.judge(stats, order)["H3"]["holds"]


def test_h4_fails_when_one_gap_closes(study):
    stats, order = made_up()
    order["imitation_vs_blind"]["ppo"] = {"estimate": 0.05, "sign": 0}
    verdict = study.judge(stats, order)
    assert not verdict["H4"]["holds"] and verdict["H4"]["imitation_clearly_ahead"]["ppo"] == 0


# ── the failure pick ────────────────────────────────────────────────────────────────────────


def row(arm: str, seed: int, lost: float, tight: float = 0.5) -> dict:
    side = {"run_id": f"{arm}-{seed}", "valid": {"unit": 3}, "Q_test_tight": tight}
    return {"arm": arm, "seed": seed, "lost": lost, "blind": side, "with": side}


def test_the_failure_is_the_largest_loss_then_the_lowest_seed_then_the_arm_order(study):
    rows = [row("ppo", 21, 0.04), row("ppo", 22, 0.08), row("ga", 23, 0.08)]
    picked = study.pick_failure(rows)
    assert (picked["arm"], picked["seed"], picked["lost_any"]) == ("ppo", 22, True)
    rows.append(row("imitation", 22, 0.08))  # imitation comes before PPO
    assert study.pick_failure(rows)["arm"] == "imitation"


def test_without_a_loss_the_failure_is_the_lowest_tight_q(study):
    rows = [row("ppo", 21, -0.1, 0.4), row("ga", 22, -0.2, 0.3), row("imitation", 20, -0.05, 0.6)]
    picked = study.pick_failure(rows)
    assert (picked["arm"], picked["lost_any"]) == ("ga", False)
