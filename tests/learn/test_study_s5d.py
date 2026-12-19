"""Guards for Study S5d (limitation L5.3): the configs change only the teacher, the datasets are the
teachers on the twins' starts, every new run starts from its twin's network, and the Brief's worked
examples and predictions on made-up numbers."""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.experts import EXPERTS
from neurodrive.env.track import Track
from neurodrive.experiment.config import load_config, parse_config, resolved
from neurodrive.experiment.runner import learner_from_config
from neurodrive.learn.supervised.demos import record_expert, road_file, save_dataset

ROOT = Path(__file__).resolve().parents[2]
SEED = 20
YAML = {"imitation": "imitation", "dagger": "dagger_wide"}


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s5d", ROOT / "scripts" / "study_s5d.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def twin_of(method: str) -> dict:
    """A twin's config: the shipped YAML S11's twin was made from, resolved, with seed 20."""
    return resolved(load_config(ROOT / "configs" / f"{YAML[method]}.yaml", seed=SEED))


def dataset_id(study, teacher: str) -> str:
    return f"20261219-000000-{study.KIND_OF[teacher]}-s5d"


# ── the configs ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["imitation", "dagger"])
@pytest.mark.parametrize("teacher", ["racing", "full"])
def test_a_config_changes_only_the_teacher(study, teacher, method):
    twin = twin_of(method)
    mine = study.s5d_config(twin, teacher, method, SEED, dataset_id(study, teacher))
    changed = study.s13().changed_keys(twin, mine)
    assert changed <= study.ALLOWED and "data.dataset" in changed
    assert mine["tag"] == f"s5d-{teacher}-{method}-s{SEED}"
    study.check_config(twin, mine, teacher)
    if method == "dagger":
        labeller = learner_from_labels(mine)
        assert labeller == EXPERTS[study.KIND_OF[teacher]]
    assert twin == twin_of(method)  # the twin's config is not touched


def learner_from_labels(data: dict):
    """The parameters of the expert a DAgger config labels with."""
    from neurodrive.experiment.config import to_dagger_settings

    return to_dagger_settings(parse_config(data)).expert


def test_a_config_that_changes_anything_else_or_mixes_teachers_is_refused(study):
    twin = twin_of("dagger")
    good = study.s5d_config(twin, "racing", "dagger", SEED, dataset_id(study, "racing"))
    other = copy.deepcopy(good)
    other["optimizer"]["learning_rate"] = 0.5
    with pytest.raises(ValueError, match="optimizer.learning_rate"):
        study.check_config(twin, other, "racing")
    wrong = copy.deepcopy(good)
    wrong["data"]["dataset"] = dataset_id(study, "full")
    with pytest.raises(ValueError, match="racing_expert dataset"):
        study.check_config(twin, wrong, "racing")
    mixed = copy.deepcopy(good)
    mixed["dagger"]["expert"] = "racing_full"
    with pytest.raises(ValueError, match="labels must come from the racing teacher"):
        study.check_config(twin, mixed, "racing")
    with pytest.raises(ValueError, match="the twin of dagger seed 21"):
        study.s5d_config(twin, "racing", "dagger", SEED + 1, dataset_id(study, "racing"))


# ── the datasets and the first network ──────────────────────────────────────────────────────


def made_up_meta(kind: str) -> dict:
    episode = {"start_s0_m": 1.0, "start_lateral_m": 0.5, "start_heading_offset_rad": 0.0,
               "start_speed_mps": 0.0, "status": "finished"}  # fmt: skip
    return {"teacher": {"kind": kind}, "track": "train_loop_01", "episodes": [episode] * 2}


def test_a_dataset_must_be_the_right_teacher_from_the_twins_starts(study):
    source, good = made_up_meta("expert"), made_up_meta("racing_expert")
    study.check_dataset(good, source, "racing")
    with pytest.raises(SystemExit, match="not the full expert"):
        study.check_dataset(good, source, "full")
    moved = copy.deepcopy(good)
    moved["episodes"] = [{**moved["episodes"][0], "start_s0_m": 2.0}, moved["episodes"][1]]
    with pytest.raises(SystemExit, match="not the racing expert"):
        study.check_dataset(moved, source, "racing")
    crashed = copy.deepcopy(good)
    crashed["episodes"] = [{**crashed["episodes"][0], "status": "offtrack"}] * 2
    with pytest.raises(SystemExit, match="did not finish"):
        study.check_dataset(crashed, source, "racing")


def test_a_run_starts_from_its_twins_network_whoever_teaches(study, tmp_path):
    road = Track.from_json(road_file("train_gentle_01"))
    recipe = {"start_fractions": (0.0, 0.5), "lateral_offsets": (0.0,), "random_starts": 0}
    names = {}
    for kind, params in EXPERTS.items():
        data = record_expert(road, **recipe, target_laps=1, seed=0, params=params)
        names[kind] = save_dataset(data, tmp_path, "s5d").name
    for method in ("imitation", "dagger"):
        twin = twin_of(method)
        twin["data"]["dataset"], twin["data"]["sha256"] = names["expert"], None
        first = learner_from_config(twin, datasets_dir=tmp_path).current_networks()[0]
        for teacher in study.TEACHERS:
            name = names[study.KIND_OF[teacher]]
            mine = study.s5d_config(twin, teacher, method, SEED, name)
            study.check_config(twin, mine, teacher)
            other = learner_from_config(mine, datasets_dir=tmp_path).current_networks()[0]
            assert np.array_equal(first.flatten(), other.flatten())


# ── the worked examples ─────────────────────────────────────────────────────────────────────


def drives(*steps: int | None) -> dict:
    """One road's drives: a number of steps for a finished drive, None for a crash."""
    made = [{"steps": s or 100, "status": "finished" if s else "offtrack"} for s in steps]
    return {"road": made}


def test_the_time_ratio_uses_only_starts_both_finish(study):
    """The docstring's example: 60 s and 66 s against 66 s and 66 s give 0.955 over 2 starts."""
    mine, theirs = drives(1800, 1980, None, 1500), drives(1980, 1980, 1980, None)
    ratio = study.time_ratio(mine, theirs)
    assert ratio["n"] == 2 and ratio["median"] == pytest.approx(0.9545, abs=1e-4)
    assert study.time_ratio(drives(None), drives(1980)) == {"median": None, "n": 0}
    assert study.finish_share(mine) == 0.75


def test_the_gain_on_the_briefs_example(study):
    """Twins at 0.80, 0.85, 0.75 and new runs at 0.70, 0.80, 0.80: gains -0.10, -0.05, +0.05."""
    rows = [
        {"new": {"q": a}, "twin": {"q": b}}
        for a, b in zip([0.70, 0.80, 0.80], [0.80, 0.85, 0.75], strict=True)
    ]
    d = study.paired(rows, lambda s: s["q"])
    assert d["estimate"] == pytest.approx(-0.05) and d["sign"] == 0 and d["n"] == 3
    rows.append({"new": {"q": None}, "twin": {"q": 0.9}})  # no value on one side: left out
    assert study.paired(rows, lambda s: s["q"])["n"] == 3
    assert study.paired(rows[-1:], lambda s: s["q"]) is None


def test_the_sign_is_clear_only_when_the_interval_excludes_zero(study):
    def rows(gain: float) -> list[dict]:
        return [{"new": {"q": 1.0 + gain * k}, "twin": {"q": 1.0}} for k in range(1, 11)]

    assert study.paired(rows(0.1), lambda s: s["q"])["sign"] == 1
    assert study.paired(rows(-0.1), lambda s: s["q"])["sign"] == -1


def loop_row(new: float | None, twin: float | None) -> dict:
    return {"new": {"loop": {"e_in": new}}, "twin": {"loop": {"e_in": twin}}}


def test_the_cut_counts_seeds_at_least_half_a_metre_further_inside(study):
    rows = [loop_row(1.5, 0.5), loop_row(1.0, 0.5), loop_row(0.9, 0.5), loop_row(None, 0.5)]
    assert study.cut_count(rows) == 2


# ── the predictions on made-up numbers ──────────────────────────────────────────────────────


def made_up(study) -> tuple[dict, dict, dict]:
    """Both experts finish everywhere in 61 s; the racing expert's imitation clones lap faster
    and reach less far, its DAgger clones lose nothing, 9 seeds cut; the full ones reach less."""

    def arm(test: int, lap: int) -> dict:
        return {
            "delta_test": {"all": {"estimate": 0.1 * test, "sign": test}},
            "training_lap_s": {"delta": {"estimate": -1.0, "sign": lap}},
            "cut_at_least_half_a_metre": 9,
        }

    stats = {"racing/imitation": arm(-1, -1), "racing/dagger": arm(0, -1)}
    exam = {"train_loop_01": {"finished": 10, "starts": 10, "two_laps_s": 61.0}}
    driver = {"exam": exam, "finish_test": 1.0, "finish_circuits": 1.0}
    drivers = {kind: copy.deepcopy(driver) for kind in study.KIND_OF.values()}
    return stats, drivers, {"estimate": -0.1, "sign": -1}


def verdicts(study, made: tuple[dict, dict, dict]) -> dict[str, bool]:
    return {name: v["holds"] for name, v in study.judge(*made).items()}


def test_every_prediction_holds_on_the_made_up_numbers(study):
    assert verdicts(study, made_up(study)) == {f"E{i}": True for i in range(1, 6)}


def test_e1_needs_both_experts_everywhere_and_in_time(study):
    for change in ("crash", "slow", "circuit"):
        made = made_up(study)
        full = made[1]["racing_expert_full"]
        if change == "crash":
            full["exam"]["train_loop_01"]["finished"] = 9
        elif change == "slow":
            full["exam"]["train_loop_01"]["two_laps_s"] = 62.4
        else:
            full["finish_circuits"] = 0.99
        assert not verdicts(study, made)["E1"]


def test_e2_to_e5_each_fail_alone(study):
    made = made_up(study)
    made[0]["racing/imitation"]["delta_test"]["all"]["sign"] = 0
    assert verdicts(study, made) == {"E1": True, "E2": False, "E3": True, "E4": True, "E5": True}
    made = made_up(study)
    made[0]["racing/imitation"]["training_lap_s"]["delta"] = None  # no lap to compare
    assert not verdicts(study, made)["E2"]
    made = made_up(study)
    made[0]["racing/dagger"]["delta_test"]["all"]["sign"] = -1
    assert not verdicts(study, made)["E3"]
    made = made_up(study)
    made[0]["racing/dagger"]["cut_at_least_half_a_metre"] = 7
    assert not verdicts(study, made)["E4"]
    made = made_up(study)
    made[2]["sign"] = 0
    assert not verdicts(study, made)["E5"]


# ── the failure pick ────────────────────────────────────────────────────────────────────────


def row(teacher: str, method: str, seed: int, lost: float, tight: float = 0.5) -> dict:
    side = {"run_id": f"{teacher}-{method}-{seed}", "valid": {"unit": 3}, "Q_test_tight": tight}
    return {"teacher": teacher, "method": method, "seed": seed, "lost": lost, "new": side,
            "twin": side}  # fmt: skip


def test_the_failure_is_the_largest_loss_then_the_lowest_seed_then_the_arm_order(study):
    rows = [
        row("racing", "dagger", 21, 0.04),
        row("full", "imitation", 22, 0.08),
        row("racing", "imitation", 23, 0.08),
    ]
    picked = study.pick_failure(rows)
    assert (picked["teacher"], picked["method"], picked["seed"]) == ("full", "imitation", 22)
    rows.append(row("racing", "dagger", 22, 0.08))  # racing comes before full
    assert study.pick_failure(rows)["teacher"] == "racing" and picked["lost_any"]


def test_without_a_loss_the_failure_is_the_lowest_tight_q(study):
    rows = [row("racing", "imitation", 21, -0.1, 0.4), row("full", "dagger", 22, -0.2, 0.3)]
    picked = study.pick_failure(rows)
    assert (picked["teacher"], picked["lost_any"]) == ("full", False)


def test_the_post_hoc_reads_only_unfinished_drives_and_the_outside_of_the_bend(
    study, tmp_path, monkeypatch
):
    """A network that always goes straight at full throttle leaves the loop on every bend's
    outside; its teacher would have turned in further."""
    network = init_network(NetworkSpec((7, 2)), make_rng(0))
    network.weights[0][:] = 0.0
    network.biases[0][:] = [0.0, 3.0]

    class Store:
        def load_checkpoint(self, unit: int):
            return network

    stores = type("Stores", (), {"open": staticmethod(lambda path: Store())})
    monkeypatch.setattr(study, "RunStore", stores)
    ends = study.loop_failures(tmp_path, 0, EXPERTS["racing_expert"])
    assert len(ends) == 10 and all(e["outside"] for e in ends)
    assert all(abs(e["turn_in"]) < 1e-12 < e["teacher_turn_in"] for e in ends)
