"""Guards for Study S5e (limitation L6.1b): a lesson replaces only its second half and keeps S13's
size, a config changes only its lesson or its network, runs start from their twin's network, and
the Brief's worked examples, verdicts and failure rule on made-up numbers."""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.env.experts import EXPERTS
from neurodrive.env.track import Track
from neurodrive.experiment.config import load_config, resolved
from neurodrive.experiment.exam import EXAM_V1
from neurodrive.experiment.runner import learner_from_config
from neurodrive.learn.supervised.demos import DemoDataset, record_expert, road_file, save_dataset

ROOT = Path(__file__).resolve().parents[2]
SEED = 20


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s5e", ROOT / "scripts" / "study_s5e.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── the lessons ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def source(study) -> DemoDataset:
    """S13's dataset, recorded again: the exam's 10 starts and 10 random ones on the 10 roads."""
    return record_expert(
        list(study.training_tracks()),
        start_fractions=EXAM_V1.start_fractions,
        lateral_offsets=EXAM_V1.lateral_offsets,
        random_starts=10,
        seed=0,
        target_laps=EXAM_V1.target_laps,
    )


@pytest.fixture(scope="module")
def both(study) -> DemoDataset:
    return study.record("both")


@pytest.mark.slow
def test_both_is_the_whole_half_and_half_of_each_short_drive(study, source, both):
    """The Brief's size example: 22,898 whole-drive frames + 380 x 60 = 45,698."""
    study.check_dataset("both", both, source)
    assert int(np.sum(both.episode < 10)) == 22898 and both.n_frames == 22898 + 380 * 60
    assert both.roads == source.roads and len(both.meta["episodes"]) == 390
    rescues, too_fast = both.meta["episodes"][10:200], both.meta["episodes"][200:]
    assert all(e["start_speed_mps"] == 0.0 and e["frames"] == 60 for e in rescues)
    assert max(abs(e["start_heading_offset_rad"]) for e in rescues) > 0.3
    assert all(e["start_speed_mps"] > 5.0 and e["frames"] == 60 for e in too_fast)
    assert max(abs(e["start_heading_offset_rad"]) for e in too_fast) <= 0.1
    assert max(abs(e["start_lateral_m"]) for e in too_fast) <= 1.0


@pytest.mark.slow
def test_a_lesson_with_the_wrong_half_replaced_is_refused(study, source, both):
    wrong = copy.copy(both)
    wrong.episode = both.episode[::-1].copy()  # the short drives now come first
    with pytest.raises(SystemExit, match="first 10 drives are not S13's"):
        study.check_dataset("both", wrong, source)
    short = copy.copy(source)
    keep = source.episode < 18
    for name in study.ARRAY_FIELDS:
        setattr(short, name, getattr(source, name)[keep])
    with pytest.raises(SystemExit, match="frames, S13's"):
        study.check_dataset("wide", short, source)
    with pytest.raises(SystemExit, match="teacher is expert"):
        study.check_dataset("racing", source, source)
    moved = copy.copy(source)
    moved.meta = {**source.meta, "tracks": source.meta["tracks"][::-1]}
    with pytest.raises(SystemExit, match="ten roads"):
        study.check_dataset("tight", moved, source)


def test_every_recipe_changes_one_thing(study):
    """Each lesson has one part with the ten whole drives; the short drives last 2 s; only the
    racing lesson has another teacher; only the tight one names roads."""
    assert set(study.RECIPES) == set(study.ARMS) - {"large"}
    for arm, parts in study.RECIPES.items():
        assert [bool(p.get("whole")) for p in parts] == [True] + [False] * (len(parts) - 1)
        assert all(p["random_cut_s"] == 2.0 for p in parts if "random_cut_s" in p)
        assert study.teacher_of(arm) == ("racing_expert" if arm == "racing" else "expert")
        assert ("roads" in parts[-1]) == (arm == "tight")
    assert study.teacher_of("large") == "expert"
    wide, fast = study.RECIPES["wide"][0], study.RECIPES["fast"][0]
    assert "random_overspeed_mps" not in wide and "random_lateral_m" not in fast
    first, second = study.RECIPES["both"]
    assert first == {**wide, "random_starts": 190}
    assert {**second, "whole": True, "random_starts": 380, "seed": 0} == fast
    tight = [t.name for t in study.training_tracks() if "tight" in t.name]
    assert len(tight) == 4


def test_the_shares_on_the_docstrings_example(study):
    label = np.array([[0.5, 1.0], [0.1, -0.9], [-0.4, -0.7], [0.0, 0.0]])
    assert study.shares(label) == {"hard_steering": 0.5, "hard_braking": 0.25}


# ── the configs and the first network ───────────────────────────────────────────────────────


def twin() -> dict:
    """A twin's config: the shipped YAML S13's twin was made from, resolved, with seed 20."""
    return resolved(load_config(ROOT / "configs" / "imitation.yaml", seed=SEED))


def test_a_config_changes_only_its_lesson_or_its_network(study):
    for arm in study.ARMS:
        mine = study.s5e_config(twin(), arm, SEED, f"20261220-000000-expert-s5e-{arm}")
        study.check_config(twin(), mine, arm)
        changed = study.s13().changed_keys(twin(), mine)
        if arm == "large":
            assert changed == {"tag", "network.layer_sizes"}
            assert mine["network"]["layer_sizes"] == [7, 32, 32, 2]
        else:
            assert changed <= study.ALLOWED[arm] and "data.dataset" in changed
        assert mine["tag"] == f"s5e-{arm}-s{SEED}"
    other = study.s5e_config(twin(), "wide", SEED, "x")
    other["optimizer"]["learning_rate"] = 0.5
    with pytest.raises(ValueError, match="optimizer.learning_rate"):
        study.check_config(twin(), other, "wide")
    with pytest.raises(ValueError, match="does not change data.dataset"):
        study.check_config(twin(), twin(), "wide")
    with pytest.raises(ValueError, match="twin of imitation seed 21"):
        study.s5e_config(twin(), "wide", SEED + 1, "x")


def test_a_run_starts_from_its_twins_network_and_large_is_three_times_as_big(study, tmp_path):
    """The Brief's sizes: 434 numbers against 1,378."""
    road = Track.from_json(road_file("train_gentle_01"))
    names = {}
    for tag, params in (("s13", "expert"), ("s5e-racing", "racing_expert")):
        data = record_expert(
            road,
            start_fractions=(0.0, 0.5),
            lateral_offsets=(0.0,),
            random_starts=0,
            seed=0,
            target_laps=1,
            params=EXPERTS[params],
        )
        names[tag] = save_dataset(data, tmp_path, tag).name
    old = twin()
    old["data"]["dataset"], old["data"]["sha256"] = names["s13"], None

    def first(config: dict) -> np.ndarray:
        return learner_from_config(config, datasets_dir=tmp_path).current_networks()[0].flatten()

    racing = study.s5e_config(old, "racing", SEED, names["s5e-racing"])
    large = study.s5e_config(old, "large", SEED, names["s13"])
    assert np.array_equal(first(old), first(racing))
    assert (first(old).size, first(large).size) == (434, 1378)


# ── the worked examples ─────────────────────────────────────────────────────────────────────


def test_the_gain_on_the_briefs_example(study):
    """Tight scores 0.30, 0.40, 0.35 with S13's lesson and 0.50, 0.45, 0.65 with a new one."""
    tables = [np.zeros((3, 20, 2)), np.zeros((3, 20, 2))]
    for table, scores in zip(tables, ([0.30, 0.40, 0.35], [0.50, 0.45, 0.65]), strict=True):
        table[:] = np.array(scores)[:, None, None]
    gain = study.s11().quality(tables[1]) - study.s11().quality(tables[0])
    c = study.s11().contrast(gain, study.s11().BANDS["tight"])
    assert c["estimate"] == pytest.approx(0.20)


def test_v_late_whole_drives_and_endings_on_their_examples(study):
    assert study.v_late({50: 0.9, 60: 0.3, 70: 0.1}) == pytest.approx(0.2)
    assert study.whole_drives_kept([3, 7, 250]) == 8
    drives = {
        "test_tight_01": [{"status": "finished"}] * 3 + [{"status": "crashed"}],
        "test_gentle_01": [{"status": "stalled"}],
    }
    ends = study.endings(drives, "tight")
    assert ends == {"crashed": 0.25, "finished": 0.75}
    sides = [{"tight_endings": ends}, {"tight_endings": {"finished": 1.0}}]
    assert study.mean_endings(sides) == {"crashed": 0.125, "finished": 0.875}


def test_the_curve_is_the_median_over_the_seeds_at_common_epochs(study):
    runs = [{0: 0.0, 3: v, 5 + i: 1.0} for i, v in enumerate((0.2, 0.6, 0.4))]
    rows = [{"new": {"V": v}, "twin": {"V": v}} for v in runs]
    assert study.curves(rows)["new"] == {"0": 0.0, "3": 0.4}


# ── the verdicts ────────────────────────────────────────────────────────────────────────────


def made_up(study) -> tuple[dict, dict, dict]:
    """Signs under which every prediction holds."""

    def arm(tight: int, every: int) -> dict:
        return {"delta_test": {b: {"estimate": 0.1 * s, "sign": s}
                               for b, s in (("tight", tight), ("all", every))}}  # fmt: skip

    stats = {"both": arm(1, 0), "tight": arm(0, 1), "large": arm(1, 0), "racing": arm(0, -1)}
    return stats, {"new": 0.3, "twin": 0.144}, {"estimate": -0.2, "sign": -1}


def verdicts(study, made: tuple[dict, dict, dict]) -> set[str]:
    return {name for name, v in study.judge(*made).items() if not v["holds"]}


def test_each_prediction_fails_alone(study):
    assert verdicts(study, made_up(study)) == set()
    for name, arm, band, sign in (
        ("T1", "both", "tight", 0),
        ("T2", "tight", "tight", 1),
        ("T5", "large", "all", 1),
        ("T6", "racing", "all", 0),
    ):
        made = made_up(study)
        made[0][arm]["delta_test"][band]["sign"] = sign
        assert verdicts(study, made) == {name}
    made = made_up(study)
    made[1]["new"] = 0.144
    assert verdicts(study, made) == {"T3"}
    made = made_up(study)
    made[2]["sign"] = 0
    assert verdicts(study, made) == {"T4"}


def row(arm: str, seed: int, lost: float, tight: float = 0.5) -> dict:
    side = {"run_id": f"{arm}-{seed}", "valid": {"unit": 3}, "Q_test_tight": tight}
    return {"arm": arm, "seed": seed, "lost": lost, "new": side, "twin": side}


def test_the_failure_is_the_largest_loss_then_the_lowest_seed_then_the_arm_order(study):
    rows = [
        row("wide", 25, 0.3),
        row("racing", 22, 0.4),
        row("fast", 22, 0.4),
        row("wide", 23, 0.4),
    ]
    picked = study.pick_failure(rows)
    assert (picked["arm"], picked["seed"], picked["lost_any"]) == ("fast", 22, True)
    rows = [row("wide", 20, -0.1, 0.4), row("tight", 21, 0.0, 0.2), row("large", 20, -0.2, 0.3)]
    picked = study.pick_failure(rows)
    assert (picked["arm"], picked["lost_any"]) == ("tight", False)


def test_the_post_hoc_gaps_are_paired_and_unfinished_roads_are_counted(study):
    """Made-up scores of 10 seeds on 20 roads: the first 10 gentle, the last 10 tight."""
    both, wide = np.ones((10, 20)), np.ones((10, 20))
    both[:, 19] = 0.6  # one tight road of ten misses 0.4 in every seed
    wide[:, 10:] = 0.8
    gaps = study.lesson_gaps({"both": both, "wide": wide, "fast": wide})
    assert gaps["both_minus_wide"]["tight"]["estimate"] == pytest.approx(0.96 - 0.80)
    assert gaps["both_minus_wide"]["tight"]["sign"] == 1
    assert gaps["wide_minus_fast"]["all"]["estimate"] == 0.0
    missed = study.unfinished_roads(both, [f"road{i}" for i in range(20)])
    assert missed == {"road19": {"seeds_below_1": 10, "mean": pytest.approx(0.6), "lowest": 0.6}}
