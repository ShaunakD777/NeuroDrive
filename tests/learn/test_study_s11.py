"""Guards for Study S11 (task 12.1, ADR-092): the arms trained here are their shipped configs with
the listed changes; Q and M on the Brief's example; a difference is clear only if it survives new
seeds and new roads; the five predictions; the failure pick; and real run folders."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from neurodrive.experiment.baselines import make_baseline_run
from neurodrive.experiment.config import load_config, resolved

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s11", ROOT / "scripts" / "study_s11.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _flat(data: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in data.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


# ── the arms ────────────────────────────────────────────────────────────────────────────────


def test_every_trained_arm_is_its_shipped_config_with_exactly_the_listed_changes(study):
    steps = {"budget.units": None, "budget.env_steps": 10_000_000}
    expected = {
        "random_search": ("random_search", steps),
        "actor_critic": ("actor_critic", steps),
        "reinforce": ("reinforce", steps),
        "dagger": ("dagger_wide", {"data.dataset": "20261104-084617-expert-default"}),
    }
    assert set(study.TRAINED) == set(expected)
    for arm, (name, changes) in expected.items():
        shipped = _flat(resolved(load_config(ROOT / "configs" / f"{name}.yaml")))
        made = _flat(resolved(study.study_config(arm, 23)))
        changed = {k: made.get(k) for k in shipped.keys() | made.keys() if shipped[k] != made[k]}
        assert changed == {**changes, "seed": 23, "tag": f"s11-{arm}-s23"}, arm
        assert study.arm_of(f"s11-{arm}-s23") == (arm, 23)
    assert study.arm_of("baseline-s1") is None and study.arm_of("s11-dagger-sx") is None


def test_every_arm_is_either_trained_or_reused(study):
    assert set(study.ARMS) == set(study.TRAINED) | set(study.REUSED)
    assert not set(study.TRAINED) & set(study.REUSED)
    assert study.rules_of("imitation_ppo") == ("fast",)
    assert study.rules_of("ga_student") == study.rules_of("ppo") == ("normal", "fast")
    assert study.script("study_s10").BUDGET == study.BUDGET


# ── the scores ──────────────────────────────────────────────────────────────────────────────


def test_the_briefs_example_quality_and_mirror_gap(study):
    one_road = np.array([[[1.0, 0.4]]])  # one seed, one road: 1.0 and its mirror image 0.4
    assert study.quality(one_road)[0, 0] == pytest.approx(0.70)
    assert study.mirror_gap(one_road)[0, 0] == pytest.approx(0.60)


def test_each_band_is_read_from_its_own_roads(study):
    v = np.array([[0.9, 0.7, 0.1, 0.3]])  # two gentle roads, then two tight ones
    assert study.seed_values(v, study.BANDS["gentle"])[0] == pytest.approx(0.8)
    assert study.seed_values(v, study.BANDS["tight"])[0] == pytest.approx(0.2)
    assert study.seed_values(v, study.BANDS["all"])[0] == pytest.approx(0.5)
    assert study.seed_values(v, study.GENTLE_MINUS_TIGHT)[0] == pytest.approx(0.6)


def test_a_mirrored_road_is_started_from_mirrored_places(study):
    road, mirror = study.roads()[:2]
    assert study.starts_on(road) is study.EXAM_V1
    assert study.starts_on(mirror).lateral_offsets == (0.0, -1.5)
    assert study.starts_on(mirror).start_fractions == study.EXAM_V1.start_fractions


def test_the_road_order_matches_the_bands_and_the_mirror_columns(study):
    names = [t.name for t in study.roads()]
    assert len(names) == 40 and names[:3] == ["gentle_01", "gentle_01_mirror", "gentle_02"]
    assert all(n.startswith("gentle") for n in names[:20])
    assert all(n.startswith("tight") for n in names[20:])
    assert all(b == f"{a}_mirror" for a, b in zip(names[::2], names[1::2], strict=True))
    value = {n: ("gentle" in n) * 0.5 + ("mirror" not in n) * 0.2 for n in names}
    table = study.progress_table({n: [{"progress_frac": v}] * 10 for n, v in value.items()})
    assert table[0] == pytest.approx([0.7, 0.5]) and table[19] == pytest.approx([0.2, 0.0])


# ── what counts as clear ────────────────────────────────────────────────────────────────────


def test_a_difference_carried_by_one_road_is_not_clear(study):
    """Every seed gains the same on one gentle road and loses a little elsewhere: resampling
    seeds finds it certain, resampling roads does not."""
    v = np.full((10, 20), -0.01)
    v[:, 0] = 1.0
    c = study.contrast(v, study.BANDS["all"])
    assert c["ci_seeds"][0] > 0 and c["ci_seeds_and_roads"][0] < 0 and c["sign"] == 0
    even = study.contrast(np.full((10, 20), 0.04), study.BANDS["all"])
    assert even["sign"] == 1 and even["estimate"] == pytest.approx(0.04)
    assert study.contrast(np.full((10, 20), -0.04), study.BANDS["all"])["sign"] == -1


def test_a_difference_carried_by_half_the_seeds_is_not_clear(study):
    v = np.zeros((10, 20))
    v[:5] = 0.5
    assert study.contrast(v, study.BANDS["all"])["sign"] == 0


def test_two_arms_meet_the_same_resampled_roads(study):
    """Roads differ a lot, the arms by 0.1 on every road: with the same roads for both arms the
    difference is exactly 0.1 in every resample."""
    road = np.linspace(0.0, 0.8, 20)
    a, b = np.tile(road + 0.1, (10, 1)), np.tile(road, (10, 1))
    c = study.contrast(a, study.BANDS["all"], b)
    assert c["ci_seeds_and_roads"] == pytest.approx([0.1, 0.1]) and c["sign"] == 1


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def _tables(study, **changes) -> dict:
    """Tables on which all five predictions hold. An arm is (gentle, tight, M, fast - normal)."""
    base = {a: (0.6, 0.2, 0.0, 0.0) for a in study.ARMS}
    base |= {"imitation": (0.9, 0.5, 0.0, -0.1), "dagger": (0.8, 0.5, 0.0, -0.1)}
    base |= {"es": (0.6, 0.2, 0.1, -0.1), "ppo": (0.6, 0.2, 0.1, 0), "neat": (0.6, 0.2, 0.1, 0)}
    base |= changes
    out = {}
    for arm, (gentle, tight, gap, faster) in base.items():
        t = np.zeros((10, 20, 2))
        t[:, :10], t[:, 10:] = gentle, tight
        t += 0.001 * np.arange(10)[:, None, None]  # the seeds differ a little
        t[..., 0] += gap / 2
        t[..., 1] -= gap / 2
        out[arm] = {"normal": t, "fast": t + faster}
        if arm in study.ONLY_FAST:
            del out[arm]["normal"]
    return out


NEURON = np.full((20, 2), 0.3)


def test_all_five_predictions_hold_on_the_story_they_tell(study):
    made = study.hypotheses(_tables(study), NEURON)
    assert all(h["holds"] for h in made.values())
    assert "imitation_ppo" not in made["H2"]["gentle_minus_tight"]  # only its fast network
    assert made["H1"]["imitation_minus"]["ga"]["estimate"] == pytest.approx(0.3)
    assert made["H5"]["tight_minus_neuron"]["imitation"]["estimate"] == pytest.approx(0.2045)


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        ("H1", {"neat": (0.95, 0.55, 0.1, 0.0)}),  # one rival as good is enough
        ("H2", {"reinforce": (0.2, 0.2, 0.0, 0.0)}),
        ("H3", {"dagger": (0.8, 0.5, 0.0, 0.0)}),
        ("H3", {"ga": (0.6, 0.2, 0.0, -0.1)}),  # expected level, but it loses
        ("H4", {"imitation": (0.9, 0.5, 0.1, -0.1)}),
        ("H4", {"ppo": (0.6, 0.2, -0.1, 0.0)}),  # one-sided the wrong way
        ("H5", {"actor_critic": (0.6, 0.4, 0.0, 0.0)}),
    ],
)
def test_each_prediction_can_fail(study, name, changes):
    made = study.hypotheses(_tables(study, **changes), NEURON)
    assert not made[name]["holds"]


# ── descriptions and the failure ────────────────────────────────────────────────────────────


def test_a_drive_is_matched_with_the_bend_it_ends_in_or_the_next_one(study):
    for i in (0, 1, 20):  # an original, its mirror image, a tight road
        found, length = study._bends(i), study.roads()[i].length
        b = found[1]
        assert study.bend_at(i, b.apex_s) == (b.radius_m, b.sign)
        before = found[0].end_s + 0.4 * ((b.start_s - found[0].end_s) % length)
        assert study.bend_at(i, before) == (b.radius_m, b.sign)
        assert study.bend_at(i, b.apex_s + length) == (b.radius_m, b.sign)  # second lap
    assert {b.sign for b in study._bends(0)} == {-1, 1} or study._bends(0)[0].sign == 1
    assert [b.sign for b in study._bends(0)] == [-b.sign for b in study._bends(1)]
    assert 22.5 <= study.training_radius() < 27.0


def test_the_failure_is_the_worst_network_that_finishes_training(study):
    tables = _tables(study)
    runs = {
        a: [
            {"seed": 20 + i, "run_id": f"{a}{20 + i}", "normal": {"T": 1.0, "unit": 3}}
            for i in range(10)
        ]
        for a in study.ARMS
        if a not in study.ONLY_FAST
    }
    runs |= {a: [{"seed": 20 + i} for i in range(10)] for a in study.ONLY_FAST}
    tables["es"]["normal"][4, :10] = 0.0  # the worst, but it never learned the training loop
    runs["es"][4]["normal"]["T"] = 0.9
    tables["ga"]["normal"][6, :10] = 0.1
    tables["ga"]["normal"][6, 7, 1] = 0.02  # its worst gentle road: gentle_08_mirror
    tables["ga"]["normal"][6, 15] = 0.0  # a tight road never counts
    f = study.pick_failure(runs, tables)
    assert (f["arm"], f["seed"], f["unit"], f["run_id"]) == ("ga", 26, 3, "ga26")
    assert study.roads()[f["road_index"]].name == "gentle_08_mirror"


# ── real runs ───────────────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_the_neuron_treats_a_road_and_its_mirror_image_alike(study, tmp_path):
    """The hand-wired neuron has no preferred side, so its M is 0 through the whole chain: road
    files, starts, sensors, physics, drives, scores."""
    store = make_baseline_run("hand_neuron", tmp_path, study="S11").store
    study._drive_job((str(tmp_path), store.path.name, 0))
    drives = study.load_drives(tmp_path, store.path.name, 0)
    table = study.progress_table(drives)
    assert np.abs(study.mirror_gap(table)).max() < 1e-6
    assert study.scores(table, drives)["Q_gentle"] > study.scores(table, drives)["Q_tight"]


@pytest.mark.slow
def test_a_real_run_is_read_within_the_budget_and_without_held_out_numbers(study, monkeypatch):
    """Needs the study's runs (runs/ is not committed): changing every held-out number of a
    run's exam cards must not change which networks represent it."""
    try:
        path = study.find_runs(ROOT / "runs")["ppo"][20]
    except SystemExit as missing:
        pytest.skip(f"needs the S11 runs: {missing}")
    before = study.read_run("ppo", 20, path)
    assert all(before[rule]["X"] <= 10_000_000 for rule in study.RULES)
    s10 = study.script("study_s10")
    points = s10.read_points(study.RunStore.open(path))
    for rule, name in study.RULES.items():
        blind = [{**p, "P": 1.0 - p["P"], "C": 0.5} for p in points]
        assert s10.pick(blind, name)["unit"] == before[rule]["unit"]


def test_old_drives_are_not_reused_with_other_roads(study, tmp_path, monkeypatch):
    file = study.drive_file(tmp_path, "r", 1)
    file.parent.mkdir()
    text = json.dumps({"roads": study.roads_digest(), "drives": {"x": []}})
    file.write_text(text, encoding="utf-8")
    assert study.load_drives(tmp_path, "r", 1) == {"x": []}
    assert study.load_drives(tmp_path, "r", 2) is None
    monkeypatch.setattr(study, "roads_digest", lambda: "other")
    assert study.load_drives(tmp_path, "r", 1) is None
