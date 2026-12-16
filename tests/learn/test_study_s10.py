"""Guards for Study S10 (task 11.4, ADR-091): every arm is its shipped config with exactly the
listed changes; the checkpoint rule, total experience, X30 and the late T on hand-made runs; a
hybrid must beat both parts; the pairing; the failure pick; and a real two-stage run read back."""

import importlib.util
import math
from pathlib import Path

import pytest

from neurodrive.experiment.config import load_config, parse_config, resolved
from neurodrive.experiment.runner import train_imitation_run, train_ppo_run
from neurodrive.learn.supervised.demos import DEFAULT_DATASETS_DIR

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s10", ROOT / "scripts" / "study_s10.py")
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


def test_every_arm_is_its_shipped_config_with_exactly_the_listed_changes(study):
    expert = "20261104-084617-expert-default"
    steps = {"budget.units": None, "budget.env_steps": 10_000_000 - 39_338}
    expected = {  # arm: (shipped config, its changes, its own seed for k = 23)
        "imitation": (
            "imitation",
            {"training.epochs": 300, "checkpoint_every": 3, "data.dataset": expert},
            23,
        ),
        "ppo": ("ppo", {**steps, "budget.env_steps": 10_000_000}, 23),
        "imitation_ppo": ("ppo_finetune", {**steps, "pretrained.run": "start"}, 223),
        "ga_ppo": ("ppo_evolved", {**steps, "pretrained.run": "start"}, 323),
        "imitation_ga": ("ga_finetune", {**steps, "pretrained.run": "start"}, 223),
        "ga_student": ("distill", {"data.dataset": "start"}, 123),
    }
    assert set(study.ARMS) == set(expected)
    for arm, (name, changes, own_seed) in expected.items():
        shipped = _flat(resolved(load_config(ROOT / "configs" / f"{name}.yaml")))
        hybrid = arm in study.HYBRIDS
        start, spent = ("start", 39_338) if hybrid else (None, 0)
        made = _flat(resolved(study.study_config(arm, 23, start, spent)))
        changed = {k: made.get(k) for k in shipped.keys() | made.keys() if shipped[k] != made[k]}
        assert changed == {**changes, "seed": own_seed, "tag": f"s10-{arm}-s23"}, arm
        assert study.arm_of(f"s10-{arm}-s23") == (arm, 23)
    assert study.arm_of("baseline-s1") is None and study.arm_of("s10-ppo-sx") is None
    assert set(study.SEEDS) == set(range(20, 30))


def test_a_second_stage_waits_for_its_own_first_stage(study):
    waiting = [("imitation_ppo", 20), ("imitation_ppo", 21), ("ga_ppo", 22)]
    assert study.next_job(waiting, {}) is None
    assert study.next_job(waiting, {("imitation", 21): "r"}) == ("imitation_ppo", 21)
    assert study.next_job(waiting, {("ga", 22): "r"}) == ("ga_ppo", 22)
    assert study.next_job([("ppo", 20)], {}) == ("ppo", 20)


# ── one run's numbers ───────────────────────────────────────────────────────────────────────


def _point(unit, t, lap, x=0.0, p=0.1, g=1.0) -> dict:
    return {
        "unit": unit, "X": x, "T": t, "G": g, "L": lap, "P": p, "C": 0.0, "S": 10, "wall_s": 1.0
    }  # fmt: skip


def test_the_briefs_example_the_fastest_lap_breaks_the_tie(study):
    run = [_point(0, 1.0, 33.4), _point(22, 1.0, 28.1), _point(100, 0.0, None, g=0.33)]
    assert study.pick(run, "shipped")["unit"] == 0  # the untouched start hides what PPO did
    assert study.pick(run, "lap")["unit"] == 22
    assert study.pick(run, "last")["unit"] == 100
    # T comes before the lap, then progress; equal laps go to the earliest
    assert study.pick([_point(1, 0.9, 20.0), _point(2, 1.0, 40.0)], "lap")["unit"] == 2
    assert (
        study.pick([_point(1, 0.0, None, g=0.5), _point(2, 0.0, None, g=0.6)], "lap")["unit"] == 2
    )
    assert study.pick([_point(1, 1.0, 30.0), _point(2, 1.0, 30.0)], "lap")["unit"] == 1
    with pytest.raises(ValueError, match="unknown rule"):
        study.pick(run, "best")


def test_the_briefs_example_experience_to_a_30_s_lap(study):
    spent = study.cost_of({"cost": {"env_steps": 0, "demo_frames": 39_338, "teacher_queries": 5}})
    run = [
        _point(0, 1.0, 33.4, spent),
        _point(3, 0.9, 29.0, spent + 50_000),  # fast, but not from every start
        _point(5, 1.0, 30.0, spent + 100_000),
        _point(6, 1.0, 28.0, spent + 200_000),
    ]
    assert study.x30(run) == 139_338
    assert study.log_x(139_338) - study.log_x(1_310_000) == pytest.approx(-0.973, abs=5e-4)
    assert 139_338 / 1_310_000 == pytest.approx(0.106, abs=5e-4)
    assert math.isinf(study.x30(run[:2])) and study.log_x(math.inf) == 8.0


def test_late_t_holds_each_checkpoint_until_the_next(study):
    run = [_point(0, 1.0, 30.0, 0.0), _point(1, 0.0, None, 8e6), _point(2, 0.5, 30.0, 9e6)]
    # 7.5 to 8 M: 1.0, to 9 M: 0.0, to 10 M: 0.5 -> (0.5 + 0 + 0.5) / 2.5
    assert study.late_t(run) == pytest.approx(0.4)
    assert study.late_t([_point(0, 1.0, 30.0)]) == 1.0
    epochs = [_point(0, 0.0, None), _point(80, 1.0, 30.0), _point(100, 0.0, None)]
    assert study.late_t(epochs, "unit", 100.0) == pytest.approx(0.8)  # 75 to 80: 0, 80 to 100: 1


# ── the verdicts ────────────────────────────────────────────────────────────────────────────


def _rows(arm="x", x=5e6, lap=30.0, p=0.2, **change) -> list[dict]:
    rows = []
    for i in range(10):
        w = 0.01 * i  # so the seeds are not all equal
        at = {"unit": 7, "L": lap + w, "P": p + w}
        rows.append(
            {
                "arm": arm, "seed": 20 + i, "run_id": f"{arm}{20 + i}", "x30": x * (1 + w),
                "lap": at, "shipped": at, "last": at,
                "handed_over": {"run_id": f"f{20 + i}", "unit": 1, "L": lap + w, "P": p + w},
                **change,
            }
        )  # fmt: skip
    return rows


def _records(study, **arms) -> dict:
    return {a: _rows(a, **arms.get(a, {})) for a in ("imitation", "ga", "ppo", *study.HYBRIDS)}


def test_a_hybrid_must_beat_both_parts(study):
    best = {"x": 1e5, "lap": 25.0, "p": 0.9}
    v = study.verdicts(_records(study, imitation_ppo=best))["imitation_ppo"]
    assert all(v[m]["beats_its_parts"] for m in study.MEASURES)
    assert v["log10_x30"]["imitation"]["estimate"] == pytest.approx(math.log10(1e5 / 5e6))
    assert v["L"]["imitation"]["paired"] and not v["L"]["ppo"]["paired"]
    # as good as one part is not enough, whichever it is
    for part in ("imitation", "ppo"):
        v = study.verdicts(_records(study, imitation_ppo=best, **{part: best}))["imitation_ppo"]
        assert not any(v[m]["beats_its_parts"] for m in study.MEASURES), part
        other = "ppo" if part == "imitation" else "imitation"
        assert all(v[m][other]["better"] and not v[m][part]["better"] for m in study.MEASURES)


def test_worse_is_not_better_on_any_measure(study):
    poor = {"x": 9e7, "lap": 40.0, "p": 0.05}
    v = study.verdicts(_records(study, ga_ppo=poor))["ga_ppo"]
    for m in study.MEASURES:
        assert not v[m]["beats_its_parts"] and v[m]["ga"]["worse"] and v[m]["ppo"]["worse"], m
    same = study.verdicts(_records(study))["ga_student"]
    assert not any(same[m]["beats_its_parts"] or same[m]["ga"]["worse"] for m in study.MEASURES)


def test_a_hybrid_is_paired_with_the_stage_it_grew_from(study):
    records = _records(study)
    for i, (h, f) in enumerate(zip(records["ga_ppo"], records["ga"], strict=True)):
        f["lap"] = {**f["lap"], "L": 30.0 + 5 * i}  # seeds differ a lot, the pair by 0.5 s
        h["lap"] = {**h["lap"], "L": 29.5 + 5 * i}
    d = study.verdicts(records)["ga_ppo"]["L"]["ga"]
    assert d["estimate"] == pytest.approx(-0.5) and d["ci"] == pytest.approx([-0.5, -0.5])
    for hybrid, (first, _) in study.HYBRIDS.items():
        for h, f in zip(records[hybrid], records[first], strict=True):
            h["handed_over"]["run_id"] = f["run_id"]
    study.check_pairing(records)
    records["ga_ppo"][3]["handed_over"]["run_id"] = records["ga"][4]["run_id"]
    with pytest.raises(SystemExit, match="did not start from ga23"):
        study.check_pairing(records)


def test_post_hoc_splits_the_stages_and_counts_the_exam_drives_once(study):
    """X30 = 500 after 100 spent: 400 of its own. ``S`` is a running total, so the exams read are
    the 30 up to X30 plus the 7 up to the network handed over, not the sum of every row."""
    records = _records(study)
    points = [_point(u, t, 29.0, x=x) | {"S": s}
              for u, t, x, s in ((0, 1.0, 100, 10), (1, 0.0, 300, 20), (2, 1.0, 500, 30),
                                 (3, 0.0, 900, 40))]  # fmt: skip
    for arm in ("ppo", "imitation_ppo", "ga_ppo", "imitation_ga"):
        for r in records[arm]:
            scratch = arm == "ppo"
            r |= {"x30": 500.0, "points": points, "spent_before": 0 if scratch else 100}
            r["handed_over"] = None if scratch else {"S": 7}
    made = study.post_hoc(records)
    assert made["ppo"]["own_x30"]["median"] == 500 and made["ppo"]["lost_all"] == 0
    assert made["ga_ppo"]["own_x30"]["median"] == 400 and made["ga_ppo"]["lost_all"] == 10
    assert made["ppo"]["x30_with_exams"]["median"] == 530
    assert made["ga_ppo"]["x30_with_exams"]["median"] == 537
    d = made["ga_ppo"]["own_x30"]["log10_vs_ppo"]
    assert d["estimate"] == pytest.approx(math.log10(400 / 500))


# ── the failure pick ────────────────────────────────────────────────────────────────────────


def test_the_failure_is_the_largest_loss_of_heldout_progress(study):
    records = _records(study)
    for arm, i in (("ga_ppo", 6), ("imitation_ga", 8), ("ga_student", 6)):
        records[arm][i]["handed_over"]["P"] = 0.9
        records[arm][i]["lap"] = {**records[arm][i]["lap"], "P": 0.1}
    f = study.pick_failure(records)
    assert (f["arm"], f["seed"], f["from_unit"], f["unit"]) == ("ga_ppo", 26, 1, 7)
    assert f["lost"] == pytest.approx(0.8)

    def card(*fracs):
        def drive(i, v):
            return {"start_index": i, "progress_frac": v, "steps": int(100 * v)}

        loop = {"track": "loop", "split": "train", "episodes": [drive(0, fracs[0])]}
        tracks = [
            {"track": t, "split": "heldout", "episodes": [drive(0, a), drive(1, b)]}
            for t, a, b in (("a", *fracs[1:3]), ("b", *fracs[3:5]))
        ]
        return {"tracks": [loop, *tracks]}

    before, after = card(1.0, 0.5, 1.0, 1.0, 0.4), card(0.0, 0.1, 0.4, 0.2, 0.4)
    track, drive = study.pick_drive(before, after, 0.8)
    assert (track, drive["start_index"], drive["progress_frac"]) == ("b", 0, 0.2)
    track, drive = study.pick_drive(before, after, 0.0)  # nothing lost: the earliest end
    assert (track, drive["start_index"]) == ("a", 0)


# ── real run folders ────────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_a_real_two_stage_run_counts_both_stages_and_stops_at_the_budget(
    study, tmp_path, monkeypatch
):
    if not (DEFAULT_DATASETS_DIR / study.DATASET).is_dir():
        pytest.skip("needs the expert dataset of task 6.1a (data/ is not committed)")
    data = resolved(study.study_config("imitation", 20))
    data["training"]["epochs"], data["checkpoint_every"] = 2, 1
    first = train_imitation_run(parse_config(data), tmp_path, extra_meta={"study": "S10"}).store
    data = resolved(study.study_config("imitation_ppo", 20, first.path.name, 39_338))
    data["budget"] = {"units": 3}
    data["environment"]["cars"] = 2
    store = train_ppo_run(parse_config(data), tmp_path, extra_meta={"study": "S10"}).store
    source = study.source_of(store)
    assert study.source_of(first) is None and source["run"] == first.path.name
    r = study.record("imitation_ppo", 20, store, source, first.path)
    metrics = store.read_metrics()
    assert r["spent_before"] == 39_338 and r["own_seed"] == 220
    assert [p["X"] for p in r["points"]] == [
        39_338 + (0 if p["unit"] == 0 else metrics[p["unit"] - 1]["env_steps_total"])
        for p in r["points"]
    ]
    # its first checkpoint is the network imitation handed over
    start, given = r["points"][0], r["handed_over"]
    assert (start["T"], start["P"]) == (given["T"], given["P"])
    assert given["unit"] == source["unit"] and r["first_stage_points"][-1]["unit"] == given["unit"]
    # nothing past the budget is read
    limit = r["points"][1]["X"]
    monkeypatch.setattr(study, "BUDGET", limit)
    assert [p["X"] for p in study.read_points(store, 39_338)][-1] == limit
    monkeypatch.setattr(study, "BUDGET", limit - 1)
    assert len(study.read_points(store, 39_338)) == 1
    # and the failure is replayed exactly as both exam cards say
    made = study.failure(tmp_path, {h: [r] if h == "imitation_ppo" else [] for h in study.HYBRIDS})
    assert made["same_as_the_cards"] == {"before": True, "after": True}
    assert made["moments"]["last_step"]["after"] is not None
