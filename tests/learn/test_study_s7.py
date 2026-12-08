"""Guards for Study S7 (task 8.3, ADR-071): every arm is its shipped config with exactly the
listed changes; experience X and X_lap, the checkpoint rule and the unpaired difference on the
Brief's worked examples; every hypothesis rule on hand-made results, including results where it
must fail; and a real run folder read the way the study reads it."""

import importlib.util
import json
import math
from pathlib import Path

import pytest

from neurodrive.experiment.compare import BUDGETS, Checkpoint, RunSeries
from neurodrive.experiment.config import load_config, resolved
from neurodrive.experiment.runner import train_random_search_run

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s7", ROOT / "scripts" / "study_s7.py")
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


def _checkpoint(unit, e=0.0, d=0.0, q=0.0, t=0.0, train_p=0.0, p=0.0, steps=0) -> Checkpoint:
    budget = dict.fromkeys(BUDGETS, 0.0)
    budget.update(env_steps=e, demo_frames=d, teacher_queries=q, unit=float(unit))
    exam = {
        "training_completion": t,
        "training_progress": train_p,
        "heldout_completion": 0.0,
        "heldout_progress": p,
        "heldout_crash": 0.0,
    }
    return Checkpoint(unit, budget, exam, steps)


def _series(*checkpoints: Checkpoint) -> RunSeries:
    return RunSeries("run", "ga", "group", 10, 1, tuple(checkpoints), None)


# ── the arms ────────────────────────────────────────────────────────────────────────────────


def test_every_arm_is_its_shipped_config_with_exactly_the_listed_changes(study):
    for arm, spec in study.ARMS.items():
        shipped = _flat(resolved(load_config(spec["config"])))
        made = _flat(resolved(study.study_config(arm, 13)))
        changed = {k for k in shipped.keys() | made.keys() if shipped.get(k) != made.get(k)}
        assert changed == set(spec["changes"]) | {"seed", "tag"}, arm
        assert made["seed"] == 13 and made["tag"] == f"s7-{arm}-s13"
        for key, value in spec["changes"].items():
            assert made[key] == value
        # fair-comparison rule 2.2: the same network everywhere
        assert made["network.layer_sizes"] == [7, 16, 16, 2]
        assert (made["network.hidden_activation"], made["network.output_activation"]) == (
            "tanh",
            "tanh",
        )
        assert made["network.init_scheme"] == "xavier"
    assert study.SEEDS == tuple(range(10, 20))  # fresh seeds (ADR-071 D1A)
    assert study.ARMS["dagger"]["config"].name == "dagger_wide.yaml"  # D2A
    assert study.arm_of("s7-random_search-s12") == "random_search"
    assert study.arm_of("s7-ga-s1x") is None and study.arm_of("baseline-s3") is None


# ── experience and the checkpoint rule ──────────────────────────────────────────────────────


def test_experience_is_env_steps_plus_frames_and_never_adds_queries(study):
    assert study.experience(_checkpoint(4, e=100, d=50, q=100)) == 150


def test_x_lap_on_the_briefs_worked_example(study):
    ga = _series(
        _checkpoint(0),
        _checkpoint(1, e=1.0e6),
        _checkpoint(2, e=2.0e6, t=0.3),
        _checkpoint(5, e=5.1e6, t=1.0),
        _checkpoint(10, e=10.2e6, t=1.0),
    )
    assert study.x_lap(ga) == 5.1e6  # the first lapping checkpoint, not the last
    imitation = _series(
        _checkpoint(0),
        _checkpoint(1, d=39_338),
        _checkpoint(2, d=39_338, t=0.6),
        _checkpoint(3, d=39_338, t=1.0),
    )
    assert study.x_lap(imitation) == 39_338
    assert study.x_lap(imitation) / study.x_lap(ga) == pytest.approx(0.0077, abs=1e-4)
    never = _series(_checkpoint(0), _checkpoint(1, e=500, t=0.9))
    assert study.x_lap(never) == math.inf
    # DAgger: round 1 reads the dataset; round 2 drives 12,000 steps (and asks as many queries)
    late = _series(
        _checkpoint(0),
        _checkpoint(1, d=39_338, t=0.9),
        _checkpoint(2, e=12_000, d=39_338, q=12_000, t=1.0),
    )
    assert study.x_lap(late) == 51_338


def test_the_rule_on_the_briefs_example_reads_no_held_out_number(study):
    series = _series(
        _checkpoint(0, t=0.0, train_p=0.02, p=0.9),
        _checkpoint(3, t=0.6, train_p=0.9, p=0.8),
        _checkpoint(6, t=1.0, train_p=1.0, p=0.1),
        _checkpoint(9, t=1.0, train_p=1.0, p=0.95),  # the best held-out score: never looked at
        _checkpoint(300, t=0.4, train_p=0.8, p=0.99),
    )
    assert study.chosen(series).unit == 6
    assert study.select_checkpoint(series, "last").unit == 300


# ── statistics ──────────────────────────────────────────────────────────────────────────────


def test_median_with_runs_that_never_lap(study):
    assert study.median_inf([1.0, math.inf, 3.0]) == 3.0
    assert study.median_inf([1.0, 2.0, 3.0, math.inf]) == 2.5
    assert study.median_inf([1.0, 2.0, math.inf, math.inf]) == math.inf


def test_the_unpaired_difference_on_the_briefs_example(study):
    d = study.unpaired([0.7, 0.5, 0.8], [0.2, 0.1, 0.15])
    assert d["estimate"] == pytest.approx(0.55)
    assert d["ci"][0] <= 0.55 <= d["ci"][1]
    assert d["excludes_zero"]  # every resample of a is above every resample of b
    # two methods may have different numbers of seeds: only an unpaired difference allows it
    uneven = study.unpaired([0.7, 0.5, 0.8], [0.2, 0.1, 0.15, 0.3])
    assert uneven["estimate"] == pytest.approx(0.7 - 0.175)
    assert study.unpaired([0.7, 0.5, 0.8], [0.2, 0.1, 0.15]) == d  # seeded: the same bytes


def test_the_paired_difference_is_per_seed(study):
    d = study.paired([0.8, 0.6, 0.9], [0.5, 0.6, 0.4])
    assert d["per_seed"] == pytest.approx([0.3, 0.0, 0.5])
    assert d["estimate"] == pytest.approx(0.3)
    assert d["ci"] == pytest.approx([0.0, 0.5])
    assert not d["excludes_zero"]
    with pytest.raises(ValueError, match="per seed"):
        study.paired([1.0], [1.0, 2.0])


# ── the hypotheses ──────────────────────────────────────────────────────────────────────────


def _record(p, c=0.0, last_p=None, x_lap=1e6):
    return {
        "rule": {"P": p, "C": c},
        "last": {"P": p if last_p is None else last_p},
        "x_lap": x_lap,
    }


def _supporting():
    """Results built so that every pre-registered rule holds."""
    return {
        "imitation": [_record(0.7 + 0.01 * i, 0.25, 0.1, 39_338) for i in range(10)],
        "dagger": [_record(0.8 + 0.01 * i, 0.25, 0.8 + 0.01 * i, 60_000) for i in range(10)],
        "ga": [_record(0.15 + 0.01 * i, 0.0, 0.1 + 0.01 * i, 5e6) for i in range(10)],
        "random_search": [_record(0.15 + 0.01 * i, 0.0, 0.1, 9e6) for i in range(10)],
    }


def test_every_hypothesis_holds_on_results_built_to_support_it(study):
    h = study.hypotheses(_supporting())
    assert {k: v["supported"] for k, v in h.items()} == dict.fromkeys(
        ("X1", "G1", "G2", "G3", "G4", "C1", "R1", "R2"), True
    )
    assert h["X1"]["ratios"]["imitation/ga"] == pytest.approx(39_338 / 5e6)
    assert h["X1"]["seeds_lapping"] == dict.fromkeys(study.ARMS, 10)
    assert h["C1"]["seeds_finishing"] == {
        "imitation": 10,
        "dagger": 10,
        "ga": 0,
        "random_search": 0,
    }


def test_the_rules_fail_when_the_results_say_otherwise(study):
    r = _supporting()
    r["dagger"] = [_record(0.7 + 0.01 * i, 0.25, 0.7, 60_000) for i in range(10)]  # = imitation
    r["ga"][0]["x_lap"] = 39_338 * 5  # the GA's median barely moves: X1 still holds ...
    h = study.hypotheses(r)
    assert not h["G3"]["supported"] and h["G1"]["supported"] and h["X1"]["supported"]
    assert h["R1"]["supported"]  # imitation's last is still worse
    slow = _supporting()
    for i in range(3):  # ... but three teacher seeds that never lap break it
        slow["imitation"][i]["x_lap"] = math.inf
    assert not study.hypotheses(slow)["X1"]["supported"]
    close = _supporting()
    for rec in close["imitation"]:
        rec["x_lap"] = 1e6  # 1e6 / 5e6 = 0.2, above 0.1
    assert not study.hypotheses(close)["X1"]["supported"]
    gap = _supporting()
    gap["random_search"] = [_record(0.6 + 0.01 * i) for i in range(10)]  # differs from the GA
    assert not study.hypotheses(gap)["G4"]["supported"]
    finish = _supporting()
    for rec in finish["ga"][:3]:
        rec["rule"]["C"] = 0.05  # three GA seeds finish a held-out drive
    assert not study.hypotheses(finish)["C1"]["supported"]
    late = _supporting()
    for rec in late["ga"]:
        rec["last"]["P"] = rec["rule"]["P"] + 0.05  # generality is not lost late
    assert not study.hypotheses(late)["R2"]["supported"]


# ── a real run folder ───────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_a_real_run_is_read_as_its_files_say(study, tmp_path):
    data = resolved(study.study_config("random_search", 10))
    data["budget"] = {"units": 3, "env_steps": None, "wall_clock_s": None}
    store = train_random_search_run(
        study.parse_config(data), tmp_path, extra_meta={"study": "S7"}
    ).store
    record = study.run_record(store.path)
    metrics = {m["unit"]: m for m in store.read_metrics()}
    cards = {
        u: json.loads((store.path / "exams" / f"unit_{u}.json").read_text(encoding="utf-8"))
        for u in store.exam_units()
    }
    assert [c["unit"] for c in record["curve"]] == sorted(cards)
    for point in record["curve"]:
        u = point["unit"]
        e = metrics[u]["env_steps_total"] if u else 0
        assert point["X"] == e  # random search reads no demonstration frames
        assert point["heldout_progress"] == cards[u]["heldout"]["progress_frac_median"]
    best = max(
        cards,
        key=lambda u: (
            cards[u]["training"]["completion_rate"],
            cards[u]["training"]["progress_frac_median"],
            -u,
        ),
    )
    assert record["rule"]["unit"] == best
    assert record["last"]["unit"] == max(cards)
    assert record["selection_steps"] == sum(
        ep["steps"]
        for c in cards.values()
        for t in c["tracks"]
        if t["split"] == "train"
        for ep in t["episodes"]
    )
    heldout = {t["track"] for c in cards.values() for t in c["tracks"] if t["split"] == "heldout"}
    assert set(record["rule"]["tracks"]) == heldout == set(study.HELDOUT_TRACKS)
    lapped = [u for u in sorted(cards) if cards[u]["training"]["completion_rate"] >= 1.0]
    assert record["x_lap"] == (metrics[lapped[0]]["env_steps_total"] if lapped else math.inf)
    with pytest.raises(SystemExit, match="exactly one"):  # one run is not the whole study
        study.find_runs(tmp_path)
