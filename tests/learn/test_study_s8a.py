"""Guards for Study S8a (task 9A.3, ADR-075): every arm is its shipped config with exactly the
listed changes on fresh seeds; E_lap, its log10 with the never value, the drop and the
checkpoint rule on the Brief's worked examples; every hypothesis rule on hand-made results,
including results where it must fail; the failure pick; and a real ES run folder read the way
the study reads it."""

import importlib.util
import json
import math
from pathlib import Path

import pytest

from neurodrive.experiment.compare import BUDGETS, Checkpoint, RunSeries
from neurodrive.experiment.config import load_config, resolved
from neurodrive.experiment.runner import train_es_run

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s8a", ROOT / "scripts" / "study_s8a.py")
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


def _checkpoint(unit, e=0.0, t=0.0, train_p=0.0, p=0.0) -> Checkpoint:
    budget = dict.fromkeys(BUDGETS, 0.0)
    budget.update(env_steps=e, unit=float(unit))
    exam = {
        "training_completion": t,
        "training_progress": train_p,
        "heldout_completion": 0.0,
        "heldout_progress": p,
        "heldout_crash": 0.0,
    }
    return Checkpoint(unit, budget, exam, 0)


def _series(*checkpoints: Checkpoint) -> RunSeries:
    return RunSeries("run", "es", "group", 20, 1, tuple(checkpoints), None)


# ── the arms ────────────────────────────────────────────────────────────────────────────────


def test_every_arm_is_its_shipped_config_with_exactly_the_listed_changes(study):
    for arm, spec in study.ARMS.items():
        shipped = _flat(resolved(load_config(spec["config"])))
        made = _flat(resolved(study.study_config(arm, 23)))
        changed = {k for k in shipped.keys() | made.keys() if shipped.get(k) != made.get(k)}
        assert changed == set(spec["changes"]) | {"seed", "tag"}, arm
        assert made["seed"] == 23 and made["tag"] == f"s8a-{arm}-s23"
        for key, value in spec["changes"].items():
            assert made[key] == value
        # equal budget (ADR-075 D2A): 40 M environment steps, no generation limit
        assert made["budget.env_steps"] == 40_000_000 and made["budget.units"] is None
        # fair-comparison rule 2.2: the same network everywhere
        assert made["network.layer_sizes"] == [7, 16, 16, 2]
        assert made["network.init_scheme"] == "xavier"
        assert made["fitness.track"] == "train_loop_01"
    assert resolved(study.study_config("es", 20))["optimizer"]["learning_rate"] == 0.05
    assert resolved(study.study_config("es_lr02", 20))["optimizer"]["learning_rate"] == 0.02
    assert study.arm_of("s8a-es-s21") == "es" and study.arm_of("s8a-es_lr02-s21") == "es_lr02"
    assert study.arm_of("s8a-ga-s2x") is None and study.arm_of("baseline-s3") is None


def test_the_seeds_are_fresh(study):
    assert study.SEEDS == tuple(range(20, 30))
    used = set(range(0, 20)) | {90, 91}  # S6 0-9, S7 10-19, the 9A.2 pilot 90-91
    assert not used & set(study.SEEDS)


# ── E_lap, its log, the drop, the rule ──────────────────────────────────────────────────────


def test_e_lap_is_the_first_lapping_checkpoint(study):
    run = _series(
        _checkpoint(0),
        _checkpoint(3, e=0.9e6, t=0.4),
        _checkpoint(7, e=3.0e6, t=1.0),
        _checkpoint(9, e=4.4e6, t=1.0),
    )
    assert study.e_lap(run) == 3.0e6
    assert study.e_lap(_series(_checkpoint(0), _checkpoint(1, e=5e5, t=0.9))) == math.inf


def test_log_e_lap_on_the_briefs_worked_example(study):
    assert study.NEVER_LOG == pytest.approx(8.6021, abs=1e-4)  # log10(10 x 40 M)
    es = [study.log_e_lap(x) for x in (2e6, 3e6, math.inf)]
    ga = [study.log_e_lap(x) for x in (5e6, 8e6, 6e6)]
    assert es == pytest.approx([6.3010, 6.4771, 8.6021], abs=1e-4)
    d = study.unpaired(es, ga)
    assert d["estimate"] == pytest.approx(-0.3010, abs=1e-4)
    assert 10 ** d["estimate"] == pytest.approx(0.5)  # ES's median seed needs half the steps


def test_the_drop_on_the_briefs_worked_example(study):
    big = [0.1, 0.5, 1.2, 0.9] + [0.4] * 10  # best 1.2, last ten: median 0.4
    small = [0.2, 0.6, 1.0] + [0.9] * 10
    assert study.drop(big) == pytest.approx(0.8)
    assert study.drop(small) == pytest.approx(0.1)
    # the median of the last ten, not the last value alone (a planted-bug guard)
    assert study.drop([1.0] + [0.5] * 9 + [0.0]) == pytest.approx(0.5)
    assert study.drop([0.3, 0.6]) == pytest.approx(0.6 - 0.45)  # fewer than ten generations
    with pytest.raises(ValueError):
        study.drop([])


def test_the_rule_reads_no_held_out_number(study):
    run = _series(
        _checkpoint(0, train_p=0.02, p=0.9),
        _checkpoint(5, t=0.6, train_p=0.9, p=0.8),
        _checkpoint(11, t=1.0, train_p=1.0, p=0.1),
        _checkpoint(18, t=1.0, train_p=1.0, p=0.95),  # the best held-out score: never looked at
        _checkpoint(21, t=0.3, train_p=0.7, p=0.99),
    )
    assert study.chosen(run).unit == 11
    assert study.select_checkpoint(run, "last").unit == 21


# ── the hypotheses ──────────────────────────────────────────────────────────────────────────


def _record(seed, e_lap, p_rule, p_last, t_last, drop=None):
    r = {
        "seed": seed,
        "e_lap": e_lap,
        "rule": {"P": p_rule, "T": 1.0},
        "last": {"P": p_last, "T": t_last},
    }
    if drop is not None:
        r["centre"] = {"drop": drop}
    return r


def _supporting():
    """Results built so that every pre-registered rule holds."""
    seeds = range(20, 30)
    return {
        "es": [
            _record(s, 2e6 + 1e5 * i, 0.4 + 0.01 * i, 0.2, 0.3, 0.8) for i, s in enumerate(seeds)
        ],
        "es_lr02": [_record(s, 4e6, 0.3, 0.25, 0.8, 0.1 + 0.01 * i) for i, s in enumerate(seeds)],
        "ga": [_record(s, 7e6 + 1e5 * i, 0.15 + 0.01 * i, 0.1, 1.0) for i, s in enumerate(seeds)],
    }


def test_every_hypothesis_holds_on_results_built_to_support_it(study):
    h = study.hypotheses(_supporting())
    assert {k: v["supported"] for k, v in h.items()} == dict.fromkeys(
        ("L1", "Q1", "G1", "R1", "R2", "E1"), True
    )
    # an even count: the median is the mean of the two middle logs
    es = (math.log10(2.4e6) + math.log10(2.5e6)) / 2
    ga = (math.log10(7.4e6) + math.log10(7.5e6)) / 2
    assert h["L1"]["estimate"] == pytest.approx(es - ga)
    assert h["L1"]["steps_ratio"] == pytest.approx(10 ** (es - ga))
    assert h["E1"]["per_seed"] == pytest.approx([0.7 - 0.01 * i for i in range(10)])


def test_the_rules_fail_when_the_results_say_otherwise(study):
    slow = _supporting()
    for r in slow["es"][:6]:
        r["e_lap"] = math.inf  # six ES seeds never lap: its median is "never"
    h = study.hypotheses(slow)
    assert not h["L1"]["supported"] and h["L1"]["estimate"] > 0
    steady = _supporting()
    for r in steady["es"]:
        r["last"]["T"] = 1.0  # ES's centre keeps finishing everything
    assert not study.hypotheses(steady)["Q1"]["supported"]
    same = _supporting()
    for r, g in zip(same["es"], same["ga"], strict=True):
        r["rule"]["P"] = g["rule"]["P"]
    assert not study.hypotheses(same)["G1"]["supported"]
    late = _supporting()
    for r in late["es"]:
        r["last"]["P"] = r["rule"]["P"] + 0.05  # generality not lost late
    h = study.hypotheses(late)
    assert not h["R1"]["supported"] and h["R2"]["supported"]
    calm = _supporting()
    for r in calm["es"]:
        r["centre"]["drop"] = 0.1
    assert not study.hypotheses(calm)["E1"]["supported"]


def test_r1_is_paired_by_seed(study):
    """Each seed's rule checkpoint beats its own last one by 0.05, while the seeds themselves
    spread from 0.1 to 1.0: a paired test sees it, an unpaired one would not."""
    r = _supporting()
    for i, rec in enumerate(r["es"]):
        rec["rule"]["P"] = 0.1 + 0.1 * i
        rec["last"]["P"] = rec["rule"]["P"] - 0.05
    h = study.hypotheses(r)["R1"]
    assert h["per_seed"] == pytest.approx([0.05] * 10)
    assert h["supported"] and h["ci"] == pytest.approx([0.05, 0.05])


def test_e1_needs_the_same_seeds_in_both_es_arms(study):
    r = _supporting()
    r["es_lr02"][0]["seed"] = 99
    with pytest.raises(ValueError, match="same seeds"):
        study.hypotheses(r)


def test_the_failure_pick_is_the_largest_drop_and_then_the_lowest_seed(study):
    def rec(seed, d):
        return {
            "seed": seed,
            "run_id": f"run-{seed}",
            "centre": {"drop": d, "best_unit": 7},
            "last": {"unit": 40},
        }

    pick = study.pick_failure([rec(24, 0.5), rec(22, 0.9), rec(21, 0.9), rec(20, 0.1)])
    assert (pick["seed"], pick["run_id"], pick["drop"]) == (21, "run-21", 0.9)
    assert (pick["last_unit"], pick["best_unit"]) == (40, 7)


# ── a real run folder ───────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_a_real_es_run_is_read_as_its_files_say(study, tmp_path):
    data = resolved(study.study_config("es", 20))
    data["budget"] = {"units": 3, "env_steps": None, "wall_clock_s": None}
    store = train_es_run(study.parse_config(data), tmp_path, extra_meta={"study": "S8a"}).store
    record = study.run_record(store.path)
    metrics = store.read_metrics()
    by_unit = {m["unit"]: m for m in metrics}
    cards = {
        u: json.loads((store.path / "exams" / f"unit_{u}.json").read_text(encoding="utf-8"))
        for u in store.exam_units()
    }
    assert [c["unit"] for c in record["curve"]] == sorted(cards)
    for point in record["curve"]:
        u = point["unit"]
        assert point["env_steps"] == (by_unit[u]["env_steps_total"] if u else 0)
        assert point["training_completion"] == cards[u]["training"]["completion_rate"]
    centre = [m["centre_fitness"] for m in metrics]
    assert record["centre"]["centre_fitness"] == centre
    assert record["centre"]["best"] == max(centre)
    assert record["centre"]["drop"] == pytest.approx(max(centre) - sorted(centre)[1])
    assert record["generations"] == 3 and record["last"]["unit"] == 3
    assert record["native"]["best_fitness"] == [m["best_fitness"] for m in metrics]
    lapped = [u for u in sorted(cards) if cards[u]["training"]["completion_rate"] >= 1.0]
    assert record["e_lap"] == (by_unit[lapped[0]]["env_steps_total"] if lapped else math.inf)
    with pytest.raises(SystemExit, match="exactly one"):  # one run is not the whole study
        study.find_runs(tmp_path)
