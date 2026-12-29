"""Guards for Study S11e (limitation L12.4): the config rule (only the seed, the tag and the GA's
and ES's budget change), the shortened dry-check configs, E1-E4 on made-up contrasts and counts,
the agreement count, the failure pick, and, where the stored runs exist, the twins' real configs
and one road and one condition driven exactly as S11 and S12 drove them."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from neurodrive.experiment.store import RunStore

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s11e", ROOT / "scripts" / "study_s11e.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _twins_stored(study) -> bool:
    return all((RUNS / r / "meta.json").is_file() for r in study.twin_ids().values())


def _ga_twin() -> dict:
    return {
        "method": "ga",
        "seed": 20,
        "tag": "s8a-ga-s20",
        "budget": {"units": None, "env_steps": 40_000_000, "wall_clock_s": None},
        "variation": {"mutation_rate": 0.1},
    }


# ── the configs ─────────────────────────────────────────────────────────────────────────────


def test_a_config_changes_only_the_seed_the_tag_and_the_budget(study):
    twin = _ga_twin()
    mine = study.s11e_config(twin, "ga", 33)
    assert mine["seed"] == 33 and mine["tag"] == "s11e-ga-s33"
    assert mine["budget"]["env_steps"] == 10_000_000
    assert twin["seed"] == 20 and twin["budget"]["env_steps"] == 40_000_000  # not touched
    study.check_config(twin, mine)
    assert study.s13().changed_keys(twin, mine) == {"seed", "tag", "budget.env_steps"}


def test_a_method_with_a_ten_m_twin_keeps_its_budget(study):
    twin = {**_ga_twin(), "method": "reinforce", "tag": "s11-reinforce-s20"}
    twin["budget"] = {"units": None, "env_steps": 10_000_000, "wall_clock_s": None}
    mine = study.s11e_config(twin, "reinforce", 31)
    assert study.s13().changed_keys(twin, mine) == {"seed", "tag"}


def test_any_other_change_is_refused(study):
    twin = _ga_twin()
    mine = study.s11e_config(twin, "ga", 33)
    mine["variation"]["mutation_rate"] = 0.2
    with pytest.raises(ValueError, match="variation.mutation_rate"):
        study.check_config(twin, mine)


def test_the_twin_must_be_seed_20_of_the_same_method(study):
    with pytest.raises(ValueError, match="seed 20"):
        study.s11e_config({**_ga_twin(), "seed": 21}, "ga", 30)
    with pytest.raises(ValueError, match="seed 20"):
        study.s11e_config(_ga_twin(), "es", 30)


def test_the_dry_check_shortens_each_kind_of_run(study):
    imitation = study.shortened({"training": {"epochs": 300}}, "imitation")
    assert imitation["training"]["epochs"] == 3
    assert study.shortened({"dagger": {"rounds": 10}}, "dagger")["dagger"]["rounds"] == 2
    ga = study.shortened(_ga_twin(), "ga")
    assert ga["budget"] == {"units": 2, "env_steps": None, "wall_clock_s": None}


def test_the_groups_and_the_seeds(study):
    assert study.GROUPS["all"] == tuple(range(20, 40))
    assert set(study.NEW_SEEDS).isdisjoint(study.OLD_SEEDS)
    tables = {s: np.full((20, 2), s / 100) for s in range(20, 40)}
    stacked = study.stack(tables, study.GROUPS["s30_39"])
    assert stacked.shape == (10, 20, 2) and stacked[0, 0, 0] == 0.30


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def _c(sign: int, estimate: float = 0.1) -> dict:
    return {"estimate": estimate, "ci": [-1, 1], "sign": sign}


def _contrasts(e1: int, e2: int, rs: int, es: int) -> tuple[dict, dict]:
    s11c = {g: {"tight_minus_neuron": {"dagger": _c(e1)}, "fast_minus_normal": {"ga": _c(e2)}}
            for g in ("s20_29", "s30_39", "all")}  # fmt: skip
    s12c = {g: {"grip_imitation_minus": {"random_search": _c(rs), "es": _c(es)}}
            for g in ("s20_29", "s30_39", "all")}  # fmt: skip
    return s11c, s12c


def _counts(es: int, reinforce: int, actor_critic: int) -> dict:
    one = {"es": es, "reinforce": reinforce, "actor_critic": actor_critic}
    return {"s20_29": one, "s30_39": one, "all": one}


def test_e1_to_e3_need_a_clear_sign_in_the_predicted_direction(study):
    p = study.predictions(*_contrasts(1, -1, 1, 1), _counts(12, 14, 14))
    assert all(p[e]["holds"] for e in ("E1", "E2", "E3", "E4"))
    p = study.predictions(*_contrasts(0, 1, 1, 0), _counts(12, 14, 14))
    assert not p["E1"]["holds"] and not p["E2"]["holds"] and not p["E3"]["holds"]


def test_e3_fails_when_a_rival_has_no_counted_network(study):
    s11c, s12c = _contrasts(1, -1, 1, 1)
    s12c["all"]["grip_imitation_minus"]["es"] = None
    assert not study.predictions(s11c, s12c, _counts(12, 14, 14))["E3"]["holds"]


def test_e4_on_the_briefs_example(study):
    """6 + 6 = 12 ES networks meet E4's threshold; 6 + 5 = 11 miss it."""
    s11c, s12c = _contrasts(1, -1, 1, 1)
    assert study.predictions(s11c, s12c, _counts(12, 14, 14))["E4"]["holds"]
    p = study.predictions(s11c, s12c, _counts(11, 14, 14))
    assert not p["E4"]["holds"] and p["E4"]["by_arm"] == {
        "es": False,
        "reinforce": True,
        "actor_critic": True,
    }
    assert not study.predictions(s11c, s12c, _counts(12, 13, 14))["E4"]["holds"]


def test_agreement_counts_equal_signs_including_none(study):
    by_group = {
        "s20_29": {"f": {"a": _c(1), "b": _c(0), "c": None}},
        "s30_39": {"f": {"a": _c(1), "b": _c(-1), "c": _c(0)}},
    }
    a = study.agreement(by_group)
    assert (a["same"], a["of"]) == (2, 3)  # a: +1 = +1, b: 0 != -1, c: none (0) = 0


# ── the failure pick ────────────────────────────────────────────────────────────────────────


def test_the_failure_pick_takes_the_weakest_dagger_and_its_worst_road(study):
    neuron = np.full((20, 2), 0.5)
    tables = {s: np.full((20, 2), 0.6) for s in range(30, 40)}
    tables[34] = np.full((20, 2), 0.4)
    tables[37] = np.full((20, 2), 0.4)  # the same tight Q: the lower seed wins
    tables[34][13, 1] = 0.1  # tight road 13's mirror image: furthest below the neuron
    tables[37][12, 0] = 0.1  # seed 37 ties with seed 34 on tight Q
    records = {s: {"run_id": f"run{s}", "normal": {"unit": s - 29}} for s in range(30, 40)}
    f = study.pick_failure(tables, records, neuron)
    assert (f["seed"], f["run_id"], f["unit"]) == (34, "run34", 5)
    assert f["road_index"] == 2 * 13 + 1
    assert f["road_progress"] == pytest.approx(0.1) and f["neuron_progress"] == 0.5
    assert study.s11().roads()[f["road_index"]].name == "tight_04_mirror"


# ── against the stored runs and caches (skipped where they are missing, as in CI) ────────────


def test_every_twin_rebuilt_by_todays_code_changes_nothing(study):
    if not _twins_stored(study):
        pytest.skip("the twins' run folders are not here")
    for arm in study.ARMS:
        stored = RunStore.open(RUNS / study.twin_ids()[arm]).read_config()
        again = study.twin_config(RUNS, arm)
        extra = study.s13().changed_keys(stored, again)
        assert extra <= {"es.examine_final"}  # added later, off: what the twin ran with
        if extra:
            assert again["es"]["examine_final"] is False
        mine = study.s11e_config(again, arm, 35)
        study.check_config(again, mine)


@pytest.mark.slow
def test_one_road_and_one_condition_drive_as_s11_and_s12_cached_them(study):
    row = study.guard_rows()["dagger"]
    job = study.change_job("dagger", row)
    theirs_roads = study.s11().load_drives(RUNS, job["run_id"], job["unit"])
    theirs_changes = study.s12().load_drives(RUNS, job)
    if theirs_roads is None or theirs_changes is None:
        pytest.skip("S11's and S12's caches are not here")
    network = RunStore.open(RUNS / job["run_id"]).load_checkpoint(job["unit"])
    road = study.s11().roads()[25]  # tight_03_mirror: mirrored starts
    assert study.drive_roads(network, (road,)) == {road.name: theirs_roads[road.name]}
    s12 = study.s12()
    picked = tuple(c for c in s12.conditions() if c.key in ("nothing", "noise 4 #2"))
    mine = study.drive_changes(s12.driver_for(RUNS, job), picked)
    assert mine["drives"] == {c.key: theirs_changes["drives"][c.key] for c in picked}
    assert mine["easing_off"] == theirs_changes["easing_off"]
    assert mine["steering_shake"] == theirs_changes["steering_shake"]
    json.dumps(mine)  # the cache can hold it
