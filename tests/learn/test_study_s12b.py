"""Guards for Study S12b part 1 (limitation L12.6): the conditions and their keys, S12's noise
streams, combined cars, the Brief's worked examples (R2, the shortfall, rho), the failure pick, and
a real driver end to end."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.env.car import DEFAULT_PARAMS
from neurodrive.env.episode import run_episode
from neurodrive.env.policies import network_policy
from neurodrive.experiment.baselines import hand_neuron_network, load_hand_neuron

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s12b", ROOT / "scripts" / "study_s12b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _episodes(progress: float, status: str = "crashed") -> list[dict]:
    one = {"progress_frac": progress, "status": status, "steps": 10, "end_s_m": 5.0}
    return [dict(one, best_lap_s=None) for _ in range(10)]


def _neuron():
    return network_policy(hand_neuron_network(load_hand_neuron()))


# ── the conditions ──────────────────────────────────────────────────────────────────────────


def test_the_conditions_are_the_briefs(study):
    s12 = study.s12()
    assert [c.key for c in study.first_set()] == [c.key for c in s12.conditions()]
    assert len(study.second_set()) == 20 + 4 + 4 + 2
    assert len(study.combo_set()) == 5 + 5 + 1 + 1 + 5
    assert len(study.new_conditions()) == 48 and study.new_conditions()[0] == study.NOTHING
    every = [c.key for c in study.conditions_of("s13")]
    assert len(every) == len(set(every)) == 67 + 47
    assert [c.key for c in study.conditions_of("guard")] == [c.key for c in s12.conditions()]
    assert not set(c.key for c in study.new_conditions()[1:]) & set(c.key for c in s12.conditions())
    # Each combination is made of sizes S12 drove alone, so its singles are in S12's cache.
    singles = {c.key for c in s12.conditions()}
    for changes in study.COMBOS.values():
        for k, v in changes.items():
            assert all(key in singles for key in study.keys_of({k: v}))


def test_a_combinations_key_names_every_change(study):
    c = study.with_changes(study.COMBOS["all_four"], repeat=3)
    assert c.key == "noise 2 #3 + grip 0.8 + drag 0.75 + brakes 0.5"
    assert study.with_changes({"grip": 0.8, "drag": 1.5}, repeat=3).key == "grip 0.8 + drag 1.5"
    assert study.Condition(shifted=True, lateral_m=-3.0, heading_deg=15.0).key == (
        "starts -3 m 15 deg"
    )
    assert study.design_digest() == study.design_digest()


def test_a_combined_world_changes_exactly_its_factors(study):
    world = study.world_for(study.with_changes({"grip": 0.8, "drag": 0.75, "brakes": 0.5}))
    p, d = world.params, DEFAULT_PARAMS
    assert p.a_lat_max == pytest.approx(0.8 * d.a_lat_max)
    assert p.drag == pytest.approx(0.75 * d.drag)
    assert p.a_brk == pytest.approx(0.5 * d.a_brk)
    assert (p.v_max, p.a_acc) == (d.v_max, d.a_acc)
    s12 = study.s12()
    for c in s12.conditions():  # S12's own conditions build S12's very worlds
        if c.kind in ("nothing", "grip", "brakes", "starts"):
            mine, theirs = study.world_for(study.from_s12(c)), s12.world_for(c)
            assert mine.params == theirs.params
            assert np.array_equal(mine.cars.x, theirs.cars.x)
            assert np.array_equal(mine.cars.psi, theirs.cars.psi)


def test_noise_uses_s12s_stream_of_the_same_sigma_and_repeat(study):
    s12 = study.s12()
    mine = study.sensing(_neuron(), study.with_changes({"noise": 2.0, "grip": 0.8}, repeat=3))
    theirs = s12.sensing(_neuron(), s12.Condition("noise", 2.0, repeat=3))
    assert np.array_equal(mine.rng.standard_normal(20), theirs.rng.standard_normal(20))
    assert mine.sigma == theirs.sigma
    policy = _neuron()
    assert study.sensing(policy, study.with_changes({"grip": 0.8})) is policy


# ── the Brief's worked examples ─────────────────────────────────────────────────────────────


def test_the_second_sets_robustness_on_the_briefs_example(study):
    drives = {c.key: _episodes(1.0) for c in study.second_set()}
    for size, p in zip(study.SECOND["grip"], (1.0, 1.0, 0.6, 0.3), strict=True):
        drives[f"grip {size:g}"] = _episodes(p)
    assert study.second_scores(drives)["R2_grip"] == pytest.approx(0.725)
    assert study.second_scores(drives)["R2_noise"] == 1.0


def test_the_shortfall_on_the_briefs_example(study):
    changes = study.COMBOS["noise+grip"]
    drives = {c.key: _episodes(0.95) for c in study.repeats({"noise": 2.0})}
    drives["grip 0.8"] = _episodes(0.70)
    for p, obeys in ((0.62, True), (0.71, True), (0.75, False)):
        drives.update({c.key: _episodes(p) for c in study.repeats(changes)})
        s = study.combo_score(drives, changes)
        assert s["obeys"] is obeys and s["min_single"] == pytest.approx(0.70)
        assert s["shortfall"] == pytest.approx(0.70 - p)
        assert s["product"] == pytest.approx(0.665)
    drives.update({c.key: _episodes(0.62) for c in study.repeats(changes)})
    assert study.combo_score(drives, changes)["gap_to_product"] == pytest.approx(-0.045)


def test_rho_on_the_briefs_example(study):
    assert study.rho([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)
    assert study.rho([0.9, 0.5, 0.5], [0.8, 0.4, 0.4]) == pytest.approx(1.0)


def test_c1_holds_only_if_every_combination_reaches_the_share(study):
    def row(obeys: bool) -> dict:
        return {"combos": {name: {"obeys": obeys} for name in study.PAIRS}}

    rows = [row(True)] * 8 + [row(False)] * 2
    assert study.judge_c1(rows)["holds"]
    rows[0] = {"combos": {**row(True)["combos"], "grip+drag": {"obeys": False}}}
    c1 = study.judge_c1(rows)
    assert not c1["holds"] and c1["by_combination"]["grip+drag"]["share"] == pytest.approx(0.7)


def test_the_failure_pick_takes_the_largest_shortfall(study):
    def row(arm: str, seed: int, shortfall: float) -> dict:
        combos = {name: {"shortfall": 0.0} for name in study.PAIRS}
        combos["grip+brakes"] = {"shortfall": shortfall}
        return {"arm": arm, "seed": seed, "run_id": f"{arm}{seed}", "unit": 1, "combos": combos}

    counted = {a: [row(a, 20, 0.1), row(a, 21, 0.1)] for a in study.ARMS}
    counted["neat"][1] = row("neat", 21, 0.4)
    f = study.pick_failure(counted)
    assert (f["arm"], f["seed"], f["combination"]) == ("neat", 21, "grip+brakes")
    assert f["shortfall"] == pytest.approx(0.4)
    counted["ga"][1] = row("ga", 21, 0.4)  # a tie: the order of the methods decides
    assert study.pick_failure(counted)["arm"] == "ga"


# ── a real driver ───────────────────────────────────────────────────────────────────────────


def test_the_unchanged_drive_is_s12s(study):
    s12 = study.s12()
    mine = run_episode(study.world_for(study.NOTHING), _neuron())
    theirs = run_episode(s12.world_for(s12.NOTHING), _neuron())
    assert s12.kept_episodes(mine) == s12.kept_episodes(theirs)


@pytest.mark.slow
def test_a_failure_is_the_saved_drive_with_each_change_alone(study, tmp_path):
    """The hand-wired neuron with noise and less grip: saved, then driven again with the expert
    watching; the same drive, and the same car's drives under each change alone beside it."""
    from neurodrive.experiment.baselines import make_baseline_run

    store = make_baseline_run("hand_neuron", tmp_path).store
    job = {"arm": "hand_neuron", "run_id": store.path.name, "unit": 0}
    make = study.s12().driver_for(tmp_path, job)
    changes = study.COMBOS["noise+grip"]
    wanted = [
        *study.repeats(changes),
        *study.repeats({"noise": 2.0}),
        *study.repeats({"grip": 0.8}),
    ]
    drives = {}
    for c in wanted:
        world = study.world_for(c)
        drives[c.key] = study.s12().kept_episodes(run_episode(world, study.sensing(make(world), c)))
    f = study.failure(tmp_path, {**job, "seed": None, "combination": "noise+grip"}, drives)
    assert f["same_as_the_saved_drive"]
    c, car = study.worst_drive(drives, changes)
    assert f["condition"] == c.key and f["car_index"] == car
    assert set(f["each_change_alone"]) == {f"noise 2 #{c.repeat}", "grip 0.8"}
    shown = f["moments"]["last_step"]
    assert shown["rays_shown_m"] != shown["rays_m"]  # the network saw the noisy rays


def test_a_written_row_keeps_what_the_predictions_and_figures_read(study):
    combo = {"P": 0.6, "min_single": 0.7, "shortfall": 0.1, "obeys": True, "product": 0.5}
    full = {**combo, "singles": {"grip": 0.7}, "gap_to_product": 0.1, "endings": {"crashed": 1.0}}
    row = {
        "T": 1.0,
        "B": 0.2,
        "finished_by_size": {},
        "finished_by_size2": {},
        "combos": {"a": full},
    }
    assert study.slim(row) == {"T": 1.0, "B": 0.2, "combos": {"a": combo}}
    assert row["combos"]["a"] is full  # the row in memory is not changed
