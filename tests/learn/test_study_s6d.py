"""Guards for Study S6d (docs/studies/S6d.md; limitation L7.5): the 30 jobs; each new config is
its twin's with only the tag and the selection changed; the matching pressure and the worked
example's chances; the diversity half-life; when a run falls behind its twin; P1-P4 on numbers
built to hold and to fail."""

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

from neurodrive.learn.evolution.selection import rank_probabilities, tournament_probabilities

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    name = "study_s6d"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


TWIN = {
    "method": "ga",
    "seed": 23,
    "tag": "s6b-ten_fixed-s23",
    "selection": {"method": "tournament", "tournament_size": 3, "rank_pressure": 1.5},
    "variation": {"crossover_rate": 0.5, "mutation_rate": 0.02, "mutation_sigma": 0.05},
    "fitness": {"track": None, "tracks": ["training/train_gentle_01"], "starts": "fixed"},
    "budget": {"units": None, "env_steps": 40_000_000, "wall_clock_s": None},
}


def test_thirty_jobs_strictest_arm_first(study):
    jobs = study.wanted()
    assert len(jobs) == 30 and len(set(jobs)) == 30
    assert jobs[0] == ("t7", 20) and jobs[-1] == ("t2", 29)
    assert {arm for arm, _ in jobs} == {"t2", "rank198", "t7"}  # t3 is S6b's, reused


def test_each_config_changes_only_the_tag_and_the_selection(study):
    changed = study.s6b().s13().changed_keys
    t2 = study.arm_config(TWIN, "t2", 23)
    assert t2["tag"] == "s6d-t2-s23" and t2["selection"]["tournament_size"] == 2
    assert changed(TWIN, t2) == {"tag", "selection.tournament_size"}
    rank = study.arm_config(TWIN, "rank198", 23)
    assert rank["selection"] == {"method": "rank", "tournament_size": 3, "rank_pressure": 1.98}
    assert changed(TWIN, rank) == {"tag", "selection.method", "selection.rank_pressure"}
    assert study.arm_config(TWIN, "t7", 23)["selection"]["tournament_size"] == 7
    assert TWIN["selection"]["tournament_size"] == 3  # the twin's own dict is untouched
    with pytest.raises(ValueError, match="seed"):
        study.arm_config(TWIN, "t2", 24)
    with pytest.raises(ValueError, match="not an arm"):
        study.arm_config(TWIN, "t3", 23)


def test_a_config_that_also_changes_the_mutation_is_refused(study):
    """The planted bug: an arm that changes one more setting than its selection."""
    mine = study.arm_config(TWIN, "t7", 23)
    planted = copy.deepcopy(mine)
    planted["variation"]["mutation_rate"] = 0.1
    with pytest.raises(ValueError, match="more than the selection"):
        study.check_config(TWIN, planted)


def test_the_matching_pressure_and_the_worked_example(study):
    assert study.matching_pressure(50) == pytest.approx(1.98)
    assert study.matching_pressure(4) == pytest.approx(1.75)
    f = [0.3, 1.2, 0.9, 1.9]  # places 3, 1, 2, 0
    t2 = tournament_probabilities(f, size=2)
    rank = rank_probabilities(f, pressure=1.75)
    assert t2 == pytest.approx([1 / 16, 5 / 16, 3 / 16, 7 / 16])
    assert rank == pytest.approx(t2, abs=1e-15)
    assert study.chance_gap(f) < 1e-15
    tied = [0.0] * 20 + [float(i) for i in range(1, 31)]  # 20 stalled networks share their places
    assert study.chance_gap(tied) < 1e-15
    assert study.chance_gap([0.3, 1.2, 0.9, 1.9, 0.5]) < 1e-15
    # a pressure that does not match is caught
    assert max(abs(tournament_probabilities(f, 2) - rank_probabilities(f, 1.5))) > 0.01


def test_the_best_networks_copies(study):
    assert study.best_copies("t2") == pytest.approx(1.98)
    assert study.best_copies("rank198") == pytest.approx(1.98)
    assert study.best_copies("t3") == pytest.approx(2.9404)
    assert study.best_copies("t7") == pytest.approx(6.5937, abs=1e-4)


def test_the_diversity_half_life(study):
    assert study.half_life([7.64, 7.40, 7.06, 6.14, 3.64, 1.77]) == (5, False)
    assert study.half_life([4.0, 3.0, 2.5]) == (4, True)  # never halves: G + 1, marked
    # exactly on half counts ("<=" not "<"): a planted "<" would give 3 here
    assert study.half_life([4.0, 2.0, 1.0]) == (2, False)
    with pytest.raises(ValueError):
        study.half_life([])


def test_when_a_run_falls_behind_its_twin(study):
    mine = [[2, 0, 0.3], [4, 0, 0.5], [6, 0, 0.6]]
    twin = [[2, 0, 0.4], [4, 0, 0.5], [6, 0, 0.7]]
    assert study.fell_behind(mine, twin) == 6  # behind at 2, level at 4, behind from 6 on
    assert study.fell_behind(twin, mine) is None
    assert study.fell_behind([[2, 0, 0.1], [4, 0, 0.9]], [[2, 0, 0.5], [4, 0, 0.6]]) is None


def records(study, q: dict[str, list[float]], h: dict[str, list[float]]) -> dict:
    return {
        arm: {20 + i: {"Q": q[arm][i], "H": h[arm][i]} for i in range(10)} for arm in study.ARMS
    }


def test_the_predictions_hold_as_written(study):
    base = [0.70 + 0.01 * i for i in range(10)]
    wobble = [b + 0.01 * (-1) ** i for i, b in enumerate(base)]
    q = {"t2": base, "rank198": wobble, "t3": base, "t7": [b - 0.05 for b in base]}
    h = {
        "t2": [10 + i for i in range(10)],
        "rank198": [12 + i for i in range(10)],
        "t3": [7 + i for i in range(10)],
        "t7": [4 + i for i in range(10)],
    }
    made = study.predictions(records(study, q, h))
    assert all(made[p]["holds"] for p in ("P1", "P2", "P3", "P4")), made


def test_the_predictions_fail_as_written(study):
    base = [0.70 + 0.01 * i for i in range(10)]
    q = {
        "t2": [b + 0.10 for b in base],  # clearly above t3: P3 fails
        "rank198": [b + 0.20 for b in base],  # clearly above t2: P1 fails
        "t3": base,
        "t7": base,
    }
    same = [7 + i for i in range(10)]
    h = {"t2": same, "rank198": same, "t3": same, "t7": same}  # no order: P2 and P4 fail
    made = study.predictions(records(study, q, h))
    assert not any(made[p]["holds"] for p in ("P1", "P2", "P3", "P4")), made
