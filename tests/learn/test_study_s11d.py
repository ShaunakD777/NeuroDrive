"""Guards for Study S11d (limitation L5.4, ADR-113): tied and differing pairs on the Brief's
numbers, the predictions on made-up networks, the case's rule, and the refusal of drives that are
not the stored card's."""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.env.experts import ScriptedExpert
from neurodrive.experiment.exam import run_exam

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s11d", ROOT / "scripts" / "study_s11d.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(arm: str, seed: int, smooth: float, rate: float, finished: int = 10) -> dict:
    """One made-up network; the same rate at every gap."""
    loop = {"finished": finished, "smoothness": smooth, "r": dict.fromkeys(("0.02", "0.05", "0.1"))}
    loop["r"] = dict.fromkeys(loop["r"], rate)
    return {"arm": arm, "seed": seed, "loop": loop}


def test_ties_and_differences_match_the_worked_example(study):
    assert study.tied(0.0100, 0.0097) and not study.tied(0.0100, 0.0090)
    assert study.differ(0.4, 1.1) and study.differ(1.1, 0.4)
    assert not study.differ(0.4, 0.8)  # twice, but only 0.4 per second more
    assert not study.differ(2.0, 3.0)  # 1 per second more, but only 1.5 times
    assert study.differ(0.0, 0.5)


def test_pairs_are_counted_among_the_tied_ones(study):
    # 0.0100, 0.0097 and 0.0096 tie with each other (3 pairs); 0.02 with none of them.
    got = study.pair_counts([0.0100, 0.0097, 0.0096, 0.02], [0.4, 1.1, 0.5, 3.0])
    assert got == {"pairs": 6, "tied": 3, "tied_and_differ": 2, "share": pytest.approx(2 / 3)}


def made_up(study, ppo=(0.012, 0.3), dagger_rate=0.2) -> list[dict]:
    """Ten seeds of every method: smoothness and rate rise together, except for PPO's."""
    rows = []
    for a, arm in enumerate(study.s11().ARMS):
        smooth, rate = 0.002 + 0.0005 * a, 0.3 + 0.05 * a
        if arm == "ppo":
            smooth, rate = ppo
        if arm == "dagger":
            rate = dagger_rate
        rows += [row(arm, k, smooth * (1 + 0.001 * k), rate + 0.001 * k) for k in range(20, 30)]
    return rows


def test_the_predictions_follow_their_rules(study):
    flipped = study.judge(made_up(study))
    assert flipped["J3"]["holds"] and flipped["J4"]["holds"]
    assert flipped["J3"]["ppo_minus_ga"]["smoothness"]["excludes_zero"]
    jerkier_and_busier = study.judge(made_up(study, ppo=(0.012, 2.0), dagger_rate=0.9))
    assert not jerkier_and_busier["J3"]["holds"] and not jerkier_and_busier["J4"]["holds"]
    rho = jerkier_and_busier["J2"]["rho"]
    assert jerkier_and_busier["J2"]["holds"] == (0.3 <= rho <= 0.9)
    assert not flipped["J1"]["holds"] and flipped["J1"]["tied"] > 0  # tied, all with close rates


def test_method_pairs_are_sorted_by_what_tells_them_apart(study):
    def ten(x):
        return [x * (1 + 0.001 * k) for k in range(10)]

    got = study.method_pairs(
        {
            "a": {"smoothness": ten(1.0), "r": ten(1.0)},
            "b": {"smoothness": ten(2.0), "r": ten(2.0)},  # more of both than a
            "c": {"smoothness": ten(3.0), "r": ten(0.5)},  # most movement, fewest reversals
            "d": {"smoothness": ten(1.0), "r": ten(2.0)},  # moves as a does, reverses as b does
        }
    )
    assert got["pairs"]["same_order"] == [["a", "b"]]
    assert got["pairs"]["opposite_order"] == [["a", "c"], ["b", "c"], ["c", "d"]]
    assert got["pairs"]["only_smoothness"] == [["b", "d"]]
    assert got["pairs"]["only_reversals"] == [["a", "d"]]
    assert got["counts"]["none"] == 0


def test_the_case_is_the_tied_finishing_pair_furthest_apart(study):
    rows = [
        row("ga", 20, 0.0100, 1.5),
        row("ppo", 20, 0.0101, 0.3),
        row("es", 20, 0.0100, 9.0, finished=9),  # furthest, but one drive did not finish
        row("neat", 20, 0.0200, 5.0),  # no tie
    ]
    assert study.pick_case(rows) == (1, 0)  # the calmer first
    assert study.pick_case(rows[2:]) is None


def test_reversals_are_matched_with_ray_jumps(study):
    steer = np.array([0.0, 0.2, 0.0, 0.2, 0.2, 0.2, 0.2, 0.0])  # reversals at steps 2, 3 and 7
    rays = np.full((8, 5), 0.5)
    rays[2, 1] = 1.0  # jumps at step 2 and back at step 3
    rays[4:, 0] = 0.69  # 0.19, 9.5 m: too small
    got = study.jump_counts(steer, rays)
    assert got == {"reversals": 3, "at_jump": 2, "quick": 1, "steps": 8, "steps_with_jump": 2}
    both = study.shares([got, got])
    assert both["share_at_jump"] == pytest.approx(2 / 3) and both["reversals"] == 6
    assert both["share_of_steps_with_jump"] == 0.25


@pytest.mark.slow
def test_an_exam_that_differs_from_its_card_is_refused(study):
    card = run_exam(ScriptedExpert).to_dict()
    exam = study.examine(ScriptedExpert, card, "expert")
    loop = study.summary_of(exam)["loop"]
    assert loop["finished"] == 10
    assert loop["smoothness"] == card["training"]["median_smoothness"]
    assert 0.0 < loop["r"]["0.1"] <= loop["r"]["0.05"] <= loop["r"]["0.02"]
    other = copy.deepcopy(card)
    other["tracks"][3]["episodes"][7]["smoothness"] += 1e-15
    with pytest.raises(SystemExit, match="differs from the card"):
        study.examine(ScriptedExpert, other, "expert")
