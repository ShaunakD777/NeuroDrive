"""Guards for the Study S7 follow-up (task 8.4, ADR-072): the rank correlation and the steering
coverage on the Brief's worked examples, the stated rules that pick the failures, a replayed
drive is the exam's own drive of the same car, and the Network view's numbers are a complete
receipt of the network's output."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.policies import MLPPolicy
from neurodrive.env.track import Track
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, EXAM_V1, exam_track

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def follow():
    path = ROOT / "scripts" / "study_s7_followup.py"
    spec = importlib.util.spec_from_file_location("study_s7_followup", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _driving_network(seed: int = 3):
    spec = NetworkSpec((7, 16, 16, 2))  # tanh hidden and output, as every S7 network
    return init_network(spec, make_rng(seed))


def test_rank_correlation_on_the_briefs_worked_examples(follow):
    # No ties: ranks of y are 1, 3, 2, 4; d = 0, -1, 1, 0; rho = 1 - 6 * 2 / (4 * 15) = 0.8.
    assert follow.rank_correlation([1, 2, 3, 4], [10, 30, 20, 40]) == pytest.approx(0.8)
    # Ties share the mean of their ranks: (10, 20, 20, 40) -> (1, 2.5, 2.5, 4), rho = 0.9487.
    assert list(follow.average_ranks([10, 20, 20, 40])) == [1.0, 2.5, 2.5, 4.0]
    assert follow.rank_correlation([1, 2, 3, 4], [10, 20, 20, 40]) == pytest.approx(
        4.5 / np.sqrt(5 * 4.5)
    )
    assert follow.rank_correlation([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert follow.rank_correlation([1, 2, 3], [5, 5, 5]) is None  # a constant list
    assert follow.average_ranks([3.0, 1.0, 3.0, 3.0]).tolist() == [3.0, 1.0, 3.0, 3.0]


def test_steer_coverage_on_the_briefs_worked_example(follow):
    assert follow.steer_coverage([-0.7, 0.1, 0.65, -0.2], 0.6) == 0.5
    assert follow.steer_coverage([-0.6, 0.6, 0.59], 0.6) == pytest.approx(2 / 3)  # >= counts
    assert follow.steer_coverage([], 0.5) == 0.0


def _row(seed, p, c, run="r"):
    return {"seed": seed, "run_id": f"{run}{seed}", "rule": {"P": p, "C": c, "unit": seed + 1}}


def test_the_best_generaliser_rule_breaks_ties_as_stated(follow):
    per_seed = {
        "imitation": [_row(10, 0.9, 0.5), _row(11, 1.0, 0.5)],
        "dagger": [_row(12, 1.0, 0.75), _row(10, 1.0, 0.75)],
        "ga": [_row(10, 1.0, 0.75)],
        "random_search": [_row(10, 0.2, 0.0)],
    }
    # P ties at 1.0; C 0.75 beats 0.5; DAgger comes before the GA; seed 10 before seed 12.
    assert follow.best_generaliser(per_seed) == {
        "arm": "dagger",
        "seed": 10,
        "run_id": "r10",
        "unit": 11,
    }


def test_the_worst_episode_is_the_lowest_progress_then_the_earliest_start(follow):
    card = {
        "tracks": [
            {"track": "a", "episodes": [{"start_index": 0, "progress_frac": 0.0}]},
            {
                "track": "b",
                "episodes": [
                    {"start_index": 0, "progress_frac": 0.3},
                    {"start_index": 1, "progress_frac": 0.1},
                    {"start_index": 2, "progress_frac": 0.1},
                ],
            },
        ]
    }
    assert follow.worst_episode(card, "b")["start_index"] == 1


@pytest.mark.slow
def test_a_replayed_drive_is_the_exams_own_drive_of_that_car(follow):
    network = _driving_network()
    track = Track.from_json(DEFAULT_TRACKS_DIR / "hairpins_01.json")
    part, recording = exam_track(track, lambda world: MLPPolicy(network), EXAM_V1)
    for car in (0, 6):
        drive = follow.replay(network, "hairpins_01", car)
        assert drive["episode"] == part.episodes[car]
        n = drive["steps"]
        assert n == part.episodes[car]["steps"]
        assert np.array_equal(drive["x"], recording.x[: n + 1, car])
        assert np.array_equal(drive["observation"], recording.observation[:n, car])
        # The recorded action is the network's forward pass on the recorded observation.
        assert np.allclose(forward(network, drive["observation"]).output, drive["action"])
        assert drive["label"].shape == (n, 2)
        assert np.all(np.abs(drive["label"]) <= 1.0)


def test_the_network_view_numbers_are_a_complete_receipt(follow):
    network = _driving_network(seed=5)
    observation = make_rng(9).uniform(0.0, 1.0, size=7)
    reading = follow.network_reading(network, observation)
    trace = forward(network, observation)
    assert reading["output"] == [round(float(v), 4) for v in trace.output]
    # The steering output's z = its bias + the 16 contributions w_j a_j of the last hidden layer.
    w, a = network.weights[-1][0], trace.activations[-2]
    assert reading["steer_receipt"]["z"] == pytest.approx(
        float(trace.weighted_sums[-1][0]), abs=1e-4
    )
    assert reading["steer_receipt"]["z"] == pytest.approx(
        float(network.biases[-1][0] + np.sum(w * a)), abs=1e-4
    )
    top = reading["steer_receipt"]["top"]
    largest = np.argsort(-np.abs(w * a), kind="stable")[:3]
    assert [t["hidden_neuron"] for t in top] == [int(i) for i in largest]
    assert top[0]["contribution"] == pytest.approx(float(w[largest[0]] * a[largest[0]]), abs=1e-4)
    shares = [float(np.mean(np.abs(h) > 0.95)) for h in trace.activations[1:-1]]
    assert reading["saturated_share"] == [round(s, 4) for s in shares]


def _card(t: float, train_steps: tuple[int, ...]) -> dict:
    return {
        "training": {"completion_rate": t},
        "tracks": [
            {"split": "train", "episodes": [{"steps": n} for n in train_steps]},
            {"split": "heldout", "episodes": [{"steps": 999}]},
        ],
    }


def test_lap_cost_adds_the_exam_drives_up_to_the_first_lapping_checkpoint(follow, tmp_path):
    import json

    # Examined at units 0, 1, 5, 10; unit 5 is the first to lap. Finding it costs the
    # training-track drives of units 0, 1 and 5: 150 + 300 + 2000 = 2450 (unit 10 is not read,
    # and unit 10 must not sort before unit 5).
    cards = {0: _card(0.0, (100, 50)), 1: _card(0.5, (200, 100)), 5: _card(1.0, (1000, 1000))}
    cards[10] = _card(1.0, (3000, 3000))  # read first if units sorted as text: 6450
    per_seed = {}
    for arm, x_lap in (("imitation", 400), ("dagger", 400), ("ga", 9550), ("random_search", 9550)):
        folder = tmp_path / f"run-{arm}" / "exams"
        folder.mkdir(parents=True)
        for unit, card in cards.items():
            (folder / f"unit_{unit}.json").write_text(json.dumps(card), encoding="utf-8")
        per_seed[arm] = [{"run_id": f"run-{arm}", "x_lap": x_lap, "seed": 10}]
    per_seed["ga"].append({"run_id": "never", "x_lap": None, "seed": 11})  # never lapped: skipped
    cost = follow.lap_cost(tmp_path, per_seed)
    assert cost["imitation"] == {
        "seeds": 1,
        "x_lap": 400,
        "selection_steps_to_find_it": 2450,
        "x_lap_plus_finding": 2850,
    }
    assert cost["ga"]["seeds"] == 1
    assert cost["ratio imitation/ga"] == round(2850 / 12000, 4)
