"""``POST /api/compare`` counts both stages of a hybrid (api v1.49, limitation L11.5, ADR-139),
on hand-written run folders: a PPO run fine-tuned from an imitation network (the Brief's worked
example), a student whose dataset a GA network recorded, and a GA run from random weights."""

import json

import pytest
from fastapi.testclient import TestClient

from neurodrive.experiment.store import RunStore
from neurodrive.server.app import create_app
from neurodrive.server.schemas import MethodCompareResponse

PRETRAINED = {
    "run": "20261216-061912-imitation-s10-imitation-s20",
    "unit": 3,
    "method": "imitation",
    "chosen_by": "training",
    "cost": {"env_steps": 0, "demo_frames": 39338, "teacher_queries": 0},
    "selection_steps": 898875,
}
TEACHER = {
    "run": "20261208-010747-ga-s8a-ga-s20",
    "unit": 17,
    "method": "ga",
    "chosen_by": "unit",
    "cost": {"env_steps": 8102874, "demo_frames": 0, "teacher_queries": 0},
    "selection_steps": 0,
}


def sig(value: float) -> float:
    """``value`` as the wire sends it: 6 significant digits (task 8.2)."""
    return float(f"{value:.6g}")


def card(train_steps: int) -> dict:
    zero = {"completion_rate": 0.0, "progress_frac_median": 0.5}
    return {
        "exam_version": 1,
        "tracks": [{"split": "train", "episodes": [{"steps": train_steps}]}],
        "training": zero,
        "heldout": {**zero, "crash_rate": 0.0},
    }


def make(runs, method: str, tag: str, unit1: dict, config: dict | None = None, **meta):
    store = RunStore.create(runs, method, tag, {"method": method, "seed": 0, **(config or {})})
    store.append_metrics({"unit": 1, "wall_clock_s": 1.0, **unit1})
    (store.path / "exams").mkdir()
    for unit, steps in ((0, 100), (1, 200)):
        (store.path / "exams" / f"unit_{unit}.json").write_text(json.dumps(card(steps)))
    if meta:
        store.update_meta(**meta)
    store.finish("completed", "units")
    return store.path.name


@pytest.fixture
def setup(tmp_path):
    runs, demos = tmp_path / "runs", tmp_path / "demos"
    (demos / "d-net").mkdir(parents=True)
    (demos / "d-net" / "meta.json").write_text(
        json.dumps({"teacher": {"kind": "network", "params": TEACHER}})
    )
    ids = {
        "ppo": make(runs, "ppo", "h", {"env_steps_total": 4472}, pretrained=PRETRAINED),
        "student": make(
            runs,
            "imitation",
            "st",
            {"demo_frames_total": 45160},
            config={"data": {"dataset": "d-net"}},
        ),
        "ga": make(runs, "ga", "g", {"env_steps_total": 5000}),
    }
    return TestClient(create_app(runs_dir=runs, datasets_dir=demos)), ids


def post(client, run_ids, **options) -> MethodCompareResponse:
    answer = client.post("/api/compare", json={"run_ids": run_ids, **options})
    assert answer.status_code == 200, answer.text
    return MethodCompareResponse.model_validate(answer.json())


def test_both_stages_are_counted_by_default(setup):
    client, ids = setup
    data = post(client, list(ids.values()), budget="demo_frames", selection="training")
    assert data.stages == "both"
    ppo, student, ga = data.groups
    assert ppo.curve_x == [39338.0]  # both checkpoints at 39,338 frames: one step-hold point
    assert ppo.budget.run.demo_frames.median == 39338
    assert ppo.budget.run.env_steps.median == 4472
    assert ppo.budget.selection_steps is not None
    assert ppo.budget.selection_steps.median == 898875 + 300
    first = ppo.budget.first_stage
    assert first is not None and first.runs == 1
    assert (first.demo_frames.median, first.selection_steps.median) == (39338, 898875)
    assert student.budget.run.env_steps.median == sig(8102874)
    assert student.budget.run.demo_frames.median == 45160
    assert student.final_budget == [45160.0]
    assert ga.budget.first_stage is None and ga.budget.run.env_steps.median == 5000


def test_second_stage_only_shows_the_runs_own_part(setup):
    client, ids = setup
    data = post(client, [ids["ppo"], ids["student"]], budget="env_steps", stages="second")
    assert data.stages == "second"
    ppo, student = data.groups
    assert ppo.curve_x == [0.0, 4472.0]
    assert ppo.budget.run.demo_frames.median == 0
    assert student.budget.run.env_steps.median == 0
    # the first stage's line stays, marked not included by the page
    assert ppo.budget.first_stage is not None and student.budget.first_stage is not None
    assert student.budget.first_stage.env_steps.median == sig(8102874)


def test_an_unknown_stages_value_is_refused(setup):
    client, ids = setup
    answer = client.post("/api/compare", json={"run_ids": [ids["ga"]], "stages": "first"})
    assert answer.status_code == 422
