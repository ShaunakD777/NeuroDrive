"""Compare methods counts both stages of Study S10's hybrids exactly as S10 did (limitation
L11.5, ADR-139).

S10 (task 11.4) added each hybrid's first-stage cost in its own script: X(u) = c_E + c_D +
b_E(u) + b_D(u) at every checkpoint it read (``scripts/study_s10.py: read_points``). Compare
methods now adds the same cost from the run's ``meta.json`` (or a student's dataset), so its
environment steps plus frames must equal S10's X at every one of those checkpoints, for all 40
hybrid runs. These tests read the stored runs in ``runs/`` and the datasets in ``data/demos/``,
which are never committed, and are skipped where they are missing (CI).
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from neurodrive.experiment.compare import compare_series, counted, run_series, selection_steps
from neurodrive.experiment.store import RunStore

pytestmark = pytest.mark.slow  # reads about 60 stored run folders (about 20 s)

REPO = Path(__file__).resolve().parents[2]
RUNS, DATASETS = REPO / "runs", REPO / "data" / "demos"
RESULTS = REPO / "docs" / "studies" / "S10_results.json"
HYBRIDS = ("imitation_ga", "imitation_ppo", "ga_ppo", "ga_student")
BUDGET = 10_000_000  # S10's X limit


def hybrid_records() -> list[dict]:
    per_seed = json.loads(RESULTS.read_text(encoding="utf-8"))["per_seed"]
    return [r for arm in HYBRIDS for r in per_seed[arm]]


RECORDS = hybrid_records()
missing = [r["run_id"] for r in RECORDS if not (RUNS / r["run_id"] / "meta.json").is_file()]
needs_runs = pytest.mark.skipif(
    bool(missing) or not DATASETS.is_dir(), reason="Study S10's runs are not in runs/"
)


def series_of(run_id: str):
    s = run_series(RunStore.open(RUNS / run_id), datasets_dir=DATASETS)
    assert s is not None
    return s


def test_s10_has_forty_hybrid_runs():
    assert len(RECORDS) == 40
    assert {r["arm"] for r in RECORDS} == set(HYBRIDS)


@needs_runs
@pytest.mark.parametrize("record", RECORDS, ids=lambda r: f"{r['arm']}-s{r['seed']}")
def test_both_stages_give_s10s_x_at_every_checkpoint(record):
    own = series_of(record["run_id"])
    assert own.first_stage is not None
    first = own.first_stage
    assert first.cost["env_steps"] + first.cost["demo_frames"] == record["spent_before"]
    assert first.run == record["handed_over"]["run_id"]
    both = {c.unit: c.budget for c in counted(own).checkpoints}
    alone = {c.unit: c.budget for c in own.checkpoints}
    for point in record["points"]:
        b, a = both[point["unit"]], alone[point["unit"]]
        assert b["env_steps"] + b["demo_frames"] == point["X"]
        assert a["env_steps"] + a["demo_frames"] == point["X"] - record["spent_before"]


@needs_runs
@pytest.mark.parametrize("record", RECORDS, ids=lambda r: f"{r['arm']}-s{r['seed']}")
def test_the_first_stages_selection_steps(record):
    """S10 counted the first stage's selection steps over its checkpoints within X <= 10 M. The
    first stage's record holds what its rule really read:

    * a fine-tuned run's ``meta.json``: every examined checkpoint of the first run. For an
      imitation first stage (its X stands at 39,338) that is S10's number; for S8a's 40 M-step GA
      the two differ by exactly the training-track exam steps of its checkpoints past 10 M.
    * a student's dataset: 0, because S10's script chose the teacher by its own lap rule and then
      named the unit (``chosen_by`` "unit"); so S10's part is all of the GA's exam steps within
      10 M, which no record holds."""
    own = series_of(record["run_id"])
    first = own.first_stage
    assert first is not None
    within = [c for c in own.checkpoints if c.unit <= record["points"][-1]["unit"]]
    own_read = sum(c.training_steps for c in within)
    assert own_read == record["points"][-1]["S"]
    s10_first = record["selection_steps"] - own_read
    source = series_of(first.run)

    def exam_steps(keep) -> int:
        return sum(
            c.training_steps
            for c in source.checkpoints
            if keep(c.budget["env_steps"] + c.budget["demo_frames"])
        )

    if first.kind == "teacher":
        assert first.selection_steps == 0
        assert s10_first == exam_steps(lambda x: x <= BUDGET)
        return
    past = exam_steps(lambda x: x > BUDGET)
    assert first.selection_steps - s10_first == past
    assert (past == 0) == (first.method == "imitation")
    # and counted, the training rule's selection steps add the first stage's
    assert selection_steps(counted(own), "training") == first.selection_steps + sum(
        c.training_steps for c in own.checkpoints
    )


@needs_runs
def test_second_stage_only_is_todays_comparison():
    """A comparison of S10's hybrids under ``stages="second"`` equals one of the runs read
    without their first stage (as before L11.5), number for number."""
    ids = [r["run_id"] for r in RECORDS if r["seed"] in (20, 21)]
    with_first = [series_of(i) for i in ids]
    without = [replace(s, first_stage=None) for s in with_first]  # as read before L11.5
    for selection in ("last", "training"):
        a = compare_series(with_first, "heldout_progress", "env_steps", selection, stages="second")
        b = compare_series(without, "heldout_progress", "env_steps", selection, stages="both")
        for ga, gb in zip(a.groups, b.groups, strict=True):
            assert ga.curve == gb.curve
            assert ga.table == gb.table
            assert ga.budget is not None and gb.budget is not None
            assert ga.budget.run == gb.budget.run
            assert ga.budget.checkpoint == gb.budget.checkpoint
            assert ga.budget.selection_steps == gb.budget.selection_steps
