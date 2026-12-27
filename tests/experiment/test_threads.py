"""Every run folder records how many threads NumPy's matrix library used (limitation L12.9,
ADR-143), and a retraining repeats that setting."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from walk_learner import SEED, WalkLearner, run_killed

from neurodrive.experiment.reproduce import StoredRun, retrain_threads, study_arms
from neurodrive.experiment.runner import resume
from neurodrive.experiment.store import RunStore
from neurodrive.experiment.threads import THREAD_VARIABLES, this_threads, threads_setting


def test_the_record_names_the_variables_the_processors_and_the_count_in_use():
    record = this_threads()
    assert set(record) == {"variables", "cpu_count", "blas", "in_use"}
    assert list(record["variables"]) == list(THREAD_VARIABLES)
    assert record["cpu_count"] == os.cpu_count()
    for library in record["blas"]:
        assert library["user_api"] == "blas" and isinstance(library["num_threads"], int)
        assert "filepath" not in library  # a path can hold a user name
    if record["blas"]:
        assert record["in_use"] == max(b["num_threads"] for b in record["blas"])
    json.dumps(record)  # it goes into meta.json


@pytest.mark.parametrize(
    ("variables", "expected"),
    [
        (
            {"OMP_NUM_THREADS": None, "OPENBLAS_NUM_THREADS": None, "MKL_NUM_THREADS": None},
            "default",
        ),
        ({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}, "1"),
        ({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}, "4"),
        ({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": None, "MKL_NUM_THREADS": None}, None),
    ],
)
def test_a_record_gives_back_the_setting_that_repeats_it(variables, expected):
    assert threads_setting({"variables": variables}) == expected


def test_no_record_gives_no_setting():
    assert threads_setting(None) is None and threads_setting({}) is None


def test_a_new_run_folder_holds_the_record(tmp_path):
    store = RunStore.create(tmp_path, "walk", "t", {"seed": 1})
    meta = store.read_meta()
    assert meta["threads"]["variables"] == {name: os.environ.get(name) for name in THREAD_VARIABLES}
    assert "threads_resumed" not in meta


def test_a_resumed_run_adds_the_threads_it_resumed_with(tmp_path):
    store = run_killed(tmp_path, "during_unit")
    assert resume(WalkLearner(SEED), store) == "completed"
    meta = store.read_meta()
    assert len(meta["threads_resumed"]) == len(meta["resumed_at"]) == 1
    assert meta["threads_resumed"][0]["variables"] == meta["threads"]["variables"]


def _record_in_a_child(tmp_path: Path, threads: str | None) -> dict:
    """Make a run folder in a fresh process whose thread variables are all ``threads`` (or all
    unset) and return its record: the library reads them when NumPy is first imported."""
    env = {k: v for k, v in os.environ.items() if k not in THREAD_VARIABLES}
    if threads is not None:
        env.update(dict.fromkeys(THREAD_VARIABLES, threads))
    code = (
        "import sys; from neurodrive.experiment.store import RunStore; "
        "print(RunStore.create(sys.argv[1], 'walk', 't', {}).path)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return json.loads((Path(out) / "meta.json").read_text(encoding="utf-8"))["threads"]


@pytest.mark.slow
def test_one_thread_and_the_default_record_different_settings_and_counts(tmp_path):
    one = _record_in_a_child(tmp_path, "1")
    default = _record_in_a_child(tmp_path, None)
    assert threads_setting(one) == "1" and threads_setting(default) == "default"
    if one["blas"]:  # NumPy's wheels bring OpenBLAS; a build without BLAS records none
        assert one["in_use"] == 1
        if (os.cpu_count() or 1) > 1:
            assert default["in_use"] > 1


def test_a_retraining_uses_the_recorded_setting_else_the_old_list(tmp_path):
    def make(name, study, threads):
        folder = tmp_path / name
        folder.mkdir()
        meta = {"study": study, "method": "imitation", "tag": f"{name}-s0", "status": "completed"}
        if threads is not None:
            meta["threads"] = {"variables": dict.fromkeys(THREAD_VARIABLES, threads)}
        (folder / "meta.json").write_text(json.dumps(meta))
        (folder / "config.yaml").write_text(yaml.safe_dump({"seed": 0}))
        (folder / "metrics.jsonl").write_text("")

    make("old_listed", "S5a", None)  # made before L12.9, in a study trained without a limit
    make("old_other", "S7", None)
    make("new_one", "S5a", "1")  # the record wins over the list
    make("new_four", "S7", "4")
    arms = study_arms(tmp_path)
    runs: dict[str, StoredRun] = {
        r.path.name: r for a in arms.values() for rs in a.values() for r in rs
    }
    listed = frozenset({"S5a"})
    assert retrain_threads(runs["old_listed"], listed) == "default"
    assert retrain_threads(runs["old_other"], listed) == "1"
    assert retrain_threads(runs["new_one"], listed) == "1"
    assert retrain_threads(runs["new_four"], listed) == "4"
