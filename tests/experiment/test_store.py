"""Tests for experiment/store.py: run folder v0 is written and read back faithfully."""

import json
import os
import re
import threading
from contextlib import closing
from datetime import UTC, datetime

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.experiment.store import RUN_VERSION, RunStore
from neurodrive.learn.base import LearnerState

WHEN = datetime(2026, 10, 24, 9, 5, 7, tzinfo=UTC)
CONFIG = {"task": "xor", "layer_sizes": [2, 4, 1], "learning_rate": 1.0, "seed": 3}


def new_store(tmp_path, **kwargs) -> RunStore:
    return RunStore.create(tmp_path, kwargs.get("method", "toy_xor"), "t1", CONFIG, when=WHEN)


def test_folder_name_and_layout(tmp_path):
    store = new_store(tmp_path)
    assert store.path.name == "20261024-090507-toy_xor-t1"
    for item in ("config.yaml", "meta.json", "metrics.jsonl", "checkpoints/index.json"):
        assert (store.path / item).is_file()
    assert (store.path / "extra").is_dir()


def test_same_second_gets_a_suffix(tmp_path):
    a, b, c = new_store(tmp_path), new_store(tmp_path), new_store(tmp_path)
    assert [s.path.name[-5:] for s in (a, b, c)] == ["or-t1", "-t1-2", "-t1-3"]


def test_config_round_trips(tmp_path):
    assert RunStore.open(new_store(tmp_path).path).read_config() == CONFIG


def test_meta_contents_and_finish(tmp_path):
    store = new_store(tmp_path)
    meta = store.read_meta()
    assert meta["run_version"] == RUN_VERSION == 1  # run folder v1 since task 5.5 (ADR-037)
    assert meta["status"] == "running" and meta["ended_at"] is None
    assert meta["run_id"] == store.path.name and meta["method"] == "toy_xor"
    assert {"git_commit", "git_dirty", "python_version", "numpy_version"} <= set(meta)
    store.finish("completed")
    meta = store.read_meta()
    assert meta["status"] == "completed" and meta["ended_at"] is not None
    with pytest.raises(ValueError, match="final status"):
        store.finish("running")
    with pytest.raises(ValueError, match="final status"):
        store.finish("great")


def test_meta_is_never_seen_half_written(tmp_path):
    """Another process reads meta.json while the run rewrites it (the server, the launcher tests).
    A reader must see the old text or the new, never an empty or cut file (CI, 2026-11-28)."""
    store = new_store(tmp_path)
    stop = threading.Event()
    bad: list[str] = []  # every failed read, so a reader that dies cannot pass silently
    reads = 0

    def reader() -> None:
        nonlocal reads
        while not stop.is_set():
            try:
                store.read_meta()  # what the server calls
                reads += 1
            except Exception as error:  # noqa: BLE001 - any failure is what we look for
                bad.append(repr(error))

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        for i in range(300):
            store.update_meta(counter=i)
    finally:
        stop.set()
        thread.join()
    assert bad[:3] == [] and reads > 0
    assert store.read_meta()["counter"] == 299
    assert list(store.path.rglob("*.tmp")) == []  # no temporary file left behind


def test_no_absolute_paths_in_written_files(tmp_path):
    store = new_store(tmp_path)
    store.finish("completed")
    for name in ("meta.json", "config.yaml"):
        text = (store.path / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in text and not re.search(r"[A-Za-z]:\\|/home/|/Users/", text)


def test_metrics_lines_round_trip(tmp_path):
    store = new_store(tmp_path)
    store.append_metrics({"unit": 1, "loss": 0.5, "grad_norm": [1.0, 2.0]})
    store.append_metrics({"unit": 2, "loss": None})
    assert store.read_metrics() == [
        {"unit": 1, "loss": 0.5, "grad_norm": [1.0, 2.0]},
        {"unit": 2, "loss": None},
    ]
    lines = (store.path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["unit"] for line in lines] == [1, 2]
    with pytest.raises(ValueError, match="unit"):
        store.append_metrics({"loss": 1.0})
    with pytest.raises(ValueError):
        store.append_metrics({"unit": 3, "loss": float("nan")})  # NaN is not valid JSON


def test_checkpoints_and_index(tmp_path):
    store = new_store(tmp_path)
    net = init_network(NetworkSpec((2, 4, 1)), make_rng(0))
    for unit in (5, 0, 5, 1):
        store.save_checkpoint(unit, net)
    assert store.checkpoint_units() == [0, 1, 5]
    assert sorted(p.name for p in (store.path / "checkpoints").glob("*.npz")) == [
        "unit_0.npz", "unit_1.npz", "unit_5.npz"
    ]  # fmt: skip
    assert store.load_checkpoint(5).equals(net)
    with pytest.raises(KeyError):
        store.load_checkpoint(2)


def test_extra_arrays(tmp_path):
    store = new_store(tmp_path)
    x, y = np.arange(6.0).reshape(3, 2), np.array([[0.0], [1.0], [1.0]])
    store.save_extra("dataset", x=x, y=y)
    data = store.load_extra("dataset")
    np.testing.assert_array_equal(data["x"], x)
    np.testing.assert_array_equal(data["y"], y)


def test_extra_lines_round_trip_and_are_cut_back(tmp_path):
    # task 7.5 (ADR-056): per-unit lines in extra/<name>.jsonl, cut back like metrics lines
    store = new_store(tmp_path)
    assert store.extra_line_names() == [] and store.read_extra_lines("population") == []
    for unit in (1, 2, 3):
        store.append_metrics({"unit": unit})
        store.append_extra_line("population", {"unit": unit, "fitness": [0.1 * unit, 0.0]})
        store.append_extra_line("lineage", {"unit": unit, "parents": [[0, unit]]})
    assert store.extra_line_names() == ["lineage", "population"]
    assert [r["fitness"] for r in store.read_extra_lines("population")][1] == [0.2, 0.0]
    store.cut_back(1)
    assert store.read_extra_lines("population") == [{"unit": 1, "fitness": [0.1, 0.0]}]
    assert store.read_extra_lines("lineage") == [{"unit": 1, "parents": [[0, 1]]}]
    assert sorted(p.name for p in (store.path / "extra").iterdir()) == [
        "lineage.jsonl", "population.jsonl"
    ]  # fmt: skip
    with pytest.raises(ValueError, match="unit"):
        store.append_extra_line("population", {"fitness": [1.0]})
    with pytest.raises(ValueError, match="extra name"):
        store.append_extra_line("../escape", {"unit": 1})


def test_unit_arrays_round_trip_and_are_cut_back(tmp_path):
    # task 7.6 (ADR-057): per-unit arrays in extra/<name>/unit_<u>.npz, cut back like lines
    store = new_store(tmp_path)
    assert store.unit_array_names() == [] and store.unit_array_units("generations") == []
    for unit in (1, 2, 3, 10):
        store.append_metrics({"unit": unit})
        store.save_unit_arrays("generations", unit, {"genomes": np.full((2, 3), unit / 3)})
    assert store.unit_array_names() == ["generations"]
    assert store.unit_array_units("generations") == [1, 2, 3, 10]  # in number order, not text
    loaded = store.load_unit_arrays("generations", 2)
    assert list(loaded) == ["genomes"] and np.array_equal(loaded["genomes"], np.full((2, 3), 2 / 3))
    store.cut_back(2)
    assert store.unit_array_units("generations") == [1, 2]
    names = sorted(p.name for p in (store.path / "extra" / "generations").iterdir())
    assert names == ["unit_1.npz", "unit_2.npz"]  # no temporary files left either
    with pytest.raises(KeyError, match="no generations arrays for unit 3"):
        store.load_unit_arrays("generations", 3)
    with pytest.raises(ValueError, match="extra name"):
        store.save_unit_arrays("../escape", 1, {"a": np.zeros(1)})
    with pytest.raises(ValueError, match="at least one array"):
        store.save_unit_arrays("generations", 4, {})


def test_bad_names_and_missing_folder(tmp_path):
    with pytest.raises(ValueError, match="tag"):
        RunStore.create(tmp_path, "toy", "../escape", CONFIG)
    with pytest.raises(ValueError, match="method"):
        RunStore.create(tmp_path, "toy xor", "t", CONFIG)
    with pytest.raises(FileNotFoundError):
        RunStore.open(tmp_path / "nothing")


def test_saving_the_state_waits_out_a_short_windows_file_lock(tmp_path, monkeypatch):
    """On Windows a rename fails while another program has one of the files open. In Study S9 that
    ended 10 runs at ``save_state``; a short lock must only delay the save."""
    store = new_store(tmp_path)
    store.save_state(LearnerState({"w": np.zeros(2)}, {"units": 1}), {"unit": 1})
    real, refused = os.replace, []

    def locked_three_times(src, dst):
        if len(refused) < 3:
            refused.append(dst)
            raise PermissionError(5, "Access is denied")
        real(src, dst)

    monkeypatch.setattr(os, "replace", locked_three_times)
    store.save_state(LearnerState({"w": np.ones(2)}, {"units": 2}), {"unit": 2})
    state, runner = store.load_state()
    assert len(refused) == 3
    assert runner == {"unit": 2} and state.info == {"units": 2}
    np.testing.assert_array_equal(state.arrays["w"], np.ones(2))
    assert not (store.path / "state" / "latest.tmp.npz").exists()


def test_extra_lines_backward_reads_from_the_end(tmp_path):
    """Limitation L7.8 (ADR-128): the same lines as read_extra_lines, last first, whatever the
    block size, including blocks shorter than a line, an empty line and a missing final newline."""
    store = new_store(tmp_path)
    assert list(store.extra_lines_backward("lineage")) == []
    assert store.read_extra_line("lineage", 1) is None and not store.has_extra_lines("lineage")
    for unit in range(1, 8):
        store.append_extra_line("lineage", {"unit": unit, "rows": list(range(unit * 5)), "é": "ü"})
    path = store.path / "extra" / "lineage.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # an empty line
    forward = store.read_extra_lines("lineage")
    for block in (1, 2, 7, 40, 65536):
        assert list(store.extra_lines_backward("lineage", block=block)) == forward[::-1]
    path.write_bytes(path.read_bytes().rstrip(b"\n"))  # no newline after the last line
    assert list(store.extra_lines_backward("lineage", block=3)) == forward[::-1]
    assert store.read_extra_line("lineage", 4) == forward[3]
    assert store.read_extra_line("lineage", 9) is None and store.has_extra_lines("lineage")
    # a unit written twice (never left by cut_back, but a dict of the lines would keep the last)
    store.append_extra_line("population", {"unit": 1, "fitness": [1.0]})
    store.append_extra_line("population", {"unit": 1, "fitness": [2.0]})
    assert store.read_extra_line("population", 1) == {"unit": 1, "fitness": [2.0]}
    with closing(store.extra_lines_backward("lineage")) as lines:  # stops early, file closed
        assert next(lines)["unit"] == 7
    with pytest.raises(ValueError, match="at least 1"):
        list(store.extra_lines_backward("lineage", block=0))


def test_one_unit_array(tmp_path):
    store = new_store(tmp_path)
    store.save_unit_arrays("generations", 2, {"genomes": np.eye(2), "status": np.zeros(2)})
    assert np.array_equal(store.load_unit_array("generations", 2, "genomes"), np.eye(2))
    assert store.load_unit_array("generations", 3, "genomes") is None
