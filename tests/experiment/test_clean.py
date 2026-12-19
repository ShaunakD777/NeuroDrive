"""Tests for `nd clean` (limitation L5.9, ADR-119): what may be deleted, and above all what not."""

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.experiment import clean
from neurodrive.experiment.db import check, rebuild
from neurodrive.experiment.process import this_process
from neurodrive.experiment.store import RunStore

START = datetime(2026, 11, 1, tzinfo=UTC)


class Folders:
    """A runs folder and a datasets folder filled by hand, each entry a minute after the last."""

    def __init__(self, root: Path) -> None:
        self.runs, self.demos, self.count = root / "runs", root / "demos", 0
        self.runs.mkdir()
        self.demos.mkdir()

    def when(self) -> datetime:
        self.count += 1
        return START + timedelta(minutes=self.count)

    def run(self, method="toy", tag="t", status="completed", saved=True, config=None, **meta):
        store = RunStore.create(self.runs, method, tag, config or {"seed": 0}, self.when(), meta)
        if saved:
            store.save_checkpoint(0, init_network(NetworkSpec(), make_rng(0)))
        if status != "running":
            store.finish(status)
        return store.path.name

    def dataset(self, name, **meta):
        path = self.demos / f"{self.when():%Y%m%d-%H%M%S}-{name}"
        path.mkdir()
        (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return path.name

    def going(self) -> set[str]:
        return {item.path.name for item in clean.plan(self.runs, self.demos).delete}


@pytest.fixture
def folders(tmp_path) -> Folders:
    return Folders(tmp_path)


def test_only_old_test_runs_and_empty_runs_go(folders):
    old = folders.run(tag="e2e")
    fresh = [folders.run(tag="e2elaunch"), folders.run(tag="e2esweep-s1")]
    empty = folders.run(status="failed", saved=False)
    for kept in (
        {"tag": "e2e"},  # the newest of its kind
        {"tag": "e2e", "method": "ga"},  # another kind
        {"tag": "default"},
        {"tag": "e2e", "method": "ppo", "study": "S9"},
        {"status": "failed", "saved": False, "study": "S9"},
        {"status": "failed"},  # it reached a checkpoint
        {"status": "diverged", "saved": False},
    ):
        folders.run(**kept)
    assert folders.going() == {old, *fresh, empty}


def test_a_run_that_may_be_training_is_never_listed_a_killed_empty_one_is(folders):
    folders.run(tag="e2elaunch", status="running")  # its process is this test: alive
    unknown = folders.run(tag="e2elaunch", status="running")
    RunStore.open(folders.runs / unknown).update_meta(process=None)  # from before ADR-118
    killed = folders.run(status="running", saved=False)
    gone = {**this_process(), "started": "1"}
    RunStore.open(folders.runs / killed).update_meta(process=gone)
    assert folders.going() == {killed}


def test_whatever_something_kept_names_is_kept_to_the_end_of_the_chain(folders):
    """A study's run was pretrained on an e2e run, which learned from an e2e dataset, which a
    network of another e2e run drove: all three stay. Two test runs naming each other both go."""
    teacher = folders.run(method="ga", tag="e2e")
    data = folders.dataset("network-e2e", teacher={"run": teacher})
    pretrained = folders.run(method="imitation", tag="e2e", config={"data": {"dataset": data}})
    folders.run(method="ppo", tag="x", study="S10", pretrained={"run": pretrained})
    pinned = folders.run(tag="e2elaunch")
    lonely = folders.run(tag="e2estop", partner=pinned)
    for method in ("ga", "imitation"):
        folders.run(method=method, tag="e2e")  # newer ones, so age does not protect the old
    folders.dataset("network-e2e")
    assert folders.going() == {pinned, lonely}
    spared = {i.path.name: i.why for i in clean.plan(folders.runs, folders.demos).spared}
    assert spared[data] == f"named by {pretrained}"


def test_logs_by_age_retrained_runs_and_caches(folders):
    logs = folders.runs / ".launches"
    for folder in (logs, folders.runs / ".repro", folders.runs / ".s11_drives"):
        folder.mkdir()
        (folder / "x.log").write_text("12345")
    (logs / "new.log").write_text("1")
    (logs / "launches.jsonl").write_text("")
    for name in ("x.log", "launches.jsonl"):
        os.utime(logs / name, (0, 0))
    found = clean.plan(folders.runs, folders.demos)
    assert [(i.kind, i.path.name, i.size) for i in found.delete] == [
        ("log", "x.log", 5),
        ("retrained runs", ".repro", 5),
    ]
    assert [i.path.name for i in found.caches] == [".s11_drives"]


def test_nd_clean_lists_first_and_deletes_only_with_yes(folders):
    gone, kept = folders.run(tag="e2estop"), folders.run(tag="mine")
    data = folders.dataset("keyboard-e2ekey")
    newest = folders.dataset("keyboard-e2ekey")
    (folders.runs / ".repro").mkdir()
    (folders.runs / ".s5b").mkdir()
    rebuild(folders.runs)
    args = ["clean", "--runs-dir", str(folders.runs), "--datasets-dir", str(folders.demos)]
    before = sorted(p.name for p in folders.runs.iterdir())
    listed = CliRunner().invoke(app, args)
    assert listed.exit_code == 0 and "3 items" in listed.stdout
    assert gone in listed.stdout and "Nothing was deleted" in listed.stdout
    assert (
        ".s5b" not in listed.stdout
        and ".s5b" in CliRunner().invoke(app, [*args, "--caches"]).stdout
    )
    assert sorted(p.name for p in folders.runs.iterdir()) == before
    done = CliRunner().invoke(app, [*args, "--yes"])
    assert done.exit_code == 0 and "deleted 3 of 3 items" in done.stdout
    assert {p.name for p in folders.runs.iterdir() if p.is_dir()} == {kept, ".s5b"}
    assert [p.name for p in folders.demos.iterdir()] == [newest] != [data]
    assert check(folders.runs) == []  # the deleted run's rows are gone too
    assert "nothing to delete" in CliRunner().invoke(app, [*args, "--yes"]).stdout


def test_a_folder_in_use_is_left_whole_and_reported(folders, monkeypatch):
    busy, free = folders.run(tag="e2elaunch"), folders.run(tag="e2estop")
    rebuild(folders.runs)
    original = Path.rename

    def rename(self, target):
        if self.name == busy:
            raise PermissionError("in use")
        return original(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    problems = clean.delete(clean.plan(folders.runs, folders.demos), folders.runs)
    assert problems == [f"not deleted: {busy} (PermissionError)"]
    assert RunStore.open(folders.runs / busy).checkpoint_units() == [0]
    assert not (folders.runs / free).exists() and check(folders.runs) == []
