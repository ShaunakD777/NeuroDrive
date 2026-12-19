"""Tests for experiment/process.py (limitation L5.8, ADR-118): whether a run's process is there."""

import os
import subprocess
import sys

from neurodrive.experiment.process import is_alive, process_record, this_process
from neurodrive.experiment.store import RunStore


def test_this_process_is_alive_and_looking_does_not_end_it():
    record = this_process()
    assert record["pid"] == os.getpid() and record["started"]
    assert is_alive(record) is True and is_alive(record) is True


def test_a_killed_process_is_not_alive_even_while_a_handle_to_it_is_open():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    record = process_record(child.pid)
    assert is_alive(record) is True
    assert child.poll() is None  # asking did not end it (os.kill(pid, 0) would, on Windows)
    child.kill()
    child.wait(30)
    assert is_alive(record) is False


def test_a_reused_number_is_another_process():
    record = this_process()
    assert is_alive({**record, "started": "1"}) is False


def test_what_cannot_be_known_is_none():
    record = this_process()
    assert is_alive(None) is None and is_alive({}) is None  # runs from before the note
    assert is_alive({**record, "system": "another"}) is None
    assert is_alive({**record, "started": None}) is None


def test_a_run_notes_the_process_that_trains_it(tmp_path):
    meta = RunStore.create(tmp_path, "toy", "t", {}).read_meta()
    assert meta["process"] == this_process()
