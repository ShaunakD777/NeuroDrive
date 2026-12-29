"""Run folders, version 1 (ADR-030, ADR-037): everything one training run leaves on disk.

A run folder is the master record of a run (ADR-007). Version 1 (task 5.5) adds ``exams/``,
``state/`` and the meta fields ``budget``, ``exams``, ``stop_reason``, ``resumed_at`` and
``exam_wall_clock_s`` to version 0 (ADR-030), which is a strict subset and is still read:

    runs/<YYYYMMDD-HHMMSS>-<method>-<tag>/
      config.yaml        the fully resolved config, including the seed
      meta.json          run_version, status, start/end time (UTC), git commit + dirty flag,
                         Python / NumPy / NeuroDrive versions, ``sweep`` (the sweep id)
                         for runs made by ``nd sweep``, and ``study`` (the study id, e.g. S4)
                         for runs made for a study (task 5.10, ADR-043), and ``process``, the
                         process that trains it (limitation L5.8, ADR-118, ``process.py``),
                         and ``threads``, how many threads NumPy's matrix library used
                         (limitation L12.9, ADR-143, ``threads.py``; ``threads_resumed`` holds
                         the same record for each later ``nd resume``)
      metrics.jsonl      one JSON object per unit (unit, budget totals, wall_clock_s, the
                         learner's native metrics)
      checkpoints/       unit_<n>.npz (network files, core/nn/io.py) + index.json {"units": [...]}
      exams/             unit_<n>.json: Driving Exam cards of examined checkpoints (exam v1)
      noisy_exams/       unit_<n>.json: for an RL run, the same exam driven with the policy's
                         noise (limitation L10.1b, ADR-134; ``experiment/noisy_exam.py``)
      state/             latest.npz: the learner's state after the latest unit, for resuming
      pretrained.npz     (a GA or PPO run that starts from a pretrained network only) the exact
                         bytes of the checkpoint file it started from, so ``nd resume`` needs
                         no other run folder (limitation L11.6, ADR-138)
      validation/        unit_<n>.json: the checkpoint's drives on the validation roads and
                         its score V, written by ``nd validate`` after training (limitation
                         L5.2, ADR-109; ``experiment/validate.py``)
      training_roads/    unit_<n>.json: for a run trained on several roads, the checkpoint's
                         drives on its own training roads, for its training rule (L5.2)
      extra/             method-specific data: arrays, e.g. the toy dataset (extra/dataset.npz),
                         and per-unit lines, e.g. the GA's extra/population.jsonl (task 7.5),
                         and per-unit arrays, extra/<name>/unit_<n>.npz, e.g. every scored GA
                         generation's genomes in extra/generations/ (task 7.6, ADR-057)
      stop_requested     (only while asked to stop, task 5.8) an empty file: the runner ends
                         the run cleanly after the unit in progress

``status`` is one of running, completed, diverged, failed. The state file is replaced
atomically (written to ``latest.tmp.npz``, then renamed), so a kill never leaves half a state;
``meta.json`` and ``checkpoints/index.json`` are replaced the same way (via ``<name>.tmp``), so
another process reading them while the run writes never finds them empty.
Nothing personal is stored: no absolute paths, no user names. ``runs/`` is git-ignored.
"""

import json
import os
import platform
import subprocess
import time
from collections.abc import Generator
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import neurodrive
from neurodrive.core.nn.io import AnyNetwork, load_any_network, save_any_network
from neurodrive.experiment.exam import ExamResult
from neurodrive.experiment.process import this_process
from neurodrive.experiment.threads import this_threads
from neurodrive.learn.base import LearnerState

RUN_VERSION = 1
STATUSES = ("running", "completed", "diverged", "failed")
# Drives read only to choose a checkpoint, each in its own folder (limitation L5.2, ADR-109).
SELECTION_KINDS = ("validation", "training_roads")
NOISY_EXAMS = "noisy_exams"  # limitation L10.1b, ADR-134: an RL checkpoint's noisy cards
STOP_FILE = "stop_requested"  # task 5.8, ADR-041: another process asks a run to stop
START_NETWORK = "pretrained.npz"  # limitation L11.6, ADR-138: the network a fine-tuned run began as
_NAME_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


def _check_name(kind: str, value: str) -> None:
    if not value or not set(value) <= _NAME_CHARS:
        raise ValueError(f"{kind} must be letters, digits, '_' or '-', got {value!r}")


def check_study(study: str) -> None:
    """Raise ``ValueError`` unless ``study`` is a valid study id (letters, digits, '_', '-')."""
    _check_name("study", study)


def _git_info() -> dict[str, Any]:
    """Commit hash and dirty flag of the source checkout, or None for both outside a git repo."""
    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=here,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit, "git_dirty": bool(status.strip())}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _replace(tmp: Path, target: Path, tries: int = 50) -> None:
    """Rename ``tmp`` over ``target``. On Windows the rename fails while another process has either
    file open (the server reading it, or a program such as a virus scanner looking at a file just
    written), so it is tried again for up to about half a second;
    on Linux and macOS the first try always succeeds."""
    for attempt in range(tries):
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.01)


def _read_json(path: Path, tries: int = 50) -> dict[str, Any]:
    """Read a JSON file that another process may be replacing (see :func:`_replace`). On Windows
    opening it fails for a moment while the rename happens, so it is tried again for up to about
    half a second; the text read is always a whole file, the old one or the new."""
    for attempt in range(tries):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.01)
    raise AssertionError("unreachable")


class RunStore:
    """Reads and writes one run folder. Create a new run with :meth:`create`, open one with
    :meth:`open`."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    # --- creating and finishing ---

    @classmethod
    def create(
        cls,
        runs_dir: str | Path,
        method: str,
        tag: str,
        config: dict[str, Any],
        when: datetime | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> "RunStore":
        """Make ``<runs_dir>/<YYYYMMDD-HHMMSS>-<method>-<tag>/`` and write config and meta.

        ``when`` (default: now, UTC) sets the timestamp in the name. If that folder already
        exists, ``-2``, ``-3``, ... is appended. The run starts with status "running".
        ``extra_meta`` adds fields to ``meta.json``, e.g. ``{"sweep": <sweep id>}`` (ADR-033)
        or ``{"study": "S4"}`` (ADR-043; checked like a tag).
        """
        _check_name("method", method)
        _check_name("tag", tag)
        if extra_meta and "study" in extra_meta:
            check_study(extra_meta["study"])
        when = when or datetime.now(UTC)
        base = Path(runs_dir) / f"{when:%Y%m%d-%H%M%S}-{method}-{tag}"
        path, n = base, 1
        while path.exists():
            n += 1
            path = base.with_name(f"{base.name}-{n}")
        (path / "checkpoints").mkdir(parents=True)
        (path / "extra").mkdir()
        store = cls(path)
        with open(path / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False)
        meta = {
            "run_version": RUN_VERSION,
            "run_id": path.name,
            "method": method,
            "tag": tag,
            "status": "running",
            "started_at": _now(),
            "ended_at": None,
            **_git_info(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "neurodrive_version": neurodrive.__version__,
            "process": this_process(),  # who trains it (limitation L5.8, ADR-118)
            "threads": this_threads(),  # BLAS threads (limitation L12.9, ADR-143)
            **(extra_meta or {}),
        }
        store._write_json("meta.json", meta)
        store._write_json("checkpoints/index.json", {"units": []})
        (path / "metrics.jsonl").touch()
        return store

    @classmethod
    def open(cls, path: str | Path) -> "RunStore":
        """Open an existing run folder (checks that meta.json is there)."""
        store = cls(Path(path))
        if not (store.path / "meta.json").is_file():
            raise FileNotFoundError(f"not a run folder (no meta.json): {store.path.name}")
        return store

    def finish(self, status: str, stop_reason: str | None = None) -> None:
        """Record the final status, why the run stopped (run v1) and the end time."""
        if status not in STATUSES or status == "running":
            raise ValueError(f"final status must be one of {STATUSES[1:]}, got {status!r}")
        meta = self.read_meta()
        meta["status"], meta["ended_at"] = status, _now()
        if stop_reason is not None:
            meta["stop_reason"] = stop_reason
        self._write_json("meta.json", meta)

    def update_meta(self, **fields: Any) -> None:
        """Set (or replace) fields of meta.json."""
        self._write_json("meta.json", {**self.read_meta(), **fields})

    # --- asking a run to stop (task 5.8, ADR-041) ---

    def request_stop(self) -> None:
        """Ask the process training this run to stop after its current unit (an empty file)."""
        (self.path / STOP_FILE).touch()

    def stop_requested(self) -> bool:
        return (self.path / STOP_FILE).is_file()

    def clear_stop_request(self) -> None:
        (self.path / STOP_FILE).unlink(missing_ok=True)

    # --- writing during the run ---

    def append_metrics(self, record: dict[str, Any]) -> None:
        """Add one unit's line to metrics.jsonl (``record`` must contain ``unit``)."""
        if "unit" not in record:
            raise ValueError("a metrics record needs a 'unit' entry")
        with open(self.path / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")

    def save_checkpoint(self, unit: int, network: AnyNetwork) -> None:
        """Save ``network`` as checkpoints/unit_<unit>.npz and list it in index.json: a layered
        network file, or a DAG file for a NEAT network (network file v2, ADR-080)."""
        save_any_network(network, self.path / "checkpoints" / f"unit_{unit}.npz")
        units = sorted(set(self.checkpoint_units()) | {unit})
        self._write_json("checkpoints/index.json", {"units": units})

    def save_start_network(self, source: str | Path) -> None:
        """Copy the network file ``source`` a run starts from into the folder as pretrained.npz,
        byte for byte, so its SHA-256 checksum is the source's (limitation L11.6, ADR-138). It is
        written under a temporary name and renamed, so a kill never leaves half a copy."""
        tmp = self.path / "pretrained.tmp.npz"
        tmp.write_bytes(Path(source).read_bytes())
        _replace(tmp, self.path / START_NETWORK)

    def save_exam(self, unit: int, result: ExamResult) -> None:
        """Save a checkpoint's exam card as exams/unit_<unit>.json."""
        result.save(self.path / "exams" / f"unit_{unit}.json")

    def save_noisy_exam(self, unit: int, result: ExamResult) -> None:
        """Save a checkpoint's noisy card as noisy_exams/unit_<unit>.json (ADR-134)."""
        result.save(self.path / NOISY_EXAMS / f"unit_{unit}.json")

    def save_state(self, state: LearnerState, runner: dict[str, Any]) -> None:
        """Replace state/latest.npz with the learner's ``state`` and the runner's bookkeeping.

        Arrays are stored under their own names with an ``a_`` prefix; ``state.info`` and
        ``runner`` (unit, budget totals, clocks) go into one JSON text entry. The file is written
        under a temporary name and then renamed over the old one: a rename is all-or-nothing, so
        a kill leaves either the old state or the new one, never half of one.
        """
        folder = self.path / "state"
        folder.mkdir(exist_ok=True)
        text = json.dumps({"learner": state.info, "runner": runner}, allow_nan=False)
        arrays = {f"a_{name}": value for name, value in state.arrays.items()}
        tmp = folder / "latest.tmp.npz"
        np.savez(tmp, __info__=np.array(text), **arrays)
        _replace(tmp, folder / "latest.npz")

    def load_state(self) -> tuple[LearnerState, dict[str, Any]] | None:
        """The saved learner state and runner bookkeeping, or None if no unit saved one yet."""
        path = self.path / "state" / "latest.npz"
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            info = json.loads(str(data["__info__"]))
            arrays = {key[2:]: data[key] for key in data.files if key.startswith("a_")}
        return LearnerState(arrays=arrays, info=info["learner"]), info["runner"]

    def cut_back(self, unit: int) -> None:
        """Forget everything after ``unit``: later metrics lines, checkpoints and exam cards, and a
        state file a kill left half-written. Used before resuming from a state of ``unit``."""
        kept = [m for m in self.read_metrics() if m["unit"] <= unit]
        text = "".join(json.dumps(m, allow_nan=False) + "\n" for m in kept)
        tmp = self.path / "metrics.tmp.jsonl"
        tmp.write_text(text, encoding="utf-8")
        _replace(tmp, self.path / "metrics.jsonl")
        later = [u for u in self.checkpoint_units() if u > unit]
        for u in later:
            (self.path / "checkpoints" / f"unit_{u}.npz").unlink(missing_ok=True)
        self._write_json(
            "checkpoints/index.json", {"units": [u for u in self.checkpoint_units() if u <= unit]}
        )
        for u in self.exam_units():
            if u > unit:
                (self.path / "exams" / f"unit_{u}.json").unlink()
        for u in self.noisy_exam_units():
            if u > unit:
                (self.path / NOISY_EXAMS / f"unit_{u}.json").unlink()
        for kind in SELECTION_KINDS:
            for u in self.selection_units(kind):
                if u > unit:
                    (self.path / kind / f"unit_{u}.json").unlink()
        for name in self.extra_line_names():
            lines = [r for r in self.read_extra_lines(name) if r["unit"] <= unit]
            text = "".join(json.dumps(r, allow_nan=False) + "\n" for r in lines)
            tmp = self.path / "extra" / f"{name}.tmp.jsonl"
            tmp.write_text(text, encoding="utf-8")
            _replace(tmp, self.path / "extra" / f"{name}.jsonl")
        for name in self.unit_array_names():
            for u in self.unit_array_units(name):
                if u > unit:
                    self._unit_array_path(name, u).unlink()
        (self.path / "state" / "latest.tmp.npz").unlink(missing_ok=True)

    def save_extra(self, name: str, **arrays: np.ndarray) -> None:
        """Save named arrays to extra/<name>.npz."""
        _check_name("extra name", name)
        np.savez(self.path / "extra" / f"{name}.npz", **arrays)

    def append_extra_line(self, name: str, record: dict[str, Any]) -> None:
        """Add one unit's line to extra/<name>.jsonl (task 7.5, ADR-056; ``record`` must contain
        ``unit``). ``cut_back`` removes later lines, like later metrics lines."""
        _check_name("extra name", name)
        if "unit" not in record:
            raise ValueError("an extra line needs a 'unit' entry")
        with open(self.path / "extra" / f"{name}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")

    def save_unit_arrays(self, name: str, unit: int, arrays: dict[str, np.ndarray]) -> None:
        """Save one unit's named arrays to extra/<name>/unit_<unit>.npz (task 7.6, ADR-057).

        Written under a temporary name and renamed, so a kill never leaves half a file; ``cut_back``
        removes the files of later units, like later metrics lines.
        """
        _check_name("extra name", name)
        if not arrays:
            raise ValueError("unit arrays need at least one array")
        folder = self.path / "extra" / name
        folder.mkdir(exist_ok=True)
        tmp = folder / f"unit_{unit}.tmp.npz"
        np.savez(tmp, **arrays)
        _replace(tmp, self._unit_array_path(name, unit))

    # --- reading ---

    def read_config(self) -> dict[str, Any]:
        with open(self.path / "config.yaml", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def read_meta(self) -> dict[str, Any]:
        return _read_json(self.path / "meta.json")

    def read_metrics(self) -> list[dict[str, Any]]:
        lines = (self.path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def start_network_file(self) -> Path | None:
        """The run's copy of the network it started from (pretrained.npz), or None: a run that
        starts from random weights, or one made before limitation L11.6."""
        path = self.path / START_NETWORK
        return path if path.is_file() else None

    def checkpoint_units(self) -> list[int]:
        index = _read_json(self.path / "checkpoints/index.json")
        return list(index["units"])

    def load_checkpoint(self, unit: int) -> AnyNetwork:
        """The network of checkpoint ``unit``: a layered ``Network``, or a ``DagNetwork`` for a
        NEAT run (``KeyError`` when there is no such checkpoint)."""
        if unit not in self.checkpoint_units():
            raise KeyError(f"no checkpoint for unit {unit}")
        return load_any_network(self.path / "checkpoints" / f"unit_{unit}.npz")

    def exam_units(self) -> list[int]:
        """Units that have an exam card, in order."""
        folder = self.path / "exams"
        if not folder.is_dir():
            return []
        return sorted(int(p.stem.removeprefix("unit_")) for p in folder.glob("unit_*.json"))

    def load_exam(self, unit: int) -> ExamResult:
        return ExamResult.load(self.path / "exams" / f"unit_{unit}.json")

    def noisy_exam_units(self) -> list[int]:
        """Units that have a noisy card (an RL run's exam driven with its noise), in order."""
        folder = self.path / NOISY_EXAMS
        if not folder.is_dir():
            return []
        return sorted(int(p.stem.removeprefix("unit_")) for p in folder.glob("unit_*.json"))

    def load_noisy_exam(self, unit: int) -> ExamResult:
        return ExamResult.load(self.path / NOISY_EXAMS / f"unit_{unit}.json")

    def save_selection(self, kind: str, unit: int, record: dict[str, Any]) -> None:
        """Save a checkpoint's selection drives as <kind>/unit_<unit>.json, atomically (``kind``
        one of ``SELECTION_KINDS``: ``validation`` or ``training_roads``, limitation L5.2)."""
        self._check_kind(kind)
        (self.path / kind).mkdir(exist_ok=True)
        self._write_json(f"{kind}/unit_{unit}.json", record)

    def selection_units(self, kind: str) -> list[int]:
        """Units with a saved <kind>/unit_<n>.json, in order ([] if none)."""
        self._check_kind(kind)
        folder = self.path / kind
        if not folder.is_dir():
            return []
        names = (p.name for p in folder.glob("unit_*.json"))
        stems = (n.removesuffix(".json").removeprefix("unit_") for n in names)
        return sorted(int(s) for s in stems if s.isdigit())

    def load_selection(self, kind: str, unit: int) -> dict[str, Any] | None:
        """The record of <kind>/unit_<unit>.json, or None when that unit has none."""
        self._check_kind(kind)
        path = self.path / kind / f"unit_{unit}.json"
        return _read_json(path) if path.is_file() else None

    @staticmethod
    def _check_kind(kind: str) -> None:
        if kind not in SELECTION_KINDS:
            valid = ", ".join(SELECTION_KINDS)
            raise ValueError(f"unknown selection kind {kind!r}; valid: {valid}")

    def load_extra(self, name: str) -> dict[str, np.ndarray]:
        with np.load(self.path / "extra" / f"{name}.npz") as data:
            return {key: data[key] for key in data.files}

    def extra_line_names(self) -> list[str]:
        """Names of the per-unit line files in extra/ (``<name>.jsonl``), sorted."""
        folder = self.path / "extra"
        if not folder.is_dir():
            return []
        found = (p.name.removesuffix(".jsonl") for p in folder.glob("*.jsonl"))
        return sorted(n for n in found if not n.endswith(".tmp"))

    def read_extra_lines(self, name: str) -> list[dict[str, Any]]:
        """The lines of extra/<name>.jsonl, in order ([] if there is no such file)."""
        path = self.path / "extra" / f"{name}.jsonl"
        if not path.is_file():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def extra_lines_backward(
        self, name: str, block: int = 65536
    ) -> Generator[dict[str, Any], None, None]:
        """The lines of extra/<name>.jsonl from last to first (nothing if there is no such file),
        read in blocks of ``block`` bytes from the end and parsed one at a time (limitation L7.8,
        ADR-128): the memory it needs is one block and one line, however long the file.

        The lines of a line file are in increasing unit order (``cut_back`` removes later lines
        before a resumed run appends), so this gives the units newest first. Use it in a ``with
        contextlib.closing(...)`` or read it to the end, so that the file is closed."""
        _check_name("extra name", name)
        if block < 1:
            raise ValueError("the block size must be at least 1 byte")
        path = self.path / "extra" / f"{name}.jsonl"
        if not path.is_file():
            return
        with open(path, "rb") as f:
            position = f.seek(0, os.SEEK_END)
            rest = b""  # the start of a line whose beginning lies in an earlier block
            while position > 0:
                size = min(block, position)
                position -= size
                f.seek(position)
                parts = (f.read(size) + rest).split(b"\n")
                rest = parts[0]
                for part in reversed(parts[1:]):
                    if part.strip():
                        yield json.loads(part.decode("utf-8"))
            if rest.strip():
                yield json.loads(rest.decode("utf-8"))

    def read_extra_line(self, name: str, unit: int) -> dict[str, Any] | None:
        """Unit ``unit``'s line of extra/<name>.jsonl (the last one, if a unit had two), or None;
        read from the end, so only the lines of later units are passed over (L7.8)."""
        with closing(self.extra_lines_backward(name)) as lines:
            for line in lines:
                u = line.get("unit")
                if u == unit:
                    return line
                if isinstance(u, int) and u < unit:
                    return None
        return None

    def has_extra_lines(self, name: str) -> bool:
        """Whether extra/<name>.jsonl exists and holds at least one line (reads only its end)."""
        with closing(self.extra_lines_backward(name)) as lines:
            return next(lines, None) is not None

    def unit_array_names(self) -> list[str]:
        """Names of the per-unit array folders in extra/ (``extra/<name>/``), sorted."""
        folder = self.path / "extra"
        if not folder.is_dir():
            return []
        return sorted(p.name for p in folder.iterdir() if p.is_dir())

    def unit_array_units(self, name: str) -> list[int]:
        """Units with a saved extra/<name>/unit_<n>.npz, in order ([] if none)."""
        _check_name("extra name", name)
        folder = self.path / "extra" / name
        if not folder.is_dir():
            return []
        names = (p.name for p in folder.glob("unit_*.npz"))
        stems = (n.removesuffix(".npz").removeprefix("unit_") for n in names)
        return sorted(int(s) for s in stems if s.isdigit())

    def load_unit_arrays(self, name: str, unit: int) -> dict[str, np.ndarray]:
        """The arrays of extra/<name>/unit_<unit>.npz; ``KeyError`` if that unit has none."""
        _check_name("extra name", name)
        path = self._unit_array_path(name, unit)
        if not path.is_file():
            raise KeyError(f"no {name} arrays for unit {unit}")
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def load_unit_array(self, name: str, unit: int, key: str) -> np.ndarray | None:
        """One array ``key`` of extra/<name>/unit_<unit>.npz, None if that unit has no file
        (limitation L7.8: the ancestry walk needs a generation's genomes, not its results)."""
        _check_name("extra name", name)
        path = self._unit_array_path(name, unit)
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            return data[key]

    def _unit_array_path(self, name: str, unit: int) -> Path:
        return self.path / "extra" / name / f"unit_{unit}.npz"

    def _write_json(self, relative: str, obj: dict[str, Any]) -> None:
        """Replace a JSON file atomically: a reader sees the old text or the new, never a half.

        A running run rewrites ``meta.json`` while the server (and the tests) read it from
        another process; written in place, a reader could open it between the truncation and
        the write and find it empty. So the text goes to ``<name>.tmp`` first and is renamed over
        the real file in one step (``.tmp`` is appended, so no ``unit_*.json`` glob matches it).
        """
        text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
        target = self.path / relative
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        _replace(tmp, target)
