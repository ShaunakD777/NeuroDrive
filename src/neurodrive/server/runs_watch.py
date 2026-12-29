"""Launching training runs and following them while they train (task 5.8, ADR-041, api v1.13).

Training never happens inside the server. :class:`Launcher` starts each run as a separate
process running the same ``nd train`` command a terminal would, and that process only writes its
run folder. :class:`RunsWatcher` looks at the run folders every half second and turns what is new
into ``/ws/runs`` messages; :class:`RunsHub` hands them to the connected browsers. Because the
watcher reads only the run folder contract (docs/ARCHITECTURE.md §6.13), a run started with
``nd train`` in a terminal shows up too, and every later learning method is followed for free.

**Following a growing file ("tailing").** For each running run the watcher keeps the offset o,
the number of bytes of ``metrics.jsonl`` it has already read. A poll reads the bytes from o to
the file's current size n and keeps only the complete lines (those ending in a newline); o moves
forward by exactly their length. A line still being written is left for the next poll, so it is
never read in half. Example: two 40-byte lines read (o = 80); the trainer has written 25 bytes of
a third (n = 105): no newline after byte 80, nothing is sent, o stays 80; next poll n = 120: one
complete line, sent, o = 120.

**Stopping** (ADR-041): ``POST /api/runs/{id}/stop`` writes the empty file ``stop_requested``
into the run folder; the runner ends the run after its current unit (stop reason "stopped"). A
sweep ends with the run that was stopped.

**After a restart** (limitation L5.8, ADR-118). Each launch is also a line of
``.launches/launches.jsonl``, which a new server reads, so the runs it lists, and the processes it
counts, are still there. Whether a run marked "running" really is running comes from the process
its ``meta.json`` names (``experiment/process.py``): a run killed from outside is recognised
wherever it was started.

**Giving way to the live drive** (limitation LV.4, ADR-154). The live frames are sent by the same
event loop that looks at the folders. Looking at 2,038 folders took about 90 ms in one go, twice a
second, and a frame is due every 33 ms: about 4 of 30 frames a second were lost while the
Experiment view was open. So a look is cut into pieces of one folder each
(:meth:`RunsWatcher.pieces`), and after every millisecond of them :class:`RunsHub` lets the loop do
whatever else is due.

**The datasets folder** (limitation L6.9). The training process is a program of its own and knows
only what its command says, so the launcher adds ``--datasets-dir`` with the folder this server
shows: an imitation or DAgger run learns from the datasets the page lists, and DAgger saves the
frames it collected among them.
"""

import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from neurodrive import __version__
from neurodrive.experiment.config import (
    ActorCriticRunConfig,
    ConfigError,
    DaggerRunConfig,
    ESRunConfig,
    GARunConfig,
    NeatRunConfig,
    PPORunConfig,
    RandomSearchRunConfig,
    ReinforceRunConfig,
    ToyRunConfig,
    load_config,
)
from neurodrive.experiment.process import is_alive, process_record
from neurodrive.experiment.runner import parse_seeds
from neurodrive.experiment.store import STOP_FILE, RunStore
from neurodrive.server.runs import RUN_ID
from neurodrive.server.schemas import (
    CheckpointMessage,
    ConfigInfo,
    ErrorMessage,
    ExamDoneMessage,
    ExamHeadline,
    HelloMessage,
    LaunchRequest,
    RunMetricsMessage,
    RunStatusMessage,
    WatchRun,
    WireModel,
)

POLL_SECONDS = 0.5  # how often the watcher looks at the run folders
PIECE_SECONDS = 0.001  # a look at the folders lets the live frames through this often (LV.4)
MAX_ACTIVE_RUNS = 4  # training processes this server runs at once (one CPU core each)
LAUNCH_TIMEOUT_S = 60.0  # how long a new process may take to create its run folder
LAUNCH_DIR = ".launches"  # <runs dir>/.launches/<time>.log: what each launched process printed
LAUNCH_LOG = "launches.jsonl"  # <runs dir>/.launches/launches.jsonl: one line per launch
REMEMBERED_LAUNCHES = 20  # how many launches of earlier servers the Training tab still lists
_RUN_FOLDER_LINE = re.compile(r"^run folder: (.+?)\s*$", re.MULTILINE)

# ── launching ──────────────────────────────────────────────────────────────────────────────────


class LaunchError(Exception):
    """A launch or stop that cannot be done; ``status`` is the HTTP status code to answer with
    (404 unknown run, 409 not possible now, 422 bad request, 500 the process did not start) and
    ``detail`` what to tell the browser."""

    def __init__(self, status: int, detail: str | list[str]) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


def _own_process_group() -> dict[str, Any]:
    """Popen settings that keep a training process out of the server's console group, so that
    stopping the server (Ctrl+C) or closing its window does not stop the training."""
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        return {"creationflags": flags}
    return {"start_new_session": True}


@dataclass
class _Launch:
    """One ``nd train`` or ``nd sweep`` process: started by this server (``process``) or read from
    the launch log (``process`` None, ``record`` its pid and start)."""

    process: subprocess.Popen | None
    record: dict[str, Any]
    run_id: str | None = None  # for a sweep, its first run
    sweep: str | None = None

    def running(self) -> bool:
        if self.process is not None:
            return self.process.poll() is None
        return is_alive(self.record) is True

    def exit_code(self) -> int | None:
        return None if self.process is None else self.process.poll()


def _read_launch_log(path: Path) -> list[_Launch]:
    """The launches earlier servers noted, oldest first; unreadable lines are left out."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    found = []
    for line in lines:
        try:
            entry = json.loads(line)
            found.append(_Launch(None, entry["process"], entry["run_id"], entry["sweep"]))
        except (ValueError, KeyError, TypeError):
            continue
    return found


def _path_from(folder: Path, start: Path) -> str:
    """``folder`` as a path relative to ``start``, with forward slashes: ``data/demos`` seen from
    the repository. The full path if there is no relative one (another drive on Windows)."""
    try:
        return Path(os.path.relpath(folder, start)).as_posix()
    except ValueError:
        return folder.as_posix()


class Launcher:
    """Starts ``nd train`` and ``nd sweep`` processes for configs in ``configs_dir``, writing into
    ``runs_dir``, and remembers the launches of earlier servers on the same folder. The processes
    look for demonstrations in ``datasets_dir`` (None: the default of ``nd train``).

    Thread-safe: launches arrive from the server's worker threads while the watcher asks for
    exit codes from the event loop.
    """

    def __init__(
        self,
        runs_dir: Path,
        configs_dir: Path,
        max_active: int = MAX_ACTIVE_RUNS,
        launch_timeout_s: float = LAUNCH_TIMEOUT_S,
        datasets_dir: Path | None = None,
    ) -> None:
        # Absolute, because the training process runs in another working folder.
        self.runs_dir, self.configs_dir = Path(runs_dir).resolve(), Path(configs_dir).resolve()
        # What the process is told: the way from its working folder, the runs folder's parent.
        self.datasets_arg = (
            None
            if datasets_dir is None
            else _path_from(Path(datasets_dir).resolve(), self.runs_dir.parent)
        )
        self.max_active, self.launch_timeout_s = max_active, launch_timeout_s
        self._lock = threading.Lock()
        self._launches: list[_Launch] = []
        self._earlier = _read_launch_log(self.runs_dir / LAUNCH_DIR / LAUNCH_LOG)

    def configs(self) -> list[ConfigInfo]:
        """The training configs: every ``*.yaml`` directly in ``configs_dir`` that ``nd train``
        accepts (files in sub-folders, such as ``configs/baselines/``, are not training configs)."""
        found = []
        for path in sorted(self.configs_dir.glob("*.yaml")):
            try:
                config = load_config(path)
            except ConfigError:
                continue
            toy = isinstance(config, ToyRunConfig)
            # GA api v1.21, ES v1.29, NEAT v1.30, RL v1.32 (units: policy updates)
            searches = (
                RandomSearchRunConfig
                | GARunConfig
                | ESRunConfig
                | NeatRunConfig
                | ReinforceRunConfig
                | ActorCriticRunConfig
                | PPORunConfig
            )
            by_units = isinstance(config, searches | DaggerRunConfig)
            if isinstance(config, DaggerRunConfig):  # its units are rounds (api v1.19, ADR-049)
                length = config.dagger.rounds
            elif isinstance(config, searches):
                length = config.budget.units
            else:
                length = config.training.epochs
            found.append(
                ConfigInfo(
                    name=path.name,
                    method=config.method,
                    task=config.task if toy else None,
                    seed=config.seed,
                    tag=config.tag,
                    length_field="units" if by_units else "epochs",
                    length=length,
                )
            )
        return found

    def launch(self, request: LaunchRequest) -> str:
        """Start training ``request.config`` with its overrides; returns the new run's id.

        Steps: (1) the config must be one :meth:`configs` lists, and it must validate with the
        overrides exactly as ``nd train`` would (422 otherwise, nothing started); (2) at most
        ``max_active`` processes at once (409); (3) start ``python -m neurodrive train ...`` in its
        own process group, its output going to ``<runs dir>/.launches/<time>.log``; (4) wait for
        the line ``run folder: <path>``, which ``nd train`` prints as soon as the folder exists
        (500 if the process ends first or takes longer than ``launch_timeout_s``); (5) note the
        launch in ``launches.jsonl`` for the next server. With ``request.seeds`` the command is
        ``nd sweep``: one process, hence one of the ``max_active``, for all the seeds, and the id
        returned is its first run's (limitation L5.8, ADR-118).
        """
        names = [c.name for c in self.configs()]
        if request.config not in names:
            raise LaunchError(
                422, [f"config: unknown config {request.config!r}; choose from {', '.join(names)}"]
            )
        path = self.configs_dir / request.config
        if request.seeds is not None:
            if request.seed is not None:
                raise LaunchError(422, ["seeds: give one seed or a range of seeds, not both"])
            try:
                parse_seeds(request.seeds)
            except ValueError as exc:
                raise LaunchError(422, [f"seeds: {exc}"]) from None
        overrides = {
            "seed": request.seed,
            "tag": request.tag,
            "epochs": request.epochs,
            "units": request.units,
        }
        try:
            load_config(path, **overrides)
        except ConfigError as exc:
            raise LaunchError(422, exc.problems) from None
        command = "train" if request.seeds is None else "sweep"
        argv = [sys.executable, "-m", "neurodrive", command, "--config", str(path)]
        if request.seeds is not None:
            argv += ["--seeds", request.seeds]
        for name, value in overrides.items():
            if value is not None:
                argv += [f"--{name}", str(value)]
        # Run in the runs folder's parent and name the folder alone, so the process prints
        # "run folder: runs/<id>" and no absolute path (with a user name) reaches the log. The
        # datasets folder is named from there too.
        argv += ["--runs-dir", self.runs_dir.name]
        if self.datasets_arg is not None:
            argv += ["--datasets-dir", self.datasets_arg]
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
        with self._lock:
            if self._active() >= self.max_active:
                raise LaunchError(
                    409,
                    f"{self.max_active} launched runs are already training; "
                    "wait for one to finish or stop one",
                )
            log = self._new_log()
            with open(log, "wb") as out:
                process = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    cwd=self.runs_dir.parent,
                    env=env,
                    **_own_process_group(),
                )
            launch = _Launch(process, process_record(process.pid))
            self._launches.append(launch)
        run_id = self._wait_for_run_id(process, log)
        sweep = None
        if request.seeds is not None:
            sweep = RunStore.open(self.runs_dir / run_id).read_meta()["sweep"]
        with self._lock:
            launch.run_id, launch.sweep = run_id, sweep
            self._note(launch, request, log)
        return run_id

    def stop(self, store: RunStore) -> None:
        """Ask the run of ``store`` to stop after its current unit (the stop file, ADR-041).

        Works for any running run, also one started from a terminal. 409 if the run has already
        ended, or if its process is gone (it was killed: the request would never be read;
        ``nd resume`` continues such a run).
        """
        meta = store.read_meta()
        if meta["status"] != "running":
            raise LaunchError(409, f"the run is already {meta['status']}")
        if is_alive(meta.get("process")) is False:
            code = self.exit_codes().get(store.path.name)
            note = "" if code is None else f" (exit code {code})"
            raise LaunchError(
                409,
                f"its training process has ended{note} without finishing the run; "
                "nd resume can continue it",
            )
        store.request_stop()

    def exit_codes(self) -> dict[str, int | None]:
        """The launched runs, and launched sweeps by their sweep id: the exit code of each one's
        process (None while it still runs, and for launches of an earlier server)."""
        with self._lock:
            launches = [*self._earlier[-REMEMBERED_LAUNCHES:], *self._launches]
            codes = {x.run_id: x.exit_code() for x in launches if x.run_id is not None}
            return codes | {x.sweep: x.exit_code() for x in launches if x.sweep is not None}

    def _active(self) -> int:
        return sum(launch.running() for launch in [*self._earlier, *self._launches])

    def _note(self, launch: _Launch, request: LaunchRequest, log: Path) -> None:
        """Add the launch to the log; a log that cannot be written only costs the memory."""
        entry = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "run_id": launch.run_id,
            "sweep": launch.sweep,
            "config": request.config,
            "seeds": request.seeds,
            "process": launch.record,
            "log": log.name,
        }
        try:
            with open(log.with_name(LAUNCH_LOG), "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError as exc:
            warnings.warn(f"launch not noted: {exc!r}", RuntimeWarning, stacklevel=2)

    def _new_log(self) -> Path:
        folder = self.runs_dir / LAUNCH_DIR
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        return folder / f"{stamp}.log"

    def _wait_for_run_id(self, process: subprocess.Popen, log: Path) -> str:
        deadline = time.monotonic() + self.launch_timeout_s
        while True:
            text = log.read_text(encoding="utf-8", errors="replace")
            match = _RUN_FOLDER_LINE.search(text)
            if match:
                return Path(match.group(1)).name
            if process.poll() is not None:
                tail = "\n".join(text.strip().splitlines()[-15:])
                raise LaunchError(500, f"the training process ended before starting:\n{tail}")
            if time.monotonic() > deadline:
                process.kill()
                raise LaunchError(
                    500, f"the training process did not start within {self.launch_timeout_s:.0f} s"
                )
            time.sleep(0.05)


# ── watching ───────────────────────────────────────────────────────────────────────────────────


def _file_key(path: Path) -> tuple[int, int] | None:
    """Modification time and size: a cheap sign that a file changed (None if it is missing)."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def _read_json(path: Path) -> Any | None:
    """The file's JSON, or None while it is missing or half-written (read it again later)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _headline(part: dict[str, Any]) -> ExamHeadline:
    return ExamHeadline(
        completion_rate=part["completion_rate"],
        crash_rate=part["crash_rate"],
        progress_frac_median=part["progress_frac_median"],
    )


@dataclass
class _Tracked:
    """What the watcher has read of one running run: everything it has sent about it so far."""

    path: Path
    resumes: int  # len(meta["resumed_at"]) when tracking started; a change means a resume
    offset: int = 0  # bytes of metrics.jsonl read (only complete lines)
    records: list[dict[str, Any]] = field(default_factory=list)
    index_key: tuple[int, int] | None = None
    checkpoints: list[int] = field(default_factory=list)
    exams: dict[int, ExamDoneMessage] = field(default_factory=dict)

    def read_new(self, run_id: str, replace: bool = False) -> list[WireModel]:
        """Read what is new in the folder; the messages for it (metrics, checkpoint, exams).

        ``replace`` (or a metrics file shorter than what was read: a resume cut it back) starts
        again from nothing, and the metrics message then carries every line with ``replace``.
        Checkpoints and exam cards are listed *before* the metrics are read: the runner writes a
        unit's metrics line before its checkpoint and card, so every card seen here has its line
        among the records read just after. The messages go out metrics first.
        """
        if replace or self._was_cut():
            self._forget()
            replace = True
        checkpoint = self._read_checkpoints(run_id)
        exams = self._read_exams(run_id)
        new = self._tail()
        out: list[WireModel] = []
        if replace:
            out.append(RunMetricsMessage(run_id=run_id, replace=True, records=list(self.records)))
        elif new:
            out.append(RunMetricsMessage(run_id=run_id, replace=False, records=new))
        if checkpoint is not None:
            out.append(checkpoint)
        return out + exams

    def history(self, run_id: str) -> list[WireModel]:
        """Everything read so far, as the messages a newly watching browser needs."""
        out: list[WireModel] = [
            RunMetricsMessage(run_id=run_id, replace=True, records=list(self.records)),
            CheckpointMessage(run_id=run_id, units=list(self.checkpoints)),
        ]
        return out + [self.exams[u] for u in sorted(self.exams)]

    def _was_cut(self) -> bool:
        """The metrics file is shorter than what was read: a resume cut it back (ADR-037)."""
        key = _file_key(self.path / "metrics.jsonl")
        return key is not None and key[1] < self.offset

    def _forget(self) -> None:
        self.offset, self.records, self.index_key = 0, [], None
        self.checkpoints, self.exams = [], {}

    def _tail(self) -> list[dict[str, Any]]:
        """The new complete lines of metrics.jsonl (from the offset to the last newline)."""
        path = self.path / "metrics.jsonl"
        key = _file_key(path)
        if key is None or key[1] <= self.offset:
            return []
        with open(path, "rb") as f:
            f.seek(self.offset)
            data = f.read(key[1] - self.offset)
        end = data.rfind(b"\n") + 1  # everything after the last newline is still being written
        new = [json.loads(line) for line in data[:end].splitlines() if line.strip()]
        self.offset += end
        self.records.extend(new)
        return new

    def _read_checkpoints(self, run_id: str) -> CheckpointMessage | None:
        path = self.path / "checkpoints" / "index.json"
        key = _file_key(path)
        if key is None or key == self.index_key:
            return None
        index = _read_json(path)
        if index is None:
            return None
        self.index_key = key
        units = [int(u) for u in index["units"]]
        if units == self.checkpoints:
            return None
        self.checkpoints = units
        return CheckpointMessage(run_id=run_id, units=units)

    def _read_exams(self, run_id: str) -> list[ExamDoneMessage]:
        folder = self.path / "exams"
        if not folder.is_dir():
            return []
        out = []
        for card_path in sorted(folder.glob("unit_*.json")):
            unit = int(card_path.stem.removeprefix("unit_"))
            if unit in self.exams:
                continue
            card = _read_json(card_path)
            if card is None:
                continue
            message = ExamDoneMessage(
                run_id=run_id,
                unit=unit,
                training=_headline(card["training"]),
                heldout=_headline(card["heldout"]),
            )
            self.exams[unit] = message
            out.append(message)
        return sorted(out, key=lambda m: m.unit)


class RunsWatcher:
    """Turns changes in the run folders under ``runs_dir`` into ``/ws/runs`` messages.

    :meth:`poll` is plain synchronous code (no timers), so tests call it directly. The first poll
    only takes stock: it starts tracking the runs that are running and sends nothing.
    """

    def __init__(self, runs_dir: Path, launcher: Launcher | None = None) -> None:
        self.runs_dir = Path(runs_dir)
        self.launcher = launcher
        self._meta: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        self._tracked: dict[str, _Tracked] = {}
        self._status: dict[str, RunStatusMessage] = {}  # the last status sent per run
        self._primed = False

    def poll(self) -> list[WireModel]:
        """Look at every run folder once; the messages for whatever changed since the last poll."""
        return [event for piece in self.pieces() for event in piece]

    def pieces(self) -> Iterator[list[WireModel]]:
        """One poll, a folder at a time: yields each folder's messages (often none).

        Between two pieces the caller may do other things, also call :meth:`history` or
        :meth:`statuses`, if it has sent every piece it was given: a folder's messages and what the
        watcher remembers of it always change together, within one piece (limitation LV.4).

        Steps per folder: (1) re-read ``meta.json`` only if its time or size changed; (2) a run
        whose status is running is tracked (again from scratch after a resume); (3) a tracked run's
        new metrics lines, checkpoints and exam cards become messages; (4) its status message is
        recomputed and sent if it differs from the last one; (5) a run that has ended is read one
        last time and no longer tracked.
        """
        exit_codes = self.launcher.exit_codes() if self.launcher else {}
        known = set(self._meta)  # not at the end: `history` may meet a newer run between two pieces
        present = set()
        for run_id in self._names():
            path = self.runs_dir / run_id
            key = _file_key(path / "meta.json")
            if key is None:  # not a run folder
                continue
            present.add(run_id)
            changed, meta = self._read_meta(path, key)
            if meta is None:
                continue
            events: list[WireModel] = []
            tracked = self._tracked.get(run_id)
            resumes = len(meta.get("resumed_at") or [])
            start = meta["status"] == "running" and (tracked is None or resumes != tracked.resumes)
            if start:  # a new run, a resumed one, or one seen at the first poll
                tracked = self._tracked[run_id] = _Tracked(path, resumes)
            if tracked is not None:
                # Tracking that starts sends the whole history (replace): a browser may hold an
                # older one, e.g. of a failed run that has just been resumed.
                events += tracked.read_new(run_id, replace=start)
                if meta["status"] != "running":
                    del self._tracked[run_id]
            launched = run_id in exit_codes or meta.get("sweep") in exit_codes
            if tracked is not None or launched or (changed and self._primed):
                status = self._status_message(path, meta, tracked, changed, exit_codes)
                if status != self._status.get(run_id):
                    self._status[run_id] = status
                    events.append(status)
            yield events if self._primed else []
        for gone in known - present:  # a folder deleted by hand
            for table in (self._meta, self._tracked, self._status):
                table.pop(gone, None)
        self._primed = True

    def statuses(self) -> list[RunStatusMessage]:
        """What a newly connected browser is told first: every running run and every run this
        server, or lately one before it, launched, by run id."""
        return [s for _, s in sorted(self._status.items()) if s.status == "running" or s.launched]

    def history(self, run_id: str) -> list[WireModel]:
        """Everything about ``run_id`` so far, for a browser that starts watching it.

        A tracked run answers from what was already read, so the next poll's messages continue
        exactly where this history ends. A running run that is not tracked yet starts being
        tracked here, with nothing read: its lines then all arrive with the next poll. A finished
        run is read from its folder (nothing will follow). ``KeyError`` for an unknown run.
        """
        path = self.runs_dir / run_id
        if not RUN_ID.fullmatch(run_id) or not (path / "meta.json").is_file():
            raise KeyError(run_id)
        tracked = self._tracked.get(run_id)
        if tracked is None:
            _, meta = self._read_meta(path, _file_key(path / "meta.json"))
            if meta is None:
                raise KeyError(run_id)
            resumes = len(meta.get("resumed_at") or [])
            if meta["status"] == "running":
                tracked = self._tracked[run_id] = _Tracked(path, resumes)
            else:
                finished = _Tracked(path, resumes)
                finished.read_new(run_id)
                return finished.history(run_id)
        return tracked.history(run_id)

    def _names(self) -> list[str]:
        """The names in the runs folder that can be a run's, sorted. One quick listing: whether
        each holds a ``meta.json`` is asked folder by folder."""
        if not self.runs_dir.is_dir():
            return []
        return sorted(name for name in os.listdir(self.runs_dir) if RUN_ID.fullmatch(name))

    def _read_meta(
        self, path: Path, key: tuple[int, int] | None
    ) -> tuple[bool, dict[str, Any] | None]:
        """(changed, meta): meta.json, whose :func:`_file_key` is ``key``, is read again only when
        its time or size changed."""
        seen = self._meta.get(path.name)
        if key is None or (seen is not None and seen[0] == key):
            return False, seen[1] if seen else None
        meta = _read_json(path / "meta.json")
        if meta is None:  # half-written: keep the old one and look again next time
            return False, seen[1] if seen else None
        self._meta[path.name] = (key, meta)
        return True, meta

    def _status_message(
        self,
        path: Path,
        meta: dict[str, Any],
        tracked: _Tracked | None,
        changed: bool,
        exit_codes: dict[str, int | None],
    ) -> RunStatusMessage:
        run_id = path.name
        previous = self._status.get(run_id)
        if tracked is not None:
            units_done = len(tracked.records)
        elif previous is not None and not changed:
            units_done = previous.units_done
        else:  # a run seen for the first time already finished: count its lines once
            data = (path / "metrics.jsonl").read_bytes()
            units_done = sum(1 for line in data.splitlines() if line.strip())
        sweep = meta.get("sweep")
        # A run of a launched sweep belongs to the sweep's process.
        launch = next((key for key in (run_id, sweep) if key in exit_codes), None)
        return RunStatusMessage(
            run_id=run_id,
            method=meta["method"],
            tag=meta["tag"],
            status=meta["status"],
            stop_reason=meta.get("stop_reason"),
            units_done=units_done,
            budget_units=(meta.get("budget") or {}).get("units"),
            stop_requested=meta["status"] == "running" and (path / STOP_FILE).is_file(),
            launched=launch is not None,
            exit_code=None if launch is None else exit_codes[launch],
            alive=is_alive(meta.get("process")) if meta["status"] == "running" else None,
            sweep=sweep,
        )


# ── the /ws/runs connections ───────────────────────────────────────────────────────────────────


@dataclass
class RunsClient:
    """One ``/ws/runs`` connection: the run it watches and its outgoing messages, in order."""

    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    watching: str | None = None

    def put(self, message: WireModel) -> None:
        self.queue.put_nowait(message)


class RunsHub:
    """The connected browsers and the poll loop that feeds them.

    Every message is put into a connection's queue synchronously, on the event loop, and one
    writer per connection sends the queue in order. So a history put in by ``watch`` can never
    be overtaken by a later poll's messages. The loop runs only while someone is connected, and
    gives way to the live drives' frames between pieces of a look (limitation LV.4, ADR-154).
    """

    def __init__(self, watcher: RunsWatcher, poll_seconds: float = POLL_SECONDS) -> None:
        self.watcher, self.poll_seconds = watcher, poll_seconds
        self._clients: list[RunsClient] = []
        self._task: asyncio.Task | None = None

    def connect(self) -> RunsClient:
        """A new connection: catch up with the folders, then hello and the current statuses."""
        polling = self._task is not None and not self._task.done()
        if not polling:
            self._dispatch(self.watcher.poll())  # changes while nobody was connected
        client = RunsClient()
        client.put(HelloMessage(version=__version__))
        for status in self.watcher.statuses():
            client.put(status)
        self._clients.append(client)
        if not polling:
            self._task = asyncio.get_running_loop().create_task(self._run())
        return client

    def disconnect(self, client: RunsClient) -> None:
        self._clients.remove(client)
        if not self._clients and self._task is not None:
            self._task.cancel()
            self._task = None

    def handle_text(self, client: RunsClient, text: str) -> None:
        """A message from the browser; the only command is ``watch {run_id}``."""
        try:
            data = json.loads(text)
            if not isinstance(data, dict) or data.get("type") != "watch":
                raise ValueError("unknown command; the only one is watch {run_id}")
            command = WatchRun.model_validate(data)
        except (ValueError, ValidationError) as exc:
            client.put(ErrorMessage(message=str(exc)))
            return
        client.watching = command.run_id
        if command.run_id is None:
            return
        try:
            history = self.watcher.history(command.run_id)
        except KeyError:
            client.watching = None
            client.put(ErrorMessage(message=f"unknown run {command.run_id!r}"))
            return
        for message in history:
            client.put(message)

    def _dispatch(self, events: list[WireModel]) -> None:
        for event in events:
            for client in self._clients:
                if isinstance(event, RunStatusMessage) or event.run_id == client.watching:
                    client.put(event)

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.poll_seconds)
            try:
                await self._look()
            except Exception as exc:  # a strange folder must not end the streaming for everyone
                warnings.warn(f"run watcher: {exc!r}", RuntimeWarning, stacklevel=1)

    async def _look(self) -> None:
        """One poll in pieces. After ``PIECE_SECONDS`` of them the loop gets a turn, in which a live
        frame that is due goes out. Every piece is handed out before that, so a ``watch`` answered
        in between gets a history that the following pieces continue exactly."""
        began = time.perf_counter()
        for events in self.watcher.pieces():
            self._dispatch(events)
            if time.perf_counter() - began >= PIECE_SECONDS:
                await asyncio.sleep(0)
                began = time.perf_counter()
