"""What may be cleared away from ``runs/`` and ``data/demos/`` (limitation L5.9, ADR-119).

:func:`plan` only looks and lists; :func:`delete` removes what a plan lists (``nd clean --yes``).

What may go:

1. runs and datasets the browser tests left: tag ``e2e...``. The newest of each kind (same method
   and tag) stays, because the tests use it again instead of training it anew. The runs that every
   suite run makes afresh (``FRESH_TAGS``) all go;
2. runs that ended in an error, or were killed, before their first checkpoint: they hold nothing;
3. logs of launched processes older than 7 days (``.launches/*.log``; the list of launches stays);
4. ``.repro/``, the retrained runs of task 12.6, which ``scripts/reproduce.py`` can make again.

What never goes, whatever its tag: a run with a ``study``; a run that may still be training; a run
or dataset that another run, or a dataset, which stays names in its ``meta.json`` or ``config.yaml``
(a pretrained network, a teacher, a pinned dataset, a source of a merged one). Naming is
followed to the end: if C stays and names B, B stays, and if B names A, A stays too. Study caches
(``.s11_drives/`` and similar) are only ever listed.
"""

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from neurodrive.experiment.db import forget_runs
from neurodrive.experiment.process import is_alive

TEST_TAG = "e2e"
FRESH_TAGS = ("e2elaunch", "e2estop", "e2esweep")  # web/e2e/training.spec.ts makes them anew
LOG_DAYS = 7
_ID = re.compile(r"\d{8}-\d{6}-[A-Za-z0-9_-]+")  # run ids and dataset ids look alike
_TRASH = ".deleting-"  # an item is renamed to this first, so no half-deleted folder looks whole


@dataclass(frozen=True)
class Item:
    """Something on disk: what kind it is, where, how many bytes, and why it is listed."""

    kind: str  # "test run", "empty run", "test dataset", "log", "retrained runs", "cache"
    path: Path
    size: int
    why: str


@dataclass
class Plan:
    """What :func:`delete` would remove, what was spared and why, and the study caches."""

    delete: list[Item] = field(default_factory=list)
    spared: list[Item] = field(default_factory=list)
    caches: list[Item] = field(default_factory=list)


def size_of(path: Path) -> int:
    """Bytes in a file, or in all files of a folder."""
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


@dataclass
class _Folder:
    path: Path
    meta: dict
    names: set[str]  # the run and dataset ids its meta.json and config.yaml mention
    is_run: bool


def _folders(parent: Path, is_run: bool) -> list[_Folder]:
    found = []
    if not parent.is_dir():
        return found
    for path in sorted(parent.iterdir()):
        if not _ID.fullmatch(path.name) or path.is_symlink() or not path.is_dir():
            continue
        texts = []
        for name in ("meta.json", "config.yaml"):
            try:
                texts.append((path / name).read_text(encoding="utf-8"))
            except OSError:
                continue
        try:
            meta = json.loads(texts[0])
        except (IndexError, ValueError):
            meta = {}  # unreadable: never a candidate, but what it names still counts
        names = {name for text in texts for name in _ID.findall(text)} - {path.name}
        found.append(_Folder(path, meta if isinstance(meta, dict) else {}, names, is_run))
    return found


def _dataset_kind(folder: _Folder) -> tuple[str, str]:
    """(teacher, tag) of a dataset id ``<date>-<time>-<teacher>-<tag>``."""
    teacher, _, tag = folder.path.name[16:].partition("-")
    return teacher, tag


def _candidates(runs: list[_Folder], datasets: list[_Folder]) -> dict[Path, tuple[str, str]]:
    """Path -> (kind, why) by rules 1 and 2, before looking at who names whom."""
    out: dict[Path, tuple[str, str]] = {}
    newest: dict[tuple, Path] = {}
    for f in [*runs, *datasets]:  # in order of their start, so the last one seen is the newest
        key = (f.meta.get("method"), f.meta.get("tag")) if f.is_run else _dataset_kind(f)
        tag = str(key[1])
        if f.is_run:
            status = f.meta.get("status")
            if f.meta.get("study") is not None or status is None:
                continue
            killed = status == "running" and is_alive(f.meta.get("process")) is False
            if status == "running" and not killed:
                continue
            empty = not any((f.path / "checkpoints").glob("unit_*.npz"))
            if (status == "failed" or killed) and empty:
                out[f.path] = ("empty run", "ended before its first checkpoint")
                continue
        if tag.startswith(TEST_TAG):
            out[f.path] = ("test run" if f.is_run else "test dataset", f"tag {tag}")
            if not (f.is_run and re.sub(r"-s\d+$", "", tag) in FRESH_TAGS):
                newest[(f.is_run, *key)] = f.path
    for path in newest.values():
        out[path] = ("keep", "the newest of its kind; the browser tests use it again")
    return out


def plan(runs_dir: str | Path, datasets_dir: str | Path, now: float | None = None) -> Plan:
    """What could be deleted under the two folders (nothing is changed)."""
    runs_dir, datasets_dir = Path(runs_dir), Path(datasets_dir)
    now = time.time() if now is None else now
    runs, datasets = _folders(runs_dir, True), _folders(datasets_dir, False)
    marked = _candidates(runs, datasets)
    out = Plan()
    going = {path: kind for path, (kind, _) in marked.items() if kind != "keep"}
    for path, (kind, why) in marked.items():
        if kind == "keep":
            out.spared.append(Item("in use", path, size_of(path), why))
    everything = [*runs, *datasets]
    while True:  # whoever stays keeps what it names; repeat until nothing changes
        named = {n: f.path.name for f in everything if f.path not in going for n in f.names}
        held = [path for path in going if path.name in named]
        if not held:
            break
        for path in held:
            del going[path]
            why = f"named by {named[path.name]}"
            out.spared.append(Item("in use", path, size_of(path), why))
    for path, kind in going.items():
        out.delete.append(Item(kind, path, size_of(path), marked[path][1]))
    if runs_dir.is_dir():
        for path in sorted(runs_dir.iterdir()):
            if path.is_symlink() or not path.name.startswith("."):
                continue
            if path.name == ".launches":
                for log in sorted(path.glob("*.log")):
                    if now - log.stat().st_mtime > LOG_DAYS * 86400:
                        why = f"older than {LOG_DAYS} days"
                        out.delete.append(Item("log", log, size_of(log), why))
            elif path.name == ".repro":
                why = "scripts/reproduce.py --retrain makes them again"
                out.delete.append(Item("retrained runs", path, size_of(path), why))
            elif path.name.startswith(_TRASH):
                out.delete.append(Item("leftover", path, size_of(path), "a deletion cut short"))
            else:
                out.caches.append(Item("cache", path, size_of(path), "never deleted by nd clean"))
    return out


def delete(found: Plan, runs_dir: str | Path) -> list[str]:
    """Delete what ``found`` lists, then the deleted runs' database rows.

    Each folder is first renamed, which either works or leaves it whole, so a folder in use
    (Windows refuses to rename it) is skipped and reported, never half deleted. Returns a line
    per item that could not be deleted.
    """
    runs_dir, problems, gone = Path(runs_dir), [], []
    for item in found.delete:
        try:
            if item.path.is_file():
                item.path.unlink()
                continue
            trash = item.path
            if not trash.name.startswith(_TRASH):
                trash = item.path.with_name(_TRASH + item.path.name.lstrip("."))
                item.path.rename(trash)
                if item.kind in ("test run", "empty run"):
                    gone.append(item.path.name)
            shutil.rmtree(trash)
        except OSError as exc:
            problems.append(f"not deleted: {item.path.name} ({type(exc).__name__})")
    forget_runs(runs_dir, gone)
    return problems
