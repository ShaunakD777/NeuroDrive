"""Reproduction checks (task 12.6, ADR-097): is a run made again from its config and seed the same,
number for number, as the run that was stored?

A run folder (ARCHITECTURE §6) holds, per unit *k*: one line of ``metrics.jsonl``; maybe a
checkpoint ``checkpoints/unit_k.npz`` and an exam card ``exams/unit_k.json``; lines of
``extra/<name>.jsonl`` that carry ``"unit": k``; and maybe ``extra/<name>/unit_k.npz``. Units depend
only on the seed and on the units before them, so a run made again for only its first *K* units must
give exactly the stored units 0 to *K*: the **prefix property**. :func:`compare_runs` checks that.
Two options added since task 12.6 do read the total budget, ``policy.shrink`` and
``reward.crash_growth`` (:func:`tied_to_budget`); such a run is started with its whole budget and
stopped after unit *K* instead. "The same" means:

* every number equal as a 64-bit float (JSON numbers are read back to the identical float), except
  the clock fields in :data:`TIMING_KEYS`; the exam card's ``policy.run`` names the run folder, so
  it differs by construction and is left out too;
* every ``.npz`` file byte for byte, through its SHA-256 fingerprint (NumPy stamps every member of
  the zip with the fixed date 1980-01-01, so equal arrays give equal bytes).

Left out on purpose: ``meta.json`` (ids, clock times, git commit and versions), ``config.yaml`` (the
input, with the cut ``budget.units`` written in), ``checkpoints/index.json`` (derived from the
files) and ``state/`` (the state after unit *K*, not after the stored run's last unit).

:func:`study_arms` groups a runs folder's study runs by study and arm, and :func:`prefix_units`
gives the number of units to make again.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from neurodrive.experiment.baselines import ALL_BASELINES
from neurodrive.experiment.store import NOISY_EXAMS
from neurodrive.experiment.threads import threads_setting

TIMING_KEYS: frozenset[str] = frozenset({"wall_clock_s", "drive_s"})
"""Keys that measure the clock, not the learning; they may differ between two identical runs.
``wall_clock_s`` is a run's metrics line; ``drive_s`` is Study S5b's time per network, in its
results file and in every cached drive file of ``runs/.s5b/``. No other study reads the clock."""

EXAM_IGNORED: tuple[tuple[str, ...], ...] = (("policy", "run"),)
"""Paths in an exam card that name the run folder rather than describe the drive."""

_UNIT_FILE = re.compile(r"^unit_(\d+)\.(npz|json)$")
_SEED_SUFFIX = re.compile(r"-s\d+$")


@dataclass(frozen=True)
class Difference:
    """The first place where the run made again differs from the stored one."""

    file: str
    """Path inside the run folder, e.g. ``metrics.jsonl`` or ``checkpoints/unit_5.npz``."""
    unit: int | None
    where: str
    """The key path inside the file (``best_fitness``, ``tracks[0].episodes[3].steps``), or a
    short description such as ``missing in the run made again``."""
    stored: Any
    again: Any

    def describe(self) -> str:
        unit = "" if self.unit is None else f" unit {self.unit}"
        return f"{self.file}{unit} {self.where}: stored {self.stored!r}, again {self.again!r}"


@dataclass
class Comparison:
    """What :func:`compare_runs` found."""

    stored: str
    again: str
    units: int
    """K: the last unit of the run made again; units 0 to K were compared."""
    files: int = 0
    numbers: int = 0
    """How many numbers (JSON leaves) were compared, timing fields not counted."""
    arrays_bytes: int = 0
    differences: list[Difference] = field(default_factory=list)

    @property
    def same(self) -> bool:
        return not self.differences

    def to_json(self) -> dict[str, Any]:
        return {
            "stored": self.stored,
            "again": self.again,
            "units": self.units,
            "files": self.files,
            "numbers": self.numbers,
            "npz_bytes": self.arrays_bytes,
            "same": self.same,
            "differences": [d.describe() for d in self.differences[:5]],
            "differences_total": len(self.differences),
        }


# ── comparing ────────────────────────────────────────────────────────────────────────────────


def _leaves(value: Any) -> int:
    if isinstance(value, dict):
        return sum(_leaves(v) for v in value.values())
    if isinstance(value, list):
        return sum(_leaves(v) for v in value)
    return 1


def _equal_leaf(a: Any, b: Any) -> bool:
    """Exactly equal; an int and a float of the same value count as equal (JSON writes 2.0 and 2
    alike for some writers), a bool only equals a bool, and two NaNs are equal."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    numbers = isinstance(a, int | float) and isinstance(b, int | float)
    if type(a) is not type(b) and not numbers:
        return False
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return bool(a == b)


def first_difference(stored: Any, again: Any, path: str = "") -> tuple[str, Any, Any] | None:
    """The key path and the two values where ``stored`` and ``again`` first differ, else None.

    Dictionaries are walked in sorted key order, lists in order; a leaf is equal only when both
    are the same kind of value and equal exactly (two NaNs count as equal)."""
    if isinstance(stored, dict) and isinstance(again, dict):
        for key in sorted(set(stored) | set(again)):
            sub = f"{path}.{key}" if path else str(key)
            if key not in stored or key not in again:
                return sub, stored.get(key, "<missing>"), again.get(key, "<missing>")
            found = first_difference(stored[key], again[key], sub)
            if found is not None:
                return found
        return None
    if isinstance(stored, list) and isinstance(again, list):
        if len(stored) != len(again):
            return f"{path} (length)", len(stored), len(again)
        for i, (a, b) in enumerate(zip(stored, again, strict=True)):
            found = first_difference(a, b, f"{path}[{i}]")
            if found is not None:
                return found
        return None
    return None if _equal_leaf(stored, again) else (path, stored, again)


def _without(record: Any, keys: frozenset[str]) -> Any:
    if isinstance(record, dict):
        return {k: v for k, v in record.items() if k not in keys}
    return record


def without_timing(value: Any) -> Any:
    """``value`` with every key in :data:`TIMING_KEYS` removed, at any depth."""
    if isinstance(value, dict):
        return {k: without_timing(v) for k, v in value.items() if k not in TIMING_KEYS}
    if isinstance(value, list):
        return [without_timing(v) for v in value]
    return value


def npz_difference(stored: str | Path, again: str | Path) -> str | None:
    """The first array that differs between two ``.npz`` files, or None if they are the same.

    Equal bytes are the same at once. Otherwise every array is compared by name (the same names,
    dtype, shape and every element, NaN equal to NaN), arrays named in :data:`TIMING_KEYS` left
    out, so a cache file that differs only in how long its drive took counts as the same."""
    stored, again = Path(stored), Path(again)
    if _sha256(stored) == _sha256(again):
        return None
    with np.load(stored, allow_pickle=False) as a, np.load(again, allow_pickle=False) as b:
        names = sorted(set(a.files) - TIMING_KEYS)
        if names != sorted(set(b.files) - TIMING_KEYS):
            return "<array names>"
        for name in names:
            x, y = a[name], b[name]
            if x.dtype != y.dtype or x.shape != y.shape:
                return name
            if not np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"):
                return name
    return None


def drop_path(record: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    """``record`` without the entry at ``path``, unchanged if it has none."""
    if len(path) == 1:
        return {k: v for k, v in record.items() if k != path[0]}
    inner = record.get(path[0])
    if not isinstance(inner, dict):
        return record
    return {**record, path[0]: drop_path(inner, path[1:])}


def _read_lines(path: Path) -> list[Any]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unit_files(folder: Path) -> dict[int, Path]:
    if not folder.is_dir():
        return {}
    found = {}
    for p in folder.iterdir():
        m = _UNIT_FILE.match(p.name)
        if m and p.is_file():
            found[int(m.group(1))] = p
    return found


def last_unit(run: str | Path) -> int:
    """The last unit in a run folder's ``metrics.jsonl`` (0 when it has none, as a baseline)."""
    lines = _read_lines(Path(run) / "metrics.jsonl")
    return max((int(m["unit"]) for m in lines), default=0)


def compare_runs(stored: str | Path, again: str | Path, units: int | None = None) -> Comparison:
    """Compare run folder ``again`` (made again from ``stored``'s config and seed, perhaps for
    fewer units) with ``stored``, for units 0 to K, K the last unit of ``again``, or ``units`` when
    that is lower (a run stopped from outside may hold a half-written unit after it).

    1. ``metrics.jsonl``: the stored lines of units up to K, in order, must equal ``again``'s
       lines, timing fields left out.
    2. ``checkpoints/`` and ``exams/``: a unit file up to K in one folder must be in the other
       (except unit K itself, which a shortened run always saves as its last checkpoint), and
       equal: ``.npz`` by SHA-256, exam cards as JSON without ``policy.run``.
    3. ``extra/*.jsonl``: the lines with ``unit`` up to K (and the lines without a unit, all of
       them) must be equal, in order.
    4. ``extra/**/*.npz``: ``unit_<k>.npz`` files as in step 2, any other ``.npz`` by SHA-256.

    ``noisy_exams/`` (limitation L10.1b, ADR-134) is compared like ``exams/``, but only for the
    units the stored run has: runs trained before it have none, and ``nd exam --noisy`` may have
    added only some.
    """
    stored, again = Path(stored), Path(again)
    k = last_unit(again) if units is None else min(units, last_unit(again))
    out = Comparison(stored.name, again.name, k)

    def differ(file: str, unit: int | None, where: str, a: Any, b: Any) -> None:
        out.differences.append(Difference(file, unit, where, a, b))

    # 1. metrics, one line per unit
    want = [_without(m, TIMING_KEYS) for m in _read_lines(stored / "metrics.jsonl")]
    want = [m for m in want if int(m["unit"]) <= k]
    got = [_without(m, TIMING_KEYS) for m in _read_lines(again / "metrics.jsonl")]
    got = [m for m in got if int(m["unit"]) <= k]
    out.files += 1
    if len(want) != len(got):
        differ("metrics.jsonl", None, "number of lines", len(want), len(got))
    for a, b in zip(want, got, strict=False):
        out.numbers += _leaves(a)
        found = first_difference(a, b)
        if found is not None:
            differ("metrics.jsonl", int(a["unit"]), *found)

    # 2. and 4. unit files: checkpoints, exams and per-unit arrays under extra/
    folders = ["checkpoints", "exams"]
    if (stored / NOISY_EXAMS).is_dir():
        folders.append(NOISY_EXAMS)
    for root in (stored / "extra", again / "extra"):
        if root.is_dir():
            folders += [
                p.relative_to(root.parent).as_posix() for p in root.rglob("*") if p.is_dir()
            ]
    for name in sorted(set(folders)):
        a_files, b_files = _unit_files(stored / name), _unit_files(again / name)
        for unit in sorted(u for u in set(a_files) | set(b_files) if u <= k):
            file = f"{name}/unit_{unit}"
            if unit not in b_files:
                differ(file, unit, "missing in the run made again", "present", "<missing>")
                continue
            if unit not in a_files:
                if unit != k and name != NOISY_EXAMS:
                    differ(file, unit, "missing in the stored run", "<missing>", "present")
                continue
            a_path, b_path = a_files[unit], b_files[unit]
            out.files += 1
            if a_path.suffix == ".npz":
                out.arrays_bytes += a_path.stat().st_size
                if _sha256(a_path) != _sha256(b_path):
                    differ(
                        f"{name}/{a_path.name}",
                        unit,
                        "SHA-256",
                        _sha256(a_path)[:16],
                        _sha256(b_path)[:16],
                    )
                continue
            a_json = json.loads(a_path.read_text(encoding="utf-8"))
            b_json = json.loads(b_path.read_text(encoding="utf-8"))
            if name in ("exams", NOISY_EXAMS):
                for path in EXAM_IGNORED:
                    a_json, b_json = drop_path(a_json, path), drop_path(b_json, path)
            out.numbers += _leaves(a_json)
            found = first_difference(a_json, b_json)
            if found is not None:
                differ(f"{name}/{a_path.name}", unit, *found)

    # 3. and 4. extra files that are not per-unit files
    names: set[str] = set()
    for root in (stored / "extra", again / "extra"):
        if root.is_dir():
            names |= {
                p.relative_to(root).as_posix()
                for p in root.rglob("*")
                if p.is_file() and not _UNIT_FILE.match(p.name)
            }
    for rel in sorted(names):
        a_path, b_path = stored / "extra" / rel, again / "extra" / rel
        file = f"extra/{rel}"
        if not a_path.exists() or not b_path.exists():
            differ(file, None, "file in only one run", a_path.exists(), b_path.exists())
            continue
        out.files += 1
        if a_path.suffix == ".npz":
            out.arrays_bytes += a_path.stat().st_size
            if _sha256(a_path) != _sha256(b_path):
                differ(file, None, "SHA-256", _sha256(a_path)[:16], _sha256(b_path)[:16])
            continue
        if a_path.suffix != ".jsonl":
            if a_path.read_bytes() != b_path.read_bytes():
                differ(file, None, "bytes", "", "")
            continue

        def kept(line: Any) -> bool:
            return not isinstance(line, dict) or "unit" not in line or int(line["unit"]) <= k

        a_lines = [line for line in _read_lines(a_path) if kept(line)]
        b_lines = [line for line in _read_lines(b_path) if kept(line)]
        if len(a_lines) != len(b_lines):
            differ(file, None, "number of lines up to unit K", len(a_lines), len(b_lines))
        for a, b in zip(a_lines, b_lines, strict=False):
            out.numbers += _leaves(a)
            found = first_difference(a, b)
            if found is not None:
                unit = a.get("unit") if isinstance(a, dict) else None
                differ(file, unit, *found)
                break
    return out


# ── choosing what to make again ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class StoredRun:
    """One run of a study, as :func:`study_arms` finds it."""

    path: Path
    study: str
    method: str
    arm: str
    """The run's tag without its ``-s<seed>`` ending (baselines: ``baseline``)."""
    seed: int | None
    units: int
    status: str
    threads: str | None = None
    """The thread setting its ``meta.json`` records (limitation L12.9, ADR-143): ``"default"``,
    a count such as ``"1"``, or None for a run made before the record existed."""


BASELINE_METHODS: frozenset[str] = frozenset(ALL_BASELINES)


def study_arms(runs_dir: str | Path) -> dict[str, dict[str, list[StoredRun]]]:
    """Every run whose ``meta.json`` names a study, grouped by study and then by arm
    (``<method>/<tag without -s<seed>>``), each arm's runs sorted by seed."""
    found: dict[str, dict[str, list[StoredRun]]] = {}
    for folder in sorted(Path(runs_dir).iterdir()):
        meta_file = folder / "meta.json"
        if folder.name.startswith(".") or not meta_file.is_file():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        study = meta.get("study")
        if not study:
            continue
        config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) or {}
        seed = config.get("seed")
        arm = _SEED_SUFFIX.sub("", meta["tag"])
        run = StoredRun(
            folder,
            study,
            meta["method"],
            arm,
            seed,
            last_unit(folder),
            meta.get("status", ""),
            threads_setting(meta.get("threads")),
        )
        found.setdefault(study, {}).setdefault(f"{meta['method']}/{arm}", []).append(run)
    for arms in found.values():
        for runs in arms.values():
            runs.sort(key=lambda r: (r.seed is None, r.seed if r.seed is not None else 0, r.path))
    return found


def retrain_threads(run: StoredRun, default_studies: frozenset[str]) -> str:
    """The thread setting to make ``run`` again with: the one its ``meta.json`` records, or, for a
    run made before that record (limitation L12.9), ``"default"`` when its study is one of
    ``default_studies`` (those trained without a thread limit, task 12.6) and ``"1"`` otherwise."""
    if run.threads is not None:
        return run.threads
    return "default" if run.study in default_studies else "1"


def prefix_units(total: int, fraction: float = 0.25, minimum: int = 3) -> int:
    """How many of a run's ``total`` units to make again: a ``fraction`` of them rounded up, at
    least ``minimum``, at most all of them."""
    if total <= 0:
        return 0
    return min(total, max(minimum, math.ceil(fraction * total)))


def tied_to_budget(config: dict[str, Any]) -> bool:
    """Whether a run's schedule depends on its total budget (``policy.shrink``, ADR-133;
    ``reward.crash_growth``, ADR-136), so that a smaller budget would be another run."""
    policy, reward = config.get("policy") or {}, config.get("reward") or {}
    return policy.get("shrink") is not None or reward.get("crash_growth") is not None
