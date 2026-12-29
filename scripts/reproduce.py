"""Final validation (task 12.6, ADR-097): can every study be made again from its configs and seeds?

Run from the repository root (each part can run alone; the results file keeps the other parts):

    uv run python scripts/reproduce.py --inputs                 # tracks, roads, datasets (~15 s)
    uv run python scripts/reproduce.py --analyses --workers 11  # every study's analysis again,
                                                                # S5b, S11 and S12 driven again
    uv run python scripts/reproduce.py --retrain --workers 11   # every arm's lowest seed, trained
                                                                # again for a quarter of its units
    uv run python scripts/reproduce.py --recompare              # judge the analyses already run
                                                                # by the rules as they are now
    uv run python scripts/reproduce.py                          # only compare what is in
                                                                # runs/.repro/ and write the file

    uv run python scripts/reproduce.py --limitations --retrain --analyses   # the studies of the
                                                                # limitations phases (L12.14)
    uv run python scripts/reproduce.py --limitations --whole    # 13 arms: one run in full, and
                                                                # another seed's first quarter

Three checks, written to docs/studies/REPRODUCIBILITY_results.json:

1. **Inputs.** ``make_tracks.py`` and ``make_generated_tracks.py`` must leave ``tracks/`` unchanged
   (``git status``). Three datasets are recorded again from their meta (the expert's default and
   wide datasets, and S10's GA teacher for seed 20); each must have the same ``dataset.npz`` bytes
   and the same meta apart from its id, tag, time and commit. Every dataset a study run pinned must
   still have the SHA-256 the run's config.yaml names (keyboard datasets cannot be recorded again,
   so this is their only check).
2. **Analyses.** Every study script runs again without ``--train``, in the order the studies read
   each other's results, then ``final_report.py --check``. After each one ``git diff`` of
   ``docs/studies/`` must stay empty: the results files keep every number, apart from the clock
   fields of ``TIMING_KEYS`` (S5b's ``drive_s``). S5b, S11 and S12 drive their test drives again
   (``--drive`` / ``--drive-again``); their stored caches are first copied to
   ``runs/.repro/caches/`` and every newly driven cache file is compared with its copy, byte for
   byte, or array by array without the clock arrays (``npz_difference``). Figures are not drawn
   (``uv run --with matplotlib`` may fetch another matplotlib, which draws the same numbers with
   other bytes).
3. **Retraining.** For every study and arm (``experiment/reproduce.py: study_arms``), the run with
   the lowest seed is trained again with ``nd train --config <run>/config.yaml`` into
   ``runs/.repro/runs/``, for its first quarter of units (at least 3; ``--fraction``), and compared
   with the stored run, unit by unit (``compare_runs``). Datasets and pretrained first stages it
   names are copied into ``runs/.repro/`` first, so nothing new appears in ``runs/`` or
   ``data/demos/``. Baselines are made again once per kind (random network seed 0, hand-wired
   neuron, scripted expert) and compared with every study's copy.

**The limitations phases' studies** (limitations L12.10 and L12.14) go to a results file of
their own, docs/studies/REPRODUCIBILITY_limitations.json, so task 12.6's record stays as it was.
Analyses that only read stored runs run in place, scripts that share a results file one after the
other; scripts that compute everything again run each part in a copy of the repository's committed
files, so parts can run side by side. A run whose schedule reads its total budget is started with
that budget and stopped after unit K.

Nothing under docs/studies/ is edited when something differs: the difference is reported (D4 of
the task's Brief) and the script exits with code 1.
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from neurodrive.env.policies import MLPPolicy
from neurodrive.experiment.exam import run_exam
from neurodrive.experiment.reproduce import (
    BASELINE_METHODS,
    compare_runs,
    drop_path,
    first_difference,
    last_unit,
    npz_difference,
    prefix_units,
    retrain_threads,
    study_arms,
    tied_to_budget,
    without_timing,
)
from neurodrive.experiment.store import RunStore
from neurodrive.experiment.threads import THREAD_VARIABLES

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DEMOS = ROOT / "data" / "demos"
REPRO = RUNS / ".repro"
RESULTS_FILE = ROOT / "docs" / "studies" / "REPRODUCIBILITY_results.json"
PY = [sys.executable]
LIMITATIONS_FILE = ROOT / "docs" / "studies" / "REPRODUCIBILITY_limitations.json"

# Datasets recorded again: (stored id, demo-record options that made it). The options follow from
# each dataset's meta.json (teacher, starts); the network teacher names its run and unit.
RECORDINGS: list[tuple[str, list[str]]] = [
    ("20261104-084617-expert-default", ["--teacher", "expert"]),
    (
        "20261110-111643-expert-wide",
        [
            "--teacher",
            "expert",
            "--random-starts",
            "90",
            "--start-lateral",
            "3",
            "--start-heading",
            "0.35",
        ],
    ),
    (
        "20261216-074732-network-s10-s20",
        ["--teacher", "network", "--run", "runs/20261208-010747-ga-s8a-ga-s20", "--unit", "17"],
    ),
]
# Meta fields of a dataset that name or date it rather than describe its frames.
DATASET_IDENTITY = ("created_at", "dataset_id", "tag", "git_commit", "git_dirty")

# The analyses, in the order the studies read each other's results files.
ANALYSES: list[tuple[str, list[str], bool]] = [
    # (name, arguments after the script, takes --workers)
    ("S1", ["scripts/study_s1.py"], False),
    ("S1b", ["scripts/study_s1b.py"], False),
    ("S2a", ["scripts/study_s2a.py"], False),
    ("S2b", ["scripts/study_s2b.py"], True),
    ("S3", ["scripts/study_s3.py"], True),
    ("S4", ["scripts/study_s4.py"], True),
    ("S4 seeds 0-9", ["scripts/study_s4.py", "--seeds", "0-9"], True),
    ("S5a", ["scripts/study_s5a.py"], True),
    ("S5b", ["scripts/study_s5b.py", "--drive"], True),
    ("S5c", ["scripts/study_s5c.py"], True),
    ("S6", ["scripts/study_s6.py"], True),
    ("S7", ["scripts/study_s7.py"], True),
    ("S7 follow-up", ["scripts/study_s7_followup.py"], False),
    ("S8a", ["scripts/study_s8a.py"], True),
    ("S8b", ["scripts/study_s8b.py"], True),
    ("S9", ["scripts/study_s9.py"], True),
    ("S10", ["scripts/study_s10.py"], True),
    ("S11", ["scripts/study_s11.py", "--drive-again"], True),
    ("S12", ["scripts/study_s12.py", "--drive-again"], True),
    ("FINAL", ["scripts/final_report.py", "--check"], False),
]
# Studies whose runs were trained without a thread limit (their scripts, and nd train or nd sweep
# from a terminal, leave OpenBLAS to pick its threads); every later study script pins one thread.
# The full-dataset diagnostics of imitation (grad_norm, the loss parts) are sums over ~30,000 frames
# that OpenBLAS splits by thread, so they can differ in the last bit between the two settings while
# every weight stays the same. Each arm is made again as it was made. Baselines (no such sums) are
# made once, on one thread, and compared with every study's copy. Since limitation L12.9 (ADR-143)
# a run's meta.json records its threads, and that record wins; this list is for older runs.
DEFAULT_THREADS = frozenset({"S4", "S5a", "S5c", "9A2-pilot", "9B4a-first"})

# Analyses written without a thread limit: made again on one thread, S11f's results differ from the
# stored ones in the last digit of three means (found by the first pass of limitation L12.14).
DEFAULT_THREAD_ANALYSES = frozenset({"S11f"})

# Drive caches made again by the analyses above: study -> cache folder in runs/.
CACHES = {"S5b": ".s5b", "S11": ".s11_drives", "S12": ".s12_drives"}

# ── the limitations phases' studies (L12.14) ────────────────────────────────────────────────

# Studies task 12.6 covers, and the browser tests' runs, which belong to no study.
FIRST_STUDIES = frozenset(
    {"S4", "S5a", "S5c", "S6", "S7", "S8a", "S8b", "S9", "S10", "S11", "9A2-pilot", "9B4a-first"}
)
NOT_STUDIES = frozenset({"E2E"})

# Analyses of stored runs and drives. Each chain shares one results file: its scripts run in order.
LIMITATION_CHAINS: list[tuple[str, list[list[str]]]] = [
    ("S2e", [["study_s2e.py"]]),
    ("S5d", [["study_s5d.py"]]),
    ("S5e", [["study_s5e.py"]]),
    ("S5f", [["study_s5f.py"], ["study_s5f_part2.py"]]),
    ("S5g", [["study_s5g.py"]]),
    ("S5h", [["study_s5h.py"]]),
    ("S5i", [["study_s5i.py"], ["study_s5i_part2.py"]]),
    ("S6b", [["study_s6b.py"]]),
    ("S6b_part2", [["study_s6b_part2.py"]]),
    ("S6c", [["study_s6c.py"]]),
    ("S6d", [["study_s6d.py"]]),
    ("S6e", [["study_s6e.py"]]),
    ("S7b", [["study_s7b.py"]]),
    ("S8c", [["study_s8c.py"]]),
    ("S8d", [["study_s8d.py"]]),
    ("S8e", [["study_s8e.py"]]),
    ("S8f", [["study_s8f.py"]]),
    ("S9b", [["study_s9b.py", "--part", f"part{i}"] for i in (1, 2, 3, 4)]),
    ("S9c", [["study_s9c.py"]]),
    ("S9d", [["study_s9d.py"]]),
    (
        "S10b",
        [
            ["study_s10b.py"],
            ["study_s10b.py", "--part", "part2"],
            ["study_s10b_part3.py"],
            ["study_s10b_part4.py"],
        ],
    ),
    ("S11b", [["study_s11b.py"]]),
    ("S11c", [["study_s11c.py"]]),
    ("S11d", [["study_s11d.py"]]),
    ("S11e", [["study_s11e.py"]]),
    ("S11f", [["study_s11f.py"]]),
    ("S12b", [["study_s12b.py"]]),
    ("S12b_part2", [["study_s12b_part2.py"]]),
    ("S13", [["study_s13.py"]]),
]
# Studies that need no stored run: every number computed again, each line in its own copy.
# (results file's study, script and options, takes --workers)
LIMITATION_COMPUTED: list[tuple[str, list[str], bool]] = [
    ("S1c", ["study_s1c.py", "--drive", "--baselines", "--analyse"], False),
    ("S1c", ["study_s1c.py", "--physics", "--physics-extend"], False),
    ("S1c", ["study_s1c.py", "--noise", "--noise-analyse"], False),
    ("S1c", ["study_s1c.py", "--inputs", "--inputs-ceiling"], False),
    ("S1c", ["study_s1c.py", "--sigmoid"], False),
    ("S1c", ["study_s1c.py", "--speeds"], False),
    ("S1c", ["study_s1c.py", "--radius"], False),
    ("S2d", ["study_s2d.py", "--widths"], True),
    ("S2d", ["study_s2d.py", "--batches"], True),
    ("S2d", ["study_s2d.py", "--sigmoid"], True),
    ("S2d", ["study_s2d.py", "--fresh-seeds"], True),
    ("S2d", ["study_s2d.py", "--he", "--he-posthoc", "--spirals"], True),
    ("S2c", ["study_s2c.py", "--grid", "--wiring", "--breakdown"], True),
    ("S3b", ["study_s3b.py", "--rmsprop", "--decay", "--decay-posthoc"], True),
    ("S3b", ["study_s3b.py", "--spirals", "--validation", "--spirals-posthoc"], True),
]
# Entries of a results file that record names, not results: the dated folders of S1c's baselines,
# and whether its config file was written or, as it exists now, checked.
NAMES_ONLY: dict[str, tuple[tuple[str, ...], ...]] = {
    "S1c": (
        ("parts", "part1_braking", "baselines", "runs"),
        ("parts", "part1_braking", "drive", "config_file"),
    )
}
# L12.10: the arms whose lowest seed is trained again in full and whose highest seed for its first
# quarter: S11's nine methods from scratch and four hybrids, from the studies that trained them.
WHOLE: dict[str, tuple[str, ...]] = {
    "S8a": ("ga/s8a-ga", "es/s8a-es"),
    "S8b": ("neat/s8b-neat",),
    "S10": ("imitation/", "ppo/", "ga/"),  # every arm it trained
    "S11": ("random_search/", "dagger/", "reinforce/", "actor_critic/"),
}


# ── helpers ─────────────────────────────────────────────────────────────────────────────────


def thread_env(threads: str = "1") -> dict[str, str]:
    """The environment for a child process: NumPy's matrix library (OpenBLAS) on ``threads``
    threads (``"1"``, or another count a run recorded), or, with ``threads="default"``, on as
    many as it picks by itself."""
    env = dict(os.environ)
    for name in THREAD_VARIABLES:
        if threads == "default":
            env.pop(name, None)
        else:
            env[name] = threads
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def _differs_in_timing_only(name: str) -> bool:
    """A changed JSON file whose only differences from the last commit are clock fields."""
    if not name.endswith(".json") or not (ROOT / name).is_file():
        return False
    try:
        before = json.loads(git("show", f"HEAD:{name}"))
        now = json.loads((ROOT / name).read_text(encoding="utf-8"))
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        return False
    return first_difference(without_timing(before), without_timing(now)) is None


def changed(path: str, timing: list[str] | None = None) -> list[str]:
    """Files under ``path`` whose content differs from the last commit, and new files (this
    check's own record left out). Content, not ``git status``: on Windows the scripts write their
    files with CRLF line ends, which git turns into LF on commit (``.gitattributes``), so a file
    written again with the same text is listed by ``git status`` but not by ``git diff``. A JSON
    file that differs only in clock fields (``TIMING_KEYS``, e.g. S5b's ``drive_s``) is not
    listed; it is appended to ``timing`` when that list is given."""
    own = ("REPRODUCIBILITY.md", RESULTS_FILE.name, LIMITATIONS_FILE.name)
    names = git("diff", "--name-only", "--", path).splitlines()
    names += git("ls-files", "--others", "--exclude-standard", "--", path).splitlines()
    out = []
    for name in sorted(n for n in names if n and not n.endswith(own)):
        if _differs_in_timing_only(name):
            if timing is not None:
                timing.append(name)
        else:
            out.append(name)
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_results(path: Path = RESULTS_FILE) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


# Fingerprints and the commit are written as their first 8 hex digits: enough to look them up,
# and below the pre-commit secret scan's entropy limit, which takes longer hex strings for keys.
# Every comparison uses the full SHA-256.
SHORT = 8


def save_results(results: dict[str, Any], path: Path = RESULTS_FILE) -> None:
    results["written"] = {
        "at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": git("rev-parse", "HEAD").strip()[:SHORT],
        "dirty": bool(git("status", "--porcelain", "--", "src", "scripts", "configs").strip()),
    }
    path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_logged(
    argv: list[str], log: Path, threads: str = "1", cwd: Path = ROOT
) -> tuple[int, float, str]:
    """Run ``argv`` from ``cwd``, by default the repository root (one thread unless
    ``threads="default"``), its output in ``log``."""
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with log.open("w", encoding="utf-8") as out:
        code = subprocess.run(
            argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, env=thread_env(threads)
        ).returncode
    return code, time.perf_counter() - start, log.read_text(encoding="utf-8", errors="replace")


def run_until(argv: list[str], log: Path, threads: str, units: int) -> tuple[int, float, str]:
    """Start ``argv`` (a training run) and stop it once unit ``units`` is surely complete: when a
    later unit's metrics line exists. Exit code 0 when it was stopped that way or ended well."""
    log.parent.mkdir(parents=True, exist_ok=True)
    start, code = time.perf_counter(), None
    with log.open("w", encoding="utf-8") as out:
        process = subprocess.Popen(
            argv, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=thread_env(threads)
        )
        while code is None:
            time.sleep(2.0)
            code = process.poll()
            folder = made_folder(log.read_text(encoding="utf-8", errors="replace"), REPRO / "runs")
            metrics = None if folder is None else folder / "metrics.jsonl"
            if code is None and metrics is not None and metrics.is_file():
                # unit 0 has a line too, and the last line may be half written: K + 3 are enough
                if metrics.read_bytes().count(b"\n") >= units + 3:
                    process.terminate()
                    process.wait()
                    code = 0
    return code, time.perf_counter() - start, log.read_text(encoding="utf-8", errors="replace")


# ── 1. inputs ───────────────────────────────────────────────────────────────────────────────


def check_inputs() -> dict[str, Any]:
    out: dict[str, Any] = {}
    if changed("tracks"):
        raise SystemExit(f"tracks/ has changes before the check: {changed('tracks')}")
    tracks = []
    for script in ("scripts/make_tracks.py", "scripts/make_generated_tracks.py"):
        code, seconds, _ = run_logged([*PY, script], REPRO / "logs" / f"{Path(script).stem}.log")
        tracks.append({"script": script, "exit": code, "seconds": round(seconds, 1)})
        print(f"{script}: exit {code}, {seconds:.0f} s")
    out["tracks"] = {"runs": tracks, "changed": changed("tracks")}
    print(f"tracks changed: {out['tracks']['changed'] or 'none'}")

    recorded = []
    for stored_id, options in RECORDINGS:
        target = REPRO / "inputs" / stored_id
        if target.exists():
            shutil.rmtree(target)
        argv = [
            *PY,
            "-m",
            "neurodrive",
            "demo-record",
            *options,
            "--tag",
            "repro",
            "--out-dir",
            str(target),
        ]
        code, seconds, _ = run_logged(argv, REPRO / "logs" / f"record-{stored_id}.log")
        made = [p for p in target.iterdir() if p.is_dir()] if target.is_dir() else []
        entry: dict[str, Any] = {"dataset": stored_id, "exit": code, "seconds": round(seconds, 1)}
        if code != 0 or len(made) != 1:
            entry["same"] = False
            entry["difference"] = "not recorded"
        else:
            stored, again = DEMOS / stored_id, made[0]
            full = sha256(stored / "dataset.npz")
            entry["sha256"] = full[:SHORT]
            entry["npz_same"] = full == sha256(again / "dataset.npz")
            meta_a = json.loads((stored / "meta.json").read_text(encoding="utf-8"))
            meta_b = json.loads((again / "meta.json").read_text(encoding="utf-8"))
            for key in DATASET_IDENTITY:
                meta_a.pop(key, None)
                meta_b.pop(key, None)
            found = first_difference(meta_a, meta_b)
            entry["frames"] = meta_a.get("demo_frames")
            entry["meta_difference"] = (
                None if found is None else f"{found[0]}: {found[1]!r} vs {found[2]!r}"
            )
            entry["same"] = entry["npz_same"] and found is None
        recorded.append(entry)
        print(f"{stored_id}: {'same' if entry['same'] else 'DIFFERENT'} ({seconds:.0f} s)")
    out["recorded"] = recorded

    pinned: dict[str, dict[str, Any]] = {}
    for arms in study_arms(RUNS).values():
        for runs in arms.values():
            for run in runs:
                config = yaml.safe_load((run.path / "config.yaml").read_text(encoding="utf-8"))
                data = config.get("data") or {}
                if not data.get("dataset") or not data.get("sha256"):
                    continue
                entry = pinned.setdefault(
                    data["dataset"], {"expected": data["sha256"], "runs": 0, "mismatched_runs": 0}
                )
                entry["runs"] += 1
                if data["sha256"] != entry["expected"]:
                    entry["mismatched_runs"] += 1
    for name, entry in sorted(pinned.items()):
        path = DEMOS / name / "dataset.npz"
        entry["found"] = path.is_file()
        entry["same"] = (
            entry["found"] and sha256(path) == entry["expected"] and not (entry["mismatched_runs"])
        )
        entry["expected"] = entry["expected"][:SHORT]
    out["pinned_datasets"] = pinned
    bad = [n for n, e in pinned.items() if not e["same"]]
    print(
        f"pinned datasets: {len(pinned)}, unchanged {len(pinned) - len(bad)}; "
        f"changed: {bad or 'none'}"
    )
    out["same"] = (
        not out["tracks"]["changed"]
        and all(t["exit"] == 0 for t in tracks)
        and all(r["same"] for r in recorded)
        and not bad
    )
    return out


# ── 2. analyses ─────────────────────────────────────────────────────────────────────────────


def compare_cache(stored: Path, again: Path) -> dict[str, Any]:
    names = sorted(p.name for p in stored.iterdir() if p.is_file())
    new = sorted(p.name for p in again.iterdir() if p.is_file())
    differing, timing_only = [], 0
    for n in names:
        if n not in new or sha256(stored / n) == sha256(again / n):
            continue
        if n.endswith(".npz") and npz_difference(stored / n, again / n) is None:
            timing_only += 1  # equal but for a clock array, e.g. S5b's drive_s
        else:
            differing.append(n)
    return {
        "timing_only": timing_only,
        "files": len(names),
        "differing": differing[:10],
        "differing_total": len(differing),
        "missing_again": sorted(set(names) - set(new))[:10],
        "new_again": sorted(set(new) - set(names))[:10],
        "same": not differing and set(names) <= set(new),
    }


def judge(entry: dict[str, Any]) -> None:
    entry["same"] = (
        entry["exit"] == 0 and not entry["changed"] and entry.get("cache", {}).get("same", True)
    )


def recompare(entries: list[dict[str, Any]]) -> None:
    """Judge analyses already run again by the rules as they are now, without running them:
    each entry keeps only the changed files that still differ in more than clock fields, and its
    cache is compared again. Entries list every change made so far, so a file one study wrote
    stays in the entries after it; a file that changed only in timing leaves all of them."""
    timing: list[str] = []
    still = set(changed("docs/studies", timing))
    for entry in entries:
        before = entry["changed"]
        entry["changed"] = [n for n in before if n in still]
        entry["timing_only"] = sorted(set(entry.get("timing_only", [])) | (set(before) - still))
        cache = CACHES.get(entry["study"])
        if cache is not None and (REPRO / "caches" / cache).exists():
            entry["cache"] = compare_cache(REPRO / "caches" / cache, RUNS / cache)
        judge(entry)
        print(f"{entry['study']}: {'same' if entry['same'] else 'DIFFERENT'}", flush=True)


def run_analyses(workers: int, only: set[str] | None) -> list[dict[str, Any]]:
    if changed("docs/studies"):
        raise SystemExit(
            f"docs/studies/ has changes before the check: {changed('docs/studies')}; commit or "
            "stash them first, so every change after an analysis is that analysis's"
        )
    done = []
    for name, args, takes_workers in ANALYSES:
        if only is not None and name.split()[0] not in only:
            continue
        cache = CACHES.get(name)
        if cache is not None:
            kept = REPRO / "caches" / cache
            if not kept.exists():  # keep the cache as it was stored, once
                shutil.copytree(RUNS / cache, kept)
        argv = [*PY, *args] + (["--workers", str(workers)] if takes_workers else [])
        print(f"{name}: {' '.join(args)} ...", flush=True)
        code, seconds, text = run_logged(argv, REPRO / "logs" / f"analysis-{name}.log")
        timing: list[str] = []
        entry: dict[str, Any] = {
            "study": name,
            "command": " ".join(["python", *args]),
            "exit": code,
            "seconds": round(seconds, 1),
            "changed": changed("docs/studies", timing),
            "timing_only": timing,
        }
        if cache is not None:
            entry["cache"] = compare_cache(REPRO / "caches" / cache, RUNS / cache)
        judge(entry)
        if code != 0:
            entry["tail"] = text.strip().splitlines()[-5:]
        done.append(entry)
        print(
            f"{name}: exit {code}, {seconds / 60:.1f} min, changed {entry['changed'] or 'nothing'}"
            + (f", cache {'same' if entry['cache']['same'] else 'DIFFERENT'}" if cache else ""),
            flush=True,
        )
    return done


def study_file(study: str) -> str:
    return f"docs/studies/{study}_results.json"


def _in_place(study: str, scripts: list[list[str]], workers: int) -> list[dict[str, Any]]:
    """Run a chain's analyses one after the other; each must leave its results file unchanged."""
    out = []
    for i, args in enumerate(scripts):
        argv = [*PY, f"scripts/{args[0]}", *args[1:], "--workers", str(workers)]
        threads = "default" if study in DEFAULT_THREAD_ANALYSES else "1"
        log = REPRO / "logs" / f"analysis-{study}-{i}.log"
        code, seconds, text = run_logged(argv, log, threads)
        timing: list[str] = []
        entry: dict[str, Any] = {
            "study": study,
            "command": " ".join(["python", *args]),
            "exit": code,
            "seconds": round(seconds, 1),
            "changed": changed(study_file(study), timing),
            "timing_only": timing,
            "threads": threads,
        }
        judge(entry)
        if code != 0:
            entry["tail"] = text.strip().splitlines()[-5:]
        out.append(entry)
    return out


def _in_a_copy(
    index: int, study: str, args: list[str], takes_workers: bool, workers: int, files: bytes
) -> list[dict[str, Any]]:
    """Compute a study's parts again in a copy of the committed files; its results file must hold
    the committed numbers afterwards."""
    folder = REPRO / "copies" / f"{index:02d}-{study}"
    if folder.exists():
        shutil.rmtree(folder)
    with zipfile.ZipFile(io.BytesIO(files)) as archive:
        archive.extractall(folder)
    name = study_file(study)
    before = json.loads((folder / name).read_text(encoding="utf-8"))
    (folder / name).touch()
    stamp = (folder / name).stat().st_mtime_ns
    argv = [*PY, f"scripts/{args[0]}", *args[1:]]
    argv += ["--workers", str(workers)] if takes_workers else []
    log = REPRO / "logs" / f"analysis-{index:02d}-{study}.log"
    code, seconds, text = run_logged(argv, log, cwd=folder)
    after = json.loads((folder / name).read_text(encoding="utf-8"))
    for path in NAMES_ONLY.get(study, ()):
        before, after = drop_path(before, path), drop_path(after, path)
    found = first_difference(without_timing(before), without_timing(after))
    entry: dict[str, Any] = {
        "study": study,
        "command": " ".join(["python", *args]),
        "exit": code,
        "seconds": round(seconds, 1),
        "changed": [] if found is None else [f"{name}: {found[0]}"],
        "written_again": (folder / name).stat().st_mtime_ns != stamp,
    }
    judge(entry)
    entry["same"] = entry["same"] and entry["written_again"]
    if code != 0:
        entry["tail"] = text.strip().splitlines()[-5:]
    return [entry]


def run_limitation_analyses(workers: int, only: set[str] | None) -> list[dict[str, Any]]:
    """Every analysis of the limitations phases again, several at once, three processes each."""
    if changed("docs/studies") or changed("scripts"):
        raise SystemExit(f"commit first: {changed('docs/studies') + changed('scripts')}")
    files = subprocess.run(
        ["git", "archive", "--format=zip", "HEAD", "scripts", "configs", "tracks", "docs/studies"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    each = min(3, workers)
    done: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max(1, workers // each)) as pool:
        futures = [
            pool.submit(_in_a_copy, i, study, args, takes, each, files)
            for i, (study, args, takes) in enumerate(LIMITATION_COMPUTED)
            if only is None or study in only
        ]
        futures += [
            pool.submit(_in_place, study, scripts, each)
            for study, scripts in LIMITATION_CHAINS
            if only is None or study in only
        ]
        for future in as_completed(futures):
            for entry in future.result():
                done.append(entry)
                verdict = "same" if entry["same"] else f"DIFFERENT {entry['changed']}"
                print(
                    f"{entry['command']}: exit {entry['exit']}, {entry['seconds'] / 60:.1f} min, "
                    f"{verdict}",
                    flush=True,
                )
    return sorted(done, key=lambda e: (e["study"], e["command"]))


# ── 3. retraining ───────────────────────────────────────────────────────────────────────────


def copy_dependencies(config: dict[str, Any]) -> None:
    """Copy the dataset and the pretrained first stage a config names into runs/.repro/."""
    kept = (config.get("ppo") or {}).get("keep_frames") or {}
    for dataset in {(config.get("data") or {}).get("dataset"), kept.get("dataset")} - {None}:
        target = REPRO / "demos" / dataset
        if not target.exists():
            shutil.copytree(DEMOS / dataset, target)
    pretrained = (config.get("pretrained") or {}).get("run")
    if pretrained:
        target = REPRO / "runs" / pretrained
        if not target.exists():
            shutil.copytree(
                RUNS / pretrained, target, ignore=shutil.ignore_patterns("state", "extra")
            )


def made_index() -> dict[str, dict[str, Any]]:
    """What was made again so far: ``folders`` (job key -> run folder) and ``seconds``."""
    path = REPRO / "made.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"folders": {}, "seconds": {}}


def save_made(made: dict[str, dict[str, Any]]) -> None:
    (REPRO / "made.json").write_text(json.dumps(made, indent=1, sort_keys=True), encoding="utf-8")


def sample(limitations: bool, whole: bool) -> list[tuple[str, str, Any, bool]]:
    """(study, arm, run, in full) of every run to make again: the lowest seed of every arm of
    task 12.6's studies or of the limitations phases'; or, with ``whole``, L12.10's sample."""
    out = []
    for study, arms in sorted(study_arms(RUNS).items()):
        for arm, runs in sorted(arms.items()):
            if whole:
                if arm.endswith("/baseline") or not arm.startswith(WHOLE.get(study, ())):
                    continue
                if study == "S8a" and arm not in WHOLE["S8a"] or arm == "neat/s8b-neat_fixed":
                    continue
                out += [(study, arm, runs[0], True), (study, arm, runs[-1], False)]
            elif study not in NOT_STUDIES and (study not in FIRST_STUDIES) == limitations:
                out.append((study, arm, runs[0], False))
    return out


def plan(fraction: float, limitations: bool = False, whole: bool = False) -> list[dict[str, Any]]:
    """One job per run of :func:`sample`: the units to make again and the command."""
    jobs = []
    for study, arm, run, full in sample(limitations, whole):
        job: dict[str, Any] = {
            "study": study,
            "arm": arm,
            "method": run.method,
            "seed": run.seed,
            "stored": run.path.name,
            "of_units": run.units,
            "status": run.status,
        }
        if run.method in BASELINE_METHODS:
            job["units"] = 0
            job["key"] = f"baseline-{run.method}-{run.seed}"
            job["threads"] = "1"
            argv = [
                *PY,
                "-m",
                "neurodrive",
                "baseline",
                "--name",
                run.method,
                "--runs-dir",
                str(REPRO / "baselines"),
            ]
            if run.method == "random_network":
                argv += ["--seeds", str(run.seed)]
        else:
            k = run.units if full else prefix_units(run.units, fraction)
            job["units"] = k
            config = yaml.safe_load((run.path / "config.yaml").read_text(encoding="utf-8"))
            stop = not full and tied_to_budget(config)
            # the run's own record, or for older runs the list above (limitation L12.9)
            job["threads"] = retrain_threads(run, DEFAULT_THREADS)
            job["key"] = run.path.name + ("" if job["threads"] == "1" else f"@{job['threads']}")
            if full:
                job["key"] += "#whole"
            elif whole:
                job["key"] += "#quarter"
            if stop:
                job["stopped_after"] = k  # its schedule reads the total budget
            flag = "--epochs" if run.method == "imitation" else "--units"
            argv = [
                *PY,
                "-m",
                "neurodrive",
                "train",
                "--config",
                str(run.path / "config.yaml"),
                *([] if full or stop else [flag, str(k)]),
                "--runs-dir",
                str(REPRO / "runs"),
                "--datasets-dir",
                str(REPRO / "demos"),
            ]
        job["argv"] = argv
        jobs.append(job)
    return jobs


def estimated_seconds(job: dict[str, Any]) -> float:
    lines = (RUNS / job["stored"] / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    for line in lines:
        m = json.loads(line)
        if m["unit"] == job["units"]:
            return float(m.get("wall_clock_s") or 0.0)
    return 0.0


def made_folder(output: str, root: Path) -> Path | None:
    for line in output.splitlines():
        if line.startswith("run folder: "):
            return Path(line[len("run folder: ") :].strip())
        first = line.split()[0] if line.split() else ""
        if first and (root / first).is_dir():  # nd baseline prints the folder name first
            return root / first
    return None


def _make(job: dict[str, Any]) -> tuple[int, float, str]:
    name = job["key"].replace("#", "-")
    log, threads = REPRO / "logs" / f"train-{name}.log", job.get("threads", "1")
    if "stopped_after" in job:
        return run_until(job["argv"], log, threads, job["stopped_after"])
    return run_logged(job["argv"], log, threads)


def take_later_exams(stored: Path, again: Path, units: int | None) -> list[int]:
    """Examine the retrained run where a study examined the stored one after its training.

    S6's ablation arms train without exams; their study then examines only the chosen checkpoint.
    The retraining does not do that by itself, so the stored card would have no partner. Only for
    a retrained run without any exam card, i.e. one trained without exams. Returns the units."""
    mine, theirs = RunStore.open(again), RunStore.open(stored)
    if mine.exam_units():
        return []
    last = last_unit(again) if units is None else min(units, last_unit(again))
    due = [u for u in theirs.exam_units() if u <= last and u in mine.checkpoint_units()]
    for unit in due:
        network = mine.load_checkpoint(unit)
        ref = {"kind": "checkpoint", "run": mine.path.name, "unit": unit}
        mine.save_exam(unit, run_exam(lambda world, net=network: MLPPolicy(net), ref))
    return due


def retrain(
    fraction: float,
    workers: int,
    only: set[str] | None,
    make: bool,
    limitations: bool = False,
    whole: bool = False,
) -> dict[str, Any]:
    jobs = plan(
        fraction, limitations, whole
    )  # every arm is reported; only the chosen studies are made
    made = made_index()
    folders, timing = made["folders"], made["seconds"]
    todo: dict[str, dict[str, Any]] = {}
    for job in jobs:
        if job["key"] in folders and Path(folders[job["key"]]).is_dir():
            continue
        if only is None or job["study"] in only:
            todo.setdefault(job["key"], job)
    print(
        f"{len(jobs)} arms; {len(todo)} runs to make"
        + ("" if make else " (not made: no --retrain)")
    )
    if make and todo:
        for job in todo.values():
            if job["argv"][3] == "train":
                copy_dependencies(
                    yaml.safe_load(
                        (RUNS / job["stored"] / "config.yaml").read_text(encoding="utf-8")
                    )
                )
        order = sorted(todo.values(), key=estimated_seconds, reverse=True)
        with ThreadPoolExecutor(workers) as pool:
            futures = {pool.submit(_make, job): job for job in order}
            for future in as_completed(futures):
                job = futures[future]
                code, seconds, text = future.result()
                root = REPRO / ("baselines" if job["argv"][3] == "baseline" else "runs")
                folder = made_folder(text, root)
                if code == 0 and folder is not None:
                    folders[job["key"]] = str(folder)
                    timing[job["key"]] = round(seconds, 1)
                    save_made(made)
                print(
                    f"{job['study']} {job['arm']}: exit {code}, {seconds / 60:.1f} min", flush=True
                )
    rows = []
    for job in jobs:
        row = {k: v for k, v in job.items() if k not in ("argv", "key")}
        folder = folders.get(job["key"])
        if folder is None or not Path(folder).is_dir():
            row.update(same=None, note="not made")
        else:
            take_later_exams(RUNS / job["stored"], Path(folder), job.get("stopped_after"))
            result = compare_runs(RUNS / job["stored"], folder, job.get("stopped_after"))
            row.update(result.to_json())
            row["seconds"] = timing.get(job["key"])
            one = folders.get(job["stored"]) if job.get("threads") == "default" else None
            if one is not None and Path(one).is_dir():  # the same arm made on one thread
                other = compare_runs(RUNS / job["stored"], one)
                row["one_thread"] = {
                    "same": other.same,
                    "differences_total": len(other.differences),
                    "files_differing": sorted({d.file for d in other.differences}),
                    "first": other.differences[0].describe() if other.differences else None,
                }
            if job["units"] and result.units != job["units"]:
                row["same"] = False
                row["differences"] = [f"made {result.units} units, asked for {job['units']}"]
        rows.append(row)
        verdict = {True: "same", False: "DIFFERENT", None: "not made"}[row["same"]]
        print(
            f"{job['study']:>4} {job['arm']:<34} seed {job['seed']!s:>4} units "
            f"{job['units']:>4}/{job['of_units']:<5} {verdict}"
            + ("" if row["same"] is not False else f"  {row['differences'][:1]}")
        )
    summary = {
        "arms": len(rows),
        "same": sum(r["same"] is True for r in rows),
        "different": sum(r["same"] is False for r in rows),
        "not_made": sum(r["same"] is None for r in rows),
        "numbers": sum(r.get("numbers", 0) for r in rows),
        "files": sum(r.get("files", 0) for r in rows),
        "npz_bytes": sum(r.get("npz_bytes", 0) for r in rows),
        "training_seconds": round(sum(timing.get(k, 0.0) for k in {job["key"] for job in jobs}), 1),
    }
    return {"fraction": fraction, "runs": rows, "summary": summary}


# ── main ────────────────────────────────────────────────────────────────────────────────────


def limitations(args: argparse.Namespace, only: set[str] | None) -> bool:
    """The parts asked for, on the limitations phases' studies, into their own results file."""
    results, ok = load_results(LIMITATIONS_FILE), True
    if args.retrain or args.whole:
        for part, chosen in (("retrain", args.retrain), ("whole", args.whole)):
            if not chosen:
                continue
            made = retrain(args.fraction, args.workers, only, True, True, part == "whole")
            results[part], s = made, made["summary"]
            print(f"{part}: {s}")
            ok &= s["different"] == 0 and s["not_made"] == 0
            save_results(results, LIMITATIONS_FILE)
    if args.analyses:
        done = run_limitation_analyses(args.workers, only)
        kept = {a["command"]: a for a in results.get("analyses", [])}
        kept.update({a["command"]: a for a in done})
        results["analyses"] = [kept[c] for c in sorted(kept)]
        ok &= all(a["same"] for a in done)
        save_results(results, LIMITATIONS_FILE)
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inputs", action="store_true", help="tracks, roads and datasets again")
    parser.add_argument("--analyses", action="store_true", help="every study's analysis again")
    parser.add_argument(
        "--recompare", action="store_true", help="judge the analyses already run again, anew"
    )
    parser.add_argument("--retrain", action="store_true", help="train the sample again")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--fraction", type=float, default=0.25, help="share of units to retrain")
    parser.add_argument(
        "--studies", default=None, help="only these, e.g. S6,S9 (analyses: S1-S12, FINAL)"
    )
    parser.add_argument(
        "--limitations", action="store_true", help="the limitations phases' studies (L12.14)"
    )
    parser.add_argument(
        "--whole", action="store_true", help="L12.10's sample: whole runs, and other seeds"
    )
    args = parser.parse_args()
    only = None if args.studies is None else set(args.studies.split(","))
    REPRO.mkdir(parents=True, exist_ok=True)
    if args.limitations or args.whole:
        sys.exit(0 if limitations(args, only) else 1)
    results = load_results()
    ok = True
    if args.inputs:
        results["inputs"] = check_inputs()
        ok &= results["inputs"]["same"]
        save_results(results)
    if args.analyses:
        done = run_analyses(args.workers, only)
        kept = {a["study"]: a for a in results.get("analyses", [])}
        kept.update({a["study"]: a for a in done})
        order = [name for name, _, _ in ANALYSES]
        results["analyses"] = [kept[n] for n in order if n in kept]
        ok &= all(a["same"] for a in done)
        save_results(results)
    elif args.recompare:
        recompare(results.get("analyses", []))
        ok &= all(a["same"] for a in results.get("analyses", []))
        save_results(results)
    if args.retrain or not (args.inputs or args.analyses or args.recompare):
        results["retrain"] = retrain(args.fraction, args.workers, only, args.retrain)
        s = results["retrain"]["summary"]
        print(
            f"retrained arms: {s['same']} same, {s['different']} different, "
            f"{s['not_made']} not made, of {s['arms']}; {s['numbers']:,} numbers and "
            f"{s['npz_bytes'] / 1e6:.0f} MB of arrays compared"
        )
        ok &= s["different"] == 0 and s["not_made"] == 0
        save_results(results)
    print(f"results: {RESULTS_FILE.relative_to(ROOT).as_posix()}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
