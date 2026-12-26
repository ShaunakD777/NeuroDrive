"""Study S9b: changes to PPO, each tested against Study S9's stored runs with the same seeds.

Part 1 (limitation L10.1a, ADR-133): does shrinking the policy's noise toward the end of training
make the Driving Exam's noise-free driver the driver PPO practised with?

Run from the repository root:

    uv run python scripts/study_s9b.py --dry-check                    # 3 updates against S9
    uv run python scripts/study_s9b.py --train --only-train --workers 10   # make the runs (~1 h)
    uv run python scripts/study_s9b.py                                # analyse them (numbers)
    uv run --with matplotlib python scripts/study_s9b.py --figures    # also draw the figures
    uv run --with matplotlib python scripts/study_s9b.py --only-figures   # redraw from the JSON

Design and predictions: the L10.1a Brief and docs/studies/S9b.md, written and committed with this
script before any S9b run.

Part 1 has one arm, ``shrink``: S9's ``default`` config (configs/ppo.yaml, 10 M environment steps,
seeds 10-19) with ``policy.shrink`` = {start 0.5, end 0.9, final_std 0.01}, so the ceiling on each
learned sigma is 1 until half the budget, falls geometrically to 0.01 at 90 % and stays there. Runs
carry ``"study": "S9b"`` and the tag ``s9b-shrink-s<seed>``. Each is paired with S9's stored
``default`` run of the same seed (its **twin**): the same first network and generators, so every
update before the shrink starts must equal the twin's, bit for bit (checked).

Per run, at the last checkpoint and at the checkpoint S9's rule picks (highest T, then training
progress, then the earliest): the exam's numbers, and the checkpoint driven again **with its own
sigma**, the exam's 50 starts, 5 seeded repeats, by S9's own ``NoisyDriver`` and generator rule
(``scripts/study_s9.py``, reused unchanged), so the twins' noisy numbers are S9's stored ones (one
twin is driven again to check that). Paired differences: median and bootstrap 95 % interval,
10 000 resamples, seed 2026, as S9. Numbers go to docs/studies/S9b_results.json under ``part1``
(the same bytes on every analysis of the same runs), pictures to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import Future, ProcessPoolExecutor  # noqa: E402
from contextlib import closing  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

from neurodrive.experiment.config import parse_config, resolved  # noqa: E402
from neurodrive.experiment.db import DB_NAME, connect, run_folders, runs_of_study  # noqa: E402
from neurodrive.experiment.reproduce import (  # noqa: E402
    EXAM_IGNORED,
    TIMING_KEYS,
    first_difference,
)
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    train_ppo_run,
)
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.rl.reinforce import std_range  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S9b_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"

STUDY = "S9b"
TWIN_STUDY = "S9"
SEEDS = tuple(range(10, 20))  # S9's
SHRINK = {"start": 0.5, "end": 0.9, "final_std": 0.01}
# part -> arm -> its one change from its S9 twin arm (dotted keys) and the twin arm
PARTS: dict[str, dict[str, dict[str, Any]]] = {
    "part1": {"shrink": {"changes": {"policy.shrink": SHRINK}, "twin": "default"}},
}
ARMS = {arm: spec for part in PARTS.values() for arm, spec in part.items()}
ALLOWED_CONFIG_DIFFERENCES = {"tag", "policy.shrink"}  # besides each arm's own changes
S1_GAP = 0.1  # S1: |T exam - T noisy| at most this ...
S1_SEEDS = 9  # ... in at least this many of the 10 seeds
RECHECK_SEED = 10  # the twin driven again with noise, to check S9's stored numbers

PREDICTIONS = {
    "part1": {
        "S1": "At the last checkpoint the exam's T and the noisy driver's T differ by at most 0.1 "
        "in at least 9 of 10 seeds (S9 default: median 0.00 against 0.89).",
        "S2": "The exam's T at the last checkpoint is higher than the twin's: median paired "
        "difference above 0, interval above 0.",
        "S3": "The noisy driver's T at the last checkpoint is not clearly lower than the twin's "
        "(the interval reaches 0 or above): shrinking costs the practised driver nothing.",
        "failure": "The seed whose shrink run has the lowest exam T at the last checkpoint (ties: "
        "the lowest training progress, then the lowest seed): its first failed exam drive on the "
        "training loop, beside the twin's mean driver and the noisy driver from the same start.",
    }
}


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path (scripts/ is not a package): S9's
    records, noisy driver and statistics, and S7's helpers, reused unchanged."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered under its own name, so worker processes can unpickle its functions (S9's noisy
    # drive job) by importing it from this folder, which is on their path too.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def tag_of(arm: str, seed: int) -> str:
    return f"s9b-{arm}-s{seed}"


def arm_of(tag: str) -> str | None:
    for arm in ARMS:
        prefix = f"s9b-{arm}-s"
        if tag.startswith(prefix) and tag[len(prefix) :].isdigit():
            return arm
    return None


def study_config(arm: str, seed: int):
    """``arm``'s config for ``seed``: its S9 twin arm's config (S9's own ``study_config``) with
    exactly the arm's changes, tagged as :func:`tag_of` says."""
    data = resolved(script("study_s9").study_config(ARMS[arm]["twin"], seed))
    for key, value in ARMS[arm]["changes"].items():
        section, last = key.split(".")
        data[section][last] = value
    return parse_config(data, seed=seed, tag=tag_of(arm, seed))


def _flat(data: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(data, dict):
        out: dict[str, Any] = {}
        for k, v in data.items():
            out.update(_flat(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: data}


def config_differences(ours: dict[str, Any], twin: dict[str, Any]) -> list[str]:
    """The dotted keys where two configs differ; a key one side lacks counts as null there, as
    the config reads it (S9's folders predate ``pretrained``, task 11.2, which defaults to null)."""
    a, b = _flat(ours), _flat(twin)
    keys = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    return sorted({k if not k.startswith("policy.shrink.") else "policy.shrink" for k in keys})


# ── finding the runs ────────────────────────────────────────────────────────────────────────


def study_runs(runs_dir: Path, study: str) -> dict[str, list[tuple[str, Path]]]:
    """Every run folder of ``study`` in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == study:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def twins(runs_dir: Path, arm: str) -> dict[int, Path]:
    """S9's completed runs of ``arm``'s twin arm, one per seed."""
    found = study_runs(runs_dir, TWIN_STUDY)
    s9 = script("study_s9")
    out = {}
    for seed in SEEDS:
        done = [p for s, p in found.get(s9.tag_of(ARMS[arm]["twin"], seed), []) if s == "completed"]
        if len(done) != 1:
            raise SystemExit(f"S9b needs exactly one completed S9 twin for {arm}, seed {seed}")
        out[seed] = done[0]
    return out


def ours(runs_dir: Path, arm: str) -> dict[int, Path]:
    """S9b's completed runs of ``arm``, one per seed."""
    found = study_runs(runs_dir, STUDY)
    out = {}
    for seed in SEEDS:
        runs = found.get(tag_of(arm, seed), [])
        if len(runs) != 1 or runs[0][0] != "completed":
            raise SystemExit(f"S9b needs exactly one completed {arm} run for seed {seed} (--train)")
        out[seed] = runs[0][1]
    return out


def check_configs(runs_dir: Path, arms: tuple[str, ...]) -> dict[str, Any]:
    """Each arm's config against its twin's stored config.yaml: only the allowed keys differ."""
    out = {}
    for arm in arms:
        allowed = ALLOWED_CONFIG_DIFFERENCES | set(ARMS[arm]["changes"])
        for seed, path in twins(runs_dir, arm).items():
            got = config_differences(
                resolved(study_config(arm, seed)), RunStore.open(path).read_config()
            )
            if not set(got) <= allowed:
                raise SystemExit(f"{arm} seed {seed} differs from its twin in {got}")
            out[f"{arm}-s{seed}"] = got
    return out


# ── training ────────────────────────────────────────────────────────────────────────────────


def _train_job(job: tuple[str, int, str, str]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, runs_dir = job
    runs = study_runs(Path(runs_dir), STUDY).get(tag_of(arm, seed), [])
    unfinished = [p for s, p in runs if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config()), store)
    else:
        meta = {"sweep": sweep_id, "study": STUDY}
        store = train_ppo_run(study_config(arm, seed), runs_dir, extra_meta=meta).store
    metrics = store.read_metrics()
    last = metrics[-1]
    print(
        f"{datetime.now():%H:%M:%S} {arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, finished {last['finished_share']:.2f}, "
        f"sigma {last['std']}, {last['wall_clock_s'] / 60:.1f} min training",
        flush=True,
    )
    return store.path.name


def _failed(job: tuple[str, int, str, str], future: Future[str]) -> bool:
    error = future.exception()
    if error is not None:
        print(f"FAILED {job[0]} seed {job[1]}: {error!r}", flush=True)
    return error is not None


def train(runs_dir: Path, workers: int, arms: tuple[str, ...]) -> None:
    """Make the missing runs (and finish killed ones), several processes side by side."""
    check_configs(runs_dir, arms)
    found = study_runs(runs_dir, STUDY)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = [
        (arm, seed, f"{when}-ppo-s9b-{arm}", str(runs_dir))
        for seed in SEEDS
        for arm in arms
        if not any(s == "completed" for s, _ in found.get(tag_of(arm, seed), []))
    ]
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs to make with {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        trained = [(job, pool.submit(_train_job, job)) for job in jobs]
        failed = [job for job, future in trained if _failed(job, future)]
    if failed:
        raise SystemExit(f"{len(failed)} runs failed; run --train again to finish them")
    print(f"{datetime.now():%H:%M:%S} training done", flush=True)


def dry_check(runs_dir: Path, updates: int = 3) -> None:
    """Before any run: the shrink arm's learner for seed 10, ``updates`` updates, against the
    first lines of its twin's metrics (every key the learner writes, sigma's range left out)."""
    seed = SEEDS[0]
    twin = RunStore.open(twins(runs_dir, "shrink")[seed]).read_metrics()[:updates]
    learner = learner_from_config(resolved(study_config("shrink", seed)))
    for line in twin:
        got = learner.train_unit().metrics
        rng = got.pop("std_range")
        shared = {k: line[k] for k in got if k in line}
        found = first_difference(shared, got)
        if found is not None or set(got) - set(line):
            raise SystemExit(f"update {line['unit']} differs from the twin: {found}")
        print(f"update {line['unit']}: equal to the twin ({len(shared)} numbers), range {rng}")


# ── the twin check ──────────────────────────────────────────────────────────────────────────


def _lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _unit_of(path: Path) -> int:
    return int(path.stem.split("_")[1])


def shrink_start_unit(metrics: list[dict[str, Any]], budget: int, start: float) -> int:
    """K: the last update whose range was the fixed one, p = E before it / budget <= start."""
    before = 0
    k = 0
    for line in metrics:
        if before / budget > start:
            break
        k = line["unit"]
        before = line["env_steps_total"]
    return k


def twin_check(path: Path, twin: Path, budget: int, start: float) -> dict[str, Any]:
    """Every file of updates 1..K (K from :func:`shrink_start_unit`) of the run against its twin:
    metrics lines (clock fields and ``std_range`` left out), checkpoints and critic arrays
    byte for byte, exam cards (the run's own id left out), episode lines."""
    mine, other = RunStore.open(path), RunStore.open(twin)
    metrics = mine.read_metrics()
    k = shrink_start_unit(metrics, budget, start)
    drop = TIMING_KEYS | {"std_range"}
    differences: list[str] = []
    a = [{x: v for x, v in m.items() if x not in drop} for m in metrics if m["unit"] <= k]
    b = [
        {x: v for x, v in m.items() if x not in drop}
        for m in other.read_metrics()
        if m["unit"] <= k
    ]
    if len(a) != len(b):
        differences.append(f"metrics lines {len(a)} against {len(b)}")
    for x, y in zip(a, b, strict=False):
        found = first_difference(y, x)
        if found is not None:
            differences.append(f"metrics unit {y['unit']} {found}")
    counted = {"metrics": len(a), "checkpoints": 0, "exams": 0, "critic": 0}
    for folder, key in (
        ("checkpoints", "checkpoints"),
        ("exams", "exams"),
        ("extra/critic", "critic"),
    ):
        files = {_unit_of(p): p for p in (path / folder).glob("unit_*") if _unit_of(p) <= k}
        theirs = {_unit_of(p): p for p in (twin / folder).glob("unit_*") if _unit_of(p) <= k}
        if set(files) != set(theirs):
            differences.append(f"{folder}: units {sorted(set(files) ^ set(theirs))} in one only")
        for unit in sorted(set(files) & set(theirs)):
            counted[key] += 1
            if files[unit].suffix == ".json":
                x = json.loads(files[unit].read_text(encoding="utf-8"))
                y = json.loads(theirs[unit].read_text(encoding="utf-8"))
                for steps in EXAM_IGNORED:
                    x[steps[0]].pop(steps[1], None)
                    y[steps[0]].pop(steps[1], None)
                found = first_difference(y, x)
                if found is not None:
                    differences.append(f"{folder} unit {unit} {found}")
            elif files[unit].read_bytes() != theirs[unit].read_bytes():
                differences.append(f"{folder} unit {unit}: bytes differ")
    episodes = [e for e in _lines(path / "extra" / "episodes.jsonl") if e["unit"] <= k]
    their_episodes = [e for e in _lines(twin / "extra" / "episodes.jsonl") if e["unit"] <= k]
    if episodes != their_episodes:
        differences.append("extra/episodes.jsonl differs")
    after = [m for m in metrics if m["unit"] == k + 1]
    return {
        "twin": twin.name,
        "last_equal_unit": k,
        "E_at_last_equal_unit": next(m["env_steps_total"] for m in metrics if m["unit"] == k),
        "first_shrunk_range": after[0].get("std_range") if after else None,
        "compared": counted,
        "same": not differences,
        "differences": differences[:5],
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def twin_records(runs_dir: Path, arm: str) -> list[dict[str, Any]]:
    """The twins' S9 records (per_seed of S9_results.json), as S9 stored them."""
    stored = json.loads((ROOT / "docs" / "studies" / "S9_results.json").read_text("utf-8"))
    rows = {r["seed"]: r for r in stored["per_seed"][ARMS[arm]["twin"]]}
    by_seed = twins(runs_dir, arm)
    out = []
    for seed in SEEDS:
        row = rows[seed]
        if row["run_id"] != by_seed[seed].name:
            raise SystemExit(f"S9_results.json names {row['run_id']} for seed {seed}")
        for key in ("x_lap", "e_fin"):  # JSON wrote "never" as null
            row[key] = math.inf if row[key] is None else row[key]
        out.append(row)
    return out


def twin_summary(twin_arm: str) -> dict[str, Any]:
    """The twin arm's medians and IQRs as S9 stored them (its per-seed rows leave out the
    clock fields ``arm_summary`` also reads)."""
    stored = json.loads((ROOT / "docs" / "studies" / "S9_results.json").read_text("utf-8"))
    return stored["arms"][twin_arm]


def recheck_twin(runs_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    """Drive one twin's last checkpoint with its noise again: it must give S9's stored numbers."""
    s9 = script("study_s9")
    job = (str(runs_dir), row["run_id"], row["seed"], row["last"]["unit"], row["last"]["std"])
    again = s9._drive_job(job)["noisy"]
    stored = row["last"]["noisy"]
    keys = ("T", "P", "C", "L", "repeats")
    found = first_difference({k: stored[k] for k in keys}, {k: again[k] for k in keys})
    return {"run_id": row["run_id"], "unit": row["last"]["unit"], "same": found is None}


def failure(runs_dir: Path, rows: list[dict[str, Any]], twin_rows: list[dict]) -> dict[str, Any]:
    """The pre-stated failure: the seed with the lowest exam T at the last checkpoint (ties: the
    lowest training progress, then the lowest seed), its first failed drive on the training
    loop, and the twin's and the noisy driver's drives from that start."""
    s9, follow = script("study_s9"), script("study_s7_followup")
    pick = min(rows, key=lambda r: (r["last"]["T"], r["last"]["training_progress"], r["seed"]))
    twin = next(t for t in twin_rows if t["seed"] == pick["seed"])
    unit, name = pick["last"]["unit"], s9.TRAINING_TRACK
    card = s9.read_exam_card(RunStore.open(runs_dir / pick["run_id"]), unit)
    episodes = next(t for t in card["tracks"] if t["track"] == name)["episodes"]
    failed = [e for e in episodes if not e["completed"]]
    out: dict[str, Any] = {
        "rule": "lowest exam T at the last checkpoint, then training progress, then seed",
        "seed": pick["seed"],
        "run_id": pick["run_id"],
        "unit": unit,
        "T": pick["last"]["T"],
        "T_noisy": pick["last"]["noisy"]["T"],
        "std": pick["last"]["std"],
    }
    if not failed:
        return {**out, "failed_drive": None}
    first = failed[0]
    car = first["start_index"]
    twin_card = s9.read_exam_card(RunStore.open(runs_dir / twin["run_id"]), twin["last"]["unit"])
    twin_ep = next(t for t in twin_card["tracks"] if t["track"] == name)["episodes"][car]
    drives = s9.failure_drives(
        runs_dir, pick["run_id"], unit, pick["last"]["std"], pick["seed"], name, car
    )

    def short(e: dict[str, Any]) -> dict[str, Any]:
        return {k: e[k] for k in ("status", "steps", "progress_frac", "end_s_m")}

    return {
        **out,
        "failed_drive": {
            "start_index": car,
            "start_s0_m": round(float(first["start_s0_m"]), 1),
            "start_lateral_m": first["start_lateral_m"],
            "exam": short(first),
            "where": follow.where_on_track(s9.load_track(name), float(first["end_s_m"])),
            "same_as_the_card": drives["mean"]["episode"]["status"] == first["status"]
            and drives["mean"]["episode"]["steps"] == first["steps"],
            "noisy_repeat_0": {
                k: drives["noisy"]["episode"][k] for k in ("status", "steps", "progress_frac")
            },
            "twin_exam": short(twin_ep),
        },
    }


def judge(rows: list[dict[str, Any]], twin_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """S1-S3, and the descriptive paired differences, shrink - twin."""
    s9 = script("study_s9")
    gaps = [abs(r["last"]["T"] - r["last"]["noisy"]["T"]) for r in rows]
    close = sum(g <= S1_GAP + 1e-12 for g in gaps)
    t_exam = s9.paired(s9.measure(rows, "T_exam"), s9.measure(twin_rows, "T_exam"))
    t_noisy = s9.paired(s9.measure(rows, "T_noisy"), s9.measure(twin_rows, "T_noisy"))
    hypotheses = {
        "S1": {
            "compares": "|T exam - T noisy| at the last checkpoint, per seed",
            "per_seed": gaps,
            "seeds_within": close,
            "needed": S1_SEEDS,
            "supported": close >= S1_SEEDS,
        },
        "S2": {
            "compares": "paired T_exam: shrink - twin",
            **t_exam,
            "supported": t_exam["ci"] is not None and t_exam["ci"][0] > 0,
        },
        "S3": {
            "compares": "paired T_noisy: shrink - twin; holds unless the interval is below 0",
            **t_noisy,
            "supported": t_noisy["ci"] is not None and t_noisy["ci"][1] >= 0,
        },
    }
    descriptive = {
        name: s9.paired(s9.measure(rows, name), s9.measure(twin_rows, name))
        for name in ("P_exam", "P_noisy", "P_rule", "L_noisy", "log10_e_lap", "log10_e_fin")
    }
    rule_t = [r["rule"]["T"] for r in rows], [r["rule"]["T"] for r in twin_rows]
    descriptive["T_rule"] = s9.paired(*rule_t)
    return {"hypotheses": hypotheses, "descriptive": descriptive}


def database_check(runs_dir: Path, ids: list[str]) -> dict[str, Any]:
    with closing(connect(runs_dir / DB_NAME)) as db:
        listed = sorted(runs_of_study(db, STUDY))
    return {"listed": len(listed), "folders": len(ids), "same": listed == sorted(ids)}


def analyse_part1(runs_dir: Path, workers: int) -> dict[str, Any]:
    s7, s9 = script("study_s7"), script("study_s9")
    arm = "shrink"
    budget = s9.BUDGET_STEPS
    paths, twin_paths = ours(runs_dir, arm), twins(runs_dir, arm)
    configs = check_configs(runs_dir, (arm,))
    checks = {
        seed: twin_check(paths[seed], twin_paths[seed], budget, SHRINK["start"]) for seed in SEEDS
    }
    rows = [s9.run_record(paths[s]) for s in SEEDS]
    s9.add_drives(runs_dir, {arm: rows}, workers)
    twin_rows = twin_records(runs_dir, arm)
    recheck = recheck_twin(runs_dir, next(r for r in twin_rows if r["seed"] == RECHECK_SEED))
    for r in rows:
        metrics = RunStore.open(paths[r["seed"]]).read_metrics()
        r["sigma_path"] = [
            {"unit": m["unit"], "E": m["env_steps_total"], "std": m["std"], "range": m["std_range"]}
            for m in metrics[:: max(1, len(metrics) // 40)] + metrics[-1:]
        ]
    hidden = ("series", "git_commit", "git_dirty", "exam_wall_clock_s")
    judged = judge(rows, twin_rows)
    commits = sorted({(r["git_commit"], r["git_dirty"]) for r in rows})
    ids = sorted(r["run_id"] for r in rows)
    return s7._finite(
        {
            "design": {
                "arm": arm,
                "changes": ARMS[arm]["changes"],
                "twin": {"study": TWIN_STUDY, "arm": ARMS[arm]["twin"]},
                "seeds": list(SEEDS),
                "budget_env_steps": budget,
                "ceiling_at": {
                    str(p): std_range(0.05, 1.0, _shrink_settings(), p)[1]
                    for p in (0.5, 0.6, 0.7, 0.8, 0.9)
                },
                "noise": {"repeats": s9.NOISE_REPEATS, "starts": 50, "sigma": "the checkpoint's"},
                "bootstrap": {"resamples": 10_000, "seed": s9.BOOTSTRAP_SEED},
            },
            "predictions": PREDICTIONS["part1"],
            "checks": {
                "configs": configs,
                "twins_equal_before_the_shrink": {str(s): c for s, c in checks.items()},
                "all_twins_equal": all(c["same"] for c in checks.values()),
                "twin_noisy_drives_again": recheck,
                "database": database_check(runs_dir, ids),
            },
            **judged,
            "arms": {arm: s9.arm_summary(rows), "twin": twin_summary(ARMS[arm]["twin"])},
            "per_seed": {
                arm: [{k: v for k, v in r.items() if k not in hidden} for r in rows],
            },
            "failure": failure(runs_dir, rows, twin_rows),
            "run_ids": ids,
            "twin_run_ids": sorted(r["run_id"] for r in twin_rows),
            "made_from": [{"git_commit": c and c[:7], "git_dirty": d} for c, d in commits],
        }
    )


def _shrink_settings():
    from neurodrive.learn.rl.reinforce import NoiseShrink

    return NoiseShrink(**SHRINK, budget_env_steps=script("study_s9").BUDGET_STEPS)


def write_results(part: str, numbers: dict[str, Any]) -> dict[str, Any]:
    """Put ``part``'s numbers into S9b_results.json, keeping the other parts."""
    made = json.loads(RESULTS_FILE.read_text("utf-8")) if RESULTS_FILE.exists() else {}
    made = {**made, "study": STUDY, part: numbers}
    text = json.dumps(made, indent=1, sort_keys=True) + "\n"
    RESULTS_FILE.write_text(text, encoding="utf-8", newline="\n")  # the committed bytes
    return made


def print_part1(numbers: dict[str, Any]) -> None:
    checks = numbers["checks"]
    print(f"twins equal before the shrink: {checks['all_twins_equal']}")
    for seed, c in checks["twins_equal_before_the_shrink"].items():
        print(
            f"  seed {seed}: up to unit {c['last_equal_unit']} ({c['compared']}) same {c['same']}"
        )
    print(f"twin's noisy drives again: {checks['twin_noisy_drives_again']}")
    for name, h in numbers["hypotheses"].items():
        est = h.get("estimate", h.get("seeds_within"))
        print(f"{name}: {h['compares']}: {est} {h.get('ci', '')} -> supported {h['supported']}")
    for name, d in numbers["descriptive"].items():
        print(f"  {name}: {d['estimate']} {d['ci']} ({d['pairs']} pairs)")
    f = numbers["failure"]
    print(f"failure: seed {f['seed']} unit {f['unit']} T {f['T']} noisy {f['T_noisy']}")


# ── figures ─────────────────────────────────────────────────────────────────────────────────


def draw_part1(made: dict[str, Any], out: Path) -> None:
    """S9b_shrink.png: every seed's exam T and noisy T, twin and shrink; S9b_sigma.png: sigma
    against the ceiling over the run, one line per seed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_style = script("study_s9_figures")
    ink, ink_2, muted, ppo = fig_style.INK, fig_style.INK_2, fig_style.MUTED, fig_style.PPO
    numbers = made["part1"]
    s9 = json.loads((ROOT / "docs" / "studies" / "S9_results.json").read_text("utf-8"))
    twin_rows = {r["seed"]: r for r in s9["per_seed"]["default"]}
    rows = numbers["per_seed"]["shrink"]
    names = [f"seed {r['seed']}" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (title, which) in zip(
        axes, (("S9 default (twin)", "twin"), ("with the shrinking noise", "shrink")), strict=True
    ):
        for i, r in enumerate(rows):
            row = twin_rows[r["seed"]] if which == "twin" else r
            y = len(rows) - 1 - i
            exam, noisy = row["last"]["T"], row["last"]["noisy"]["T"]
            ax.plot([exam, noisy], [y, y], color=muted, linewidth=2, zorder=2)
            ax.scatter(
                noisy, y, s=46, color=ppo, edgecolor="white", linewidth=1.2, zorder=3,
                label="with its own noise" if i == 0 else None,
            )  # fmt: skip
            ax.scatter(
                exam, y, s=46, color="white", edgecolor=ink, linewidth=1.5, zorder=4,
                label="Driving Exam (no noise)" if i == 0 else None,
            )  # fmt: skip
        ax.set_xlim(-0.04, 1.04)
        fig_style._rows(ax, names, title, "share of training-loop drives finished, T")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower right", ncols=2, fontsize=8)
    note = "Last checkpoint. Noise: 5 seeded repeats. A ring alone: both drivers have the same T."
    fig.text(0.01, 0.02, note, color=ink_2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "S9b_shrink.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for r in rows:
        path = r["sigma_path"]
        e = [p["E"] / 1e6 for p in path]
        ax.plot(e, [p["std"][1] for p in path], color=ppo, linewidth=1, alpha=0.6)
        ax.plot(e, [p["std"][0] for p in path], color=muted, linewidth=1, alpha=0.8)
    path = rows[0]["sigma_path"]
    ax.plot(
        [p["E"] / 1e6 for p in path], [p["range"][1] for p in path], color=ink, linewidth=1.6,
        linestyle="--", label="ceiling",
    )  # fmt: skip
    ax.plot([], [], color=ppo, label="throttle σ, per seed")
    ax.plot([], [], color=muted, label="steering σ, per seed")
    ax.set_yscale("log")
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("σ")
    ax.grid(color=fig_style.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("The learned noise under the shrinking ceiling", loc="left", color=ink)
    fig.tight_layout()
    fig.savefig(out / "S9b_sigma.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", default="part1", choices=sorted(PARTS))
    parser.add_argument("--dry-check", action="store_true", help="3 updates against the twin")
    parser.add_argument("--train", action="store_true", help="make the missing runs first")
    parser.add_argument("--only-train", action="store_true", help="skip the analysis")
    parser.add_argument("--workers", type=int, default=10, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the JSON")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.dry_check:
        dry_check(runs_dir)
        return
    if args.train:
        train(runs_dir, args.workers, tuple(PARTS[args.part]))
    if args.only_train:
        return
    if args.only_figures:
        made = json.loads(RESULTS_FILE.read_text("utf-8"))
    else:
        numbers = analyse_part1(runs_dir, args.workers)
        made = write_results(args.part, numbers)
        print_part1(numbers)
    if args.figures or args.only_figures:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        draw_part1(made, FIGURES_DIR)


if __name__ == "__main__":
    main()
