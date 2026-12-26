"""Study S8e: NEAT's species settings tuned, 150 genomes among the candidates (limitation L9.2).

Run from the repository root, after Study S8c:

    uv run python scripts/study_s8e.py --tune --workers 11      # 40 tuning runs, validated
    uv run python scripts/study_s8e.py --confirm --workers 11   # the winner at 40 M, its drives
    uv run python scripts/study_s8e.py                          # only analyse

Design and predictions: limitation L9.2's Brief and docs/studies/S8e.md, written before any S8e
run.

**Tuning.** Eight settings, one factor at a time, each S13's ten-road NEAT config (seed 20's,
with only the seed changed) with the setting's changes, 10 M environment steps, seeds 40-44 (no
study used them for NEAT). Each run's network is picked by the validation rule under the equal
schedule; a setting's score is the median V of its five picks. The winner is the setting with
the highest score, but only if it beats the default's by at least 0.03; otherwise the default
stays. Ties: the earlier setting in ``SETTINGS``.

**Confirmation.** If a setting other than the default wins, it is trained at 40 M on seeds 20-29
from the S13 twins (S8c's ``neat`` recipe with the winner's changes) and compared, paired by
seed, with S8c's ``neat`` runs on Q (40 test roads), with C (23 circuits) beside it.

Numbers go to docs/studies/S8e_results.json.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.experiment.compare import run_series, select_checkpoint  # noqa: E402
from neurodrive.experiment.config import parse_config  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume, train_neat_run  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S8e_results.json"
TUNED_CONFIG = ROOT / "configs" / "neat_tuned.yaml"
STUDY = "S8e"
TUNE_SEEDS = tuple(range(40, 45))
CONFIRM_SEEDS = tuple(range(20, 30))
TUNE_STEPS = 10_000_000
CONFIRM_STEPS = 40_000_000
MARGIN = 0.03  # a setting replaces the default only with a median V this much higher
FLOOR, HIGH = 0.3, 2.7  # N1: the threshold reaches the floor and later at least 90 % of 3.0
SETTINGS: dict[str, dict[str, Any]] = {
    "default": {},
    "target5": {"speciation.target_species": 5},
    "target20": {"speciation.target_species": 20},
    "step01": {"speciation.threshold_step": 0.1},
    "fixed1": {"speciation.target_species": None, "speciation.threshold": 1.0},
    "norm0": {"speciation.normalise_from": 0},
    "n150": {"population.size": 150},
    "n150_target20": {"population.size": 150, "speciation.target_species": 20},
}


@cache
def script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s8c() -> ModuleType:
    return script("study_s8c")


def _validate_job(job: tuple[str, int]) -> str:
    """S8c's validation job (a module-level function, so a worker process can find it by name)."""
    return s8c()._validate_job(job)


def _drive_job(job: tuple[str, str, str, int]) -> str:
    """S8c's test-drive job, into S8c's cache (module-level, as above)."""
    return s8c()._drive_job(job)


def tag_of(stage: str, setting: str, seed: int) -> str:
    return f"s8e-tune-{setting}-s{seed}" if stage == "tune" else f"s8e-{setting}-s{seed}"


def config_of(twin: dict[str, Any], stage: str, setting: str, seed: int) -> dict[str, Any]:
    """The S13 twin's config with only the seed, the tag, the budget and the setting changed."""
    if twin.get("method") != "neat":
        raise ValueError("the twin must be a NEAT run")
    data = copy.deepcopy(twin)
    data["seed"], data["tag"] = seed, tag_of(stage, setting, seed)
    steps = TUNE_STEPS if stage == "tune" else CONFIRM_STEPS
    data["budget"] = {"units": None, "env_steps": steps, "wall_clock_s": None}
    for key, value in SETTINGS[setting].items():
        s8c()._set(data, key, value)
    allowed = {"seed", "tag", "budget.env_steps", *SETTINGS[setting]}
    extra = s8c().s13().changed_keys(twin, data) - allowed
    if extra:
        raise ValueError(f"the {setting} config changes more than it may: {sorted(extra)}")
    return data


def _train_job(job: tuple[str, str, int, str, dict[str, Any]]) -> str:
    stage, setting, seed, folder, data = job
    runs_dir = Path(folder)
    tag = tag_of(stage, setting, seed)
    unfinished = [p for s, p in s8c().study_runs(runs_dir, STUDY).get(tag, []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config()), store)
    else:
        meta = {"sweep": f"{datetime.now(UTC):%Y%m%d}-s8e-{stage}-{setting}", "study": STUDY}
        store = train_neat_run(parse_config(data, source=tag), runs_dir, extra_meta=meta).store
    return f"{tag}: {store.path.name}, {len(store.read_metrics())} units"


def train(runs_dir: Path, workers: int, stage: str, settings: list[str]) -> None:
    twins = s8c().twins(runs_dir)["neat"]
    found = s8c().study_runs(runs_dir, STUDY)
    seeds = TUNE_SEEDS if stage == "tune" else CONFIRM_SEEDS
    jobs = []
    for setting in settings:
        for seed in seeds:
            if any(s == "completed" for s, _ in found.get(tag_of(stage, setting, seed), [])):
                continue
            twin = RunStore.open(twins[20 if stage == "tune" else seed]).read_config()
            jobs.append(
                (stage, setting, seed, str(runs_dir), config_of(twin, stage, setting, seed))
            )
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} {stage} runs, {workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): job[0] + job[1] + str(job[2]) for job in jobs}
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} jobs failed; run again to finish them")


def runs_of(runs_dir: Path, stage: str, setting: str) -> dict[int, Path]:
    found = s8c().study_runs(runs_dir, STUDY)
    seeds = TUNE_SEEDS if stage == "tune" else CONFIRM_SEEDS
    out = {}
    for seed in seeds:
        done = [p for s, p in found.get(tag_of(stage, setting, seed), []) if s == "completed"]
        if len(done) != 1:
            raise SystemExit(f"{tag_of(stage, setting, seed)}: {len(done)} completed runs")
        out[seed] = done[0]
    return out


def validate(runs_dir: Path, workers: int, paths: list[Path]) -> None:
    roads = s8c().val.validation_roads()
    jobs = [
        (str(p), u)
        for p in paths
        for u in s8c().to_validate(p)
        if not s8c().val.is_current(RunStore.open(p).load_selection("validation", u), roads)
    ]
    s8c().s11b()._run(jobs, _validate_job, workers, "candidates on the validation roads")


def pick(path: Path) -> dict[str, Any]:
    series = run_series(RunStore.open(path))
    assert series is not None
    c = select_checkpoint(series, "validation", "equal")
    return {"run_id": path.name, "unit": c.unit, "V": c.validation}


def threshold_swing(path: Path) -> dict[str, Any]:
    """N1: does the threshold reach its floor and later climb back to at least HIGH?"""
    t = [m["threshold"] for m in RunStore.open(path).read_metrics()]
    first_floor = next((i for i, v in enumerate(t) if v <= FLOOR + 1e-9), None)
    back = first_floor is not None and any(v >= HIGH for v in t[first_floor:])
    return {"min": min(t), "max": max(t), "swings": bool(back)}


def tuning(runs_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for setting in SETTINGS:
        picks = [pick(p) for p in runs_of(runs_dir, "tune", setting).values()]
        out[setting] = {"median_V": float(np.median([p["V"] for p in picks])), "picks": picks}
    best = max(SETTINGS, key=lambda s: out[s]["median_V"])  # max keeps the first of equals
    if out[best]["median_V"] < out["default"]["median_V"] + MARGIN:
        best = "default"
    swings = [threshold_swing(p) for p in runs_of(runs_dir, "tune", "default").values()]
    return {"settings": out, "winner": best, "default_threshold": swings}


def write_tuned_config(winner: str) -> None:
    """configs/neat_tuned.yaml: configs/neat.yaml with the winner's changes, and a header."""
    text = (ROOT / "configs" / "neat.yaml").read_text(encoding="utf-8")
    import yaml

    data = yaml.safe_load(text)
    for key, value in SETTINGS[winner].items():
        s8c()._set(data, key, value)
    data["tag"] = "tuned"
    head = (
        f"# NEAT with Study S8e's tuned species setting '{winner}' (limitation L9.2): "
        f"{SETTINGS[winner]}.\n# Everything else is configs/neat.yaml's. Train: uv run python "
        "-m neurodrive train --config configs/neat_tuned.yaml\n"
    )
    TUNED_CONFIG.write_text(head + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def analyse(runs_dir: Path) -> dict[str, Any]:
    tune = tuning(runs_dir)
    winner = tune["winner"]
    n1 = sum(s["swings"] for s in tune["default_threshold"])
    made: dict[str, Any] = {
        "study": STUDY,
        "design": {"tune_seeds": list(TUNE_SEEDS), "confirm_seeds": list(CONFIRM_SEEDS)}
        | {"settings": SETTINGS, "margin": MARGIN, "tune_steps": TUNE_STEPS},
        "tuning": tune,
        "hypotheses": {
            "N1": {"default runs whose threshold swings": n1, "holds": n1 >= 4},
            "N2": {"winner": winner, "holds": winner != "default"},
        },
    }
    if winner == "default":
        made["hypotheses"]["N3"] = {"holds": False, "note": "no confirmation: the default won"}
        return made
    shipped = s8c().find_runs(runs_dir)["neat"]
    tuned = runs_of(runs_dir, "confirm", winner)
    rows = []
    for seed in CONFIRM_SEEDS:
        a, b = pick(tuned[seed]), pick(shipped[seed])
        for r in (a, b):
            r["Q"] = s8c().q_of(s8c().test_table(runs_dir, r["run_id"], r["unit"]))
            circuits = s8c()._saved(runs_dir, "circuits", r["run_id"], r["unit"])
            r["C"] = s8c().s11b().circuit_q(circuits)
        rows.append({"seed": seed, "tuned": a, "shipped": b})
    s7 = script("study_s7")
    q = s7.paired([r["tuned"]["Q"] for r in rows], [r["shipped"]["Q"] for r in rows])
    c = s7.paired([r["tuned"]["C"] for r in rows], [r["shipped"]["C"] for r in rows])
    made["confirmation"] = {"per_seed": rows, "Q tuned - shipped": q, "C tuned - shipped": c}
    made["hypotheses"]["N3"] = {"Q tuned - shipped (paired)": q, "holds": bool(q["ci"][0] > 0)}
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--tune", action="store_true", help="train and validate the 40 runs")
    parser.add_argument("--confirm", action="store_true", help="the winner at 40 M, its drives")
    args = parser.parse_args()
    runs_dir = args.runs_dir
    if args.tune:
        train(runs_dir, args.workers, "tune", list(SETTINGS))
        paths = [p for s in SETTINGS for p in runs_of(runs_dir, "tune", s).values()]
        validate(runs_dir, args.workers, paths)
    if args.confirm:
        winner = tuning(runs_dir)["winner"]
        print(f"winner: {winner}", flush=True)
        if winner != "default":
            train(runs_dir, args.workers, "confirm", [winner])
            paths = list(runs_of(runs_dir, "confirm", winner).values())
            validate(runs_dir, args.workers, paths)
            jobs = []
            for p in paths:
                u = pick(p)["unit"]
                for kind in ("test", "circuits"):
                    if s8c().load_drives(runs_dir, kind, p.name, u) is None:
                        jobs.append((str(runs_dir), kind, p.name, u))
            s8c().s11b()._run(jobs, _drive_job, args.workers, "tuned picks to drive")
            write_tuned_config(winner)
    made = s8c()._jsonable(analyse(runs_dir))
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for setting, s in made["tuning"]["settings"].items():
        print(f"{setting:14s} median V {s['median_V']:.3f}")
    for name, h in made["hypotheses"].items():
        print(f"{name}: {'holds' if h['holds'] else 'does not hold'}")


if __name__ == "__main__":
    main()
