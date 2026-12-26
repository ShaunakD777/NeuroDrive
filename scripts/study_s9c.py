"""Study S9c: PPO tuned one setting at a time on the ten training roads (limitation L10.5).

Run from the repository root, after Studies S8c, S13 and S9b parts 1-4:

    uv run python scripts/study_s9c.py --tune --workers 11      # the tuning runs, validated
    uv run python scripts/study_s9c.py --confirm --workers 11   # the winner at 10 M, its drives
    uv run python scripts/study_s9c.py                          # only analyse

Design and predictions: limitation L10.5's Brief and docs/studies/S9c.md, written before any S9c
run.

**Tuning.** Ten one-factor settings of PPO and its critic (``BASE_SETTINGS``, the default among
them), plus each change S9b tested whose main prediction held (``S9B_CANDIDATES``: the shrink if
S2 held, squashing if Q1, the growing crash fine if W4, the finishing bonus with gamma 0.999 if
R3), read from docs/studies/S9b_results.json when the tuning starts. Each is S13's ten-road PPO
config of seed 20 with only the seed, the tag, the budget (10 M environment steps) and the
setting changed, seeds 40-44 (no study used them for PPO). Each run's network is picked by the
validation rule under the equal schedule (ADR-129); a setting's score V is the median of its five
picks' validation scores. The winner is the setting with the highest V, but only if it beats the
default's by at least 0.03; otherwise the default stays. Ties: the earlier setting.

**Confirmation.** If a setting other than the default wins, it is trained at 10 M on seeds 20-29
from the S13 twins (each twin's config with only the tag and the setting changed, so every pair
starts from the same network) and compared, paired by seed, with the twins themselves on Q (40
test roads) and C (23 circuits), both at the validation pick. ``configs/ppo_tuned.yaml`` is
written then.

Numbers go to docs/studies/S9c_results.json.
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
from neurodrive.experiment.runner import learner_from_config, resume, train_ppo_run  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S9c_results.json"
S9B_RESULTS = ROOT / "docs" / "studies" / "S9b_results.json"
TUNED_CONFIG = ROOT / "configs" / "ppo_tuned.yaml"
STUDY = "S9c"
TUNE_SEEDS = tuple(range(40, 45))
CONFIRM_SEEDS = tuple(range(20, 30))
TWIN_SEED = 20  # the tuning runs use S13's seed-20 PPO config with only the seed changed
STEPS = 10_000_000
MARGIN = 0.03  # a setting replaces the default only with a median V this much higher

BASE_SETTINGS: dict[str, dict[str, Any]] = {
    "default": {},
    "lr_1e-4": {"optimizer.learning_rate": 1e-4},
    "lr_1e-3": {"optimizer.learning_rate": 1e-3},
    "min_std_01": {"policy.min_std": 0.1},
    "entropy_0003": {"ppo.entropy_coef": 0.003},
    "lambda_09": {"ppo.gae_lambda": 0.9},
    "lambda_099": {"ppo.gae_lambda": 0.99},
    "clip_01": {"ppo.clip_epsilon": 0.1},
    "epochs_4": {"ppo.epochs": 4},
    "critic_lr_1e-3": {"critic.optimizer.learning_rate": 1e-3},
}
# S9b's changes: (part, the main prediction that must have held, the setting)
S9B_CANDIDATES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "shrink": ("part1", "S2", {"policy.shrink": {"start": 0.5, "end": 0.9, "final_std": 0.01}}),
    "squash": ("part2", "Q1", {"policy.squash": True}),
    "grow_crash": ("part3", "W4", {"reward.crash_growth": 0.3}),
    "finish_bonus": (
        "part4",
        "R3",
        {"reward.finish_bonus": 1.0, "returns.gamma": 0.999},
    ),
}

PREDICTIONS = {
    "K1": "The default is not the winner: some setting's median V is at least 0.03 above it.",
    "K2": "The winner's Q on the 40 test roads is not clearly below S13's PPO: paired tuned - "
    "S13, the interval reaches 0 or above (S13's PPO is at Q 0.954, near the ceiling).",
    "K3": "The winner's C on the 23 circuits is above S13's PPO (0.663): paired tuned - S13, "
    "interval above 0.",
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


def s9b_candidates() -> dict[str, Any]:
    """Which S9b changes join the tuning: those whose main prediction held, as S9b stored it."""
    if not S9B_RESULTS.exists():
        raise SystemExit("S9b_results.json is missing: run S9b parts 1-4 first")
    stored = json.loads(S9B_RESULTS.read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for name, (part, rule, _) in S9B_CANDIDATES.items():
        if part not in stored:
            raise SystemExit(f"S9b {part} has no results yet: finish it before tuning")
        out[name] = {
            "part": part,
            "prediction": rule,
            "held": bool(stored[part]["hypotheses"][rule]["supported"]),
        }
    return out


def settings() -> dict[str, dict[str, Any]]:
    """Every tuning setting: the ten base ones, then the S9b changes that held, in that order."""
    held = s9b_candidates()
    extra = {name: S9B_CANDIDATES[name][2] for name, h in held.items() if h["held"]}
    return {**BASE_SETTINGS, **extra}


def tag_of(stage: str, setting: str, seed: int) -> str:
    return f"s9c-tune-{setting}-s{seed}" if stage == "tune" else f"s9c-{setting}-s{seed}"


def config_of(twin: dict[str, Any], stage: str, setting: str, seed: int) -> dict[str, Any]:
    """The S13 twin's config with only the seed, the tag, the budget and the setting changed."""
    if twin.get("method") != "ppo":
        raise ValueError("the twin must be a PPO run")
    data = copy.deepcopy(twin)
    data["seed"], data["tag"] = seed, tag_of(stage, setting, seed)
    data["budget"] = {"units": None, "env_steps": STEPS, "wall_clock_s": None}
    changes = settings()[setting]
    for key, value in changes.items():
        s8c()._set(data, key, value)
    allowed = {"seed", "tag", "budget.env_steps", "budget.units", *changes}
    allowed |= {f"{k}.{x}" for k, v in changes.items() if isinstance(v, dict) for x in v}
    extra = s8c().s13().changed_keys(twin, data) - allowed
    if extra:
        raise ValueError(f"the {setting} config changes more than it may: {sorted(extra)}")
    return data


def twins(runs_dir: Path) -> dict[int, Path]:
    """S13's ten-road PPO runs by seed."""
    return dict(s8c().s13().find_runs(runs_dir)["ppo"])


def _train_job(job: tuple[str, str, int, str, dict[str, Any]]) -> str:
    stage, setting, seed, folder, data = job
    runs_dir = Path(folder)
    tag = tag_of(stage, setting, seed)
    unfinished = [p for s, p in s8c().study_runs(runs_dir, STUDY).get(tag, []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config()), store)
    else:
        meta = {"sweep": f"{datetime.now(UTC):%Y%m%d}-s9c-{stage}-{setting}", "study": STUDY}
        store = train_ppo_run(parse_config(data, source=tag), runs_dir, extra_meta=meta).store
    return f"{tag}: {store.path.name}, {len(store.read_metrics())} units"


def train(runs_dir: Path, workers: int, stage: str, names: list[str]) -> None:
    by_seed = twins(runs_dir)
    found = s8c().study_runs(runs_dir, STUDY)
    seeds = TUNE_SEEDS if stage == "tune" else CONFIRM_SEEDS
    jobs = []
    for setting in names:
        for seed in seeds:
            if any(s == "completed" for s, _ in found.get(tag_of(stage, setting, seed), [])):
                continue
            twin = RunStore.open(by_seed[TWIN_SEED if stage == "tune" else seed]).read_config()
            jobs.append(
                (stage, setting, seed, str(runs_dir), config_of(twin, stage, setting, seed))
            )
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} {stage} runs, {workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): job[1] + "-s" + str(job[2]) for job in jobs}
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


def validate(workers: int, paths: list[Path]) -> None:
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


def tuning(runs_dir: Path) -> dict[str, Any]:
    names = settings()
    out: dict[str, Any] = {}
    for setting in names:
        picks = [pick(p) for p in runs_of(runs_dir, "tune", setting).values()]
        out[setting] = {"median_V": float(np.median([p["V"] for p in picks])), "picks": picks}
    best = max(names, key=lambda s: out[s]["median_V"])  # max keeps the first of equals
    if out[best]["median_V"] < out["default"]["median_V"] + MARGIN:
        best = "default"
    return {"settings": out, "winner": best}


def write_tuned_config(winner: str) -> None:
    """configs/ppo_tuned.yaml: configs/ppo.yaml on the ten roads with the winner's changes."""
    import yaml

    data = yaml.safe_load((ROOT / "configs" / "ppo.yaml").read_text(encoding="utf-8"))
    data["environment"]["track"] = None
    data["environment"]["tracks"] = list(
        RunStore.open(twins(ROOT / "runs")[TWIN_SEED]).read_config()["environment"]["tracks"]
    )
    for key, value in settings()[winner].items():
        s8c()._set(data, key, value)
    data["tag"] = "tuned"
    head = (
        f"# PPO on the ten training roads with Study S9c's tuned setting '{winner}' (limitation "
        f"L10.5): {settings()[winner]}.\n# Everything else is configs/ppo.yaml's. Train: uv run "
        "python -m neurodrive train --config configs/ppo_tuned.yaml\n"
    )
    TUNED_CONFIG.write_text(
        head + yaml.safe_dump(data, sort_keys=False), encoding="utf-8", newline="\n"
    )


def confirm_pairs(runs_dir: Path, winner: str) -> list[tuple[Path, Path]]:
    """(tuned run, its S13 twin) per confirmation seed."""
    tuned = runs_of(runs_dir, "confirm", winner)
    by_seed = twins(runs_dir)
    return [(tuned[seed], by_seed[seed]) for seed in CONFIRM_SEEDS]


def analyse(runs_dir: Path) -> dict[str, Any]:
    tune = tuning(runs_dir)
    winner = tune["winner"]
    made: dict[str, Any] = {
        "study": STUDY,
        "design": {
            "tune_seeds": list(TUNE_SEEDS),
            "confirm_seeds": list(CONFIRM_SEEDS),
            "settings": settings(),
            "s9b_candidates": s9b_candidates(),
            "margin": MARGIN,
            "steps": STEPS,
            "pick": "validation rule, equal schedule (ADR-129)",
        },
        "predictions": PREDICTIONS,
        "tuning": tune,
        "hypotheses": {"K1": {"winner": winner, "holds": winner != "default"}},
    }
    if winner == "default":
        for name in ("K2", "K3"):
            made["hypotheses"][name] = {"holds": None, "note": "not tested: the default won"}
        return made
    rows = []
    for seed, (tuned, twin) in zip(CONFIRM_SEEDS, confirm_pairs(runs_dir, winner), strict=True):
        a, b = pick(tuned), pick(twin)
        for r in (a, b):
            r["Q"] = s8c().q_of(s8c().test_table(runs_dir, r["run_id"], r["unit"]))
            circuits = s8c()._saved(runs_dir, "circuits", r["run_id"], r["unit"])
            r["C"] = s8c().s11b().circuit_q(circuits)
        rows.append({"seed": seed, "tuned": a, "default": b})
    s7 = script("study_s7")
    q = s7.paired([r["tuned"]["Q"] for r in rows], [r["default"]["Q"] for r in rows])
    c = s7.paired([r["tuned"]["C"] for r in rows], [r["default"]["C"] for r in rows])
    v = s7.paired([r["tuned"]["V"] for r in rows], [r["default"]["V"] for r in rows])
    made["confirmation"] = {
        "per_seed": rows,
        "Q tuned - default": q,
        "C tuned - default": c,
        "V tuned - default": v,
    }
    made["hypotheses"]["K2"] = {"Q tuned - S13 (paired)": q, "holds": bool(q["ci"][1] >= 0)}
    made["hypotheses"]["K3"] = {"C tuned - S13 (paired)": c, "holds": bool(c["ci"][0] > 0)}
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--tune", action="store_true", help="train and validate the tuning runs")
    parser.add_argument("--confirm", action="store_true", help="the winner at 10 M, its drives")
    parser.add_argument("--list", action="store_true", help="print the settings and stop")
    args = parser.parse_args()
    runs_dir = args.runs_dir
    if args.list:
        for name, changes in settings().items():
            print(f"{name:16s} {changes}")
        return
    if args.tune:
        names = list(settings())
        train(runs_dir, args.workers, "tune", names)
        validate(args.workers, [p for s in names for p in runs_of(runs_dir, "tune", s).values()])
    if args.confirm:
        winner = tuning(runs_dir)["winner"]
        print(f"winner: {winner}", flush=True)
        if winner != "default":
            train(runs_dir, args.workers, "confirm", [winner])
            pairs = confirm_pairs(runs_dir, winner)
            validate(args.workers, [p for pair in pairs for p in pair])
            jobs = []
            for p in (p for pair in pairs for p in pair):
                u = pick(p)["unit"]
                for kind in ("test", "circuits"):
                    if s8c().load_drives(runs_dir, kind, p.name, u) is None:
                        jobs.append((str(runs_dir), kind, p.name, u))
            s8c().s11b()._run(jobs, _drive_job, args.workers, "picks to drive")
            write_tuned_config(winner)
    made = s8c()._jsonable(analyse(runs_dir))
    RESULTS_FILE.write_text(
        json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    for setting, s in made["tuning"]["settings"].items():
        print(f"{setting:16s} median V {s['median_V']:.3f}")
    for name, h in made["hypotheses"].items():
        print(f"{name}: {h['holds']}")


if __name__ == "__main__":
    main()
