"""Study S6e: how should the GA nudge its weights? (limitation L7.4)

Run from the repository root:

    uv run python scripts/study_s6e.py --retrain-check                 # r = 0 is the old code
    uv run python scripts/study_s6e.py --tune --workers 11             # both tuning stages (~1 h)
    uv run python scripts/study_s6e.py --confirm --workers 11          # the 40 M runs (~40 min)
    uv run python scripts/study_s6e.py --validate --drive --workers 11 # the confirmation drives
    uv run --with matplotlib python scripts/study_s6e.py --figures     # analyse and draw

Design and predictions: docs/studies/S6e.md (written before any S6e run).

The GA on the 10 training roads with fixed starts (Study S6b's ``ten_fixed`` recipe), changing
only how children are mutated: the rate p, the strength sigma and, since ADR-126, the relative
strength r, which gives each nudged gene the standard deviation sqrt(sigma^2 + (r g)^2).

* **Tuning, stage 1** (seeds 40-44, 10 M environment steps): the default (p 0.02, sigma 0.05)
  and nine fixed settings, p 0.02, 0.05, 0.1 x sigma 0.1, 0.2, 0.4.
* **Tuning, stage 2** (same seeds and budget): four relative settings at the stage-1 winner's rate
  p*, each with the winner's median nudge sigma*: smallest nudge sigma_0 = sigma* x 1/8, 1/4, 1/2,
  3/4 and r = sqrt(sigma*^2 - sigma_0^2) / m, m the median gene size of the five seeds' first
  generations. A setting's tuning score is the median over the seeds of V*, the best V of its
  validated champions; the highest wins, ties to the earlier setting.
* ``--tune`` ends by writing ``configs/ga_tuned.yaml`` (the best of all 14) and
  ``docs/studies/S6e_tuning.json``, which are committed before ``--confirm``.
* **Confirmation** (seeds 20-29, 40 M steps): the best fixed and the best relative setting, each
  S6b's ``ten_fixed`` config of the same seed with only the tag and the variation changed. The
  default arm is S6b's ``ten_fixed`` runs (and the best fixed one too, if it is the default).

Every run is read as S6b part 1 reads it: the champion of generations 2, 4, ... and the last on the
8 validation roads, the validation pick on the 40 test roads (confirmation only; the tuning never
touches the test roads). Drives are cached with S6b's in ``runs/.s6b_drives/``, keyed by run id,
so the twins' drives are read, not made again, and nothing is written into a run folder.
Numbers go to docs/studies/S6e_results.json; with --figures the pictures go to
docs/studies/figures/S6e_*.png.
"""

import os

# One thread per process, as S6b and S13 trained (set before NumPy is imported).
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from neurodrive.experiment.config import parse_config  # noqa: E402
from neurodrive.experiment.db import run_folders  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume, train_ga_run  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S6e_results.json"
TUNING_FILE = ROOT / "docs" / "studies" / "S6e_tuning.json"
TUNED_CONFIG = ROOT / "configs" / "ga_tuned.yaml"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
RETRAIN_DIR = ".s6e_retrain"  # under the runs folder

STUDY = "S6e"
TUNE_SEEDS = tuple(range(40, 45))
SEEDS = tuple(range(20, 30))  # the confirmation's, S6b's
TUNE_BUDGET = 10_000_000  # environment steps per tuning run
TEMPLATE_SEED = 20  # the tuning configs are S6b's ten_fixed config of this seed, reseeded
TWIN_ARM = "ten_fixed"  # S6b part 1's arm that is the default here
RETRAIN_UNITS = 3

DEFAULT = "default"
FIXED: dict[str, tuple[float, float]] = {DEFAULT: (0.02, 0.05)}  # name: (p, sigma)
for _p in (0.02, 0.05, 0.1):
    for _s in (0.1, 0.2, 0.4):
        FIXED[f"p{round(_p * 100):03d}_s{round(_s * 100):03d}"] = (_p, _s)
FLOORS: dict[str, float] = {"rel_f8": 1 / 8, "rel_f4": 1 / 4, "rel_f2": 1 / 2, "rel_f34": 3 / 4}
SETTINGS = (*FIXED, *FLOORS)  # the tie order: default, the fixed ones by p then sigma, relative

TUNE_ALLOWED = {
    "seed",
    "tag",
    "budget.env_steps",
    "variation.mutation_rate",
    "variation.mutation_strength",
    "variation.mutation_relative",
}
CONFIRM_ALLOWED = TUNE_ALLOWED - {"seed", "budget.env_steps"}


def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once, and registered under its name
    so that worker processes find its functions."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def s6b() -> ModuleType:  # S6b part 1: the twins, the reading schedule, the drives and the cache
    return script("study_s6b")


def s6d() -> ModuleType:  # S6d: the first-generation and elite checks, V again, fell_behind
    return script("study_s6d")


def s6() -> ModuleType:  # S6's statistics: band, paired_by_seed
    return s6b().s6()


# ── the settings ────────────────────────────────────────────────────────────────────────────


def matched_relative(sigma_star: float, floor: float, m: float) -> float:
    """r such that the median nudge sqrt(floor^2 + (r g)^2) over the genes equals sigma*.

    sigma_i grows with |g_i|, so the median sigma_i is sqrt(floor^2 + r^2 m^2), m the median of
    |g|; setting it to sigma* gives r = sqrt(sigma*^2 - floor^2) / m. Example: sigma* = 0.2,
    floor 0.05, m = 0.217 gives r = 0.892."""
    if not 0.0 <= floor < sigma_star:
        raise ValueError(f"the smallest nudge {floor} must be below sigma* {sigma_star}")
    if m <= 0:
        raise ValueError("the median gene size must be above 0")
    return math.sqrt(sigma_star**2 - floor**2) / m


def variation_of(setting: str, winner: dict[str, Any] | None = None) -> dict[str, float]:
    """The variation keys of a setting. A relative one needs stage 1's ``winner``:
    {"p": p*, "sigma": sigma*, "m": m}."""
    if setting in FIXED:
        p, sigma = FIXED[setting]
        return {"mutation_rate": p, "mutation_strength": sigma}
    if setting not in FLOORS:
        raise ValueError(f"{setting!r} is not an S6e setting")
    if winner is None:
        raise ValueError(f"{setting} needs stage 1's winner")
    floor = winner["sigma"] * FLOORS[setting]
    return {
        "mutation_rate": winner["p"],
        "mutation_strength": floor,
        "mutation_relative": matched_relative(winner["sigma"], floor, winner["m"]),
    }


# ── configs ─────────────────────────────────────────────────────────────────────────────────


def tune_tag(setting: str, seed: int) -> str:
    return f"s6e-tune-{setting}-s{seed}"


def confirm_tag(setting: str, seed: int) -> str:
    return f"s6e-{setting}-s{seed}"


def _check(twin: dict[str, Any], mine: dict[str, Any], allowed: set[str]) -> None:
    """Refuse a config that changes more than ``allowed``."""
    extra = s6b().s13().changed_keys(twin, mine) - allowed
    if extra:
        raise ValueError(f"the config changes more than the mutation: {sorted(extra)}")


def tune_config(template: dict[str, Any], setting: str, seed: int, winner=None) -> dict[str, Any]:
    """S6b's ten_fixed config of seed 20 with only the seed, the tag, the budget (10 M steps)
    and the variation changed."""
    if template.get("seed") != TEMPLATE_SEED:
        raise ValueError(f"the template has seed {template.get('seed')}, not {TEMPLATE_SEED}")
    data = copy.deepcopy(template)
    data["seed"], data["tag"] = seed, tune_tag(setting, seed)
    data["budget"]["env_steps"] = TUNE_BUDGET
    data["variation"].update(variation_of(setting, winner))
    _check(template, data, TUNE_ALLOWED)
    return data


def confirm_config(twin: dict[str, Any], setting: str, seed: int, winner=None) -> dict[str, Any]:
    """S6b's ten_fixed config of the same seed with only the tag and the variation changed."""
    if twin.get("seed") != seed:
        raise ValueError(f"the twin has seed {twin.get('seed')}, not {seed}")
    if setting == DEFAULT:
        raise ValueError("the default arm is S6b's runs, not trained here")
    data = copy.deepcopy(twin)
    data["tag"] = confirm_tag(setting, seed)
    data["variation"].update(variation_of(setting, winner))
    _check(twin, data, CONFIRM_ALLOWED)
    return data


# ── runs ────────────────────────────────────────────────────────────────────────────────────


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S6e run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def completed(runs: dict[str, list[tuple[str, Path]]], tag: str) -> Path | None:
    done = [p for s, p in runs.get(tag, []) if s == "completed"]
    if len(done) > 1:
        raise SystemExit(f"{tag}: {len(done)} completed runs")
    return done[0] if done else None


def twins(runs_dir: Path) -> dict[int, Path]:
    return s6d().twins(runs_dir)


def template(runs_dir: Path) -> dict[str, Any]:
    return RunStore.open(twins(runs_dir)[TEMPLATE_SEED]).read_config()


def _train_job(job: tuple[str, str, str, dict[str, Any]]) -> str:
    """Train one run, or finish its killed run exactly where it stopped (``nd resume``)."""
    tag, sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(tag, []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config(), runs_dir=runs_dir), store)
    else:
        config = parse_config(data, source=data["tag"])
        store = train_ga_run(config, runs_dir, extra_meta={"sweep": sweep_id, "study": STUDY}).store
    metrics = store.read_metrics()
    last = metrics[-1]
    return (
        f"{tag}: {store.path.name}, {len(metrics)} generations, "
        f"{last['env_steps_total']:,} steps, {last['wall_clock_s'] / 60:.1f} min training"
    )


def _train(runs_dir: Path, workers: int, configs: list[dict[str, Any]], label: str) -> None:
    """Make the missing runs of ``configs``, several processes side by side (a run depends only
    on its config and seed, so this changes no number, only the clock)."""
    found = study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = [
        (c["tag"], f"{when}-s6e-{label}", str(runs_dir), c)
        for c in configs
        if completed(found, c["tag"]) is None
    ]
    print(f"{datetime.now():%H:%M:%S} {label}: {len(jobs)} runs with {workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): job[0] for job in jobs}
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} runs failed; run the same step again to finish them")


def _validate(runs_dir: Path, workers: int, paths: list[Path]) -> None:
    """Every scheduled champion of these runs on the 8 validation roads, skipping what is done."""
    p1, jobs = s6b(), []
    for path in paths:
        for unit in p1.schedule(p1.last_unit(RunStore.open(path))):
            if p1.load_v(runs_dir, path.name, unit) is None:
                jobs.append((str(runs_dir), str(path), unit))
    p1.s11b()._run(jobs, p1._validate_job, workers, "champions on 8 validation roads")


# ── tuning ──────────────────────────────────────────────────────────────────────────────────


def tuning_runs(runs_dir: Path, settings: tuple[str, ...]) -> dict[str, dict[int, Path]]:
    """{setting: {seed: completed run}}; stops if one is missing."""
    found, out = study_runs(runs_dir), {}
    for setting in settings:
        out[setting] = {}
        for seed in TUNE_SEEDS:
            path = completed(found, tune_tag(setting, seed))
            if path is None:
                raise SystemExit(f"{tune_tag(setting, seed)} is missing; run --tune")
            out[setting][seed] = path
    return out


def median_gene_size(paths: list[Path]) -> float:
    """m: the median of |g| over every gene of these runs' first generations (zeros included)."""
    genes = [RunStore.open(p).load_unit_arrays("generations", 1)["genomes"].ravel() for p in paths]
    return float(np.median(np.abs(np.concatenate(genes))))


def tuning_score(runs_dir: Path, by_seed: dict[int, Path]) -> dict[str, Any]:
    """V* of every seed (its best validated V) and their median, the setting's score."""
    p1 = s6b()
    v_star = {s: max(p1.v_of_run(runs_dir, p).values()) for s, p in sorted(by_seed.items())}
    return {"V_star": v_star, "score": float(np.median(list(v_star.values())))}


def best_of(scores: dict[str, dict[str, Any]]) -> str:
    """The highest score; an exact tie goes to the setting earlier in SETTINGS. Example: scores
    {default: 0.80, p005_s020: 0.83, p010_s020: 0.83} pick p005_s020."""
    return max(scores, key=lambda s: (scores[s]["score"], -SETTINGS.index(s)))


def tuning_checks(found: dict[str, dict[int, Path]]) -> dict[str, Any]:
    """Within a seed every setting starts from the same first generation; the elite drift is 0
    everywhere; every config differs from the template only in the allowed keys."""
    same = {
        seed: all(
            s6d().first_generation_same(found[DEFAULT][seed], by[seed]) for by in found.values()
        )
        for seed in TUNE_SEEDS
    }
    drift = {s: all(s6d().elite_drift_zero(p) for p in by.values()) for s, by in found.items()}
    out = {"same_first_generation": all(same.values()), "elite_drift_zero": drift}
    out["passed"] = out["same_first_generation"] and all(drift.values())
    return out


def tune(runs_dir: Path, workers: int) -> dict[str, Any]:
    """The retraining check, both tuning stages, then configs/ga_tuned.yaml and
    docs/studies/S6e_tuning.json."""
    retrain = retrain_check(runs_dir)
    if not retrain["identical"]:
        raise SystemExit(f"r = 0 no longer gives the stored run: {retrain['different']}")
    print("retraining check: identical", flush=True)
    base = template(runs_dir)
    fixed = tuple(FIXED)
    _train(runs_dir, workers, [tune_config(base, s, k) for s in fixed for k in TUNE_SEEDS], "tune1")
    stage1 = tuning_runs(runs_dir, fixed)
    _validate(runs_dir, workers, [p for by in stage1.values() for p in by.values()])
    scores = {s: tuning_score(runs_dir, by) for s, by in stage1.items()}
    best_fixed = best_of(scores)
    p, sigma = FIXED[best_fixed]
    m = median_gene_size(list(stage1[DEFAULT].values()))
    winner = {"setting": best_fixed, "p": p, "sigma": sigma, "m": m}
    print(f"stage 1: best fixed {best_fixed} (p {p}, sigma {sigma}), m = {m:.4f}", flush=True)
    rel = tuple(FLOORS)
    configs = [tune_config(base, s, k, winner) for s in rel for k in TUNE_SEEDS]
    _train(runs_dir, workers, configs, "tune2")
    stage2 = tuning_runs(runs_dir, rel)
    _validate(runs_dir, workers, [p for by in stage2.values() for p in by.values()])
    scores |= {s: tuning_score(runs_dir, by) for s, by in stage2.items()}
    found = {**stage1, **stage2}
    guard = tuning_checks(found)
    if not guard["passed"]:
        print(json.dumps(s6b().plain(guard), indent=2))
        raise SystemExit("a tuning check failed (first generation or elite drift)")
    best_rel = max(rel, key=lambda s: (scores[s]["score"], -SETTINGS.index(s)))
    overall = best_of(scores)
    made = {
        "study": STUDY,
        "seeds": list(TUNE_SEEDS),
        "budget_env_steps": TUNE_BUDGET,
        "checks": {**guard, "retrain": retrain},
        "stage1_winner": winner,
        "best_fixed": best_fixed,
        "best_relative": best_rel,
        "overall": overall,
        "variation": {s: variation_of(s, winner) for s in SETTINGS},
        "scores": scores,
        "runs": {s: {k: p.name for k, p in by.items()} for s, by in found.items()},
        "generations": {
            s: {k: s6b().last_unit(RunStore.open(p)) for k, p in by.items()}
            for s, by in found.items()
        },
    }
    TUNING_FILE.write_text(
        json.dumps(s6b().plain(made), indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_tuned_config(overall, variation_of(overall, winner), scores[overall]["score"])
    for s in SETTINGS:
        print(f"{s:10s} {variation_of(s, winner)}  median V* {scores[s]['score']:.4f}")
    print(f"best fixed {best_fixed}, best relative {best_rel}, overall {overall}")
    return made


def write_tuned_config(setting: str, variation: dict[str, float], score: float) -> None:
    """configs/ga_tuned.yaml: configs/ga_roads.yaml with the tuned variation and 40 M steps."""
    lines = (ROOT / "configs" / "ga_roads.yaml").read_text(encoding="utf-8").splitlines()
    head = [
        "# Genetic algorithm on the 10 training roads with the mutation tuned by Study S6e",
        f"# (limitation L7.4, ADR-126): setting {setting}, the highest median V* over seeds 40-44",
        f"# at 10 M environment steps ({score:.4f}); confirmed at 40 M steps on seeds 20-29, see",
        "# docs/studies/S6e.md. configs/ga_roads.yaml with only the variation, tag and budget",
        "# changed.",
        "# Train:   uv run python -m neurodrive train --config configs/ga_tuned.yaml",
        "# Resume:  uv run python -m neurodrive resume --run runs/<run_id>",
        "# Format: docs/ARCHITECTURE.md section 6.15 (config v1).",
    ]
    body = [line for line in lines if not line.startswith("#")]
    out = []
    for line in body:
        key = line.strip().split(":")[0]
        if line.startswith("tag:"):
            line = "tag: tuned"
        elif key == "mutation_rate":
            line = f"  mutation_rate: {variation['mutation_rate']:g}       # p (S6e)"
        elif key == "mutation_strength":
            line = f"  mutation_strength: {variation['mutation_strength']:.6g}   # sigma (S6e)"
            if "mutation_relative" in variation:
                out.append(line)
                line = (
                    f"  mutation_relative: {variation['mutation_relative']:.6g}"
                    "   # r: sigma_i = sqrt(sigma^2 + (r g)^2) (ADR-126)"
                )
        elif key == "units":
            line = "  units: null"
        elif key == "env_steps":
            line = "  env_steps: 40000000          # 40 M environment steps, as S6e confirmed"
        out.append(line)
    TUNED_CONFIG.write_text("\n".join([*head, *out]) + "\n", encoding="utf-8")
    parse_config(yaml.safe_load(TUNED_CONFIG.read_text(encoding="utf-8")))


def read_tuning() -> dict[str, Any]:
    if not TUNING_FILE.is_file():
        raise SystemExit("no tuning results; run --tune and commit them first")
    return json.loads(TUNING_FILE.read_text(encoding="utf-8"))


def confirm_arms(tuning: dict[str, Any]) -> dict[str, str]:
    """{arm: setting}: "default" is S6b's runs; "best_fixed" and "best_relative" the winners."""
    return {
        DEFAULT: DEFAULT,
        "best_fixed": tuning["best_fixed"],
        "best_relative": tuning["best_relative"],
    }


# ── confirmation ────────────────────────────────────────────────────────────────────────────


def confirm(runs_dir: Path, workers: int) -> None:
    tuning, pairs = read_tuning(), twins(runs_dir)
    winner = tuning["stage1_winner"]
    configs = [
        confirm_config(RunStore.open(pairs[seed]).read_config(), setting, seed, winner)
        for setting in sorted({tuning["best_fixed"], tuning["best_relative"]} - {DEFAULT})
        for seed in SEEDS
    ]
    _train(runs_dir, workers, configs, "confirm")


def find_runs(runs_dir: Path, tuning: dict[str, Any]) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run}} of the confirmation; S6b's runs for the default."""
    pairs, found, out = twins(runs_dir), study_runs(runs_dir), {}
    for arm, setting in confirm_arms(tuning).items():
        if setting == DEFAULT:
            out[arm] = dict(pairs)
            continue
        out[arm] = {}
        for seed in SEEDS:
            path = completed(found, confirm_tag(setting, seed))
            if path is None:
                raise SystemExit(f"{confirm_tag(setting, seed)} is missing; run --confirm")
            out[arm][seed] = path
    return out


def validate(runs_dir: Path, workers: int) -> None:
    found = find_runs(runs_dir, read_tuning())
    _validate(runs_dir, workers, [p for by in found.values() for p in by.values()])


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Every confirmation run's validation pick on the 40 test roads."""
    p1, jobs = s6b(), []
    for by in find_runs(runs_dir, read_tuning()).values():
        for path in by.values():
            unit = p1.validation_pick(p1.v_of_run(runs_dir, path))
            if again or p1.load_q(runs_dir, path.name, unit) is None:
                jobs.append((str(runs_dir), str(path), unit))
    p1.s11b()._run(jobs, p1._drive_job, workers, "picks to drive on the 40 test roads")


# ── r = 0 is the old code ───────────────────────────────────────────────────────────────────


def retrain_check(runs_dir: Path) -> dict[str, Any]:
    """S6b's ten_fixed seed-20 run trained again with today's code for 3 generations: every
    generation's genomes, population line and metrics line (but the clock) must equal the
    stored run's."""
    stored = twins(runs_dir)[TEMPLATE_SEED]
    data = template(runs_dir)
    data["budget"] = {"units": RETRAIN_UNITS, "env_steps": None, "wall_clock_s": None}
    data["exams"] = False
    folder = runs_dir / RETRAIN_DIR
    shutil.rmtree(folder, ignore_errors=True)
    store = train_ga_run(parse_config(data, source="s6e retrain"), folder).store
    a, b = RunStore.open(stored), store
    clock = s6b()._no_clock
    out: dict[str, Any] = {"stored_run": stored.name, "units": RETRAIN_UNITS, "different": []}
    for unit in range(1, RETRAIN_UNITS + 1):
        x, y = a.load_unit_arrays("generations", unit), b.load_unit_arrays("generations", unit)
        if set(x) != set(y) or not all(np.array_equal(x[k], y[k], equal_nan=True) for k in x):
            out["different"].append(f"generation {unit} arrays")
        if a.read_extra_lines("population")[unit - 1] != b.read_extra_lines("population")[unit - 1]:
            out["different"].append(f"generation {unit} population line")
        if clock(a.read_metrics()[unit - 1]) != clock(b.read_metrics()[unit - 1]):
            out["different"].append(f"generation {unit} metrics line")
    out["identical"] = not out["different"]
    shutil.rmtree(folder, ignore_errors=True)
    return out


# ── analysis ────────────────────────────────────────────────────────────────────────────────


def gene_size(path: Path, unit: int) -> float:
    """The median |g| of a champion's genome."""
    genomes = RunStore.open(path).load_unit_arrays("generations", unit)["genomes"]
    lines = {r["unit"]: r for r in RunStore.open(path).read_extra_lines("population")}
    return float(np.median(np.abs(genomes[int(lines[unit]["champion"])])))


def read_run(runs_dir: Path, path: Path) -> dict[str, Any]:
    """S6b part 1's numbers of one run plus the median gene size of its pick and of its first
    generation's champion."""
    out = s6b().read_run(runs_dir, path)
    out["gene_size_pick"] = gene_size(path, out["pick"])
    out["gene_size_first"] = gene_size(path, 1)
    out["best_fitness"] = float(RunStore.open(path).read_metrics()[-1]["best_fitness"])
    return out


def checks(runs_dir: Path, found: dict[str, dict[int, Path]], workers: int) -> dict[str, Any]:
    """Configs, the shared first generation, the elite drift and S6b's cached V of each twin's
    pick made again."""
    p1 = s6b()
    new = [arm for arm, by in found.items() if arm != DEFAULT and by != found[DEFAULT]]
    if not new:
        raise SystemExit("no trained arm; run --confirm")
    for arm in new:
        for seed in SEEDS:
            twin = RunStore.open(found[DEFAULT][seed]).read_config()
            _check(twin, RunStore.open(found[arm][seed]).read_config(), CONFIRM_ALLOWED)
    first = {
        seed: all(s6d().first_generation_same(found[DEFAULT][seed], found[a][seed]) for a in new)
        for seed in SEEDS
    }
    drift = {arm: all(s6d().elite_drift_zero(p) for p in by.values()) for arm, by in found.items()}
    jobs, cached = [], []
    for seed in SEEDS:
        path = found[DEFAULT][seed]
        unit = p1.validation_pick(p1.v_of_run(runs_dir, path))
        jobs.append((str(path), unit))
        cached.append(p1.load_v(runs_dir, path.name, unit))
    with ProcessPoolExecutor(workers) as pool:
        now = list(pool.map(s6d()._v_now, jobs))
    out = {
        "trained_arms": new,
        "same_first_generation": all(first.values()),
        "elite_drift_zero": drift,
        "s6b_v_compared": len(jobs),
        "s6b_v_same": all(a == b for a, b in zip(now, cached, strict=True)),
    }
    out["passed"] = out["same_first_generation"] and all(drift.values()) and out["s6b_v_same"]
    return out


def per_seed(records: dict[str, dict[int, dict[str, Any]]], arm: str, key: str) -> dict[int, Any]:
    return {s: r[key] for s, r in records[arm].items()}


def predictions(records: dict[str, dict[int, dict[str, Any]]], tuning: dict[str, Any]):
    """N1-N4 (docs/studies/S6e.md)."""
    pair = s6().paired_by_seed
    stronger = tuning["best_fixed"] != DEFAULT

    def q(arm: str) -> dict[int, Any]:
        return per_seed(records, arm, "Q")

    def v(arm: str) -> dict[int, Any]:
        return per_seed(records, arm, "V_pick")

    n2 = pair(q("best_fixed"), q(DEFAULT), direction=1)
    n3 = pair(q("best_relative"), q("best_fixed"), direction=1)
    n4 = pair(v("best_fixed"), v(DEFAULT), direction=1)
    above = bool(n3.get("testable", True)) and n3["ci"][0] > 0
    return {
        "N1": {"best_fixed": tuning["best_fixed"], "holds": stronger},
        "N2": {"Q best_fixed - default": n2, "holds": bool(stronger and n2["supported"])},
        "N3": {"Q best_relative - best_fixed": n3, "holds": not above},
        "N4": {"V* best_fixed - default": n4, "holds": bool(stronger and n4["supported"])},
    }


EXPLORED = ("Q", "V_pick", "V_last", "late_loss", "gene_size_pick", "best_fitness", "pick_steps")


def exploratory(records: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    pair = s6().paired_by_seed
    pairs = [("best_fixed", DEFAULT), ("best_relative", DEFAULT), ("best_relative", "best_fixed")]
    return {
        key: {
            f"{a} - {b}": pair(per_seed(records, a, key), per_seed(records, b, key))
            for a, b in pairs
        }
        for key in EXPLORED
    }


def arm_summary(records: dict[int, dict[str, Any]]) -> dict[str, Any]:
    band = s6().band
    keys = (*EXPLORED, "generations", "gene_size_first")
    out: dict[str, Any] = {k: band([r[k] for r in records.values()]) for k in keys}
    out["finished_all"] = sum(r["finished_all"] for r in records.values())
    out["pick_is_last"] = sum(r["pick"] == r["generations"] for r in records.values())
    return out


def failure(
    runs_dir: Path, records: dict[str, dict[int, dict[str, Any]]], settings: dict[str, str]
) -> dict[str, Any]:
    """The rule written before the runs: of the trained arms' runs, the one with the lowest Q
    (ties: best_fixed before best_relative, then the lowest seed), beside its default twin: when
    it fell behind on the validation roads and the test road with the largest gap."""
    p1 = s6b()
    order = ("best_fixed", "best_relative")
    candidates = [
        (records[a][s]["Q"], order.index(a), s, a)
        for a in order
        if settings[a] != DEFAULT
        for s in records[a]
    ]
    _, _, seed, arm = min(candidates)
    mine, twin = records[arm][seed], records[DEFAULT][seed]
    roads = p1.s11b().test_roads()

    def road_means(record: dict[str, Any]) -> list[float]:
        path = p1.cache_file(runs_dir, "test", record["run_id"], record["pick"])
        drives = json.loads(path.read_text(encoding="utf-8"))["drives"]
        return [p1.s11b().s11()._mean_progress(drives[n]) for n in roads.names]

    a, b = road_means(mine), road_means(twin)
    gaps = [y - x for x, y in zip(a, b, strict=True)]
    road = int(np.argmax(gaps))
    return {
        "arm": arm,
        "seed": seed,
        "run_id": mine["run_id"],
        "twin_run_id": twin["run_id"],
        "Q": mine["Q"],
        "twin_Q": twin["Q"],
        "pick": mine["pick"],
        "twin_pick": twin["pick"],
        "V_pick": mine["V_pick"],
        "twin_V_pick": twin["V_pick"],
        "fell_behind_at": s6d().fell_behind(mine["curve"], twin["curve"]),
        "worst_road": roads.names[road],
        "worst_road_progress": a[road],
        "twin_worst_road_progress": b[road],
        "roads_behind": sum(g > 0 for g in gaps),
        "roads_ahead": sum(g < 0 for g in gaps),
    }


def analyse(runs_dir: Path, workers: int) -> dict[str, Any]:
    tuning = read_tuning()
    found = find_runs(runs_dir, tuning)
    guard = checks(runs_dir, found, workers)
    if not guard["passed"]:
        print(json.dumps(s6b().plain(guard), indent=2))
        raise SystemExit("a check failed (first generation, elite drift or V)")
    records = {
        arm: {s: read_run(runs_dir, p) for s, p in sorted(by.items())} for arm, by in found.items()
    }
    made = {
        "study": STUDY,
        "seeds": list(SEEDS),
        "budget_env_steps": s6b().BUDGET,
        "tuning": {k: tuning[k] for k in ("best_fixed", "best_relative", "overall")},
        "arm_settings": confirm_arms(tuning),
        "variation": {arm: tuning["variation"][s] for arm, s in confirm_arms(tuning).items()},
        "checks": guard,
        "arms": {arm: arm_summary(by) for arm, by in records.items()},
        "predictions": predictions(records, tuning),
        "exploratory": exploratory(records),
        "failure": failure(runs_dir, records, confirm_arms(tuning)),
        "runs": records,
    }
    return s6b().plain(made)


# ── output ──────────────────────────────────────────────────────────────────────────────────


def print_results(made: dict[str, Any]) -> None:
    for arm, a in made["arms"].items():
        print(
            f"{arm:14s} {made['arm_settings'][arm]:10s} Q {a['Q']['median']:.3f}  V* "
            f"{a['V_pick']['median']:.3f}  late loss {a['late_loss']['median']:.3f}  "
            f"gene size {a['gene_size_pick']['median']:.3f}  finished all {a['finished_all']}"
        )
    for name, p in made["predictions"].items():
        parts = []
        for key, c in p.items():
            if isinstance(c, dict) and "ci" in c:
                parts.append(f"{key} {c['estimate']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]")
            elif key != "holds":
                parts.append(f"{key} {c}")
        print(f"{name}: {'; '.join(parts)} -> {'holds' if p['holds'] else 'does not hold'}")
    print("failure:", json.dumps(made["failure"]))


COLOURS = {DEFAULT: "#4c72b0", "best_fixed": "#dd8452", "best_relative": "#55a868"}


def draw_figures(made: dict[str, Any], tuning: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    scores = tuning["scores"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [3, 2]})
    ps, sigmas = (0.02, 0.05, 0.1), (0.1, 0.2, 0.4)
    grid = np.array(
        [
            [scores[f"p{round(p * 100):03d}_s{round(s * 100):03d}"]["score"] for s in sigmas]
            for p in ps
        ]
    )
    image = ax.imshow(grid, cmap="viridis", origin="lower")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", color="white")
    ax.set_xticks(range(3), [str(s) for s in sigmas])
    ax.set_yticks(range(3), [str(p) for p in ps])
    ax.set_xlabel("mutation strength σ")
    ax.set_ylabel("mutation rate p")
    ax.set_title(f"fixed settings (default p 0.02, σ 0.05: {scores[DEFAULT]['score']:.3f})")
    fig.colorbar(image, ax=ax, label="median V*, seeds 40-44, 10 M steps")
    names = [tuning["best_fixed"], *FLOORS]
    bx.bar(
        range(len(names)),
        [scores[n]["score"] for n in names],
        color=["#dd8452"] + ["#55a868"] * len(FLOORS),
    )
    bx.set_xticks(range(len(names)), ["best\nfixed", "σ*/8", "σ*/4", "σ*/2", "3σ*/4"])
    bx.set_ylim(min(scores[n]["score"] for n in names) - 0.05, 1.0)
    bx.set_title("relative settings (smallest nudge)")
    fig.suptitle("S6e tuning: median V* on the 8 validation roads")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "S6e_tuning.png", dpi=120)
    plt.close(fig)

    arms = list(made["runs"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, label in (
        (axes[0], "Q", "Q, 40 test roads"),
        (axes[1], "V_pick", "V*, 8 validation roads"),
    ):
        for i, arm in enumerate(arms):
            values = [r[key] for r in made["runs"][arm].values()]
            ax.scatter([i] * len(values), values, color=COLOURS[arm], alpha=0.7)
            ax.hlines(float(np.median(values)), i - 0.3, i + 0.3, color="black")
        ax.set_xticks(
            range(len(arms)), [f"{a}\n{made['arm_settings'][a]}" for a in arms], fontsize=8
        )
        ax.set_ylabel(label)
    fig.suptitle("S6e confirmation: seeds 20-29, 40 M steps")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "S6e_q.png", dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retrain-check", action="store_true", help="r = 0 is the old code")
    parser.add_argument("--tune", action="store_true", help="both tuning stages")
    parser.add_argument("--confirm", action="store_true", help="train the confirmation runs")
    parser.add_argument("--validate", action="store_true", help="validate the confirmation")
    parser.add_argument("--drive", action="store_true", help="drive the picks on the test roads")
    parser.add_argument("--drive-again", action="store_true", help="drive every pick again")
    parser.add_argument("--skip-analysis", action="store_true", help="stop after the steps asked")
    parser.add_argument("--figures", action="store_true", help="draw the figures")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the results")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.only_figures:
        made = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        draw_figures(made, read_tuning())
        return
    if args.retrain_check:
        result = retrain_check(args.runs_dir)
        print(json.dumps(result, indent=1))
        if not result["identical"]:
            raise SystemExit("r = 0 no longer gives the stored run")
    if args.tune:
        tune(args.runs_dir, args.workers)
    if args.confirm:
        confirm(args.runs_dir, args.workers)
    if args.validate:
        validate(args.runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(args.runs_dir, args.workers, args.drive_again)
    if args.skip_analysis or args.tune or args.confirm or args.retrain_check:
        return
    made = analyse(args.runs_dir, args.workers)
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    if args.figures:
        draw_figures(made, read_tuning())


if __name__ == "__main__":
    main()
