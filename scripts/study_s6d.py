"""Study S6d: how strictly should the GA choose its parents? (limitation L7.5)

Run from the repository root:

    uv run python scripts/study_s6d.py --train --only-train --workers 11   # the 30 runs (~50 min)
    uv run python scripts/study_s6d.py --validate --drive --workers 11     # the drives
    uv run --with matplotlib python scripts/study_s6d.py --figures         # analyse and draw

Design and predictions: docs/studies/S6d.md (written before any S6d run).

The GA on the 10 training roads with fixed starts for 40 M environment steps, seeds 20-29, in four
selection settings that differ in nothing else:

* ``t2``: a tournament of 2 (the best network gets 1.98 copies per 50 picks).
* ``rank198``: rank selection with pressure 1.98, which gives every network exactly the same
  chance of being picked as ``t2``; only the drawing differs (stochastic universal sampling).
* ``t3``: the default tournament of 3 (2.94 copies). Study S6b's ``ten_fixed`` runs, reused.
* ``t7``: a tournament of 7 (6.59 copies).

Each new run is S6b's ``ten_fixed`` run of the same seed with only the tag and the selection
setting changed. Every run is read as S6b part 1 reads it (the champion of generations 2, 4, ...
and the last on the 8 validation roads, the validation pick on the 40 test roads) and its
diversity D_g, stored per generation in ``metrics.jsonl``, gives the half-life H: the first
generation with D_g <= D_1 / 2.

Drives are cached with S6b's in ``runs/.s6b_drives/`` (keyed by run id, so the twins' drives are
read, not made again; nothing is written into any run folder). Numbers go to
docs/studies/S6d_results.json; with --figures the pictures go to docs/studies/figures/S6d_*.png.
"""

import os

# One thread per process, as S6b and S13 trained (set before NumPy is imported).
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.rng import make_rng  # noqa: E402
from neurodrive.env.policies import network_policy  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.config import parse_config  # noqa: E402
from neurodrive.experiment.db import run_folders  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume, train_ga_run  # noqa: E402
from neurodrive.experiment.stats import bootstrap_median_ci  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.evolution.selection import (  # noqa: E402
    rank_probabilities,
    tournament_probabilities,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S6d_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"

STUDY = "S6d"
SEEDS = tuple(range(20, 30))
ARMS = ("t2", "rank198", "t3", "t7")  # gentlest first
NEW_ARMS = ("t7", "rank198", "t2")  # trained here, the strictest first
TWIN_ARM = "ten_fixed"  # S6b part 1's arm that is t3
SELECTION = {
    "t2": {"method": "tournament", "tournament_size": 2},
    "rank198": {"method": "rank", "rank_pressure": 1.98},
    "t7": {"method": "tournament", "tournament_size": 7},
}
ALLOWED = {"tag", "selection.method", "selection.tournament_size", "selection.rank_pressure"}
MATCH_TOLERANCE = 1e-12  # the largest difference allowed between t2's and rank198's chances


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


def s6() -> ModuleType:  # S6's statistics: band, paired_by_seed
    return s6b().s6()


# ── selection pressure ──────────────────────────────────────────────────────────────────────


def matching_pressure(n: int) -> float:
    """The rank pressure s = 1 + (N - 1) / N that gives every network the same chance as a
    tournament of 2. Example: N = 50 gives 1.98, N = 4 gives 1.75."""
    if n < 2:
        raise ValueError("a population needs at least 2 networks")
    return 1.0 + (n - 1) / n


def best_copies(arm: str, n: int = 50) -> float:
    """The best network's expected copies per N picks (the selection pressure): N (1 - (1 - 1/N)^k)
    for a tournament of k, s for rank selection. Example: t2 1.98, t3 2.94, t7 6.59 for N = 50."""
    if arm == "rank198":
        return SELECTION[arm]["rank_pressure"]
    k = 3 if arm == "t3" else SELECTION[arm]["tournament_size"]
    return n * (1.0 - (1.0 - 1.0 / n) ** k)


def chance_gap(fitness: list[float]) -> float:
    """The largest difference, over the networks, between the chance of being picked under a
    tournament of 2 and under rank selection with the matching pressure (0 if they match)."""
    f = np.asarray(fitness, dtype=np.float64)
    t2 = tournament_probabilities(f, size=2)
    rank = rank_probabilities(f, pressure=matching_pressure(f.size))
    return float(np.max(np.abs(t2 - rank)))


# ── configs ─────────────────────────────────────────────────────────────────────────────────


def tag_of(arm: str, seed: int) -> str:
    return f"s6d-{arm}-s{seed}"


def arm_config(twin: dict[str, Any], arm: str, seed: int) -> dict[str, Any]:
    """S6b's stored ten-road, fixed-start config of the same seed with only the tag and the
    selection setting changed."""
    if arm not in SELECTION:
        raise ValueError(f"{arm!r} is not an arm S6d trains")
    if twin.get("seed") != seed:
        raise ValueError(f"the twin has seed {twin.get('seed')}, not {seed}")
    data = copy.deepcopy(twin)
    data["tag"] = tag_of(arm, seed)
    data["selection"].update(SELECTION[arm])
    check_config(twin, data)
    return data


def check_config(twin: dict[str, Any], mine: dict[str, Any]) -> None:
    """Refuse a config that changes anything but the tag and the selection setting."""
    extra = s6b().s13().changed_keys(twin, mine) - ALLOWED
    if extra:
        raise ValueError(f"the config changes more than the selection: {sorted(extra)}")


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S6d run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def twins(runs_dir: Path) -> dict[int, Path]:
    """{seed: S6b's completed ten_fixed run}; stops if one is missing."""
    runs, out = s6b().study_runs(runs_dir), {}
    for seed in SEEDS:
        done = [p for s, p in runs.get(s6b().tag_of(TWIN_ARM, seed), []) if s == "completed"]
        if len(done) != 1:
            raise SystemExit(f"S6b's {TWIN_ARM} seed {seed}: {len(done)} completed runs")
        out[seed] = done[0]
    return out


def wanted() -> list[tuple[str, int]]:
    """The 30 runs: the three new arms with seeds 20-29, the strictest arm first."""
    return [(arm, seed) for arm in NEW_ARMS for seed in SEEDS]


def _train_job(job: tuple[str, int, str, str, dict[str, Any]]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(tag_of(arm, seed), []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config(), runs_dir=runs_dir), store)
    else:
        config = parse_config(data, source=data["tag"])
        store = train_ga_run(config, runs_dir, extra_meta={"sweep": sweep_id, "study": STUDY}).store
    metrics = store.read_metrics()
    last = metrics[-1]
    return (
        f"{arm} seed {seed}: {store.path.name}, {len(metrics)} generations, "
        f"{last['env_steps_total']:,} steps, {last['wall_clock_s'] / 60:.1f} min training"
    )


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs and finish killed ones, several processes side by side (a run
    depends only on its config and seed, so this changes no number, only the clock)."""
    found, pairs = study_runs(runs_dir), twins(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = []
    for arm, seed in wanted():
        if any(s == "completed" for s, _ in found.get(tag_of(arm, seed), [])):
            continue
        twin = RunStore.open(pairs[seed]).read_config()
        jobs.append((arm, seed, f"{when}-s6d-{arm}", str(runs_dir), arm_config(twin, arm, seed)))
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs to make with {workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): f"{job[0]} seed {job[1]}" for job in jobs}
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} runs failed; run --train again to finish them")


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run folder}} of all 40 runs (t3: S6b's); stops if one is missing."""
    found: dict[str, dict[int, Path]] = {"t3": twins(runs_dir)}
    runs = study_runs(runs_dir)
    for arm in NEW_ARMS:
        found[arm] = {}
        for seed in SEEDS:
            done = [p for s, p in runs.get(tag_of(arm, seed), []) if s == "completed"]
            if len(done) != 1:
                raise SystemExit(f"{tag_of(arm, seed)}: {len(done)} completed runs; run --train")
            found[arm][seed] = done[0]
    return {arm: found[arm] for arm in ARMS}


# ── validation and test drives (S6b part 1's jobs and cache) ────────────────────────────────


def validate(runs_dir: Path, workers: int) -> None:
    """Every scheduled champion of the 40 runs on the 8 validation roads, skipping what is done
    (the twins' are already in S6b's cache)."""
    p1, jobs = s6b(), []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            for unit in p1.schedule(p1.last_unit(RunStore.open(path))):
                if p1.load_v(runs_dir, path.name, unit) is None:
                    jobs.append((str(runs_dir), str(path), unit))
    p1.s11b()._run(jobs, p1._validate_job, workers, "champions on 8 validation roads")


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Every run's validation pick on the 40 test roads."""
    p1, jobs = s6b(), []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            unit = p1.validation_pick(p1.v_of_run(runs_dir, path))
            if again or p1.load_q(runs_dir, path.name, unit) is None:
                jobs.append((str(runs_dir), str(path), unit))
    p1.s11b()._run(jobs, p1._drive_job, workers, "picks to drive on the 40 test roads")


def _v_now(job: tuple[str, int]) -> float:
    """V of one champion driven again now, without writing anything (the reproduction check)."""
    folder, unit = job
    network = s6b().champion_network(RunStore.open(folder), unit)
    record = val.drive_validation(
        lambda world: network_policy(network), val.validation_roads(), unit
    )
    return float(record["summary"]["score"])


# ── diversity ───────────────────────────────────────────────────────────────────────────────


def half_life(diversity: list[float]) -> tuple[int, bool]:
    """(H, censored): H is the first generation g (counted from 1) with D_g <= D_1 / 2. A run that
    never halves gets H = G + 1, its number of generations plus one, and censored True. Example:
    D = 7.64, 7.40, 7.06, 6.14, 3.64 gives H = 5 (3.64 <= 3.82)."""
    if not diversity:
        raise ValueError("a run needs at least one generation")
    half = diversity[0] / 2
    for g, d in enumerate(diversity, start=1):
        if d <= half:
            return g, False
    return len(diversity) + 1, True


# ── checks ──────────────────────────────────────────────────────────────────────────────────


def first_generation_same(twin: Path, mine: Path) -> bool:
    """Whether a run's first generation is its twin's: the genomes, the first metrics line (but
    the clock) and the first population line. Selection acts only after generation 1 is scored."""
    a, b = RunStore.open(twin), RunStore.open(mine)
    clock = s6b()._no_clock
    same_metrics = clock(a.read_metrics()[0]) == clock(b.read_metrics()[0])
    same_population = a.read_extra_lines("population")[0] == b.read_extra_lines("population")[0]
    x, y = a.load_unit_arrays("generations", 1), b.load_unit_arrays("generations", 1)
    same_arrays = set(x) == set(y) and all(np.array_equal(x[k], y[k], equal_nan=True) for k in x)
    return bool(same_metrics and same_population and same_arrays)


def elite_drift_zero(path: Path) -> bool:
    """Whether the elite scored exactly the same again in every generation that had one."""
    return all(m["elite_drift"] in (None, 0.0) for m in RunStore.open(path).read_metrics())


def checks(runs_dir: Path, found: dict[str, dict[int, Path]], workers: int) -> dict[str, Any]:
    """Configs, the shared first generation, the elite drift, t2's and rank198's chances, and S6b's
    cached V of each twin's pick made again."""
    p1 = s6b()
    configs, first, gaps = [], {}, {}
    for arm in NEW_ARMS:
        for seed in SEEDS:
            twin = RunStore.open(found["t3"][seed]).read_config()
            mine = RunStore.open(found[arm][seed]).read_config()
            configs.append(sorted(p1.s13().changed_keys(twin, mine)))
            check_config(twin, mine)
    for seed in SEEDS:
        twin = found["t3"][seed]
        first[seed] = all(first_generation_same(twin, found[a][seed]) for a in NEW_ARMS)
        fitness = RunStore.open(found["t3"][seed]).read_extra_lines("population")[0]["fitness"]
        gaps[seed] = chance_gap(fitness)
    drift = {arm: all(elite_drift_zero(p) for p in by.values()) for arm, by in found.items()}
    jobs, cached = [], []
    for seed in SEEDS:
        path = found["t3"][seed]
        unit = p1.validation_pick(p1.v_of_run(runs_dir, path))
        jobs.append((str(path), unit))
        cached.append(p1.load_v(runs_dir, path.name, unit))
    with ProcessPoolExecutor(workers) as pool:
        now = list(pool.map(_v_now, jobs))
    out = {
        "config_changes": sorted({tuple(c) for c in configs}),
        "same_first_generation": all(first.values()),
        "elite_drift_zero": drift,
        "chance_gap_t2_rank198": max(gaps.values()),
        "chances_match": max(gaps.values()) <= MATCH_TOLERANCE,
        "s6b_v_compared": len(jobs),
        "s6b_v_same": all(a == b for a, b in zip(now, cached, strict=True)),
    }
    out["passed"] = (
        out["same_first_generation"]
        and all(drift.values())
        and out["chances_match"]
        and out["s6b_v_same"]
    )
    return out


# ── analysis ────────────────────────────────────────────────────────────────────────────────


def read_run(runs_dir: Path, path: Path) -> dict[str, Any]:
    """S6b part 1's numbers of one run (V curve, pick, late loss, Q, finishing) plus its
    diversity curve, half-life H and the diversity of its last generation."""
    out = s6b().read_run(runs_dir, path)
    metrics = RunStore.open(path).read_metrics()
    d = [float(m["diversity"]) for m in metrics]
    h, censored = half_life(d)
    out.update(
        {
            "diversity": d,
            "H": h,
            "H_censored": censored,
            "H_steps": None if censored else int(metrics[h - 1]["env_steps_total"]),
            "D_last": d[-1],
            "best_fitness": float(metrics[-1]["best_fitness"]),
        }
    )
    return out


def per_seed(records: dict[str, dict[int, dict[str, Any]]], arm: str, key: str) -> dict[int, Any]:
    return {s: r[key] for s, r in records[arm].items()}


def predictions(records: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """P1-P4 (docs/studies/S6d.md)."""
    pair, clear = s6().paired_by_seed, s6b().clear

    def q(arm: str) -> dict[int, Any]:
        return per_seed(records, arm, "Q")

    def h(arm: str) -> dict[int, Any]:
        return per_seed(records, arm, "H")

    p1 = pair(q("rank198"), q("t2"))
    p2a = pair(h("t7"), h("t3"), direction=-1)
    p2b = pair(h("t3"), h("t2"), direction=-1)
    p3 = {f"Q {x} - t3": pair(q(x), q("t3"), direction=1) for x in ("t2", "rank198", "t7")}
    p4 = pair(h("rank198"), h("t2"), direction=1)
    return {
        "P1": {"Q rank198 - t2": p1, "holds": not clear(p1)},
        "P2": {
            "H t7 - t3": p2a,
            "H t3 - t2": p2b,
            "holds": bool(p2a["supported"] and p2b["supported"]),
        },
        "P3": {**p3, "holds": not any(c["supported"] for c in p3.values())},
        "P4": {"H rank198 - t2": p4, "holds": bool(p4["supported"])},
    }


EXPLORED = ("Q", "V_pick", "V_last", "late_loss", "H", "H_steps", "D_last", "best_fitness")


def exploratory(records: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """Every arm against t3, and rank198 against t2, in every measure; marked exploratory."""
    pair = s6().paired_by_seed
    pairs = [("t2", "t3"), ("rank198", "t3"), ("t7", "t3"), ("rank198", "t2")]
    return {
        key: {
            f"{a} - {b}": pair(per_seed(records, a, key), per_seed(records, b, key))
            for a, b in pairs
        }
        for key in EXPLORED
    }


def arm_summary(records: dict[int, dict[str, Any]], arm: str) -> dict[str, Any]:
    band = s6().band
    keys = ("Q", "V_pick", "V_last", "late_loss", "H", "H_steps", "D_last", "best_fitness")
    out: dict[str, Any] = {k: band([r[k] for r in records.values()]) for k in keys}
    out["generations"] = band([r["generations"] for r in records.values()])
    out["pick_steps"] = band([r["pick_steps"] for r in records.values()])
    for k in ("Q", "H", "late_loss"):  # the interval of each arm's median over the seeds
        ci = bootstrap_median_ci([r[k] for r in records.values()], make_rng(s6().BOOTSTRAP_SEED))
        out[k]["ci"] = [ci.low, ci.high]
    out["best_copies"] = best_copies(arm)
    out["H_censored"] = sum(r["H_censored"] for r in records.values())
    out["finished_all"] = sum(r["finished_all"] for r in records.values())
    out["pick_is_last"] = sum(r["pick"] == r["generations"] for r in records.values())
    return out


def diversity_curves(records: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """Per arm and generation g, the median and IQR of D_g over the seeds that reached g."""
    out = {}
    for arm, by in records.items():
        curves = [r["diversity"] for r in by.values()]
        out[arm] = [
            {"generation": g, **s6().band([d[g - 1] for d in curves if len(d) >= g])}
            for g in range(1, max(len(d) for d in curves) + 1)
        ]
    return out


def fell_behind(mine: list[list[float]], twin: list[list[float]]) -> int | None:
    """The first read generation from which the run's best V so far stays below its twin's best V
    so far to the end of the shorter run; None if it never falls behind for good. Curves are
    [[generation, steps, V], ...]. Example: best so far (0.3, 0.5, 0.6) against (0.4, 0.5, 0.7)
    on generations 2, 4, 6 gives 6 (at 4 they are level)."""
    a = {int(u): v for u, _, v in mine}
    b = {int(u): v for u, _, v in twin}
    units = sorted(set(a) & set(b))
    best_a, best_b, behind = -1.0, -1.0, []
    for u in units:
        best_a, best_b = max(best_a, a[u]), max(best_b, b[u])
        behind.append((u, best_a < best_b))
    start = None
    for u, is_behind in behind:
        if is_behind and start is None:
            start = u
        elif not is_behind:
            start = None
    return start


def failure(runs_dir: Path, records: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """The rule written before the runs: of the three new arms, the one with the lowest median Q
    (ties: the first in ARMS); its seed with the lowest Q (ties: the lowest seed); beside its t3
    twin: when it fell behind on the validation roads, its diversity then, and the test road with
    the largest gap in mean progress between the two picks (ties: the earliest road)."""
    p1 = s6b()

    def median_q(arm: str) -> float:
        return float(np.median(list(per_seed(records, arm, "Q").values())))

    worst = min(NEW_ARMS, key=lambda a: (median_q(a), ARMS.index(a)))
    seed = min(records[worst], key=lambda s: (records[worst][s]["Q"], s))
    mine, twin = records[worst][seed], records["t3"][seed]
    roads = p1.s11b().test_roads()

    def road_means(record: dict[str, Any]) -> list[float]:
        path = p1.cache_file(runs_dir, "test", record["run_id"], record["pick"])
        drives = json.loads(path.read_text(encoding="utf-8"))["drives"]
        return [p1.s11b().s11()._mean_progress(drives[n]) for n in roads.names]

    a, b = road_means(mine), road_means(twin)
    gaps = [y - x for x, y in zip(a, b, strict=True)]
    road = int(np.argmax(gaps))
    when = fell_behind(mine["curve"], twin["curve"])
    return {
        "arm": worst,
        "seed": seed,
        "run_id": mine["run_id"],
        "twin_run_id": twin["run_id"],
        "Q": mine["Q"],
        "twin_Q": twin["Q"],
        "pick": mine["pick"],
        "twin_pick": twin["pick"],
        "V_pick": mine["V_pick"],
        "twin_V_pick": twin["V_pick"],
        "H": mine["H"],
        "twin_H": twin["H"],
        "fell_behind_at": when,
        "diversity_then": None if when is None else mine["diversity"][when - 1],
        "twin_diversity_then": None
        if when is None or when > len(twin["diversity"])
        else twin["diversity"][when - 1],
        "worst_road": roads.names[road],
        "worst_road_progress": a[road],
        "twin_worst_road_progress": b[road],
        "roads_behind": sum(g > 0 for g in gaps),
        "roads_ahead": sum(g < 0 for g in gaps),
    }


def analyse(runs_dir: Path, workers: int) -> dict[str, Any]:
    found = find_runs(runs_dir)
    guard = checks(runs_dir, found, workers)
    if not guard["passed"]:
        print(json.dumps(s6b().plain(guard), indent=2))
        raise SystemExit("a check failed (first generation, elite drift, chances or V)")
    records = {
        arm: {s: read_run(runs_dir, p) for s, p in sorted(by.items())} for arm, by in found.items()
    }
    made = {
        "study": STUDY,
        "seeds": list(SEEDS),
        "budget_env_steps": s6b().BUDGET,
        "checks": guard,
        "arms": {arm: arm_summary(by, arm) for arm, by in records.items()},
        "predictions": predictions(records),
        "exploratory": exploratory(records),
        "failure": failure(runs_dir, records),
        "diversity_curves": diversity_curves(records),
        "runs": records,
    }
    return s6b().plain(made)


# ── output ──────────────────────────────────────────────────────────────────────────────────


def print_results(made: dict[str, Any]) -> None:
    for arm, a in made["arms"].items():
        print(
            f"{arm:8s} copies {a['best_copies']:.2f}  Q {a['Q']['median']:.3f} "
            f"[{a['Q']['ci'][0]:.3f}, {a['Q']['ci'][1]:.3f}]  H {a['H']['median']:.1f} "
            f"[{a['H']['ci'][0]:.1f}, {a['H']['ci'][1]:.1f}]  late loss "
            f"{a['late_loss']['median']:.3f}  D_last {a['D_last']['median']:.2f}  "
            f"finished all {a['finished_all']} of 10"
        )
    for name, p in made["predictions"].items():
        parts = []
        for key, c in p.items():
            if key != "holds":
                parts.append(f"{key} {c['estimate']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]")
        print(f"{name}: {'; '.join(parts)} -> {'holds' if p['holds'] else 'does not hold'}")
    print("failure:", json.dumps(made["failure"]))


COLOURS = {"t2": "#8fb0e0", "rank198": "#55a868", "t3": "#4c72b0", "t7": "#c44e52"}
LABELS = {"t2": "tournament 2", "rank198": "rank 1.98", "t3": "tournament 3", "t7": "tournament 7"}


def draw_figures(made: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for arm in ARMS:
        rows = [r for r in made["diversity_curves"][arm] if r["n"] >= 5]
        x = [r["generation"] for r in rows]
        ax.plot(x, [r["median"] for r in rows], color=COLOURS[arm], label=LABELS[arm])
        ax.fill_between(
            x, [r["q1"] for r in rows], [r["q3"] for r in rows], color=COLOURS[arm], alpha=0.15
        )
    ax.set_xlabel("generation")
    ax.set_ylabel("diversity D (median, IQR over seeds)")
    ax.set_title("S6d: how fast the population becomes alike")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "S6d_diversity.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, label in (
        (axes[0], "Q", "Q, 40 test roads"),
        (axes[1], "H", "diversity half-life H (generations)"),
    ):
        for i, arm in enumerate(ARMS):
            values = [r[key] for r in made["runs"][arm].values()]
            ax.scatter([i] * len(values), values, color=COLOURS[arm], alpha=0.7)
            ax.hlines(float(np.median(values)), i - 0.3, i + 0.3, color="black")
        ax.set_xticks(range(len(ARMS)), [LABELS[a].replace(" ", "\n") for a in ARMS])
        ax.set_ylabel(label)
    fig.suptitle("S6d: driving on unseen roads, and how long variety lasts")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "S6d_q.png", dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the missing runs")
    parser.add_argument("--only-train", action="store_true", help="stop after training")
    parser.add_argument("--validate", action="store_true", help="validate the scheduled champions")
    parser.add_argument("--drive", action="store_true", help="drive the picks on the test roads")
    parser.add_argument("--drive-again", action="store_true", help="drive every pick again")
    parser.add_argument("--only-drive", action="store_true", help="stop after the drives")
    parser.add_argument("--figures", action="store_true", help="draw the figures")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the results")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.only_figures:
        draw_figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    if args.train:
        train(args.runs_dir, args.workers)
        if args.only_train:
            return
    if args.validate:
        validate(args.runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(args.runs_dir, args.workers, args.drive_again)
    if args.only_drive:
        return
    made = analyse(args.runs_dir, args.workers)
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
