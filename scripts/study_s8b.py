"""Study S8b: fixed against evolving topology, including network size.

Run from the repository root:

    uv run python scripts/study_s8b.py --train --only-train --workers 11   # make the runs (~1.5 h)
    uv run python scripts/study_s8b.py                                     # analyse them (numbers)
    uv run --with matplotlib python scripts/study_s8b.py --figures         # also draw the figures

Design and hypotheses: the task 9B.6 Brief and ADR-082, written before any S8b run; the
write-up is docs/studies/S8b.md.

Four arms at 40 M environment steps each (no generation limit), seeds 20-29:

* ``neat``: configs/neat.yaml as shipped (N 50): weights *and structure* evolve from the minimal
  7 -> 2 network (16 parameters);
* ``neat_fixed``: the same with both structural mutation rates 0: NEAT's machinery (species,
  crossover, its weight mutation) on the minimal network for ever. With the same seed it starts
  from the same 50 genomes as ``neat``, so the two are paired by seed;
* ``ga_small``: configs/ga.yaml on the network [7, 2] (16 parameters), with the mutation rate
  0.02 x 434 / 16 = 0.5425 so a child still has about 8.7 genes moved, as on the large network;
* ``ga``: configs/ga.yaml as shipped ([7, 16, 16, 2], 434 parameters): **Study S8a's runs**
  (tag ``s8a-ga-s<seed>``, ``"study": "S8a"``), reused, not trained again (ADR-082 D2A);
* the baselines, made again for S8b: random networks seeds 0-9, the hand-wired neuron, the
  expert. Random search (Study S7) and ES (Study S8a) are shown as reference rows read from their
  results files.

New runs carry ``"study": "S8b"`` and tag ``s8b-<arm>-s<seed>``. No other run is read (the
browser tests' ``e2e`` runs and 9B.4a's ``9B4a-first`` runs have other tags and studies).

Per run, read as Compare methods reads it (``experiment/compare.py``): every examined checkpoint's
exam numbers and budgets; E_lap (environment steps at the first checkpoint finishing all 10
training starts, log10, never = 10 x the budget); the checkpoint chosen on the training track
(highest training completion, then training median progress, then the earliest) and the last;
the training lap L (the card's median best lap on the training loop, 92 s when no drive
finished); the network size K (weights + biases; for a NEAT network enabled wires + hidden
neurons + outputs) and hidden neurons H of both checkpoints, read from the checkpoint files. For
NEAT also its sizes and species generation by generation and what grew between the two
checkpoints (``explain.dag.dag_change``). Method-against-method differences are unpaired; two
checkpoints of one run, and ``neat`` against ``neat_fixed``, are paired by seed; bootstrap 95 %
intervals, 10 000 resamples, seed 2026.

The failure (a rule fixed before any run): among the ``neat`` runs, the last checkpoint with the
most hidden neurons (ties: the most parameters, then the lowest seed); its worst held-out drive
driven again and read the way the Network view reads a DAG (``explain/dag.py``), beside the same
start driven by its rule checkpoint and by the same seed's ``neat_fixed`` last checkpoint.
Numbers go to docs/studies/S8b_results.json (the same bytes on every analysis of the same runs);
with --figures the pictures go to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core, so a BLAS library spreading a
# single process over every core would only make them fight. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from contextlib import closing  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from numpy.typing import ArrayLike  # noqa: E402

from neurodrive.core.nn.dag import DagNetwork, dag_forward  # noqa: E402
from neurodrive.core.nn.io import AnyNetwork  # noqa: E402
from neurodrive.env.experts import ScriptedExpert  # noqa: E402
from neurodrive.env.policies import network_policy  # noqa: E402
from neurodrive.env.sensors import OBSERVATION_NAMES  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment.baselines import make_baselines  # noqa: E402
from neurodrive.experiment.compare import (  # noqa: E402
    BUDGETS,
    Checkpoint,
    RunSeries,
    budget_table,
    run_series,
    select_checkpoint,
    selection_steps,
    step_hold_curve,
)
from neurodrive.experiment.config import load_config, parse_config, resolved  # noqa: E402
from neurodrive.experiment.db import DB_NAME, connect, run_folders, runs_of_study  # noqa: E402
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, EXAM_V1, exam_track  # noqa: E402
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    train_ga_run,
    train_neat_run,
)
from neurodrive.experiment.stats import summarise  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.explain.dag import dag_change, dag_receipt, dag_sensitivity  # noqa: E402
from neurodrive.learn.supervised.dagger import ExpertLabelled  # noqa: E402
from neurodrive.learn.supervised.demos import driven_steps  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S8b_results.json"
S8A_RESULTS_FILE = ROOT / "docs" / "studies" / "S8a_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CONFIGS = ROOT / "configs"

STUDY = "S8b"
GA_STUDY = "S8a"  # the reused GA arm's study
SEEDS = tuple(range(20, 30))  # S8a's seeds: fresh for NEAT (9B.4a used 0-1) and the small GA
RANDOM_SEEDS = tuple(range(10))  # the random-network baseline, as in every study
BUDGET_STEPS = 40_000_000  # S6's, S7's and S8a's budget
NEVER_LOG = math.log10(10 * BUDGET_STEPS)  # log10 E_lap of a run that never laps: 8.602
NO_LAP_S = 92.0  # L of a checkpoint with no finished training drive: the 2-lap time limit
START_K = 16  # the minimal NEAT network: 14 wires + 2 output biases
LARGE_K = 434  # [7, 16, 16, 2]
GA_MUTATION_RATE = 0.02  # configs/ga.yaml
GA_SMALL_MUTATION_RATE = GA_MUTATION_RATE * LARGE_K / START_K  # 0.5425: ~8.7 genes per child
BOOTSTRAP_SEED = 2026
SATURATED = 0.95  # |a| above this: a tanh neuron at its limit (GLOSSARY: saturation)
FPS = 30  # physics steps per second
MOMENTS = (("one_second_before", FPS), ("half_second_before", FPS // 2), ("last_step", 1))
TRAINING_TRACK = "train_loop_01"
HELDOUT_TRACKS = ("hairpins_01", "monza_ccw", "sweeper_01", "train_loop_01_mirror")
INF = math.inf

_NO_LIMIT = {"budget.units": None, "budget.env_steps": BUDGET_STEPS}
# name -> how it is made (``changes`` lists every difference from the shipped config; ``study`` is
# the study whose runs it reads).
ARMS: dict[str, dict[str, Any]] = {
    "neat": dict(method="neat", config=CONFIGS / "neat.yaml", changes=dict(_NO_LIMIT), study=STUDY),
    "neat_fixed": dict(
        method="neat",
        config=CONFIGS / "neat.yaml",
        changes={
            **_NO_LIMIT,
            "mutation.add_node_rate": 0.0,
            "mutation.add_connection_rate": 0.0,
        },
        study=STUDY,
    ),
    "ga_small": dict(
        method="ga",
        config=CONFIGS / "ga.yaml",
        changes={
            **_NO_LIMIT,
            "network.layer_sizes": [7, 2],
            "variation.mutation_rate": GA_SMALL_MUTATION_RATE,
        },
        study=STUDY,
    ),
    "ga": dict(method="ga", config=CONFIGS / "ga.yaml", changes=dict(_NO_LIMIT), study=GA_STUDY),
}
NEW_ARMS = ("neat", "neat_fixed", "ga_small")  # trained by this study
NEAT_ARMS = ("neat", "neat_fixed")
TRAINERS = {"neat": train_neat_run, "neat_fixed": train_neat_run, "ga_small": train_ga_run}


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path (scripts/ is not a package): S7's
    statistics helpers, S7 follow-up's drive helpers and S8a's E_lap are reused unchanged."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tag_of(arm: str, seed: int) -> str:
    """The run tag: ``s8b-<arm>-s<seed>``, or S8a's ``s8a-ga-s<seed>`` for the reused GA arm."""
    return f"s8a-ga-s{seed}" if arm == "ga" else f"s8b-{arm}-s{seed}"


def arm_of(tag: str, study: str | None) -> str | None:
    """The arm of a run with ``tag`` made for ``study`` (None for anything else: a baseline,
    another study's run, the browser tests' ``e2e`` runs). The GA arm is S8a's GA and only
    that; the new arms are S8b's only."""
    for arm, spec in ARMS.items():
        if spec["study"] != study:
            continue
        prefix = tag_of(arm, 0)[:-1]  # "s8b-<arm>-s" or "s8a-ga-s"
        if tag.startswith(prefix) and tag[len(prefix) :].isdigit():
            return arm
    return None


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_config(arm: str, seed: int):
    """The config of ``arm`` for ``seed``: the shipped YAML with exactly the arm's ``changes``
    (dotted keys), tagged as :func:`tag_of` says."""
    spec = ARMS[arm]
    data = resolved(load_config(spec["config"]))
    for key, value in spec["changes"].items():
        *path, last = key.split(".")
        section = data
        for part in path:
            section = section[part]
        section[last] = value
    return parse_config(data, seed=seed, tag=tag_of(arm, seed))


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S8b run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def _train_job(job: tuple[str, int, str, str]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, runs_dir = job
    unfinished = [
        p for s, p in study_runs(Path(runs_dir)).get(tag_of(arm, seed), []) if s != "completed"
    ]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config()), store)
    else:
        meta = {"sweep": sweep_id, "study": STUDY}
        store = TRAINERS[arm](study_config(arm, seed), runs_dir, extra_meta=meta).store
    metrics = store.read_metrics()
    last = metrics[-1]
    print(
        f"{datetime.now():%H:%M:%S} {arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, best fitness {last['best_fitness']:.3f}, "
        f"{last['wall_clock_s'] / 60:.1f} min training",
        flush=True,
    )
    return store.path.name


def _baselines_job(runs_dir: str) -> list[str]:
    runs = make_baselines(runs_dir, seeds=RANDOM_SEEDS, study=STUDY)
    return [r.store.path.name for r in runs]


def train(runs_dir: Path, workers: int, arms: tuple[str, ...]) -> None:
    """Make the missing runs of the new arms (and finish killed ones), several processes side by
    side. Every run depends only on its own config and seed, so running them together changes no
    number, only the wall-clock times. The GA arm is S8a's and is never trained here."""
    found = study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = []
    for seed in SEEDS:  # seed-major: the three arms of a seed run under the same load
        for arm in (a for a in NEW_ARMS if a in arms):
            if any(s == "completed" for s, _ in found.get(tag_of(arm, seed), [])):
                continue
            jobs.append((arm, seed, f"{when}-{ARMS[arm]['method']}-s8b-{arm}", str(runs_dir)))
    have_baselines = any(
        s == "completed" and arm_of(tag, STUDY) is None
        for tag, runs in found.items()
        for s, _ in runs
    )
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs to make with {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        baselines = None if have_baselines else pool.submit(_baselines_job, str(runs_dir))
        list(pool.map(_train_job, jobs))
        if baselines is not None:
            print(f"baselines: {len(baselines.result())} runs", flush=True)
    print(f"{datetime.now():%H:%M:%S} training done", flush=True)


# ── reading the runs ────────────────────────────────────────────────────────────────────────


def find_runs(runs_dir: Path) -> dict[str, Any]:
    """S8b's run folders and S8a's GA runs: {arm: {seed: path}} and S8b's baselines. Stops with a
    message when a run is missing, unfinished or repeated. Any other run is ignored."""
    arms: dict[str, dict[int, list[Path]]] = {a: {} for a in ARMS}
    baselines: dict[str, dict[Any, list[Path]]] = {}
    for path in run_folders(runs_dir):
        store = RunStore.open(path)
        meta = store.read_meta()
        study = meta.get("study")
        arm = arm_of(meta.get("tag", ""), study)
        if study != STUDY and arm is None:
            continue
        if meta["status"] != "completed":
            raise SystemExit(f"{path.name} is {meta['status']}; finish it (--train) first")
        seed = store.read_config().get("seed")
        if arm is not None:
            arms[arm].setdefault(seed, []).append(path)
        else:
            baselines.setdefault(meta["method"], {}).setdefault(seed, []).append(path)
    for arm, by_seed in arms.items():
        if set(by_seed) != set(SEEDS) or any(len(p) > 1 for p in by_seed.values()):
            raise SystemExit(f"S8b needs exactly one {arm} run for each of seeds {list(SEEDS)}")
    wanted = {"random_network": set(RANDOM_SEEDS), "hand_neuron": {None}, "scripted_expert": {None}}
    for method, seeds in wanted.items():
        got = baselines.get(method, {})
        if set(got) != seeds or any(len(p) > 1 for p in got.values()):
            raise SystemExit(
                f"S8b needs exactly one {method} baseline for each of {sorted(seeds, key=str)}"
            )
    return {
        "arms": {a: {s: p[0] for s, p in sorted(by.items())} for a, by in arms.items()},
        "baselines": {m: {s: p[0] for s, p in by.items()} for m, by in baselines.items()},
    }


def e_lap(series: RunSeries) -> float:
    """S8a's E_lap: environment steps at the first examined checkpoint with T = 1 (or inf)."""
    return script("study_s8a").e_lap(series)


def log_e_lap(value: float) -> float:
    """S8a's log10 E_lap, a run that never laps counting as 10 x the budget (8.602)."""
    return script("study_s8a").log_e_lap(value)


def chosen(series: RunSeries) -> Checkpoint:
    """The checkpoint S8b reports (as S7 and S8a): highest training completion, then training
    median progress, then the earliest. It reads no held-out number."""
    return select_checkpoint(series, "training")


def lap_or_limit(lap_s: float | None) -> float:
    """L: the training lap in seconds, or NO_LAP_S (92 s, the 2-lap time limit) when no drive
    finished, so a checkpoint that never finishes counts as slower than any that does."""
    return NO_LAP_S if lap_s is None else float(lap_s)


def network_size(network: AnyNetwork) -> dict[str, int]:
    """K (weights + biases) and H (hidden neurons) of a checkpoint's network. A NEAT network:
    K = enabled wires + hidden neurons + outputs (one bias per computing node). A layered one:
    every weight and bias; H = the neurons of its hidden layers."""
    if isinstance(network, DagNetwork):
        return {
            "K": network.n_wires + len(network.nodes),
            "H": len(network.nodes) - network.n_outputs,
        }
    sizes = network.spec.layer_sizes
    return {"K": network.n_parameters, "H": int(sum(sizes[1:-1]))}


def checkpoint_record(store: RunStore, c: Checkpoint) -> dict[str, Any]:
    """One reported checkpoint: its unit, exam numbers, budgets, card details, L and size."""
    details = script("study_s7").card_details(store, c.unit)
    return {
        "unit": c.unit,
        "T": c.exam["training_completion"],
        "training_progress": c.exam["training_progress"],
        "P": c.exam["heldout_progress"],
        "C": c.exam["heldout_completion"],
        "crash": c.exam["heldout_crash"],
        "E": c.budget["env_steps"],
        "budget": {b: c.budget[b] for b in BUDGETS},
        "L": lap_or_limit(details["training_lap_s"]),
        **details,
        **network_size(store.load_checkpoint(c.unit)),
    }


NEAT_HISTORY_KEYS = (
    "champion_parameters",
    "champion_hidden",
    "mean_parameters",
    "max_hidden",
    "species",
    "threshold",
    "innovations",
)


def native_history(store: RunStore, method: str) -> dict[str, Any]:
    """The run's own metric per generation (best fitness so far), for its own panel; for NEAT
    also the sizes, the species and the threshold of every generation."""
    metrics = store.read_metrics()
    out: dict[str, Any] = {
        "unit": [int(m["unit"]) for m in metrics],
        "env_steps": [int(m["env_steps_total"]) for m in metrics],
        "best_fitness": [float(m["best_fitness"]) for m in metrics],
    }
    if method == "neat":
        for key in NEAT_HISTORY_KEYS:
            out[key] = [m[key] for m in metrics]
    return out


def node_name(node: int) -> str:
    """An input by its observation name, a computing node by its NEAT id (as the Network view)."""
    return OBSERVATION_NAMES[node] if node < len(OBSERVATION_NAMES) else f"node {node}"


def what_grew(old: DagNetwork, new: DagNetwork) -> dict[str, Any]:
    """From checkpoint ``old`` to ``new``, matched by gene (``dag_change``): the neurons and wires
    added and the wires switched off; and every hidden neuron of ``new`` with what feeds it and
    what it feeds."""
    change = dag_change(old, new)
    added = [(s, t) for s, t, n in zip(new.sources, new.targets, change.wire_new, strict=True) if n]
    outputs = set(new.output_ids)
    hidden = [n for n in new.nodes if n not in outputs]
    return {
        "new_neurons": list(change.new_nodes),
        "new_wires": [[s, t] for s, t in added],
        "removed_wires": [list(p) for p in change.removed_wires],
        "hidden": [
            {
                "node": h,
                "from": [
                    node_name(s) for s, t in zip(new.sources, new.targets, strict=True) if t == h
                ],
                "to": [
                    "steer"
                    if t == new.output_ids[0]
                    else "throttle"
                    if t in outputs
                    else node_name(t)
                    for s, t in zip(new.sources, new.targets, strict=True)
                    if s == h
                ],
            }
            for h in hidden
        ],
    }


def run_record(path: Path) -> dict[str, Any]:
    """What one run did: every examined checkpoint, the rule's and the last checkpoint (exam
    numbers, L, K, H), E_lap, the selection steps, the totals, its own metric per generation and,
    for NEAT, what grew between the two checkpoints."""
    store = RunStore.open(path)
    series = run_series(store)
    if series is None:
        raise SystemExit(f"{path.name} has no exam card")
    meta = store.read_meta()
    rule, last = chosen(series), select_checkpoint(series, "last")
    out = {
        "run_id": series.run_id,
        "seed": series.seed,
        "method": series.method,
        "series": series,
        "rule": checkpoint_record(store, rule),
        "last": checkpoint_record(store, last),
        "e_lap": e_lap(series),
        "exams": len(series.checkpoints),
        "selection_steps": selection_steps(series, "training"),
        "total": series.run_total(),
        "generations": len(store.read_metrics()),
        "native": native_history(store, series.method),
        "training_wall_clock_s": float(store.read_metrics()[-1]["wall_clock_s"]),
        "exam_wall_clock_s": meta.get("exam_wall_clock_s"),
        "git_commit": meta.get("git_commit"),
        "git_dirty": meta.get("git_dirty"),
    }
    if series.method == "neat":
        out["grew"] = what_grew(store.load_checkpoint(rule.unit), store.load_checkpoint(last.unit))
    return out


# ── the hypotheses ──────────────────────────────────────────────────────────────────────────


def unpaired(a: list[float], b: list[float]) -> dict[str, Any]:
    """median(a) − median(b), each arm's seeds resampled on their own (S7's helper)."""
    return script("study_s7").unpaired(a, b, seed=BOOTSTRAP_SEED)


def paired(a: list[float], b: list[float]) -> dict[str, Any]:
    """The median of the per-seed differences a[i] − b[i], the seeds resampled (S7's helper)."""
    return script("study_s7").paired(a, b, seed=BOOTSTRAP_SEED)


def by_seed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: r["seed"])


def hypotheses(records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Every pre-registered rule (task 9B.6 Brief, ADR-082) on ``records`` = {arm: [run record
    per seed]}. Each entry holds what it compared, the estimate and interval, and ``supported``
    (the expected sign and an interval excluding 0)."""

    def at(arm: str, where: str, key: str) -> list[float]:
        return [r[where][key] for r in by_seed(records[arm])]

    grow, fixed = by_seed(records["neat"]), by_seed(records["neat_fixed"])
    if [r["seed"] for r in grow] != [r["seed"] for r in fixed]:
        raise ValueError("T1 and G2 pair neat with neat_fixed by seed: they need the same seeds")
    out: dict[str, Any] = {}
    lap = {arm: [log_e_lap(r["e_lap"]) for r in records[arm]] for arm in ("neat", "ga")}
    d = unpaired(lap["neat"], lap["ga"])
    out["L1"] = {
        "compares": "median log10 E_lap(neat) - median log10 E_lap(ga) (never = 10 x budget)",
        **d,
        "steps_ratio": 10 ** d["estimate"],
        "supported": d["ci"][1] < 0,
    }
    k = at("neat", "last", "K")
    d = paired(k, [float(START_K)] * len(k))
    out["C1"] = {"compares": f"median K_last(neat) - {START_K}", **d, "supported": d["ci"][0] > 0}
    d = paired(at("neat_fixed", "last", "L"), at("neat", "last", "L"))
    out["T1"] = {
        "compares": f"paired L_last(neat_fixed) - L_last(neat), s (no lap = {NO_LAP_S:g} s)",
        **d,
        "supported": d["ci"][0] > 0,
    }
    d = paired(at("neat_fixed", "last", "P"), at("neat", "last", "P"))
    out["G2"] = {
        "compares": "paired P_last(neat_fixed) - P_last(neat)",
        **d,
        "supported": d["ci"][0] > 0,
    }
    d = unpaired(at("neat", "rule", "P"), at("ga", "rule", "P"))
    out["G1"] = {
        "compares": "median P(neat) - median P(ga), rule",
        **d,
        "supported": d["ci"][0] > 0,
    }
    d = unpaired(at("ga_small", "rule", "P"), at("ga", "rule", "P"))
    out["Z1"] = {
        "compares": "median P(ga_small) - median P(ga), rule",
        **d,
        "supported": d["ci"][0] > 0,
    }
    d = paired(at("neat", "rule", "P"), at("neat", "last", "P"))
    out["R3"] = {"compares": "paired P(rule) - P(last), neat", **d, "supported": d["ci"][0] > 0}
    return out


# ── summaries, curves, references, sizes ────────────────────────────────────────────────────


def band(values: list[float]) -> dict[str, float]:
    s = summarise(values)
    return {"median": s.median, "q1": s.q1, "q3": s.q3, "n": len(values)}


def _summary(s) -> dict[str, float] | None:
    return None if s is None else {"median": s.median, "q1": s.q1, "q3": s.q3}


def arm_summary(arm_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Median and IQR over the seeds of every reported number, at both checkpoints."""
    out: dict[str, Any] = {}
    for where in ("rule", "last"):
        rows = [r[where] for r in arm_records]
        keys = ("unit", "T", "P", "C", "crash", "E", "L", "K", "H")
        part = {k: band([row[k] for row in rows]) for k in keys}
        part["training_lap_seeds"] = sum(row["training_lap_s"] is not None for row in rows)
        part["seeds_with_hidden"] = sum(row["H"] > 0 for row in rows)
        part["tracks"] = {
            t: {
                "progress": band([row["tracks"][t]["progress"] for row in rows]),
                "completion": band([row["tracks"][t]["completion"] for row in rows]),
                "seeds_finishing": sum(row["tracks"][t]["completion"] > 0 for row in rows),
            }
            for t in HELDOUT_TRACKS
        }
        out[where] = part
    xs = [r["e_lap"] for r in arm_records]
    median_inf = script("study_s7").median_inf
    out["e_lap"] = {
        "median": None if median_inf(xs) == INF else median_inf(xs),
        "per_seed": [None if x == INF else x for x in xs],
        "seeds_lapping": sum(x < INF for x in xs),
        "log10": band([log_e_lap(x) for x in xs]),
    }
    out["exams"] = band([r["exams"] for r in arm_records])
    out["generations"] = band([r["generations"] for r in arm_records])
    out["exam_wall_clock_s"] = band([r["exam_wall_clock_s"] or 0.0 for r in arm_records])
    out["training_wall_clock_s"] = band([r["training_wall_clock_s"] for r in arm_records])
    out["training_s_per_million_steps"] = band(
        [r["training_wall_clock_s"] / (r["total"]["env_steps"] / 1e6) for r in arm_records]
    )
    out["seeds_T1_at_last"] = sum(r["last"]["T"] >= 1.0 for r in arm_records)
    series = [r["series"] for r in arm_records]
    table = budget_table(series, [chosen(s) for s in series], "training")
    out["budget"] = {
        "run": {b: _summary(s) for b, s in table.run.items()},
        "checkpoint": {b: _summary(s) for b, s in table.checkpoint.items()},
        "selection_steps": _summary(table.selection_steps),
        "unspent": table.unspent,
    }
    if all("grew" in r for r in arm_records):
        out["grew"] = {
            "new_neurons": band([len(r["grew"]["new_neurons"]) for r in arm_records]),
            "new_wires": band([len(r["grew"]["new_wires"]) for r in arm_records]),
            "removed_wires": band([len(r["grew"]["removed_wires"]) for r in arm_records]),
        }
        last = [r["native"] for r in arm_records]
        out["sizes_over_run"] = {
            "largest_champion_K": band([max(n["champion_parameters"]) for n in last]),
            "largest_population_H": band([max(n["max_hidden"]) for n in last]),
            "mean_population_K_last": band([n["mean_parameters"][-1] for n in last]),
            "species_last": band([n["species"][-1] for n in last]),
            "species_range": [
                min(min(n["species"]) for n in last),
                max(max(n["species"]) for n in last),
            ],
            "threshold_range": [
                min(min(n["threshold"]) for n in last),
                max(max(n["threshold"]) for n in last),
            ],
            "innovations_last": band([n["innovations"][-1] for n in last]),
        }
    return out


def curves(arm_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Step-hold curves (compare.step_hold_curve) of P and T against E and training time."""
    members = [r["series"] for r in arm_records]
    out: dict[str, Any] = {}
    for budget in ("env_steps", "wall_clock"):
        for metric in ("heldout_progress", "training_completion"):
            c = step_hold_curve(members, budget, metric)
            out[f"{metric}@{budget}"] = {
                "x": c.x,
                "median": c.median,
                "q1": c.q1,
                "q3": c.q3,
                "flat": c.flat,
            }
    return out


def size_and_generality(records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Descriptive (no hypothesis): Spearman's rank correlation between K and P at the last
    checkpoint over the NEAT runs, and every run's (K, P) at both checkpoints for the figure."""
    rank = script("study_s7_followup").rank_correlation
    neat = by_seed(records["neat"])
    return {
        "neat_last_spearman_K_P": rank(
            [r["last"]["K"] for r in neat], [r["last"]["P"] for r in neat]
        ),
        "points": {
            arm: [
                {
                    "seed": r["seed"],
                    "K_rule": r["rule"]["K"],
                    "P_rule": r["rule"]["P"],
                    "K_last": r["last"]["K"],
                    "P_last": r["last"]["P"],
                }
                for r in by_seed(rs)
            ]
            for arm, rs in records.items()
        },
    }


def references() -> dict[str, Any]:
    """Reference rows, other studies' results files: ES (S8a, η 0.05, the same seeds, budget and
    exam) and random search (S7, seeds 10-19)."""
    s8a = json.loads(S8A_RESULTS_FILE.read_text(encoding="utf-8"))
    es = s8a["arms"]["es"]
    return {
        "es_s8a": {
            "source": "docs/studies/S8a_results.json, arm es (eta 0.05), seeds 20-29",
            "e_lap_median": es["e_lap"]["median"],
            "seeds_lapping": es["e_lap"]["seeds_lapping"],
            "rule": {k: es["rule"][k]["median"] for k in ("T", "P", "C")},
            "last": {k: es["last"][k]["median"] for k in ("T", "P", "C")},
            "K": LARGE_K,
        },
        "random_search_s7": script("study_s8a").random_search_reference(),
    }


# ── the failure, read the way the Network view reads a DAG ──────────────────────────────────


def _r(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def pick_failure(neat_records: list[dict[str, Any]]) -> dict[str, Any]:
    """The rule fixed in the task 9B.6 Brief: the ``neat`` last checkpoint with the most hidden
    neurons (ties: the most parameters, then the lowest seed)."""
    r = min(neat_records, key=lambda r: (-r["last"]["H"], -r["last"]["K"], r["seed"]))
    return {
        "seed": r["seed"],
        "run_id": r["run_id"],
        "last_unit": r["last"]["unit"],
        "rule_unit": r["rule"]["unit"],
        "H": r["last"]["H"],
        "K": r["last"]["K"],
    }


def worst_heldout_episode(card: dict[str, Any]) -> dict[str, Any]:
    """The held-out episode with the lowest progress (ties: the exam's track order, then the
    earliest start), with its track's name."""
    order = {t: i for i, t in enumerate(EXAM_V1.tracks)}
    rows = [
        (e["progress_frac"], order[t["track"]], e["start_index"], t["track"], e)
        for t in card["tracks"]
        if t["split"] == "heldout"
        for e in t["episodes"]
    ]
    p, _, _, track, episode = min(rows, key=lambda x: x[:3])
    return {"track": track, **episode}


def replay(network: AnyNetwork, track_name: str, car: int) -> dict[str, Any]:
    """Drive the exam's starts on ``track_name`` again exactly as the exam did (any network, via
    ``network_policy``), recording the expert's label for every state beside the network's action
    (the labels never steer), and return car ``car``'s drive."""
    track = Track.from_json(DEFAULT_TRACKS_DIR / f"{track_name}.json")
    labelled: list[ExpertLabelled] = []

    def policy_for(world):
        labelled.append(ExpertLabelled(network_policy(network), ScriptedExpert(world)))
        return labelled[0]

    part, recording = exam_track(track, policy_for, EXAM_V1)
    n = int(driven_steps(recording)[car])
    labels = np.array(labelled[0].labels).reshape(-1, recording.n_cars, 2)
    return {
        "track": track,
        "episode": part.episodes[car],
        "steps": n,
        "observation": recording.observation[:n, car],
        "action": recording.action[:n, car],
        "label": labels[:n, car],
        "v": recording.v[: n + 1, car],
    }


def dag_reading(network: DagNetwork, observation: ArrayLike) -> dict[str, Any]:
    """What the Network view shows for a DAG at one observation: the outputs, every hidden
    neuron's value and the share saturated, the steering output's receipt (its three largest
    wire contributions c = w a, naming the source) and its sensitivity to each input."""
    trace = dag_forward(network, observation)
    outputs = set(network.output_ids)
    hidden = [n for n in network.nodes if n not in outputs]
    values = {n: float(trace.value(n)) for n in hidden}
    steer = dag_receipt(network, trace, network.output_ids[0])
    top = np.argsort(-np.abs(steer.contributions), kind="stable")[:3]
    s = dag_sensitivity(network, observation)
    return {
        "output": [_r(v) for v in trace.output],
        "hidden": {node_name(n): _r(v) for n, v in values.items()},
        "saturated_share": _r(np.mean([abs(v) > SATURATED for v in values.values()]))
        if hidden
        else None,
        "steer_receipt": {
            "z": _r(steer.z),
            "bias": _r(steer.bias),
            "top": [
                {
                    "from": node_name(steer.sources[i]),
                    "value": _r(steer.inputs[i]),
                    "weight": _r(steer.contributions[i] / steer.inputs[i])
                    if steer.inputs[i] != 0
                    else None,
                    "contribution": _r(steer.contributions[i]),
                }
                for i in top
            ],
        },
        "steer_sensitivity": {OBSERVATION_NAMES[k]: _r(v, 3) for k, v in enumerate(s[0])},
        "throttle_sensitivity": {OBSERVATION_NAMES[k]: _r(v, 3) for k, v in enumerate(s[1])},
    }


def _same_start(network: AnyNetwork, track: str, car: int) -> dict[str, Any]:
    d = replay(network, track, car)
    n = d["steps"]
    return {
        **{k: d["episode"][k] for k in ("status", "steps", "progress_frac", "end_s_m")},
        "max_speed_mps": _r(d["v"][: n + 1].max(), 2),
    }


def failure(runs_dir: Path, records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The picked checkpoint's worst held-out drive, driven again and read at 1 s, 0.5 s and 1
    step before it ended; the same start driven by its rule checkpoint and by the same seed's
    ``neat_fixed`` last checkpoint; what grew from the rule's checkpoint to the last."""
    follow = script("study_s7_followup")
    pick = pick_failure(records["neat"])
    store = RunStore.open(runs_dir / pick["run_id"])
    card = json.loads(
        (store.path / "exams" / f"unit_{pick['last_unit']}.json").read_text(encoding="utf-8")
    )
    worst = worst_heldout_episode(card)
    track, car = worst["track"], int(worst["start_index"])
    network = store.load_checkpoint(pick["last_unit"])
    drive = replay(network, track, car)
    n = drive["steps"]
    moments = {}
    for name, back in MOMENTS:
        t = max(0, n - back)
        obs = drive["observation"][t]
        moments[name] = {
            "step": t,
            "time_s": _r(t / FPS, 2),
            "rays_m": [_r(o * 50.0, 1) for o in obs[:5]],  # o1..o5 = distance / 50 m
            "speed_mps": _r(drive["v"][t], 2),
            "heading_error_deg": _r(obs[6] * 180.0, 1),  # o7 = heading error / pi
            "network_action": [_r(v) for v in drive["action"][t]],
            "expert_label": [_r(v) for v in drive["label"][t]],
            "network_view": dag_reading(network, obs),
        }
    fixed = next(r for r in records["neat_fixed"] if r["seed"] == pick["seed"])
    fixed_store = RunStore.open(runs_dir / fixed["run_id"])
    rec = next(r for r in records["neat"] if r["run_id"] == pick["run_id"])
    return {
        "pick": pick,
        "track": track,
        "start_index": car,
        "start_s0_m": _r(worst["start_s0_m"], 1),
        "start_lateral_m": _r(worst["start_lateral_m"], 1),
        "card": {k: worst[k] for k in ("status", "steps", "progress_frac", "end_s_m")},
        "replay": {k: drive["episode"][k] for k in ("status", "steps", "progress_frac")},
        "same_as_the_card": drive["episode"]["status"] == worst["status"]
        and drive["episode"]["steps"] == worst["steps"],
        "max_speed_mps": _r(drive["v"].max(), 2),
        "end": follow.where_on_track(drive["track"], float(drive["episode"]["end_s_m"])),
        "moments": moments,
        "rule_checkpoint_same_start": _same_start(
            store.load_checkpoint(pick["rule_unit"]), track, car
        ),
        "neat_fixed_last_same_start": {
            "run_id": fixed["run_id"],
            "unit": fixed["last"]["unit"],
            **_same_start(fixed_store.load_checkpoint(fixed["last"]["unit"]), track, car),
        },
        "grew": rec["grew"],
        "network_last": {"K": rec["last"]["K"], "H": rec["last"]["H"], "L": rec["last"]["L"]},
        "network_rule": {"K": rec["rule"]["K"], "H": rec["rule"]["H"], "L": rec["rule"]["L"]},
    }


def never_lapped(records: dict[str, list[dict[str, Any]]]) -> list[dict]:
    """Every run whose E_lap is infinite: its generations, steps and best fitness at the end."""
    return [
        {
            "arm": arm,
            "seed": r["seed"],
            "run_id": r["run_id"],
            "generations": r["generations"],
            "env_steps": r["total"]["env_steps"],
            "best_fitness_last": r["native"]["best_fitness"][-1],
            "T_rule": r["rule"]["T"],
        }
        for arm in ARMS
        for r in by_seed(records[arm])
        if r["e_lap"] == INF
    ]


def database_check(runs_dir: Path, s8b_ids: list[str], ga_ids: list[str]) -> dict[str, Any]:
    """Does the SQLite mirror list exactly the S8b run folders, and S8a's GA runs?"""
    with closing(connect(runs_dir / DB_NAME)) as db:
        listed = sorted(runs_of_study(db, STUDY))
        s8a = set(runs_of_study(db, GA_STUDY))
    return {
        "listed": len(listed),
        "folders": len(s8b_ids),
        "same": listed == sorted(s8b_ids),
        "ga_runs_listed_under_s8a": all(i in s8a for i in ga_ids),
    }


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Read every S8b run and S8a's GA runs, test the hypotheses, write ``S8b_results.json``."""
    found = find_runs(runs_dir)
    records = {arm: [run_record(found["arms"][arm][s]) for s in SEEDS] for arm in ARMS}
    ids = {a: sorted(r["run_id"] for r in rs) for a, rs in records.items()}
    new_ids = sorted(i for a in NEW_ARMS for i in ids[a])
    baselines = script("study_s7").baseline_values(found)
    commits = sorted(
        {(a, r["git_commit"], r["git_dirty"]) for a, rs in records.items() for r in rs},
        key=lambda x: (x[0], x[1] or "", bool(x[2])),
    )
    keep = ("run_id", "seed", "rule", "last", "e_lap", "exams", "selection_steps", "total")
    made = {
        "study": STUDY,
        "design": {
            "seeds": list(SEEDS),
            "budget_env_steps": BUDGET_STEPS,
            "never_log10": NEVER_LOG,
            "no_lap_s": NO_LAP_S,
            "start_K": START_K,
            "arms": {
                a: {
                    "method": s["method"],
                    "config": s["config"].relative_to(ROOT).as_posix(),
                    "changes": s["changes"],
                    "runs_of_study": s["study"],
                }
                for a, s in ARMS.items()
            },
            "checkpoint_rule": "training: highest T, then training median progress, earliest",
            "bootstrap": {"resamples": 10_000, "seed": BOOTSTRAP_SEED},
        },
        "hypotheses": hypotheses(records),
        "arms": {a: arm_summary(records[a]) for a in ARMS},
        "per_seed": {
            a: [
                {
                    **{k: r[k] for k in keep},
                    "generations": r["generations"],
                    "training_wall_clock_s": r["training_wall_clock_s"],
                    **({"grew": r["grew"]} if "grew" in r else {}),
                    "native": r["native"],
                }
                for r in records[a]
            ]
            for a in ARMS
        },
        "curves": {a: curves(records[a]) for a in ARMS},
        "size_and_generality": size_and_generality(records),
        "baselines": {**baselines, **references()},
        "failure": failure(runs_dir, records),
        "never_lapped": never_lapped(records),
        "run_ids": ids,
        # the short commit, as S4-S8a store it: a 40-digit hex string reads as a secret to the
        # detect-secrets hook
        "made_from": [{"arm": a, "git_commit": c and c[:7], "git_dirty": d} for a, c, d in commits],
        "database": database_check(runs_dir, new_ids + baselines["run_ids"], ids["ga"]),
    }
    made = script("study_s7")._finite(made)
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    n = sum(len(v) for v in made["run_ids"].values())
    print(f"S8b: {n} runs; written to {RESULTS_FILE.relative_to(ROOT)}")
    for arm, s in made["arms"].items():
        r, last, lap = s["rule"], s["last"], s["e_lap"]
        print(
            f"  {arm:10s} rule: P {r['P']['median']:.3f} [{r['P']['q1']:.3f}, {r['P']['q3']:.3f}]"
            f" K {r['K']['median']:.0f} unit {r['unit']['median']:.0f}"
            f" | last: P {last['P']['median']:.3f} T {last['T']['median']:.2f}"
            f" L {last['L']['median']:.1f} K {last['K']['median']:.0f} H {last['H']['median']:.0f}"
            f" | E_lap {lap['median']} ({lap['seeds_lapping']}/{lap['log10']['n']})"
            f" | generations {s['generations']['median']:.0f}"
        )
    for name, h in made["hypotheses"].items():
        extra = f" {h['estimate']:+.3f} [{h['ci'][0]:+.3f}, {h['ci'][1]:+.3f}]"
        print(f"  {name}: {'supported' if h['supported'] else 'not supported'}{extra}")
    f = made["failure"]
    print(
        f"  failure: {f['pick']['run_id']} unit {f['pick']['last_unit']} (H {f['pick']['H']}),"
        f" {f['track']} start {f['start_index'] + 1}: {f['replay']['status']} after"
        f" {f['replay']['steps']} steps (same as the card: {f['same_as_the_card']})"
    )


# ── figures ─────────────────────────────────────────────────────────────────────────────────

# The reference categorical palette in fixed slot order (S8a's: slot 3 for the GA); every series
# is also labelled directly, since the colours sit below 3:1 against white.
COLOURS = {"neat": "#257de0", "neat_fixed": "#f47230", "ga_small": "#8e5bd9", "ga": "#00b894"}
NAMES = {
    "neat": "NEAT (grows)",
    "neat_fixed": "NEAT, structure off",
    "ga_small": "GA [7, 2]",
    "ga": "GA [7, 16, 16, 2]",
}
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def draw_figures(made: dict[str, Any]) -> None:
    """S8b_seeds.png (E_lap and held-out P per seed), S8b_size.png (P against network size, and
    NEAT's champion size per generation), S8b_curves.png (T and P against environment steps) and
    S8b_native.png (each arm's own fitness in its own panel)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    arms = list(ARMS)
    rows = {a: len(arms) - 1 - i for i, a in enumerate(arms)}

    # 1. Per seed: steps to lap, and held-out progress at the rule's checkpoint.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    never_at = 10**NEVER_LOG
    for a in arms:
        xs = made["arms"][a]["e_lap"]["per_seed"]
        y = rows[a]
        ax1.scatter(
            [x if x is not None else never_at for x in xs],
            [y] * len(xs),
            s=36,
            color=COLOURS[a],
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
        )
        m = made["arms"][a]["e_lap"]["median"]
        if m is not None:
            ax1.plot([m, m], [y - 0.3, y + 0.3], color=INK, linewidth=2, zorder=4)
        ps = [r["rule"]["P"] for r in made["per_seed"][a]]
        ax2.scatter(
            ps, [y] * len(ps), s=36, color=COLOURS[a], edgecolor="white", linewidth=1.5, zorder=3
        )
        pm = made["arms"][a]["rule"]["P"]["median"]
        ax2.plot([pm, pm], [y - 0.3, y + 0.3], color=INK, linewidth=2, zorder=4)
    ax1.set_xscale("log")
    ax1.axvline(BUDGET_STEPS, color=INK_2, linestyle="--", linewidth=1, zorder=1)
    ax1.text(BUDGET_STEPS / 1.1, len(arms) - 0.4, "budget", ha="right", color=INK_2, fontsize=8)
    finite = [x for a in arms for x in made["arms"][a]["e_lap"]["per_seed"] if x is not None]
    if any(x is None for a in arms for x in made["arms"][a]["e_lap"]["per_seed"]):
        ax1.text(never_at, len(arms) - 0.4, "never", ha="center", color=INK_2, fontsize=8)
    else:
        ax1.set_xlim(min(finite) / 1.5, BUDGET_STEPS * 1.5)
    ax1.set_xlabel("environment steps to lap, E_lap (log scale)")
    ax1.set_title("Steps until all 10 training starts finish", loc="left", color=INK)
    b = made["baselines"]
    refs = [
        ("hand neuron", b["hand_neuron"]["P"]),
        ("ES (S8a)", b["es_s8a"]["rule"]["P"]),
    ]
    for i, (name, value) in enumerate(refs):
        ax2.axvline(value, color=INK_2, linestyle="--", linewidth=1, zorder=1)
        ax2.text(
            value + 0.008, len(arms) - 0.35 - 0.3 * i, name, va="center", color=INK_2, fontsize=8
        )
    ax2.set_xlim(0, 1.02)
    ax2.set_xlabel("held-out median progress P (share of 2 laps)")
    ax2.set_title("Held-out progress at the rule's checkpoint", loc="left", color=INK)
    for ax in (ax1, ax2):
        ax.set_yticks([rows[a] for a in arms], [NAMES[a] for a in arms])
        ax.set_ylim(-0.6, len(arms) - 0.15)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.text(0.01, 0.01, "Dots: seeds 20-29. Bars: medians.", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "S8b_seeds.png", dpi=150)
    plt.close(fig)

    # 2. Size: P against K at the last checkpoint (every run), and NEAT's champion size per
    # generation against environment steps.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    for a in arms:
        pts = made["size_and_generality"]["points"][a]
        ks = np.array([p["K_last"] for p in pts], dtype=float)
        ks = ks * (
            1 + 0.1 * (np.arange(ks.size) / max(ks.size - 1, 1) - 0.5)
        )  # spread, drawing only
        ax1.scatter(
            ks,
            [p["P_last"] for p in pts],
            s=36,
            color=COLOURS[a],
            edgecolor="white",
            linewidth=1.5,
            label=NAMES[a],
            zorder=3,
        )
    ax1.set_xscale("log")
    ax1.set_xticks([16, 25, 50, 100, 200, 434], ["16", "25", "50", "100", "200", "434"])
    ax1.minorticks_off()
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel("network size K at the last checkpoint (parameters, log scale)")
    ax1.set_ylabel("held-out progress P at the last")
    ax1.set_title("Generality against size", loc="left", color=INK)
    ax1.legend(frameon=False, loc="upper right", fontsize=8)
    for r in made["per_seed"]["neat"]:
        n = r["native"]
        ax2.step(
            n["env_steps"],
            n["champion_parameters"],
            where="post",
            color=COLOURS["neat"],
            alpha=0.6,
            linewidth=1,
        )
    ax2.axhline(START_K, color=COLOURS["neat_fixed"], linewidth=1.5, linestyle="--")
    ax2.text(
        1.2e5, START_K + 0.3, "start (and NEAT with structure off): 16", color=INK_2, fontsize=8
    )
    ax2.set_xscale("log")
    ax2.set_xlabel("environment steps E (log scale)")
    ax2.set_ylabel("champion's parameters K")
    ax2.set_title("NEAT's champion size, generation by generation", loc="left", color=INK)
    for ax in (ax1, ax2):
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.text(
        0.01,
        0.01,
        "Left: one dot per run (seeds 20-29), equal sizes spread so every dot shows. "
        "Right: one line per NEAT seed.",
        color=INK_2,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "S8b_size.png", dpi=150)
    plt.close(fig)

    # 3. T and P (median and IQR over seeds, step-hold) against environment steps.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for ax, metric, label in (
        (axes[0], "training_completion", "training-loop completion T"),
        (axes[1], "heldout_progress", "held-out median progress P"),
    ):
        for a in arms:
            c = made["curves"][a][f"{metric}@env_steps"]
            pts = [
                (x, m, lo, hi)
                for x, m, lo, hi in zip(c["x"], c["median"], c["q1"], c["q3"], strict=True)
                if x > 0
            ]
            if not pts:
                continue
            xs, ms, los, his = zip(*pts, strict=True)
            ax.fill_between(xs, los, his, step="post", color=COLOURS[a], alpha=0.15, linewidth=0)
            ax.step(xs, ms, where="post", color=COLOURS[a], linewidth=2, label=NAMES[a])
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("environment steps E (log scale)")
        ax.set_ylabel(label)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper left", fontsize=8)
    axes[0].set_title("What each seed would score if training stopped there", loc="left", color=INK)
    fig.text(
        0.01,
        0.01,
        "Lines: median of seeds 20-29 (each seed's latest examined checkpoint); bands: IQR.",
        color=INK_2,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "S8b_curves.png", dpi=150)
    plt.close(fig)

    # 4. Each arm's own fitness (best so far), in its own panel (never on a shared axis).
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    for ax, a in zip(axes, arms, strict=True):
        for r in made["per_seed"][a]:
            n = r["native"]
            ax.step(
                n["env_steps"], n["best_fitness"], where="post", color=COLOURS[a], alpha=0.6, lw=1
            )
        ax.set_xscale("log")
        ax.set_xlabel("environment steps E (log scale)")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{NAMES[a]}: best so far", loc="left", color=INK, fontsize=9)
    axes[0].set_ylabel("fitness on the 10 training starts\n(each arm's own metric)")
    fig.text(
        0.01,
        0.01,
        "One line per seed (20-29). Fitness above 1 means every start finished (1 + time bonus).",
        color=INK_2,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "S8b_native.png", dpi=150)
    plt.close(fig)
    print(
        f"figures: {FIGURES_DIR.relative_to(ROOT)}/S8b_seeds.png, S8b_size.png, S8b_curves.png, "
        "S8b_native.png"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the missing runs first")
    parser.add_argument("--only-train", action="store_true", help="skip the analysis")
    parser.add_argument("--workers", type=int, default=11, help="training processes at once")
    parser.add_argument("--arms", default=",".join(NEW_ARMS), help="arms to train, comma-separated")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.train:
        train(runs_dir, args.workers, tuple(a for a in args.arms.split(",") if a))
    if args.only_train:
        return
    made = analyse(runs_dir)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
