"""Study S11: which methods drive roads they have never seen?

Run from the repository root:

    uv run python scripts/study_s11.py --train --only-train --workers 11   # the missing runs
    uv run python scripts/study_s11.py --drive --workers 11                # drive and analyse
    uv run python scripts/study_s11.py                                     # only analyse
    uv run --with matplotlib python scripts/study_s11.py --only-figures    # redraw from the JSON

Design and hypotheses: the task 12.1 Brief and ADR-092, written before any S11 run; the write-up is
docs/studies/S11.md.

Every method trains on ``train_loop_01`` only, seeds 20-29, at most 10 M of total experience
(car-steps plus demonstration frames, all stages). Imitation, PPO and the hybrids are Study S10's
runs, the GA and ES S8a's, NEAT S8b's; DAgger, random search, REINFORCE and the actor-critic are
trained here.

**Two networks per run** (D2), both chosen with training-track numbers only, as in S10: ``normal``,
the protocol's rule (highest T, then progress, then the earliest), and ``fast`` (ties go to the
fastest training lap). A hybrid that continues a network has only ``fast``: the normal rule returns
its untouched start.

**The roads** (D3): tracks/generated/, 10 gentle and 10 tight ones, each also mirrored
(``neurodrive.env.generate``). Each network drives 10 starts on all 40: the exam's on an original,
and their mirror images on a mirrored road (1.5 m to the right where the exam has 1.5 m to the
left), so that M is 0 for a driver without a preferred side.

**The scores.** The progress of a drive runs from 0 to 1. Q is its average over the drives of a
band (or of all 40 roads), M = Q(originals) - Q(mirror images). One number per run; arms are
summarised by the median over the seeds.

**Clear** (:func:`contrast`): two bootstrap 95 % intervals must exclude 0 on the same side (10,000
resamples, seed 2026): one resamples the seeds, as every study does, the other resamples seeds and
roads together. A road and its mirror image always stay together, and both arms of a comparison
get the same resampled roads.

Numbers go to docs/studies/S11_results.json (the same bytes on every analysis of the same drives),
pictures to docs/studies/figures/ (``study_s11_figures.py``).
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import replace  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.nn.dag import DagNetwork  # noqa: E402
from neurodrive.core.rng import make_rng  # noqa: E402
from neurodrive.env.generate import tightest_radius  # noqa: E402
from neurodrive.env.policies import network_policy  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment.baselines import baseline_policy, make_baselines  # noqa: E402
from neurodrive.experiment.config import load_config, parse_config, resolved  # noqa: E402
from neurodrive.experiment.db import run_folders  # noqa: E402
from neurodrive.experiment.exam import (  # noqa: E402
    DEFAULT_TRACKS_DIR,
    EXAM_V1,
    TRAINING_TRACK,
    ExamSpec,
    exam_track,
)
from neurodrive.experiment.racing_line import Bend, bends  # noqa: E402
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    save_dagger_dataset,
    train_actor_critic_run,
    train_dagger_run,
    train_random_search_run,
    train_reinforce_run,
)
from neurodrive.experiment.store import RunStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"
ROADS_DIR = ROOT / "tracks" / "generated"
RESULTS_FILE = ROOT / "docs" / "studies" / "S11_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"

STUDY = "S11"
SEEDS = tuple(range(20, 30))
RANDOM_SEEDS = tuple(range(10))  # the random-network baseline, as in every study
BUDGET = 10_000_000  # X, all stages together (S10's, whose reader this study uses)
BOOTSTRAP_SEED = 2026
RESAMPLES = 10_000
FPS = 30  # physics steps per second
DATASET = "20261104-084617-expert-default"  # 39,338 expert frames, as in S7 and S10

_STEPS = {"budget.units": None, "budget.env_steps": BUDGET}
# The arms trained here, longest first: the shipped config and its changes.
TRAINED: dict[str, dict[str, Any]] = {
    "random_search": {"config": "random_search", "changes": _STEPS},
    "actor_critic": {"config": "actor_critic", "changes": _STEPS},
    "reinforce": {"config": "reinforce", "changes": _STEPS},
    "dagger": {"config": "dagger_wide", "changes": {"data.dataset": DATASET}},
}
TRAINERS = {
    "random_search": train_random_search_run,
    "actor_critic": train_actor_critic_run,
    "reinforce": train_reinforce_run,
    "dagger": train_dagger_run,
}
# Arms whose runs exist: the study that made them. Their tags are <study>-<arm>-s<seed>.
REUSED = {
    "imitation": "S10",
    "ga": "S8a",
    "es": "S8a",
    "neat": "S8b",
    "ppo": "S10",
    "imitation_ga": "S10",
    "imitation_ppo": "S10",
    "ga_ppo": "S10",
    "ga_student": "S10",
}
SCRATCH = (  # the nine methods that start from random weights
    *("imitation", "dagger", "random_search", "ga", "es", "neat"),
    *("reinforce", "actor_critic", "ppo"),
)
HYBRIDS = ("imitation_ga", "imitation_ppo", "ga_ppo", "ga_student")
ARMS = (*SCRATCH, *HYBRIDS)
ONLY_FAST = ("imitation_ga", "imitation_ppo", "ga_ppo")  # they continue a network
RULES = {"normal": "shipped", "fast": "lap"}  # our name -> study_s10.pick's
# Weights of (gentle roads, tight roads) in a score.
BANDS = {"all": (0.5, 0.5), "gentle": (1.0, 0.0), "tight": (0.0, 1.0)}
GENTLE_MINUS_TIGHT = (1.0, -1.0)


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path (scripts/ is not a package): S10's
    reader and checkpoint rules, S7's statistics and S9's labelled drive are reused unchanged."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── training ────────────────────────────────────────────────────────────────────────────────


def tag_of(arm: str, seed: int) -> str:
    return f"s11-{arm}-s{seed}"


def arm_of(tag: str) -> tuple[str, int] | None:
    """(arm, seed) of a run tag, or None for anything else (a baseline)."""
    for arm in TRAINED:
        prefix = f"s11-{arm}-s"
        if tag.startswith(prefix) and tag[len(prefix) :].isdigit():
            return arm, int(tag[len(prefix) :])
    return None


def study_config(arm: str, seed: int):
    """The config of ``arm`` for ``seed``: the shipped YAML with exactly the arm's ``changes``."""
    data = resolved(load_config(CONFIGS / f"{TRAINED[arm]['config']}.yaml"))
    for key, value in TRAINED[arm]["changes"].items():
        *path, last = key.split(".")
        section = data
        for part in path:
            section = section[part]
        section[last] = value
    return parse_config(data, seed=seed, tag=tag_of(arm, seed))


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S11 run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def _train_job(job: tuple[str, int, str, str]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, folder = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(tag_of(arm, seed), []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        learner = learner_from_config(store.read_config(), runs_dir=runs_dir)
        resume(learner, store)
        if arm == "dagger":
            save_dagger_dataset(store, learner)
    else:
        meta = {"sweep": sweep_id, "study": STUDY}
        store = TRAINERS[arm](study_config(arm, seed), runs_dir, extra_meta=meta).store
    metrics = store.read_metrics()
    last = metrics[-1]
    return (
        f"{arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, {last['wall_clock_s'] / 60:.1f} min training"
    )


def _baselines_job(runs_dir: str) -> str:
    return f"{len(make_baselines(runs_dir, seeds=RANDOM_SEEDS, study=STUDY))} baselines"


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs (and finish killed ones), several processes side by side. A run
    depends only on its config and seed, so this changes no number, only wall-clock times. A
    failed run is printed and the others go on."""
    found, when = study_runs(runs_dir), f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = [
        (arm, seed, f"{when}-s11-{arm}", str(runs_dir))
        for arm in TRAINED
        for seed in SEEDS
        if not any(s == "completed" for s, _ in found.get(tag_of(arm, seed), []))
    ]
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs, {workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): f"{job[0]} seed {job[1]}" for job in jobs}
        if not any(arm_of(tag) is None for tag in found):
            futures[pool.submit(_baselines_job, str(runs_dir))] = "baselines"
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} jobs failed; run --train again to finish them")
    print(f"{datetime.now():%H:%M:%S} training done", flush=True)


# ── the runs and the networks that represent them ───────────────────────────────────────────


def rules_of(arm: str) -> tuple[str, ...]:
    return ("fast",) if arm in ONLY_FAST else tuple(RULES)


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run folder}} for every arm, whichever study made it; stops with a message
    when one is missing, unfinished or repeated."""
    wanted = {
        (REUSED.get(arm, STUDY), f"{REUSED.get(arm, STUDY).lower()}-{arm}-s{seed}"): (arm, seed)
        for arm in ARMS
        for seed in SEEDS
    }
    found: dict[str, dict[int, Path]] = {arm: {} for arm in ARMS}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        key = wanted.get((meta.get("study"), meta["tag"]))
        if key is None:
            continue
        arm, seed = key
        if meta["status"] != "completed":
            raise SystemExit(f"{path.name} is {meta['status']}; finish it (--train) first")
        if seed in found[arm]:
            raise SystemExit(f"two runs for {arm} seed {seed}: {path.name}")
        found[arm][seed] = path
    missing = [f"{a} seed {s}" for a, by in found.items() for s in SEEDS if s not in by]
    if missing:
        raise SystemExit(f"missing runs: {', '.join(missing)}")
    return found


def find_baselines(runs_dir: Path) -> dict[str, dict[int | None, Path]]:
    """S11's own baseline runs, {method: {seed: path}} (seed None for the two fixed drivers)."""
    out: dict[str, dict[int | None, Path]] = {}
    for tag, runs in study_runs(runs_dir).items():
        if arm_of(tag) is None:
            for _, path in runs:
                store = RunStore.open(path)
                by = out.setdefault(store.read_meta()["method"], {})
                by[store.read_config().get("seed")] = path
    wanted = {"random_network": set(RANDOM_SEEDS), "hand_neuron": {None}, "scripted_expert": {None}}
    if {m: set(by) for m, by in out.items()} != wanted:
        raise SystemExit("S11 needs its baselines; run --train first")
    return out


def _mean_progress(episodes: list[dict[str, Any]]) -> float:
    return float(np.mean([e["progress_frac"] for e in episodes]))


def read_run(arm: str, seed: int, path: Path) -> dict[str, Any]:
    """One run's two networks and their training-track and exam numbers. X counts all stages, and
    no checkpoint past 10 M is read (``study_s10.read_points``)."""
    s10 = script("study_s10")
    store = RunStore.open(path)
    source = s10.source_of(store)
    points = s10.read_points(store, 0 if source is None else s10.cost_of(source))
    out = {"arm": arm, "seed": seed, "run_id": path.name}
    for rule in rules_of(arm):
        p = s10.pick(points, RULES[rule])
        card = store.load_exam(p["unit"])
        held = [t for t in card.tracks if t.split == "heldout"]
        out[rule] = {
            **{k: p[k] for k in ("unit", "X", "T", "L", "P", "C")},
            # the exam's tracks by this study's score: average progress, not the pooled median
            "Q_training": _mean_progress(card.tracks[0].episodes),
            "Q_exam_heldout": float(np.mean([_mean_progress(t.episodes) for t in held])),
            "Q_exam_tracks": {t.track: _mean_progress(t.episodes) for t in held},
        }
    return out


# ── driving the roads ───────────────────────────────────────────────────────────────────────


@cache
def roads() -> tuple[Track, ...]:
    """The 40 roads: gentle_01, gentle_01_mirror, gentle_02, ..., tight_10_mirror. Index 2r is
    road r, index 2r + 1 its mirror image; r = 0-9 are gentle, 10-19 tight."""
    names = [
        f"{band}_{i:02d}{end}"
        for band in ("gentle", "tight")
        for i in range(1, 11)
        for end in ("", "_mirror")
    ]
    return tuple(Track.from_json(ROADS_DIR / f"{name}.json") for name in names)


def starts_on(track: Track) -> ExamSpec:
    """The exam's 10 starts and 2 laps; on a mirrored road the sideways starts are mirrored too."""
    if not track.name.endswith("_mirror"):
        return EXAM_V1
    return replace(EXAM_V1, lateral_offsets=tuple(0.0 - e for e in EXAM_V1.lateral_offsets))


@cache
def roads_digest() -> str:
    """SHA-256 over the 40 road files (line endings unified), so old drives are never reused
    with other roads."""
    texts = [(ROADS_DIR / f"{t.name}.json").read_text(encoding="utf-8") for t in roads()]
    return hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()


KEPT = ("progress_frac", "status", "steps", "end_s_m", "best_lap_s")


def drive_file(runs_dir: Path, run_id: str, unit: int) -> Path:
    return runs_dir / ".s11_drives" / f"{run_id}-u{unit}.json"


def _drive_job(job: tuple[str, str, int]) -> str:
    """Drive one checkpoint (or a baseline, unit 0) from the 10 starts on every road."""
    folder, run_id, unit = job
    store = RunStore.open(Path(folder) / run_id)
    if store.read_meta()["method"] in ("random_network", "hand_neuron", "scripted_expert"):
        policy_for = baseline_policy(store.read_config())
    else:
        network = store.load_checkpoint(unit)

        def policy_for(world):
            return network_policy(network)

    drives = {}
    for track in roads():
        part, _ = exam_track(track, policy_for, starts_on(track))
        drives[track.name] = [{k: e[k] for k in KEPT} for e in part.episodes]
    path = drive_file(Path(folder), run_id, unit)
    path.parent.mkdir(exist_ok=True)
    text = json.dumps({"roads": roads_digest(), "drives": drives}, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path.name


def wanted_drives(runs_dir: Path) -> list[tuple[str, int]]:
    """Every (run, unit) the study needs; once when both rules pick the same checkpoint."""
    out = []
    for arm, by in find_runs(runs_dir).items():
        for seed, path in by.items():
            run = read_run(arm, seed, path)
            out += [(path.name, run[rule]["unit"]) for rule in rules_of(arm)]
    out += [(p.name, 0) for by in find_baselines(runs_dir).values() for p in by.values()]
    return list(dict.fromkeys(out))


def load_drives(runs_dir: Path, run_id: str, unit: int) -> dict[str, list[dict[str, Any]]] | None:
    """The saved drives, or None when there are none for today's roads."""
    path = drive_file(runs_dir, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == roads_digest() else None


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all of them), several processes side by side."""
    jobs = [
        (str(runs_dir), run_id, unit)
        for run_id, unit in wanted_drives(runs_dir)
        if again or load_drives(runs_dir, run_id, unit) is None
    ]
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} networks on 40 roads", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(_drive_job, jobs), start=1):
            if i % 25 == 0 or i == len(jobs):
                print(f"{datetime.now():%H:%M:%S} {i} of {len(jobs)}", flush=True)


# ── the scores ──────────────────────────────────────────────────────────────────────────────


def progress_table(drives: dict[str, list[dict[str, Any]]]) -> np.ndarray:
    """Average progress per road, shape (20, 2): column 0 the road, column 1 its mirror image."""
    return np.array([_mean_progress(drives[t.name]) for t in roads()]).reshape(-1, 2)


def quality(tables: np.ndarray) -> np.ndarray:
    """Per seed and road, the average of the road and its mirror image: (..., 2) -> (...)."""
    return tables.mean(axis=-1)


def mirror_gap(tables: np.ndarray) -> np.ndarray:
    """Per seed and road, original minus mirror image."""
    return tables[..., 0] - tables[..., 1]


def seed_values(v: np.ndarray, weights: tuple[float, float]) -> np.ndarray:
    """One number per seed from ``v`` (seeds, roads): the first half of the roads is gentle, the
    second tight; each band's average counts with its weight."""
    half = v.shape[1] // 2
    return weights[0] * v[:, :half].mean(axis=1) + weights[1] * v[:, half:].mean(axis=1)


def seeds_and_roads_interval(
    a: np.ndarray, weights: tuple[float, float], b: np.ndarray | None
) -> list[float]:
    """Bootstrap 95 % interval of the median over seeds (minus ``b``'s) with the roads drawn
    again too. Each resample draws as many gentle and tight roads as there are, with replacement,
    the same for both arms, and each arm's seeds."""
    rng, half = make_rng(BOOTSTRAP_SEED), a.shape[1] // 2
    gentle = rng.integers(0, half, (RESAMPLES, half))
    tight = rng.integers(half, 2 * half, (RESAMPLES, half))

    def medians(v: np.ndarray) -> np.ndarray:
        seeds = rng.integers(0, len(v), (RESAMPLES, len(v)))[:, :, None]
        per_seed = weights[0] * v[seeds, gentle[:, None, :]].mean(axis=2)
        per_seed = per_seed + weights[1] * v[seeds, tight[:, None, :]].mean(axis=2)
        return np.median(per_seed, axis=1)

    sample = medians(a) - (0.0 if b is None else medians(b))
    return [float(x) for x in np.percentile(sample, (2.5, 97.5))]


def contrast(
    a: np.ndarray, weights: tuple[float, float], b: np.ndarray | None = None
) -> dict[str, Any]:
    """How far a score is from 0 (``b`` None), or arm ``a``'s from arm ``b``'s (unpaired).

    ``sign`` is +1 or -1 only if both intervals exclude 0 on that side, else 0 ("not clear")."""
    s7, mine = script("study_s7"), [float(x) for x in seed_values(a, weights)]
    if b is None:
        d = s7.paired(mine, [0.0] * len(mine), BOOTSTRAP_SEED)
    else:
        d = s7.unpaired(mine, [float(x) for x in seed_values(b, weights)], BOOTSTRAP_SEED)
    wide = seeds_and_roads_interval(a, weights, b)
    up = min(d["ci"][0], wide[0]) > 0
    down = max(d["ci"][1], wide[1]) < 0
    return {
        "estimate": d["estimate"],
        "ci_seeds": d["ci"],
        "ci_seeds_and_roads": wide,
        "sign": int(up) - int(down),
    }


# ── the hypotheses ──────────────────────────────────────────────────────────────────────────

H1_RIVALS = ("ga", "es", "neat", "ppo", "random_search")
H3_LOSES, H3_LEVEL = ("imitation", "dagger", "es"), ("ga", "ppo")
H4_ONE_SIDED = ("ppo", "es", "neat")
H5_BEATS = ("imitation", "dagger")


def hypotheses(tables: dict[str, dict[str, np.ndarray]], neuron: np.ndarray) -> dict[str, Any]:
    """The five predictions of the Brief. ``tables[arm][rule]`` is (seeds, 20 roads, 2);
    ``neuron`` the hand-wired neuron's (20, 2). Every arm with a normal network is measured;
    only the arms a prediction names decide whether it ``holds``."""
    normal = {a: t["normal"] for a, t in tables.items() if "normal" in t}
    q = {a: quality(t) for a, t in normal.items()}
    h1 = {a: contrast(q["imitation"], BANDS["all"], q[a]) for a in q if a != "imitation"}
    h2 = {a: contrast(v, GENTLE_MINUS_TIGHT) for a, v in q.items()}
    # the two networks of one run, so paired
    h3 = {a: contrast(quality(tables[a]["fast"]) - v, BANDS["all"]) for a, v in q.items()}
    h4 = {a: contrast(mirror_gap(t), BANDS["all"]) for a, t in normal.items()}
    h5 = {a: contrast(v - quality(neuron), BANDS["tight"]) for a, v in q.items()}
    others = [a for a in SCRATCH if a not in H5_BEATS]
    return {
        "H1": {"holds": all(h1[a]["sign"] > 0 for a in H1_RIVALS), "imitation_minus": h1},
        "H2": {"holds": all(h2[a]["sign"] > 0 for a in SCRATCH), "gentle_minus_tight": h2},
        "H3": {
            "holds": all(h3[a]["sign"] < 0 for a in H3_LOSES)
            and all(h3[a]["sign"] == 0 for a in H3_LEVEL),
            "fast_minus_normal": h3,
        },
        "H4": {
            "holds": all(h4[a]["sign"] > 0 for a in H4_ONE_SIDED) and h4["imitation"]["sign"] <= 0,
            "original_minus_mirror": h4,
        },
        "H5": {
            "holds": all(h5[a]["sign"] > 0 for a in H5_BEATS)
            and all(h5[a]["sign"] <= 0 for a in others),
            "tight_minus_neuron": h5,
        },
    }


# ── descriptions ────────────────────────────────────────────────────────────────────────────


@cache
def _bends(index: int) -> list[Bend]:
    return bends(roads()[index])


@cache
def training_radius() -> float:
    """The sharpest bend of the training loop as :func:`bends` measures it (it smooths over a few
    metres, so this is a little more than the 22.5 m of the single sharpest metre)."""
    loop = Track.from_json(DEFAULT_TRACKS_DIR / f"{TRAINING_TRACK}.json")
    return min(b.radius_m for b in bends(loop))


def bend_at(index: int, s_m: float) -> tuple[float, int] | None:
    """(radius, side) of the bend (under 50 m) that arc length ``s_m`` of road ``index`` lies in,
    or of the next one ahead; side +1 = left, -1 = right."""
    found, length = _bends(index), roads()[index].length
    if not found:
        return None
    s = s_m % length
    # measured round the loop from the bend's start, so a bend across the start line counts too
    inside = [b for b in found if (s - b.start_s) % length <= (b.end_s - b.start_s) % length]
    b = inside[0] if inside else min(found, key=lambda b: (b.start_s - s) % length)
    return b.radius_m, int(np.sign(b.sign))


def endings(drives: list[dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
    """Where an arm's unfinished drives end, over all its seeds. Planned in advance without a
    prediction: the share that end at a bend sharper than any of the training loop (tight roads),
    and the share that end at a right-hand bend, on the originals and on the mirror images."""
    sharp: list[bool] = []
    right: dict[str, list[bool]] = {"original": [], "mirror": []}
    status: dict[str, int] = {}
    for one in drives:
        for i, track in enumerate(roads()):
            for e in one[track.name]:
                status[e["status"]] = status.get(e["status"], 0) + 1
                if e["status"] == "finished" or (bend := bend_at(i, e["end_s_m"])) is None:
                    continue
                if i >= len(roads()) // 2:
                    sharp.append(bend[0] < training_radius())
                right["mirror" if i % 2 else "original"].append(bend[1] < 0)

    def share(flags: list[bool]) -> dict[str, Any]:
        return {"of": len(flags), "share": float(np.mean(flags)) if flags else None}

    return {
        "status": status,
        "tight_roads_at_a_bend_sharper_than_training": share(sharp),
        "at_a_right_hand_bend": {k: share(v) for k, v in right.items()},
    }


def scores(table: np.ndarray, drives: dict[str, list[dict[str, Any]]]) -> dict[str, float]:
    """One driver's numbers: Q and the share of drives finished per band, and M."""
    done = np.array([np.mean([e["status"] == "finished" for e in drives[t.name]]) for t in roads()])
    done = done.reshape(1, -1, 2).mean(axis=2)
    out = {f"Q_{b}": float(seed_values(quality(table[None]), w)[0]) for b, w in BANDS.items()}
    out |= {f"C_{b}": float(seed_values(done, w)[0]) for b, w in BANDS.items()}
    out["M"] = float(seed_values(mirror_gap(table[None]), BANDS["all"])[0])
    return out


def band(values: list[Any]) -> dict[str, float] | None:
    """Median and quartiles over the seeds that have the value (a lap may be missing)."""
    kept = [v for v in values if v is not None]
    return script("study_s7").band(kept) if kept else None


def post_hoc(
    tables: dict[str, dict[str, np.ndarray]],
    drives: dict[str, list[dict[str, list[dict[str, Any]]]]],
    neuron: np.ndarray,
) -> dict[str, Any]:
    """Looked at only after the verdicts were known; none of it decides a prediction.

    The two hybrids that continue an imitation network against that network (paired); every arm
    against the neuron on gentle roads; M of the fastest networks; how one-sided the networks are
    whichever side they prefer; and, per tight road, the share of drives finished."""
    q = {(a, r): quality(v) for a, by in tables.items() for r, v in by.items()}
    handed = q["imitation", "normal"]
    gaps = {
        a: np.abs(seed_values(mirror_gap(by["normal"]), BANDS["all"]))
        for a, by in tables.items()
        if a in SCRATCH
    }

    def finished(one: dict[str, list[dict[str, Any]]], road: int) -> float:
        pair = roads()[2 * road : 2 * road + 2]
        return float(np.mean([e["status"] == "finished" for t in pair for e in one[t.name]]))

    return {
        "hybrid_fast_minus_handed_imitation": {
            a: {b: contrast(q[a, "fast"] - handed, w) for b, w in BANDS.items()}
            for a in ("imitation_ga", "imitation_ppo")
        },
        "imitation_normal_minus_hybrid_fast": {
            a: contrast(handed, BANDS["all"], q[a, "fast"]) for a in HYBRIDS
        },
        "gentle_minus_neuron": {
            f"{a} {r}": contrast(v - quality(neuron), BANDS["gentle"]) for (a, r), v in q.items()
        },
        "original_minus_mirror_fast": {
            a: contrast(mirror_gap(by["fast"]), BANDS["all"]) for a, by in tables.items()
        },
        "size_of_M": {
            a: {"median": float(np.median(m)), "seeds_above_0.1": int(np.sum(m > 0.1))}
            for a, m in gaps.items()
        },
        "share_finished_per_tight_road": {
            a: {
                roads()[2 * i].name: round(float(np.mean([finished(d, i) for d in by])), 3)
                for i in range(len(roads()) // 4, len(roads()) // 2)
            }
            for a, by in drives.items()
        },
    }


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(
    runs: dict[str, list[dict[str, Any]]], tables: dict[str, dict[str, np.ndarray]]
) -> dict[str, Any]:
    """The rule written before the runs: among the normal rule's networks that finish all 10
    training starts, the one with the lowest Q on gentle roads (ties: the lowest seed, then the
    order of ARMS), and the gentle road where it gets least far (ties: the earliest)."""
    candidates = []
    for arm in (a for a in ARMS if "normal" in tables.get(a, {})):
        for run, table in zip(runs[arm], tables[arm]["normal"], strict=True):
            if run["normal"]["T"] >= 1.0:
                q = float(seed_values(quality(table[None]), BANDS["gentle"])[0])
                candidates.append((q, run["seed"], arm, run, table))
    q, seed, arm, run, table = min(candidates, key=lambda c: c[:2])
    gentle = table[: len(table) // 2].reshape(-1)
    return {
        "arm": arm,
        "seed": seed,
        "run_id": run["run_id"],
        "unit": run["normal"]["unit"],
        "Q_gentle": q,
        "road_index": int(np.argmin(gentle)),
        "road_progress": float(gentle.min()),
    }


def failure_drive(runs_dir: Path, f: dict[str, Any]) -> dict[str, Any]:
    """The picked drive again, with the expert's label at every step."""
    network = RunStore.open(runs_dir / f["run_id"]).load_checkpoint(f["unit"])
    track = roads()[f["road_index"]]
    s9 = script("study_s9")
    return s9.labelled_drive(network_policy(network), track, f["start_index"], starts_on(track))


def network_reading(network: Any, observation: np.ndarray) -> dict[str, Any]:
    if isinstance(network, DagNetwork):
        return script("study_s8b").dag_reading(network, observation)
    return script("study_s7_followup").network_reading(network, observation)


def failure(
    runs_dir: Path, runs: dict[str, list[dict[str, Any]]], tables: dict[str, dict[str, np.ndarray]]
) -> dict[str, Any]:
    """The picked failure read 1 s, 0.5 s and 1 step before it ended, as the linked views show
    it. On its road, the start that gets least far (ties: the lowest index)."""
    f = pick_failure(runs, tables)
    track = roads()[f["road_index"]]
    episodes = _saved(runs_dir, f["run_id"], f["unit"])[track.name]
    f["start_index"] = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    d, seen = failure_drive(runs_dir, f), episodes[f["start_index"]]
    network = RunStore.open(runs_dir / f["run_id"]).load_checkpoint(f["unit"])

    def moment(t: int) -> dict[str, Any]:
        obs = d["observation"][t]
        return {
            "step": t,
            "time_s": round(t / FPS, 2),
            "progress_m": round(float(d["progress_m"][t]), 1),
            "rays_m": [round(float(o) * 50.0, 1) for o in obs[:5]],
            "speed_mps": round(float(d["v"][t]), 2),
            "heading_error_deg": round(float(obs[6]) * 180.0, 1),
            "action": [round(float(a), 3) for a in d["action"][t]],
            "expert_label": [round(float(a), 3) for a in d["label"][t]],
            "network_view": network_reading(network, obs),
        }

    n, backs = d["steps"], (("one_second_before", FPS), ("half_second_before", FPS // 2))
    return {
        **f,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "start_s0_m": round(float(d["episode"]["start_s0_m"]), 1),
        "start_lateral_m": d["episode"]["start_lateral_m"],
        "status": d["episode"]["status"],
        "steps": n,
        "progress_frac": d["episode"]["progress_frac"],
        "same_as_the_saved_drive": all(d["episode"][k] == seen[k] for k in KEPT),
        "end_s_m": round(float(d["episode"]["end_s_m"]), 1),
        "end": script("study_s7_followup").where_on_track(track, float(d["episode"]["end_s_m"])),
        "mean_speed": round(float(np.mean(d["v"][1 : n + 1])), 2),
        "braking_share": round(float(np.mean(d["action"][:, 1] < 0.0)), 3),
        "expert_would_brake_share": round(float(np.mean(d["label"][:, 1] < 0.0)), 3),
        "moments": {name: moment(max(0, n - back)) for name, back in (*backs, ("last_step", 1))},
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def _saved(runs_dir: Path, run_id: str, unit: int) -> dict[str, list[dict[str, Any]]]:
    found = load_drives(runs_dir, run_id, unit)
    if found is None:
        raise SystemExit(f"no drives for {run_id} unit {unit}; run --drive first")
    return found


def arm_summary(rows: list[dict[str, Any]], rule: str) -> dict[str, Any]:
    """Median and IQR over the seeds of every number of one rule's networks."""
    names = [k for k in rows[0][rule] if k != "Q_exam_tracks"]
    return {
        **{k: band([r[rule][k] for r in rows]) for k in names},
        "Q_exam_tracks": {
            t: band([r[rule]["Q_exam_tracks"][t] for r in rows])
            for t in rows[0][rule]["Q_exam_tracks"]
        },
        "finish_all_training_starts": sum(r[rule]["T"] >= 1.0 for r in rows),
    }


def baseline_scores(runs_dir: Path) -> tuple[dict[str, Any], np.ndarray]:
    """The baselines' scores, and the hand-wired neuron's progress per road (20, 2)."""
    out: dict[str, Any] = {"run_ids": []}
    per_road: dict[str, np.ndarray] = {}
    for method, by in find_baselines(runs_dir).items():
        rows = []
        for path in by.values():
            drives = _saved(runs_dir, path.name, 0)
            per_road[method] = progress_table(drives)
            rows.append(scores(per_road[method], drives))
            out["run_ids"].append(path.name)
        out[method] = {k: band([r[k] for r in rows]) for k in rows[0]}
    out["run_ids"].sort()
    out["hand_neuron_per_road"] = per_road["hand_neuron"].tolist()
    return out, per_road["hand_neuron"]


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Score every network, give the verdicts, replay the failure, write ``S11_results.json``."""
    runs: dict[str, list[dict[str, Any]]] = {}
    tables: dict[str, dict[str, np.ndarray]] = {}
    ends: dict[str, Any] = {}
    first: dict[str, Any] = {}  # each arm's drives by its first rule
    for arm, by in find_runs(runs_dir).items():
        runs[arm] = [read_run(arm, seed, by[seed]) for seed in SEEDS]
        tables[arm] = {}
        for rule in rules_of(arm):
            drives = [_saved(runs_dir, r["run_id"], r[rule]["unit"]) for r in runs[arm]]
            tables[arm][rule] = np.stack([progress_table(d) for d in drives])
            for r, table, d in zip(runs[arm], tables[arm][rule], drives, strict=True):
                r[rule] |= scores(table, d)
            if rule == rules_of(arm)[0]:
                ends[arm], first[arm] = endings(drives), drives
    baselines, neuron = baseline_scores(runs_dir)
    made = {
        "study": STUDY,
        "design": {
            "seeds": list(SEEDS),
            "budget_x": BUDGET,
            "reused_from": REUSED,
            "trained_here": TRAINED,
            "rules": {"normal": "highest T, progress, earliest", "fast": "then the fastest lap"},
            "roads": {
                t.name: {"length_m": round(t.length, 1), "sharpest_bend_m": round(r, 1)}
                for t in roads()
                for r in (tightest_radius(t),)
            },
            "roads_sha256_prefix": roads_digest()[:12],
            "training_sharpest_bend_smoothed_m": round(training_radius(), 1),
            "bootstrap": {"resamples": RESAMPLES, "seed": BOOTSTRAP_SEED},
        },
        "hypotheses": hypotheses(tables, neuron),
        "arms": {
            arm: {rule: arm_summary(rows, rule) for rule in rules_of(arm)}
            for arm, rows in runs.items()
        },
        "endings": ends,
        "post_hoc": post_hoc(tables, first, neuron),
        "per_road_median": {
            arm: {
                rule: dict(
                    zip(
                        (t.name for t in roads()),
                        (round(float(v), 4) for v in np.median(x, axis=0).reshape(-1)),
                        strict=True,
                    )
                )
                for rule, x in by_rule.items()
            }
            for arm, by_rule in tables.items()
        },
        "per_seed": runs,
        "failure": failure(runs_dir, runs, tables),
        "baselines": baselines,
    }
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    f = script("study_s9")._f
    print(f"S11: written to {RESULTS_FILE.relative_to(ROOT).as_posix()}")
    names = ("Q_training", "Q_exam_heldout", "Q_gentle", "Q_tight", "C_gentle", "C_tight", "M")
    for arm, by in made["arms"].items():
        for rule, s in by.items():
            row = "  ".join(f"{k} {f(s[k])}" for k in names)
            print(f"  {arm:14s} {rule:6s} T=1 {s['finish_all_training_starts']:2d}/10  {row}")
    for method in ("hand_neuron", "scripted_expert", "random_network"):
        row = "  ".join(f"{k} {f(made['baselines'][method][k])}" for k in names[2:])
        print(f"  {method:21s} {row}")
    for name, h in made["hypotheses"].items():
        print(f"  {name}: {'HOLDS' if h['holds'] else 'does not hold'}")
        for key, by in h.items():
            for arm, c in by.items() if isinstance(by, dict) else ():
                (a, b), (p, q) = c["ci_seeds"], c["ci_seeds_and_roads"]
                print(
                    f"    {key} {arm:14s} {c['estimate']:+.3f} seeds [{a:+.3f}, {b:+.3f}]"
                    f" +roads [{p:+.3f}, {q:+.3f}] sign {c['sign']:+d}"
                )
    print(f"  failure: { ({k: v for k, v in made['failure'].items() if k != 'moments'}) }")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the missing runs first")
    parser.add_argument("--only-train", action="store_true", help="skip the drives and analysis")
    parser.add_argument("--drive", action="store_true", help="make the missing drives")
    parser.add_argument("--drive-again", action="store_true", help="make every drive again")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument(
        "--only-figures", action="store_true", help="redraw them from the results file"
    )
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.train:
        train(runs_dir, args.workers)
    if args.only_train:
        return
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.only_figures:
        made = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    else:
        made = analyse(runs_dir)
    if args.figures or args.only_figures:
        script("study_s11_figures").draw_figures(sys.modules[__name__], made, runs_dir, FIGURES_DIR)


if __name__ == "__main__":
    main()
