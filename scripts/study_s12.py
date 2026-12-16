"""Study S12: which methods still drive when the world is not as it was in training?

Run from the repository root:

    uv run python scripts/study_s12.py --drive --workers 11               # drive and analyse
    uv run python scripts/study_s12.py                                    # only analyse
    uv run --with matplotlib python scripts/study_s12.py --only-figures   # redraw from the JSON

Design and hypotheses: the task 12.2 Brief and ADR-093, written before any study network was driven
under a change; the write-up is docs/studies/S12.md. Nothing is trained: the networks are the ones
Study S11 chose with training-track numbers only (its *normal* network of every run, nine methods,
seeds 20-29), read from docs/studies/S11_results.json, and the baselines are S11's.

**The test.** The road is the training loop, so that only the change can cause trouble, and the
starts are the exam's 10 (:func:`conditions`):

* *noise*: every distance reading gets a fresh error of typical size sigma metres at every step, 5
  repeats per size. Every driver meets the same errors;
* *grip*, *drag*, *brakes*: one constant of the car times a factor;
* *starts*: S5b's 29 shifts of the exam's starts. Every place counts once, the exam's own starts do
  not count, and neither do places the scripted expert cannot finish from.

**The scores.** The progress of a drive runs from 0 to 1. R of a kind is its average over the sizes
of that kind (for *starts*, over the places that count). ``R_all`` is the average of noise, grip,
drag and starts. Easing off, B, is how much a network lowers its throttle when its speed input says
3 m/s more than the truth, averaged over its own unchanged drives.

**Who counts** (D2): the networks that finish all 10 starts with nothing changed. The others are
reported beside them. **Clear**: the bootstrap 95 % interval over seeds excludes 0 (10,000
resamples, seed 2026), as in every study.

Numbers go to docs/studies/S12_results.json (the same bytes on every analysis of the same drives),
pictures to docs/studies/figures/ (``study_s12_figures.py``).
"""

import os

# One thread per process: the drives go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections.abc import Callable  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from datetime import datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.rng import child_rng, make_rng  # noqa: E402
from neurodrive.env.car import DEFAULT_PARAMS  # noqa: E402
from neurodrive.env.disturb import NoisySensors, changed_car  # noqa: E402
from neurodrive.env.episode import EpisodeRecording, run_episode  # noqa: E402
from neurodrive.env.experts import ScriptedExpert, speed_profile  # noqa: E402
from neurodrive.env.policies import Policy, network_policy  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.env.world import World, WorldConfig  # noqa: E402
from neurodrive.experiment.exam import (  # noqa: E402
    DEFAULT_TRACKS_DIR,
    TRAINING_TRACK,
    exam_starts,
    shifted_starts,
)
from neurodrive.experiment.metrics import episode_metrics  # noqa: E402
from neurodrive.experiment.stats import percentile  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.supervised.dagger import ExpertLabelled  # noqa: E402
from neurodrive.learn.supervised.demos import driven_steps  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
S11_RESULTS = ROOT / "docs" / "studies" / "S11_results.json"
RESULTS_FILE = ROOT / "docs" / "studies" / "S12_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"

STUDY = "S12"
SEEDS = tuple(range(20, 30))
BOOTSTRAP_SEED = 2026
RESAMPLES = 10_000
NOISE_SEED = 122  # the errors' seed; each (size, repeat) has its own child stream
FPS = 30  # physics steps per second
SPEED_STEP = 3.0  # m/s, for easing off
SPEED_INPUT = 5  # observation entry: speed / v_max

# Fixed in the Brief (the pilot that chose the sizes drove no network of this study).
NOISE_M = (1.0, 2.0, 4.0, 8.0, 12.0)
NOISE_REPEATS = 5
CAR = {
    "grip": (0.9, 0.8, 0.7, 0.6, 0.5),
    "drag": (0.5, 0.75, 1.5, 2.0),
    "brakes": (0.5, 0.25, 0.1),
}
SIZES = {"noise": NOISE_M, **CAR}
LATERAL_SHIFTS = (-4.5, -3.0, -1.5, 0.0, 1.5, 3.0)  # metres, positive = left (S5b)
HEADING_SHIFTS_DEG = (-30.0, -15.0, 0.0, 15.0, 30.0)  # degrees, positive = pointing left (S5b)
KINDS = (*SIZES, "starts")
IN_R_ALL = ("noise", "grip", "drag", "starts")

ARMS = (  # the nine methods that start from random weights
    *("imitation", "dagger", "random_search", "ga", "es", "neat"),
    *("reinforce", "actor_critic", "ppo"),
)
FIXED = ("hand_neuron", "scripted_expert", "expert_not_told")
KEPT = ("progress_frac", "status", "steps", "end_s_m", "best_lap_s")

Drives = dict[str, list[dict[str, Any]]]  # condition key -> the 10 cars' episodes


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def loop() -> Track:
    return Track.from_json(DEFAULT_TRACKS_DIR / f"{TRAINING_TRACK}.json")


# ── the conditions ──────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Condition:
    """One changed world: 10 drives. ``size`` is sigma in metres or the car's factor; a shifted
    start has ``lateral_m`` and ``heading_deg`` instead."""

    kind: str  # "nothing" or one of KINDS
    size: float = 0.0
    repeat: int = 0
    lateral_m: float = 0.0
    heading_deg: float = 0.0

    @property
    def key(self) -> str:
        if self.kind == "nothing":
            return "nothing"
        if self.kind == "starts":
            return f"starts {self.lateral_m:g} m {self.heading_deg:g} deg"
        return f"{self.kind} {self.size:g}" + (f" #{self.repeat}" if self.kind == "noise" else "")


NOTHING = Condition("nothing")
# The mildest change of every kind whose sizes have an order (the first failure's rule).
MILDEST = (("noise", 1.0), ("grip", 0.9), ("drag", 0.75), ("drag", 1.5), ("brakes", 0.5))


@cache
def conditions() -> tuple[Condition, ...]:
    """Every condition, the unchanged world first."""
    noise = [Condition("noise", s, repeat=r) for s in NOISE_M for r in range(NOISE_REPEATS)]
    car = [Condition(kind, f) for kind, factors in CAR.items() for f in factors]
    starts = [
        Condition("starts", lateral_m=d, heading_deg=h)
        for d in LATERAL_SHIFTS
        for h in HEADING_SHIFTS_DEG
        if (d, h) != (0.0, 0.0)
    ]
    return (NOTHING, *noise, *car, *starts)


def conditions_digest() -> str:
    """A short fingerprint of the design, so old drives are never reused with another one."""
    text = json.dumps([[asdict(c) for c in conditions()], NOISE_SEED], sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def world_for(c: Condition) -> World:
    """The loop under condition ``c``, its 10 cars at their starts (one batch, as in the exam)."""
    track = loop()
    params = changed_car({c.kind: c.size}) if c.kind in CAR else DEFAULT_PARAMS
    world = World(track, WorldConfig.for_track(track), params)
    if c.kind == "starts":
        s0, lateral, heading = shifted_starts(
            track.length, c.lateral_m, float(np.radians(c.heading_deg))
        )
        world.reset(s0=s0, lateral=lateral, heading_offset=heading)
    else:
        s0, lateral = exam_starts(track.length)
        world.reset(s0=s0, lateral=lateral)
    return world


def sensing(policy: Policy, c: Condition, keep: bool = False) -> Policy:
    """``policy`` behind noisy sensors when ``c`` is a noise condition, else ``policy`` itself."""
    if c.kind != "noise":
        return policy
    rng = child_rng(make_rng(NOISE_SEED), f"sigma {c.size:g} repeat {c.repeat}")
    return NoisySensors(policy, c.size, rng, keep=keep)


def place(c: Condition, car: int) -> tuple[int, float, float]:
    """(position along the loop 0-4, metres left of the centre, degrees) of a start. Shifts
    overlap: car 0 shifted 1.5 m to the left stands where car 5 stands unshifted."""
    lateral = float(exam_starts(loop().length)[1][car])
    return car % 5, round(lateral + c.lateral_m, 6), c.heading_deg


# ── driving ─────────────────────────────────────────────────────────────────────────────────


def expert_not_told(world: World) -> ScriptedExpert:
    """The scripted expert with the speed plan of the *unchanged* car: what a perfect driver does
    when nobody tells it that the car is different."""
    expert = ScriptedExpert(world)
    expert.v_ref = speed_profile(world.track, DEFAULT_PARAMS, expert.params)
    return expert


def driver_for(runs_dir: Path, job: dict[str, Any]) -> Callable[[World], Policy]:
    """A function world -> policy for one driver."""
    if job["arm"] == "scripted_expert":
        return ScriptedExpert
    if job["arm"] == "expert_not_told":
        return expert_not_told
    network = RunStore.open(runs_dir / job["run_id"]).load_checkpoint(job["unit"])
    return lambda world: network_policy(network)


def kept_episodes(rec: EpisodeRecording) -> list[dict[str, Any]]:
    episodes = [m.to_dict() for m in episode_metrics(rec, loop().length)]
    return [{k: e[k] for k in KEPT} for e in episodes]


def easing_off(policy: Policy, views: np.ndarray) -> float:
    """B: the average drop in throttle over ``views`` (M, 7) when the speed input says
    SPEED_STEP m/s more. Throttle 0.60 turning into 0.35 gives 0.25."""
    faster = views.copy()
    faster[:, SPEED_INPUT] += SPEED_STEP / DEFAULT_PARAMS.v_max

    def throttle(obs: np.ndarray) -> np.ndarray:
        return np.clip(policy.act(obs)[:, 1], -1.0, 1.0)

    return float(np.mean(throttle(views) - throttle(faster)))


def steering_shake(policy: Policy, views: np.ndarray) -> float:
    """Post hoc: how far the steering typically jumps (root mean square) over ``views`` when every
    distance reading is off by a fresh error of typical size 1 m. The same errors for everyone."""
    noisy = NoisySensors(policy, 1.0, child_rng(make_rng(NOISE_SEED), "shake"))
    jump = np.clip(noisy.act(views)[:, 0], -1.0, 1.0) - np.clip(policy.act(views)[:, 0], -1.0, 1.0)
    return float(np.sqrt(np.mean(jump**2)))


def drive_file(runs_dir: Path, job: dict[str, Any]) -> Path:
    name = "expert_not_told" if job["arm"] == "expert_not_told" else job["run_id"]
    return runs_dir / ".s12_drives" / f"{name}-u{job['unit']}.json"


def _drive_job(job: tuple[str, dict[str, Any]]) -> str:
    """Drive one driver under every condition and save how far each car got."""
    runs_dir, one = Path(job[0]), job[1]
    make_policy = driver_for(runs_dir, one)
    drives: Drives = {}
    easing = shake = None
    for c in conditions():
        world = world_for(c)
        policy = make_policy(world)
        rec = run_episode(world, sensing(policy, c))
        drives[c.key] = kept_episodes(rec)
        if c.kind == "nothing" and "expert" not in one["arm"]:
            driving = rec.alive[: rec.n_steps]
            views = rec.observation[: rec.n_steps][driving]
            easing, shake = easing_off(policy, views), steering_shake(policy, views)
    path = drive_file(runs_dir, one)
    path.parent.mkdir(exist_ok=True)
    made = {
        "conditions": conditions_digest(),
        "drives": drives,
        "easing_off": easing,
        "steering_shake": shake,
    }
    path.write_text(json.dumps(made, sort_keys=True) + "\n", encoding="utf-8")
    return path.name


def read_s11() -> dict[str, Any]:
    return json.loads(S11_RESULTS.read_text(encoding="utf-8"))


def jobs_of(s11: dict[str, Any]) -> list[dict[str, Any]]:
    """Every driver of the study: S11's normal networks, and S11's baselines with the expert that
    is not told. ``unit`` 0 is a baseline's only checkpoint."""
    jobs = [
        {"arm": arm, "seed": r["seed"], "run_id": r["run_id"], "unit": r["normal"]["unit"]}
        for arm in ARMS
        for r in s11["per_seed"][arm]
    ]
    for run_id in s11["baselines"]["run_ids"]:  # <date>-<time>-<method>-baseline[-s<seed>]
        arm = run_id.split("-")[2]
        seed = int(run_id.rsplit("-s", 1)[1]) if arm == "random_network" else None
        jobs.append({"arm": arm, "seed": seed, "run_id": run_id, "unit": 0})
    expert = next(j for j in jobs if j["arm"] == "scripted_expert")
    return [*jobs, {**expert, "arm": "expert_not_told"}]


def load_drives(runs_dir: Path, job: dict[str, Any]) -> dict[str, Any] | None:
    """The saved drives, or None when there are none for today's conditions."""
    path = drive_file(runs_dir, job)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if data["conditions"] == conditions_digest() else None


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all of them), several processes side by side."""
    jobs = [j for j in jobs_of(read_s11()) if again or load_drives(runs_dir, j) is None]
    n = len(conditions())
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} drivers, {n} conditions each", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(_drive_job, [(str(runs_dir), j) for j in jobs]), start=1):
            if i % 20 == 0 or i == len(jobs):
                print(f"{datetime.now():%H:%M:%S} {i} of {len(jobs)}", flush=True)


# ── the scores ──────────────────────────────────────────────────────────────────────────────


def counted_places(expert: Drives) -> list[tuple[str, int]]:
    """The shifted starts that count, as (condition key, car): every place once (the first shift
    that reaches it), not the exam's own starts, and only where the expert finishes."""
    taken = {place(NOTHING, car) for car in range(10)}
    out = []
    for c in conditions():
        if c.kind != "starts":
            continue
        for car in range(10):
            where = place(c, car)
            if where in taken:
                continue
            taken.add(where)
            if expert[c.key][car]["status"] == "finished":
                out.append((c.key, car))
    return out


def progress(e: dict[str, Any]) -> float:
    return float(e["progress_frac"])


def finished(e: dict[str, Any]) -> float:
    return float(e["status"] == "finished")


def by_size(drives: Drives, kind: str, read: Callable[[dict[str, Any]], float]) -> list[float]:
    """The average of ``read`` over the drives at each size of ``kind`` (noise: all repeats)."""
    out = []
    for size in SIZES[kind]:
        keys = [c.key for c in conditions() if c.kind == kind and c.size == size]
        out.append(float(np.mean([read(e) for key in keys for e in drives[key]])))
    return out


def robustness(per_size: list[float]) -> float:
    """R: the average over the sizes. [1, 1, 0.5, 0.25, 0.25] -> 0.60."""
    return float(np.mean(per_size))


def scores(data: dict[str, Any], places: list[tuple[str, int]]) -> dict[str, Any]:
    """One driver's numbers: R of every kind, the curves behind them, the share of drives finished
    (C) and easing off (B)."""
    drives = data["drives"]
    starts = [drives[key][car] for key, car in places]
    out: dict[str, Any] = {
        "Q_nothing": float(np.mean([progress(e) for e in drives["nothing"]])),
        "T": float(np.mean([finished(e) for e in drives["nothing"]])),
        "B": data["easing_off"],
        "shake": data["steering_shake"],
        "by_size": {k: by_size(drives, k, progress) for k in SIZES},
        "finished_by_size": {k: by_size(drives, k, finished) for k in SIZES},
        "C_starts": float(np.mean([finished(e) for e in starts])),
    }
    for kind, values in out["by_size"].items():
        out[f"R_{kind}"] = robustness(values)
    out["R_starts"] = float(np.mean([progress(e) for e in starts]))
    out["R_all"] = float(np.mean([out[f"R_{k}"] for k in IN_R_ALL]))
    return out


def counting(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The networks that finish all 10 starts with nothing changed (D2)."""
    return [r for r in rows if r["T"] >= 1.0]


# ── the hypotheses ──────────────────────────────────────────────────────────────────────────

WHOLE_DRIVES = ("random_search", "ga", "es", "neat")
FROM_EXPERT = ("imitation", "dagger")


def contrast(a: list[float], b: list[float] | float) -> dict[str, Any]:
    """median(a) - median(b) over two groups of networks, or ``a`` against one fixed driver's
    number. ``sign`` is +1 or -1 only if the interval excludes 0 on that side, else 0 ("not
    clear")."""
    s7 = script("study_s7")
    if isinstance(b, float):
        d = s7.paired(a, [b] * len(a), BOOTSTRAP_SEED)
    else:
        d = s7.unpaired(a, b, BOOTSTRAP_SEED)
    low, high = d["ci"]
    return {"estimate": d["estimate"], "ci": [low, high], "sign": int(low > 0) - int(high < 0)}


def _ranks(v: np.ndarray) -> np.ndarray:
    """Ranks 1..n, ties sharing the average of theirs: (5, 7, 7) -> (1, 2.5, 2.5)."""
    order = np.sort(v)
    below = np.searchsorted(order, v, side="left")
    return (below + np.searchsorted(order, v, side="right") + 1) / 2.0


Pairs = list[tuple[np.ndarray, np.ndarray]]  # per method: (x of its networks, y of its networks)


def rank_correlation(groups: Pairs, centre: bool) -> float:
    """Spearman's rank correlation of x and y over all networks. With ``centre`` each method's own
    medians are taken off first, so that a difference between methods cannot make it."""
    x = np.concatenate([a - (np.median(a) if centre else 0.0) for a, _ in groups])
    y = np.concatenate([b - (np.median(b) if centre else 0.0) for _, b in groups])
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def correlation(groups: Pairs, centre: bool) -> dict[str, Any]:
    """:func:`rank_correlation` with a bootstrap interval that draws every method's networks
    again."""
    rng, sample = make_rng(BOOTSTRAP_SEED), []
    for _ in range(RESAMPLES):
        drawn = []
        for a, b in groups:
            i = rng.integers(0, len(a), len(a))
            drawn.append((a[i], b[i]))
        sample.append(rank_correlation(drawn, centre))
    low, high = percentile(sample, 2.5), percentile(sample, 97.5)
    return {
        "estimate": rank_correlation(groups, centre),
        "ci": [low, high],
        "sign": int(low > 0) - int(high < 0),
        "networks": int(sum(len(a) for a, _ in groups)),
    }


def hypotheses(rows: dict[str, list[dict[str, Any]]], neuron: dict[str, Any]) -> dict[str, Any]:
    """The five predictions of the Brief on the networks that count: ``rows[arm]`` holds one dict
    of scores per network, with S11's ``Q_gentle``. Every arm is measured; only the arms a
    prediction names decide whether it ``holds``."""

    def r(arm: str, kind: str) -> list[float]:
        return [row[f"R_{kind}"] for row in rows[arm]]

    h1 = {a: contrast(r(a, "noise"), float(neuron["R_noise"])) for a in ARMS}
    h2 = {a: contrast(r("imitation", "grip"), r(a, "grip")) for a in ARMS if a != "imitation"}
    h3 = {
        mine: {a: contrast(r(mine, "drag"), r(a, "drag")) for a in ARMS if a not in FROM_EXPERT}
        for mine in FROM_EXPERT
    }
    h4 = {a: contrast(r("ppo", "starts"), r(a, "starts")) for a in ARMS if a != "ppo"}
    pairs = [
        (np.array([x["R_all"] for x in rows[a]]), np.array([x["Q_gentle"] for x in rows[a]]))
        for a in ARMS
    ]
    h5 = {"within_methods": correlation(pairs, True), "all_networks": correlation(pairs, False)}
    return {
        "H1": {"holds": all(c["sign"] > 0 for c in h1.values()), "noise_minus_neuron": h1},
        "H2": {
            "holds": all(h2[a]["sign"] > 0 for a in (*WHOLE_DRIVES, "ppo")),
            "grip_imitation_minus": h2,
        },
        "H3": {
            "holds": all(h3[m][a]["sign"] > 0 for m in FROM_EXPERT for a in WHOLE_DRIVES),
            **{f"drag_{mine}_minus": by for mine, by in h3.items()},
        },
        "H4": {
            "holds": all(h4[a]["sign"] > 0 for a in ("imitation", "ga")),
            "starts_ppo_minus": h4,
        },
        "H5": {"holds": h5["within_methods"]["sign"] > 0, "R_all_with_Q_gentle": h5},
    }


# ── looked at after the results (post hoc) ──────────────────────────────────────────────────


def partial_rank_correlation(groups: list[tuple[np.ndarray, ...]]) -> float:
    """The rank correlation of x and y within methods after removing from both what a third number
    z explains: each group is (x, y, z); ranks of the centred values, a straight line in the rank
    of z taken off, then the correlation of what is left."""
    x, y, z = (_ranks(np.concatenate([g[i] - np.median(g[i]) for g in groups])) for i in range(3))
    z = z - z.mean()
    if not z.any():
        return 0.0
    left = [v - v.mean() - z * float((v - v.mean()) @ z) / float(z @ z) for v in (x, y)]
    if min(np.std(v) for v in left) < 1e-9:
        return 0.0
    return float(np.corrcoef(*left)[0, 1])


def partial_correlation(groups: list[tuple[np.ndarray, ...]]) -> dict[str, Any]:
    """:func:`partial_rank_correlation` with the bootstrap interval of :func:`correlation`."""
    rng, sample = make_rng(BOOTSTRAP_SEED), []
    for _ in range(RESAMPLES):
        draws = [rng.integers(0, len(g[0]), len(g[0])) for g in groups]
        sample.append(
            partial_rank_correlation(
                [tuple(v[i] for v in g) for g, i in zip(groups, draws, strict=True)]
            )
        )
    low, high = percentile(sample, 2.5), percentile(sample, 97.5)
    return {
        "estimate": partial_rank_correlation(groups),
        "ci": [low, high],
        "sign": int(low > 0) - int(high < 0),
    }


def endings(drives: list[Drives]) -> dict[str, dict[str, float]]:
    """How the drives end at every size of the car's changes: the share of each status."""
    out: dict[str, dict[str, float]] = {}
    for c in conditions():
        if c.kind in CAR:
            states = [e["status"] for d in drives for e in d[c.key]]
            out[c.key] = {s: states.count(s) / len(states) for s in sorted(set(states))}
    return out


def starts_by_heading(drives: list[Drives], places: list[tuple[str, int]]) -> dict[str, float]:
    """The share of drives finished from the starts that count, by how far the car is turned."""
    turned = {c.key: c.heading_deg for c in conditions() if c.kind == "starts"}
    return {
        f"{h:g}": float(
            np.mean([finished(d[k][car]) for d in drives for k, car in places if turned[k] == h])
        )
        for h in HEADING_SHIFTS_DEG
    }


def post_hoc(
    rows: dict[str, list[dict[str, Any]]],
    neuron: dict[str, Any],
    drives_of: Callable[[dict[str, Any]], Drives],
    places: list[tuple[str, int]],
) -> dict[str, Any]:
    """Everything looked at after the verdicts were known, on the networks that count."""

    def column(arm: str, key: str) -> np.ndarray:
        return np.array([r[key] for r in rows[arm]])

    def pairs(x: str, y: str, arms: tuple[str, ...] = ARMS) -> Pairs:
        return [(column(a, x), column(a, y)) for a in arms]

    def drag(arm: str, at: slice) -> list[float]:
        return [float(np.mean(r["by_size"]["drag"][at])) for r in rows[arm]]

    own = tuple(a for a in ARMS if a not in FROM_EXPERT)
    kinds = (*(f"R_{k}" for k in KINDS), "R_all")
    return {
        "minus_neuron": {
            k: {a: contrast(list(column(a, k)), float(neuron[k])) for a in ARMS} for k in kinds
        },
        "noise_imitation_minus_dagger": contrast(
            list(column("imitation", "R_noise")), list(column("dagger", "R_noise"))
        ),
        "drag_imitation_minus": {
            name: {a: contrast(drag("imitation", at), drag(a, at)) for a in own}
            for name, at in (("less", slice(0, 2)), ("more", slice(2, 4)))
        },
        "within_methods": {
            **{f"{k}_with_Q_gentle": correlation(pairs(k, "Q_gentle"), True) for k in kinds},
            "lap_s_with_Q_gentle": correlation(pairs("lap_s", "Q_gentle"), True),
            "lap_s_with_R_grip": correlation(pairs("lap_s", "R_grip"), True),
            "lap_s_with_R_all": correlation(pairs("lap_s", "R_all"), True),
            "R_all_with_Q_gentle_given_lap_s": partial_correlation(
                [tuple(column(a, k) for k in ("R_all", "Q_gentle", "lap_s")) for a in ARMS]
            ),
            "B_with_R_drag_own_driving": correlation(pairs("B", "R_drag", own), True),
            "shake_with_R_noise": correlation(pairs("shake", "R_noise"), True),
        },
        "endings": {a: endings([drives_of(r) for r in rows[a]]) for a in ARMS},
        "finished_by_heading_deg": {
            a: starts_by_heading([drives_of(r) for r in rows[a]], places) for a in ARMS
        },
    }


# ── the failures ────────────────────────────────────────────────────────────────────────────


def pick_changed_world(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The first rule of the Brief: among the mildest changes, the network that counts and gets
    least far on average (ties: the lowest seed, then the order of ARMS, then of MILDEST)."""
    found = [
        (row["by_size"][kind][SIZES[kind].index(size)], row["seed"], i, j)
        for i, arm in enumerate(ARMS)
        for row in rows[arm]
        for j, (kind, size) in enumerate(MILDEST)
    ]
    average, seed, i, j = min(found)
    row = next(r for r in rows[ARMS[i]] if r["seed"] == seed)
    kind, size = MILDEST[j]
    return {
        **{k: row[k] for k in ("arm", "seed", "run_id", "unit")},
        "kind": kind,
        "size": size,
        "average_progress": average,
    }


def shift_size(c: Condition) -> float:
    """How far a shifted start is from the exam's: 1.5 m counts as much as 15 degrees."""
    return abs(c.lateral_m) / 1.5 + abs(c.heading_deg) / 15.0


def pick_odd_start(
    rows: dict[str, list[dict[str, Any]]],
    drives_of: Callable[[dict[str, Any]], Drives],
    places: list[tuple[str, int]],
) -> dict[str, Any]:
    """The second rule: the network that counts with the lowest R for starts (ties: the lowest
    seed, then the order of ARMS), at the smallest shift with a counted start where it crashes
    (ties: the order of the conditions, then the lowest car)."""
    _, seed, i = min((r["R_starts"], r["seed"], i) for i, a in enumerate(ARMS) for r in rows[a])
    row = next(r for r in rows[ARMS[i]] if r["seed"] == seed)
    drives, order = drives_of(row), {c.key: n for n, c in enumerate(conditions())}
    _, n, car = min(
        (shift_size(conditions()[order[key]]), order[key], car)
        for key, car in places
        if drives[key][car]["status"] == "crashed"
    )
    c = conditions()[n]
    return {
        **{k: row[k] for k in ("arm", "seed", "run_id", "unit", "R_starts")},
        "kind": "starts",
        "lateral_m": c.lateral_m,
        "heading_deg": c.heading_deg,
        "car_index": car,
    }


def condition_of(f: dict[str, Any]) -> Condition:
    """The condition a finished failure record was driven under."""
    return next(c for c in conditions() if c.key == f["condition"])


def failure_drive(runs_dir: Path, f: dict[str, Any], c: Condition, car: int) -> dict[str, Any]:
    """One car's drive again under ``c``, with the expert's label at every step (the expert knows
    the changed car; it never steers). ``view`` is what the network was shown."""
    network = RunStore.open(runs_dir / f["run_id"]).load_checkpoint(f["unit"])
    world = world_for(c)
    sensed = sensing(network_policy(network), c, keep=True)
    policy = ExpertLabelled(sensed, ScriptedExpert(world))
    rec = run_episode(world, policy)
    n = int(driven_steps(rec)[car])
    view = np.stack(sensed.seen) if isinstance(sensed, NoisySensors) else rec.observation
    return {
        "episode": kept_episodes(rec)[car],
        "steps": n,
        "truth": rec.observation[:n, car],
        "view": view[:n, car],
        "action": rec.action[:n, car],
        "label": np.array(policy.labels)[:n, car],
        "x": rec.x[: n + 1, car],
        "y": rec.y[: n + 1, car],
        "v": rec.v[: n + 1, car],
        "progress_m": rec.progress[: n + 1, car],
    }


def worst_drive(f: dict[str, Any], drives: Drives) -> tuple[Condition, int]:
    """The condition and car a picked failure is shown with. A changed world: at its size, the
    drive that gets least far (ties: the earliest repeat, then the lowest car)."""
    if f["kind"] == "starts":
        shift = Condition("starts", lateral_m=f["lateral_m"], heading_deg=f["heading_deg"])
        return shift, f["car_index"]
    same = [c for c in conditions() if c.kind == f["kind"] and c.size == f["size"]]
    _, n, car = min(
        (progress(e), n, i) for n, c in enumerate(same) for i, e in enumerate(drives[c.key])
    )
    return same[n], car


def failure(runs_dir: Path, f: dict[str, Any], drives: Drives) -> dict[str, Any]:
    """A picked failure, read 1 s, 0.5 s and 1 step before it ended."""
    c, car = worst_drive(f, drives)
    d = failure_drive(runs_dir, f, c, car)
    network = RunStore.open(runs_dir / f["run_id"]).load_checkpoint(f["unit"])
    policy, reading = network_policy(network), script("study_s11").network_reading

    def moment(t: int) -> dict[str, Any]:
        view, faster = d["view"][t], d["view"][t].copy()
        faster[SPEED_INPUT] += SPEED_STEP / DEFAULT_PARAMS.v_max
        return {
            "step": t,
            "time_s": round(t / FPS, 2),
            "progress_m": round(float(d["progress_m"][t]), 1),
            "rays_m": [round(float(o) * 50.0, 1) for o in d["truth"][t][:5]],
            "rays_shown_m": [round(float(o) * 50.0, 1) for o in view[:5]],
            "speed_mps": round(float(d["v"][t]), 2),
            "heading_error_deg": round(float(d["truth"][t][6]) * 180.0, 1),
            "action": [round(float(a), 3) for a in d["action"][t]],
            "expert_label": [round(float(a), 3) for a in d["label"][t]],
            "throttle_if_3_mps_faster": round(float(policy.act(faster[None])[0, 1]), 3),
            "network_view": reading(network, view),
        }

    n, e = d["steps"], d["episode"]
    backs = (("one_second_before", FPS), ("half_second_before", FPS // 2), ("last_step", 1))
    return {
        **f,
        "condition": c.key,
        "car_index": car,
        "start_s0_m": round(float(exam_starts(loop().length)[0][car]), 1),
        "start_lateral_m": place(c, car)[1],
        "start_heading_deg": c.heading_deg,
        **{k: e[k] for k in ("status", "steps", "progress_frac")},
        "same_as_the_saved_drive": e == drives[c.key][car],
        "end_s_m": round(float(e["end_s_m"]), 1),
        "end": script("study_s7_followup").where_on_track(loop(), float(e["end_s_m"])),
        "top_speed": round(float(np.max(d["v"])), 2),
        "mean_speed": round(float(np.mean(d["v"][1:])), 2),
        "braking_share": round(float(np.mean(d["action"][:, 1] < 0.0)), 3),
        "expert_would_brake_share": round(float(np.mean(d["label"][:, 1] < 0.0)), 3),
        "moments": {name: moment(max(0, n - back)) for name, back in backs},
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def check_unchanged(runs_dir: Path, job: dict[str, Any], drives: Drives) -> None:
    """The unchanged drives must be the exam card's, number for number."""
    card = RunStore.open(runs_dir / job["run_id"]).load_exam(job["unit"]).tracks[0]
    if [{k: e[k] for k in KEPT} for e in card.episodes] != drives["nothing"]:
        raise SystemExit(f"{job['run_id']} unit {job['unit']}: not its exam card's drives")


def arm_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Median and IQR over the networks of every number."""
    band = script("study_s7").band
    names = [k for k in rows[0] if k[:2] in ("R_", "C_", "Q_") or k in ("T", "B", "shake", "lap_s")]
    out: dict[str, Any] = {}
    for k in names:
        if known := [r[k] for r in rows if r[k] is not None]:
            out[k] = band(known)
    for curve in ("by_size", "finished_by_size"):
        out[curve] = {
            kind: [band(list(v)) for v in zip(*(r[curve][kind] for r in rows), strict=True)]
            for kind in rows[0][curve]
        }
    return {"networks": len(rows), **out}


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Score every driver, give the verdicts, replay the failures, write ``S12_results.json``."""
    s11 = read_s11()
    in_s11 = {r["run_id"]: r["normal"] for a in ARMS for r in s11["per_seed"][a]}
    jobs = jobs_of(s11)
    saved: dict[tuple[str, int | None], dict[str, Any]] = {}
    for job in jobs:
        data = load_drives(runs_dir, job)
        if data is None:
            raise SystemExit(f"no drives for {job['arm']} {job['run_id']}; run --drive first")
        check_unchanged(runs_dir, job, data["drives"])
        saved[job["arm"], job["seed"]] = data
    places = counted_places(saved["scripted_expert", None]["drives"])
    rows: dict[str, list[dict[str, Any]]] = {}
    for job in jobs:
        row = {**job, **scores(saved[job["arm"], job["seed"]], places)}
        if job["run_id"] in in_s11:
            row["Q_gentle"] = in_s11[job["run_id"]]["Q_gentle"]
            row["lap_s"] = in_s11[job["run_id"]]["L"]  # the training lap; None if it never laps
        rows.setdefault(job["arm"], []).append(row)
    counted = {arm: counting(rows[arm]) for arm in ARMS}

    def drives_of(row: dict[str, Any]) -> Drives:
        return saved[row["arm"], row["seed"]]["drives"]

    picked = {
        "changed_world": pick_changed_world(counted),
        "odd_start": pick_odd_start(counted, drives_of, places),
    }
    made = {
        "study": STUDY,
        "design": {
            "track": TRAINING_TRACK,
            "networks_from": "S11, the normal network of every run",
            "seeds": list(SEEDS),
            "noise_m": list(NOISE_M),
            "noise_repeats": NOISE_REPEATS,
            "noise_seed": NOISE_SEED,
            "car": {k: list(v) for k, v in CAR.items()},
            "lateral_shifts_m": list(LATERAL_SHIFTS),
            "heading_shifts_deg": list(HEADING_SHIFTS_DEG),
            "places_that_count": len(places),
            "conditions": len(conditions()),
            "conditions_fingerprint_prefix": conditions_digest()[:8],
            "bootstrap": {"resamples": RESAMPLES, "seed": BOOTSTRAP_SEED},
        },
        "hypotheses": hypotheses(counted, rows["hand_neuron"][0]),
        "post_hoc": post_hoc(counted, rows["hand_neuron"][0], drives_of, places),
        "arms": {arm: arm_summary(counted[arm]) for arm in ARMS},
        "arms_every_network": {arm: arm_summary(rows[arm]) for arm in ARMS},
        "baselines": {arm: arm_summary(rows[arm]) for arm in (*FIXED, "random_network")},
        "failures": {name: failure(runs_dir, f, drives_of(f)) for name, f in picked.items()},
        "per_network": rows,
    }
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    f = script("study_s9")._f
    print(f"S12: written to {RESULTS_FILE.name}")
    names = (*(f"R_{k}" for k in KINDS), "R_all", "B", "shake")
    for group in ("arms", "baselines", "arms_every_network"):
        print(f"  {group}")
        for arm, s in made[group].items():
            row = "  ".join(f"{k} {f(s[k])}" for k in names if k in s)
            print(f"    {arm:16s} n={s['networks']:2d}  {row}")
    for name, h in made["hypotheses"].items():
        print(f"  {name}: {'HOLDS' if h['holds'] else 'does not hold'}")
        for key, by in h.items():
            for arm, c in by.items() if isinstance(by, dict) else ():
                (a, b), e = c["ci"], c["estimate"]
                print(f"    {key} {arm:15s} {e:+.3f} [{a:+.3f}, {b:+.3f}] sign {c['sign']:+d}")
    for name, x in made["failures"].items():
        print(f"  {name}: { ({k: v for k, v in x.items() if k != 'moments'}) }")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drive", action="store_true", help="make the missing drives")
    parser.add_argument("--drive-again", action="store_true", help="make every drive again")
    parser.add_argument("--only-drive", action="store_true", help="skip the analysis")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument(
        "--only-figures", action="store_true", help="redraw them from the results file"
    )
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.drive or args.drive_again or args.only_drive:
        drive(runs_dir, args.workers, args.drive_again)
    if args.only_drive:
        return
    if args.only_figures:
        made = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    else:
        made = analyse(runs_dir)
    if args.figures or args.only_figures:
        script("study_s12_figures").draw_figures(sys.modules[__name__], made, runs_dir, FIGURES_DIR)


if __name__ == "__main__":
    main()
