"""Study S12b part 1: S12's changes together, and at other sizes (limitation L12.6).

Run from the repository root:

    uv run python scripts/study_s12b.py --drive --workers 11               # drive and analyse
    uv run python scripts/study_s12b.py                                    # only analyse
    uv run --with matplotlib python scripts/study_s12b.py --figures        # analyse and draw
    uv run --with matplotlib python scripts/study_s12b.py --only-figures   # redraw from the JSON

Design and predictions: limitation L12.6's Brief and docs/studies/S12b.md, written before any
drive. Nothing is trained.

**Drivers.** S12's 103 (S11's normal network of nine methods, seeds 20-29, and S11's baselines,
read with S12's own ``jobs_of``) and S13's 90 validation picks (nine methods trained on the ten
training roads, seeds 20-29, read from docs/studies/S13_results.json).

**Road and conditions.** S12's: ``train_loop_01``, the exam's 10 starts, 2 laps. Every driver
meets a *second set of sizes* of each change and *five combinations* at sizes S12 drove alone
(:func:`new_conditions`); S13's picks also meet S12's own 67 conditions (:func:`first_set`). A
condition's key is S12's key whenever it is one of S12's conditions, so S12's cache in
``runs/.s12_drives/`` is read as it is; this study's drives go to ``runs/.s12b_drives/``. A noise
condition uses S12's error stream of its sigma and repeat, so "noise 2 #3 + grip 0.8" meets the
same errors at every step as S12's "noise 2 #3".

**Scores.** S12's: P the mean progress under a condition (noise: over its 5 repeats too), R of a
kind the mean of P over its sizes, R2 the same over the second set, B easing off. A network counts
if it finishes all 10 starts unchanged. For a combination a + b the shortfall is
S = min(P(a), P(b)) - P(a + b); the network obeys it when S >= -0.01 (C1).

Numbers go to docs/studies/S12b_results.json, key ``part1`` (the same bytes on every analysis of
the same drives), pictures to docs/studies/figures/.
"""

import os

# One thread per process: the drives go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from datetime import datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.rng import make_rng  # noqa: E402
from neurodrive.env.car import DEFAULT_PARAMS  # noqa: E402
from neurodrive.env.disturb import CAR_CHANGES, NoisySensors, changed_car, noise_rng  # noqa: E402
from neurodrive.env.episode import run_episode  # noqa: E402
from neurodrive.env.experts import ScriptedExpert  # noqa: E402
from neurodrive.env.policies import Policy, network_policy  # noqa: E402
from neurodrive.env.world import World, WorldConfig  # noqa: E402
from neurodrive.experiment.exam import TRAINING_TRACK, exam_starts, shifted_starts  # noqa: E402
from neurodrive.experiment.stats import percentile  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.supervised.dagger import ExpertLabelled  # noqa: E402
from neurodrive.learn.supervised.demos import driven_steps  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STUDIES = ROOT / "docs" / "studies"
S13_RESULTS = STUDIES / "S13_results.json"
RESULTS_FILE = STUDIES / "S12b_results.json"
FIGURES_DIR = STUDIES / "figures"
CACHE = ".s12b_drives"  # under the runs folder

STUDY = "S12b"
SEEDS = tuple(range(20, 30))
BOOTSTRAP_SEED = 2026
RESAMPLES = 10_000
NOISE_SEED = 122  # S12's: each (sigma, repeat) has its own child stream
NOISE_REPEATS = 5
CAR = tuple(CAR_CHANGES)  # grip, drag, brakes

# Fixed in the Brief, before any drive.
SECOND: dict[str, tuple[float, ...]] = {
    "noise": (0.5, 1.5, 3.0, 6.0),
    "grip": (0.95, 0.85, 0.75, 0.65),
    "drag": (0.6, 0.9, 1.25, 1.75),
    "brakes": (0.75, 0.4),
}
COMBOS: dict[str, dict[str, float]] = {
    "noise+grip": {"noise": 2.0, "grip": 0.8},
    "noise+drag": {"noise": 2.0, "drag": 1.5},
    "grip+drag": {"grip": 0.8, "drag": 0.75},
    "grip+brakes": {"grip": 0.8, "brakes": 0.5},
    "all_four": {"noise": 2.0, "grip": 0.8, "drag": 0.75, "brakes": 0.5},
}
PAIRS = ("noise+grip", "noise+drag", "grip+drag", "grip+brakes")  # the two-change ones (C1)
SLACK = 0.01  # C1: P(a + b) <= min(P(a), P(b)) + SLACK
C1_SHARE = 0.8
C2_KINDS = ("noise", "grip", "drag")
C2_MIN_RHO = 0.8
C3_ARMS = ("ga", "es", "ppo")
C3_MAX_B = 0.10
S12_COUNTED = 79  # S12's networks that finish all 10 starts unchanged (a guard)


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s12() -> ModuleType:
    return script("study_s12")


ARMS: tuple[str, ...] = (
    *("imitation", "dagger", "random_search", "ga", "es", "neat"),
    *("reinforce", "actor_critic", "ppo"),
)


# ── the conditions ──────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Condition:
    """One changed world: 10 drives. Any of noise (sigma in metres, with its repeat), the car's
    grip, drag and brakes factors, together; or a shifted start (``shifted``)."""

    noise: float = 0.0
    repeat: int = 0
    grip: float = 1.0
    drag: float = 1.0
    brakes: float = 1.0
    shifted: bool = False
    lateral_m: float = 0.0
    heading_deg: float = 0.0

    @property
    def car(self) -> dict[str, float]:
        """The car's changed factors, by name: {"grip": 0.8, "drag": 0.75}."""
        return {k: getattr(self, k) for k in CAR if getattr(self, k) != 1.0}

    @property
    def key(self) -> str:
        """S12's key for S12's conditions ("noise 2 #3", "grip 0.8", "starts -3 m 15 deg",
        "nothing"); the parts joined by " + " for a combination ("noise 2 #3 + grip 0.8")."""
        if self.shifted:
            return f"starts {self.lateral_m:g} m {self.heading_deg:g} deg"
        parts = [f"noise {self.noise:g} #{self.repeat}"] if self.noise > 0 else []
        parts += [f"{k} {v:g}" for k, v in self.car.items()]
        return " + ".join(parts) or "nothing"


NOTHING = Condition()


def from_s12(c: Any) -> Condition:
    """One of S12's conditions in this study's form; its key is S12's."""
    if c.kind == "nothing":
        return NOTHING
    if c.kind == "starts":
        return Condition(shifted=True, lateral_m=c.lateral_m, heading_deg=c.heading_deg)
    if c.kind == "noise":
        return Condition(noise=c.size, repeat=c.repeat)
    return Condition(**{c.kind: c.size})


def with_changes(changes: dict[str, float], repeat: int = 0) -> Condition:
    """A condition from {"noise": sigma, "grip": factor, ...}."""
    return Condition(repeat=repeat if changes.get("noise", 0) > 0 else 0, **changes)


def repeats(changes: dict[str, float]) -> list[Condition]:
    """The drives of one set of changes: 5 repeats with noise, else one."""
    n = NOISE_REPEATS if changes.get("noise", 0) > 0 else 1
    return [with_changes(changes, r) for r in range(n)]


@cache
def first_set() -> tuple[Condition, ...]:
    """S12's 67 conditions, the unchanged world first."""
    return tuple(from_s12(c) for c in s12().conditions())


@cache
def second_set() -> tuple[Condition, ...]:
    """The second set of sizes: 20 noise drives, 4 grip, 4 drag, 2 brakes."""
    return tuple(c for kind, sizes in SECOND.items() for s in sizes for c in repeats({kind: s}))


@cache
def combo_set() -> tuple[Condition, ...]:
    """The five combinations: 17 conditions (three of them with 5 noise repeats)."""
    return tuple(c for changes in COMBOS.values() for c in repeats(changes))


@cache
def new_conditions() -> tuple[Condition, ...]:
    """What every driver meets: the unchanged world (the check), the second set, the combos."""
    return (NOTHING, *second_set(), *combo_set())


@cache
def conditions_of(group: str) -> tuple[Condition, ...]:
    """S12's drivers ("s12") meet the new conditions (their first set is in S12's cache); S13's
    ("s13") meet S12's 67 as well; the guard ("guard") meets S12's 67 again."""
    if group == "s12":
        return new_conditions()
    if group == "guard":
        return first_set()
    return (*first_set(), *new_conditions()[1:])


def design_digest() -> str:
    """A short fingerprint of the design, so old drives are never reused with another one."""
    every = [asdict(c) for c in conditions_of("s13")]
    text = json.dumps([every, NOISE_SEED, NOISE_REPEATS], sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def world_for(c: Condition) -> World:
    """The loop under ``c``, its 10 cars at their starts (one batch, as in the exam)."""
    track = s12().loop()
    params = changed_car(c.car) if c.car else DEFAULT_PARAMS
    world = World(track, WorldConfig.for_track(track), params)
    if c.shifted:
        s0, lateral, heading = shifted_starts(
            track.length, c.lateral_m, float(np.radians(c.heading_deg))
        )
        world.reset(s0=s0, lateral=lateral, heading_offset=heading)
    else:
        s0, lateral = exam_starts(track.length)
        world.reset(s0=s0, lateral=lateral)
    return world


def sensing(policy: Policy, c: Condition, keep: bool = False) -> Policy:
    """``policy`` behind noisy sensors with S12's stream when ``c`` has noise, else itself."""
    if c.noise <= 0:
        return policy
    return NoisySensors(policy, c.noise, noise_rng(NOISE_SEED, c.noise, c.repeat), keep=keep)


# ── the drivers and their drives ────────────────────────────────────────────────────────────


def s12_jobs() -> list[dict[str, Any]]:
    """S12's 103 drivers, as S12 listed them, marked group "s12"."""
    return [{**j, "group": "s12"} for j in s12().jobs_of(s12().read_s11())]


def s13_jobs(runs_dir: Path) -> list[dict[str, Any]]:
    """S13's 90 validation picks; each run must be there and completed."""
    rows = json.loads(S13_RESULTS.read_text(encoding="utf-8"))["per_run"]
    jobs = []
    for r in rows:
        run_id = r["multi"]["run_id"]
        meta = RunStore.open(runs_dir / run_id).read_meta()
        if meta.get("status") != "completed":
            raise SystemExit(f"S13's run {run_id} is not completed")
        unit = r["multi"]["valid"]["unit"]
        jobs.append(
            {"group": "s13", "arm": r["arm"], "seed": r["seed"], "run_id": run_id, "unit": unit}
        )
    jobs.sort(key=lambda j: (ARMS.index(j["arm"]), j["seed"]))
    if [(j["arm"], j["seed"]) for j in jobs] != [(a, s) for a in ARMS for s in SEEDS]:
        raise SystemExit("S13_results.json does not hold one pick per method and seed 20-29")
    return jobs


def guard_jobs() -> list[dict[str, Any]]:
    """G2's drivers: S12's seed-20 network of each method and the two experts."""
    jobs = s12_jobs()
    picked = [j for j in jobs if j["arm"] in ARMS and j["seed"] == SEEDS[0]]
    picked += [j for j in jobs if j["arm"] in ("scripted_expert", "expert_not_told")]
    return [{**j, "group": "guard"} for j in picked]


def drive_file(runs_dir: Path, job: dict[str, Any]) -> Path:
    name = s12().drive_file(runs_dir, job).name  # <run id>-u<unit>.json, or the expert not told
    return runs_dir / CACHE / f"{job['group']}-{name}"


def _drive_job(job: tuple[str, dict[str, Any]]) -> str:
    """Drive one driver under every condition of its group and save how far each car got."""
    runs_dir, one = Path(job[0]), job[1]
    make_policy = s12().driver_for(runs_dir, one)
    drives: dict[str, list[dict[str, Any]]] = {}
    easing = shake = None
    for c in conditions_of(one["group"]):
        world = world_for(c)
        policy = make_policy(world)
        rec = run_episode(world, sensing(policy, c))
        drives[c.key] = s12().kept_episodes(rec)
        if c == NOTHING and "expert" not in one["arm"]:
            driving = rec.alive[: rec.n_steps]
            views = rec.observation[: rec.n_steps][driving]
            easing = s12().easing_off(policy, views)
            shake = s12().steering_shake(policy, views)
    path = drive_file(runs_dir, one)
    path.parent.mkdir(exist_ok=True)
    made = {
        "design": design_digest(),
        "drives": drives,
        "easing_off": easing,
        "steering_shake": shake,
    }
    path.write_text(json.dumps(made, sort_keys=True) + "\n", encoding="utf-8")
    return path.name


def load_drives(runs_dir: Path, job: dict[str, Any]) -> dict[str, Any] | None:
    """The saved drives, or None when there are none for today's design."""
    path = drive_file(runs_dir, job)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if data["design"] == design_digest() else None


def every_job(runs_dir: Path) -> list[dict[str, Any]]:
    """The longest first: S13's picks, then S12's drivers, then the guard."""
    return [*s13_jobs(runs_dir), *s12_jobs(), *guard_jobs()]


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all of them), several processes side by side."""
    jobs = [j for j in every_job(runs_dir) if again or load_drives(runs_dir, j) is None]
    n = sum(len(conditions_of(j["group"])) for j in jobs)
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} drivers, {n} conditions in all", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(_drive_job, [(str(runs_dir), j) for j in jobs]), start=1):
            if i % 20 == 0 or i == len(jobs):
                print(f"{datetime.now():%H:%M:%S} {i} of {len(jobs)}", flush=True)


# ── the scores ──────────────────────────────────────────────────────────────────────────────


def progress_of(drives: dict[str, list[dict[str, Any]]], keys: list[str]) -> float:
    """P: the mean progress over every drive of ``keys`` (a noise change: all its repeats)."""
    return float(np.mean([e["progress_frac"] for k in keys for e in drives[k]]))


def finished_of(drives: dict[str, list[dict[str, Any]]], keys: list[str]) -> float:
    return float(np.mean([e["status"] == "finished" for k in keys for e in drives[k]]))


def keys_of(changes: dict[str, float]) -> list[str]:
    return [c.key for c in repeats(changes)]


def second_scores(drives: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """P at every size of the second set, and R2 of each kind, their mean. Grip P 1.0, 1.0, 0.6
    and 0.3 give R2 0.725."""
    by_size = {
        k: [progress_of(drives, keys_of({k: s})) for s in sizes] for k, sizes in SECOND.items()
    }
    return {
        "by_size2": by_size,
        "finished_by_size2": {
            k: [finished_of(drives, keys_of({k: s})) for s in sizes] for k, sizes in SECOND.items()
        },
        **{f"R2_{k}": float(np.mean(v)) for k, v in by_size.items()},
    }


def combo_score(
    drives: dict[str, list[dict[str, Any]]], changes: dict[str, float]
) -> dict[str, Any]:
    """One combination: P, the singles' P, the shortfall S = min(singles) - P, whether the network
    obeys (S >= -SLACK), the independence model (the singles' product) and the gap to it.
    P 0.62 with singles 0.95 and 0.70: S +0.08, obeys, product 0.665, gap -0.045."""
    p = progress_of(drives, keys_of(changes))
    singles = {k: progress_of(drives, keys_of({k: v})) for k, v in changes.items()}
    worst = min(singles.values())
    product = float(math.prod(singles.values()))
    states = [e["status"] for k in keys_of(changes) for e in drives[k]]
    return {
        "P": p,
        "singles": singles,
        "min_single": worst,
        "shortfall": worst - p,
        "obeys": bool(p <= worst + SLACK),
        "product": product,
        "gap_to_product": p - product,
        "endings": {s: states.count(s) / len(states) for s in sorted(set(states))},
    }


def network_row(
    job: dict[str, Any], data: dict[str, Any], places: list[tuple[str, int]]
) -> dict[str, Any]:
    """One driver's numbers: S12's scores of the first set, the second set's, the combinations'."""
    first = {k: data["drives"][k] for k in (c.key for c in first_set())}
    row = {k: job[k] for k in ("group", "arm", "seed", "run_id", "unit")}
    row.update(s12().scores({**data, "drives": first}, places))
    row.update(second_scores(data["drives"]))
    row["combos"] = {name: combo_score(data["drives"], ch) for name, ch in COMBOS.items()}
    return row


# ── the statistics ──────────────────────────────────────────────────────────────────────────


def rho(a: list[float], b: list[float]) -> float:
    """Spearman's rank correlation of two lists of the same methods (ties share their average
    rank). Ranks 1, 2, 3, 4 against 1, 3, 2, 4 give 0.80."""
    ra, rb = s12()._ranks(np.asarray(a, float)), s12()._ranks(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def order_agreement(groups: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """ρ of the methods' medians of x and of y (one pair of arrays per method, one entry per
    network), with a bootstrap interval that draws every method's networks again."""

    def medians(gs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[list[float], list[float]]:
        return [float(np.median(x)) for x, _ in gs], [float(np.median(y)) for _, y in gs]

    rng, sample = make_rng(BOOTSTRAP_SEED), []
    for _ in range(RESAMPLES):
        drawn = []
        for x, y in groups:
            i = rng.integers(0, len(x), len(x))
            drawn.append((x[i], y[i]))
        sample.append(rho(*medians(drawn)))
    first, second = medians(groups)
    return {
        "estimate": rho(first, second),
        "ci": [percentile(sample, 2.5), percentile(sample, 97.5)],
        "medians_first": first,
        "medians_second": second,
    }


def contrast(a: list[float], b: list[float] | float) -> dict[str, Any]:
    return s12().contrast(a, b)


def paired(a: list[float], b: list[float]) -> dict[str, Any]:
    """The median of the per-seed differences a - b, its interval, and ``sign`` as in S12."""
    d = script("study_s7").paired(a, b, BOOTSTRAP_SEED)
    low, high = d["ci"]
    return {"estimate": d["estimate"], "ci": [low, high], "sign": int(low > 0) - int(high < 0)}


def band(values: list[float]) -> dict[str, float]:
    return script("study_s7").band(values)


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def judge_c1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """C1 on S12's counted networks: per two-change combination, the share that obeys."""
    by = {}
    for name in PAIRS:
        obeys = [r["combos"][name]["obeys"] for r in rows]
        by[name] = {"networks": len(rows), "obey": int(sum(obeys)), "share": float(np.mean(obeys))}
    return {"holds": all(v["share"] >= C1_SHARE for v in by.values()), "by_combination": by}


def judge_c2(counted: dict[str, list[dict[str, Any]]], neuron: dict[str, Any]) -> dict[str, Any]:
    """C2a: for noise, grip and drag the methods' order by median R and by median R2, ρ >= 0.8
    (brakes reported only). C2b: S12's H1 and H3 hold again on the second set, H2 does not."""

    def column(arm: str, key: str) -> np.ndarray:
        return np.array([r[key] for r in counted[arm]])

    orders = {
        kind: order_agreement([(column(a, f"R_{kind}"), column(a, f"R2_{kind}")) for a in ARMS])
        for kind in (*C2_KINDS, "brakes")
    }
    c2a = all(orders[k]["estimate"] >= C2_MIN_RHO for k in C2_KINDS)

    def r2(arm: str, kind: str) -> list[float]:
        return list(column(arm, f"R2_{kind}"))

    whole, from_expert = s12().WHOLE_DRIVES, s12().FROM_EXPERT
    h1 = {a: contrast(r2(a, "noise"), float(neuron["R2_noise"])) for a in ARMS}
    h2 = {a: contrast(r2("imitation", "grip"), r2(a, "grip")) for a in ARMS if a != "imitation"}
    h3 = {
        m: {a: contrast(r2(m, "drag"), r2(a, "drag")) for a in ARMS if a not in from_expert}
        for m in from_expert
    }
    holds = {
        "H1": all(c["sign"] > 0 for c in h1.values()),
        "H2": all(h2[a]["sign"] > 0 for a in (*whole, "ppo")),
        "H3": all(h3[m][a]["sign"] > 0 for m in from_expert for a in whole),
    }
    c2b = holds["H1"] and holds["H3"] and not holds["H2"]
    return {
        "holds": c2a and c2b,
        "C2a": {"holds": c2a, "orders": orders},
        "C2b": {
            "holds": c2b,
            "second_set_holds": holds,
            "noise_minus_neuron": h1,
            "grip_imitation_minus": h2,
            **{f"drag_{m}_minus": by for m, by in h3.items()},
        },
    }


def judge_c3(
    s13: dict[str, list[dict[str, Any]]], s12_all: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """C3: for S13's GA, ES and PPO the median B over all 10 picks is below 0.10, and B is not
    clearly higher than for the same seed's one-road network of S12. Every method is reported."""
    by = {}
    for arm in ARMS:
        mine = {r["seed"]: r["B"] for r in s13[arm]}
        theirs = {r["seed"]: r["B"] for r in s12_all[arm]}
        diff = paired([mine[s] for s in SEEDS], [theirs[s] for s in SEEDS])
        by[arm] = {
            "B_ten_roads": band(list(mine.values())),
            "B_one_road": band(list(theirs.values())),
            "ten_minus_one": diff,
            "holds": bool(np.median(list(mine.values())) < C3_MAX_B and diff["sign"] <= 0),
        }
    return {"holds": all(by[a]["holds"] for a in C3_ARMS), "by_method": by}


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(counted: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The Brief's rule: among S12's counted networks and the four two-change combinations, the
    largest shortfall (ties: the lowest seed, then the order of the methods, then of PAIRS)."""
    found = [
        (-r["combos"][name]["shortfall"], r["seed"], i, j)
        for i, arm in enumerate(ARMS)
        for r in counted[arm]
        for j, name in enumerate(PAIRS)
    ]
    minus, seed, i, j = min(found)
    row = next(r for r in counted[ARMS[i]] if r["seed"] == seed)
    return {
        **{k: row[k] for k in ("arm", "seed", "run_id", "unit")},
        "combination": PAIRS[j],
        "shortfall": -minus,
    }


def worst_drive(
    drives: dict[str, list[dict[str, Any]]], changes: dict[str, float]
) -> tuple[Condition, int]:
    """The combination's drive that gets least far (ties: the earliest repeat, the lowest car)."""
    same = repeats(changes)
    _, n, car = min(
        (e["progress_frac"], n, i) for n, c in enumerate(same) for i, e in enumerate(drives[c.key])
    )
    return same[n], car


def failure(
    runs_dir: Path, f: dict[str, Any], drives: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """The picked failure driven again with the expert's labels (the expert knows the changed
    car), read 1 s, 0.5 s and 1 step before it ended; the same car under each change alone."""
    changes = COMBOS[f["combination"]]
    c, car = worst_drive(drives, changes)
    network = RunStore.open(runs_dir / f["run_id"]).load_checkpoint(f["unit"])
    world = world_for(c)
    sensed = sensing(network_policy(network), c, keep=True)
    policy = ExpertLabelled(sensed, ScriptedExpert(world))
    rec = run_episode(world, policy)
    n = int(driven_steps(rec)[car])
    view = np.stack(sensed.seen) if isinstance(sensed, NoisySensors) else rec.observation
    labels = np.array(policy.labels)
    episode = s12().kept_episodes(rec)[car]
    reading, fps = script("study_s11").network_reading, s12().FPS

    def moment(t: int) -> dict[str, Any]:
        return {
            "step": t,
            "time_s": round(t / fps, 2),
            "progress_m": round(float(rec.progress[t, car]), 1),
            "rays_m": [round(float(o) * 50.0, 1) for o in rec.observation[t, car][:5]],
            "rays_shown_m": [round(float(o) * 50.0, 1) for o in view[t, car][:5]],
            "speed_mps": round(float(rec.v[t, car]), 2),
            "heading_error_deg": round(float(rec.observation[t, car][6]) * 180.0, 1),
            "action": [round(float(a), 3) for a in rec.action[t, car]],
            "expert_label": [round(float(a), 3) for a in labels[t, car]],
            "network_view": reading(network, view[t, car]),
        }

    alone = {}
    for name, size in changes.items():
        single = with_changes({name: size}, c.repeat)
        e = drives[single.key][car]
        alone[single.key] = {k: e[k] for k in ("status", "progress_frac", "steps")}
    backs = (("one_second_before", fps), ("half_second_before", fps // 2), ("last_step", 1))
    loop = s12().loop()
    return {
        **f,
        "condition": c.key,
        "car_index": car,
        "start_s0_m": round(float(exam_starts(loop.length)[0][car]), 1),
        "start_lateral_m": round(float(exam_starts(loop.length)[1][car]), 2),
        **{k: episode[k] for k in ("status", "steps", "progress_frac")},
        "same_as_the_saved_drive": episode == drives[c.key][car],
        "end_s_m": round(float(episode["end_s_m"]), 1),
        "end": script("study_s7_followup").where_on_track(loop, float(episode["end_s_m"])),
        "top_speed": round(float(np.max(rec.v[: n + 1, car])), 2),
        "braking_share": round(float(np.mean(rec.action[:n, car, 1] < 0.0)), 3),
        "expert_would_brake_share": round(float(np.mean(labels[:n, car, 1] < 0.0)), 3),
        "each_change_alone": alone,
        "moments": {name: moment(max(0, n - back)) for name, back in backs},
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


KEPT_COMBO = ("P", "min_single", "shortfall", "obeys", "product")


def slim(row: dict[str, Any]) -> dict[str, Any]:
    """A network's row as written: the shares finished per size and each combination's singles
    and endings stay out (the summaries hold the endings), so the file stays under 1 MB."""
    out = {k: v for k, v in row.items() if k not in ("finished_by_size", "finished_by_size2")}
    out["combos"] = {n: {k: c[k] for k in KEPT_COMBO} for n, c in row["combos"].items()}
    return out


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Median and IQR over the networks of every number, and the combinations'."""
    names = [
        k for k in rows[0] if k[:2] in ("R_", "Q_") or k[:3] == "R2_" or k in ("T", "B", "shake")
    ]
    out: dict[str, Any] = {"networks": len(rows)}
    for k in names:
        if known := [r[k] for r in rows if r[k] is not None]:
            out[k] = band(known)
    for curve in ("by_size", "by_size2"):
        out[curve] = {
            kind: [band(list(v)) for v in zip(*(r[curve][kind] for r in rows), strict=True)]
            for kind in rows[0][curve]
        }
    out["combos"] = {
        name: {
            "P": band([r["combos"][name]["P"] for r in rows]),
            "min_single": band([r["combos"][name]["min_single"] for r in rows]),
            "shortfall": band([r["combos"][name]["shortfall"] for r in rows]),
            "gap_to_product": band([r["combos"][name]["gap_to_product"] for r in rows]),
            "obey_share": float(np.mean([r["combos"][name]["obeys"] for r in rows])),
            "endings": {
                s: float(np.mean([r["combos"][name]["endings"].get(s, 0.0) for r in rows]))
                for s in sorted({s for r in rows for s in r["combos"][name]["endings"]})
            },
        }
        for name in COMBOS
    }
    return out


def guards(
    runs_dir: Path, jobs: list[dict[str, Any]], data: dict[tuple, dict[str, Any]]
) -> dict[str, Any]:
    """G1-G3 of the Brief; each stops the analysis when it fails."""
    # G1: every unchanged drive is its exam card's, and the card's first row is the loop.
    for job in jobs:
        card = RunStore.open(runs_dir / job["run_id"]).load_exam(job["unit"])
        if card.tracks[0].track != TRAINING_TRACK:
            raise SystemExit(f"{job['run_id']}: its exam card's first row is not {TRAINING_TRACK}")
        s12().check_unchanged(runs_dir, job, data[key(job)]["drives"])
    # G2: this script's driving repeats S12's cached drives.
    for job in guard_jobs():
        mine, theirs = load_drives(runs_dir, job), s12().load_drives(runs_dir, job)
        if mine is None or theirs is None:
            raise SystemExit(f"G2 lacks drives of {job['run_id']}; run --drive")
        same = all(mine[k] == theirs[k] for k in ("drives", "easing_off", "steering_shake"))
        if not same:
            raise SystemExit(f"G2: {job['arm']} {job['run_id']} differs from S12's cache")
    # G3: S12's scores of S12's cache equal S12_results.json.
    stored = json.loads(s12().RESULTS_FILE.read_text(encoding="utf-8"))["per_network"]
    places = s12().counted_places(s12().load_drives(runs_dir, expert_job())["drives"])
    checked = 0
    for arm, rows in stored.items():
        for row in rows:
            job = next(j for j in s12_jobs() if j["run_id"] == row["run_id"] and j["arm"] == arm)
            again = s12().scores(s12().load_drives(runs_dir, job), places)
            if any(again[k] != row[k] for k in again):
                raise SystemExit(
                    f"G3: S12's scores of {arm} {row['run_id']} differ from S12_results"
                )
            checked += 1
    return {
        "G1_unchanged_drives_are_exam_cards": len(jobs),
        "G2_drivers_repeating_S12_cache": len(guard_jobs()),
        "G2_conditions_each": len(first_set()),
        "G3_S12_scores_recomputed": checked,
        "places_that_count": len(places),
    }


def key(job: dict[str, Any]) -> tuple[str, str, int | None]:
    return job["group"], job["arm"], job["seed"]


def expert_job() -> dict[str, Any]:
    return next(j for j in s12_jobs() if j["arm"] == "scripted_expert")


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Read every driver's drives, run the guards, score, judge C1-C3, replay the failure, and
    write ``part1`` of S12b_results.json."""
    jobs = [*s12_jobs(), *s13_jobs(runs_dir)]
    data: dict[tuple, dict[str, Any]] = {}
    for job in jobs:
        mine = load_drives(runs_dir, job)
        if mine is None:
            raise SystemExit(
                f"no drives for {job['group']} {job['arm']} {job['run_id']}; run --drive"
            )
        if job["group"] == "s12":
            theirs = s12().load_drives(runs_dir, job)
            if theirs is None:
                raise SystemExit(f"S12's cache lacks {job['run_id']}; run study_s12.py --drive")
            if mine["drives"]["nothing"] != theirs["drives"]["nothing"] or any(
                mine[k] != theirs[k] for k in ("easing_off", "steering_shake")
            ):
                raise SystemExit(f"{job['run_id']}: the unchanged drive differs from S12's cache")
            mine = {**mine, "drives": {**theirs["drives"], **mine["drives"]}}
        data[key(job)] = mine
    checks = guards(runs_dir, jobs, data)
    places = s12().counted_places(data[key(expert_job())]["drives"])
    rows: dict[str, dict[str, list[dict[str, Any]]]] = {"s12": {}, "s13": {}}
    for job in jobs:
        rows[job["group"]].setdefault(job["arm"], []).append(
            network_row(job, data[key(job)], places)
        )
    counted = {g: {a: s12().counting(rows[g][a]) for a in ARMS} for g in rows}
    n_counted = sum(len(v) for v in counted["s12"].values())
    if n_counted != S12_COUNTED:
        raise SystemExit(f"{n_counted} of S12's networks count, S12 counted {S12_COUNTED}")
    neuron = rows["s12"]["hand_neuron"][0]
    picked = pick_failure(counted["s12"])
    s12_counted_rows = [r for a in ARMS for r in counted["s12"][a]]
    s13_counted_rows = [r for a in ARMS for r in counted["s13"][a]]

    def ten_minus_one(name: str) -> dict[str, Any]:
        return {
            a: paired(
                [next(r[name] for r in rows["s13"][a] if r["seed"] == s) for s in SEEDS],
                [next(r[name] for r in rows["s12"][a] if r["seed"] == s) for s in SEEDS],
            )
            for a in ARMS
        }

    kinds = (*(f"R_{k}" for k in s12().KINDS), "R_all", *(f"R2_{k}" for k in SECOND))
    made = {
        "study": STUDY,
        "part": 1,
        "design": {
            "track": TRAINING_TRACK,
            "drivers": {
                "s12": "S12's 103: S11's normal networks, nine methods, seeds 20-29; baselines",
                "s13": "S13's 90 validation picks, nine methods trained on ten roads, seeds 20-29",
            },
            "seeds": list(SEEDS),
            "second_set": {k: list(v) for k, v in SECOND.items()},
            "combinations": COMBOS,
            "noise_seed": NOISE_SEED,
            "noise_repeats": NOISE_REPEATS,
            "slack": SLACK,
            "conditions": {g: len(conditions_of(g)) for g in ("s12", "s13", "guard")},
            "design_fingerprint_prefix": design_digest()[:8],
            "bootstrap": {"resamples": RESAMPLES, "seed": BOOTSTRAP_SEED},
        },
        "guards": checks,
        "counted": {g: {a: len(counted[g][a]) for a in ARMS} for g in counted},
        "predictions": {
            "C1": judge_c1(s12_counted_rows),
            "C2": judge_c2(counted["s12"], neuron),
            "C3": judge_c3(rows["s13"], rows["s12"]),
        },
        "descriptive": {
            "C1_on_S13_counted": judge_c1(s13_counted_rows),
            "all_four_obey_share": {
                g: float(np.mean([r["combos"]["all_four"]["obeys"] for r in rs]))
                for g, rs in (("s12", s12_counted_rows), ("s13", s13_counted_rows))
            },
            "ten_minus_one_road_paired": {k: ten_minus_one(k) for k in (*kinds, "B")},
        },
        "arms": {g: {a: summary(counted[g][a]) for a in ARMS if counted[g][a]} for g in counted},
        "arms_every_network": {g: {a: summary(rows[g][a]) for a in ARMS} for g in rows},
        "baselines": {
            a: summary(rows["s12"][a])
            for a in ("hand_neuron", "scripted_expert", "expert_not_told", "random_network")
        },
        "failure": failure(
            runs_dir, picked, data[("s12", picked["arm"], picked["seed"])]["drives"]
        ),
        "per_network": {
            g: {a: [slim(r) for r in rs] for a, rs in by.items()} for g, by in rows.items()
        },
    }
    old = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.is_file() else {}
    old["part1"] = made
    RESULTS_FILE.write_text(json.dumps(old, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    f = script("study_s9")._f
    print(f"S12b part 1: written to {RESULTS_FILE.name}")
    print(f"  guards {made['guards']}")
    print(f"  counted {made['counted']}")
    names = (
        "R_noise",
        "R2_noise",
        "R_grip",
        "R2_grip",
        "R_drag",
        "R2_drag",
        "R_brakes",
        "R2_brakes",
        "B",
    )
    for group, by in made["arms_every_network"].items():
        print(f"  {group}, every network")
        for arm, s in by.items():
            print(f"    {arm:14s} " + "  ".join(f"{k} {f(s[k])}" for k in names if k in s))
    p = made["predictions"]
    print(f"  C1: {'HOLDS' if p['C1']['holds'] else 'does not hold'} {p['C1']['by_combination']}")
    c2 = p["C2"]
    print(f"  C2: {'HOLDS' if c2['holds'] else 'does not hold'}")
    for k, o in c2["C2a"]["orders"].items():
        print(f"    rho {k:7s} {o['estimate']:+.3f} [{o['ci'][0]:+.3f}, {o['ci'][1]:+.3f}]")
    print(f"    second set {c2['C2b']['second_set_holds']}")
    print(f"  C3: {'HOLDS' if p['C3']['holds'] else 'does not hold'}")
    for arm, c in p["C3"]["by_method"].items():
        d = c["ten_minus_one"]
        print(
            f"    {arm:14s} B ten {f(c['B_ten_roads'])}  one {f(c['B_one_road'])}  "
            f"diff {d['estimate']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]  holds {c['holds']}"
        )
    print(f"  failure: { {k: v for k, v in made['failure'].items() if k != 'moments'} }")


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
        made = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))["part1"]
    else:
        made = analyse(runs_dir)
    if args.figures or args.only_figures:
        draw_figures(made)


# ── the figures ─────────────────────────────────────────────────────────────────────────────


def draw_figures(made: dict[str, Any]) -> None:
    """S12b_combined.png: every counted network of S12, P with two changes against the worse
    single change, one panel per combination. S12b_sizes.png: each method's median P against
    the size of a change, S12's sizes as dots and the second set as triangles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    look = script("study_s12_figures")
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": look.INK_2, "axes.labelcolor": look.INK})
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rows = [r for a in ARMS for r in made["per_network"]["s12"][a] if r["T"] >= 1.0]

    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.6), sharex=True, sharey=True)
    for ax, name in zip(axes, PAIRS, strict=True):
        ax.plot([0, 1], [0, 1], color=look.INK_2, linewidth=0.8, linestyle="--")
        for arm in ARMS:
            mine = [r for r in rows if r["arm"] == arm]
            ax.scatter(
                [r["combos"][name]["min_single"] for r in mine],
                [r["combos"][name]["P"] for r in mine],
                s=14, color=look.COLOUR[arm], alpha=0.8, linewidths=0,
            )  # fmt: skip
        share = made["predictions"]["C1"]["by_combination"][name]["share"]
        ax.set_title(f"{name.replace('+', ' + ')}\n{share:.0%} at or below the line", fontsize=9)
        ax.set_xlabel("worse single change, P")
        ax.grid(color=look.GRID, linewidth=0.6)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("both changes, P")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=c, label=label)
        for label, (c, _) in look.KINDS_OF_FEEDBACK.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGURES_DIR / "S12b_combined.png", dpi=150)
    plt.close(fig)

    first = {"noise": s12().NOISE_M, **s12().CAR}
    titles = {
        "noise": "sensor error σ (m)",
        "grip": "grip × normal",
        "drag": "drag × normal",
        "brakes": "brakes × normal",
    }
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.6), sharey=True)
    by = made["arms"]["s12"]
    for ax, kind in zip(axes, titles, strict=True):
        for arm in ARMS:
            s = by[arm]
            pts = sorted(
                [
                    (x, b["median"], "o")
                    for x, b in zip(first[kind], s["by_size"][kind], strict=True)
                ]
                + [
                    (x, b["median"], "^")
                    for x, b in zip(SECOND[kind], s["by_size2"][kind], strict=True)
                ]
            )
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=look.COLOUR[arm],
                linewidth=0.8,
                alpha=0.7,
            )
            for x, y, m in pts:
                ax.scatter([x], [y], marker=m, s=14, color=look.COLOUR[arm], linewidths=0)
        ax.set_xlabel(titles[kind])
        ax.grid(color=look.GRID, linewidth=0.6)
    axes[0].set_ylabel("median progress P (S12's counted networks)")
    marks = [
        plt.Line2D([], [], marker="o", linestyle="", color=look.INK_2, label="S12's sizes"),
        plt.Line2D([], [], marker="^", linestyle="", color=look.INK_2, label="second set"),
    ]
    fig.legend(handles=handles + marks, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGURES_DIR / "S12b_sizes.png", dpi=150)
    plt.close(fig)
    print("figures S12b_combined.png, S12b_sizes.png", flush=True)


if __name__ == "__main__":
    main()
