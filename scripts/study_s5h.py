"""Study S5h (limitation L6.5): clones that start moving, and the unexplained +30 degree weakness.

Run from the repository root:

    uv run python scripts/study_s5h.py --drive --workers 11            # make the drives, analyse
    uv run python scripts/study_s5h.py                                 # only analyse
    uv run --with matplotlib python scripts/study_s5h.py --only-figures

Design and predictions: limitation L6.5's Brief and docs/studies/S5h.md, written before any drive.
Nothing is trained. The drivers are stored networks, ten seeds each:

* ``early`` and ``late``: Study S5b's networks of S5a (first lap; lowest validation loss);
* ``ten_roads``: S13's imitation networks, taught on ten roads that bend left and right equally;
* ``rescues``: S5e's imitation networks whose lesson was half rescues (its arm ``both``);
* the scripted expert, which decides which starts are *recoverable*.

**Starts.** S5b's 300: the exam's 10 starts moved by 30 shifts (delta metres sideways, theta
degrees turned, left positive), now also at SPEEDS m/s. They are driven on ``train_loop_01`` at
every speed and on its mirror image at MIRROR_SPEEDS. Each shift's 10 starts are one batch, as in
S5b, so the drives from rest on the loop are S5b's, start for start (checked).

**Measures**, per network, over recoverable starts: the share finished; C(theta), that share among
the starts turned by theta; the gap A = C(-30) - C(+30). With A_loop and A_mirror of one network,
``own`` = (A_loop + A_mirror) / 2 is the part that stays when the road is mirrored (the network's
own preference) and ``road`` = (A_loop - A_mirror) / 2 the part that changes side with the road.

Numbers go to docs/studies/S5h_results.json, pictures to docs/studies/figures/.
"""

import os

# One thread per process: the drivers go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.episode import run_episode  # noqa: E402
from neurodrive.env.experts import ScriptedExpert  # noqa: E402
from neurodrive.env.policies import MLPPolicy  # noqa: E402
from neurodrive.env.sensors import OBSERVATION_NAMES, edge_grid, observe  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.env.world import World, WorldConfig  # noqa: E402
from neurodrive.experiment.exam import EXAM_V1, shifted_starts  # noqa: E402
from neurodrive.experiment.metrics import episode_metrics  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.supervised.demos import DemoDataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S5h_results.json"
DATASETS_DIR = ROOT / "data" / "demos"
LESSONS = ("20261104-084617-expert-default", "20261218-151336-expert-s13")  # one road; ten roads
HEADING = OBSERVATION_NAMES.index("heading_error")
NEVER_LEFT = 0.05  # of a lap: less than this without a crash is a car that hardly moved
S5B_RESULTS = ROOT / "docs" / "studies" / "S5b_results.json"
S5E_RESULTS = ROOT / "docs" / "studies" / "S5e_results.json"
S13_RESULTS = ROOT / "docs" / "studies" / "S13_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CACHE = ".s5h"  # under the runs folder

STUDY = "S5h"
SPEEDS = (0.0, 5.0, 10.0, 15.0, 20.0)  # m/s
MIRROR_SPEEDS = (0.0, 15.0)
LOOP, MIRROR = "train_loop_01", "train_loop_01_mirror"
CONDITIONS = tuple((LOOP, v) for v in SPEEDS) + tuple((MIRROR, v) for v in MIRROR_SPEEDS)
KINDS = ("early", "late", "ten_roads", "rescues")
P1_SPEED, P2_AT_LEAST = 15.0, 8
BOOTSTRAP_SEED = 2026
DT_STEPS_1S = 30


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def shifts() -> list[tuple[float, float]]:
    return script("study_s5b").shifts()


def start_table() -> dict[str, np.ndarray]:
    """The 300 starts: each one's shift (delta metres, theta degrees) and exam start."""
    n = len(EXAM_V1.start_fractions) * len(EXAM_V1.lateral_offsets)
    return {
        "delta": np.repeat([d for d, _ in shifts()], n),
        "theta": np.repeat([t for _, t in shifts()], n),
        "exam_start": np.tile(np.arange(n), len(shifts())),
    }


# ── the drivers ─────────────────────────────────────────────────────────────────────────────


def drivers(runs_dir: Path) -> list[dict[str, Any]]:
    """{kind, seed, path, unit} of the 40 networks, as their own studies chose them; the expert."""
    out = [
        {"kind": d["kind"], "seed": d["seed"], "path": d["path"], "unit": d["unit"]}
        for d in script("study_s5b").find_drivers(runs_dir)
        if d["kind"] in ("early", "late")
    ]
    s13 = json.loads(S13_RESULTS.read_text(encoding="utf-8"))["per_run"]
    s5e = json.loads(S5E_RESULTS.read_text(encoding="utf-8"))["per_run"]
    chosen = [("ten_roads", r["seed"], r["multi"]) for r in s13 if r["arm"] == "imitation"]
    chosen += [("rescues", r["seed"], r["new"]) for r in s5e if r["arm"] == "both"]
    for kind, seed, r in chosen:
        path, unit = runs_dir / r["run_id"], r["valid"]["unit"]
        out.append({"kind": kind, "seed": seed, "path": str(path), "unit": unit})
    for kind in KINDS:
        if sum(d["kind"] == kind for d in out) != 10:
            raise SystemExit(f"expected 10 {kind} networks")
    return [*out, {"kind": "expert", "seed": None, "path": None, "unit": None}]


def name_of(driver: dict[str, Any]) -> str:
    return "expert" if driver["kind"] == "expert" else f"{driver['kind']}-s{driver['seed']}"


def policy_factory(driver: dict[str, Any]) -> Any:
    if driver["kind"] == "expert":
        return ScriptedExpert
    network = RunStore.open(driver["path"]).load_checkpoint(driver["unit"])
    return lambda world: MLPPolicy(network)


# ── driving ─────────────────────────────────────────────────────────────────────────────────


def drive_shift(track: Track, policy_for: Any, delta: float, theta: float, speed: float) -> Any:
    """One shift's 10 starts as one batch, at ``speed`` m/s along the way each car points."""
    world = World(track, WorldConfig.for_track(track, EXAM_V1.target_laps))
    s0, lateral, psi = shifted_starts(track.length, delta, np.radians(theta))
    world.reset(s0=s0, lateral=lateral, heading_offset=psi, speed=speed)
    return run_episode(world, policy_for(world), policy_ref={"kind": "s5h", "track": track.name})


def drive_condition(driver: dict[str, Any], road: str, speed: float) -> dict[str, np.ndarray]:
    """One driver's 300 drives on one road at one starting speed: how each ended, and its first
    steering answer."""
    track, policy_for = Track.from_json(ROOT / "tracks" / f"{road}.json"), policy_factory(driver)
    out: dict[str, list[Any]] = {k: [] for k in ("status", "steps", "progress_frac", "first_steer")}
    for delta, theta in shifts():
        rec = drive_shift(track, policy_for, delta, theta, speed)
        for m in episode_metrics(rec, track.length):
            out["status"].append(m.status)
            out["steps"].append(m.steps)
            out["progress_frac"].append(m.progress_frac)
        out["first_steer"] += [float(a) for a in rec.action[0, :, 0]]
    return {k: np.array(v) for k, v in out.items()}


def cache_file(runs_dir: Path, driver: dict[str, Any], road: str, speed: float) -> Path:
    return runs_dir / CACHE / f"{name_of(driver)}-{road}-{speed:g}.npz"


def _key(driver: dict[str, Any], road: str, speed: float) -> str:
    """What a cached file was driven with; another key means the file is stale."""
    run = Path(driver["path"]).name if driver["path"] else None
    return json.dumps([run, driver["unit"], road, speed, shifts()])


def load(runs_dir: Path, driver: dict[str, Any], road: str, speed: float) -> dict | None:
    path = cache_file(runs_dir, driver, road, speed)
    if not path.is_file():
        return None
    with np.load(path) as data:
        if str(data["key"]) != _key(driver, road, speed):
            return None
        return {k: data[k] for k in data.files if k != "key"}


def _drive_job(job: tuple[dict[str, Any], str, float, str]) -> str:
    driver, road, speed, folder = job
    made = drive_condition(driver, road, speed)
    path = cache_file(Path(folder), driver, road, speed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, key=np.array(_key(driver, road, speed)), **made)
    return path.stem


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all)."""
    jobs = [
        (d, road, speed, str(runs_dir))
        for road, speed in CONDITIONS
        for d in drivers(runs_dir)
        if again or load(runs_dir, d, road, speed) is None
    ]
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} jobs of 300 drives", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_drive_job, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), start=1):
            future.result()
            if i % 20 == 0 or i == len(jobs):
                print(f"{datetime.now():%H:%M:%S} {i} of {len(jobs)}", flush=True)


# ── the measures ────────────────────────────────────────────────────────────────────────────


def share(finished: np.ndarray, counted: np.ndarray) -> float:
    """The share finished among the counted starts. Example: finished yes, no, yes, yes with the
    last one not counted give 2 / 3."""
    if not counted.any():
        raise ValueError("no start to count")
    return float(np.mean(finished[counted]))


def by_heading(finished: np.ndarray, counted: np.ndarray, theta: np.ndarray) -> dict[str, float]:
    """C(theta): the share finished among the counted starts turned by each theta."""
    return {f"{t:+g}": share(finished, counted & (theta == t)) for t in sorted(set(theta.tolist()))}


def gap(c: dict[str, float]) -> float:
    """A = C(-30) - C(+30). Example: 0.71 and 0.11 give +0.60: weaker when turned left."""
    return c["-30"] - c["+30"]


def parts(loop: float, mirror: float) -> dict[str, float]:
    """The gap's two parts: ``own`` stays when the road is mirrored, ``road`` changes side.
    Example: +0.60 on the loop and +0.20 on its mirror image give own 0.40 and road 0.20."""
    return {"own": (loop + mirror) / 2, "road": (loop - mirror) / 2}


def paired(a: list[float], b: list[float]) -> dict[str, Any]:
    d = script("study_s7").paired(a, b, BOOTSTRAP_SEED)
    return {**d, "sign": int(d["ci"][0] > 0) - int(d["ci"][1] < 0)}


def unpaired(a: list[float], b: list[float]) -> dict[str, Any]:
    d = script("study_s7").unpaired(a, b, BOOTSTRAP_SEED)
    return {**d, "sign": int(d["ci"][0] > 0) - int(d["ci"][1] < 0)}


def judge(
    p1: dict[str, Any], mirror_gaps: list[float], p3: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """P1-P3 of the Brief. ``p1``: the early networks' share at 15 m/s minus from rest, on starts
    recoverable at both. ``mirror_gaps``: their A on the mirrored loop, from rest. ``p3``: the
    ten-road networks' A minus the early networks' A, loop, from rest."""
    positive = sum(a > 0 for a in mirror_gaps)
    return {
        "P1": {"holds": p1["sign"] < 0, "difference": p1["estimate"], "ci": p1["ci"]},
        "P2": {"holds": positive >= P2_AT_LEAST, "seeds_with_positive_gap": positive},
        "P3": {"holds": p3["sign"] < 0, "difference": p3["estimate"], "ci": p3["ci"]},
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────

Drives = dict[tuple[str, str, float], dict[str, np.ndarray]]  # (driver name, road, speed)


def load_all(runs_dir: Path, who: list[dict[str, Any]]) -> Drives:
    out: Drives = {}
    for d in who:
        for road, speed in CONDITIONS:
            found = load(runs_dir, d, road, speed)
            if found is None:
                raise SystemExit(f"no drives of {name_of(d)} on {road} at {speed:g}; use --drive")
            out[name_of(d), road, speed] = found
    return out


def check_s5b(runs_dir: Path, drives: Drives) -> int:
    """From rest on the loop, S5b's early, late and expert drives must come back, start for start:
    the same ending and the same number of steps. Returns the drives compared."""
    s5b, compared = script("study_s5b"), 0
    for d in s5b.find_drivers(runs_dir):
        if d["kind"] not in ("early", "late", "expert"):
            continue
        old, new = s5b.load_drives(runs_dir, d), drives[d["id"], LOOP, 0.0]
        same = np.array_equal(old["status"], new["status"])
        if not same or not np.array_equal(old["steps"], new["steps"]):
            raise SystemExit(f"{d['id']}: the drives from rest are not S5b's")
        compared += len(new["status"])
    return compared


def one_network(drives: Drives, name: str, table: dict[str, np.ndarray]) -> dict[str, Any]:
    """Every measure of one network."""

    def finished(who: str, road: str, speed: float) -> np.ndarray:
        return drives[who, road, speed]["status"] == "finished"

    theta, out = table["theta"], {}
    for road, speed in CONDITIONS:
        ok, mine = finished("expert", road, speed), finished(name, road, speed)
        status = drives[name, road, speed]["status"][ok]
        made: dict[str, Any] = {
            "share": share(mine, ok),
            "crashed": float(np.mean(status == "crashed")),
            "C": by_heading(mine, ok, theta),
        }
        made["A"] = gap(made["C"])
        if speed > 0:
            rest = ok & finished("expert", road, 0.0)
            made["both_recoverable"] = {
                "now": share(mine, rest),
                "from_rest": share(finished(name, road, 0.0), rest),
            }
        out[f"{road}@{speed:g}"] = made
    out["gap_parts"] = parts(out[f"{LOOP}@0"]["A"], out[f"{MIRROR}@0"]["A"])
    return out


def first_answers(
    drives: Drives, kind: str, seeds: list[int], table: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """The first steering answer from rest on the loop, by heading (left negative): the median over
    the seeds of each network's mean over its starts, and the expert's mean."""
    out = {}
    for t in sorted(set(table["theta"].tolist())):
        at = table["theta"] == t
        means = [
            float(np.mean(drives[f"{kind}-s{k}", LOOP, 0.0]["first_steer"][at])) for k in seeds
        ]
        out[f"{t:+g}"] = {
            "network": float(np.median(means)),
            "expert": float(np.mean(drives["expert", LOOP, 0.0]["first_steer"][at])),
        }
    return out


def pick_failure(
    drop: dict[int, float], rest: np.ndarray, moving: np.ndarray, table: dict[str, np.ndarray]
) -> dict[str, Any]:
    """The rule written before the drives: the early network that lost the largest share between
    rest and 15 m/s (``drop``, ties: the lowest seed); of the starts it finishes from rest and
    crashes from at 15 m/s (the expert finishing both), the mildest shift, |delta| / 1.5 m +
    |theta| / 15 degrees (ties: the lowest start). ``rest``, ``moving``: (seeds, 300) booleans,
    "finished from rest" and "crashed while moving", of recoverable starts only."""
    seeds = sorted(drop)
    seed = min(seeds, key=lambda k: (-drop[k], k))
    row = seeds.index(seed)
    candidates = np.flatnonzero(rest[row] & moving[row])
    if len(candidates) == 0:
        raise SystemExit(f"seed {seed} crashes from no start it finishes from rest")
    size = np.abs(table["delta"]) / 1.5 + np.abs(table["theta"]) / 15.0
    start = int(min(candidates, key=lambda i: (size[i], i)))
    return {"seed": seed, "drop": drop[seed], "start": start, "candidates": len(candidates)}


def moment(rec: Any, labels: np.ndarray, car: int, i: int) -> dict[str, Any]:
    """One step of one car: what it saw, what it did and what the expert would have done."""
    return {
        "step": i,
        "speed_mps": round(float(rec.v[i, car]), 2),
        "observation": {
            n: round(float(o), 2)
            for n, o in zip(OBSERVATION_NAMES, rec.observation[i, car], strict=True)
        },
        "action": [round(float(a), 2) for a in rec.action[i, car]],
        "expert": [round(float(a), 2) for a in labels[i, car]],
    }


def replay(driver: dict[str, Any], start: int, speed: float, table: dict[str, Any]) -> dict:
    """One drive again, with the expert's answers beside it: its first step, 1 s before its end
    and how it ended."""
    s5b, made = script("study_s5b"), []

    def policy_for(world: World) -> Any:
        made.append(s5b.Labelled(policy_factory(driver)(world), ScriptedExpert(world)))
        return made[0]

    track = Track.from_json(ROOT / "tracks" / f"{LOOP}.json")
    delta, theta, car = (table[k][start] for k in ("delta", "theta", "exam_start"))
    rec = drive_shift(track, policy_for, float(delta), float(theta), speed)
    m, labels = episode_metrics(rec, track.length)[car], np.array(made[0].labels)
    return {
        "status": m.status,
        "steps": m.steps,
        "progress_m": round(float(m.progress_m), 1),
        "end_s_m": round(float(m.end_s_m), 1),
        "first": moment(rec, labels, car, 0),
        "one_second_before": moment(rec, labels, car, max(m.steps - DT_STEPS_1S, 0)),
    }


def failure(
    runs_dir: Path, drives: Drives, per: dict[str, Any], table: dict[str, np.ndarray]
) -> dict[str, Any]:
    seeds = sorted(int(n.split("-s")[1]) for n in per if n.startswith("early-"))
    at = f"{LOOP}@{P1_SPEED:g}"
    pair = {k: per[f"early-s{k}"][at]["both_recoverable"] for k in seeds}
    drop = {k: p["from_rest"] - p["now"] for k, p in pair.items()}

    def status(who: str, speed: float) -> np.ndarray:
        return drives[who, LOOP, speed]["status"]

    ok = (status("expert", 0.0) == "finished") & (status("expert", P1_SPEED) == "finished")
    rest = np.stack([ok & (status(f"early-s{k}", 0.0) == "finished") for k in seeds])
    moving = np.stack([ok & (status(f"early-s{k}", P1_SPEED) == "crashed") for k in seeds])
    f = pick_failure(drop, rest, moving, table)
    who = next(d for d in drivers(runs_dir) if d["kind"] == "early" and d["seed"] == f["seed"])
    start = f["start"]
    return {
        **f,
        "run_id": Path(who["path"]).name,
        "unit": who["unit"],
        "delta_m": float(table["delta"][start]),
        "theta_deg": float(table["theta"][start]),
        "exam_start": int(table["exam_start"][start]),
        "moving": replay(who, start, P1_SPEED, table),
        "from_rest": replay(who, start, 0.0, table),
        "expert_moving": replay({"kind": "expert"}, start, P1_SPEED, table),
    }


def lesson_sides(steer: np.ndarray) -> dict[str, float]:
    """How much of a lesson steers to each side: the share of labels beyond +0.1 (right) and below
    -0.1 (left). Example: labels 0.2, -0.3, -0.2, 0 give right 0.25 and left 0.50."""
    return {"right": float(np.mean(steer > 0.1)), "left": float(np.mean(steer < -0.1))}


def lesson_throttle(heading: np.ndarray, throttle: np.ndarray) -> dict[str, float]:
    """The mean throttle label where the car points slightly off the road (|heading input| from
    0.01 to 0.03, that is 1.8 to 5.4 degrees), to the left and to the right."""
    return {
        "turned_left": float(np.mean(throttle[(heading >= 0.01) & (heading < 0.03)])),
        "turned_right": float(np.mean(throttle[(heading <= -0.01) & (heading > -0.03)])),
    }


def standing_starts(
    drives: Drives, who: list[dict[str, Any]], table: dict[str, np.ndarray]
) -> dict[str, Any]:
    """From rest, by heading, the median over the seeds: the share of the recoverable starts that a
    network never leaves, and its mean first throttle answer over all starts."""
    theta, out = table["theta"], {}
    for road in (LOOP, MIRROR):
        track = Track.from_json(ROOT / "tracks" / f"{road}.json")
        world, seen = World(track, WorldConfig.for_track(track, EXAM_V1.target_laps)), []
        for delta, t in shifts():
            s0, lateral, psi = shifted_starts(track.length, delta, np.radians(t))
            world.reset(s0=s0, lateral=lateral, heading_offset=psi, speed=0.0)
            seen.append(observe(world, edge_grid(track)))
        ok = drives["expert", road, 0.0]["status"] == "finished"
        for kind in KINDS:
            still, throttle = [], []
            for d in (d for d in who if d["kind"] == kind):
                mine = drives[name_of(d), road, 0.0]
                never = ~np.isin(mine["status"], ("finished", "crashed"))
                never &= mine["progress_frac"] < NEVER_LEFT
                still.append(by_heading(never, ok, theta))
                first = policy_factory(d)(world).act(np.concatenate(seen))[:, 1]
                throttle.append({t: float(np.mean(first[theta == float(t)])) for t in still[-1]})
            out[f"{kind}@{road}"] = {
                name: {t: float(np.median([r[t] for r in rows])) for t in rows[0]}
                for name, rows in (("never_left", still), ("first_throttle", throttle))
            }
    return out


def post_hoc(drives: Drives, seeds: dict[str, list[int]]) -> dict[str, Any]:
    """Looked at after the results: how the recoverable starts that a network does not finish end
    (``never_left``: not crashed and under NEVER_LEFT of a lap driven), the median over the seeds,
    and to which side the two lessons steer."""
    endings: dict[str, Any] = {}
    for kind in KINDS:
        endings[kind] = {}
        for road, speed in CONDITIONS:
            ok = drives["expert", road, speed]["status"] == "finished"
            rows = []
            for k in seeds[kind]:
                d = {f: v[ok] for f, v in drives[f"{kind}-s{k}", road, speed].items() if f != "key"}
                crashed, finished = d["status"] == "crashed", d["status"] == "finished"
                still = ~crashed & ~finished & (d["progress_frac"] < NEVER_LEFT)
                rows.append([np.mean(finished), np.mean(crashed), np.mean(still)])
            mid = np.median(rows, axis=0).tolist()
            endings[kind][f"{road}@{speed:g}"] = dict(
                zip(("finished", "crashed", "never_left"), mid, strict=True)
            )
    lessons = {}
    for name in LESSONS:
        d = DemoDataset.load(DATASETS_DIR / name)
        lessons[name] = lesson_sides(d.label[:, 0]) | {
            "throttle": lesson_throttle(d.observation[:, HEADING], d.label[:, 1]),
            "largest_heading_input": float(np.abs(d.observation[:, HEADING]).max()),
        }
    return {"endings": endings, "lessons": lessons}


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Every measure, the verdicts and the failure; writes the results file."""
    who, table = drivers(runs_dir), start_table()
    drives, band = load_all(runs_dir, who), script("study_s7").band
    compared = check_s5b(runs_dir, drives)
    per = {name_of(d): one_network(drives, name_of(d), table) for d in who if d["seed"] is not None}
    seeds = {k: sorted(d["seed"] for d in who if d["kind"] == k) for k in KINDS}

    def column(kind: str, at: str, key: str) -> list[float]:
        return [per[f"{kind}-s{k}"][at][key] for k in seeds[kind]]

    def versus_rest(kind: str, road: str, speed: float) -> dict[str, Any]:
        rows = [per[f"{kind}-s{k}"][f"{road}@{speed:g}"]["both_recoverable"] for k in seeds[kind]]
        return paired([r["now"] for r in rows], [r["from_rest"] for r in rows])

    kinds: dict[str, Any] = {}
    for kind in KINDS:
        conditions = {}
        for road, speed in CONDITIONS:
            at = f"{road}@{speed:g}"
            cs = column(kind, at, "C")
            conditions[at] = {
                **{k: band(column(kind, at, k)) for k in ("share", "crashed", "A")},
                "C": {t: float(np.median([c[t] for c in cs])) for t in cs[0]},
                "seeds_with_positive_gap": sum(a > 0 for a in column(kind, at, "A")),
            }
            if speed > 0:
                conditions[at]["minus_rest"] = versus_rest(kind, road, speed)
        kinds[kind] = {
            "conditions": conditions,
            "gap_parts": {p: band(column(kind, "gap_parts", p)) for p in ("own", "road")},
            "first_answers": first_answers(drives, kind, seeds[kind], table),
        }
    rest = f"{LOOP}@0"
    p1 = kinds["early"]["conditions"][f"{LOOP}@{P1_SPEED:g}"]["minus_rest"]
    against = {
        k: unpaired(column(k, rest, "A"), column("early", rest, "A"))
        for k in ("ten_roads", "rescues")
    }
    stored = json.loads(S5B_RESULTS.read_text(encoding="utf-8"))
    result = {
        "study": STUDY,
        "design": {
            "speeds_mps": list(SPEEDS),
            "mirror_speeds_mps": list(MIRROR_SPEEDS),
            "shifts": shifts(),
            "starts_per_condition": len(table["theta"]),
            "seeds": seeds,
            "track_of_s5b": stored.get("design", {}).get("track", LOOP),
        },
        "guards": {"drives_equal_s5b": compared},
        "recoverable": {
            f"{road}@{speed:g}": int(np.sum(drives["expert", road, speed]["status"] == "finished"))
            for road, speed in CONDITIONS
        },
        "predictions": judge(p1, column("early", f"{MIRROR}@0", "A"), against["ten_roads"]),
        "gap_minus_early": against,
        "kinds": kinds,
        "failure": failure(runs_dir, drives, per, table),
        "post_hoc": post_hoc(drives, seeds)
        | {"standing_starts": standing_starts(drives, who, table)},
        "per_network": per,
    }
    text = json.dumps(result, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print_results(result)
    return result


def print_results(made: dict[str, Any]) -> None:
    print(f"{STUDY}: written to {RESULTS_FILE.name}; guards {made['guards']}")
    print(f"  recoverable of 300: {made['recoverable']}")
    for name, p in made["predictions"].items():
        shown = {k: v for k, v in p.items() if k != "holds"}
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {shown}")
    for kind, k in made["kinds"].items():
        for at, c in k["conditions"].items():
            extra = c.get("minus_rest")
            print(
                f"  {kind:9s} {at:23s} share {c['share']['median']:.3f}"
                f"  crashed {c['crashed']['median']:.3f}  A {c['A']['median']:+.3f}"
                f" ({c['seeds_with_positive_gap']}/10)"
                f"  C {' '.join(f'{v:.2f}' for v in c['C'].values())}"
                + (f"  - rest {extra['estimate']:+.3f} {np.round(extra['ci'], 3).tolist()}" if extra
                   else "")
            )  # fmt: skip
        print(f"            parts {k['gap_parts']}\n            first {k['first_answers']}")
    print(f"  gap minus early: {made['gap_minus_early']}")
    print(f"  failure: {made['failure']}")
    for kind, by in made["post_hoc"]["endings"].items():
        for at, e in by.items():
            print(f"  endings {kind:9s} {at:23s} " + " ".join(f"{k} {v:.3f}" for k, v in e.items()))
    print(f"  lessons: {made['post_hoc']['lessons']}")
    for at, e in made["post_hoc"]["standing_starts"].items():
        print(f"  standing {at}: {e}")


# ── the figures ─────────────────────────────────────────────────────────────────────────────

NAMES = {
    "early": "early clones (one road)",
    "late": "late clones (one road)",
    "ten_roads": "clones of ten roads",
    "rescues": "clones taught with rescues",
}
COLOURS = {"early": "#2a78d6", "late": "#9a9a9a", "ten_roads": "#d97b29", "rescues": "#2f9e6e"}


def draw_figures(made: dict[str, Any], out: Path = FIGURES_DIR) -> None:
    """Left: the share finished against the starting speed. Right: the share finished by heading,
    from rest, on the loop and on its mirror image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for kind in KINDS:
        c = made["kinds"][kind]["conditions"]
        b = [c[f"{LOOP}@{v:g}"]["share"] for v in SPEEDS]
        ax.fill_between(SPEEDS, [x["q1"] for x in b], [x["q3"] for x in b], color=COLOURS[kind],
                        alpha=0.14, lw=0)  # fmt: skip
        ax.plot(SPEEDS, [x["median"] for x in b], color=COLOURS[kind], lw=2.2, marker="o",
                label=NAMES[kind])  # fmt: skip
    ax.set_xlabel("speed at the start (m/s)")
    ax.set_ylabel("share of recoverable starts finished")
    ax.set_xticks(SPEEDS)
    ax.set_ylim(0, 1.03)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_title("Lines: median of ten seeds; bands: the middle half", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "S5h_speed.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    roads = ((LOOP, "The loop (mostly left bends)"), (MIRROR, "Its mirror image (right bends)"))
    for ax, (road, title) in zip(axes, roads, strict=True):
        for kind in KINDS:
            c = made["kinds"][kind]["conditions"][f"{road}@0"]["C"]
            ax.plot([float(t) for t in c], list(c.values()), color=COLOURS[kind], lw=2.2,
                    marker="o", label=NAMES[kind])  # fmt: skip
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("turned at the start (degrees, left positive)")
        ax.set_xticks([-30, -15, 0, 15, 30])
        ax.set_ylim(0, 1.03)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    axes[0].set_ylabel("share of recoverable starts finished")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "S5h_heading.png", dpi=150)
    plt.close(fig)
    print("figures: S5h_speed.png, S5h_heading.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drive", action="store_true", help="make the missing drives")
    parser.add_argument("--drive-again", action="store_true", help="make every drive again")
    parser.add_argument("--only-drive", action="store_true", help="skip the analysis")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the results file")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.only_figures:
        draw_figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.only_drive:
        return
    made = analyse(runs_dir)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
