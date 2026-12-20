"""Study S5g (limitation L6.4): why does a clone's driving collapse while its loss falls, and do
weight decay or a falling learning rate stop it? Run from the repository root:

    uv run python scripts/study_s5g.py --swap --workers 11        # the swap test, stored runs
    uv run python scripts/study_s5g.py --train --workers 11       # the 30 runs
    uv run python scripts/study_s5g.py --validate --workers 11    # their validation drives
    uv run python scripts/study_s5g.py --drive --workers 11       # test drives, then analyse
    uv run python scripts/study_s5g.py --control --workers 11     # post hoc: swaps of good pairs
    uv run python scripts/study_s5g.py                            # only analyse
    uv run --with matplotlib python scripts/study_s5g.py --only-figures

Design and predictions: limitation L6.4's Brief and docs/studies/S5g.md, written before any run.

**The cause.** For each of the 20 stored one-road clones (S5a's seeds 0-9, S10's 20-29): ``early``
E is the first epoch that finishes all 10 exam starts on the training loop; ``late`` L the examined
epoch from 200 on that finishes the fewest (ties: the lowest validation loss). Two mixed drivers
take the steering of one and the throttle of the other. A driver *laps* if it finishes more than 5
of the 10 starts; where L does not lap, the mixed pair names the cause (``cause_of``). For every
failed drive of L: its speed 1 s before the end against the highest speed the expert's recorded
drives had within 5 m of that place (``arrivals``).

**The remedies.** S10's runs trained again with one change each: weight decay 0.1 or 1, or a
learning rate that halves every 2,500 steps. V_late is the mean validation score over the examined
epochs 51-300; a gain is a remedy minus its twin of the same seed. Q is the 40 test roads' score
of the network the validation rule picks. "Clear" is S11's ``contrast``.

**Post hoc** (added after the results were seen). The control: does mixing two networks of a run
that both finish every start give a driver that laps (``control_units``)? It showed that a late
throttle fails with the early steering even when its network is healthy, so each output of L, and
of those healthy networks, also drives with the scripted expert doing the other job
(``beside_expert``): an output is broken if that driver does not lap, and the test counts only if
POWER of the healthy networks from V_FROM on pass it. How fast E passes the places from which L's
drives failed (``early_there``). And the remedies at equal
loss: the twin read at the epochs whose validation loss is nearest the remedy's (``equal_loss``).

Numbers go to docs/studies/S5g_results.json, pictures to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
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

from neurodrive.core.nn.network import Network  # noqa: E402
from neurodrive.env.experts import ScriptedExpert  # noqa: E402
from neurodrive.env.policies import MLPPolicy  # noqa: E402
from neurodrive.env.sensors import OBSERVATION_NAMES  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.compare import run_series, select_checkpoint  # noqa: E402
from neurodrive.experiment.exam import exam_track  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.explain.sensitivity import sensitivity  # noqa: E402
from neurodrive.learn.supervised.dagger import ExpertLabelled  # noqa: E402
from neurodrive.learn.supervised.demos import driven_steps  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S5g_results.json"
S11B_RESULTS = ROOT / "docs" / "studies" / "S11b_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
DATASET_DIR = ROOT / "data" / "demos" / "20261104-084617-expert-default"
CACHE = ".s5g_drives"  # under the runs folder
KINDS = ("circuits", "test")  # the longest drives first

STUDY = "S5g"
LOOP = "train_loop_01"
SETS = {"S5a": tuple(range(10)), "S10": tuple(range(20, 30))}  # the stored runs
TAGS = {"S5a": "s5a", "S10": "s10-imitation"}
SEEDS = SETS["S10"]  # the twins of the new runs
ARMS: dict[str, dict[str, float]] = {
    "decay01": {"weight_decay": 0.1},
    "decay1": {"weight_decay": 1.0},
    "falling": {"lr_half_life": 2500.0},
}
LATE_FROM = 200  # L is looked for among the examined epochs from here to 300
V_FROM = 51  # V_late: the mean over the examined epochs from here to 300
LAPS = 5  # a driver laps when it finishes more than this many of the 10 starts
BEFORE = 30  # steps: 1 s before a drive's end
NEAR_M = 5.0  # the expert's frames within this many metres of a place count as "there"
C2_AT_LEAST = 8  # seeds of 10, in each set
BACK = (35, 25, 15, 5, 0)  # the failure: metres of road before L's end
CONTROL_PAIRS = 5  # post hoc: healthy later epochs swapped with E, at most, per run
POWER = 0.9  # post hoc: the share of healthy networks that must pass a test for it to count
MIXES = ("early", "late", "late_steer", "late_throttle")


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once (through S13's own loader)."""
    if name != "study_s13":
        return script("study_s13").script(name)
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s11b() -> ModuleType:
    return script("study_s11b")


def s11() -> ModuleType:
    return script("study_s11")


@cache
def loop() -> Track:
    return script("study_s9").load_track(LOOP)


# ── the swap test ───────────────────────────────────────────────────────────────────────────


class MixedPolicy:
    """Steers as ``steer_from`` would and takes the throttle of ``throttle_from``; both networks
    see the same observation at every step. With one network twice it is that network."""

    def __init__(self, steer_from: Network, throttle_from: Network) -> None:
        self.steer, self.throttle = MLPPolicy(steer_from), MLPPolicy(throttle_from)

    def act(self, observations: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [self.steer.act(observations)[:, 0], self.throttle.act(observations)[:, 1]]
        )


def mixes(early: Network, late: Network) -> dict[str, MixedPolicy]:
    """The four drivers. ``late_steer``: L's steering with E's throttle; ``late_throttle``: the
    other way round."""
    return {
        "early": MixedPolicy(early, early),
        "late": MixedPolicy(late, late),
        "late_steer": MixedPolicy(late, early),
        "late_throttle": MixedPolicy(early, late),
    }


def cause_of(finished: dict[str, int]) -> str:
    """What makes L fail, from the starts each driver finishes. Example: early 10, late 0, L's
    steering with E's throttle 9, L's throttle with E's steering 1 gives ``throttle``."""
    if finished["late"] > LAPS:
        return "no collapse"
    steering_fine, throttle_fine = finished["late_steer"] > LAPS, finished["late_throttle"] > LAPS
    if steering_fine and throttle_fine:
        return "only together"
    if steering_fine:
        return "throttle"
    if throttle_fine:
        return "steering"
    return "both"


def early_unit(training: dict[int, float]) -> int:
    """E: the first examined epoch that finishes every start; ``training`` = {epoch: share}."""
    return next(u for u in sorted(training) if u > 0 and training[u] >= 1.0)


def late_unit(training: dict[int, float], loss: dict[int, float]) -> int:
    """L: of the examined epochs from LATE_FROM on, the one that finishes the fewest starts; of
    equals, the one with the lowest validation loss, then the earliest."""
    late = [u for u in sorted(training) if u >= LATE_FROM]
    return min(late, key=lambda u: (training[u], loss[u], u))


@cache
def expert_frames() -> tuple[np.ndarray, np.ndarray]:
    """Place along the loop (m) and speed (m/s) of each of the dataset's 39,338 frames."""
    with np.load(DATASET_DIR / "dataset.npz") as data:
        at = loop().project(np.column_stack([data["x"], data["y"]]))
        return np.asarray(at.s), np.asarray(data["v"])


def top_speed_near(s: float, places: np.ndarray, speeds: np.ndarray, length: float) -> float:
    """The highest of ``speeds`` whose place is within NEAR_M of ``s`` along a closed road.
    Example: 19, 21 and 24 m/s within 5 m of the place give 24."""
    gap = np.abs(places - s) % length
    here = np.minimum(gap, length - gap) <= NEAR_M
    if not here.any():
        raise ValueError(f"the expert never passed within {NEAR_M} m of {s:.1f} m")
    return float(speeds[here].max())


def arrivals(network: Network) -> list[dict[str, Any]]:
    """Every failed drive of ``network`` from the exam's starts on the loop, 1 s before its end:
    where, how fast, the expert's highest speed there, what it did and what the expert would do."""
    made: list[Any] = []

    def policy_for(world: Any) -> Any:
        made.append(ExpertLabelled(MLPPolicy(network), ScriptedExpert(world)))
        return made[0]

    part, rec = exam_track(loop(), policy_for)
    steps, labels, out = driven_steps(rec), np.array(made[0].labels), []
    for car, e in enumerate(part.episodes):
        if e["status"] == "finished":
            continue
        n = int(steps[car])
        t = max(0, n - BEFORE)
        at = loop().project(np.array([[rec.x[t, car], rec.y[t, car]]]))
        s, v = float(at.s[0]), float(rec.v[t, car])
        top = top_speed_near(s, *expert_frames(), loop().length)
        out.append(
            {
                "start_index": car,
                "status": e["status"],
                "steps": n,
                "end_s_m": round(float(e["end_s_m"]), 1),
                "s_m": round(s, 1),
                "speed_mps": v,
                "expert_top_mps": top,
                "excess_mps": v - top,
                "too_fast": v > top,
                "action": [round(float(a), 3) for a in rec.action[t, car]],
                "expert": [round(float(a), 3) for a in labels[t, car]],
            }
        )
    return out


def stored_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{set: {seed: run folder}} of the 20 stored clones; stops when one is missing or repeated."""
    out: dict[str, dict[int, Path]] = {}
    for name, seeds in SETS.items():
        for seed in seeds:
            found = []
            for path in sorted(runs_dir.glob(f"*-imitation-{TAGS[name]}-s{seed}")):
                meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
                if meta.get("study") == name and meta["status"] == "completed":
                    found.append(path)
            if len(found) != 1:
                raise SystemExit(f"{name} seed {seed}: {len(found)} completed runs, expected one")
            out.setdefault(name, {})[seed] = found[0]
    return out


def history(store: RunStore) -> tuple[dict[int, float], dict[int, float]]:
    """{epoch: share of the 10 training starts finished} and {epoch: validation loss}, over the
    examined epochs (no loss at epoch 0)."""
    series = run_series(store)
    assert series is not None
    loss = {m["unit"]: float(m["val_loss"]) for m in store.read_metrics()}
    training = {c.unit: float(c.exam["training_completion"]) for c in series.checkpoints}
    return training, {u: loss[u] for u in training if u in loss}


def norm(network: Network) -> float:
    """The length of the parameter vector: the root of the sum of squares of weights and biases."""
    parts = (*network.weights, *network.biases)
    return float(np.sqrt(sum(float(np.sum(p**2)) for p in parts)))


def swap_file(runs_dir: Path, run_id: str) -> Path:
    return runs_dir / CACHE / "swap" / f"{run_id}.json"


def swap_row(
    store: RunStore, early: int, late: int, networks: dict[int, Network]
) -> tuple[dict[str, Any], bool]:
    """The four drivers on the training loop: starts finished and average progress; and whether
    the two unmixed ones repeat their stored exam cards."""
    finished, progress, equal = {}, {}, True
    for mix, policy in mixes(networks[early], networks[late]).items():
        part, _ = exam_track(loop(), lambda world, p=policy: p)
        finished[mix] = sum(e["status"] == "finished" for e in part.episodes)
        progress[mix] = s11()._mean_progress(part.episodes)
        if mix in ("early", "late"):
            card = store.load_exam(early if mix == "early" else late)
            equal &= card.tracks[0].track == LOOP and part.episodes == card.tracks[0].episodes
    return {"unit": late, "finished": finished, "progress": progress}, equal


def _swap_job(job: tuple[str, str, int]) -> str:
    """The swap test of one stored run: L, then every other late epoch that does not lap."""
    folder, name, seed = job
    store = RunStore.open(folder)
    training, loss = history(store)
    early, late = early_unit(training), late_unit(training, loss)
    others = [
        u for u in training if u >= LATE_FROM and u != late and round(training[u] * 10) <= LAPS
    ]
    networks = {u: store.load_checkpoint(u) for u in (early, late, *others)}
    rows = {u: swap_row(store, early, u, networks) for u in (late, *others)}
    made = {
        "set": name,
        "seed": seed,
        "run_id": store.path.name,
        "early_unit": early,
        "late_unit": late,
        "val_loss": {"early": loss[early], "late": loss[late]},
        "weights_norm": {"early": norm(networks[early]), "late": norm(networks[late])},
        "late": rows[late][0],
        "others": [rows[u][0] for u in others],
        "failed_drives": arrivals(networks[late]),
        "exam_equal": all(equal for _, equal in rows.values()),
    }
    path = swap_file(store.path.parent, store.path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return store.path.name


def swap(runs_dir: Path, workers: int) -> None:
    jobs = [
        (str(path), name, seed)
        for name, by in stored_runs(runs_dir).items()
        for seed, path in by.items()
    ]
    s11b()._run(jobs, _swap_job, workers, "stored runs to swap")


def load_swaps(runs_dir: Path) -> list[dict[str, Any]]:
    """The 20 saved swap tests; stops unless every unmixed driver repeated its exam card."""
    out = []
    for by in stored_runs(runs_dir).values():
        for path in by.values():
            file = swap_file(runs_dir, path.name)
            if not file.is_file():
                raise SystemExit(f"no swap test for {path.name}; run --swap first")
            out.append(json.loads(file.read_text(encoding="utf-8")))
    if not all(m["exam_equal"] for m in out):
        raise SystemExit("an unmixed driver does not repeat its stored exam card")
    return out


# ── post hoc: the swap of two good networks ─────────────────────────────────────────────────


def control_units(training: dict[int, float], early: int) -> list[int]:
    """Up to CONTROL_PAIRS epochs after ``early`` that also finish every start, evenly spaced from
    the first to the last of them. Example: of 9 such epochs, the 1st, 3rd, 5th, 7th and 9th."""
    healthy = [u for u in sorted(training) if u > early and training[u] >= 1.0]
    if len(healthy) <= CONTROL_PAIRS:
        return healthy
    at = np.linspace(0, len(healthy) - 1, CONTROL_PAIRS).round().astype(int)
    return [healthy[i] for i in at]


class BesideExpert:
    """One output from ``network`` (0 the steering, 1 the throttle), the other from the expert."""

    def __init__(self, network: Network, output: int, expert: Any) -> None:
        self.network, self.output, self.expert = MLPPolicy(network), output, expert

    def act(self, observations: np.ndarray) -> np.ndarray:
        action = np.array(self.expert.act(observations), dtype=float)
        action[:, self.output] = self.network.act(observations)[:, self.output]
        return action


def beside_expert(network: Network) -> dict[str, int]:
    """Starts finished on the loop with the expert doing the other job."""
    out = {}
    for output, name in enumerate(("steering", "throttle")):
        part, _ = exam_track(
            loop(), lambda w, o=output: BesideExpert(network, o, ScriptedExpert(w))
        )
        out[name] = sum(e["status"] == "finished" for e in part.episodes)
    return out


def early_there(network: Network, failed: list[dict[str, Any]]) -> list[float]:
    """For each failed drive of L: the speed of E's drive from the same start, at its frame
    nearest the same place along the loop, minus the expert's highest speed there (m/s)."""
    _, rec = exam_track(loop(), lambda world: MLPPolicy(network))
    steps, length, out = driven_steps(rec), loop().length, []
    for f in failed:
        car = f["start_index"]
        n = int(steps[car])
        at = loop().project(np.column_stack([rec.x[:n, car], rec.y[:n, car]]))
        gap = np.abs(np.asarray(at.s) - f["s_m"]) % length
        nearest = int(np.argmin(np.minimum(gap, length - gap)))
        out.append(float(rec.v[nearest, car]) - f["expert_top_mps"])
    return out


def control_file(runs_dir: Path, run_id: str) -> Path:
    return runs_dir / CACHE / "control" / f"{run_id}.json"


def _control_job(job: tuple[str, str, int]) -> str:
    """The swap test of one stored run's E with its healthy later epochs in L's place."""
    folder, name, seed = job
    store = RunStore.open(folder)
    training, loss = history(store)
    early, late = early_unit(training), late_unit(training, loss)
    units = control_units(training, early)
    networks = {u: store.load_checkpoint(u) for u in (early, *units)}
    rows = [swap_row(store, early, u, networks) for u in units]
    if not all(equal for _, equal in rows):
        raise RuntimeError(f"{store.path.name}: an unmixed driver does not repeat its exam card")
    made = {
        "set": name,
        "seed": seed,
        "early_unit": early,
        "pairs": [row | {"beside_expert": beside_expert(networks[row["unit"]])} for row, _ in rows],
        "late_unit": late,
        "late_finished": round(training[late] * 10),
        "late_beside_expert": beside_expert(store.load_checkpoint(late)),
        "early_excess_mps": early_there(networks[early], arrivals(store.load_checkpoint(late))),
    }
    path = control_file(store.path.parent, store.path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return store.path.name


def control(runs_dir: Path, workers: int) -> None:
    jobs = [
        (str(path), name, seed)
        for name, by in stored_runs(runs_dir).items()
        for seed, path in by.items()
    ]
    s11b()._run(jobs, _control_job, workers, "stored runs, good pairs to swap")


def control_summary(made: list[dict[str, Any]]) -> dict[str, Any]:
    """How often each mix of two good networks laps: over all pairs, and apart for a second
    network from before V_FROM and from there on."""

    def count(pairs: list[dict[str, Any]]) -> dict[str, int]:
        laps = {m: sum(p["finished"][m] > LAPS for p in pairs) for m in MIXES[2:]}
        return {"pairs": len(pairs), **laps}

    pairs = [p for m in made for p in m["pairs"]]
    return {
        "all": count(pairs),
        "before_v_from": count([p for p in pairs if p["unit"] < V_FROM]),
        "from_v_from": count([p for p in pairs if p["unit"] >= V_FROM]),
        "per_run": [
            {
                **{k: m[k] for k in ("set", "seed", "early_unit")},
                "pairs": [[p["unit"], *(p["finished"][x] for x in MIXES[2:])] for p in m["pairs"]],
            }
            for m in made
        ],
    }


def expert_summary(made: list[dict[str, Any]]) -> dict[str, Any]:
    """Which outputs of the healthy networks, and of every L that does not lap, lap beside the
    expert; and whether each of the two tests has the power to count."""
    names = ("steering", "throttle")
    healthy = [p for m in made for p in m["pairs"]]
    later = [p for p in healthy if p["unit"] >= V_FROM]

    def count(drivers: list[dict[str, int]]) -> dict[str, int]:
        return {"networks": len(drivers), **{n: sum(d[n] > LAPS for d in drivers) for n in names}}

    good = count([p["beside_expert"] for p in later])
    return {
        "healthy": count([p["beside_expert"] for p in healthy]),
        "healthy_from_v_from": good,
        "counts": {n: good[n] >= POWER * good["networks"] for n in names},
        "late": count([m["late_beside_expert"] for m in made if m["late_finished"] <= LAPS]),
        "per_run": [
            {k: m[k] for k in ("set", "seed", "late_unit", "late_finished", "late_beside_expert")}
            for m in made
        ],
    }


def load_controls(runs_dir: Path) -> list[dict[str, Any]]:
    files = [
        control_file(runs_dir, p.name) for by in stored_runs(runs_dir).values() for p in by.values()
    ]
    if not all(f.is_file() for f in files):
        raise SystemExit("the swaps of good pairs are missing; run --control first")
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def cause_row(made: dict[str, Any]) -> dict[str, Any]:
    """One seed's reading: the cause at L, the cause at every other late epoch that does not lap,
    and how its failed drives arrived (medians over them)."""
    failed = made["failed_drives"]
    others = [cause_of(r["finished"]) for r in made["others"]]
    statuses = [f["status"] for f in failed]

    def middle(value: Any) -> float:
        return float(np.median([value(f) for f in failed]))

    return {
        **{k: made[k] for k in ("set", "seed", "run_id", "early_unit", "late_unit")},
        **{k: made[k] for k in ("val_loss", "weights_norm")},
        "finished": made["late"]["finished"],
        "progress": made["late"]["progress"],
        "cause": cause_of(made["late"]["finished"]),
        "other_epochs": {c: others.count(c) for c in sorted(set(others))},
        "failed": len(failed),
        "statuses": {s: statuses.count(s) for s in sorted(set(statuses))},
        "too_fast_share": float(np.mean([f["too_fast"] for f in failed])),
        "median_excess_mps": middle(lambda f: f["excess_mps"]),
        "median_speed_mps": middle(lambda f: f["speed_mps"]),
        "median_throttle": middle(lambda f: f["action"][1]),
        "median_expert_throttle": middle(lambda f: f["expert"][1]),
        "median_steer_error": middle(lambda f: abs(f["action"][0] - f["expert"][0])),
        "ends": [[f["start_index"], f["end_s_m"], round(f["excess_mps"], 2)] for f in failed],
    }


# ── the runs ────────────────────────────────────────────────────────────────────────────────


def tag_of(arm: str, seed: int) -> str:
    return f"s5g-{arm}-s{seed}"


def s5g_config(twin: dict[str, Any], arm: str, seed: int) -> dict[str, Any]:
    """The stored twin's config with the remedy and the study's tag, nothing else."""
    data = copy.deepcopy(twin)
    data["tag"] = tag_of(arm, seed)
    data["optimizer"] |= ARMS[arm]
    return data


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S5g run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for meta_path in sorted(runs_dir.glob("*-imitation-s5g-*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], meta_path.parent))
    return out


def _train_job(job: tuple[str, str, dict[str, Any]]) -> str:
    """Train one config, or finish its killed run exactly where it stopped (``nd resume``)."""
    sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(data["tag"], []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config(), runs_dir=runs_dir), store)
    else:
        meta = {"sweep": sweep_id, "study": STUDY}
        store = script("study_s13").train_from(data, runs_dir, meta)
    last = store.read_metrics()[-1]
    return f"{store.path.name}, {last['unit']} epochs, {last['wall_clock_s']:.0f} s training"


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs (and finish killed ones), several processes side by side."""
    found, now = study_runs(runs_dir), f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    twins = {s: RunStore.open(p).read_config() for s, p in stored_runs(runs_dir)["S10"].items()}
    jobs = [
        (f"{now}-s5g-{arm}", str(runs_dir), s5g_config(twins[seed], arm, seed))
        for arm in ARMS
        for seed in SEEDS
        if not any(s == "completed" for s, _ in found.get(tag_of(arm, seed), []))
    ]
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs, {workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): job[2]["tag"] for job in jobs}
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} runs failed; run --train again to finish them")


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run folder}}, the stored twins included; stops when one is missing."""
    runs, missing = study_runs(runs_dir), []
    found: dict[str, dict[int, Path]] = {"twin": stored_runs(runs_dir)["S10"]}
    for arm in ARMS:
        for seed in SEEDS:
            done = [p for s, p in runs.get(tag_of(arm, seed), []) if s == "completed"]
            if len(done) == 1:
                found.setdefault(arm, {})[seed] = done[0]
            else:
                missing.append(f"{tag_of(arm, seed)} ({len(done)} completed)")
    if missing:
        raise SystemExit(f"missing S5g runs: {', '.join(missing)}")
    return found


# ── validation and test drives ──────────────────────────────────────────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    """One checkpoint on the 8 validation roads (defined here: a worker finds it by name)."""
    folder, unit = job
    store = RunStore.open(folder)
    record = val.drive_validation(val.policy_of(store, unit), val.validation_roads(), unit)
    store.save_selection("validation", unit, record)
    return f"{store.path.name} u{unit}"


def validate(runs_dir: Path, workers: int) -> None:
    """Drive every examined checkpoint on the 8 validation roads (skipping what is done)."""
    roads, jobs = val.validation_roads(), []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            store = RunStore.open(path)
            for unit in store.exam_units():
                if not val.is_current(store.load_selection("validation", unit), roads):
                    jobs.append((str(path), unit))
    s11b()._run(jobs, _validate_job, workers, "checkpoints on 8 validation roads")


def drive_file(runs_dir: Path, kind: str, run_id: str, unit: int) -> Path:
    return runs_dir / CACHE / kind / f"{run_id}-u{unit}.json"


def _drive_job(job: tuple[str, str, str, int]) -> str:
    """Drive one network on every road of one kind and save what S11 keeps of each drive."""
    folder, kind, run_id, unit = job
    policy_for = val.policy_of(RunStore.open(Path(folder) / run_id), unit)
    roads, drives = s11b().road_set(kind), {}
    for track in roads.tracks:
        part, _ = exam_track(track, policy_for, s11b().spec_on(kind, track))
        drives[track.name] = [{k: e[k] for k in s11().KEPT} for e in part.episodes]
    path = drive_file(Path(folder), kind, run_id, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"roads": roads.sha256, "drives": drives}, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path.name


def load_drives(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any] | None:
    """S5g's saved drives of one kind, or None when there are none for today's roads."""
    path = drive_file(runs_dir, kind, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == s11b().road_set(kind).sha256 else None


def saved(runs_dir: Path, arm: str, kind: str, run_id: str, unit: int) -> dict[str, Any]:
    """One network's drives: a twin's from S11b's cache (only read), a new run's from S5g's."""
    if arm == "twin":
        return s11b()._saved(runs_dir, kind, run_id, unit)
    found = load_drives(runs_dir, kind, run_id, unit)
    if found is None:
        raise SystemExit(f"no {kind} drives for {run_id} unit {unit}; run --drive first")
    return found


def picks(path: Path) -> dict[str, int]:
    """The epochs the validation rule and the training rule choose."""
    series = run_series(RunStore.open(path))
    assert series is not None
    return {
        "valid": select_checkpoint(series, "validation").unit,
        "train": select_checkpoint(series, "training").unit,
    }


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Drive both picks of every new run on the circuits and the test roads, each once."""
    pairs = [
        (path.name, unit)
        for arm, by in find_runs(runs_dir).items()
        if arm != "twin"
        for path in by.values()
        for unit in picks(path).values()
    ]
    jobs = [
        (str(runs_dir), kind, run_id, unit)
        for kind in KINDS
        for run_id, unit in dict.fromkeys(pairs)
        if again or load_drives(runs_dir, kind, run_id, unit) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "networks to drive (circuits, test roads)")


# ── reading one run ─────────────────────────────────────────────────────────────────────────


def road_table(record: dict[str, Any]) -> np.ndarray:
    """One checkpoint's average progress per validation road, (4, 2): a road and its mirror."""
    return np.array([s11()._mean_progress(t["episodes"]) for t in record["tracks"]]).reshape(-1, 2)


def late_mean(by_epoch: dict[int, Any]) -> Any:
    """The mean over the epochs from V_FROM on. Example: V = 0.5, 0.3, 0.1 there gives 0.30."""
    return np.mean([v for u, v in sorted(by_epoch.items()) if u >= V_FROM], axis=0)


def read_run(
    runs_dir: Path, arm: str, seed: int, path: Path
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """One run's V and training laps by epoch, V_late, its two picks with their Q, the size of its
    weights; and its tables per road: V_late (4, 2), each pick's test roads (20, 2)."""
    store, roads = RunStore.open(path), val.validation_roads()
    training, loss = history(store)
    records = {u: store.load_selection("validation", u) for u in sorted(training)}
    if not all(val.is_current(r, roads) for r in records.values()):
        raise SystemExit(f"{path.name} lacks validation drives; run --validate first")
    v_of = {u: float(r["summary"]["score"]) for u, r in records.items() if r is not None}
    tables = {"late": late_mean({u: road_table(r) for u, r in records.items() if r is not None})}
    last = max(training)
    row: dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "run_id": path.name,
        "units": sorted(training),
        "V_of": list(v_of.values()),
        "T_of": [training[u] for u in sorted(training)],
        "loss_of": [loss.get(u) for u in sorted(training)],
        "V_late": float(late_mean(v_of)),
        "V_best": max(v_of.values()),
        "V_last": v_of[last],
        "T_late": float(late_mean(training)),
        "val_loss_last": loss[last],
        "weights_norm_last": norm(store.load_checkpoint(last)),
    }
    for rule, unit in picks(path).items():
        scores, tables[rule] = script("study_s13").test_scores(
            saved(runs_dir, arm, "test", path.name, unit),
            saved(runs_dir, arm, "circuits", path.name, unit),
        )
        row[rule] = {"unit": unit, "V": v_of[unit], "T": training[unit], **scores}
    return row, tables


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def judge(causes: list[dict[str, Any]], gains: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """C1-C4 of the Brief from the 20 seeds' readings and the remedies' gains."""
    share = float(np.median([c["too_fast_share"] for c in causes]))
    throttle = {
        name: sum(c["cause"] == "throttle" for c in causes if c["set"] == name) for name in SETS
    }
    return {
        "C1": {"holds": share > 0.5, "median_share_too_fast": share},
        "C2": {"holds": min(throttle.values()) >= C2_AT_LEAST, "throttle_seeds": throttle},
        "C3": {"holds": gains["decay01"]["V_late"]["sign"] > 0},
        "C4": {"holds": gains["decay01"]["Q_test"]["all"]["sign"] >= 0},
    }


def seeds_up_down(rows: list[dict[str, Any]], twins: list[dict[str, Any]], value: Any) -> list[int]:
    """How many seeds are above and how many below their twin."""
    pairs = [(value(r), value(t)) for r, t in zip(rows, twins, strict=True)]
    return [sum(a > b for a, b in pairs), sum(a < b for a, b in pairs)]


def gains_of(
    rows: dict[str, list[dict[str, Any]]], tables: dict[str, dict[str, np.ndarray]]
) -> dict[str, dict[str, Any]]:
    """Every remedy minus its twins: V_late, and Q of the validation and the training pick."""
    bands, quality, contrast = s11().BANDS, s11().quality, s11().contrast

    def gain(arm: str, key: str, band: str = "all") -> dict[str, Any]:
        change = quality(tables[arm][key]) - quality(tables["twin"][key])
        return contrast(change, bands[band])

    out = {}
    for arm in ARMS:
        circuits = [[r["valid"]["Q_circuits"] for r in rows[a]] for a in (arm, "twin")]
        out[arm] = {
            "V_late": gain(arm, "late"),
            "V_late_seeds": seeds_up_down(rows[arm], rows["twin"], lambda r: r["V_late"]),
            "Q_test": {band: gain(arm, "valid", band) for band in bands},
            "Q_test_seeds": seeds_up_down(rows[arm], rows["twin"], lambda r: r["valid"]["Q_test"]),
            "Q_test_training_rule": gain(arm, "train"),
            "Q_circuits": script("study_s7").paired(*circuits, s11().BOOTSTRAP_SEED),
        }
    return out


def same_loss(remedy: dict[str, Any], twin: dict[str, Any]) -> dict[str, float]:
    """Post hoc: V_late of a remedy beside its twin read, for each of those epochs, at the twin's
    epoch with the nearest validation loss (ties: the earliest). Example: a remedy at loss 0.05 is
    compared with the twin's epoch whose loss is 0.051, not with the twin's epoch 300 at 0.005."""
    old = [(u, x, v) for u, x, v in zip(twin["units"], twin["loss_of"], twin["V_of"], strict=True)
           if x is not None]  # fmt: skip
    mine, theirs, epochs = [], [], []
    for u, loss, v in zip(remedy["units"], remedy["loss_of"], remedy["V_of"], strict=True):
        if u < V_FROM:
            continue
        epoch, _, v_twin = min(old, key=lambda o: (abs(o[1] - loss), o[0]))
        mine.append(v)
        theirs.append(v_twin)
        epochs.append(epoch)
    return {
        "remedy": float(np.mean(mine)),
        "twin": float(np.mean(theirs)),
        "twin_epoch": float(np.median(epochs)),
    }


def equal_loss(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Post hoc: every remedy minus its twin at equal loss, with a bootstrap interval over seeds."""
    out = {}
    for arm in ARMS:
        seeds = [same_loss(r, t) for r, t in zip(rows[arm], rows["twin"], strict=True)]
        values = [[s[k] for s in seeds] for k in ("remedy", "twin")]
        gain = script("study_s7").paired(*values, s11().BOOTSTRAP_SEED)
        out[arm] = {"gain": gain, "per_seed": seeds}
    return out


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(twins: list[dict[str, Any]]) -> int:
    """The rule written before the runs: the twin seed whose V falls most from its best epoch to
    epoch 300 (ties: the lowest seed)."""
    return min(twins, key=lambda r: (r["V_last"] - r["V_best"], r["seed"]))["seed"]


def moment(d: dict[str, Any], metres: float, network: Network | None) -> dict[str, Any] | None:
    """A drive when it first had ``metres`` of road behind it (None if it ended before): where,
    how fast, the expert's highest speed there, both answers, and (for an unmixed driver) how much
    its throttle reacts to each input."""
    there = d["progress_m"] >= metres
    if not there.any():
        return None
    i = min(int(np.argmax(there)), d["steps"] - 1)
    at = loop().project(np.array([[d["x"][i], d["y"][i]]]))
    top = top_speed_near(float(at.s[0]), *expert_frames(), loop().length)
    out = {
        "step": i,
        "s_m": round(float(at.s[0]), 1),
        "offset_m": round(float(at.e[0]), 2),
        "speed_mps": round(float(d["v"][i]), 2),
        "expert_top_mps": round(top, 2),
        "action": [round(float(a), 2) for a in d["action"][i]],
        "expert": [round(float(a), 2) for a in d["label"][i]],
    }
    if network is not None:
        reacts = sensitivity(network, d["observation"][i])[1]
        out["throttle_sensitivity"] = {
            n: round(float(g), 2) for n, g in zip(OBSERVATION_NAMES, reacts, strict=True)
        }
    return out


def failure(runs_dir: Path, made: dict[str, Any]) -> dict[str, Any]:
    """The picked seed's four drivers from the start where L ends earliest (ties: the lowest), at
    the same places: ``BACK`` metres of road before L's end."""
    store = RunStore.open(runs_dir / made["run_id"])
    networks = {k: store.load_checkpoint(made[f"{k}_unit"]) for k in ("early", "late")}
    worst = min(made["failed_drives"], key=lambda f: (f["steps"], f["start_index"]))
    start = worst["start_index"]
    drives = {
        mix: script("study_s9").labelled_drive(policy, loop(), start)
        for mix, policy in mixes(networks["early"], networks["late"]).items()
    }
    end = float(drives["late"]["progress_m"][-1])
    return {
        **{k: made[k] for k in ("seed", "run_id", "early_unit", "late_unit")},
        "start_index": start,
        "drives": {
            mix: {
                "status": d["episode"]["status"],
                "progress_frac": d["episode"]["progress_frac"],
                "steps": d["steps"],
                "end_s_m": round(float(d["episode"]["end_s_m"]), 1),
            }
            for mix, d in drives.items()
        },
        "places": [
            {
                "metres_before_the_end": back,
                **{mix: moment(d, end - back, networks.get(mix)) for mix, d in drives.items()},
            }
            for back in BACK
        ],
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def check_twins(twins: list[dict[str, Any]]) -> int:
    """The twins' picks, V and Q must be S11b's stored ones."""
    stored = json.loads(S11B_RESULTS.read_text(encoding="utf-8"))["per_run"]
    old = {r["seed"]: r for r in stored if r["arm"] == "imitation"}
    for r in twins:
        for rule in ("valid", "train"):
            if any(r[rule][k] != old[r["seed"]][rule][k] for k in ("unit", "V", "Q_test")):
                raise SystemExit(f"twin seed {r['seed']}: the {rule} pick is not S11b's")
    return 2 * len(twins)


def check_new(runs: dict[str, dict[int, Path]]) -> int:
    """Every new run's config is its twin's plus the remedy and the tag, and both start from the
    same network."""
    s13, count = script("study_s13"), 0
    for arm, remedy in ARMS.items():
        allowed = {"tag"} | {f"optimizer.{k}" for k in remedy}
        for seed, path in runs[arm].items():
            twin, mine = runs["twin"][seed], RunStore.open(path).read_config()
            changed = s13.changed_keys(RunStore.open(twin).read_config(), mine)
            if changed != allowed or any(mine["optimizer"][k] != v for k, v in remedy.items()):
                raise SystemExit(f"{path.name}: the config differs in {sorted(changed)}")
            if not s13.same_start(path, twin):
                raise SystemExit(f"{path.name} does not start from its twin's network")
            count += 1
    return count


def analyse(runs_dir: Path) -> dict[str, Any]:
    """The causes of the 20 stored collapses, the remedies' gains, the verdicts, the failure."""
    swaps, runs = load_swaps(runs_dir), find_runs(runs_dir)
    causes = [cause_row(m) for m in swaps]
    rows, tables = {}, {}
    for arm, by in runs.items():
        read = [read_run(runs_dir, arm, seed, path) for seed, path in by.items()]
        rows[arm] = [r for r, _ in read]
        tables[arm] = {k: np.stack([t[k] for _, t in read]) for k in ("late", "valid", "train")}
    guards = {
        "exam_cards_equal": len(swaps),
        "twin_picks_equal_s11b": check_twins(rows["twin"]),
        "new_runs_ok": check_new(runs),
    }
    gains, band = gains_of(rows, tables), script("study_s7").band
    controls = load_controls(runs_dir)
    single = ("V_late", "V_best", "V_last", "T_late", "val_loss_last", "weights_norm_last")
    picked = ("unit", "V", "Q_test", "Q_test_gentle", "Q_test_tight", "Q_circuits")
    names, seed = [c["cause"] for c in causes], pick_failure(rows["twin"])
    return {
        "study": STUDY,
        "design": {
            "stored_seeds": {name: list(s) for name, s in SETS.items()},
            "seeds": list(SEEDS),
            "arms": ARMS,
            "late_from": LATE_FROM,
            "v_late_from": V_FROM,
            "validation_roads": val.validation_roads().names,
            "test_roads": len(s11b().test_roads().names),
            "circuits": len(s11b().circuits().names),
            "bootstrap": {"resamples": s11().RESAMPLES, "seed": s11().BOOTSTRAP_SEED},
        },
        "guards": guards,
        "predictions": judge(causes, gains),
        "causes": causes,
        "cause_counts": {c: names.count(c) for c in sorted(set(names))},
        "failed_drives": {
            "all": sum(c["failed"] for c in causes),
            "too_fast": sum(f["too_fast"] for m in swaps for f in m["failed_drives"]),
        },
        "gain": gains,
        "arms": {
            arm: {
                **{k: band([r[k] for r in rows[arm]]) for k in single},
                **{
                    rule: {k: band([r[rule][k] for r in rows[arm]]) for k in picked}
                    for rule in ("valid", "train")
                },
            }
            for arm in rows
        },
        "failure": failure(
            runs_dir, next(m for m in swaps if (m["set"], m["seed"]) == ("S10", seed))
        ),
        "post_hoc": {
            "control": control_summary(controls),
            "beside_expert": expert_summary(controls),
            "early_at_the_same_places": {
                "all": sum(len(m["early_excess_mps"]) for m in controls),
                "too_fast": sum(x > 0 for m in controls for x in m["early_excess_mps"]),
                "median_excess_mps": float(
                    np.median([x for m in controls for x in m["early_excess_mps"]])
                ),
                "late_median_excess_mps": float(
                    np.median([f["excess_mps"] for m in swaps for f in m["failed_drives"]])
                ),
                "per_run_share": [
                    float(np.mean([x > 0 for x in m["early_excess_mps"]])) for m in controls
                ],
                "per_run_median": [float(np.median(m["early_excess_mps"])) for m in controls],
            },
            "equal_loss": equal_loss(rows),
        },
        "per_run": [r for arm in rows for r in rows[arm]],
    }


def print_causes(causes: list[dict[str, Any]]) -> None:
    for c in causes:
        print(
            f"  {c['set']:4s} seed {c['seed']:2d}  E{c['early_unit']:<2d} L{c['late_unit']}"
            f"  finished {[c['finished'][m] for m in MIXES]}  {c['cause']:13s}"
            f" others {c['other_epochs']}  too fast {c['too_fast_share']:.2f}"
            f" ({c['median_excess_mps']:+.1f} m/s)  {c['statuses']}"
        )


def print_results(made: dict[str, Any]) -> None:
    print(f"  guards: {made['guards']}")
    print_causes(made["causes"])
    for arm, a in made["arms"].items():
        m = {k: v["median"] for k, v in a.items() if "median" in v}
        q = {k: v["median"] for k, v in a["valid"].items()}
        print(
            f"  {arm:8s} V_late {m['V_late']:.3f}  best {m['V_best']:.3f}  last {m['V_last']:.3f}"
            f"  T_late {m['T_late']:.3f}  loss {m['val_loss_last']:.4f}"
            f"  |w| {m['weights_norm_last']:.1f}  pick {q['unit']:.0f}  Q {q['Q_test']:.3f}"
            f" circuits {q['Q_circuits']:.3f}  Q train rule {a['train']['Q_test']['median']:.3f}"
        )
    for arm, g in made["gain"].items():
        for key, c in (("V_late", g["V_late"]), ("Q_test", g["Q_test"]["all"])):
            print(
                f"  {arm:8s} {key} {c['estimate']:+.3f} {np.round(c['ci_seeds'], 3).tolist()}"
                f" {np.round(c['ci_seeds_and_roads'], 3).tolist()} sign {c['sign']:+d}"
                f"  up/down {g[key + '_seeds']}"
            )
    for name, p in made["predictions"].items():
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {p}")
    for when, c in made["post_hoc"]["control"].items():
        if when != "per_run":
            print(f"  post hoc, two good networks mixed, {when}: {c}")
    beside = made["post_hoc"]["beside_expert"]
    print(f"  post hoc, beside the expert: { {k: v for k, v in beside.items() if k != 'per_run'} }")
    for m in beside["per_run"]:
        print(f"    {m['set']} seed {m['seed']} L{m['late_unit']}: {m['late_beside_expert']}")
    print(f"  post hoc, E at the same places: {made['post_hoc']['early_at_the_same_places']}")
    for arm, e in made["post_hoc"]["equal_loss"].items():
        epochs = [s["twin_epoch"] for s in e["per_seed"]]
        print(f"  post hoc, {arm} at equal loss: {e['gain']}, twin epochs {epochs}")
    f = made["failure"]
    print(f"  failure: seed {f['seed']} start {f['start_index']} {f['drives']}")


# ── the figures ─────────────────────────────────────────────────────────────────────────────

MIX_NAMES = {
    "early": "early network",
    "late": "late network",
    "late_steer": "late steering,\nearly throttle",
    "late_throttle": "early steering,\nlate throttle",
}
ARM_NAMES = {
    "decay01": "weight decay 0.1",
    "decay1": "weight decay 1",
    "falling": "rate halves every 2,500 steps",
}
BLUE, GREY = "#2a78d6", "#9a9a9a"  # the remedy; the runs without one
SEQUENTIAL = ("#f7fbff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95")


def _swap_figure(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    """Starts finished, one column per seed and one row per driver: a number in every cell."""
    from matplotlib.colors import LinearSegmentedColormap

    shades = LinearSegmentedColormap.from_list("starts", SEQUENTIAL)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.5), sharey=True)
    for ax, name in zip(axes, SETS, strict=True):
        rows = [c for c in made["causes"] if c["set"] == name]
        grid = np.array([[c["finished"][m] for c in rows] for m in MIXES])
        ax.pcolormesh(grid, cmap=shades, vmin=0, vmax=10, edgecolor="white", linewidth=2)
        for y, x in np.ndindex(grid.shape):
            colour = "white" if grid[y, x] > 5 else f.INK
            ax.text(x + 0.5, y + 0.5, str(grid[y, x]), ha="center", va="center", color=colour)
        ax.set_xticks(np.arange(len(rows)) + 0.5, [str(c["seed"]) for c in rows])
        ax.set_yticks(np.arange(len(MIXES)) + 0.5, [MIX_NAMES[m] for m in MIXES])
        ax.tick_params(length=0)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_xlabel(f"seed ({name}'s runs)")
    axes[0].invert_yaxis()
    fig.suptitle("Starts finished on the training loop, of 10", fontsize=11, x=0.01, ha="left",
                 color=f.INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "S5g_swap.png", dpi=150)
    plt.close(fig)


def _remedy_figure(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    """V by epoch: each remedy (blue) beside the same seeds without one (grey), medians and the
    middle half of the seeds."""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in made["per_run"]:
        by.setdefault(r["arm"], []).append(r)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), sharey=True, sharex=True)
    for ax, arm in zip(axes, ARMS, strict=True):
        for name, colour, label in (("twin", GREY, "no remedy"), (arm, BLUE, "with it")):
            v = np.array([r["V_of"] for r in by[name]])
            low, middle, high = np.percentile(v, (25, 50, 75), axis=0)
            x = by[name][0]["units"]
            ax.fill_between(x, low, high, color=colour, alpha=0.18, lw=0)
            ax.plot(x, middle, color=colour, linewidth=2.0, label=label)
        ax.axvline(V_FROM, color=f.INK_2, linewidth=0.8, linestyle=":")
        ax.set_title(ARM_NAMES[arm], fontsize=11, loc="left", color=f.INK)
        ax.set_xlabel("epoch")
        ax.set_ylim(0.0, 1.02)
        ax.grid(axis="y", color=f.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper right", fontsize=9)
    axes[0].set_ylabel("V, average progress on the 8 validation roads")
    fig.tight_layout()
    fig.savefig(out / "S5g_remedies.png", dpi=150)
    plt.close(fig)


def draw_figures(made: dict[str, Any], out: Path = FIGURES_DIR) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    f = script("study_s11_figures")
    out.mkdir(parents=True, exist_ok=True)
    _swap_figure(plt, f, made, out)
    _remedy_figure(plt, f, made, out)
    print(f"figures: {', '.join(p.name for p in sorted(out.glob('S5g_*.png')))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--swap", action="store_true", help="make the swap test's drives")
    parser.add_argument("--train", action="store_true", help="make the missing runs")
    parser.add_argument("--validate", action="store_true", help="make the validation drives")
    parser.add_argument("--control", action="store_true", help="post hoc: swap good networks")
    parser.add_argument("--drive", action="store_true", help="make the missing test drives")
    parser.add_argument("--drive-again", action="store_true", help="make every test drive again")
    parser.add_argument("--skip-analysis", action="store_true", help="stop after the steps asked")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument(
        "--only-figures", action="store_true", help="redraw them from the results file"
    )
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.only_figures:
        draw_figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    if args.swap:
        swap(runs_dir, args.workers)
    if args.control:
        control(runs_dir, args.workers)
    if args.train:
        train(runs_dir, args.workers)
    if args.validate:
        validate(runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.skip_analysis:
        return
    made = analyse(runs_dir)
    text = json.dumps(made, indent=1, sort_keys=True)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print(f"S5g: written to {RESULTS_FILE.name}")
    print_results(made)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
