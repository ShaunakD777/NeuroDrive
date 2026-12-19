"""Study S5d: what changes when the teacher takes a racing line, and when it drives at the limit?

Run from the repository root:

    uv run python scripts/study_s5d.py --train --workers 11       # 2 datasets and the 40 runs
    uv run python scripts/study_s5d.py --validate --workers 11    # their validation drives
    uv run python scripts/study_s5d.py --drive --workers 11       # test drives, then analyse
    uv run python scripts/study_s5d.py                            # only analyse
    uv run --with matplotlib python scripts/study_s5d.py --only-figures

Design and predictions: limitation L5.3's Brief and docs/studies/S5d.md, written before any run.

**Teachers** (ADR-112). ``racing``: the racing expert, the first expert's grip, brakes and pedal
along the straightest path inside the road. ``full``: the full-power racing expert, all of the
grip and all of the brakes. The *twins'* teacher is the first expert, on the centreline.

**Arms.** Imitation and DAgger of Study S11, seeds 20-29, each trained again with each of the two
teachers (40 runs). A run's config is its twin's own ``config.yaml`` with only the dataset changed
(the racing expert driving from the 20 starts of the twin's dataset) and, for DAgger, the expert
that labels. Twins start from the same network (checked).

**The pick and the tests** are S2e's: the validation rule (ADR-109) for every run, then the 40
test roads, the 23 circuits and S11's 40 roads. The gain of seed k is Delta_k = Q(new run k) -
Q(twin k). The new measures: the training lap, the time on test drives that both twins finish, and
how far inside the bends of ``train_loop_01`` a network drives (Study S6's e_in).

Numbers go to docs/studies/S5d_results.json, pictures to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.experts import EXPERTS, ExpertParams, make_expert  # noqa: E402
from neurodrive.env.generate import tightest_radius  # noqa: E402
from neurodrive.env.policies import network_policy  # noqa: E402
from neurodrive.env.sensors import RAY_RANGE  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.exam import EXAM_V1, exam_track  # noqa: E402
from neurodrive.experiment.racing_line import signed_curvature  # noqa: E402
from neurodrive.experiment.runner import (  # noqa: E402
    learner_from_config,
    resume,
    save_dagger_dataset,
)
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.supervised.dagger import ExpertLabelled  # noqa: E402
from neurodrive.learn.supervised.demos import META_FILE, driven_steps  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S5d_results.json"
S11B_RESULTS = ROOT / "docs" / "studies" / "S11b_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
DATASETS_DIR = ROOT / "data" / "demos"
CACHE = ".s5d_drives"  # under the runs folder
KINDS = ("test", "circuits", "s11_roads")

STUDY = "S5d"
METHODS = ("imitation", "dagger")
TEACHERS = ("racing", "full")
ARMS = tuple((t, m) for t in TEACHERS for m in METHODS)
KIND_OF = {"racing": "racing_expert", "full": "racing_expert_full"}
LABELLER = {"racing": "racing", "full": "racing_full"}  # the config key dagger.expert
SOURCE = "20261104-084617-expert-default"  # the twins' dataset, whose starts are driven again
LOOP = "train_loop_01"
FPS = 30
LAP_LIMIT_S, CUT_M, CUT_SEEDS = 62.3, 0.5, 8  # E1's two laps, E4's cut and its seeds
# What an S5d config may change from its twin's (dotted keys). Anything else is refused.
ALLOWED = frozenset({"tag", "data.dataset", "data.sha256", "dagger.expert"})


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once (S2e's reader, and through it
    S13's, S11b's, S11's, S9's and S7's helpers)."""
    if name in ("study_s13", "study_s11b", "study_s11"):  # the copies S2e itself uses
        return script("study_s2e").script(name)
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s13() -> ModuleType:
    return script("study_s13")


def s11b() -> ModuleType:
    return script("study_s11b")


def s11() -> ModuleType:
    return script("study_s11")


def seeds() -> tuple[int, ...]:
    return tuple(s11().SEEDS)


# ── the configs ─────────────────────────────────────────────────────────────────────────────


def tag_of(teacher: str, method: str, seed: int) -> str:
    return f"s5d-{teacher}-{method}-s{seed}"


def s5d_config(
    twin: dict[str, Any], teacher: str, method: str, seed: int, dataset: str
) -> dict[str, Any]:
    """The twin's resolved config with the other teacher's dataset and, for DAgger, the other
    teacher's labels; nothing else."""
    data = copy.deepcopy(twin)
    if data.get("seed") != seed or data.get("method") != method:
        got = f"{data.get('method')} seed {data.get('seed')}"
        raise ValueError(f"the twin of {method} seed {seed} is {got}")
    data["tag"] = tag_of(teacher, method, seed)
    data["data"]["dataset"] = dataset
    data["data"]["sha256"] = None
    if method == "dagger":
        data["dagger"]["expert"] = LABELLER[teacher]
    return data


def check_config(twin: dict[str, Any], mine: dict[str, Any], teacher: str) -> None:
    """Refuse a config that changes anything but the teacher, or whose two uses of the teacher
    (demonstrations and labels) disagree."""
    extra = s13().changed_keys(twin, mine) - ALLOWED
    if extra:
        raise ValueError(f"the S5d config changes more than the teacher: {sorted(extra)}")
    if f"-{KIND_OF[teacher]}-" not in mine["data"]["dataset"]:
        raise ValueError(f"the S5d config must learn from a {KIND_OF[teacher]} dataset")
    if mine["method"] == "dagger" and mine["dagger"].get("expert") != LABELLER[teacher]:
        raise ValueError(f"DAgger's labels must come from the {teacher} teacher")


# ── the datasets ────────────────────────────────────────────────────────────────────────────


def find_dataset(teacher: str, folder: Path = DATASETS_DIR) -> str | None:
    """The id of ``teacher``'s dataset (tag s5d), or None."""
    found = sorted(p.name for p in folder.glob(f"*-{KIND_OF[teacher]}-s5d") if p.is_dir())
    if len(found) > 1:
        raise SystemExit(f"several {KIND_OF[teacher]}-s5d datasets: {found}; keep one")
    return found[0] if found else None


def check_dataset(meta: dict[str, Any], source: dict[str, Any], teacher: str) -> None:
    """The dataset must be ``teacher`` driving whole drives from exactly the source's starts."""
    keys = ("start_s0_m", "start_lateral_m", "start_heading_offset_rad", "start_speed_mps")
    mine, theirs = ([[e[k] for k in keys] for e in m["episodes"]] for m in (meta, source))
    if meta["teacher"]["kind"] != KIND_OF[teacher] or meta["track"] != LOOP or mine != theirs:
        raise SystemExit(f"the s5d dataset is not the {teacher} expert from {SOURCE}'s starts")
    if any(e["status"] != "finished" for e in meta["episodes"]):
        raise SystemExit(f"a drive of the {teacher} expert's s5d dataset did not finish")


def read_meta(dataset: str, folder: Path = DATASETS_DIR) -> dict[str, Any]:
    return json.loads((folder / dataset / META_FILE).read_text(encoding="utf-8"))


def ensure_dataset(teacher: str, folder: Path = DATASETS_DIR) -> str:
    """Record the dataset if it is missing (``nd demo-record``), then check it."""
    if find_dataset(teacher, folder) is None:
        command = [sys.executable, "-m", "neurodrive", "demo-record", "--teacher"]
        command += [KIND_OF[teacher], "--starts-from", SOURCE, "--tag", "s5d"]
        subprocess.run([*command, "--out-dir", str(folder)], check=True, cwd=ROOT)
    found = find_dataset(teacher, folder)
    assert found is not None
    check_dataset(read_meta(found, folder), read_meta(SOURCE, folder), teacher)
    return found


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S5d run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for meta_path in sorted(runs_dir.glob("*/meta.json")):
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
        learner = learner_from_config(store.read_config(), runs_dir=runs_dir)
        resume(learner, store)
        if data["method"] == "dagger":
            save_dagger_dataset(store, learner)
    else:
        store = s13().train_from(data, runs_dir, {"sweep": sweep_id, "study": STUDY})
    last = store.read_metrics()[-1]
    return f"{store.path.name}, {last['unit']} units, {last['wall_clock_s'] / 60:.1f} min training"


def train(runs_dir: Path, workers: int) -> None:
    """Record the datasets if missing, then make the missing runs (and finish killed ones),
    several processes side by side, imitation (which takes far more exams) first."""
    datasets = {t: ensure_dataset(t) for t in TEACHERS}
    twins, found = s11().find_runs(runs_dir), study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = []
    for method in METHODS:
        for teacher in TEACHERS:
            for seed in seeds():
                tag = tag_of(teacher, method, seed)
                if any(s == "completed" for s, _ in found.get(tag, [])):
                    continue
                twin = RunStore.open(twins[method][seed]).read_config()
                data = s5d_config(twin, teacher, method, seed, datasets[teacher])
                check_config(twin, data, teacher)
                jobs.append((f"{when}-s5d-{teacher}-{method}", str(runs_dir), data))
    print(f"{datetime.now():%H:%M:%S} {datasets}; {len(jobs)} runs, {workers} workers", flush=True)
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


def find_runs(runs_dir: Path) -> dict[tuple[str, str], dict[int, Path]]:
    """{(teacher, method): {seed: run folder}} of the 40 runs; stops when one is missing."""
    found: dict[tuple[str, str], dict[int, Path]] = {}
    runs, missing = study_runs(runs_dir), []
    for arm in ARMS:
        found[arm] = {}
        for seed in seeds():
            done = [p for s, p in runs.get(tag_of(*arm, seed), []) if s == "completed"]
            if len(done) == 1:
                found[arm][seed] = done[0]
            else:
                missing.append(f"{tag_of(*arm, seed)} ({len(done)} completed)")
    if missing:
        raise SystemExit(f"missing S5d runs: {', '.join(missing)}")
    return found


# ── validation and test drives ──────────────────────────────────────────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    """One checkpoint on the 8 validation roads (defined here: a worker finds it by name)."""
    folder, unit = job
    store = RunStore.open(folder)
    roads = val.validation_roads()
    if not val.is_current(store.load_selection("validation", unit), roads):
        record = val.drive_validation(val.policy_of(store, unit), roads, unit)
        store.save_selection("validation", unit, record)
    return f"{store.path.name} u{unit}"


def validate(runs_dir: Path, workers: int) -> None:
    """Drive every checkpoint of every S5d run on the 8 validation roads (skipping what is
    done). The twins' drives are S11b's."""
    roads = val.validation_roads()
    jobs = []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            store = RunStore.open(path)
            for p in s11b().points_of(store):
                if not val.is_current(store.load_selection("validation", p["unit"]), roads):
                    jobs.append((str(path), p["unit"]))
    s11b()._run(jobs, _validate_job, workers, "checkpoints on 8 validation roads")


def drive_file(runs_dir: Path, kind: str, driver: str, unit: int) -> Path:
    return runs_dir / CACHE / kind / f"{driver}-u{unit}.json"


def _drive_job(job: tuple[str, str, str, int]) -> str:
    """Drive one network (a run id and unit) or one expert (its name, unit 0) on every road of
    one kind and save what S11 keeps of each drive."""
    folder, kind, driver, unit = job
    if driver in EXPERTS:
        params = EXPERTS[driver]

        def policy_for(world: Any) -> Any:
            return make_expert(world, params)
    else:
        policy_for = val.policy_of(RunStore.open(Path(folder) / driver), unit)
    roads = s11b().road_set(kind)
    drives = {}
    for track in roads.tracks:
        part, _ = exam_track(track, policy_for, s11b().spec_on(kind, track))
        drives[track.name] = [{k: e[k] for k in s11().KEPT} for e in part.episodes]
    path = drive_file(Path(folder), kind, driver, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"roads": roads.sha256, "drives": drives}, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path.name


def load_drives(runs_dir: Path, kind: str, driver: str, unit: int) -> dict[str, Any] | None:
    """S5d's saved drives of one kind, or None when there are none for today's roads."""
    path = drive_file(runs_dir, kind, driver, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == s11b().road_set(kind).sha256 else None


def saved(runs_dir: Path, kind: str, driver: str, unit: int) -> dict[str, Any]:
    found = load_drives(runs_dir, kind, driver, unit)
    if found is None:
        raise SystemExit(f"no {kind} drives for {driver} unit {unit}; run --drive first")
    return found


def wanted(runs_dir: Path) -> dict[str, list[tuple[str, int]]]:
    """Both picks of every S5d run on the test roads and the circuits, the validation pick on
    S11's roads; the three experts on the test roads and the circuits."""
    out: dict[str, list[tuple[str, int]]] = {kind: [] for kind in KINDS}
    for (_, method), by in find_runs(runs_dir).items():
        for seed, path in by.items():
            r = s11b().read_run(method, seed, path)
            picks = [(path.name, r["valid"]["unit"]), (path.name, r["train"]["unit"])]
            out["test"] += picks
            out["circuits"] += picks
            out["s11_roads"].append(picks[0])
    for kind in ("test", "circuits"):
        out[kind] += [(name, 0) for name in EXPERTS]
    return {kind: list(dict.fromkeys(pairs)) for kind, pairs in out.items()}


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all of them), the circuits first."""
    jobs = [
        (str(runs_dir), kind, driver, unit)
        for kind, pairs in sorted(wanted(runs_dir).items(), key=lambda kv: kv[0] != "circuits")
        for driver, unit in pairs
        if again or load_drives(runs_dir, kind, driver, unit) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "drivers on test roads, circuits and S11's roads")


# ── the line and the clock ──────────────────────────────────────────────────────────────────


@cache
def loop() -> Track:
    return script("study_s9").load_track(LOOP)


def on_the_loop(policy_for: Any) -> dict[str, Any]:
    """A driver's exam drives on the training loop: the medians over its finished drives of the
    inside offset at the apexes (e_in), the outside offsets 20 m before and after (e_wide,
    e_exit), the mean distance from the centreline and the time for two laps. None where nothing
    finished."""
    part, rec = exam_track(loop(), policy_for, EXAM_V1)
    s9 = script("study_s9")
    line = s9.line_numbers([s9.line_of(loop(), part.episodes, rec)])
    times = [e["steps"] / FPS for e in part.episodes if e["status"] == "finished"]
    return {
        **{k: line[k] for k in ("e_in", "e_wide", "e_exit", "off_centre")},
        "finished": len(times),
        "two_laps_s": float(np.median(times)) if times else None,
    }


def time_ratio(mine: dict[str, Any], theirs: dict[str, Any]) -> dict[str, Any]:
    """Over the starts both drivers finish: the median of my time / their time, and how many.
    Example: 60 s and 66 s against 66 s and 66 s give 0.909 and 1.0, so 0.955 over 2 starts.
    Below 1: I am faster."""
    ratios = [
        a["steps"] / b["steps"]
        for road in mine
        for a, b in zip(mine[road], theirs[road], strict=True)
        if a["status"] == b["status"] == "finished"
    ]
    return {"median": float(np.median(ratios)) if ratios else None, "n": len(ratios)}


def finish_share(drives: dict[str, Any]) -> float:
    """The share of all starts finished."""
    return float(np.mean([e["status"] == "finished" for eps in drives.values() for e in eps]))


# ── one pair of twins ───────────────────────────────────────────────────────────────────────


def copy_errors(store: RunStore, unit: int) -> dict[str, float] | None:
    """The loss on the teacher's held-back drives at ``unit``, with its steer and throttle parts;
    None for the untrained network."""
    line = next((m for m in store.read_metrics() if m["unit"] == unit), None)
    if line is None or unit == 0:
        return None
    return {k: float(line[k]) for k in ("val_loss", "val_loss_steer", "val_loss_throttle")}


def read_side(method: str, seed: int, path: Path) -> dict[str, Any]:
    """One run (new or twin) as S2e reads it, plus its pick's drives on the training loop and
    its copying error there."""
    r = script("study_s2e").read_side(method, seed, path)
    store, unit = RunStore.open(path), r["valid"]["unit"]
    network = store.load_checkpoint(unit)
    r["loop"] = on_the_loop(lambda world: network_policy(network))
    r["copy_error"] = copy_errors(store, unit)
    return r


TABLE_KEYS = ("new", "new_train", "twin", "new_s11", "twin_s11")


def score_pair(
    runs_dir: Path, arm: tuple[str, str], seed: int, new: dict[str, Any], twin: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The row of one pair of twins and its five per-road tables (``TABLE_KEYS``)."""
    new, twin = copy.deepcopy(new), copy.deepcopy(twin)
    nid, tid = new["run_id"], twin["run_id"]
    nu, ru, tu = new["valid"]["unit"], new["train"]["unit"], twin["valid"]["unit"]
    test_new = saved(runs_dir, "test", nid, nu)
    test_twin = s11b()._saved(runs_dir, "test", tid, tu)
    n_scores, n_t = s13().test_scores(test_new, saved(runs_dir, "circuits", nid, nu))
    r_scores, r_t = s13().test_scores(
        saved(runs_dir, "test", nid, ru), saved(runs_dir, "circuits", nid, ru)
    )
    t_scores, t_t = s13().test_scores(test_twin, s11b()._saved(runs_dir, "circuits", tid, tu))
    n11 = s11b().table_of(saved(runs_dir, "s11_roads", nid, nu), s11b().s11_roads())
    t11 = s11b().table_of(s11b()._saved(runs_dir, "s11_roads", tid, tu), s11b().s11_roads())
    new |= n_scores | {"Q_s11": s11b().q_all(n11), "finish_test": finish_share(test_new)}
    new["train"] |= r_scores
    twin |= t_scores | {"Q_s11": s11b().q_all(t11), "finish_test": finish_share(test_twin)}
    row = {
        "teacher": arm[0],
        "method": arm[1],
        "seed": seed,
        "new": new,
        "twin": twin,
        "lost": twin["Q_test"] - new["Q_test"],
        "time_ratio": time_ratio(test_new, test_twin),
    }
    return row, dict(zip(TABLE_KEYS, (n_t, r_t, t_t, n11, t11), strict=True))


# ── the summaries ───────────────────────────────────────────────────────────────────────────


def paired(rows: list[dict[str, Any]], value: Any) -> dict[str, Any] | None:
    """S7's paired difference of ``value(side)`` over the pairs where both sides have one, with
    ``sign`` = +1 or -1 when its interval excludes 0, else 0; None with fewer than 2 pairs."""
    both = [(value(r["new"]), value(r["twin"])) for r in rows]
    both = [(a, b) for a, b in both if a is not None and b is not None]
    if len(both) < 2:
        return None
    d = script("study_s7").paired([a for a, _ in both], [b for _, b in both], s11().BOOTSTRAP_SEED)
    return {**d, "n": len(both), "sign": int(d["ci"][0] > 0) - int(d["ci"][1] < 0)}


def middle(values: list[Any]) -> float | None:
    """The median of the values that exist."""
    kept = [v for v in values if v is not None]
    return float(np.median(kept)) if kept else None


def cut_count(rows: list[dict[str, Any]]) -> int:
    """E4: in how many seeds the new network drives at least 0.5 m further inside at the apexes
    than its twin (a pair in which one finishes no drive counts as not)."""
    pairs = [(r["new"]["loop"]["e_in"], r["twin"]["loop"]["e_in"]) for r in rows]
    return sum(a is not None and b is not None and a - b >= CUT_M for a, b in pairs)


def measured(rows: list[dict[str, Any]], value: Any) -> dict[str, Any]:
    """One measure of an arm: the new runs' and the twins' medians and the paired difference."""
    return {s: middle([value(r[s]) for r in rows]) for s in ("new", "twin")} | {
        "delta": paired(rows, value)
    }


def arm_summary(rows: list[dict[str, Any]], t: dict[str, np.ndarray]) -> dict[str, Any]:
    """One arm's numbers: its gains on every test, its laps, its line and its speed."""
    band, quality, bands = script("study_s7").band, s11().quality, s11().BANDS
    d = quality(t["new"]) - quality(t["twin"])
    d11 = quality(t["new_s11"]) - quality(t["twin_s11"])
    rule = quality(t["new_train"]) - quality(t["new"])

    def both(key: str) -> dict[str, Any]:
        return {s: band([r[s][key] for r in rows]) for s in ("new", "twin")}

    def error(key: str) -> Any:
        return lambda side: None if side["copy_error"] is None else side["copy_error"][key]

    return {
        "delta_test": {b: s11().contrast(d, w) for b, w in bands.items()},
        "delta_s11_roads": s11().contrast(d11, bands["all"]),
        "delta_circuits": paired(rows, lambda s: s["Q_circuits"]),
        "delta_exam_heldout": paired(rows, lambda s: s["Q_exam_heldout"]),
        "delta_finish_test": paired(rows, lambda s: s["finish_test"]),
        "training_pick_minus_validation_pick": s11().contrast(rule, bands["all"]),
        **{
            k: both(k)
            for k in ("Q_test", "Q_test_gentle", "Q_test_tight", "Q_circuits", "finish_test")
        },
        "abs_M": {s: s13().one_sidedness([r[s]["M_test"] for r in rows]) for s in ("new", "twin")},
        "laps": {s: sum(r[s]["laps"] for r in rows) for s in ("new", "twin")},
        "first_lap": {s: [s13().finite(r[s]["first_lap"]) for r in rows] for s in ("new", "twin")},
        "training_lap_s": measured(rows, lambda s: s["training_lap_s"]),
        "loop": {
            k: measured(rows, lambda s, k=k: s["loop"][k])
            for k in ("e_in", "e_wide", "e_exit", "off_centre", "two_laps_s", "finished")
        },
        "cut_at_least_half_a_metre": cut_count(rows),
        "time_ratio_test": {
            "per_seed": [r["time_ratio"]["median"] for r in rows],
            "starts": [r["time_ratio"]["n"] for r in rows],
            "median": middle([r["time_ratio"]["median"] for r in rows]),
        },
        "copy_error": {
            k: measured(rows, error(k)) for k in ("val_loss", "val_loss_steer", "val_loss_throttle")
        },
        "units": {s: [r[s]["valid"]["unit"] for r in rows] for s in ("new", "twin")},
    }


def exam_names() -> list[str]:
    """The six tracks of the tracks folder's top level: the exam's five and Monza clockwise."""
    return sorted(p.stem for p in (ROOT / "tracks").glob("*.json"))


def experts(runs_dir: Path) -> dict[str, Any]:
    """The three experts: the six tracks, the line on the training loop, the test roads and the
    circuits."""
    tracks = [script("study_s9").load_track(t) for t in exam_names()]
    out: dict[str, Any] = {}
    first = {k: saved(runs_dir, k, "expert", 0) for k in ("test", "circuits")}
    for name, params in EXPERTS.items():
        exam = {}
        for track in tracks:
            part, _ = exam_track(track, lambda world, p=params: make_expert(world, p), EXAM_V1)
            ends = [e["status"] == "finished" for e in part.episodes]
            exam[track.name] = {
                "finished": sum(ends),
                "starts": len(ends),
                "two_laps_s": float(np.median([e["steps"] for e in part.episodes])) / FPS,
            }
        drives = {k: saved(runs_dir, k, name, 0) for k in ("test", "circuits")}
        out[name] = {
            "exam": exam,
            "loop": on_the_loop(lambda world, p=params: make_expert(world, p)),
            **{f"finish_{k}": finish_share(v) for k, v in drives.items()},
            **{f"time_ratio_{k}": time_ratio(v, first[k]) for k, v in drives.items()},
        }
    return out


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def judge(
    stats: dict[str, dict[str, Any]], drivers: dict[str, Any], full_minus_racing: dict[str, Any]
) -> dict[str, Any]:
    """E1-E5 of the Brief. ``stats``: {"racing/imitation": arm_summary, ...}."""
    e1 = {}
    for name in KIND_OF.values():
        d = drivers[name]
        everywhere = all(t["finished"] == t["starts"] for t in d["exam"].values()) and (
            d["finish_test"] == d["finish_circuits"] == 1.0
        )
        lap = d["exam"][LOOP]["two_laps_s"]
        e1[name] = {
            "finishes_everywhere": everywhere,
            "two_laps_s": lap,
            "holds": everywhere and lap <= LAP_LIMIT_S,
        }
    cloned, collected = stats["racing/imitation"], stats["racing/dagger"]
    lap_sign = (cloned["training_lap_s"]["delta"] or {"sign": 0})["sign"]
    test, reach = cloned["delta_test"]["all"], collected["delta_test"]["all"]
    cut = {m: stats[f"racing/{m}"]["cut_at_least_half_a_metre"] for m in METHODS}
    return {
        "E1": {"holds": all(v["holds"] for v in e1.values()), "per_expert": e1},
        "E2": {
            "holds": lap_sign < 0 and test["sign"] < 0,
            "lap_sign": lap_sign,
            "test_sign": test["sign"],
            "test_gain": test["estimate"],
        },
        "E3": {
            "holds": reach["sign"] >= 0,
            "test_sign": reach["sign"],
            "test_gain": reach["estimate"],
        },
        "E4": {"holds": all(n >= CUT_SEEDS for n in cut.values()), "seeds": cut},
        "E5": {
            "holds": full_minus_racing["sign"] < 0,
            "sign": full_minus_racing["sign"],
            "full_minus_racing": full_minus_racing["estimate"],
        },
    }


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rule written before the runs: the run whose validation pick lost the most test Q
    against its twin (ties: the lowest seed, then the arms' order); if none lost, the one with
    the lowest tight Q."""

    def order(r: dict[str, Any]) -> tuple[int, int]:
        return r["seed"], ARMS.index((r["teacher"], r["method"]))

    worst = min(rows, key=lambda r: (-r["lost"], *order(r)))
    if worst["lost"] <= 0:
        worst = min(rows, key=lambda r: (r["new"]["Q_test_tight"], *order(r)))
    return {
        "teacher": worst["teacher"],
        "method": worst["method"],
        "seed": worst["seed"],
        "lost": worst["lost"],
        "lost_any": worst["lost"] > 0,
        "new": {"run_id": worst["new"]["run_id"], "unit": worst["new"]["valid"]["unit"]},
        "twin": {"run_id": worst["twin"]["run_id"], "unit": worst["twin"]["valid"]["unit"]},
    }


def replay(
    path: Path, unit: int, track: Track, start: int, teacher: ExpertParams
) -> dict[str, Any]:
    """One network's drive from one start, its own teacher's label at every step: where it
    ended, what it did in its last second, where on the road it was, and what the teacher would
    have done there."""
    network = RunStore.open(path).load_checkpoint(unit)
    made: list[ExpertLabelled] = []

    def policy_for(world: Any) -> ExpertLabelled:
        made.append(ExpertLabelled(network_policy(network), make_expert(world, teacher)))
        return made[0]

    part, rec = exam_track(track, policy_for, s11().starts_on(track))
    n = int(driven_steps(rec)[start])
    last = slice(max(0, n - FPS), n)
    act, label = rec.action[last, start], np.array(made[0].labels)[last, start]
    offset = track.project(np.stack([rec.x[last, start], rec.y[last, start]], axis=1)).e
    obs, e = rec.observation[last, start], part.episodes[start]
    return {
        "unit": unit,
        "status": e["status"],
        "progress_frac": e["progress_frac"],
        "steps": n,
        "end_s_m": round(float(e["end_s_m"]), 1),
        "bend_at_end": s11b().bend_at(track, float(e["end_s_m"])),
        "last_second": {
            "speed_mps": round(float(np.mean(rec.v[last, start])), 2),
            "steer": round(float(np.mean(act[:, 0])), 3),
            "throttle": round(float(np.mean(act[:, 1])), 3),
            "braking_share": round(float(np.mean(act[:, 1] < 0.0)), 3),
            "teacher_steer": round(float(np.mean(label[:, 0])), 3),
            "teacher_throttle": round(float(np.mean(label[:, 1])), 3),
            "teacher_braking_share": round(float(np.mean(label[:, 1] < 0.0)), 3),
            "offset_m_first_last": [round(float(offset[0]), 2), round(float(offset[-1]), 2)],
            "rays_m_mean": [round(float(v), 1) for v in obs[:, :5].mean(axis=0) * RAY_RANGE],
            "heading_error_deg_last": round(float(obs[-1, 6] * 180.0), 1),
        },
    }


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Both twins from the start where the new pick got least far, on the test road where it got
    least far (ties: the earliest road, the lowest start), each beside its own teacher."""
    f = pick_failure(rows)
    n, w = f["new"], f["twin"]
    drives = saved(runs_dir, "test", n["run_id"], n["unit"])
    names = s11b().test_roads().names
    means = [s11()._mean_progress(drives[name]) for name in names]
    road = int(np.argmin(means))  # argmin keeps the first of equals
    episodes = drives[names[road]]
    start = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    track = s11b().test_roads().tracks[road]
    twin = s11b()._saved(runs_dir, "test", w["run_id"], w["unit"])
    mine, first = EXPERTS[KIND_OF[f["teacher"]]], EXPERTS["expert"]
    return {
        **f,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "road_progress_new": means[road],
        "road_progress_twin": s11()._mean_progress(twin[names[road]]),
        "start_index": start,
        "new_replay": replay(runs_dir / n["run_id"], n["unit"], track, start, mine),
        "twin_replay": replay(runs_dir / w["run_id"], w["unit"], track, start, first),
    }


# ── post hoc: why the clones fail on their own training loop ────────────────────────────────


def loop_failures(path: Path, unit: int, teacher: ExpertParams) -> list[dict[str, Any]]:
    """Every unfinished exam drive of one network on the training loop: when, whether it ended on
    the outside of the turn (the side the road turned away from over the metres of the last
    second), and its last second's mean speed and steering beside what its teacher would have
    steered (steer < 0 turns left)."""
    network = RunStore.open(path).load_checkpoint(unit)
    made: list[ExpertLabelled] = []

    def policy_for(world: Any) -> ExpertLabelled:
        made.append(ExpertLabelled(network_policy(network), make_expert(world, teacher)))
        return made[0]

    part, rec = exam_track(loop(), policy_for, EXAM_V1)
    labels, steps, out = np.array(made[0].labels), driven_steps(rec), []
    kappa = signed_curvature(loop())
    for car, e in enumerate(part.episodes):
        if e["status"] == "finished":
            continue
        n = int(steps[car])
        last = slice(max(0, n - FPS), n)
        place = loop().project(np.stack([rec.x[last, car], rec.y[last, car]], axis=1))
        road = kappa[np.searchsorted(loop().s, place.s) % len(kappa)]
        left = 1.0 if float(np.mean(road)) > 0 else -1.0
        own = float(np.mean(rec.action[last, car, 0]))
        wanted_steer = float(np.mean(labels[last, car, 0]))
        out.append(
            {
                "seconds": n / FPS,
                "outside": bool(place.e[-1] * left < 0),
                "speed_mps": float(np.mean(rec.v[last, car])),
                "turn_in": -left * own,  # > 0: into the bend
                "teacher_turn_in": -left * wanted_steer,
            }
        )
    return out


def _failure_job(job: tuple[str, int, str]) -> list[dict[str, Any]]:
    return loop_failures(Path(job[0]), job[1], EXPERTS[job[2]])


def final_steer_error(paths: list[Path]) -> float:
    """The median over runs of the root mean square steering error on the teacher's held-back
    drives after the last epoch, when copying has gone as far as it got."""
    last = [RunStore.open(p).read_metrics()[-1]["val_loss_steer"] for p in paths]
    return float(np.median(np.sqrt(last)))


def post_hoc(runs_dir: Path, rows: list[dict[str, Any]], workers: int) -> dict[str, Any]:
    """Chosen after the results were seen: how every arm's and its twins' drives on the training
    loop end, and how well the steering was copied."""
    out = {}
    with ProcessPoolExecutor(workers) as pool:
        for arm in (*ARMS, *(("expert", m) for m in METHODS)):
            side = "twin" if arm[0] == "expert" else "new"
            group = ("racing", arm[1]) if side == "twin" else arm  # the twins of either teacher
            runs = [r[side] for r in rows if (r["teacher"], r["method"]) == group]
            paths = [runs_dir / r["run_id"] for r in runs]
            kind = KIND_OF.get(arm[0], "expert")
            jobs = [(str(p), r["valid"]["unit"], kind) for p, r in zip(paths, runs, strict=True)]
            ended = [c for one in pool.map(_failure_job, jobs) for c in one]
            wide = [c for c in ended if c["outside"]]
            out["/".join(arm)] = {
                "drives": 10 * len(runs),
                "unfinished": len(ended),
                "outside": len(wide),
                "median_seconds": middle([c["seconds"] for c in ended]),
                **{
                    f"outside_{k}": middle([c[k] for c in wide])
                    for k in ("speed_mps", "turn_in", "teacher_turn_in")
                },
                "final_steer_error_rms": final_steer_error(paths),
            }
    return out


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def guards(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Before any new number is trusted: the twins' picks and test Q are S11b's stored ones;
    twins start from the same network; every config differs from its twin's only in the teacher."""
    stored = json.loads(S11B_RESULTS.read_text(encoding="utf-8"))["per_run"]
    by = {(r["arm"], r["seed"]): r["valid"] for r in stored}
    for r in rows:
        old, twin = by[r["method"], r["seed"]], r["twin"]
        if twin["valid"]["unit"] != old["unit"] or twin["Q_test"] != old["Q_test"]:
            raise SystemExit(f"{twin['run_id']}: the twin's pick differs from S11b's")
        a, b = runs_dir / r["new"]["run_id"], runs_dir / twin["run_id"]
        if not s13().same_start(a, b):
            raise SystemExit(f"{a.name} does not start from its twin's network")
        check_config(RunStore.open(b).read_config(), RunStore.open(a).read_config(), r["teacher"])
    n = len(rows)
    return {"twin_picks_equal_s11b": n, "same_first_network": n, "configs_only_teacher": n}


def dataset_numbers() -> dict[str, Any]:
    """What each teacher showed: its dataset's frames and time (the source's and the two new)."""
    out = {}
    for name in (SOURCE, *(ensure_dataset(t) for t in TEACHERS)):
        meta = read_meta(name)
        out[meta["teacher"]["kind"]] = {
            "dataset": name,
            "frames": meta["demo_frames"],
            "drives": len(meta["episodes"]),
            "finished": sum(e["status"] == "finished" for e in meta["episodes"]),
        }
    return out


def _side_job(job: tuple[str, int, str]) -> dict[str, Any]:
    return read_side(job[0], job[1], Path(job[2]))


def analyse(runs_dir: Path, workers: int) -> dict[str, Any]:
    """Score every pair of twins, give the verdicts, replay the failure, write the file."""
    runs, twins = find_runs(runs_dir), s11().find_runs(runs_dir)
    jobs = {(*arm, k): (arm[1], k, str(p)) for arm, by in runs.items() for k, p in by.items()}
    jobs |= {("twin", m, k): (m, k, str(twins[m][k])) for m in METHODS for k in seeds()}
    with ProcessPoolExecutor(workers) as pool:
        sides = dict(zip(jobs, pool.map(_side_job, jobs.values()), strict=True))
    rows: list[dict[str, Any]] = []
    tables: dict[str, dict[str, np.ndarray]] = {}
    stats: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        mine, per = [], {k: [] for k in TABLE_KEYS}
        for seed in seeds():  # twins matched by their seed, never by position
            new, twin = sides[(*arm, seed)], sides["twin", arm[1], seed]
            row, t = score_pair(runs_dir, arm, seed, new, twin)
            mine.append(row)
            for k in TABLE_KEYS:
                per[k].append(t[k])
        name = "/".join(arm)
        tables[name] = {k: np.stack(v) for k, v in per.items()}
        stats[name] = arm_summary(mine, tables[name])
        rows += mine
    guard = guards(runs_dir, rows)
    quality, every = s11().quality, s11().BANDS["all"]
    limit = {
        m: s11().contrast(
            quality(tables[f"full/{m}"]["new"]) - quality(tables[f"racing/{m}"]["new"]), every
        )
        for m in METHODS
    }
    drivers = experts(runs_dir)
    for r in rows:
        for side in (r["new"], r["twin"]):
            side["first_lap"] = s13().finite(side["first_lap"])
    made = {
        "study": STUDY,
        "design": {
            "seeds": list(seeds()),
            "training_track": LOOP,
            "source_dataset": SOURCE,
            "validation_roads": val.validation_roads().names,
            "test_roads": len(s11b().test_roads().names),
            "circuits": len(s11b().circuits().names),
            "bootstrap": {"resamples": s11().RESAMPLES, "seed": s11().BOOTSTRAP_SEED},
        },
        "datasets": dataset_numbers(),
        "guards": guard,
        "experts": drivers,
        "predictions": judge(stats, drivers, limit["imitation"]),
        "arms": stats,
        "full_minus_racing": limit,
        "failure": failure(runs_dir, rows),
        "post_hoc": post_hoc(runs_dir, rows, workers),
        "per_run": rows,
    }
    text = json.dumps(made, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print_results(made)
    return made


def _n(x: float | None, digits: int = 2) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def print_results(made: dict[str, Any]) -> None:
    print(f"S5d: written to {RESULTS_FILE.relative_to(ROOT).as_posix()}")
    print(f"  guards: {made['guards']}")
    for name, p in made["predictions"].items():
        shown = {k: v for k, v in p.items() if k != "holds"}
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {shown}")
    for arm, a in made["arms"].items():
        d, lap, cut = a["delta_test"], a["training_lap_s"], a["loop"]["e_in"]
        print(
            f"  {arm:17s} Q {a['Q_test']['twin']['median']:.3f} ->"
            f" {a['Q_test']['new']['median']:.3f} "
            + " ".join(f" {b} {d[b]['estimate']:+.3f} ({d[b]['sign']:+d})" for b in d)
            + f"  lap {_n(lap['twin'])} -> {_n(lap['new'])} s"
            + f"  e_in {_n(cut['twin'])} -> {_n(cut['new'])} m"
        )
    f = made["failure"]
    print(f"  failure: {f['teacher']}/{f['method']} seed {f['seed']} lost {f['lost']:+.3f}")


# ── the figures ─────────────────────────────────────────────────────────────────────────────

# The twins' teacher is context (grey); the two new ones have a hue each, validated as a pair.
COLOURS = {"expert": "#9a9a9a", "racing": "#2a78d6", "full": "#e34948"}
NAMES = {"expert": "first expert", "racing": "racing expert", "full": "full-power expert"}
METHOD_NAMES = {"imitation": "Imitation", "dagger": "DAgger"}


def _delta_figure(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    """What each teacher changed: distance on the test roads, and the training lap."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
    keys = [f"{t}/{m}" for m in METHODS for t in TEACHERS]
    panels = (
        ("Distance on the 40 test roads", "Δ Q, new teacher − first expert (above 0: further)"),
        ("Best lap on the training loop", "seconds, new teacher − first expert (below 0: faster)"),
    )
    for column, (ax, (title, label)) in enumerate(zip(axes, panels, strict=True)):
        for i, key in enumerate(keys):
            teacher, y, a = key.split("/")[0], len(keys) - 1 - i, made["arms"][key]
            if column == 0:
                c = a["delta_test"]["all"]
                values = [
                    r["new"]["Q_test"] - r["twin"]["Q_test"]
                    for r in made["per_run"]
                    if f"{r['teacher']}/{r['method']}" == key
                ]
            else:
                c = a["training_lap_s"]["delta"]
                values = c["per_seed"] if c else []
                laps = f"{a['laps']['new']} of 10 runs ever lap"
                if c is None:
                    ax.text(0.5, y, laps, transform=ax.get_yaxis_transform(), ha="center",
                            va="center", color=f.INK, fontsize=10)  # fmt: skip
            spread = 0.4 * (np.arange(len(values)) / max(len(values) - 1, 1) - 0.5)
            ax.scatter(values, y + spread, s=46, color=COLOURS[teacher], edgecolor="white",
                       linewidth=1.2, zorder=3)  # fmt: skip
            if c:
                ax.plot([c["estimate"]] * 2, [y - 0.36, y + 0.36], color=f.INK, lw=2.2, zorder=4)
                mark = {1: "▲", -1: "▼", 0: "·"}[c["sign"]]
                ax.text(1.01, y, f"{c['estimate']:+.2f} {mark}", va="center", color=f.INK,
                        transform=ax.get_yaxis_transform(), fontsize=9)  # fmt: skip
        ax.axvline(0.0, color=f.INK_2, linewidth=1.0)
        ax.set_ylim(-0.6, len(keys) - 0.4)
        ax.set_xlabel(label)
        ax.set_title(title, fontsize=11, loc="left", color=f.INK)
        ax.grid(axis="x", color=f.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    names = [f"{METHOD_NAMES[m]},\n{NAMES[t]}" for t, m in (k.split("/") for k in keys)]
    axes[0].set_yticks(range(len(keys)), names[::-1])
    fig.suptitle(
        "Each dot is one seed against its twin; black tick and number: median;"
        " ▲/▼: clearly above/below 0",
        fontsize=11, x=0.01, ha="left", color=f.INK,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "S5d_delta.png", dpi=150)
    plt.close(fig)


def _first_drive(policy_for: Any) -> tuple[np.ndarray, np.ndarray, bool]:
    """The path of the exam's first start on the training loop, and whether it finished."""
    part, rec = exam_track(loop(), policy_for, EXAM_V1)
    n = int(driven_steps(rec)[0])
    return rec.x[:n, 0], rec.y[:n, 0], part.episodes[0]["status"] == "finished"


def _line_figure(plt: Any, f: ModuleType, made: dict[str, Any], out: Path, runs_dir: Path) -> None:
    """The exam's first drive on the loop: the three teachers, then each one's seed-20 clone, by
    imitation and by DAgger."""
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 12.0), sharex=True, sharey=True)
    titles = ("The teachers", "Their imitation clones, seed 20", "Their DAgger clones, seed 20")
    for ax, method, title in zip(axes, (None, *METHODS), titles, strict=True):
        for edge in (loop().left, loop().right):
            ax.plot(*np.vstack([edge, edge[:1]]).T, color=f.INK_2, linewidth=0.8)
        for name in ("expert", *TEACHERS):
            if method is None:
                params = EXPERTS[KIND_OF.get(name, "expert")]
                x, y, finished = _first_drive(lambda world, p=params: make_expert(world, p))
            else:
                teacher, side = ("racing", "twin") if name == "expert" else (name, "new")
                key = (teacher, method, 20)
                c = next(
                    r[side]
                    for r in made["per_run"]
                    if (r["teacher"], r["method"], r["seed"]) == key
                )
                net = RunStore.open(runs_dir / c["run_id"]).load_checkpoint(c["valid"]["unit"])
                x, y, finished = _first_drive(lambda world, n=net: network_policy(n))
            ax.plot(x, y, color=COLOURS[name], linewidth=1.8, label=NAMES[name])
            if not finished:
                ax.plot(x[-1], y[-1], "X", color=COLOURS[name], ms=12, mec="white", zorder=5)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=11, loc="left", color=f.INK)
        ax.axis("off")
    axes[0].legend(frameon=False, loc="center", fontsize=10)
    axes[1].text(0.5, 0.5, "X: left the road", transform=axes[1].transAxes, ha="center",
                 color=f.INK, fontsize=10)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "S5d_line.png", dpi=150)
    plt.close(fig)


def draw_figures(made: dict[str, Any], runs_dir: Path, out: Path = FIGURES_DIR) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    f = script("study_s11_figures")
    out.mkdir(parents=True, exist_ok=True)
    _delta_figure(plt, f, made, out)
    _line_figure(plt, f, made, out, runs_dir)
    print(f"figures: {', '.join(p.name for p in sorted(out.glob('S5d_*.png')))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the datasets and the runs")
    parser.add_argument("--only-train", action="store_true", help="stop after training")
    parser.add_argument("--validate", action="store_true", help="make the validation drives")
    parser.add_argument("--drive", action="store_true", help="make the missing test drives")
    parser.add_argument("--drive-again", action="store_true", help="make every test drive again")
    parser.add_argument("--only-drive", action="store_true", help="skip the analysis")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument(
        "--only-figures", action="store_true", help="redraw them from the results file"
    )
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.only_figures:
        made = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        draw_figures(made, runs_dir)
        return
    if args.train:
        train(runs_dir, args.workers)
        if args.only_train:
            return
    if args.validate:
        validate(runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.only_drive:
        return
    made = analyse(runs_dir, args.workers)
    if args.figures:
        draw_figures(made, runs_dir)


if __name__ == "__main__":
    main()
