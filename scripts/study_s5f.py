"""Study S5f: when should a clone stop, and does DAgger beat cloning at equal training?

Part 1 (limitation L6.2): is "two epochs after the first lap" a good place to stop?
(Part 2, limitation L6.3, is added by its own task.) Run from the repository root:

    uv run python scripts/study_s5f.py --train --workers 11       # the 20 runs
    uv run python scripts/study_s5f.py --validate --workers 11    # their validation drives
    uv run python scripts/study_s5f.py --drive --workers 11       # test drives, then analyse
    uv run python scripts/study_s5f.py                            # only analyse
    uv run --with matplotlib python scripts/study_s5f.py --only-figures

Design and predictions: limitation L6.2's Brief and docs/studies/S5f.md, written before any run.

**Runs.** ``configs/imitation.yaml`` on S7's and S10's expert dataset, seeds 30-49, which no
earlier run used: 100 epochs, a checkpoint and a Driving Exam after every one.

**The four rules.** T(u) is the share of the exam's 10 starts on the training loop that epoch u's
network finishes; the first lap F is the smallest u with T(u) = 1. ``first``: F. ``plus2``: F + 2,
the rule under test. ``last``: epoch 100. ``valid``: the validation rule (ADR-109), the highest
average progress V on the 8 validation roads, then the earliest. A run that never laps has no F:
``first`` and ``plus2`` are then both the protocol's training pick, so their gain is 0.

**The test.** Q on the 40 test roads, S11's score, and S11's two intervals (``contrast``). The gain
of seed k is Delta_k = Q(plus2) - Q(other rule), two networks of the same run.

Numbers go to docs/studies/S5f_results.json (key ``part1``), pictures to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.generate import tightest_radius  # noqa: E402
from neurodrive.env.policies import network_policy  # noqa: E402
from neurodrive.env.sensors import OBSERVATION_NAMES  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.compare import (  # noqa: E402
    Checkpoint,
    RunSeries,
    run_series,
    select_checkpoint,
)
from neurodrive.experiment.config import load_config, resolved  # noqa: E402
from neurodrive.experiment.exam import exam_track  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.explain.sensitivity import sensitivity  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "imitation.yaml"
RESULTS_FILE = ROOT / "docs" / "studies" / "S5f_results.json"
S11B_RESULTS = ROOT / "docs" / "studies" / "S11b_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CACHE = ".s5f_drives"  # under the runs folder
KINDS = ("circuits", "test")  # the longest drives first

STUDY = "S5f"
SEEDS = tuple(range(30, 50))
EPOCHS = 100
AFTER = 2  # the rule under test: this many epochs after the first lap
BACK = (35, 25, 15, 5, 0)  # the failure: metres of road before the tested network's end
WINDOW = 20  # V is shown up to this many epochs after the first lap
DATASET = "20261104-084617-expert-default"  # 39,338 expert frames, as in S7, S10 and S11
RULES = ("first", "plus2", "valid", "last")
RIVALS = ("first", "last", "valid")  # W1, W2, W3


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once. S13's helpers and, through it,
    S11b's roads and replay, S11's scores and intervals, S7's statistics."""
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


# ── the runs ────────────────────────────────────────────────────────────────────────────────


def tag_of(seed: int) -> str:
    return f"s5f-imitation-s{seed}"


def s5f_config(seed: int) -> dict[str, Any]:
    """The shipped imitation config with this seed, S7's dataset and the study's tag."""
    data = resolved(load_config(CONFIG, seed=seed))
    data["tag"] = tag_of(seed)
    data["data"]["dataset"] = DATASET
    if data["training"]["epochs"] != EPOCHS or data["checkpoint_every"] != 1:
        raise ValueError("configs/imitation.yaml no longer trains 100 epochs, examining each")
    return data


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S5f run folder in ``runs_dir`` by tag: [(status, path), ...]."""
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
        resume(learner_from_config(store.read_config(), runs_dir=runs_dir), store)
    else:
        meta = {"sweep": sweep_id, "study": STUDY}
        store = script("study_s13").train_from(data, runs_dir, meta)
    last = store.read_metrics()[-1]
    return f"{store.path.name}, {last['unit']} epochs, {last['wall_clock_s']:.0f} s training"


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs (and finish killed ones), several processes side by side."""
    found, sweep_id = study_runs(runs_dir), f"{datetime.now(UTC):%Y%m%d-%H%M%S}-s5f-imitation"
    jobs = [
        (sweep_id, str(runs_dir), s5f_config(seed))
        for seed in SEEDS
        if not any(s == "completed" for s, _ in found.get(tag_of(seed), []))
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


def find_runs(runs_dir: Path) -> dict[int, Path]:
    """{seed: run folder} of the 20 runs; stops when one is missing or repeated."""
    runs, found, missing = study_runs(runs_dir), {}, []
    for seed in SEEDS:
        done = [p for s, p in runs.get(tag_of(seed), []) if s == "completed"]
        if len(done) == 1:
            found[seed] = done[0]
        else:
            missing.append(f"{tag_of(seed)} ({len(done)} completed)")
    if missing:
        raise SystemExit(f"missing S5f runs: {', '.join(missing)}")
    return found


# ── the four rules ──────────────────────────────────────────────────────────────────────────


def first_lap(series: RunSeries) -> int | None:
    """F: the earliest checkpoint whose network finishes all 10 training starts; None if none."""
    laps = (c.unit for c in series.checkpoints if c.exam["training_completion"] >= 1.0)
    return next(laps, None)


def picks(series: RunSeries) -> dict[str, int]:
    """The checkpoint each rule chooses. Example: T = 0, 0.6, 1, 1, 1, 1 at epochs 0 to 5 gives
    first 2 and plus2 4; with V highest at epoch 5, valid 5; last 5."""
    first = first_lap(series)
    last = series.checkpoints[-1].unit
    training = select_checkpoint(series, "training").unit
    return {
        "first": training if first is None else first,
        "plus2": training if first is None else min(first + AFTER, last),
        "valid": select_checkpoint(series, "validation").unit,
        "last": last,
    }


def selection_steps(checkpoints: tuple[Checkpoint, ...], first: int | None) -> dict[str, int]:
    """Car-steps driven only to choose: the training loop's exam drives up to the first lap (all
    of them without one) for ``first`` and ``plus2``; every validation drive for ``valid``."""
    until = checkpoints[-1].unit if first is None else first
    training = sum(c.training_steps for c in checkpoints if c.unit <= until)
    return {
        "first": training,
        "plus2": training,
        "valid": sum(c.validation_steps for c in checkpoints),
        "last": 0,
    }


def read_run(seed: int, path: Path) -> dict[str, Any]:
    """One run: the checkpoint and V of every rule, and what each rule cost."""
    series = run_series(RunStore.open(path))
    assert series is not None
    if [c.unit for c in series.checkpoints] != list(range(EPOCHS + 1)):
        raise SystemExit(f"{path.name} does not have an exam card for every epoch")
    if any(c.validation is None for c in series.checkpoints):
        raise SystemExit(f"{path.name} lacks validation drives; run --validate first")
    by, first = {c.unit: c for c in series.checkpoints}, first_lap(series)
    steps = selection_steps(series.checkpoints, first)
    return {
        "seed": seed,
        "run_id": path.name,
        "first_lap": first,
        "V_of": [c.validation for c in series.checkpoints],
        "T_of": [c.exam["training_completion"] for c in series.checkpoints],
        **{
            rule: {
                "unit": unit,
                "V": by[unit].validation,
                "T": by[unit].exam["training_completion"],
                "selection_steps": steps[rule],
            }
            for rule, unit in picks(series).items()
        },
    }


# ── validation and test drives ──────────────────────────────────────────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    """One checkpoint on the 8 validation roads (defined here: a worker finds it by name)."""
    folder, unit = job
    store = RunStore.open(folder)
    record = val.drive_validation(val.policy_of(store, unit), val.validation_roads(), unit)
    store.save_selection("validation", unit, record)
    return f"{store.path.name} u{unit}"


def validate(runs_dir: Path, workers: int) -> None:
    """Drive every checkpoint of every run on the 8 validation roads (skipping what is done)."""
    roads, jobs = val.validation_roads(), []
    for path in find_runs(runs_dir).values():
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
    """S5f's saved drives of one kind, or None when there are none for today's roads."""
    path = drive_file(runs_dir, kind, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == s11b().road_set(kind).sha256 else None


def saved(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any]:
    found = load_drives(runs_dir, kind, run_id, unit)
    if found is None:
        raise SystemExit(f"no {kind} drives for {run_id} unit {unit}; run --drive first")
    return found


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Drive the four picks of every run on the circuits and the test roads, each network once
    (``again``: also those already driven)."""
    pairs = []
    for seed, path in find_runs(runs_dir).items():
        run = read_run(seed, path)
        pairs += [(path.name, run[rule]["unit"]) for rule in RULES]
    jobs = [
        (str(runs_dir), kind, run_id, unit)
        for kind in KINDS
        for run_id, unit in dict.fromkeys(pairs)
        if again or load_drives(runs_dir, kind, run_id, unit) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "networks to drive (circuits, test roads)")


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def judge(gains: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """W1-W3 of the Brief from the rule's gain over each rival (``contrast``): clearly better than
    the first lap, clearly better than the last epoch, not clearly different from the validation
    rule (which says "no difference was shown", not "equal")."""
    return {
        "W1": {"holds": gains["first"]["sign"] > 0, "plus2_minus": "first"},
        "W2": {"holds": gains["last"]["sign"] > 0, "plus2_minus": "last"},
        "W3": {"holds": gains["valid"]["sign"] == 0, "plus2_minus": "valid"},
    }


def after_the_lap(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """V k epochs after the first lap, k = 0 .. WINDOW, over the runs that lap and still have
    that epoch: median and quartiles, the median change since the first lap, and how many still
    finish every training start."""
    out = []
    for k in range(WINDOW + 1):
        at = [(r, r["first_lap"] + k) for r in rows if r["first_lap"] is not None]
        at = [(r, u) for r, u in at if u < len(r["V_of"])]
        change = [r["V_of"][u] - r["V_of"][r["first_lap"]] for r, u in at]
        out.append(
            {
                "k": k,
                "runs": len(at),
                "V": script("study_s7").band([r["V_of"][u] for r, u in at]),
                "gain": float(np.median(change)),
                "still_lap": sum(r["T_of"][u] >= 1.0 for r, u in at),
            }
        )
    return out


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rule written before the runs: the seed whose tested pick lost the most test Q against
    its first-lap network (ties: the lowest seed); if none lost, the seed with its lowest Q."""

    def lost(r: dict[str, Any]) -> float:
        return r["first"]["Q_test"] - r["plus2"]["Q_test"]

    worst = min(rows, key=lambda r: (-lost(r), r["seed"]))
    if lost(worst) <= 0:
        worst = min(rows, key=lambda r: (r["plus2"]["Q_test"], r["seed"]))
    return {
        "seed": worst["seed"],
        "run_id": worst["run_id"],
        "lost": lost(worst),
        "lost_any": lost(worst) > 0,
        "first_unit": worst["first"]["unit"],
        "plus2_unit": worst["plus2"]["unit"],
    }


def moments(path: Path, units: dict[str, int], track: Track, start: int) -> list[dict[str, Any]]:
    """Both networks at the same places: ``BACK`` metres of road before the point where the tested
    network's drive ended, each when it first got there. How far left (+) or right (-) of the
    centreline the car is, its speed, what it did, what the expert would have done in that state,
    and how much its steering reacts to each input (the Network view's sensitivity)."""
    drives, networks, spec = {}, {}, s11().starts_on(track)
    for rule, unit in units.items():
        networks[rule] = RunStore.open(path).load_checkpoint(unit)
        policy = network_policy(networks[rule])
        drives[rule] = script("study_s9").labelled_drive(policy, track, start, spec)
    end, out = drives["plus2"]["progress_m"][-1], []
    for back in BACK:
        place: dict[str, Any] = {"metres_before_the_end": back}
        for rule, d in drives.items():
            i = min(int(np.argmax(d["progress_m"] >= end - back)), d["steps"] - 1)
            at = track.project(np.array([[d["x"][i], d["y"][i]]]))
            reacts = sensitivity(networks[rule], d["observation"][i])[0]
            place[rule] = {
                "step": i,
                "s_m": round(float(at.s[0]), 1),
                "offset_m": round(float(at.e[0]), 2),
                "speed_mps": round(float(d["v"][i]), 2),
                "action": [round(float(a), 2) for a in d["action"][i]],
                "expert": [round(float(a), 2) for a in d["label"][i]],
                "steer_sensitivity": {
                    n: round(float(g), 2) for n, g in zip(OBSERVATION_NAMES, reacts, strict=True)
                },
            }
        out.append(place)
    return out


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The picked seed: its first-lap network and the one two epochs later, on the test road where
    the later one lost the most against the earlier (if it lost nowhere: where it got least far),
    from the later one's worst start there (ties: the earliest road, the lowest start)."""
    f = pick_failure(rows)
    drives = {r: saved(runs_dir, "test", f["run_id"], f[f"{r}_unit"]) for r in ("first", "plus2")}
    names = s11b().test_roads().names
    means = {r: np.array([s11()._mean_progress(d[n]) for n in names]) for r, d in drives.items()}
    change = means["plus2"] - means["first"]
    road = int(np.argmin(change)) if change.min() < 0 else int(np.argmin(means["plus2"]))
    episodes = drives["plus2"][names[road]]
    start = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    track, path = s11b().test_roads().tracks[road], runs_dir / f["run_id"]
    return {
        **f,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "road_progress": {r: float(m[road]) for r, m in means.items()},
        "start_index": start,
        "first": s11b().replay(path, f["first_unit"], track, start),
        "plus2": s11b().replay(path, f["plus2_unit"], track, start),
        "moments": moments(path, {r: f[f"{r}_unit"] for r in ("first", "plus2")}, track, start),
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def check_rules(runs_dir: Path) -> int:
    """On S10's ten stored runs this script's rules must pick S11b's units, and its Q must be
    S11b's. Returns how many picks were compared."""
    stored = json.loads(S11B_RESULTS.read_text(encoding="utf-8"))["per_run"]
    old = [r for r in stored if r["arm"] == "imitation"]
    for r in old:
        series = run_series(RunStore.open(runs_dir / r["run_id"]))
        assert series is not None
        mine = picks(series)
        for rule, name in (("first", "train"), ("valid", "valid")):
            drives = s11b()._saved(runs_dir, "test", r["run_id"], mine[rule])
            q = s11b().q_all(s11b().table_of(drives, s11b().test_roads()))
            if mine[rule] != r[name]["unit"] or q != r[name]["Q_test"]:
                raise SystemExit(f"{r['run_id']}: the {rule} pick or its Q is not S11b's")
    return 2 * len(old)


def check_configs(runs: dict[int, Path]) -> int:
    """Every run's config is the shipped one with its seed, tag and dataset; all read the same
    frames (one checksum, which the trainer writes in)."""
    sums = set()
    for seed, path in runs.items():
        config = RunStore.open(path).read_config()
        sums.add(config["data"]["sha256"])
        changed = script("study_s13").changed_keys(s5f_config(seed), config) - {"data.sha256"}
        if changed:
            raise SystemExit(f"{path.name}: the config differs in {sorted(changed)}")
    if len(sums) != 1:
        raise SystemExit("the runs read different frames")
    return len(runs)


def analyse_part1(runs_dir: Path) -> dict[str, Any]:
    """Score the four picks of every run, give the verdicts and replay the failure."""
    runs = find_runs(runs_dir)
    guards = {"s11b_picks_and_q_equal": check_rules(runs_dir), "configs_ok": check_configs(runs)}
    rows = [read_run(seed, path) for seed, path in runs.items()]
    tables: dict[str, list[np.ndarray]] = {rule: [] for rule in RULES}
    for r in rows:
        for rule in RULES:
            unit = r[rule]["unit"]
            scores, table = script("study_s13").test_scores(
                saved(runs_dir, "test", r["run_id"], unit),
                saved(runs_dir, "circuits", r["run_id"], unit),
            )
            r[rule] |= scores
            tables[rule].append(table)
    quality = {rule: s11().quality(np.stack(t)) for rule, t in tables.items()}
    bands, band, paired = s11().BANDS, script("study_s7").band, script("study_s7").paired
    measures = ("unit", "V", "T", "selection_steps", "Q_test", "Q_test_gentle", "Q_test_tight")
    gains = {
        other: {b: s11().contrast(quality["plus2"] - quality[other], w) for b, w in bands.items()}
        for other in RIVALS
    }
    return {
        "design": {
            "seeds": list(SEEDS),
            "epochs": EPOCHS,
            "epochs_after_the_first_lap": AFTER,
            "dataset": DATASET,
            "validation_roads": val.validation_roads().names,
            "test_roads": len(s11b().test_roads().names),
            "circuits": len(s11b().circuits().names),
            "bootstrap": {"resamples": s11().RESAMPLES, "seed": s11().BOOTSTRAP_SEED},
        },
        "guards": guards,
        "predictions": judge({other: g["all"] for other, g in gains.items()}),
        "gain": gains,
        "valid_minus_first": s11().contrast(quality["valid"] - quality["first"], bands["all"]),
        "gain_circuits": {
            other: paired(
                [r["plus2"]["Q_circuits"] for r in rows],
                [r[other]["Q_circuits"] for r in rows],
                s11().BOOTSTRAP_SEED,
            )
            for other in RIVALS
        },
        "rules": {
            rule: {k: band([r[rule][k] for r in rows]) for k in (*measures, "Q_circuits")}
            for rule in RULES
        },
        "seeds": {
            other: {
                "better": sum(r["plus2"]["Q_test"] > r[other]["Q_test"] for r in rows),
                "worse": sum(r["plus2"]["Q_test"] < r[other]["Q_test"] for r in rows),
                "same_network": sum(r["plus2"]["unit"] == r[other]["unit"] for r in rows),
            }
            for other in RIVALS
        },
        "runs_that_lap": sum(r["first_lap"] is not None for r in rows),
        "after_the_first_lap": after_the_lap(rows),
        "failure": failure(runs_dir, rows),
        "per_run": rows,
    }


def write_part(name: str, made: dict[str, Any]) -> None:
    """Write one part's results, keeping the other part's."""
    old = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.is_file() else {}
    text = json.dumps({**old, "study": STUDY, name: made}, indent=1, sort_keys=True)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print(f"S5f {name}: written to {RESULTS_FILE.name}")


def print_results(made: dict[str, Any]) -> None:
    print(f"  guards: {made['guards']}; runs that lap: {made['runs_that_lap']}")
    for rule, r in made["rules"].items():
        m = {k: v["median"] for k, v in r.items()}
        print(
            f"  {rule:6s} epoch {m['unit']:5.1f}  V {m['V']:.3f}  Q {m['Q_test']:.3f}"
            f" (gentle {m['Q_test_gentle']:.3f}, tight {m['Q_test_tight']:.3f})"
            f"  circuits {m['Q_circuits']:.3f}  selection steps {m['selection_steps']:,.0f}"
        )
    for name, p in made["predictions"].items():
        other = p["plus2_minus"]
        g, s = made["gain"][other]["all"], made["seeds"][other]
        print(
            f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  plus2 - {other}"
            f" {g['estimate']:+.3f} {np.round(g['ci_seeds'], 3).tolist()}"
            f" {np.round(g['ci_seeds_and_roads'], 3).tolist()} sign {g['sign']:+d}  {s}"
        )
    f = made["failure"]
    print(
        f"  failure: seed {f['seed']} lost {f['lost']:+.3f}, {f['road']} start {f['start_index']}"
    )


# ── the figures ─────────────────────────────────────────────────────────────────────────────

NAMES = {
    "first": "first lap",
    "plus2": "first lap + 2",
    "valid": "validation roads",
    "last": "last epoch (100)",
}
BLUE, GREY = "#2a78d6", "#9a9a9a"  # the rule under test, and the rest


def _window_figure(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    """V in the epochs after the first lap: every run thin, median and quartiles on top."""
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    for r in made["per_run"]:
        if r["first_lap"] is not None:
            values = r["V_of"][r["first_lap"] : r["first_lap"] + WINDOW + 1]
            ax.plot(range(len(values)), values, color=GREY, linewidth=0.7, alpha=0.45)
    window = made["after_the_first_lap"]
    k, v = [w["k"] for w in window], [w["V"] for w in window]
    ax.fill_between(k, [b["q1"] for b in v], [b["q3"] for b in v], color=BLUE, alpha=0.18, lw=0)
    ax.plot(k, [b["median"] for b in v], color=BLUE, linewidth=2.4)
    ax.plot(AFTER, v[AFTER]["median"], "o", color=BLUE, ms=9, mec="white", mew=1.5, zorder=5)
    ax.annotate("the rule tested: + 2", (AFTER, v[AFTER]["median"]), (AFTER + 0.6, 0.12),
                color=f.INK, arrowprops={"arrowstyle": "-", "color": f.INK_2})  # fmt: skip
    ax.set_xlabel("epochs after the first lap")
    ax.set_ylabel("V, average progress on the 8 validation roads")
    ax.set_ylim(0.0, 1.02)
    ax.set_xticks(range(0, WINDOW + 1, 2))
    ax.grid(axis="y", color=f.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Grey: one run each. Blue: the median, and the middle half of the runs",
                 fontsize=11, loc="left", color=f.INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "S5f_after_the_first_lap.png", dpi=150)
    plt.close(fig)


def _rules_figure(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    """Test Q of the four picks, each seed a dot, medians as ticks."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True, sharex=True)
    panels = (("Q_test_gentle", "20 gentle test roads"), ("Q_test_tight", "20 tight test roads"))
    for ax, (key, title) in zip(axes, panels, strict=True):
        for i, rule in enumerate(RULES):
            y, values = len(RULES) - 1 - i, [r[rule][key] for r in made["per_run"]]
            spread = 0.5 * (np.arange(len(values)) / (len(values) - 1) - 0.5)
            ax.scatter(values, y + spread, s=34, color=BLUE if rule == "plus2" else GREY,
                       edgecolor="white", linewidth=0.9, zorder=3)  # fmt: skip
            middle = float(np.median(values))
            ax.plot([middle] * 2, [y - 0.38, y + 0.38], color=f.INK, linewidth=2.2, zorder=4)
            ax.text(1.05, y, f"{middle:.2f}", va="center", color=f.INK, fontsize=10)
        ax.set_xlim(-0.02, 1.03)
        ax.set_xlabel("average share of two laps covered")
        ax.set_title(title, fontsize=11, loc="left", color=f.INK)
        ax.grid(axis="x", color=f.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(RULES)), [NAMES[r] for r in reversed(RULES)])
    fig.suptitle("Each dot is one seed; black tick and number: the median", fontsize=11, x=0.01,
                 ha="left", color=f.INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "S5f_rules.png", dpi=150)
    plt.close(fig)


def draw_figures(made: dict[str, Any], out: Path = FIGURES_DIR) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    f = script("study_s11_figures")
    out.mkdir(parents=True, exist_ok=True)
    _window_figure(plt, f, made, out)
    _rules_figure(plt, f, made, out)
    print(f"figures: {', '.join(p.name for p in sorted(out.glob('S5f_*.png')))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the missing runs")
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
        draw_figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8"))["part1"])
        return
    if args.train or args.only_train:
        train(runs_dir, args.workers)
        if args.only_train:
            return
    if args.validate:
        validate(runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.only_drive:
        return
    made = analyse_part1(runs_dir)
    write_part("part1", made)
    print_results(made)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
