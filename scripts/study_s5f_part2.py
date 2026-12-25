"""Study S5f part 2 (limitation L6.3): does DAgger beat cloning at equal training?

Run from the repository root:

    uv run python scripts/study_s5f_part2.py --train --workers 11      # 2 datasets, 40 clones
    uv run python scripts/study_s5f_part2.py --validate --workers 11   # their validation drives
    uv run python scripts/study_s5f_part2.py --drive --workers 11      # test drives, then analyse
    uv run python scripts/study_s5f_part2.py                           # only analyse
    uv run --with matplotlib python scripts/study_s5f_part2.py --only-figures

Design and predictions: limitation L6.3's Brief and docs/studies/S5f.md, written before any run.

**The DAgger runs are stored ones**, seeds 20-29: S11's on one road (``one``) and S13's on the ten
training roads (``ten``). Each has two clones per seed, all starting from the DAgger run's network:

* ``steps``: the dataset DAgger started from, trained for as many gradient steps;
* ``labels``: that dataset plus whole expert laps from DAgger's own kind of starts (within 3 m
  and 0.35 rad), so that it learns from at least as many labelled frames, for as many steps. What is
  left between it and DAgger is *whose* states were labelled.

**Steps.** A training set of n frames in batches of B = 256 costs b = ceil(n / B) steps an epoch.
DAgger's round i has n_i frames and 30 epochs, so G_r = 30 (b_1 + ... + b_r) steps after round r. A
clone trains round(G_10 / b) epochs and is read beside round r at the saved epoch nearest G_r / b.

**The pick and the tests** are S13's: the validation rule (ADR-109), then the 40 test roads and the
23 circuits; ``contrast`` gives S11's two intervals. Clones are also examined in their first 20
epochs, where clones are known to peak: 20 or more chances against DAgger's 11, in their favour. The
picks among the round-matched checkpoints only (``matched``) are shown beside it.

Numbers go to docs/studies/S5f_results.json (key ``part2``), pictures to docs/studies/figures/.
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

from neurodrive.core.rng import child_rng, make_rng  # noqa: E402
from neurodrive.env.experts import EXPERTS  # noqa: E402
from neurodrive.env.generate import tightest_radius  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume  # noqa: E402
from neurodrive.experiment.store import RunStore, _git_info  # noqa: E402
from neurodrive.experiment.teachers import checkpoint_sha256  # noqa: E402
from neurodrive.learn.supervised.demos import (  # noqa: E402
    DemoDataset,
    merge_datasets,
    record_expert,
    save_dataset,
)
from neurodrive.learn.supervised.imitation import episode_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S5f_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
DATASETS_DIR = ROOT / "data" / "demos"

STUDY = "S5f"
SETTINGS = ("one", "ten")  # DAgger's training roads
ARMS = ("steps", "labels")
ROUNDS, EPOCHS_PER_ROUND, BATCH = 10, 30, 256
EARLY = 20  # clones are also examined up to this epoch
EVERY = {"steps": 3, "labels": 1}  # epochs between saved checkpoints
D4_FROM = 3  # the first round D4 speaks about
BASE = {"one": "20261104-084617-expert-default", "ten": "20261218-151336-expert-s13"}
WIDE_STARTS = {"one": 112, "ten": 100}  # whole expert drives added for ``labels``
WIDE = {"seed": 1, "random_lateral_m": 3.0, "random_heading_rad": 0.35}  # DAgger's starts
_TRAINING = frozenset({"tag", "training.epochs", "checkpoint_every", "exams"})
ALLOWED = {"steps": _TRAINING, "labels": _TRAINING | {"data.dataset", "data.sha256"}}
KINDS = ("circuits", "test")


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once (through S5e's own loader)."""
    if name not in ("study_s5e", "study_s5f"):
        return script("study_s5e").script(name)
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s13() -> ModuleType:
    return script("study_s13")


def s11() -> ModuleType:
    return script("study_s11")


def s11b() -> ModuleType:
    return script("study_s11b")


def s5f() -> ModuleType:
    return script("study_s5f")


def seeds() -> tuple[int, ...]:
    return tuple(s11().SEEDS)


# ── counting gradient steps ─────────────────────────────────────────────────────────────────


def batches(frames: int) -> int:
    """b: the gradient steps of one epoch over ``frames`` frames. Example: 1,000 frames in batches
    of 256 give 4 (the last one is smaller)."""
    return -(-frames // BATCH)


def steps_by_round(train_frames: list[int]) -> list[int]:
    """G_r, the gradient steps after every round. Example: rounds of 100, 150 and 200 batches an
    epoch give 3,000, 7,500 and 13,500."""
    return [int(g) for g in EPOCHS_PER_ROUND * np.cumsum([batches(n) for n in train_frames])]


def epochs_for(steps: int, per_epoch: int) -> int:
    """The whole number of epochs whose steps come nearest to ``steps``: 13,500 steps at 100 an
    epoch are 135 epochs."""
    return max(1, round(steps / per_epoch))


def matched_units(by_round: list[int], per_epoch: int, saved_units: list[int]) -> list[int]:
    """The saved epoch nearest to every round's step count (ties: the earlier). Example: rounds at
    3,000 and 7,500 steps, 100 steps an epoch and a checkpoint every 4th epoch give 28 and 76."""
    return [min(saved_units, key=lambda u: (abs(u * per_epoch - g), u)) for g in by_round]


# ── the DAgger runs and the clones' configs ─────────────────────────────────────────────────


def dagger_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """The stored DAgger runs: S11's on one road, S13's on ten."""
    return {
        "one": s11().find_runs(runs_dir)["dagger"],
        "ten": s13().find_runs(runs_dir)["dagger"],
    }


def twin_clones(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """The stored imitation runs of the same studies, whose configs the clones copy."""
    return {
        "one": s11().find_runs(runs_dir)["imitation"],
        "ten": s13().find_runs(runs_dir)["imitation"],
    }


def dagger_frames(path: Path) -> list[int]:
    """The training frames of every round of a DAgger run."""
    rows = RunStore.open(path).read_metrics()
    if [r["unit"] for r in rows] != list(range(1, ROUNDS + 1)):
        raise SystemExit(f"{path.name} does not have {ROUNDS} rounds")
    return [int(r["train_frames"]) for r in rows]


def tracks_of(setting: str) -> list[Track]:
    if setting == "ten":
        return list(script("study_s5e").training_tracks())
    return [Track.from_json(ROOT / "tracks" / "train_loop_01.json")]


def find_dataset(setting: str) -> str | None:
    found = sorted(p.name for p in DATASETS_DIR.glob(f"*-expert-s5f-labels-{setting}"))
    if len(found) > 1:
        raise SystemExit(f"several s5f-labels-{setting} datasets: {found}; keep one")
    return found[0] if found else None


def ensure_dataset(setting: str) -> str:
    """The ``labels`` dataset of one setting: DAgger's starting dataset, then whole expert drives
    from starts like DAgger's. Recorded if missing; its first part is checked to be the original."""
    base = DemoDataset.load(DATASETS_DIR / BASE[setting])
    found = find_dataset(setting)
    if found is None:
        wide = record_expert(
            tracks_of(setting),
            start_fractions=(),
            lateral_offsets=(),
            random_starts=WIDE_STARTS[setting],
            **WIDE,
        )
        wide.meta["dataset_id"] = f"s5f-labels-{setting}-wide"
        about = {**_git_info(), "recipe": {"base": BASE[setting], **WIDE}}
        joined = merge_datasets([base, wide])
        found = save_dataset(joined, DATASETS_DIR, f"s5f-labels-{setting}", provenance=about).name
    data, n = DemoDataset.load(DATASETS_DIR / found), base.n_frames
    if not np.array_equal(data.observation[:n], base.observation):
        raise SystemExit(f"{found} does not begin with {BASE[setting]}")
    return found


def train_frames(dataset: str, val_fraction: float, seed: int) -> int:
    """The frames a clone of this seed trains on: the dataset without its held-back episodes."""
    episode = DemoDataset.load(DATASETS_DIR / dataset).episode
    return len(episode_split(episode, val_fraction, child_rng(make_rng(seed), "split")).train_idx)


def tag_of(setting: str, arm: str, seed: int) -> str:
    return f"s5f2-{setting}-{arm}-s{seed}"


def clone_config(
    twin: dict[str, Any], setting: str, arm: str, seed: int, epochs: int, dataset: str
) -> dict[str, Any]:
    """The stored clone's config, trained for ``epochs`` (and, for ``labels``, on the larger
    dataset). Exams are off: the validation roads choose, and an exam would cost 8 s a time."""
    data = copy.deepcopy(twin)
    if data.get("seed") != seed or data.get("method") != "imitation":
        raise ValueError(f"not imitation seed {seed}: {data.get('method')} {data.get('seed')}")
    data["tag"] = tag_of(setting, arm, seed)
    data["training"]["epochs"] = epochs
    data["checkpoint_every"] = EVERY[arm]
    data["exams"] = False
    if arm == "labels":
        data["data"]["dataset"], data["data"]["sha256"] = dataset, None
    return data


def check_config(twin: dict[str, Any], mine: dict[str, Any], arm: str) -> None:
    extra = s13().changed_keys(twin, mine) - ALLOWED[arm]
    if extra:
        raise ValueError(f"the {arm} config changes more than its training: {sorted(extra)}")


# ── the runs ────────────────────────────────────────────────────────────────────────────────


def _train_job(job: tuple[str, str, dict[str, Any]]) -> str:
    """Train one config, or finish its killed run exactly where it stopped (``nd resume``)."""
    sweep_id, folder, data = job
    runs_dir = Path(folder)
    runs = s5f().study_runs(runs_dir).get(data["tag"], [])
    unfinished = [p for s, p in runs if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config(), runs_dir=runs_dir), store)
    else:
        store = s13().train_from(data, runs_dir, {"sweep": sweep_id, "study": STUDY})
    last = store.read_metrics()[-1]
    return f"{store.path.name}, {last['unit']} epochs, {last['wall_clock_s'] / 60:.1f} min"


def train(runs_dir: Path, workers: int) -> None:
    """Record the two datasets if missing, then make the missing clones."""
    larger = {s: ensure_dataset(s) for s in SETTINGS}
    daggers, twins = dagger_runs(runs_dir), twin_clones(runs_dir)
    found, when = s5f().study_runs(runs_dir), f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = []
    for setting in SETTINGS:
        for arm in ("labels", "steps"):
            for seed in seeds():
                tag = tag_of(setting, arm, seed)
                if any(s == "completed" for s, _ in found.get(tag, [])):
                    continue
                twin = RunStore.open(twins[setting][seed]).read_config()
                frames = dagger_frames(daggers[setting][seed])
                dataset = larger[setting] if arm == "labels" else BASE[setting]
                mine = train_frames(dataset, twin["data"]["val_fraction"], seed)
                epochs = epochs_for(steps_by_round(frames)[-1], batches(mine))
                data = clone_config(twin, setting, arm, seed, epochs, larger[setting])
                check_config(twin, data, arm)
                jobs.append((f"{when}-s5f2-{setting}-{arm}", str(runs_dir), data))
    print(f"{datetime.now():%H:%M:%S} {larger}; {len(jobs)} runs, {workers} workers", flush=True)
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


Key = tuple[str, str, int]  # (setting, arm, seed)


def find_clones(runs_dir: Path) -> dict[Key, Path]:
    """The 40 clones; stops when one is missing or repeated."""
    runs, found, missing = s5f().study_runs(runs_dir), {}, []
    for key in ((s, a, k) for s in SETTINGS for a in ARMS for k in seeds()):
        done = [p for status, p in runs.get(tag_of(*key), []) if status == "completed"]
        if len(done) == 1:
            found[key] = done[0]
        else:
            missing.append(f"{tag_of(*key)} ({len(done)} completed)")
    if missing:
        raise SystemExit(f"missing S5f part 2 runs: {', '.join(missing)}")
    return found


# ── which checkpoints are read ──────────────────────────────────────────────────────────────


def saved_units(path: Path) -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in (path / "checkpoints").glob("unit_*.npz"))


def clone_units(path: Path, by_round: list[int]) -> dict[str, Any]:
    """The epochs of one clone that are validated: ``matched``, one per DAgger round, and ``all``,
    those with every saved epoch up to ``EARLY`` (the untrained network included)."""
    store, units = RunStore.open(path), saved_units(path)
    per_epoch = batches(store.read_meta()["dataset"]["train_frames"])
    matched = matched_units(by_round, per_epoch, units)
    return {
        "per_epoch": per_epoch,
        "matched": matched,
        "all": sorted({*matched, *(u for u in units if u <= EARLY)}),
        "step_error": max(
            abs(u * per_epoch / g - 1) for u, g in zip(matched, by_round, strict=True)
        ),
    }


def all_units(runs_dir: Path) -> dict[Key, dict[str, Any]]:
    """``clone_units`` of every clone, with its folder and its DAgger run's step counts."""
    daggers, out = dagger_runs(runs_dir), {}
    for (setting, arm, seed), path in find_clones(runs_dir).items():
        by_round = steps_by_round(dagger_frames(daggers[setting][seed]))
        made = {"path": path, "by_round": by_round, **clone_units(path, by_round)}
        out[setting, arm, seed] = made
    return out


def _validate_job(job: tuple[str, int]) -> str:
    return s5f()._validate_job(job)


def validate(runs_dir: Path, workers: int) -> None:
    """Drive the clones' checkpoints on the 8 validation roads (skipping what is done)."""
    roads, jobs = val.validation_roads(), []
    for c in all_units(runs_dir).values():
        store = RunStore.open(c["path"])
        for unit in c["all"]:
            if not val.is_current(store.load_selection("validation", unit), roads):
                jobs.append((str(c["path"]), unit))
    s11b()._run(jobs, _validate_job, workers, "checkpoints on 8 validation roads")


def v_of(path: Path, units: list[int]) -> dict[int, float]:
    """V of the named checkpoints from their saved validation drives."""
    store, out = RunStore.open(path), {}
    for unit in units:
        record = store.load_selection("validation", unit)
        if record is None or not val.is_current(record, val.validation_roads()):
            raise SystemExit(f"{path.name} unit {unit} lacks validation drives; run --validate")
        out[unit] = float(record["summary"]["score"])
    return out


def best(v: dict[int, float]) -> int:
    """The validation rule: the highest V, the earliest of equals."""
    return min(v, key=lambda u: (-v[u], u))


def picks_of(c: dict[str, Any]) -> dict[str, Any]:
    """One clone's V at every round, its pick, and its pick among the matched epochs only (the
    untrained network counts there too, as it does for DAgger)."""
    v = v_of(c["path"], c["all"])
    return {
        "V_rounds": [v[0], *(v[u] for u in c["matched"])],
        "V": v,
        "pick": best(v),
        "matched_pick": best({u: v[u] for u in (0, *c["matched"])}),
    }


def _drive_job(job: tuple[str, str, str, int]) -> str:
    return s5f()._drive_job(job)


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Both picks of every clone on the circuits and the test roads, each network once."""
    chosen = []
    for c in all_units(runs_dir).values():
        p = picks_of(c)
        chosen += [(c["path"].name, u) for u in dict.fromkeys((p["pick"], p["matched_pick"]))]
    jobs = [
        (str(runs_dir), kind, run_id, unit)
        for kind in KINDS
        for run_id, unit in chosen
        if again or s5f().load_drives(runs_dir, kind, run_id, unit) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "networks to drive (circuits, test roads)")


# ── reading DAgger ──────────────────────────────────────────────────────────────────────────


def dagger_drives(runs_dir: Path, setting: str, kind: str, run_id: str, unit: int) -> dict:
    """The stored test drives of a DAgger run: S11b's or S13's."""
    if setting == "one":
        return s11b()._saved(runs_dir, kind, run_id, unit)
    return s13()._saved_multi(runs_dir, kind, run_id, unit)


def stored_row(setting: str, seed: int) -> dict[str, Any]:
    """What S11b or S13 published about this DAgger run."""
    name = "S11b" if setting == "one" else "S13"
    file = ROOT / "docs" / "studies" / f"{name}_results.json"
    rows = json.loads(file.read_text(encoding="utf-8"))["per_run"]
    row = next(r for r in rows if r["arm"] == "dagger" and r["seed"] == seed)
    if setting == "one":
        return {"run_id": row["run_id"], **{k: row["valid"][k] for k in ("unit", "V", "Q_test")}}
    multi = row["multi"]
    return {
        "run_id": multi["run_id"],
        "unit": multi["valid"]["unit"],
        "V": multi["valid"]["V"],
        "Q_test": multi["Q_test"],
    }


def read_dagger(
    runs_dir: Path, setting: str, seed: int, path: Path
) -> tuple[dict[str, Any], np.ndarray]:
    """A DAgger run by the validation rule, refused unless pick, V and Q are the published ones."""
    v = v_of(path, list(range(ROUNDS + 1)))
    unit = best(v)
    scores, table = s13().test_scores(
        dagger_drives(runs_dir, setting, "test", path.name, unit),
        dagger_drives(runs_dir, setting, "circuits", path.name, unit),
    )
    old = stored_row(setting, seed)
    if old != {"run_id": path.name, "unit": unit, "V": v[unit], "Q_test": scores["Q_test"]}:
        raise SystemExit(f"{path.name}: its pick, V or Q is not the published one")
    frames = dagger_frames(path)
    row = {
        "run_id": path.name,
        "unit": unit,
        "V_rounds": list(v.values()),
        "train_frames": frames[-1],
        "train_frames_at_pick": frames[max(unit, 1) - 1],
        "steps": steps_by_round(frames)[-1],
        **scores,
    }
    return row, table


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def judge(gains: dict[str, Any], rounds: dict[str, list[float]]) -> dict[str, Any]:
    """D1-D4 of the Brief. ``gains[setting][arm]``: DAgger minus that clone (``contrast``, all
    roads). ``rounds``: on ten roads, the median V of every side after rounds 0 to 10."""

    def verdict(c: dict[str, Any], holds: bool) -> dict[str, Any]:
        return {"holds": holds, "difference": c["estimate"], "sign": c["sign"]}

    one = gains["one"]
    above = [
        r
        for r in range(D4_FROM, ROUNDS + 1)
        if rounds["dagger"][r] > max(rounds[a][r] for a in ARMS)
    ]
    return {
        "D1": verdict(gains["ten"]["steps"], gains["ten"]["steps"]["sign"] > 0),
        "D2": verdict(gains["ten"]["labels"], gains["ten"]["labels"]["sign"] > 0),
        "D3": {
            "holds": all(one[a]["sign"] == 0 for a in ARMS),
            "difference": {a: one[a]["estimate"] for a in ARMS},
            "sign": {a: one[a]["sign"] for a in ARMS},
        },
        "D4": {"holds": len(above) == ROUNDS + 1 - D4_FROM, "rounds_above_both": above},
    }


def pick_failure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rule written before the runs: on ten roads, the ``labels`` clone that lost the most Q
    against its DAgger run (ties: the lowest seed); if none lost, the one with the lowest Q."""
    ten = [r for r in rows if r["setting"] == "ten"]

    def lost(r: dict[str, Any]) -> float:
        return r["dagger"]["Q_test"] - r["labels"]["Q_test"]

    worst = min(ten, key=lambda r: (-lost(r), r["seed"]))
    if lost(worst) <= 0:
        worst = min(ten, key=lambda r: (r["labels"]["Q_test"], r["seed"]))
    return {"seed": worst["seed"], "lost": lost(worst), "lost_any": lost(worst) > 0}


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The picked clone and its DAgger run from the start where the clone got least far, on the
    test road where it got least far (ties: the earliest road, the lowest start)."""
    f = pick_failure(rows)
    row = next(r for r in rows if r["setting"] == "ten" and r["seed"] == f["seed"])
    clone, dag = row["labels"], row["dagger"]
    drives = s5f().saved(runs_dir, "test", clone["run_id"], clone["unit"])
    theirs = dagger_drives(runs_dir, "ten", "test", dag["run_id"], dag["unit"])
    names = s11b().test_roads().names
    means = [s11()._mean_progress(drives[name]) for name in names]
    road = int(np.argmin(means))  # argmin keeps the first of equals
    episodes = drives[names[road]]
    start = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    track = s11b().test_roads().tracks[road]
    replay, expert = script("study_s5d").replay, EXPERTS["expert"]
    return {
        **f,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "road_progress": {
            "labels": means[road],
            "dagger": s11()._mean_progress(theirs[names[road]]),
        },
        "start_index": start,
        "labels": replay(runs_dir / clone["run_id"], clone["unit"], track, start, expert),
        "dagger": replay(runs_dir / dag["run_id"], dag["unit"], track, start, expert),
    }


def lesson_numbers(setting: str) -> dict[str, Any]:
    """How often the expert's answers are hard steering or hard braking in the starting dataset,
    in the laps added for ``labels``, and in the frames the DAgger runs collected."""
    shares = script("study_s5e").shares
    base = DemoDataset.load(DATASETS_DIR / BASE[setting])
    name = find_dataset(setting)
    assert name is not None
    larger = DemoDataset.load(DATASETS_DIR / name)
    study = "s11" if setting == "one" else "s13"
    asked = [
        DemoDataset.load(p).label
        for k in seeds()
        for p in sorted(DATASETS_DIR.glob(f"*-dagger-{study}-dagger-s{k}"))[-1:]
    ]
    return {
        "labels_dataset": name,
        "base": {"frames": base.n_frames, **shares(base.label)},
        "added_laps": {
            "frames": larger.n_frames - base.n_frames,
            **shares(larger.label[base.n_frames :]),
        },
        "dagger_collected": {
            "runs": len(asked),
            "frames_median": float(np.median([len(a) for a in asked])),
            **{
                k: float(np.median([shares(a)[k] for a in asked]))
                for k in ("hard_steering", "hard_braking")
            },
        },
    }


def check_clone(a: Path, b: Path, twin: Path, arm: str) -> int:
    """Clone ``a``'s config differs from the stored clone's only as allowed, and it starts from
    DAgger run ``b``'s network. On ``steps`` epoch 30 is also DAgger's round 1, byte for byte: the
    same frames, batches and steps. Returns how many such round-1 networks were compared."""
    check_config(RunStore.open(twin).read_config(), RunStore.open(a).read_config(), arm)
    if not s13().same_start(a, b):
        raise SystemExit(f"{a.name} does not start from its DAgger run's network")
    if arm != "steps":
        return 0
    if checkpoint_sha256(a, EPOCHS_PER_ROUND) != checkpoint_sha256(b, 1):
        raise SystemExit(f"{a.name}: epoch {EPOCHS_PER_ROUND} is not DAgger's round 1")
    return 1


def read_clone(runs_dir: Path, c: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """One clone's two picks with their test scores; their tables under "pick" and "matched"."""
    store, p = RunStore.open(c["path"]), picks_of(c)
    last = store.read_metrics()[-1]["unit"]
    made: dict[str, Any] = {
        "run_id": c["path"].name,
        "epochs": last,
        "steps": last * c["per_epoch"],
        "step_error": c["step_error"],
        "train_frames": store.read_meta()["dataset"]["train_frames"],
        "chances": len(c["all"]),
        "V_rounds": p["V_rounds"],
        "V_picked": p["V"][p["pick"]],
        "unit": p["pick"],
    }
    tables = {}
    for name, unit in (("pick", p["pick"]), ("matched", p["matched_pick"])):
        drives = [
            s5f().saved(runs_dir, kind, made["run_id"], unit) for kind in ("test", "circuits")
        ]
        scores, tables[name] = s13().test_scores(*drives)
        if name == "pick":
            made |= scores
        else:
            made["matched"] = {"unit": unit, "Q_test": scores["Q_test"]}
    return made, tables


MEASURES = ("unit", "Q_test", "Q_test_gentle", "Q_test_tight", "Q_circuits")
SIDES = ("dagger", *ARMS)


def summary(rows: list[dict[str, Any]], tables: dict[str, list[np.ndarray]]) -> dict[str, Any]:
    """One setting's differences, medians and rounds. ``tables[side]``: a (20, 2) per seed."""
    q = {side: s11().quality(np.stack(t)) for side, t in tables.items()}
    band, paired = script("study_s7").band, script("study_s7").paired

    def gap(a: str, b: str) -> dict[str, Any]:
        return {k: s11().contrast(q[a] - q[b], w) for k, w in s11().BANDS.items()}

    def column(side: str, key: str) -> list[float]:
        return [r[side][key] for r in rows]

    return {
        "dagger_minus": {a: gap("dagger", a) for a in ARMS},
        "dagger_minus_matched": {a: gap("dagger", f"{a}_matched") for a in ARMS},
        "labels_minus_steps": gap("labels", "steps"),
        "dagger_minus_circuits": {
            a: paired(column("dagger", "Q_circuits"), column(a, "Q_circuits"), s11().BOOTSTRAP_SEED)
            for a in ARMS
        },
        "medians": {s: {k: band(column(s, k)) for k in MEASURES} for s in SIDES},
        "training": {s: {k: band(column(s, k)) for k in ("steps", "train_frames")} for s in SIDES},
        "dagger_better_in": {
            a: sum(r["dagger"]["Q_test"] > r[a]["Q_test"] for r in rows) for a in ARMS
        },
        "V_rounds": {
            s: [float(x) for x in np.median(column(s, "V_rounds"), axis=0)] for s in SIDES
        },
        "least_label_ratio": min(
            r["labels"]["train_frames"] / r["dagger"]["train_frames"] for r in rows
        ),
        "largest_step_error": max(r[a]["step_error"] for r in rows for a in ARMS),
    }


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Score both clones and DAgger for every seed, give the verdicts, replay the failure."""
    daggers, twins, clones = dagger_runs(runs_dir), twin_clones(runs_dir), all_units(runs_dir)
    rows: list[dict[str, Any]] = []
    out: dict[str, Any] = {}
    round_one = 0
    for setting in SETTINGS:
        tables: dict[str, list[np.ndarray]] = {}
        for seed in seeds():
            dag, table = read_dagger(runs_dir, setting, seed, daggers[setting][seed])
            tables.setdefault("dagger", []).append(table)
            row: dict[str, Any] = {"setting": setting, "seed": seed, "dagger": dag}
            for arm in ARMS:
                c = clones[setting, arm, seed]
                round_one += check_clone(
                    c["path"], daggers[setting][seed], twins[setting][seed], arm
                )
                row[arm], made = read_clone(runs_dir, c)
                tables.setdefault(arm, []).append(made["pick"])
                tables.setdefault(f"{arm}_matched", []).append(made["matched"])
            rows.append(row)
        out[setting] = summary([r for r in rows if r["setting"] == setting], tables)
        out[setting]["lessons"] = lesson_numbers(setting)
    gains = {s: {a: out[s]["dagger_minus"][a]["all"] for a in ARMS} for s in SETTINGS}
    return {
        "design": {
            "seeds": list(seeds()),
            "base": BASE,
            "wide_drives": WIDE_STARTS,
            "wide_starts": WIDE,
            "early_epochs": EARLY,
        },
        "guards": {
            "dagger_runs_equal_published": len(rows),
            "clones_start_from_daggers_network": len(clones),
            "epoch_30_equals_round_1": round_one,
        },
        "predictions": judge(gains, out["ten"]["V_rounds"]),
        "settings": out,
        "failure": failure(runs_dir, rows),
        "per_run": rows,
    }


def print_results(made: dict[str, Any]) -> None:
    print(f"  guards: {made['guards']}")
    for name, p in made["predictions"].items():
        shown = {k: v for k, v in p.items() if k != "holds"}
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {shown}")
    for setting, s in made["settings"].items():
        for side, m in s["medians"].items():
            t = s["training"][side]
            print(
                f"  {setting} {side:7s}"
                + "".join(f"  {k} {m[k]['median']:.3f}" for k in MEASURES)
                + f"  steps {t['steps']['median']:,.0f}  frames {t['train_frames']['median']:,.0f}"
            )
        gaps = {f"dagger-{a}": s["dagger_minus"][a] for a in ARMS}
        gaps |= {f"dagger-{a} (matched)": s["dagger_minus_matched"][a] for a in ARMS}
        for name, g in {**gaps, "labels-steps": s["labels_minus_steps"]}.items():
            line = "  ".join(
                f"{b} {c['estimate']:+.3f} [{c['ci_seeds'][0]:+.3f}, {c['ci_seeds'][1]:+.3f}]"
                f" ({c['sign']:+d})"
                for b, c in g.items()
            )
            print(f"    {name}: {line}")
        for side, v in s["V_rounds"].items():
            print(f"    V {side:7s} {np.round(v, 2).tolist()}")
        print(
            f"    better {s['dagger_better_in']} labels x{s['least_label_ratio']:.2f}"
            f" step error {s['largest_step_error']:.3f} {s['lessons']}"
        )
    print(f"  failure: {made['failure']}")


# ── the figure ──────────────────────────────────────────────────────────────────────────────

COLOURS = {"dagger": "#2a78d6", "labels": "#d97b29", "steps": "#9a9a9a"}
NAMES = {
    "dagger": "DAgger",
    "labels": "clone, equal steps and labels",
    "steps": "clone, equal steps",
}


def draw_figures(made: dict[str, Any], out: Path = FIGURES_DIR) -> None:
    """Left: V after every round's steps. Right: every seed's Q on the tight test roads."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    f = script("study_s11_figures")
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.0), gridspec_kw={"width_ratios": (1.2, 1)})
    titles = {"one": "Trained on one road", "ten": "Trained on ten roads"}
    for (left, right), setting in zip(axes, SETTINGS, strict=True):
        for side in ("steps", "labels", "dagger"):
            v = made["settings"][setting]["V_rounds"][side]
            left.plot(range(11), v, color=COLOURS[side], lw=2.2, marker="o", ms=4,
                      label=NAMES[side])  # fmt: skip
        left.set_title(f"{titles[setting]}: median V at equal steps", fontsize=11, loc="left")
        left.set_ylabel("V, 8 validation roads")
        left.set_xlabel("gradient steps, counted in DAgger's rounds")
        left.set_ylim(0, 1.03)
        left.set_xticks(range(11))
        left.grid(axis="y", color=f.GRID, linewidth=0.8)
        rows = [r for r in made["per_run"] if r["setting"] == setting]
        for y, side in enumerate(("steps", "labels", "dagger")):
            values = [r[side]["Q_test_tight"] for r in rows]
            spread = 0.4 * (np.arange(len(values)) / (len(values) - 1) - 0.5)
            right.scatter(values, y + spread, s=40, color=COLOURS[side], edgecolor="white", lw=1)
            middle = float(np.median(values))
            right.plot([middle] * 2, [y - 0.34, y + 0.34], color=f.INK, lw=2.2)
            right.text(1.04, y, f"{middle:.2f}", va="center", color=f.INK)
        right.set_yticks(range(3), ["equal steps", "equal steps\nand labels", "DAgger"])
        right.set_xlim(-0.02, 1.03)
        right.set_title("Q on the 20 tight test roads, one dot a seed", fontsize=11, loc="left")
        right.grid(axis="x", color=f.GRID, linewidth=0.8)
        for ax in (left, right):
            ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "S5f_dagger.png", dpi=150)
    plt.close(fig)
    print("figures: S5f_dagger.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the datasets and the clones")
    parser.add_argument("--validate", action="store_true", help="make the validation drives")
    parser.add_argument("--drive", action="store_true", help="make the missing test drives")
    parser.add_argument("--drive-again", action="store_true", help="make every test drive again")
    parser.add_argument("--skip-analysis", action="store_true", help="stop after the steps asked")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figure (matplotlib)")
    parser.add_argument("--only-figures", action="store_true", help="redraw it from the results")
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.only_figures:
        draw_figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8"))["part2"])
        return
    if args.train:
        train(runs_dir, args.workers)
    if args.validate:
        validate(runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.skip_analysis:
        return
    made = analyse(runs_dir)
    s5f().write_part("part2", made)
    print_results(made)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
