"""Study S6c: do Study S6's comparisons hold with 10 seeds? (limitation L7.3)

Run from the repository root:

    uv run python scripts/study_s6c.py --train --only-train --workers 11   # the 40 runs (~2 h)
    uv run python scripts/study_s6c.py --retrain-check                     # S6's run again (~2 min)
    uv run python scripts/study_s6c.py --validate --drive --workers 11     # the picks' drives
    uv run --with matplotlib python scripts/study_s6c.py --figures         # analyse and draw

Design and predictions: docs/studies/S6c.md (written before any S6c run).

Study S6 (scripts/study_s6.py) trained its eight Part B and C arms (N 20, N 100, p 0.005, p 0.1,
sigma 0.02, sigma 0.2, finish_bonus, progress) on seeds 0-4 only, so each comparison with the
default GA rested on 5 pairs. S6c trains seeds 5-9 of those arms, each S6's config of that arm
with that seed (``study_s6.study_config``), tagged as S6 tags them (``s6-<arm>-s<seed>``) but with
``"study": "S6c"``, so that S6's own script still reads exactly its 60 runs. Then it:

1. reads all 100 runs exactly as S6 reads them (``study_s6.run_record``, Part E's re-drives) and
   checks that S6's 60 runs still give every number of ``S6_results.json``, and that S6's
   hypotheses and comparisons computed again on seeds 0-4 are the stored ones;
2. judges S6's rules again with the default GA's seeds 0-9 (S6's rule code, with its pairing
   seeds set to 0-9), and the predictions K1-K4; seeds 5-9 alone are shown as well;
3. beside S6's checkpoint (``best_unit``, the highest training fitness), shows the validation pick
   (ADR-109: the highest V on the 8 validation roads, the earliest among equals, over every saved
   checkpoint) and the quality Q of both picks on the 40 test roads (exploratory).

``--retrain-check`` trains S6's sigma = 0.2 run of seed 0 again for 10 generations with today's
code (into ``runs/.s6c_retrain/``) and compares it with the stored run file by file
(``experiment/reproduce.compare_runs``).

Numbers go to docs/studies/S6c_results.json (the same bytes on every analysis of the same runs and
drives); with --figures the pictures go to docs/studies/figures/S6c_*.png.
"""

import os

# One thread per process, as S6 trained (set before NumPy is imported).
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from collections.abc import Iterator  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.db import run_folders  # noqa: E402
from neurodrive.experiment.exam import exam_track  # noqa: E402
from neurodrive.experiment.reproduce import compare_runs, first_difference  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume, train_ga_run  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S6c_results.json"
S6_RESULTS = ROOT / "docs" / "studies" / "S6_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CACHE = ".s6c_drives"  # test-road drives, under the runs folder
RETRAIN_DIR = ".s6c_retrain"  # the retraining check, under the runs folder

STUDY = "S6c"
OLD_SEEDS = tuple(range(5))  # S6's seeds of the eight arms
NEW_SEEDS = tuple(range(5, 10))  # S6c's
SEEDS = OLD_SEEDS + NEW_SEEDS
RETRAIN = ("s02", 0, 10)  # arm, seed, generations trained again
KEYS = ("best_fitness", "L", "P", "C", "T")  # the per-arm comparisons with the default, as S6's
RULES = ("train", "valid")  # S6's best_unit, and the validation pick


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once: S6's reader, rules and
    statistics, and S11b's test roads, are reused unchanged. It is registered under its name, so
    that worker processes can find its functions (S6's Part E drives run in a pool)."""
    if name == "study_s11":
        return script("study_s11b").s11()
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def s6() -> ModuleType:
    return script("study_s6")


def s11b() -> ModuleType:
    return script("study_s11b")


def new_arms() -> tuple[str, ...]:
    """The eight arms S6 trained on seeds 0-4 only."""
    return (*s6().SWEEP_ARMS, *s6().FITNESS_ARMS)


# ── training ────────────────────────────────────────────────────────────────────────────────


def tag_of(arm: str, seed: int) -> str:
    return f"{s6().ARMS[arm]['tag']}-s{seed}"


def wanted() -> list[tuple[str, int]]:
    """The 40 runs: every one of the eight arms with seeds 5-9, longest arms first (S6's order)."""
    return [(arm, seed) for arm in s6().TRAIN_ORDER if arm in new_arms() for seed in NEW_SEEDS]


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S6c run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def _train_job(job: tuple[str, int, str, str]) -> str:
    """Train (arm, seed) with S6's config, or resume its killed run; then examine its chosen
    checkpoint, as S6 did."""
    arm, seed, sweep_id, runs_dir = job
    unfinished = [
        p for s, p in study_runs(Path(runs_dir)).get(tag_of(arm, seed), []) if s != "completed"
    ]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config()), store)
    else:
        config = s6().study_config(arm, seed)
        meta = {"sweep": sweep_id, "study": STUDY}
        store = train_ga_run(config, runs_dir, extra_meta=meta).store
    s6().ensure_exam(store.path)
    metrics = store.read_metrics()
    print(
        f"{datetime.now():%H:%M:%S} {arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"{metrics[-1]['env_steps_total']:,} steps, {metrics[-1]['wall_clock_s'] / 60:.1f} min",
        flush=True,
    )
    return store.path.name


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs and finish killed ones, several processes side by side (each run
    depends only on its config and seed, so this changes no number, only the clock)."""
    from concurrent.futures import ProcessPoolExecutor

    found = study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = []
    for arm, seed in wanted():
        done = [p for s, p in found.get(tag_of(arm, seed), []) if s == "completed"]
        if done:
            s6().ensure_exam(done[0])
            continue
        jobs.append((arm, seed, f"{when}-s6c-{arm}", str(runs_dir)))
    print(f"{len(jobs)} runs to make with {workers} workers", flush=True)
    if jobs:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_train_job, jobs))


# ── reading the runs ────────────────────────────────────────────────────────────────────────


def find_runs(runs_dir: Path) -> dict[str, Any]:
    """S6's 60 runs (S6's own reader, which insists on exactly its seeds) and S6c's 40, merged:
    {"arms": {arm: {seed: path}}, "s6": [...], "s6c": [...]}. Stops when a run is missing,
    unfinished or repeated."""
    old = s6().find_runs(runs_dir)
    arms = {a: dict(by) for a, by in old["arms"].items()}
    mine = study_runs(runs_dir)
    extra = set(mine) - {tag_of(a, s) for a, s in wanted()}
    if extra:
        raise SystemExit(f"S6c runs with tags outside the study: {sorted(extra)}")
    new = []
    for arm, seed in wanted():
        runs = mine.get(tag_of(arm, seed), [])
        if len(runs) != 1 or runs[0][0] != "completed":
            raise SystemExit(f"S6c needs exactly one completed {tag_of(arm, seed)} (--train)")
        arms[arm][seed] = runs[0][1]
        new.append(runs[0][1])
    return {"arms": arms, "s6": old["all"], "s6c": new}


def attach_drives(records: dict[str, dict[int, dict[str, Any]]], drives: dict[str, Any]) -> None:
    """Part E's numbers into each record, exactly as ``study_s6.analyse`` puts them."""
    for by_seed in records.values():
        for r in by_seed.values():
            d = drives[r["run_id"]]
            line = d["racing_line"]
            r["finished_training_drives"] = d["finished_drives"]
            r["racing_line"] = line
            r["e_in"] = line["e_in"] if line else None
            r["e_wide"] = line["e_wide"] if line else None
            r["e_exit"] = line["e_exit"] if line else None
            r["unseen_start_completion"] = d["unseen_start_completion"]
            r["unseen_start_progress"] = d["unseen_start_progress"]
            r["median_offset_m"] = d["median_offset_m"]
            r["redrive_matches_card"] = d["finished_drives"] == round(10 * r["T"])


def read_records(
    runs_dir: Path, found: dict[str, Any], workers: int
) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, Any]]:
    """Every run's record as S6 makes it, and the expert's Part E drive."""
    records = {
        arm: {seed: s6().run_record(p, arm) for seed, p in sorted(by.items())}
        for arm, by in found["arms"].items()
    }
    drives = s6().drive_all(runs_dir, records, workers)
    attach_drives(records, drives)
    return records, drives["expert"]


def plain(value: Any) -> Any:
    """``value`` as the results file holds it (int keys become strings)."""
    return json.loads(json.dumps(value, sort_keys=True))


def only_seeds(
    records: dict[str, dict[int, dict[str, Any]]], seeds: tuple[int, ...]
) -> dict[str, dict[int, dict[str, Any]]]:
    """The records of the given seeds (arms with seeds 0-9 too, so a rule sees only those)."""
    return {a: {s: r for s, r in by.items() if s in seeds} for a, by in records.items()}


@contextmanager
def pairing(seeds: tuple[int, ...]) -> Iterator[None]:
    """S6's rules pair every Part B and C arm with the default GA's seeds ``SEEDS_B`` (0-4); this
    sets them to ``seeds`` for the duration, so the very same rule code judges other pairs."""
    module = s6()
    before = module.SEEDS_B
    module.SEEDS_B = tuple(seeds)
    try:
        yield
    finally:
        module.SEEDS_B = before


def judged(
    records: dict[str, dict[int, dict[str, Any]]],
    expert_e_in: float,
    seeds: tuple[int, ...],
    found: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """S6's hypotheses, its comparisons with the default and the finish bonus's early-checkpoint
    check on ``records``, every Part B and C arm paired with the default GA's ``seeds`` (and, with
    ``found``, how long the ablations share the default's history). Part A's rules (G1, G2, R1)
    use every seed ``records`` holds for the GA and random search."""
    mine = records
    with pairing(seeds):
        out = {
            "hypotheses": s6().hypotheses(mine, expert_e_in),
            "against_default": s6().against_default(mine),
            "finish_bonus_vs_default_at_first_T1": s6().paired_by_seed(
                s6().values(mine["finish_bonus"], "P"),
                s6().values(mine["ga"], "P_at_first_T1_exam"),
            ),
        }
        if found is not None:
            out["shared_history"] = s6().shared_history(found)
    return plain(out)


def reproduction(
    records: dict[str, dict[int, dict[str, Any]]], expert: dict[str, Any], stored: dict[str, Any]
) -> dict[str, Any]:
    """S6's 60 runs read again against ``S6_results.json``: every record, the expert's drive,
    and S6's hypotheses and comparisons computed again on seeds 0-4. ``same`` only if nothing
    differs (first differences are listed)."""
    differing = []
    compared = 0
    for arm, by in stored["records"].items():
        for seed, old in by.items():
            compared += 1
            found = first_difference(old, plain(records[arm][int(seed)]))
            if found is not None:
                differing.append(f"{arm} seed {seed}: {found[0]}: {found[1]!r} != {found[2]!r}")
    old_seeds = {a: {int(s) for s in by} for a, by in stored["records"].items()}
    old_records = {
        a: {s: r for s, r in by.items() if s in old_seeds[a]} for a, by in records.items()
    }
    again = judged(old_records, expert["racing_line"]["e_in"], OLD_SEEDS)
    parts = {
        "expert": (stored["expert"], plain(expert)),
        "hypotheses": (stored["hypotheses"], again["hypotheses"]),
        "against_default": (stored["against_default"], again["against_default"]),
        "finish_bonus_vs_default_at_first_T1": (
            stored["finish_bonus_vs_default_at_first_T1"],
            again["finish_bonus_vs_default_at_first_T1"],
        ),
    }
    for name, (a, b) in parts.items():
        found = first_difference(a, b)
        if found is not None:
            differing.append(f"{name}: {found[0]}: {found[1]!r} != {found[2]!r}")
    return {
        "records_compared": compared,
        "parts_compared": sorted(parts),
        "differences": differing[:10],
        "differences_total": len(differing),
        "same": not differing,
    }


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def clear_above(c: dict[str, Any]) -> bool:
    """A testable paired difference whose interval lies wholly above 0."""
    return bool(c.get("testable")) and c["ci"][0] > 0


def unclear(c: dict[str, Any]) -> bool:
    """A testable paired difference whose interval holds 0."""
    return bool(c.get("testable")) and c["ci"][0] <= 0 <= c["ci"][1]


def predictions(against: dict[str, Any]) -> dict[str, Any]:
    """K1-K4 (docs/studies/S6c.md), on the comparisons with the default GA over 10 pairs."""
    fit = {a: against[a]["best_fitness"] for a in ("s02", "p01", "n20", "n100")}
    lap = against["finish_bonus"]["L"]
    return {
        "K1": {"holds": clear_above(fit["s02"]), "comparison": "s02 best_fitness"},
        "K2": {"holds": clear_above(fit["p01"]), "comparison": "p01 best_fitness"},
        "K3": {
            "holds": unclear(fit["n20"]) and unclear(fit["n100"]),
            "comparison": "n20 and n100 best_fitness",
        },
        "K4": {"holds": clear_above(lap), "comparison": "finish_bonus L"},
    }


def comparison_table(stored: dict[str, Any], ten: dict[str, Any], fresh: dict[str, Any]) -> list:
    """Every per-arm comparison with the default: S6's 5 pairs, the 10 pairs, seeds 5-9 alone."""

    def cell(c: dict[str, Any]) -> dict[str, Any]:
        if not c.get("testable"):
            return {"testable": False, "n_seeds": c.get("n_seeds", 0)}
        return {
            "testable": True,
            "estimate": c["estimate"],
            "ci": c["ci"],
            "clear": c["clear"],
            "n_seeds": c["n_seeds"],
        }

    rows = []
    for arm, by_key in stored["against_default"].items():
        for key in by_key:
            rows.append(
                {
                    "arm": arm,
                    "key": key,
                    "s6": cell(by_key[key]),
                    "s6c": cell(ten["against_default"][arm][key]),
                    "fresh": cell(fresh["against_default"][arm][key]),
                }
            )
    return rows


def verdict_changes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """How the clear/unclear verdicts moved from 5 to 10 pairs."""
    out = {"stayed_clear": [], "became_clear": [], "became_unclear": [], "stayed_unclear": []}
    for r in rows:
        if not (r["s6"]["testable"] and r["s6c"]["testable"]):
            continue
        before, after = r["s6"]["clear"], r["s6c"]["clear"]
        name = f"{r['arm']} {r['key']}"
        key = ("stayed" if before == after else "became") + ("_clear" if after else "_unclear")
        out[key].append(name)
    return {**out, "counts": {k: len(v) for k, v in out.items()}}


# ── validation picks and test drives (beside S6's rule, exploratory) ────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    """One checkpoint on the 8 validation roads (defined here: a worker finds it by name)."""
    folder, unit = job
    store = RunStore.open(folder)
    record = val.drive_validation(val.policy_of(store, unit), val.validation_roads(), unit)
    store.save_selection("validation", unit, record)
    return f"{store.path.name} u{unit}"


def validate(runs_dir: Path, workers: int) -> None:
    """Every saved checkpoint of all 100 runs on the validation roads (skipping what is done)."""
    roads, jobs = val.validation_roads(), []
    for by in find_runs(runs_dir)["arms"].values():
        for path in by.values():
            store = RunStore.open(path)
            for unit in store.checkpoint_units():
                if not val.is_current(store.load_selection("validation", unit), roads):
                    jobs.append((str(path), unit))
    s11b()._run(jobs, _validate_job, workers, "checkpoints on 8 validation roads")


def validation_pick(v_of: dict[int, float]) -> int:
    """The highest V, among equals the earliest unit (ADR-109). Example: V = {0: 0.2, 4: 0.7,
    9: 0.7, 12: 0.5} picks unit 4."""
    if not v_of:
        raise ValueError("no validated checkpoint")
    top = max(v_of.values())
    return min(u for u, v in v_of.items() if v == top)


def read_picks(path: Path) -> dict[str, Any]:
    """One run's two picks: S6's best_unit and the validation pick, with their V."""
    store = RunStore.open(path)
    roads = val.validation_roads()
    v_of = {}
    for unit in store.checkpoint_units():
        record = store.load_selection("validation", unit)
        if not val.is_current(record, roads):
            raise SystemExit(f"{path.name} unit {unit} lacks validation drives; run --validate")
        v_of[unit] = float(record["summary"]["score"])
    train = s6().choose_checkpoint(store.read_metrics())
    valid = validation_pick(v_of)
    return {
        "run_id": path.name,
        "checkpoints": len(v_of),
        "train": {"unit": train, "V": v_of[train]},
        "valid": {"unit": valid, "V": v_of[valid]},
        "same_pick": train == valid,
    }


def drive_file(runs_dir: Path, run_id: str, unit: int) -> Path:
    return runs_dir / CACHE / "test" / f"{run_id}-u{unit}.json"


def _drive_job(job: tuple[str, str, int]) -> str:
    """Drive one network on the 40 test roads from the exam's 10 starts; save what S11 keeps."""
    folder, run_id, unit = job
    policy_for = val.policy_of(RunStore.open(Path(folder) / run_id), unit)
    roads, drives = s11b().test_roads(), {}
    for track in roads.tracks:
        part, _ = exam_track(track, policy_for, s11b().spec_on("test", track))
        drives[track.name] = [{k: e[k] for k in script("study_s11").KEPT} for e in part.episodes]
    path = drive_file(Path(folder), run_id, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"roads": roads.sha256, "drives": drives}, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path.name


def load_drives(runs_dir: Path, run_id: str, unit: int) -> dict[str, Any] | None:
    path = drive_file(runs_dir, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == s11b().test_roads().sha256 else None


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Both picks of every run on the 40 test roads, each network once."""
    pairs = set()
    for by in find_runs(runs_dir)["arms"].values():
        for path in by.values():
            p = read_picks(path)
            pairs |= {(p["run_id"], p[rule]["unit"]) for rule in RULES}
    jobs = [
        (str(runs_dir), run_id, unit)
        for run_id, unit in sorted(pairs)
        if again or load_drives(runs_dir, run_id, unit) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "networks to drive on the 40 test roads")


def q_of(runs_dir: Path, run_id: str, unit: int) -> float:
    found = load_drives(runs_dir, run_id, unit)
    if found is None:
        raise SystemExit(f"no test drives for {run_id} unit {unit}; run --drive first")
    return s11b().q_all(s11b().table_of(found, s11b().test_roads()))


def pick_records(runs_dir: Path, found: dict[str, Any]) -> dict[str, dict[int, dict[str, Any]]]:
    """Every run's two picks with Q on the test roads."""
    out: dict[str, dict[int, dict[str, Any]]] = {}
    for arm, by in found["arms"].items():
        for seed, path in sorted(by.items()):
            p = read_picks(path)
            for rule in RULES:
                p[rule]["Q"] = q_of(runs_dir, p["run_id"], p[rule]["unit"])
            out.setdefault(arm, {})[seed] = p
    return out


def picks_summary(picks: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """Per arm: Q under both rules (median and IQR), the paired gain of the validation pick, and
    each GA arm against the default GA under both rules (10 pairs)."""
    out: dict[str, Any] = {}
    for arm, by in picks.items():
        q = {rule: {s: r[rule]["Q"] for s, r in by.items()} for rule in RULES}
        out[arm] = {
            **{f"Q_{rule}": s6().band(list(q[rule].values())) for rule in RULES},
            "valid_minus_train": s6().paired_by_seed(q["valid"], q["train"]),
            "same_pick": sum(r["same_pick"] for r in by.values()),
        }
        if arm not in ("ga", "random_search"):
            base = {rule: {s: r[rule]["Q"] for s, r in picks["ga"].items()} for rule in RULES}
            out[arm]["minus_default"] = {
                rule: s6().paired_by_seed(q[rule], base[rule]) for rule in RULES
            }
    return plain(out)


def check_s6(runs_dir: Path, workers: int) -> dict[str, Any]:
    """Only S6's 60 runs, read again and compared with ``S6_results.json`` (works before any
    S6c run exists)."""
    stored = json.loads(S6_RESULTS.read_text(encoding="utf-8"))
    found = s6().find_runs(runs_dir)
    records, expert = read_records(runs_dir, found, workers)
    return reproduction(records, expert, stored)


# ── the retraining check ────────────────────────────────────────────────────────────────────


def retrain_check(runs_dir: Path) -> dict[str, Any]:
    """S6's run of RETRAIN's arm and seed trained again for its first generations with today's
    code (``nd train --config <stored config> --units k``), compared file by file."""
    arm, seed, units = RETRAIN
    stored = s6().find_runs(runs_dir)["arms"][arm][seed]
    out_dir = runs_dir / RETRAIN_DIR
    if out_dir.exists():
        shutil.rmtree(out_dir)  # only this check's own folder
    argv = [sys.executable, "-m", "neurodrive", "train", "--config"]
    argv += [str(stored / "config.yaml"), "--units", str(units), "--runs-dir", str(out_dir)]
    done = subprocess.run(argv, capture_output=True, text=True, check=True, cwd=ROOT)
    made = [p for p in run_folders(out_dir)]
    if len(made) != 1:
        raise SystemExit(f"expected one run in {out_dir}, found {len(made)}:\n{done.stdout}")
    return {"arm": arm, "seed": seed, **compare_runs(stored, made[0]).to_json()}


# ── analysis ────────────────────────────────────────────────────────────────────────────────


def analyse(runs_dir: Path, workers: int) -> dict[str, Any]:
    """Read the 100 runs and compute everything the report states."""
    stored = json.loads(S6_RESULTS.read_text(encoding="utf-8"))
    found = find_runs(runs_dir)
    records, expert = read_records(runs_dir, found, workers)
    same = reproduction(records, expert, stored)
    if not same["same"]:
        print(json.dumps(same, indent=2))
        raise SystemExit("S6's runs no longer give S6's numbers; nothing else is judged")
    e_in = expert["racing_line"]["e_in"]
    ten = judged(records, e_in, SEEDS, found)
    fresh = judged(only_seeds(records, NEW_SEEDS), e_in, NEW_SEEDS)
    rows = comparison_table(stored, ten, fresh)
    picks = pick_records(runs_dir, found)
    summary = {
        arm: {
            **{k: s6().band([r[k] for r in by.values()]) for k in s6().SUMMARY_KEYS},
            "T1_seeds": sum(r["T"] == 1.0 for r in by.values()),
            "n_seeds": len(by),
        }
        for arm, by in records.items()
    }
    retrain_file = runs_dir / RETRAIN_DIR / "comparison.json"
    retrain = None
    if retrain_file.is_file():
        retrain = json.loads(retrain_file.read_text(encoding="utf-8"))
    return plain(
        {
            "design": {
                "study": STUDY,
                "arms": list(new_arms()),
                "old_seeds": list(OLD_SEEDS),
                "new_seeds": list(NEW_SEEDS),
                "budget_env_steps": s6().BUDGET_STEPS,
                "bootstrap_seed": s6().BOOTSTRAP_SEED,
                "keys": list(KEYS),
                "rules": {"train": "best_unit (S6)", "valid": "highest V, earliest (ADR-109)"},
            },
            "run_ids": {
                a: {str(s): p.name for s, p in by.items() if s in NEW_SEEDS}
                for a, by in found["arms"].items()
                if a in new_arms()
            },
            "reproduction": same,
            "retrain_check": retrain,
            "records": {a: {str(s): r for s, r in by.items()} for a, by in records.items()},
            "summary": summary,
            "ten_pairs": ten,
            "fresh_seeds": fresh,
            "comparisons": rows,
            "verdict_changes": verdict_changes(rows),
            "predictions": predictions(ten["against_default"]),
            "picks": {a: {str(s): r for s, r in by.items()} for a, by in picks.items()},
            "picks_summary": picks_summary(picks),
        }
    )


def _cell(c: dict[str, Any]) -> str:
    if not c["testable"]:
        return "not testable"
    lo, hi = c["ci"]
    return f"{c['estimate']:+.3f} [{lo:+.3f}, {hi:+.3f}]{' clear' if c['clear'] else ''}"


def print_results(made: dict[str, Any]) -> None:
    print("reproduction:", {k: made["reproduction"][k] for k in ("records_compared", "same")})
    print("retrain check:", made["retrain_check"] and made["retrain_check"]["same"])
    print(f"  {'comparison':24s} {'S6 (5 pairs)':>34s} {'S6c (10 pairs)':>34s} {'seeds 5-9':>34s}")
    for r in made["comparisons"]:
        cells = [_cell(r[k]) for k in ("s6", "s6c", "fresh")]
        print(f"  {r['arm'] + ' ' + r['key']:24s} " + " ".join(f"{c:>34s}" for c in cells))
    print("verdict changes:", made["verdict_changes"]["counts"])
    for name, k in made["predictions"].items():
        print(f"  {name}: holds={k['holds']} ({k['comparison']})")
    for name, h in made["ten_pairs"]["hypotheses"].items():
        print(f"  S6 {name} with 10 pairs: supported={h['supported']}")
    print("validation pick, Q on the 40 test roads (median):")
    for arm, s in made["picks_summary"].items():
        print(
            f"  {arm:14s} train {s['Q_train']['median']:.3f}  valid {s['Q_valid']['median']:.3f}"
            f"  same pick {s['same_pick']}"
        )


def draw_figures(made: dict[str, Any]) -> None:
    spec = importlib.util.spec_from_file_location(
        "study_s6c_figures", Path(__file__).with_name("study_s6c_figures.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.draw(made, FIGURES_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the 40 missing runs first")
    parser.add_argument("--only-train", action="store_true", help="stop after training")
    parser.add_argument("--retrain-check", action="store_true", help="train S6's run again")
    parser.add_argument("--check-s6", action="store_true", help="only S6's runs against S6")
    parser.add_argument("--validate", action="store_true", help="validation drives")
    parser.add_argument("--drive", action="store_true", help="both picks on the test roads")
    parser.add_argument("--drive-again", action="store_true", help="drive every pick again")
    parser.add_argument("--only-drive", action="store_true", help="stop after the drives")
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the results")
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    if args.only_figures:
        draw_figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    if args.train:
        train(runs_dir, args.workers)
        if args.only_train:
            return
    if args.check_s6:
        out = check_s6(runs_dir, args.workers)
        print("S6's runs against S6_results.json:", json.dumps(out))
        return
    if args.retrain_check:
        out = retrain_check(runs_dir)
        path = runs_dir / RETRAIN_DIR / "comparison.json"
        path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("retrain check:", json.dumps(out))
    if args.validate:
        validate(runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.only_drive:
        return
    made = analyse(runs_dir, args.workers)
    RESULTS_FILE.write_text(json.dumps(made, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
