"""Study S2e: how much does the heading-error input help, and is it a fair input?

Run from the repository root:

    uv run python scripts/study_s2e.py --train --workers 11       # the 30 blind runs
    uv run python scripts/study_s2e.py --validate --workers 11    # their validation drives
    uv run python scripts/study_s2e.py --drive --workers 11       # test drives, then analyse
    uv run python scripts/study_s2e.py                            # only analyse
    uv run --with matplotlib python scripts/study_s2e.py --only-figures

Design and predictions: limitation L2.1's Brief and docs/studies/S2e.md, written before any run.

**Arms.** Imitation, the GA and PPO of Study S11, seeds 20-29, on one road, ``train_loop_01``,
each trained again **blind to the heading error** (observation entry o7): a run's config is its
*twin*'s own ``config.yaml`` (S11's run of the same method and seed) with
``network.blind_inputs: [heading_error]`` added and, for the GA (S8a trained to 40 M), the 10 M
budget. The learner zeroes the 16 weights from o7 into the first hidden layer of its first network
and keeps them at exactly 0 (ADR-111), so a blind run starts from its twin's network minus those 16
weights (checked), and its output can never depend on o7. PPO's critic still sees all 7 inputs.

**The pick.** The validation rule (ADR-109) for both twins: the twin's pick is S11b's; S11's
training rule's pick of the blind run is reported beside it. No checkpoint past 10 M of experience
X = car-steps + demonstration frames is read.

**The tests.** The 40 test roads (S11's Q, a road and its mirror image averaged first), the 23
circuits (5 centred starts, 1 lap) and S11's 40 roads, as in S11b and S13. The gain of seed k is
Delta_k = Q(blind run k) - Q(twin k): negative means the hint helped; clear when S11's two bootstrap
intervals (seeds; seeds and roads) exclude 0 on the same side.

Numbers go to docs/studies/S2e_results.json, pictures to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.nn.blind import blinded  # noqa: E402
from neurodrive.env.generate import tightest_radius  # noqa: E402
from neurodrive.env.sensors import OBSERVATION_NAMES, RAY_RANGE  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.exam import exam_track  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.explain.sensitivity import sensitivity  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S2e_results.json"
S11B_RESULTS = ROOT / "docs" / "studies" / "S11b_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CACHE = ".s2e_drives"  # under the runs folder
KINDS = ("test", "circuits", "s11_roads")

STUDY = "S2e"
BUDGET = 10_000_000  # X, as in S10, S11, S11b and S13
ARMS = ("imitation", "ga", "ppo")  # one per kind of feedback: labels, an episode score, a reward
BLIND = "heading_error"
HEADING = OBSERVATION_NAMES.index(BLIND)  # 6, o7
H1_AT_LEAST, H1_RATIO, H2_FLOOR = 8, 2.0, -0.10
# What an S2e config may change from its twin's (dotted keys). Anything else is refused.
ALLOWED = frozenset({"tag", "network.blind_inputs", "budget.env_steps"})
FPS = 30


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once: S13's config check, trainers,
    scores and contrasts, and through it S11b's reader, drives and replay and S11's statistics."""
    if name != "study_s13":
        return script("study_s13").script(name)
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


# ── the configs ─────────────────────────────────────────────────────────────────────────────


def tag_of(arm: str, seed: int) -> str:
    return f"s2e-{arm}-s{seed}"


def s2e_config(twin: dict[str, Any], arm: str, seed: int) -> dict[str, Any]:
    """The blind config of ``arm`` and ``seed``: the twin's resolved config with the heading error
    made blind (and the 10 M budget where the config has a budget), nothing else."""
    data = copy.deepcopy(twin)
    if data.get("seed") != seed or data.get("method") != arm:
        got = f"{data.get('method')} seed {data.get('seed')}"
        raise ValueError(f"the twin of {arm} seed {seed} is {got}")
    data["tag"] = tag_of(arm, seed)
    data["network"]["blind_inputs"] = [BLIND]
    if isinstance(data.get("budget"), dict):
        data["budget"]["env_steps"] = BUDGET
    return data


def check_config(twin: dict[str, Any], mine: dict[str, Any]) -> None:
    """Refuse an S2e config that changes anything but the blind input, the budget and the tag, or
    that does not make the heading error blind."""
    extra = s13().changed_keys(twin, mine) - ALLOWED
    if extra:
        raise ValueError(f"the S2e config changes more than the blind input: {sorted(extra)}")
    if mine["network"].get("blind_inputs") != [BLIND]:
        raise ValueError(f"the S2e config must be blind to {BLIND} only")


# ── training ────────────────────────────────────────────────────────────────────────────────


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S2e run folder in ``runs_dir`` by tag: [(status, path), ...]."""
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in s13().run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == STUDY:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def _train_job(job: tuple[str, int, str, str, dict[str, Any]]) -> str:
    """Train (arm, seed), or finish its killed run exactly where it stopped (``nd resume``)."""
    arm, seed, sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in study_runs(runs_dir).get(tag_of(arm, seed), []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config(), runs_dir=runs_dir), store)
    else:
        store = s13().train_from(data, runs_dir, {"sweep": sweep_id, "study": STUDY})
    metrics = store.read_metrics()
    last = metrics[-1]
    return (
        f"{arm} seed {seed}: {store.path.name}, {len(metrics)} units, "
        f"E {last['env_steps_total']:,}, {last['wall_clock_s'] / 60:.1f} min training"
    )


LONGEST_FIRST = ("ppo", "ga", "imitation")


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs (and finish killed ones), several processes side by side, the longest
    first. A run depends only on its config and seed, so this changes no number, only clocks."""
    twins, found = s11().find_runs(runs_dir), study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = []
    for arm in LONGEST_FIRST:
        for seed in s11().SEEDS:
            if any(s == "completed" for s, _ in found.get(tag_of(arm, seed), [])):
                continue
            twin = RunStore.open(twins[arm][seed]).read_config()
            data = s2e_config(twin, arm, seed)
            check_config(twin, data)
            jobs.append((arm, seed, f"{when}-s2e-{arm}", str(runs_dir), data))
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs, {workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): f"{job[0]} seed {job[1]}" for job in jobs}
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} runs failed; run --train again to finish them")
    print(f"{datetime.now():%H:%M:%S} training done", flush=True)


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run folder}} of the 30 S2e runs; stops when one is missing or unfinished."""
    found: dict[str, dict[int, Path]] = {arm: {} for arm in ARMS}
    for tag, runs in study_runs(runs_dir).items():
        for arm in ARMS:
            prefix = f"s2e-{arm}-s"
            if tag.startswith(prefix) and tag[len(prefix) :].isdigit():
                done = [p for s, p in runs if s == "completed"]
                if len(done) != 1:
                    raise SystemExit(f"{tag}: {len(done)} completed runs; finish it (--train)")
                found[arm][int(tag[len(prefix) :])] = done[0]
    missing = [f"{a} seed {s}" for a, by in found.items() for s in s11().SEEDS if s not in by]
    if missing:
        raise SystemExit(f"missing S2e runs: {', '.join(missing)}")
    return found


def twin_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run folder}} of the twins that see: S11's runs of the three methods."""
    found = s11().find_runs(runs_dir)
    return {arm: found[arm] for arm in ARMS}


# ── reading a run ───────────────────────────────────────────────────────────────────────────


def first_lap(points: list[dict[str, Any]], arm: str) -> float:
    """The cost of a run's first lap: the experience X at its first examined checkpoint that
    finishes all 10 exam starts on the loop, or for imitation (whose X is always its dataset) that
    checkpoint's epoch; infinity ("more than the budget") when none. Example: (X, T) = (2 M, 0.7),
    (4 M, 0.9), (6 M, 1.0) give 6 M."""
    key = "unit" if arm == "imitation" else "X"
    return next((float(p[key]) for p in points if p["T"] >= 1.0), math.inf)


def training_lap(points: list[dict[str, Any]]) -> float | None:
    """The fastest of the exam's median best lap times on the loop among the checkpoints that
    finish every start, or None when none does."""
    laps = [float(p["L"]) for p in points if p["T"] >= 1.0 and p["L"] is not None]
    return min(laps) if laps else None


def read_side(arm: str, seed: int, path: Path) -> dict[str, Any]:
    """One run (blind or twin) as S11b reads it, plus its first lap and its training lap.
    Needs every checkpoint's validation drives (--validate)."""
    store = RunStore.open(path)
    r = s11b().read_run(arm, seed, path)
    points = s11b().points_of(store)
    return {
        "run_id": path.name,
        "checkpoints": r["checkpoints"],
        "valid": {"unit": r["valid"]["unit"], "V": r["valid"]["V"], "T": r["valid"]["T"]},
        "train": {"unit": r["train"]["unit"], "V": r["train"]["V"], "T": r["train"]["T"]},
        "laps": any(p["T"] >= 1.0 for p in points),
        "first_lap": first_lap(points, arm),
        "training_lap_s": training_lap(points),
        "tie_training": r["tie_training"],
        "tie_validation": r["tie_validation"],
        "same_pick": r["same_pick"],
        "selection_steps": r["selection_steps"],
        "Q_loop": s13().loop_progress(store, r["valid"]["unit"]),
        "Q_exam_heldout": r["valid"]["Q_exam_heldout"],
        "training_min": points[-1]["wall_s"] / 60,
    }


# ── validation drives ───────────────────────────────────────────────────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    """One checkpoint on the 8 validation roads (S11b's job). Defined here, not borrowed: a worker
    process can only find a function of this script, which it imports by name."""
    folder, unit = job
    store = RunStore.open(folder)
    roads = val.validation_roads()
    if not val.is_current(store.load_selection("validation", unit), roads):
        record = val.drive_validation(val.policy_of(store, unit), roads, unit)
        store.save_selection("validation", unit, record)
    return f"{store.path.name} u{unit}"


def validate(runs_dir: Path, workers: int) -> None:
    """Drive every checkpoint within 10 M of every S2e run on the 8 validation roads (skipping
    what is done). The twins' drives are S11b's."""
    roads = val.validation_roads()
    jobs = []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            store = RunStore.open(path)
            for p in s11b().points_of(store):
                if not val.is_current(store.load_selection("validation", p["unit"]), roads):
                    jobs.append((str(path), p["unit"]))
    s11b()._run(jobs, _validate_job, workers, "checkpoints on 8 validation roads")


# ── test drives ─────────────────────────────────────────────────────────────────────────────


def drive_file(runs_dir: Path, kind: str, run_id: str, unit: int) -> Path:
    return runs_dir / CACHE / kind / f"{run_id}-u{unit}.json"


def _drive_job(job: tuple[str, str, str, int]) -> str:
    """Drive one network on every road of one kind and save what S11 keeps of each drive."""
    folder, kind, run_id, unit = job
    store = RunStore.open(Path(folder) / run_id)
    policy_for = val.policy_of(store, unit)
    roads = s11b().road_set(kind)
    drives = {}
    for track in roads.tracks:
        part, _ = exam_track(track, policy_for, s11b().spec_on(kind, track))
        drives[track.name] = [{k: e[k] for k in s11().KEPT} for e in part.episodes]
    path = drive_file(Path(folder), kind, run_id, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"roads": roads.sha256, "drives": drives}, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path.name


def load_drives(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any] | None:
    """An S2e run's saved drives of one kind, or None when there are none for today's roads."""
    path = drive_file(runs_dir, kind, run_id, unit)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == s11b().road_set(kind).sha256 else None


def _saved_blind(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any]:
    found = load_drives(runs_dir, kind, run_id, unit)
    if found is None:
        raise SystemExit(f"no {kind} drives for {run_id} unit {unit}; run --drive first")
    return found


def wanted(runs_dir: Path) -> dict[str, list[tuple[str, int]]]:
    """Both picks of every S2e run on the test roads and the circuits, the validation pick on
    S11's roads."""
    out: dict[str, list[tuple[str, int]]] = {kind: [] for kind in KINDS}
    for arm, by in find_runs(runs_dir).items():
        for seed, path in by.items():
            r = s11b().read_run(arm, seed, path)
            picks = [r["valid"]["unit"], r["train"]["unit"]]
            out["test"] += [(path.name, u) for u in picks]
            out["circuits"] += [(path.name, u) for u in picks]
            out["s11_roads"].append((path.name, r["valid"]["unit"]))
    return {kind: list(dict.fromkeys(pairs)) for kind, pairs in out.items()}


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Make the missing drives (``again``: all of them), the circuits first."""
    jobs = [
        (str(runs_dir), kind, run_id, unit)
        for kind, pairs in sorted(wanted(runs_dir).items(), key=lambda kv: kv[0] != "circuits")
        for run_id, unit in pairs
        if again or load_drives(runs_dir, kind, run_id, unit) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "networks to drive (test roads, circuits, S11's roads)")


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def finite(x: float) -> float | None:
    """JSON has no infinity: a run that never lapped is written as None ("more than 10 M")."""
    return None if math.isinf(x) else x


def judge(stats: dict[str, dict[str, Any]], order: dict[str, Any]) -> dict[str, Any]:
    """H1-H4 of the Brief from each arm's gains and first laps (``stats``) and imitation's
    unpaired contrasts with the GA and PPO, both blind (``order``)."""
    h1 = {}
    for arm in ARMS:
        a = stats[arm]
        blind, seeing = (float(np.median(a["first_lap_raw"][s])) for s in ("blind", "with"))
        h1[arm] = {
            "laps": a["laps"]["blind"],
            "median_first_lap_blind": finite(blind),
            "median_first_lap_with": finite(seeing),
            "limit": H1_RATIO * seeing,
            "holds": a["laps"]["blind"] >= H1_AT_LEAST and blind <= H1_RATIO * seeing,
        }
    gain = {a: stats[a]["delta_test"]["all"] for a in ARMS}
    ahead = {a: order["imitation_vs_blind"][a]["sign"] for a in ("ga", "ppo")}
    return {
        "H1": {"holds": all(v["holds"] for v in h1.values()), "per_method": h1},
        "H2": {
            "holds": gain["imitation"]["estimate"] >= H2_FLOOR,
            "imitation_gain": gain["imitation"]["estimate"],
            "floor": H2_FLOOR,
        },
        "H3": {
            "holds": gain["ppo"]["estimate"] < gain["imitation"]["estimate"]
            and gain["ppo"]["sign"] < 0,
            "ppo_gain": gain["ppo"]["estimate"],
            "ppo_sign": gain["ppo"]["sign"],
            "imitation_gain": gain["imitation"]["estimate"],
        },
        "H4": {"holds": all(s > 0 for s in ahead.values()), "imitation_clearly_ahead": ahead},
    }


def arm_summary(rows: list[dict[str, Any]], t: dict[str, np.ndarray]) -> dict[str, Any]:
    """One arm's numbers. ``t``: (seeds, 20, 2) test tables of the blind validation pick
    (``blind``), its training-rule pick (``blind_train``) and the twin's validation pick
    (``with``), and S11's roads for both validation picks (``blind_s11``, ``with_s11``)."""
    s7, band, quality, bands = script("study_s7"), s11().band, s11().quality, s11().BANDS
    seed = s11().BOOTSTRAP_SEED
    d = quality(t["blind"]) - quality(t["with"])
    d11 = quality(t["blind_s11"]) - quality(t["with_s11"])
    rule = quality(t["blind_train"]) - quality(t["blind"])

    def paired(key: str) -> dict[str, Any]:
        return s7.paired([r["blind"][key] for r in rows], [r["with"][key] for r in rows], seed)

    def both(key: str) -> dict[str, Any]:
        return {s: band([r[s][key] for r in rows]) for s in ("blind", "with")}

    raw = {s: [r[s]["first_lap"] for r in rows] for s in ("blind", "with")}
    laps = {s: [r[s]["training_lap_s"] for r in rows] for s in ("blind", "with")}
    return {
        "delta_test": {b: s11().contrast(d, w) for b, w in bands.items()},
        "delta_s11_roads": s11().contrast(d11, bands["all"]),
        "delta_circuits": paired("Q_circuits"),
        "delta_exam_heldout": paired("Q_exam_heldout"),
        "delta_loop": paired("Q_loop"),
        "training_pick_minus_validation_pick": s11().contrast(rule, bands["all"]),
        **{key: both(key) for key in ("Q_test", "Q_test_gentle", "Q_test_tight", "Q_circuits")},
        "Q_loop": both("Q_loop"),
        "abs_M": {
            s: s13().one_sidedness([r[s]["M_test"] for r in rows]) for s in ("blind", "with")
        },
        "laps": {s: sum(r[s]["laps"] for r in rows) for s in ("blind", "with")},
        "first_lap_unit": "epoch" if rows[0]["arm"] == "imitation" else "X",
        "first_lap_raw": raw,  # removed before writing (infinities)
        "first_lap": {s: [finite(x) for x in raw[s]] for s in raw},
        "first_lap_median": {s: finite(float(np.median(raw[s]))) for s in raw},
        "training_lap_s": laps,
        "training_lap_s_median": {
            s: (float(np.median([x for x in v if x is not None])) if any(v) else None)
            for s, v in laps.items()
        },
        "ties_blind": {
            k: sum(r["blind"][f"tie_{k}"] for r in rows if r["blind"]["laps"])
            for k in ("training", "validation")
        },
        "same_pick_blind": sum(r["blind"]["same_pick"] for r in rows),
        "training_min": both("training_min"),
    }


def order_of(
    rows: list[dict[str, Any]], tables: dict[str, dict[str, np.ndarray]]
) -> dict[str, Any]:
    """Each arm's median Q on the 40 test roads blind and seeing, its place, and imitation's
    unpaired contrast with the GA and PPO on each side (H4 reads ``blind``)."""
    quality, w = s11().quality, s11().BANDS["all"]
    out: dict[str, Any] = {}
    for side in ("blind", "with"):
        med = {
            a: float(np.median([r[side]["Q_test"] for r in rows if r["arm"] == a])) for a in ARMS
        }
        ranked = sorted(med, key=lambda a: -med[a])
        out[f"median_{side}"] = med
        out[f"place_{side}"] = {a: ranked.index(a) + 1 for a in med}
        out[f"imitation_vs_{side}"] = {
            a: s11().contrast(quality(tables["imitation"][side]), w, quality(tables[a][side]))
            for a in ("ga", "ppo")
        }
    return out


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rule written before the runs: the blind run whose validation pick lost the most test Q
    against its twin (ties: the lowest seed, then imitation, GA, PPO); if none lost, the blind
    pick with the lowest tight Q."""
    place = {a: i for i, a in enumerate(ARMS)}
    worst = min(rows, key=lambda r: (-r["lost"], r["seed"], place[r["arm"]]))
    if worst["lost"] <= 0:
        worst = min(rows, key=lambda r: (r["blind"]["Q_test_tight"], r["seed"], place[r["arm"]]))
    return {
        "arm": worst["arm"],
        "seed": worst["seed"],
        "lost": worst["lost"],
        "lost_any": worst["lost"] > 0,
        "blind": {"run_id": worst["blind"]["run_id"], "unit": worst["blind"]["valid"]["unit"]},
        "with": {"run_id": worst["with"]["run_id"], "unit": worst["with"]["valid"]["unit"]},
    }


def last_second(runs_dir: Path, blind: dict[str, Any], twin: dict[str, Any], track: Any,
                start: int) -> dict[str, Any]:  # fmt: skip
    """The blind car's last second on one start: its rays (m) and the heading error it could not
    see (degrees), and the twin's sensitivity of steer to the heading error in those same states
    (the Network view's "what it reacts to"), beside the blind network's own (0 by its weights)."""
    b_net = RunStore.open(runs_dir / blind["run_id"]).load_checkpoint(blind["unit"])
    t_net = RunStore.open(runs_dir / twin["run_id"]).load_checkpoint(twin["unit"])
    d = script("study_s9").labelled_drive(
        s11b().network_policy(b_net), track, start, s11().starts_on(track)
    )
    n = d["steps"]
    obs = d["observation"][max(0, n - FPS) : n]
    twin_s = [float(sensitivity(t_net, o)[0, HEADING]) for o in obs]
    blind_s = [float(sensitivity(b_net, o)[0, HEADING]) for o in obs]
    return {
        "rays_m_mean": [round(float(v), 2) for v in obs[:, :5].mean(axis=0) * RAY_RANGE],
        "rays_m_last": [round(float(v), 2) for v in obs[-1, :5] * RAY_RANGE],
        "heading_error_deg_first": round(float(obs[0, HEADING] * 180.0), 1),
        "heading_error_deg_last": round(float(obs[-1, HEADING] * 180.0), 1),
        "twin_steer_per_heading_error": round(float(np.mean(twin_s)), 3),
        "blind_steer_per_heading_error": round(float(np.max(np.abs(blind_s))), 12),
    }


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Both twins from the start where the blind pick got least far, on the test road where it got
    least far (ties: the earliest road, the lowest start)."""
    f = pick_failure(rows)
    b, w = f["blind"], f["with"]
    drives = _saved_blind(runs_dir, "test", b["run_id"], b["unit"])
    names = s11b().test_roads().names
    means = [s11()._mean_progress(drives[n]) for n in names]
    road = int(np.argmin(means))  # argmin keeps the first of equals
    episodes = drives[names[road]]
    start = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    track = s11b().test_roads().tracks[road]
    twin = s11b()._saved(runs_dir, "test", w["run_id"], w["unit"])
    return {
        **f,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "road_progress_blind": means[road],
        "road_progress_with": s11()._mean_progress(twin[names[road]]),
        "start_index": start,
        "blind_replay": s11b().replay(runs_dir / b["run_id"], b["unit"], track, start),
        "with_replay": s11b().replay(runs_dir / w["run_id"], w["unit"], track, start),
        "blind_last_second": last_second(runs_dir, b, w, track, start),
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def blind_everywhere(path: Path) -> int:
    """How many checkpoints of a blind run there are, after checking that every one holds exactly
    0 in every weight from the heading error (stops otherwise)."""
    store = RunStore.open(path)
    files = sorted((path / "checkpoints").glob("unit_*.npz"))
    for f in files:
        net = store.load_checkpoint(int(f.stem.split("_")[1]))
        if np.any(net.weights[0][:, HEADING] != 0.0):
            raise SystemExit(f"{path.name} {f.name}: a heading-error weight is not 0")
    return len(files)


def same_start(blind: Path, twin: Path) -> bool:
    """Whether a blind run starts from its twin's first network with the heading error's weights
    zeroed: the unit-0 checkpoints compared number for number."""
    mine = RunStore.open(blind).load_checkpoint(0).flatten()
    theirs = blinded(RunStore.open(twin).load_checkpoint(0), [HEADING]).flatten()
    return bool(np.array_equal(mine, theirs))


def guards(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Before any new number is trusted: the twins' picks and their test Q are S11b's stored ones;
    every blind run starts from its twin's network minus the 16 weights; every checkpoint of every
    blind run holds 0 in them; every blind config differs from its twin's only as allowed."""
    stored = json.loads(S11B_RESULTS.read_text(encoding="utf-8"))["per_run"]
    by = {(r["arm"], r["seed"]): r["valid"] for r in stored}
    checkpoints = 0
    for r in rows:
        old, seeing, blind = by[r["arm"], r["seed"]], r["with"], r["blind"]
        if seeing["valid"]["unit"] != old["unit"] or seeing["Q_test"] != old["Q_test"]:
            raise SystemExit(f"{seeing['run_id']}: the twin's pick differs from S11b's")
        a, b = runs_dir / blind["run_id"], runs_dir / seeing["run_id"]
        if not same_start(a, b):
            raise SystemExit(f"{r['arm']} seed {r['seed']}: the blind run starts elsewhere")
        checkpoints += blind_everywhere(a)
        check_config(RunStore.open(b).read_config(), RunStore.open(a).read_config())
    n = len(rows)
    return {
        "twin_picks_equal_s11b": n,
        "blind_starts_equal_twin_minus_16": n,
        "blind_checkpoints_all_zero": checkpoints,
        "configs_only_blind": n,
    }


TABLE_KEYS = ("blind", "blind_train", "with", "blind_s11", "with_s11")


def score_pair(
    runs_dir: Path, arm: str, seed: int, b_path: Path, w_path: Path
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The row of one pair of twins and its five per-road tables (``TABLE_KEYS``)."""
    b, w = read_side(arm, seed, b_path), read_side(arm, seed, w_path)
    bid, wid = b["run_id"], w["run_id"]
    bu, tu, wu = b["valid"]["unit"], b["train"]["unit"], w["valid"]["unit"]
    b_scores, b_t = s13().test_scores(
        _saved_blind(runs_dir, "test", bid, bu), _saved_blind(runs_dir, "circuits", bid, bu)
    )
    t_scores, t_t = s13().test_scores(
        _saved_blind(runs_dir, "test", bid, tu), _saved_blind(runs_dir, "circuits", bid, tu)
    )
    w_scores, w_t = s13().test_scores(
        s11b()._saved(runs_dir, "test", wid, wu), s11b()._saved(runs_dir, "circuits", wid, wu)
    )
    b11 = s11b().table_of(_saved_blind(runs_dir, "s11_roads", bid, bu), s11b().s11_roads())
    w11 = s11b().table_of(s11b()._saved(runs_dir, "s11_roads", wid, wu), s11b().s11_roads())
    b |= b_scores | {"Q_s11": s11b().q_all(b11)}
    b["train"] |= t_scores
    w |= w_scores | {"Q_s11": s11b().q_all(w11)}
    row = {"arm": arm, "seed": seed, "blind": b, "with": w, "lost": w["Q_test"] - b["Q_test"]}
    return row, dict(zip(TABLE_KEYS, (b_t, t_t, w_t, b11, w11), strict=True))


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Score both twins of every seed, give the verdicts, replay the failure, write the file."""
    blind_runs, twins = find_runs(runs_dir), twin_runs(runs_dir)
    rows: list[dict[str, Any]] = []
    tables: dict[str, dict[str, np.ndarray]] = {}
    for arm in ARMS:
        per: dict[str, list[np.ndarray]] = {k: [] for k in TABLE_KEYS}
        for seed in s11().SEEDS:  # twins matched by their seed, never by position
            row, t = score_pair(runs_dir, arm, seed, blind_runs[arm][seed], twins[arm][seed])
            rows.append(row)
            for k in TABLE_KEYS:
                per[k].append(t[k])
        tables[arm] = {k: np.stack(v) for k, v in per.items()}
    guard = guards(runs_dir, rows)
    stats = {a: arm_summary([r for r in rows if r["arm"] == a], tables[a]) for a in ARMS}
    order = order_of(rows, tables)
    predictions = judge(stats, order)
    for a in stats.values():
        del a["first_lap_raw"]
    made = {
        "study": STUDY,
        "design": {
            "seeds": list(s11().SEEDS),
            "budget_x": BUDGET,
            "blind_input": BLIND,
            "blind_weights": 16,
            "training_track": "train_loop_01",
            "validation_roads": val.validation_roads().names,
            "test_roads": len(s11b().test_roads().names),
            "circuits": len(s11b().circuits().names),
            "bootstrap": {"resamples": s11().RESAMPLES, "seed": s11().BOOTSTRAP_SEED},
            "checkpoints_read_blind": sum(r["blind"]["checkpoints"] for r in rows),
        },
        "guards": guard,
        "predictions": predictions,
        "arms": stats,
        "order": order,
        "failure": failure(runs_dir, rows),
        "per_run": [
            {
                **r,
                "blind": {**r["blind"], "first_lap": finite(r["blind"]["first_lap"])},
                "with": {**r["with"], "first_lap": finite(r["with"]["first_lap"])},
            }
            for r in rows
        ],
    }
    text = json.dumps(made, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    print(f"S2e: written to {RESULTS_FILE.relative_to(ROOT).as_posix()}")
    print(f"  guards: {made['guards']}")
    for name, p in made["predictions"].items():
        shown = {k: v for k, v in p.items() if k != "holds"}
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {shown}")
    for arm, a in made["arms"].items():
        d, q = a["delta_test"], a["Q_test"]
        print(
            f"  {arm:10s} Q with {q['with']['median']:.3f} blind {q['blind']['median']:.3f}"
            f"  delta all {d['all']['estimate']:+.3f} ({d['all']['sign']:+d})"
            f" gentle {d['gentle']['estimate']:+.3f} ({d['gentle']['sign']:+d})"
            f" tight {d['tight']['estimate']:+.3f} ({d['tight']['sign']:+d})"
            f"  laps {a['laps']['with']}/{a['laps']['blind']}"
            f"  first lap {a['first_lap_median']['with']} -> {a['first_lap_median']['blind']}"
        )
    f = made["failure"]
    print(f"  failure: {f['arm']} seed {f['seed']} lost {f['lost']:+.3f} on {f['road']}")


# ── the figures ─────────────────────────────────────────────────────────────────────────────

WITH = "#9a9a9a"  # context: S11's twins that see the heading error


def _delta_figure(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), sharey=True)
    for ax, band in zip(axes, ("all", "gentle", "tight"), strict=True):
        key = "Q_test" if band == "all" else f"Q_test_{band}"
        for i, arm in enumerate(ARMS):
            y = len(ARMS) - 1 - i
            values = [r["blind"][key] - r["with"][key] for r in made["per_run"] if r["arm"] == arm]
            spread = 0.4 * (np.arange(len(values)) / max(len(values) - 1, 1) - 0.5)
            ax.scatter(values, y + spread, s=28, color=f.COLOUR[arm], edgecolor="white",
                       linewidth=0.9, zorder=3)  # fmt: skip
            c = made["arms"][arm]["delta_test"][band]
            ax.plot([c["estimate"]] * 2, [y - 0.36, y + 0.36], color=f.INK, lw=2.2, zorder=4)
            mark = {1: "▲", -1: "▼", 0: ""}[c["sign"]]
            ax.text(1.02, y, mark, transform=ax.get_yaxis_transform(), va="center",
                    color=f.INK, fontsize=9)  # fmt: skip
        ax.axvline(0.0, color=f.INK_2, linewidth=1.0)
        ax.set_yticks(range(len(ARMS)), [f.NAMES[a] for a in reversed(ARMS)])
        ax.set_ylim(-0.6, len(ARMS) - 0.4)
        ax.set_xlabel(f"Δ on the {'40' if band == 'all' else '20 ' + band} test roads")
        ax.grid(axis="x", color=f.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title("All roads" if band == "all" else f"{band.capitalize()} roads", fontsize=11,
                     loc="left", color=f.INK)  # fmt: skip
    fig.suptitle(
        "What the heading error was worth: Q(blind) − Q(sees it), a dot per seed's twins,"
        " black tick: median, ▲/▼: clearly above/below 0",
        fontsize=11, x=0.01, ha="left", color=f.INK,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "S2e_delta.png", dpi=150)
    plt.close(fig)


def _first_lap_figure(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.4))
    for ax, arm in zip(axes, ARMS, strict=True):
        a = made["arms"][arm]
        unit = a["first_lap_unit"]
        values = [v for s in ("with", "blind") for v in a["first_lap"][s] if v is not None]
        never = 1.6 * (max(values) if values else 1.0)
        for x0, side, colour in ((0, "with", WITH), (1, "blind", f.COLOUR[arm])):
            ys = [never if v is None else v for v in a["first_lap"][side]]
            xs = x0 + 0.25 * (np.arange(len(ys)) / max(len(ys) - 1, 1) - 0.5)
            ax.scatter(xs, ys, s=26, color=colour, edgecolor="white", linewidth=0.8, zorder=3)
            m = a["first_lap_median"][side]
            if m is not None:
                ax.plot([x0 - 0.2, x0 + 0.2], [m, m], color=f.INK, linewidth=2.0, zorder=4)
        ax.axhline(never / 1.25, color=f.GRID, linewidth=0.8)
        ax.set_xticks([0, 1], ["sees it", "blind"])
        ax.set_xlim(-0.5, 1.5)
        if unit == "X":
            ax.set_yscale("log")
        ax.set_ylabel("first lap: epoch" if unit == "epoch" else "first lap: experience X")
        ax.set_title(f.NAMES[arm], fontsize=11, loc="left", color=f.INK)
        ax.grid(axis="y", color=f.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(
        "The first lap on train_loop_01 with and without the heading error"
        " (black: median; dots above the line: never within 10 M)",
        fontsize=11, x=0.01, ha="left", color=f.INK,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "S2e_first_lap.png", dpi=150)
    plt.close(fig)


def draw_figures(made: dict[str, Any], out: Path = FIGURES_DIR) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    f = script("study_s11_figures")
    out.mkdir(parents=True, exist_ok=True)
    _delta_figure(plt, f, made, out)
    _first_lap_figure(plt, f, made, out)
    print(f"figures: {', '.join(p.name for p in sorted(out.glob('S2e_*.png')))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="train the blind runs")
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
    if args.only_figures:
        made = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    else:
        made = analyse(runs_dir)
    if args.figures or args.only_figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
