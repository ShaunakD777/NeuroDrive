"""Study S5i part 2: does a second person, with smoother steering, teach a clone better?

Limitation L6.6, ADR-125. Part 1 (``study_s5i.py``, limitation L6.7) is left untouched; this script
is part 2 and writes key ``part2`` of docs/studies/S5i_results.json. Run from the repository root:

    uv run python scripts/study_s5i_part2.py --merge             # join the friend's sessions
    uv run python scripts/study_s5i_part2.py --train             # relabel, then the 40 runs
    uv run python scripts/study_s5i_part2.py --validate          # validation drives
    uv run python scripts/study_s5i_part2.py --drive             # test drives, then analyse
    uv run python scripts/study_s5i_part2.py                     # only analyse
    uv run --with matplotlib python scripts/study_s5i_part2.py --only-figures

Design and predictions: limitation L6.6's Brief and docs/studies/S5i.md, written before any run.

**The recordings.** A friend drives the same 22 drives S5c's person drove (the fixed start with 3
drives, then seeds 1-7 with 3, 4, 2, 3, 2, 3 and 2), so the starting places are the same, once with
smooth steering (``nd`` Smooth steering switch on: dataset tag ``s5i2smooth``) and once with the
plain keys (control: tag ``s5i2plain``). Each session is saved as ``<tag>-f``, ``<tag>-r1`` ...
``<tag>-r7`` (an extra session ``<tag>-x1`` ... if the frames are not within 20 % of S5c's 33,812);
``--merge`` checks them against S5c's sessions and joins them.

**Four arms**, ten seeds (0-9) each, S5c's settings: ``smooth`` and ``plain`` (the friend's drives
as recorded) and ``smooth_rel`` and ``plain_rel`` (the same states, every label the expert's
answer, ``nd demo-relabel``). Each run is S5c's human clone of its seed with only the dataset
changed: same first network, checked. S5c's ``human`` clones and part 1's ``relabelled`` clones
are the references (stored runs).

**The pick and the tests** are part 1's: the validation rule (ADR-109), then the 40 test roads and
the 23 circuits.

Numbers go to docs/studies/S5i_results.json (key ``part2``), pictures to docs/studies/figures/.
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.experts import EXPERTS  # noqa: E402
from neurodrive.env.generate import tightest_radius  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.metrics import reversal_steps  # noqa: E402
from neurodrive.experiment.store import RunStore, _git_info  # noqa: E402
from neurodrive.learn.supervised.demos import (  # noqa: E402
    DemoDataset,
    merge_datasets,
    relabel_dataset,
    save_dataset,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S5i_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
DATASETS_DIR = ROOT / "data" / "demos"

STUDY = "S5i"
SEEDS = tuple(range(10))
HUMAN = "20261111-073610-keyboard-s5c"  # S5c's person, merged
HUMAN_PARTS = ("f", "r1", "r2", "r3", "r4", "r5", "r6", "r7")  # S5c's 8 sessions
S5C_DRIVES = (3, 3, 4, 2, 3, 2, 3, 2)  # drives per session (sums to 22)
S5C_FRAMES = 33_812
FRAMES_WITHIN = 0.20  # the new dataset has S5c's size within 20 %
SOURCES = {"smooth": "s5i2smooth", "plain": "s5i2plain"}  # recording -> dataset tag
ARMS = ("smooth", "smooth_rel", "plain", "plain_rel")
REFERENCES = ("human", "relabelled")  # S5c's clones, part 1's relabelled clones
ALL = REFERENCES + ARMS
KINDS = ("circuits", "test")
ALLOWED = frozenset({"tag", "data.dataset", "data.sha256"})
N2_AT_LEAST = 3  # smooth clones lapping the training loop, of 10 seeds
FULL_LOCK = 0.99
LITTLE = 0.05  # |steering| below this is "nearly straight"
STEERING = {"smooth": {"steering": "smooth", "rate": 0.1}, "plain": {}}


@cache
def part1() -> ModuleType:
    """Part 1's script (``study_s5i.py``), loaded by path: its helpers and loaders are reused."""
    spec = importlib.util.spec_from_file_location(
        "study_s5i", Path(__file__).with_name("study_s5i.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s13() -> ModuleType:
    return part1().s13()


def s11() -> ModuleType:
    return part1().s11()


def s11b() -> ModuleType:
    return part1().s11b()


def s5f() -> ModuleType:
    return part1().s5f()


# ── the recordings ──────────────────────────────────────────────────────────────────────────


def find_dataset(kind: str, tag: str) -> str | None:
    """The one dataset ``<time>-<kind>-<tag>`` in ``data/demos/`` (kind ``keyboard`` or
    ``relabelled``), or None; several are refused."""
    found = sorted(p.name for p in DATASETS_DIR.glob(f"*-{kind}-{tag}") if p.is_dir())
    if len(found) > 1:
        raise SystemExit(f"several {kind}-{tag} datasets: {found}; keep one")
    return found[0] if found else None


def pieces(tag: str) -> list[str]:
    """The saved sessions of one recording, in order: f, r1 .. r7, then x1, x2 ... if any."""
    order = [*HUMAN_PARTS]
    extras = sorted(
        {
            m.group(1)
            for p in DATASETS_DIR.glob(f"*-keyboard-{tag}-x*")
            if (m := re.search(rf"-keyboard-{re.escape(tag)}-(x\d+)$", p.name))
        },
        key=lambda s: int(s[1:]),
    )
    out = []
    for part in [*order, *extras]:
        name = find_dataset("keyboard", f"{tag}-{part}")
        if name is None and part in order:
            raise SystemExit(
                f"session {tag}-{part} is not recorded yet (Save with tag {tag}-{part})"
            )
        if name is not None:
            out.append(name)
    return out


def starts_of(dataset: DemoDataset) -> list[tuple[float, float, float]]:
    """Every drive's starting place: s0, sideways offset, heading offset, rounded."""
    return [
        (
            round(e["start_s0_m"], 6),
            round(e["start_lateral_m"], 6),
            round(e["start_heading_offset_rad"], 6),
        )
        for e in dataset.meta["episodes"]
    ]


def check_session_starts(which: str, parts: list[str]) -> list[int]:
    """Each of the friend's first 8 sessions starts where S5c's did (same seed, same places) and
    was driven with the steering of this recording. Returns the drives per session."""
    steer = STEERING[which]
    mine = [DemoDataset.load(DATASETS_DIR / n) for n in parts]
    human = [DemoDataset.load(DATASETS_DIR / find_s5c_part(p)) for p in HUMAN_PARTS]
    for k, (d, h) in enumerate(zip(mine, human, strict=False)):
        if d.meta["teacher"] != {"kind": "keyboard", "params": steer}:
            raise SystemExit(f"{parts[k]} was driven with {d.meta['teacher']}, not {steer}")
        if (
            set(starts_of(d)) != set(starts_of(h))
            or d.meta["starts"]["seed"] != h.meta["starts"]["seed"]
        ):
            raise SystemExit(f"{parts[k]} does not start where S5c's session {HUMAN_PARTS[k]} did")
    for d in mine[len(human) :]:
        if d.meta["teacher"] != {"kind": "keyboard", "params": steer}:
            raise SystemExit("an extra session was driven with other steering")
    return [len(d.meta["episodes"]) for d in mine]


def find_s5c_part(part: str) -> str:
    name = find_dataset("keyboard", f"s5c-{part}")
    if name is None:
        raise SystemExit(f"S5c's session s5c-{part} is missing from data/demos/")
    return name


def merge(which: str) -> str:
    """Check the friend's sessions of one recording against S5c's and join them into
    ``<time>-keyboard-<tag>``; refuses a size more than 20 % from S5c's."""
    tag = SOURCES[which]
    if find_dataset("keyboard", tag) is not None:
        return find_dataset("keyboard", tag) or ""
    parts = pieces(tag)
    drives = check_session_starts(which, parts)
    merged = merge_datasets([DemoDataset.load(DATASETS_DIR / n) for n in parts])
    low, high = S5C_FRAMES * (1 - FRAMES_WITHIN), S5C_FRAMES * (1 + FRAMES_WITHIN)
    print(f"{tag}: {len(parts)} sessions, drives {drives} (S5c {list(S5C_DRIVES)}), "
          f"{merged.n_frames} frames (S5c {S5C_FRAMES})")  # fmt: skip
    if not low <= merged.n_frames <= high:
        raise SystemExit(
            f"{merged.n_frames} frames is outside {low:.0f}-{high:.0f}: record one more session "
            f"(tag {tag}-x1) or drop the extra ones, then --merge again"
        )
    return save_dataset(merged, DATASETS_DIR, tag, provenance=_git_info()).name


def ensure_relabelled(which: str) -> str:
    """The expert's answers in the friend's own states, made if missing; checked state for state."""
    tag = SOURCES[which]
    source_name = find_dataset("keyboard", tag)
    if source_name is None:
        raise SystemExit(f"keyboard-{tag} is not there: record the sessions, then --merge")
    source = DemoDataset.load(DATASETS_DIR / source_name)
    track = Track.from_json(ROOT / "tracks" / "train_loop_01.json")
    again, found = relabel_dataset(track, source), find_dataset("relabelled", tag)
    if found is None:
        found = save_dataset(again, DATASETS_DIR, tag, provenance=_git_info()).name
    stored = DemoDataset.load(DATASETS_DIR / found)
    same = all(
        np.array_equal(getattr(stored, k), getattr(source, k))
        for k in ("observation", "episode", "step")
    )
    if not same or not np.array_equal(stored.label, again.label):
        raise SystemExit(f"{found} is not the expert's answers to {source_name}'s states")
    return found


def dataset_of(arm: str) -> str:
    """The dataset id an arm learns from."""
    which = arm.removesuffix("_rel")
    kind = "relabelled" if arm.endswith("_rel") else "keyboard"
    name = find_dataset(kind, SOURCES[which])
    if name is None:
        raise SystemExit(f"{kind}-{SOURCES[which]} is missing: --merge, then --train")
    return name


def describe(d: DemoDataset, label: np.ndarray | None = None) -> dict[str, Any]:
    """How one dataset's drives look: how they ended, frames, steering, speed, reversals.

    Reversals per second use S5c's rule (limitation L5.4): the steering turns back by 0.05 from
    its furthest point. Example: 0, 1, 0, 1, 0 has 3 reversals (the first move sets the direction).
    """
    steer = (d.label if label is None else label)[:, 0]
    dt = float(d.meta["dt"])
    reversals, steps = 0, 0
    for k in np.unique(d.episode):
        s = steer[d.episode == k]
        reversals, steps = reversals + len(reversal_steps(s)), steps + len(s)
    status = [e["status"] for e in d.meta["episodes"]]
    return {
        "frames": int(d.n_frames),
        "drives": len(d.meta["episodes"]),
        "finished": status.count("finished"),
        "crashed": status.count("crashed"),
        "other_endings": len(status) - status.count("finished") - status.count("crashed"),
        "seconds_per_drive": round(d.n_frames * dt / len(d.meta["episodes"]), 2),
        "full_lock_share": float(np.mean(np.abs(steer) > FULL_LOCK)),
        "nearly_straight_share": float(np.mean(np.abs(steer) < LITTLE)),
        "mean_abs_steer": float(np.mean(np.abs(steer))),
        "steering_reversals_per_s": reversals / (steps * dt),
        "mean_speed_mps": float(np.mean(d.v)),
        "brake_share": float(np.mean(d.label[:, 1] < 0)),
    }


# ── the runs ────────────────────────────────────────────────────────────────────────────────


def tag_of(arm: str, seed: int) -> str:
    return f"s5i2-{arm.replace('_', '')}-s{seed}"


def arm_config(twin: dict[str, Any], arm: str, seed: int, dataset: str) -> dict[str, Any]:
    """The human clone's own config with this arm's dataset; nothing else."""
    if twin.get("seed") != seed or twin["data"]["dataset"] != HUMAN:
        raise ValueError(f"not the human clone of seed {seed}: {twin.get('tag')}")
    data = copy.deepcopy(twin)
    data["tag"] = tag_of(arm, seed)
    data["data"]["dataset"], data["data"]["sha256"] = dataset, None
    return data


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S5i run folder by tag, part 1's and part 2's together."""
    return part1().study_runs(runs_dir)


def _train_job(job: tuple[str, str, dict[str, Any]]) -> str:
    return part1()._train_job(job)


def train(runs_dir: Path, workers: int) -> None:
    """Relabel the friend's drives if needed, then make the missing runs of the four arms."""
    for which in SOURCES:
        ensure_relabelled(which)
    twins, found = part1().stored_runs(runs_dir)["human"], study_runs(runs_dir)
    sweep_id, jobs = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-s5i2", []
    for arm in ARMS:
        dataset = dataset_of(arm)
        for seed in SEEDS:
            if any(s == "completed" for s, _ in found.get(tag_of(arm, seed), [])):
                continue
            twin = RunStore.open(twins[seed]).read_config()
            data = arm_config(twin, arm, seed, dataset)
            part1().check_config(twin, data)
            jobs.append((sweep_id, str(runs_dir), data))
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
    """{arm: {seed: run folder}} of the two references and the four arms; stops on a missing run."""
    runs, mine, missing = study_runs(runs_dir), {a: {} for a in ARMS}, []
    for arm in ARMS:
        for seed in SEEDS:
            done = [p for s, p in runs.get(tag_of(arm, seed), []) if s == "completed"]
            if len(done) == 1:
                mine[arm][seed] = done[0]
            else:
                missing.append(f"{tag_of(arm, seed)} ({len(done)} completed)")
    if missing:
        raise SystemExit(f"missing S5i part 2 runs: {', '.join(missing)}")
    old = part1().find_runs(runs_dir)  # human, e_match (S5c) and part 1's relabelled
    return {"human": old["human"], "relabelled": old["relabelled"], **mine}


# ── validation and test drives ──────────────────────────────────────────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    """Module-level, so worker processes can pickle it (part 1's own function cannot be)."""
    return part1()._validate_job(job)


def _drive_job(job: tuple[str, str, str, int]) -> str:
    return part1()._drive_job(job)


def validate(runs_dir: Path, workers: int) -> None:
    """Every examined checkpoint of the 40 new runs on the 8 validation roads (what is done is
    skipped); the references were validated in part 1."""
    roads, jobs = val.validation_roads(), []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            store = RunStore.open(path)
            for unit in store.exam_units():
                if not val.is_current(store.load_selection("validation", unit), roads):
                    jobs.append((str(path), unit))
    s11b()._run(jobs, _validate_job, workers, "checkpoints on 8 validation roads")


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Every run's pick on the circuits and the test roads (the cache goes by run id, so the
    references' drives from part 1 are found, not made again)."""
    picks = [part1().read_run(p) for arm, by in find_runs(runs_dir).items() for p in by.values()]
    jobs = [
        (str(runs_dir), kind, r["run_id"], r["unit"])
        for kind in KINDS
        for r in picks
        if again or s5f().load_drives(runs_dir, kind, r["run_id"], r["unit"]) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "networks to drive (circuits, test roads)")


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def judge(rows: list[dict[str, Any]], gains: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The five predictions, written before any run (limitation L6.6's Brief).

    N1: the friend's smooth clones are clearly above S5c's human clones (Q, 40 test roads).
    N2: at least 3 of 10 smooth clones lap the training loop (human: 0).
    N3: the relabelled copy of the smooth drives is clearly above the drives as recorded.
    N4: the friend's plain-key clones are not clearly different from S5c's human clones.
    N5: the smooth clones are clearly above the plain clones (same person, same starts).
    """
    laps = sum(r["smooth"]["first_lap"] is not None for r in rows)
    n1, n3 = gains["smooth_minus_human"]["all"], gains["smooth_rel_minus_smooth"]["all"]
    n4, n5 = gains["plain_minus_human"]["all"], gains["smooth_minus_plain"]["all"]
    return {
        "N1": {"holds": n1["sign"] > 0, "difference": n1["estimate"], "sign": n1["sign"]},
        "N2": {"holds": laps >= N2_AT_LEAST, "seeds_that_lap": laps},
        "N3": {"holds": n3["sign"] > 0, "difference": n3["estimate"], "sign": n3["sign"]},
        "N4": {"holds": n4["sign"] == 0, "difference": n4["estimate"], "sign": n4["sign"]},
        "N5": {"holds": n5["sign"] > 0, "difference": n5["estimate"], "sign": n5["sign"]},
    }


def pick_failure(rows: list[dict[str, Any]]) -> int:
    """The rule written before the runs: the smooth clone with the lowest Q on the test roads
    (ties: the lowest seed)."""
    return int(min(rows, key=lambda r: (r["smooth"]["Q_test"], r["seed"]))["seed"])


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The picked smooth clone on the test road where it got least far, from its worst start
    there, beside its relabelled twin of the same seed; the expert's answers to the same moments."""
    seed = pick_failure(rows)
    row = next(r for r in rows if r["seed"] == seed)
    arms = ("smooth", "smooth_rel")
    drives = {a: s5f().saved(runs_dir, "test", row[a]["run_id"], row[a]["unit"]) for a in arms}
    names = s11b().test_roads().names
    means = {a: [s11()._mean_progress(d[n]) for n in names] for a, d in drives.items()}
    road = int(np.argmin(means["smooth"]))
    episodes = drives["smooth"][names[road]]
    start = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    track, replay = s11b().test_roads().tracks[road], part1().script("study_s5d").replay
    return {
        "seed": seed,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "road_progress": {a: m[road] for a, m in means.items()},
        "start_index": start,
        **{
            a: replay(runs_dir / row[a]["run_id"], row[a]["unit"], track, start, EXPERTS["expert"])
            for a in arms
        },
    }


def check_runs(runs: dict[str, dict[int, Path]]) -> dict[str, Any]:
    """Every new run differs from the human clone of its seed only in its dataset, starts from the
    same first network, and (if the dataset has S5c's number of drives) holds back the same drives;
    S5c's finding that no human clone laps comes back."""
    held_back_differs = 0
    for arm in ARMS:
        for seed in SEEDS:
            a, b = runs[arm][seed], runs["human"][seed]
            part1().check_config(RunStore.open(b).read_config(), RunStore.open(a).read_config())
            if not s13().same_start(a, b):
                raise SystemExit(f"{a.name} does not start from its twin's network")
            held = [RunStore.open(p).read_meta()["dataset"]["val_episodes"] for p in (a, b)]
            held_back_differs += held[0] != held[1]
    return {
        "twins_checked": len(ARMS) * len(SEEDS),
        "runs_holding_back_other_drives": held_back_differs,
    }


MEASURES = ("unit", "V", "T", "best_T", "Q_test", "Q_test_gentle", "Q_test_tight", "Q_circuits")


def analyse_part2(runs_dir: Path) -> dict[str, Any]:
    """Score every pick, give the verdicts and replay the failure."""
    for which in SOURCES:
        ensure_relabelled(which)
    names = {arm: dataset_of(arm) for arm in ARMS}
    runs = find_runs(runs_dir)
    guards = check_runs(runs)
    rows: list[dict[str, Any]] = [{"seed": k} for k in SEEDS]
    tables: dict[str, list[np.ndarray]] = {a: [] for a in ALL}
    for row in rows:
        for arm in ALL:
            r = part1().read_run(runs[arm][row["seed"]])
            drives = [
                s5f().saved(runs_dir, k, r["run_id"], r["unit"]) for k in ("test", "circuits")
            ]
            scores, table = s13().test_scores(*drives)
            row[arm] = r | scores
            tables[arm].append(table)
    q = {arm: s11().quality(np.stack(t)) for arm, t in tables.items()}
    band = part1().script("study_s7").band

    def gain(a: str, b: str) -> dict[str, Any]:
        return {k: s11().contrast(q[a] - q[b], w) for k, w in s11().BANDS.items()}

    pairs = {
        "smooth_minus_human": ("smooth", "human"),
        "plain_minus_human": ("plain", "human"),
        "smooth_minus_plain": ("smooth", "plain"),
        "smooth_rel_minus_smooth": ("smooth_rel", "smooth"),
        "plain_rel_minus_plain": ("plain_rel", "plain"),
        "smooth_rel_minus_relabelled": ("smooth_rel", "relabelled"),
        "plain_rel_minus_relabelled": ("plain_rel", "relabelled"),
        "smooth_rel_minus_plain_rel": ("smooth_rel", "plain_rel"),
        "relabelled_minus_human": ("relabelled", "human"),
    }
    gains = {name: gain(a, b) for name, (a, b) in pairs.items()}
    laps = {a: sum(r[a]["first_lap"] is not None for r in rows) for a in ALL}
    if laps["human"] != 0:
        raise SystemExit("S5c found no human clone that laps the training loop; now one does")
    sources = {w: DemoDataset.load(DATASETS_DIR / dataset_of(w)) for w in SOURCES}
    human = DemoDataset.load(DATASETS_DIR / HUMAN)
    common = sorted(set.intersection(*(set(r[a]["V_of"]) for r in rows for a in ALL)))
    curves = {
        a: {str(u): float(np.median([r[a]["V_of"][u] for r in rows])) for u in common} for a in ALL
    }
    sessions = {"human": describe(human)} | {w: describe(d) for w, d in sources.items()}
    for w, d in sources.items():
        rel = DemoDataset.load(DATASETS_DIR / dataset_of(f"{w}_rel"))
        sessions[f"{w}_rel"] = describe(rel)
        sessions[f"{w}_answers"] = part1().answers(d.label, rel.label)
    return {
        "design": {
            "seeds": list(SEEDS),
            "datasets": names,
            "frames_s5c": S5C_FRAMES,
            "frames_within": FRAMES_WITHIN,
            "drives_per_session_s5c": list(S5C_DRIVES),
        },
        "guards": guards,
        "sessions": sessions,
        "predictions": judge(rows, gains),
        "gains": gains,
        "seeds_that_lap": laps,
        "medians": {a: {k: band([r[a][k] for r in rows]) for k in MEASURES} for a in ALL},
        "curves": curves,
        "failure": failure(runs_dir, rows),
        "per_run": [
            {"seed": r["seed"], **{a: {k: v for k, v in r[a].items() if k != "V_of"} for a in ALL}}
            for r in rows
        ],
    }


def write_part(name: str, made: dict[str, Any]) -> None:
    """Write this part's results, keeping part 1's."""
    old = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.is_file() else {}
    text = json.dumps({**old, "study": STUDY, name: made}, indent=1, sort_keys=True)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print(f"{STUDY} {name}: written to {RESULTS_FILE.name}")


def print_results(made: dict[str, Any]) -> None:
    print(f"  guards: {made['guards']}")
    for who, s in made["sessions"].items():
        if "frames" in s:
            print(
                f"  {who:12s} {s['frames']} frames, {s['drives']} drives "
                f"({s['finished']} finished, {s['crashed']} crashed), "
                f"full lock {s['full_lock_share']:.2f}, reversals/s "
                f"{s['steering_reversals_per_s']:.2f}, speed {s['mean_speed_mps']:.1f} m/s"
            )
    for name, p in made["predictions"].items():
        shown = {k: v for k, v in p.items() if k != "holds"}
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {shown}")
    print(f"  seeds that lap: {made['seeds_that_lap']}")
    for arm, m in made["medians"].items():
        print(f"  {arm:11s}" + "".join(f"  {k} {m[k]['median']:.3f}" for k in MEASURES))
    for name, g in made["gains"].items():
        line = "  ".join(
            f"{b} {c['estimate']:+.3f} [{c['ci_seeds'][0]:+.3f}, {c['ci_seeds'][1]:+.3f}]"
            f" ({c['sign']:+d})"
            for b, c in g.items()
        )
        print(f"    {name}: {line}")
    print(f"  failure: {made['failure']}")


# ── the figure ──────────────────────────────────────────────────────────────────────────────

NAMES = {
    "human": "S5c's person, plain keys",
    "smooth": "friend, smooth steering",
    "plain": "friend, plain keys (control)",
    "relabelled": "S5c's person, expert's answers",
    "smooth_rel": "friend smooth, expert's answers",
    "plain_rel": "friend plain, expert's answers",
}
COLOURS = {
    "human": "#9a9a9a",
    "smooth": "#2a78d6",
    "plain": "#6fa8dc",
    "relabelled": "#d97b29",
    "smooth_rel": "#1f9d6a",
    "plain_rel": "#8fcfae",
}
ORDER = ("human", "plain", "smooth", "relabelled", "plain_rel", "smooth_rel")


def draw_figures(made: dict[str, Any], out: Path = FIGURES_DIR) -> None:
    """Left: every seed's Q on the test roads. Right: the median V over the epochs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    out.mkdir(parents=True, exist_ok=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for y, arm in enumerate(reversed(ORDER)):
        values = [r[arm]["Q_test"] for r in made["per_run"]]
        spread = 0.4 * (np.arange(len(values)) / (len(values) - 1) - 0.5)
        left.scatter(values, y + spread, s=42, color=COLOURS[arm], edgecolor="white", lw=1)
        middle = float(np.median(values))
        left.plot([middle] * 2, [y - 0.34, y + 0.34], color="#222222", lw=2.2)
        left.text(1.04, y, f"{middle:.2f}", va="center")
    left.set_yticks(range(len(ORDER)), [NAMES[a].replace(", ", ",\n") for a in reversed(ORDER)])
    left.set_xlim(-0.02, 1.03)
    left.set_title("Q on the 40 test roads, one dot a seed", fontsize=11, loc="left")
    left.grid(axis="x", color="#e6e6e6", lw=0.8)
    for arm in ORDER:
        c = made["curves"][arm]
        right.plot([int(u) for u in c], list(c.values()), color=COLOURS[arm], lw=2,
                   label=NAMES[arm])  # fmt: skip
    right.set_title("Median V on the 8 validation roads", fontsize=11, loc="left")
    right.set_xlabel("epoch")
    right.set_ylim(0, 1.03)
    right.grid(axis="y", color="#e6e6e6", lw=0.8)
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "S5i_friend.png", dpi=150)
    plt.close(fig)
    print("figures: S5i_friend.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--merge", action="store_true", help="check and join the friend's sessions")
    parser.add_argument("--train", action="store_true", help="relabel and make the runs")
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
    if args.merge:
        for which in SOURCES:
            print(f"{which}: {merge(which)}")
    if args.train:
        train(runs_dir, args.workers)
    if args.validate:
        validate(runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.skip_analysis or (args.merge and not (args.train or args.validate or args.drive)):
        return
    made = analyse_part2(runs_dir)
    write_part("part2", made)
    print_results(made)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
