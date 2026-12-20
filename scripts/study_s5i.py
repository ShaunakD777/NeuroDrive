"""Study S5i: is the person's line or the person's labels the problem?

Part 1 (limitation L6.7): the expert relabels the person's own drives. (Part 2, limitation L6.6,
another person or a smoother session, is added by its own task.) Run from the repository root:

    uv run python scripts/study_s5i.py --train --workers 11      # the dataset and the 10 runs
    uv run python scripts/study_s5i.py --validate --workers 11   # validation drives, S5c's too
    uv run python scripts/study_s5i.py --drive --workers 11      # test drives, then analyse
    uv run python scripts/study_s5i.py                           # only analyse
    uv run --with matplotlib python scripts/study_s5i.py --only-figures

Design and predictions: limitation L6.7's Brief and docs/studies/S5i.md, written before any run.

**Three lessons**, 33,812 frames each, ten seeds each:

* ``human``: Study S5c's clones of the person's 22 keyboard drives (stored runs);
* ``relabelled``: the same states, but every label is the expert's answer (``nd demo-relabel``);
* ``e_match``: S5c's clones of the expert's own drives from the same starts (stored runs).

human -> relabelled changes only the answers; relabelled -> e_match changes only whose states they
are. A relabelled run's config is the human run's with the dataset changed; it starts from the same
network and holds back the same drives (checked).

**The pick and the tests** are S13's: the validation rule (ADR-109), then the 40 test roads and the
23 circuits; ``contrast`` gives S11's two intervals.

Numbers go to docs/studies/S5i_results.json (key ``part1``), pictures to docs/studies/figures/.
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

from neurodrive.env.experts import EXPERTS  # noqa: E402
from neurodrive.env.generate import tightest_radius  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.compare import run_series, select_checkpoint  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume  # noqa: E402
from neurodrive.experiment.store import RunStore, _git_info  # noqa: E402
from neurodrive.learn.supervised.demos import (  # noqa: E402
    DemoDataset,
    relabel_dataset,
    save_dataset,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S5i_results.json"
S5C_RESULTS = ROOT / "docs" / "studies" / "S5c_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
DATASETS_DIR = ROOT / "data" / "demos"

STUDY = "S5i"
SEEDS = tuple(range(10))
HUMAN = "20261111-073610-keyboard-s5c"
TAG = "s5c"  # the relabelled dataset: <time>-relabelled-s5c
ARMS = ("human", "relabelled", "e_match")
RIVALS = ("human", "e_match")
KINDS = ("circuits", "test")
ALLOWED = frozenset({"tag", "data.dataset", "data.sha256"})
R1_AT_LEAST = 5
FULL_LOCK = 0.99


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once (through S5e's own loader)."""
    if name not in ("study_s5e", "study_s5f", "study_s5c"):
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
    """Part of the drives' machinery; S5i's test drives share its cache, which goes by run id."""
    return script("study_s5f")


# ── the lesson ──────────────────────────────────────────────────────────────────────────────


def find_relabelled() -> str | None:
    found = sorted(p.name for p in DATASETS_DIR.glob(f"*-relabelled-{TAG}") if p.is_dir())
    if len(found) > 1:
        raise SystemExit(f"several relabelled-{TAG} datasets: {found}; keep one")
    return found[0] if found else None


def ensure_dataset() -> str:
    """The relabelled dataset, made if it is missing. Its states must be the person's, frame for
    frame, and its labels the expert's, recomputed now."""
    human = DemoDataset.load(DATASETS_DIR / HUMAN)
    track = Track.from_json(ROOT / "tracks" / "train_loop_01.json")
    again, found = relabel_dataset(track, human), find_relabelled()
    if found is None:
        found = save_dataset(again, DATASETS_DIR, TAG, provenance=_git_info()).name
    stored = DemoDataset.load(DATASETS_DIR / found)
    same = all(
        np.array_equal(getattr(stored, k), getattr(human, k))
        for k in ("observation", "episode", "step")
    )
    if not same or not np.array_equal(stored.label, again.label):
        raise SystemExit(f"{found} is not the expert's answers to {HUMAN}'s states")
    return found


def answers(human: np.ndarray, expert: np.ndarray) -> dict[str, float]:
    """How the two sets of answers to the same states differ. Example: throttles +1, +1, -1 against
    +1, -1, -1 are opposite in a third of the frames."""
    far = np.abs(human - expert)
    return {
        "steer_mean_difference": float(far[:, 0].mean()),
        "throttle_mean_difference": float(far[:, 1].mean()),
        "throttle_opposite": float(np.mean(human[:, 1] * expert[:, 1] < 0)),
        "human_full_lock": float(np.mean(np.abs(human[:, 0]) > FULL_LOCK)),
        "expert_full_lock": float(np.mean(np.abs(expert[:, 0]) > FULL_LOCK)),
        "human_brakes": float(np.mean(human[:, 1] < 0)),
        "expert_brakes": float(np.mean(expert[:, 1] < 0)),
    }


# ── the runs ────────────────────────────────────────────────────────────────────────────────


def tag_of(seed: int) -> str:
    return f"s5i-relabelled-s{seed}"


def stored_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """S5c's clones of the person and of the expert from the same starts."""
    arms = script("study_s5c").find_runs(runs_dir)["arms"]
    return {arm: {k: arms[arm][k] for k in SEEDS} for arm in RIVALS}


def relabelled_config(twin: dict[str, Any], seed: int, dataset: str) -> dict[str, Any]:
    """The human clone's own config with the relabelled dataset; nothing else."""
    if twin.get("seed") != seed or twin["data"]["dataset"] != HUMAN:
        raise ValueError(f"not the human clone of seed {seed}: {twin.get('tag')}")
    data = copy.deepcopy(twin)
    data["tag"] = tag_of(seed)
    data["data"]["dataset"], data["data"]["sha256"] = dataset, None
    return data


def check_config(twin: dict[str, Any], mine: dict[str, Any]) -> None:
    changed = s13().changed_keys(twin, mine)
    if changed - ALLOWED or "data.dataset" not in changed:
        raise ValueError(f"the config must change only the dataset, not {sorted(changed)}")


def study_runs(runs_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Every S5i run folder in ``runs_dir`` by tag: [(status, path), ...]."""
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
        store = s13().train_from(data, runs_dir, {"sweep": sweep_id, "study": STUDY})
    return f"{store.path.name}, {store.read_metrics()[-1]['unit']} epochs"


def train(runs_dir: Path, workers: int) -> None:
    """Make the dataset if missing, then the missing runs."""
    dataset, twins, found = ensure_dataset(), stored_runs(runs_dir)["human"], study_runs(runs_dir)
    sweep_id, jobs = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-s5i-relabelled", []
    for seed in SEEDS:
        if any(s == "completed" for s, _ in found.get(tag_of(seed), [])):
            continue
        twin = RunStore.open(twins[seed]).read_config()
        data = relabelled_config(twin, seed, dataset)
        check_config(twin, data)
        jobs.append((sweep_id, str(runs_dir), data))
    print(f"{datetime.now():%H:%M:%S} {dataset}; {len(jobs)} runs, {workers} workers", flush=True)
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
    """{arm: {seed: run folder}} of all three lessons; stops when a run is missing."""
    runs, mine, missing = study_runs(runs_dir), {}, []
    for seed in SEEDS:
        done = [p for s, p in runs.get(tag_of(seed), []) if s == "completed"]
        if len(done) == 1:
            mine[seed] = done[0]
        else:
            missing.append(f"{tag_of(seed)} ({len(done)} completed)")
    if missing:
        raise SystemExit(f"missing S5i runs: {', '.join(missing)}")
    return {**stored_runs(runs_dir), "relabelled": mine}


# ── validation and test drives ──────────────────────────────────────────────────────────────


def _validate_job(job: tuple[str, int]) -> str:
    return s5f()._validate_job(job)


def validate(runs_dir: Path, workers: int) -> None:
    """Every examined checkpoint of the 30 runs on the 8 validation roads (skipping what is
    done). S5c was made before the validation rule, so its runs get their drives here."""
    roads, jobs = val.validation_roads(), []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            store = RunStore.open(path)
            for unit in store.exam_units():
                if not val.is_current(store.load_selection("validation", unit), roads):
                    jobs.append((str(path), unit))
    s11b()._run(jobs, _validate_job, workers, "checkpoints on 8 validation roads")


def read_run(path: Path) -> dict[str, Any]:
    """One run: its pick, whether any epoch lapped the training loop, and its V at every epoch."""
    series = run_series(RunStore.open(path))
    assert series is not None
    if any(c.validation is None for c in series.checkpoints):
        raise SystemExit(f"{path.name} lacks validation drives; run --validate first")
    laps = [c.unit for c in series.checkpoints if c.exam["training_completion"] >= 1.0]
    pick = select_checkpoint(series, "validation")
    return {
        "run_id": path.name,
        "unit": pick.unit,
        "V": pick.validation,
        "T": pick.exam["training_completion"],
        "first_lap": laps[0] if laps else None,
        "epochs_that_lap": len(laps),
        "best_T": max(c.exam["training_completion"] for c in series.checkpoints),
        "V_of": {c.unit: c.validation for c in series.checkpoints},
    }


def _drive_job(job: tuple[str, str, str, int]) -> str:
    return s5f()._drive_job(job)


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Every run's pick on the circuits and the test roads."""
    picks = [read_run(p) for by in find_runs(runs_dir).values() for p in by.values()]
    jobs = [
        (str(runs_dir), kind, r["run_id"], r["unit"])
        for kind in KINDS
        for r in picks
        if again or s5f().load_drives(runs_dir, kind, r["run_id"], r["unit"]) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "networks to drive (circuits, test roads)")


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def judge(seeds_that_lap: int, minus_human: dict[str, Any]) -> dict[str, Any]:
    """R1: clones of the relabelled drives lap the training loop in at least 5 of 10 seeds. R2:
    their Q on the 40 test roads is clearly above the human clones'."""
    return {
        "R1": {"holds": seeds_that_lap >= R1_AT_LEAST, "seeds_that_lap": seeds_that_lap},
        "R2": {
            "holds": minus_human["sign"] > 0,
            "difference": minus_human["estimate"],
            "sign": minus_human["sign"],
        },
    }


def pick_failure(rows: list[dict[str, Any]]) -> int:
    """The rule written before the runs: the relabelled clone with the lowest Q on the test roads
    (ties: the lowest seed)."""
    worst = min(rows, key=lambda r: (r["relabelled"]["Q_test"], r["seed"]))
    return int(worst["seed"])


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The picked clone on the test road where it got least far, from its worst start there (ties:
    the earliest road, the lowest start), beside the human clone of its seed; the expert's answers
    to the same moments."""
    seed = pick_failure(rows)
    row = next(r for r in rows if r["seed"] == seed)
    drives = {
        a: s5f().saved(runs_dir, "test", row[a]["run_id"], row[a]["unit"])
        for a in ("relabelled", "human")
    }
    names = s11b().test_roads().names
    means = {a: [s11()._mean_progress(d[n]) for n in names] for a, d in drives.items()}
    road = int(np.argmin(means["relabelled"]))  # argmin keeps the first of equals
    episodes = drives["relabelled"][names[road]]
    start = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    track, replay = s11b().test_roads().tracks[road], script("study_s5d").replay
    return {
        "seed": seed,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 1),
        "road_progress": {a: m[road] for a, m in means.items()},
        "start_index": start,
        **{
            a: replay(runs_dir / row[a]["run_id"], row[a]["unit"], track, start, EXPERTS["expert"])
            for a in drives
        },
    }


def check_runs(runs_dir: Path, runs: dict[str, dict[int, Path]]) -> dict[str, int]:
    """Twins differ only in their lesson, start from one network and hold back the same drives;
    S5c's published finding about the human clones (no seed ever laps) comes back."""
    for seed in SEEDS:
        a, b = runs["relabelled"][seed], runs["human"][seed]
        check_config(RunStore.open(b).read_config(), RunStore.open(a).read_config())
        if not s13().same_start(a, b):
            raise SystemExit(f"{a.name} does not start from its twin's network")
        held = [RunStore.open(p).read_meta()["dataset"]["val_episodes"] for p in (a, b)]
        if held[0] != held[1]:
            raise SystemExit(f"{a.name} holds back other drives than its twin")
    ids = json.loads(S5C_RESULTS.read_text(encoding="utf-8"))["run_ids"]
    published = {run_id for arm in RIVALS for run_id in ids[arm].values()}
    mine = {p.name for arm in RIVALS for p in runs[arm].values()}
    if not mine <= published:
        raise SystemExit(f"not among S5c's published runs: {sorted(mine - published)}")
    return {"twins_checked": len(SEEDS), "s5c_runs_published": len(mine)}


MEASURES = ("unit", "V", "T", "best_T", "Q_test", "Q_test_gentle", "Q_test_tight", "Q_circuits")


def analyse_part1(runs_dir: Path) -> dict[str, Any]:
    """Score every pick, give the verdicts and replay the failure."""
    ensure_dataset()
    runs = find_runs(runs_dir)
    guards = check_runs(runs_dir, runs)
    rows: list[dict[str, Any]] = [{"seed": k} for k in SEEDS]
    tables: dict[str, list[np.ndarray]] = {a: [] for a in ARMS}
    for row in rows:
        for arm in ARMS:
            r = read_run(runs[arm][row["seed"]])
            drives = [
                s5f().saved(runs_dir, k, r["run_id"], r["unit"]) for k in ("test", "circuits")
            ]
            scores, table = s13().test_scores(*drives)
            row[arm] = r | scores
            tables[arm].append(table)
    q = {arm: s11().quality(np.stack(t)) for arm, t in tables.items()}
    band, paired = script("study_s7").band, script("study_s7").paired

    def gain(a: str, b: str) -> dict[str, Any]:
        return {k: s11().contrast(q[a] - q[b], w) for k, w in s11().BANDS.items()}

    minus = {b: gain("relabelled", b) for b in RIVALS}
    laps = {a: sum(r[a]["first_lap"] is not None for r in rows) for a in ARMS}
    if laps["human"] != 0:
        raise SystemExit("S5c found no human clone that laps the training loop; now one does")
    human = DemoDataset.load(DATASETS_DIR / HUMAN)
    name = find_relabelled()
    assert name is not None
    common = sorted(set.intersection(*(set(r[a]["V_of"]) for r in rows for a in ARMS)))
    curves = {
        a: {str(u): float(np.median([r[a]["V_of"][u] for r in rows])) for u in common} for a in ARMS
    }
    return {
        "design": {
            "seeds": list(SEEDS),
            "source_dataset": HUMAN,
            "relabelled_dataset": name,
            "frames": human.n_frames,
        },
        "guards": guards,
        "answers": answers(human.label, DemoDataset.load(DATASETS_DIR / name).label),
        "predictions": judge(laps["relabelled"], minus["human"]["all"]),
        "relabelled_minus": minus,
        "e_match_minus_human": gain("e_match", "human"),
        "relabelled_minus_circuits": {
            b: paired(
                [r["relabelled"]["Q_circuits"] for r in rows],
                [r[b]["Q_circuits"] for r in rows],
                s11().BOOTSTRAP_SEED,
            )
            for b in RIVALS
        },
        "seeds_that_lap": laps,
        "better_than": {
            b: sum(r["relabelled"]["Q_test"] > r[b]["Q_test"] for r in rows) for b in RIVALS
        },
        "medians": {a: {k: band([r[a][k] for r in rows]) for k in MEASURES} for a in ARMS},
        "curves": curves,
        "failure": failure(runs_dir, rows),
        "per_run": [
            {
                "seed": r["seed"],
                **{a: {k: v for k, v in r[a].items() if k != "V_of"} for a in ARMS},
            }
            for r in rows
        ],
    }


def write_part(name: str, made: dict[str, Any]) -> None:
    """Write one part's results, keeping the other part's."""
    old = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.is_file() else {}
    text = json.dumps({**old, "study": STUDY, name: made}, indent=1, sort_keys=True)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print(f"{STUDY} {name}: written to {RESULTS_FILE.name}")


def print_results(made: dict[str, Any]) -> None:
    print(f"  guards: {made['guards']}\n  answers: {made['answers']}")
    for name, p in made["predictions"].items():
        shown = {k: v for k, v in p.items() if k != "holds"}
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {shown}")
    print(f"  seeds that lap: {made['seeds_that_lap']}; better than {made['better_than']}")
    for arm, m in made["medians"].items():
        print(f"  {arm:10s}" + "".join(f"  {k} {m[k]['median']:.3f}" for k in MEASURES))
    gains = {f"relabelled - {b}": g for b, g in made["relabelled_minus"].items()}
    for name, g in {**gains, "e_match - human": made["e_match_minus_human"]}.items():
        line = "  ".join(
            f"{b} {c['estimate']:+.3f} [{c['ci_seeds'][0]:+.3f}, {c['ci_seeds'][1]:+.3f}]"
            f" ({c['sign']:+d})"
            for b, c in g.items()
        )
        print(f"    {name}: {line}")
    print(f"  failure: {made['failure']}")


# ── the figure ──────────────────────────────────────────────────────────────────────────────

NAMES = {
    "human": "your states, your answers",
    "relabelled": "your states, the expert's answers",
    "e_match": "the expert's states and answers",
}
COLOURS = {"human": "#9a9a9a", "relabelled": "#2a78d6", "e_match": "#d97b29"}


def draw_figures(made: dict[str, Any], out: Path = FIGURES_DIR) -> None:
    """Left: every seed's Q on the test roads. Right: the median V over the epochs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    out.mkdir(parents=True, exist_ok=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 3.9))
    for y, arm in enumerate(reversed(ARMS)):
        values = [r[arm]["Q_test"] for r in made["per_run"]]
        spread = 0.4 * (np.arange(len(values)) / (len(values) - 1) - 0.5)
        left.scatter(values, y + spread, s=42, color=COLOURS[arm], edgecolor="white", lw=1)
        middle = float(np.median(values))
        left.plot([middle] * 2, [y - 0.34, y + 0.34], color="#222222", lw=2.2)
        left.text(1.04, y, f"{middle:.2f}", va="center")
    left.set_yticks(range(len(ARMS)), [NAMES[a].replace(", ", ",\n") for a in reversed(ARMS)])
    left.set_xlim(-0.02, 1.03)
    left.set_title("Q on the 40 test roads, one dot a seed", fontsize=11, loc="left")
    left.grid(axis="x", color="#e6e6e6", lw=0.8)
    for arm in ARMS:
        c = made["curves"][arm]
        right.plot([int(u) for u in c], list(c.values()), color=COLOURS[arm], lw=2,
                   label=NAMES[arm])  # fmt: skip
    right.set_title("Median V on the 8 validation roads", fontsize=11, loc="left")
    right.set_xlabel("epoch")
    right.set_ylim(0, 1.03)
    right.grid(axis="y", color="#e6e6e6", lw=0.8)
    right.legend(frameon=False, fontsize=9)
    for ax in (left, right):
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "S5i_relabelled.png", dpi=150)
    plt.close(fig)
    print("figures: S5i_relabelled.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the dataset and the runs")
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
        draw_figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8"))["part1"])
        return
    if args.train:
        train(runs_dir, args.workers)
    if args.validate:
        validate(runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.skip_analysis:
        return
    made = analyse_part1(runs_dir)
    write_part("part1", made)
    print_results(made)
    if args.figures:
        draw_figures(made)


if __name__ == "__main__":
    main()
