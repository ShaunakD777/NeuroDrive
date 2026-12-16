"""Task 11.1's verification: can a GA champion teach a fresh network by plain imitation?

Written down in the task Brief (2026-12-15) before any student was trained:

- **P1:** every student's validation loss at epoch 100 is below 0.0115, the median that Study S7's
  ten expert-taught networks reached at epoch 100;
- **P2:** every student has an examined checkpoint that finishes all 10 training-track starts.

**Two things the first run taught (added after it, so post hoc):**

- *P1 is a weak test.* A GA champion's actions vary little: their variance (0.004 to 0.009) is
  already below the bar, so a student that always answered with the average would pass. The fair
  number is ``unexplained``: the validation loss divided by the variance of the dataset's labels
  (1 = no better than the average, 0 = copied exactly), given for S7's expert-taught networks too.
- *The seeds were related.* A student and a GA run with the same seed draw the same first
  network (both use the generator "init"): the student started as genome 0 of its teacher's first
  generation. The students now use seed 100 + k. The first students (seed k, tags
  ``check111-s<k>``) gave the same picture.

Reported as well, without a prediction: the held-out exam numbers of teacher and student, and the
experience each student rests on (the teacher's training plus the recorded frames). Three seeds
cannot settle whether a student drives better than its teacher; that is Study S10 (task 11.4).

How: the teachers are Study S7's GA runs of seeds 10, 11 and 12 (the first three, not picked for
their results), each at its training-track rule's checkpoint. ``--train`` records each teacher
once into ``data/demos/`` (tag ``check111-s<k>``, the starts of the default expert dataset) and
trains ``configs/distill.yaml`` on it with seed 100 + k into ``runs/`` (tag
``check111-t<k>-s<100 + k>``), one process per seed. Without options it only analyses: student and
teacher are both read at the checkpoint the same rule picks, and the table and
``runs/.distill_check/results.json`` are written.

Reproduce: ``uv run python scripts/check_distill.py --train`` (needs S7's GA runs).
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from neurodrive.env.track import Track
from neurodrive.experiment.compare import run_series, select_checkpoint
from neurodrive.experiment.config import load_config, parse_config, resolved
from neurodrive.experiment.db import run_folders
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, EXAM_V1
from neurodrive.experiment.runner import train_imitation_run
from neurodrive.experiment.stats import summarise
from neurodrive.experiment.store import RunStore, _git_info
from neurodrive.experiment.teachers import network_teacher
from neurodrive.learn.hybrid.distill import record_network, total_experience
from neurodrive.learn.supervised.demos import (
    DEFAULT_DATASETS_DIR,
    DemoDataset,
    find_dataset,
    save_dataset,
)

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
CONFIG = ROOT / "configs" / "distill.yaml"
RESULTS = RUNS_DIR / ".distill_check" / "results.json"
SEEDS = (10, 11, 12)
TAG = "check111"
P1_BAR = 0.0115
STUDENT_SEED = 100  # added to the teacher's seed, so the two share no random numbers
EXPERT_DATASET = "20261104-084617-expert-default"  # what S7's imitation runs learned from


def newest_run(method: str, tag: str) -> Path:
    """The newest completed run of ``method`` whose config has ``tag``."""
    found = []
    for path in run_folders(RUNS_DIR):
        store = RunStore.open(path)
        meta = store.read_meta()
        if (meta["method"], meta.get("tag"), meta["status"]) == (method, tag, "completed"):
            found.append(path)
    if not found:
        raise SystemExit(f"no completed {method} run with tag {tag}")
    return max(found)


def teacher_dataset(seed: int) -> Path:
    """The seed's teacher dataset: the recorded one, or a new recording if there is none."""
    try:
        return find_dataset(DEFAULT_DATASETS_DIR, f"network-{TAG}-s{seed}")
    except FileNotFoundError:
        teacher = network_teacher(newest_run("ga", f"s7-ga-s{seed}"))
        data = record_network(
            Track.from_json(DEFAULT_TRACKS_DIR / "train_loop_01.json"),
            teacher.network,
            teacher.source,
            start_fractions=EXAM_V1.start_fractions,
            lateral_offsets=EXAM_V1.lateral_offsets,
            random_starts=10,
            seed=0,
            target_laps=EXAM_V1.target_laps,
        )
        return save_dataset(data, DEFAULT_DATASETS_DIR, f"{TAG}-s{seed}", provenance=_git_info())


def student_tag(seed: int) -> str:
    return f"{TAG}-t{seed}-s{STUDENT_SEED + seed}"


def train_student(seed: int) -> str:
    data = resolved(load_config(CONFIG))
    data["data"]["dataset"] = teacher_dataset(seed).name
    config = parse_config(data, seed=STUDENT_SEED + seed, tag=student_tag(seed))
    found = train_imitation_run(config, RUNS_DIR)
    return f"seed {seed}: {found.store.path.name} {found.status}"


def driver_row(store: RunStore, unit: int) -> dict[str, Any]:
    """The exam numbers of one checkpoint: training T and best lap, held-out P and C."""
    card = store.load_exam(unit)
    return {
        "run": store.path.name,
        "unit": unit,
        "T": card.training["completion_rate"],
        "lap_s": card.training["median_best_lap_s"],
        "P": card.heldout["progress_frac_median"],
        "C": card.heldout["completion_rate"],
    }


def label_variance(data: DemoDataset) -> float:
    """The variance of each label column, averaged: the loss of always answering the average."""
    return float(np.mean(np.var(data.label, axis=0)))


def expert_taught() -> list[float]:
    """Unexplained share at epoch 100 of S7's ten expert-taught networks."""
    variance = label_variance(DemoDataset.load(DEFAULT_DATASETS_DIR / EXPERT_DATASET))
    found = []
    for seed in range(10, 20):
        store = RunStore.open(newest_run("imitation", f"s7-imitation-s{seed}"))
        found.append({m["unit"]: m["val_loss"] for m in store.read_metrics()}[100] / variance)
    return found


def analyse() -> dict[str, Any]:
    rows = []
    for seed in SEEDS:
        store = RunStore.open(newest_run("imitation", student_tag(seed)))
        data = DemoDataset.load(DEFAULT_DATASETS_DIR / store.read_config()["data"]["dataset"])
        source = data.meta["teacher"]["params"]
        series = run_series(store)
        units = [c.unit for c in series.checkpoints]
        variance = label_variance(data)
        first_generation = RunStore.open(RUNS_DIR / source["run"]).load_unit_arrays(
            "generations", 1
        )["genomes"]
        start = store.load_checkpoint(0).flatten()
        val_loss = {m["unit"]: m["val_loss"] for m in store.read_metrics()}
        rows.append(
            {
                "seed": seed,
                "dataset": data.meta["dataset_id"],
                "frames": data.n_frames,
                "experience": total_experience(data),
                "teacher_finished": [e["status"] for e in data.meta["episodes"]].count("finished"),
                "teacher": driver_row(RunStore.open(RUNS_DIR / source["run"]), source["unit"]),
                "student_rule": driver_row(store, select_checkpoint(series, "training").unit),
                "student_last": driver_row(store, units[-1]),
                "val_loss": val_loss,
                "label_variance": variance,
                "unexplained": {u: val_loss[u] / variance for u in (1, 10, 100)},
                "starts_in_teachers_generation_1": bool(
                    np.any(np.all(first_generation == start, axis=1))
                ),
                "by_unit": [driver_row(store, u) for u in units],
            }
        )
    return {
        "P1": all(r["val_loss"][100] < P1_BAR for r in rows),
        "P2": all(any(u["T"] == 1.0 for u in r["by_unit"]) for r in rows),
        "expert_taught_unexplained_100": expert_taught(),
        "seeds": rows,
    }


def show(results: dict[str, Any]) -> None:
    for r in results["seeds"]:
        loss = ", ".join(f"{u}: {r['val_loss'][u]:.5f}" for u in (1, 10, 30, 100))
        print(f"seed {r['seed']}: {r['frames']:,} frames, experience {r['experience']:,}")
        print(f"  teacher finished {r['teacher_finished']} of 20 drives; val loss {loss}")
        share = ", ".join(f"{u}: {v:.3%}" for u, v in r["unexplained"].items())
        print(f"  label variance {r['label_variance']:.4f}; unexplained share {share}")
        print(f"  shares its start with the GA: {r['starts_in_teachers_generation_1']}")
        for who in ("teacher", "student_rule", "student_last"):
            d = r[who]
            lap = "-" if d["lap_s"] is None else f"{d['lap_s']:.1f} s"
            print(
                f"  {who:13s} unit {d['unit']:3d}  T {d['T']:.2f}  lap {lap:>6s}  "
                f"P {d['P']:.3f}  C {d['C']:.3f}"
            )
        lapping = [u["unit"] for u in r["by_unit"] if u["T"] == 1.0]
        print(f"  checkpoints with T = 1: {lapping}")
    s = summarise(results["expert_taught_unexplained_100"])
    print(
        f"expert-taught (S7, 10 seeds), unexplained at epoch 100: median {s.median:.2%} "
        f"[IQR {s.q1:.2%} to {s.q3:.2%}]"
    )
    print(f"P1 (every val loss at epoch 100 < {P1_BAR}): {results['P1']}")
    print(f"P2 (every student has a checkpoint with T = 1): {results['P2']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="record the teachers and train")
    if parser.parse_args().train:
        with ProcessPoolExecutor(len(SEEDS)) as pool:
            for line in pool.map(train_student, SEEDS):
                print(line)
    results = analyse()
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    show(results)


if __name__ == "__main__":
    main()
