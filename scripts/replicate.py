"""Do a sample of studies reach the same verdicts on another platform? (limitation L12.7)

Run from the repository root, with Docker running:

    uv run python scripts/replicate.py --run       # S2b, S3, S4, S5a and S8a in a Linux container
    uv run python scripts/replicate.py             # only compare, write the results file

Task 12.6 showed that every study comes out the same, number for number, on the machine that made
it. Another operating system and another build of NumPy's matrix library round the last bit of some
sums differently, so there the numbers may differ. This script asks whether the conclusions do.

``--run`` packs the last commit's files, starts CI's Python image and, in a Docker volume of its own
(``neurodrive-replicate``, kept so a stopped session can go on), installs the locked packages and
trains and analyses the five studies from nothing but their configs and seeds, plus S5a's dataset.
Inside the container S2b and S3 run twice and the lowest seed of every trained arm is trained again
for its first quarter (``--inside-check``), so a difference between the platforms is not a run that
differs from itself. Results and run folders are copied to ``runs/.replicate/``.

The comparison reads each study's verdicts, by the study's own rules, from both results files
(``verdicts``), and compares every run with its twin number for number (``compare_runs``). Another
platform packs the same arrays into other bytes, so array files are compared by what they hold.
"""

import argparse
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from neurodrive.experiment.reproduce import (
    BASELINE_METHODS,
    Difference,
    compare_runs,
    first_difference,
    npz_difference,
    prefix_units,
    study_arms,
    without_timing,
)

ROOT = Path(__file__).resolve().parents[1]
STUDIES_DIR = ROOT / "docs" / "studies"
RESULTS_FILE = STUDIES_DIR / "REPLICATION_results.json"
OUT = ROOT / "runs" / ".replicate"
IMAGE = "ghcr.io/astral-sh/uv:python3.12-bookworm-slim"
VOLUME = "neurodrive-replicate"
DATASET = "20261104-084617-expert-default"  # S5a's, too large to be committed
STUDIES = ("S2b", "S3", "S4", "S5a", "S8a")
TRAINED = ("S4", "S5a", "S8a")

# What the container does; each finished step leaves a mark, so a second start goes on.
INSIDE = r"""
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_LINK_MODE=copy
mkdir -p /work/repo /work/marks && cd /work/repo
if [ ! -e /work/marks/ready ]; then
  python -m zipfile -e /out/repo.zip . && uv sync --locked
  mkdir -p data/demos runs && cp -r /dataset data/demos/DATASET
  touch /work/marks/ready
fi
step() {  # name, command...
  name=$1; shift
  if [ ! -e /work/marks/$name ]; then
    echo "$(date +%H:%M) $name"; "$@" > /out/logs/$name.log 2>&1; touch /work/marks/$name
    echo "$(date +%H:%M) $name done"
  fi
}
keep() { cp docs/studies/$1_results.json /out/$2/; }
PY="uv run --no-sync python"
step S2b $PY scripts/study_s2b.py --workers 11; keep S2b first
step S2b-again $PY scripts/study_s2b.py --workers 11; keep S2b second
step S3 $PY scripts/study_s3.py --workers 11; keep S3 first
step S3-again $PY scripts/study_s3.py --workers 11; keep S3 second
step S4 $PY scripts/study_s4.py --train --workers 6 & a=$!
step S5a $PY scripts/study_s5a.py --train --workers 5 & b=$!
wait $a; wait $b; keep S4 first; keep S5a first
step S8a $PY scripts/study_s8a.py --train --workers 11; keep S8a first
step inside $PY scripts/replicate.py --inside-check /out/inside.json
step copy cp -r runs /out/
uv run --no-sync python -c "import numpy, platform; print(platform.platform(), numpy.__version__)" \
  > /out/platform.txt
"""


# ── verdicts ────────────────────────────────────────────────────────────────────────────────


def _s2b(d: dict[str, Any]) -> dict[str, bool]:
    """S2b's verdicts were written by hand; these rules restate them, at each activation's best
    learning rate."""
    a = d["analysis"]
    n = len(d["design"]["seeds"])

    def at(task: str, depth: int, act: str) -> dict[str, Any]:
        return a["conditions"][f"{task}|{depth}|{act}|{a['best_lr'][f'{task}|{depth}|{act}']}"]

    tasks, learners = ("sine", "xor"), ("sigmoid", "tanh", "relu")
    epochs = {(t, x): at(t, 1, x)["epochs_to_threshold"]["median"] for t in tasks for x in learners}
    rho = {
        (t, h, x): at(t, h, x)["rho"]["median"] for t in tasks for h in (1, 3, 5) for x in learners
    }
    relu = [
        r
        for r in d["runs"]
        if (r["task"], r["depth"], r["activation"]) == ("xor", 5, "relu")
        and r["lr"] == a["best_lr"]["xor|5|relu"]
    ]
    stuck = [r for r in relu if not r["solved"]]
    solved = [r for r in relu if r["solved"]]
    return {
        "H1 shallow networks learn": all(
            at(t, 1, x)["solved"] > n / 2 for t in tasks for x in learners
        ),
        "H1 sigmoid is slowest": all(
            epochs[t, "sigmoid"] > max(epochs[t, "tanh"], epochs[t, "relu"]) for t in tasks
        ),
        "H2 sigmoid's signal fades by 4 per layer": all(
            (rho[t, 1, "sigmoid"] / rho[t, 5, "sigmoid"]) ** 0.25 >= 4.0
            and rho[t, 5, "sigmoid"] <= 0.01
            for t in tasks
        ),
        "H2 tanh and ReLU stay within 10 times of 1": all(
            0.1 <= rho[t, h, x] <= 10 for t in tasks for h in (1, 3, 5) for x in ("tanh", "relu")
        ),
        "H2 deep sigmoid networks fail": all(at(t, 5, "sigmoid")["solved"] == 0 for t in tasks),
        "H3 ReLU solves or sticks by seed": bool(stuck and solved)
        and min(r["final_loss"] for r in stuck) > 0.1,
        "H3 the dead share at the start predicts it": bool(stuck and solved)
        and min(r["dead_start"] for r in stuck) > max(r["dead_start"] for r in solved),
        "H4 linear layers never solve": all(
            at(t, h, "linear")["solved"] == 0 for t in tasks for h in (1, 3, 5)
        )
        and all(
            abs(at("xor", h, "linear")["final_loss"]["median"] - 0.25) < 0.001 for h in (1, 3, 5)
        ),
        "H5 the depth-5 gap stays at the best rate": all(
            a["comparisons"][f"{t}|5|{x}-sigmoid"]["log10_final_loss"]["ci95"][1] < 0
            for t in tasks
            for x in ("tanh", "relu")
        ),
    }


def _s3(d: dict[str, Any]) -> dict[str, bool]:
    """S3's verdicts, restated as rules like S2b's."""
    a = d["analysis"]
    edge = {o: e["first_all_diverged"] for o, e in a["edges"].items()}
    final = {o: x["final"]["median"] for o, x in a["test"]["optimizers"].items()}
    adam = a["test"]["versus_sgd"]["adam"]["ci95"]
    runs = d["runs"]["overfit"]
    big = [r for r in runs if r["network"] == "big"]
    small = [r for r in runs if r["network"] == "small"]
    return {
        "H1 SGD diverges between 0.3 and 3": edge["sgd"] is not None and 0.3 <= edge["sgd"] <= 3,
        "H1 Momentum's edge is 10 times lower": edge["momentum"] is not None
        and edge["momentum"] <= edge["sgd"] / 10,
        "H2 RMSProp and Adam never diverge": all(
            c["diverged"] == 0
            for k, c in a["sweep"].items()
            if k.split("|")[0] in ("rmsprop", "adam")
        ),
        "H2 RMSProp only hovers at rate 3": a["sweep"]["rmsprop|3.0"]["final"]["median"] < 1.0,
        "H3 Adam best, SGD worst, Momentum beats SGD": min(final, key=final.get) == "adam"
        and max(final, key=final.get) == "sgd"
        and final["momentum"] < final["sgd"],
        "H3 Adam minus SGD is clear": adam[1] < 0,
        "H4 the big network overfits": sum(r["best_val_epoch"] < 1000 for r in big) > 5
        and sum(r["ratio"] >= 1.5 for r in big) > 5
        and sum(r["final_train"] < 0.04 for r in big) > 5,
        "H4 the small network does not": sum(r["ratio"] <= 1.2 for r in small) >= 8,
    }


def _written(d: dict[str, Any]) -> dict[str, Any]:
    """S4, S5a and S8a store their verdicts: every ``supported`` and ``verdict`` field, and for
    S8a which side a clear difference lies on."""
    out: dict[str, Any] = {}

    def walk(value: Any, path: str) -> None:
        if not isinstance(value, dict):
            return
        for key, inner in value.items():
            if key in ("supported", "verdict"):
                out[path] = inner
            elif key == "excludes_zero":
                out[f"{path} side"] = (1 if value["estimate"] > 0 else -1) if inner else 0
            else:
                walk(inner, f"{path}/{key}" if path else str(key))

    walk({k: d[k] for k in ("hypotheses", "comparisons") if k in d}, "")
    return out


RULES: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "S2b": _s2b,
    "S3": _s3,
    "S4": _written,
    "S5a": _written,
    "S8a": _written,
}


def verdicts(study: str, results: dict[str, Any]) -> dict[str, Any]:
    """Every verdict of a study, by name, from the contents of its results file."""
    return RULES[study](results)


def compare_verdicts(study: str, here: dict[str, Any], there: dict[str, Any]) -> dict[str, Any]:
    a, b = verdicts(study, here), verdicts(study, there)
    moved = {k: [a.get(k), b.get(k)] for k in sorted(a | b) if a.get(k) != b.get(k)}
    headline = [k for k in moved if not k.startswith("comparisons")]
    found = first_difference(without_timing(here), without_timing(there))
    return {
        "verdicts": len(a),
        "moved": moved,
        "hypotheses_same": not headline,
        "same": not moved,
        "first_difference_in_the_numbers": None if found is None else found[0],
    }


# ── inside the container ────────────────────────────────────────────────────────────────────


def inside_check(out: Path) -> None:
    """The lowest seed of every trained arm again for its first quarter, five at once."""
    jobs = []
    for study, arms in study_arms(ROOT / "runs").items():
        for arm, runs in arms.items():
            if runs[0].method in BASELINE_METHODS:
                continue
            units = prefix_units(runs[0].units)
            flag = "--epochs" if runs[0].method == "imitation" else "--units"
            argv = [sys.executable, "-m", "neurodrive", "train", "--config"]
            argv += [str(runs[0].path / "config.yaml"), flag, str(units), "--runs-dir"]
            again = ROOT / "again" / study / arm.replace("/", "-")
            argv += [str(again), "--datasets-dir", str(ROOT / "data" / "demos")]
            jobs.append((study, arm, runs[0].path, again, subprocess.Popen(argv, cwd=ROOT)))
    rows = []
    for study, arm, stored, again, process in jobs:
        code = process.wait()
        made = [p for p in again.iterdir() if (p / "meta.json").is_file()]
        result = compare_runs(stored, made[0]).to_json() if code == 0 and made else {"same": False}
        rows.append({"study": study, "arm": arm, "exit": code, **result})
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


# ── on the host ─────────────────────────────────────────────────────────────────────────────


def run_container(workers: int) -> None:
    for name in ("first", "second", "logs"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "archive", "--format=zip", "-o", str(OUT / "repo.zip"), "HEAD"],
        cwd=ROOT,
        check=True,
    )
    dataset = ROOT / "data" / "demos" / DATASET
    subprocess.run(
        [
            *("docker", "run", "--rm", "--name", "neurodrive-replicate"),
            *("--cpus", str(workers)),
            *("-v", f"{OUT}:/out", "-v", f"{dataset}:/dataset:ro", "-v", f"{VOLUME}:/work"),
            *(IMAGE, "bash", "-c", INSIDE.replace("DATASET", DATASET)),
        ],
        check=True,
    )


def real_differences(stored: Path, again: Path) -> list[Difference]:
    """What differs between a run and its twin, leaving out array files that hold the same arrays:
    another platform's compression library writes other bytes for the same numbers."""
    return [
        d
        for d in compare_runs(stored, again).differences
        if not (d.where == "SHA-256" and npz_difference(stored / d.file, again / d.file) is None)
    ]


def compare(runs_dir: Path) -> dict[str, Any]:
    def read(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    studies = {
        s: compare_verdicts(
            s, read(STUDIES_DIR / f"{s}_results.json"), read(OUT / "first" / f"{s}_results.json")
        )
        for s in STUDIES
    }
    twice = {
        s: first_difference(
            without_timing(read(OUT / "first" / f"{s}_results.json")),
            without_timing(read(OUT / "second" / f"{s}_results.json")),
        )
        is None
        for s in ("S2b", "S3")
    }
    inside = read(OUT / "inside.json")
    here, there, runs = study_arms(runs_dir), study_arms(OUT / "runs"), {}
    for study in TRAINED:
        for arm, made in there[study].items():
            if made[0].method in BASELINE_METHODS:
                continue
            twins = {r.seed: r for r in here[study][arm]}
            rows = []
            for run in made:
                found = real_differences(twins[run.seed].path, run.path)
                units = [d.unit for d in found if d.unit is not None]
                nets = [d.unit for d in found if d.file.startswith("checkpoints/")]
                rows.append(
                    {
                        "seed": run.seed,
                        "same": not found,
                        "units": [twins[run.seed].units, run.units],
                        "first_unit_that_differs": min(units, default=None),
                        "first_unit_whose_network_differs": min(nets, default=None),
                    }
                )
            runs[f"{study} {arm}"] = {
                "runs": len(rows),
                "differ": sum(not r["same"] for r in rows),
                "networks_differ": sum(
                    r["first_unit_whose_network_differs"] is not None for r in rows
                ),
                "per_seed": rows,
            }
    ga = runs["S8a ga/s8a-ga"]
    made = {
        "platform": (OUT / "platform.txt").read_text(encoding="utf-8").strip(),
        "studies": studies,
        "runs": runs,
        "inside": {"computed_twice_equal": twice, "trained_again": inside},
        "predictions": {
            "P1": all(studies[s]["hypotheses_same"] for s in ("S2b", "S3", "S4", "S5a")),
            "P2": studies["S8a"]["hypotheses_same"] and ga["differ"] >= ga["runs"] / 2,
            "P3": all(twice.values()) and all(r["same"] for r in inside),
        },
    }
    text = json.dumps(made, indent=1, sort_keys=True)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8", newline="\n")
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="train and analyse in the container")
    parser.add_argument("--workers", type=int, default=11, help="processors for the container")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--inside-check", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside_check is not None:
        inside_check(args.inside_check)
        return
    if args.run:
        if shutil.which("docker") is None:
            raise SystemExit("docker is not installed")
        run_container(args.workers)
    made = compare(args.runs_dir)
    print(json.dumps({k: made[k] for k in ("platform", "studies", "predictions")}, indent=1))
    for name, arm in made["runs"].items():
        print(f"{name}: {arm['differ']} of {arm['runs']} runs differ in some number")


if __name__ == "__main__":
    main()
