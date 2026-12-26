"""Study S8d: do networks that survive small nudges also generalise? (limitation L9.5)

Run from the repository root, after Study S8c:

    uv run python scripts/study_s8d.py --nudge --drive --workers 11   # the drops, test drives
    uv run python scripts/study_s8d.py                                # only analyse
    uv run --with matplotlib python scripts/study_s8d.py --only-figures

Design and predictions: limitation L9.5's Brief and docs/studies/S8d.md, written before any
S8d number.

**Networks.** The picked layered networks of two studies: S8a's three arms (one road; the
training rule's checkpoint, primary, and the last) and S8c's four layered arms (ten roads; the
validation rule under the equal schedule, primary, and the last). NEAT's networks are left out:
they are DAGs, whose weights this nudging does not reach.

**Flatness.** For a network θ (P weights) and a nudge size s, the drop D_s = F(θ) − mean_j
F(θ + s ε_j), j = 1 .. 20, F the run's own fitness on its own training starts, ε_j standard
normal (the same 20 directions for every network of the same size, from seed 2026). Sizes 0.02
and 0.05 (ES's σ). Small D: flat.

**Generalisation.** Q on the 40 test roads (S11's measure); S8c's networks' drives come from
S8c's cache, S8a's are made here.

Numbers go to docs/studies/S8d_results.json, pictures to docs/studies/figures/.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.nn.network import Network  # noqa: E402
from neurodrive.core.rng import child_rng, make_rng  # noqa: E402
from neurodrive.experiment.runner import learner_from_config  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.evolution.random_search import evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S8d_results.json"
S8A_RESULTS = ROOT / "docs" / "studies" / "S8a_results.json"
S8C_RESULTS = ROOT / "docs" / "studies" / "S8c_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CACHE = ".s8d"  # under the runs folder: drops and S8a's test drives
STUDY = "S8d"
SIZES = (0.02, 0.05)
PRIMARY_SIZE = 0.05
NUDGES = 20
NUDGE_SEED = 2026
BOOTSTRAP_SEED = 2026
RESAMPLES = 10_000
S8A_ARMS = ("es", "es_lr02", "ga")
S8C_ARMS = ("es", "es_rewind", "ga_small", "ga")
ES_ARMS = frozenset({"es", "es_lr02", "es_rewind"})
GA_ARMS = frozenset({"ga", "ga_small"})


@cache
def script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── the networks ────────────────────────────────────────────────────────────────────────────


def networks() -> list[dict[str, Any]]:
    """Every network S8d reads: (study, arm, seed, run, unit, pick), primary picks first."""
    out = []
    s8a = json.loads(S8A_RESULTS.read_text(encoding="utf-8"))
    for arm in S8A_ARMS:
        for r in s8a["per_seed"][arm]:
            for pick, key in (("primary", "rule"), ("last", "last")):
                out.append(
                    {"study": "S8a", "arm": arm, "seed": r["seed"], "run_id": r["run_id"]}
                    | {"unit": r[key]["unit"], "pick": pick}
                )
    s8c = json.loads(S8C_RESULTS.read_text(encoding="utf-8"))
    for r in s8c["per_run"]:
        if r["arm"] in S8C_ARMS:
            for pick, key in (("primary", "equal"), ("last", "last")):
                out.append(
                    {"study": "S8c", "arm": r["arm"], "seed": r["seed"], "run_id": r["run_id"]}
                    | {"unit": r[key]["unit"], "pick": pick, "Q": r["Q"][key]}
                )
    return out


def directions(p: int) -> np.ndarray:
    """The 20 nudge directions for networks of P weights, the same for every such network."""
    return child_rng(make_rng(NUDGE_SEED), f"nudges-{p}").standard_normal((NUDGES, p))


def drop(f0: float, nudged: list[float]) -> float:
    """D = F(θ) − the mean fitness of the nudged copies. Example: 1.20 and 1.10, 1.00, 1.30
    give 1.20 − 1.133 = 0.067."""
    return float(f0 - np.mean(nudged))


def drop_file(runs_dir: Path, run_id: str, unit: int) -> Path:
    return runs_dir / CACHE / "drops" / f"{run_id}-u{unit}.json"


def _nudge_job(job: tuple[str, str, int]) -> str:
    """Score one network and its nudged copies at every size on its run's own training starts."""
    folder, run_id, unit = job
    store = RunStore.open(Path(folder) / run_id)
    learner = learner_from_config(store.read_config())
    net = store.load_checkpoint(unit)
    assert isinstance(net, Network), f"{run_id} is not a layered network"
    theta = net.flatten()
    eps = directions(theta.size)
    genomes = [theta] + [theta + s * e for s in SIZES for e in eps]
    nets = [Network.unflatten(net.spec, g) for g in genomes]
    ev = evaluate(nets, learner.tracks, learner.settings.evaluation())
    f = [float(x) for x in ev.fitness]
    record = {"F": f[0], "parameters": int(theta.size)}
    for k, s in enumerate(SIZES):
        part = f[1 + k * NUDGES : 1 + (k + 1) * NUDGES]
        record[f"D_{s}"] = drop(f[0], part)
        record[f"nudged_{s}"] = part
    path = drop_file(Path(folder), run_id, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
    return path.name


def nudge(runs_dir: Path, workers: int) -> None:
    jobs = list(
        dict.fromkeys(
            (str(runs_dir), n["run_id"], n["unit"])
            for n in networks()
            if not drop_file(runs_dir, n["run_id"], n["unit"]).is_file()
        )
    )
    script("study_s11b")._run(jobs, _nudge_job, workers, "networks to nudge")


# ── S8a's test drives (S8c's come from its own cache) ───────────────────────────────────────


def _drive_job(job: tuple[str, str, str, int]) -> str:
    return script("study_s8c")._drive_job(job)


def s8a_drive_file(runs_dir: Path, run_id: str, unit: int) -> Path:
    return script("study_s8c").drive_file(runs_dir, "test", run_id, unit)


def drive(runs_dir: Path, workers: int) -> None:
    """Drive S8a's picks on the 40 test roads into S8c's cache (the same format and roads)."""
    s8c = script("study_s8c")
    jobs = list(
        dict.fromkeys(
            (str(runs_dir), "test", n["run_id"], n["unit"])
            for n in networks()
            if n["study"] == "S8a"
            and s8c.load_drives(runs_dir, "test", n["run_id"], n["unit"]) is None
        )
    )
    script("study_s11b")._run(jobs, _drive_job, workers, "S8a networks on the test roads")


# ── statistics ──────────────────────────────────────────────────────────────────────────────


def ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks, 1 = the smallest; ties share the mean of their places. Example: 3, 1, 3
    give 2.5, 1, 2.5."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        same = x == v
        r[same] = r[same].mean()
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman's ρ: the correlation of the two lists' ranks. Example: 0.1, 0.5, 0.9 against
    0.8, 0.6, 0.3 give −1."""
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = math.sqrt(float((ra**2).sum() * (rb**2).sum()))
    return float((ra * rb).sum() / den) if den > 0 else 0.0


def spearman_ci(a: list[float], b: list[float]) -> dict[str, Any]:
    """ρ with a bootstrap 95 % interval that resamples the networks."""
    x, y = np.asarray(a), np.asarray(b)
    rng = make_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(x), size=(RESAMPLES, len(x)))
    values = np.array([spearman(x[d], y[d]) for d in draws])
    low, high = np.percentile(values, [2.5, 97.5])
    return {"rho": spearman(x, y), "ci": [float(low), float(high)], "n": len(x)}


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def read(runs_dir: Path) -> list[dict[str, Any]]:
    """Every network with its drops and its Q."""
    s8c = script("study_s8c")
    rows = []
    for n in networks():
        path = drop_file(runs_dir, n["run_id"], n["unit"])
        if not path.is_file():
            raise SystemExit(f"no drops for {n['run_id']} unit {n['unit']}; run --nudge")
        rec = json.loads(path.read_text(encoding="utf-8"))
        if "Q" not in n:
            n["Q"] = s8c.q_of(s8c.test_table(runs_dir, n["run_id"], n["unit"]))
        rows.append(n | {k: rec[k] for k in ("F", "parameters", *(f"D_{s}" for s in SIZES))})
    return rows


def judge(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """F1-F3 of the Brief, on the primary picks and D at the primary size."""
    s7 = script("study_s7")
    key = f"D_{PRIMARY_SIZE}"
    prim = [r for r in rows if r["pick"] == "primary"]
    f1 = spearman_ci([r[key] for r in prim], [r["Q"] for r in prim])
    f2 = {}
    for study, es_arm in (("S8a", "es"), ("S8c", "es")):
        mine = [r for r in prim if r["study"] == study]
        es = [r[key] for r in mine if r["arm"] == es_arm]
        ga = [r[key] for r in mine if r["arm"] == "ga"]
        f2[study] = s7.unpaired(es, ga)
    ga_rows = [r for r in prim if r["arm"] in GA_ARMS]
    f3 = spearman_ci([r[key] for r in ga_rows], [r["Q"] for r in ga_rows])
    return {
        "F1": {"rho D vs Q, all primary picks": f1, "holds": bool(f1["ci"][1] < 0)},
        "F2": {
            "D es - D ga": f2,
            "holds": all(d["ci"][1] < 0 for d in f2.values()),
        },
        "F3": {"rho D vs Q, GA networks only": f3, "holds": bool(f3["ci"][1] < 0)},
    }


def analyse(runs_dir: Path) -> dict[str, Any]:
    rows = read(runs_dir)
    band = script("study_s11").band
    groups: dict[str, Any] = {}
    for study, arms in (("S8a", S8A_ARMS), ("S8c", S8C_ARMS)):
        for arm in arms:
            mine = [r for r in rows if r["study"] == study and r["arm"] == arm]
            groups[f"{study}/{arm}"] = {
                pick: {
                    "Q": band([r["Q"] for r in mine if r["pick"] == pick]),
                    **{
                        f"D_{s}": band([r[f"D_{s}"] for r in mine if r["pick"] == pick])
                        for s in SIZES
                    },
                }
                for pick in ("primary", "last")
            }
    every = {
        f"D_{s} vs Q, {pick}": spearman_ci(
            [r[f"D_{s}"] for r in rows if r["pick"] == pick],
            [r["Q"] for r in rows if r["pick"] == pick],
        )
        for s in SIZES
        for pick in ("primary", "last")
    }
    return {
        "study": STUDY,
        "design": {
            "sizes": list(SIZES),
            "primary_size": PRIMARY_SIZE,
            "nudges": NUDGES,
            "nudge_seed": NUDGE_SEED,
            "networks": len(rows),
        },
        "groups": groups,
        "correlations": every,
        "hypotheses": judge(rows),
        "per_network": rows,
    }


def figures(made: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rows = [r for r in made["per_network"] if r["pick"] == "primary"]
    fig, ax = plt.subplots(figsize=(6, 4.4))
    for label in sorted({f"{r['study']} {r['arm']}" for r in rows}):
        mine = [r for r in rows if f"{r['study']} {r['arm']}" == label]
        ax.scatter(
            [r[f"D_{PRIMARY_SIZE}"] for r in mine], [r["Q"] for r in mine], s=18, label=label
        )
    ax.set_xlabel(f"fitness drop under nudges of size {PRIMARY_SIZE}")
    ax.set_ylabel("Q on the 40 test roads")
    ax.set_title("S8d: do flat networks generalise?")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "S8d_flatness.png", dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--nudge", action="store_true", help="score the missing nudged copies")
    parser.add_argument("--drive", action="store_true", help="drive S8a's picks on the test roads")
    parser.add_argument("--figures", action="store_true", help="also draw the figure")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the results")
    args = parser.parse_args()
    if args.only_figures:
        figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    if args.nudge:
        nudge(args.runs_dir, args.workers)
    if args.drive:
        drive(args.runs_dir, args.workers)
    made = script("study_s8c")._jsonable(analyse(args.runs_dir))
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for name, h in made["hypotheses"].items():
        print(f"{name}: {'holds' if h['holds'] else 'does not hold'}")
    for name, c in made["correlations"].items():
        print(f"{name}: rho {c['rho']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]")
    if args.figures:
        figures(made)


if __name__ == "__main__":
    main()
