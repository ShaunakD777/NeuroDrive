"""Study S3b: optimisers, continued (limitations Phase 4, docs/studies/S3b.md).

Run from the repository root:

    uv run python scripts/study_s3b.py --rmsprop             # part 1 (L4.1): RMSProp's small rates
    uv run --with matplotlib python scripts/study_s3b.py --figures   # redraw from the results

S3 (task 4.8) trained the sine network [1, 16, 1] with SGD, Momentum, RMSProp and Adam at eight
learning rates (0.001 to 3) on the tuning seeds 0-4, chose each optimiser's best rate, compared
them at those rates on the test seeds 5-14, and showed overfitting on noisy_sine. S3b repeats it
with one thing changed at a time, one part per limitation of Phase 4:

* part 1 (L4.1): RMSProp also at 0.0001 and 0.0003, because its best rate in S3 (0.001) was the
  smallest one tried.

Every run is S3's ``run_sine`` (imported), so with S3's settings S3b's numbers are S3's; each part
checks that before it trusts anything new. Results go to ``docs/studies/S3b_results.json`` (one key
per part), figures to ``docs/studies/figures/``.
"""

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from study_s3 import (  # noqa: E402  (the S3 script sits beside this one)
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    EPOCHS,
    LEARNING_RATES,
    OPTIMIZERS,
    TEST_SEEDS,
    THRESHOLD,
    TUNE_SEEDS,
    run_sine,
    sig,
    summary_dict,
)

from neurodrive.core.rng import make_rng  # noqa: E402
from neurodrive.experiment.stats import bootstrap_median_difference  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S3b_results.json"
S3_RESULTS = ROOT / "docs" / "studies" / "S3_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"


def s3() -> dict:
    return json.loads(S3_RESULTS.read_text(encoding="utf-8"))


def run_all(fn, keys: list, workers: int) -> list[dict]:
    print(f"{len(keys)} training runs on {workers} worker processes ...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, keys))


def same_as_s3(run: dict, old: dict) -> bool:
    """True when a run equals S3's stored record (S3 rounded to 4 significant digits)."""
    return all(sig(run[k]) == old[k] for k in ("final", "diverged_at", "first_below"))


def cell(rows: list[dict]) -> dict:
    """S3's per-condition summary: final loss, diverged, solved, first epoch below 0.01."""
    return {
        "final": summary_dict([r["final"] for r in rows]),
        "diverged": sum(r["diverged_at"] is not None for r in rows),
        "solved": sum(r["final"] < THRESHOLD for r in rows),
        "first_below": summary_dict(
            [math.inf if r["first_below"] is None else r["first_below"] for r in rows]
        ),
    }


def paired(a: list[dict], b: list[dict]) -> dict:
    """Median(log10 final of a) - median(log10 final of b), paired by seed, 95 % bootstrap."""
    assert [r["seed"] for r in a] == [r["seed"] for r in b]
    interval = bootstrap_median_difference(
        [math.log10(r["final"]) for r in a],
        [math.log10(r["final"]) for r in b],
        make_rng(BOOTSTRAP_SEED),
        BOOTSTRAP_RESAMPLES,
        paired=True,
    )
    return {
        "difference_log10": interval.estimate,
        "ci95": [interval.low, interval.high],
        "contains_zero": interval.contains_zero,
    }


def as_json(value):
    if isinstance(value, dict):
        return {str(k): as_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_json(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return sig(float(value))
    if isinstance(value, np.integer):
        return int(value)
    return value


# ── part 1 (L4.1): RMSProp at smaller rates ─────────────────────────────────────────────────

SMALL_RATES = (0.0001, 0.0003)
RMSPROP_RATES = (*SMALL_RATES, *LEARNING_RATES)


def run_part1(workers: int) -> dict:
    """RMSProp on the tuning seeds at ten rates; its new best on the test seeds; S3's test runs of
    the other optimisers again (reproduced), for paired comparisons on the same seeds."""
    old = s3()
    sweep_keys = [("rmsprop", lr, s) for lr in RMSPROP_RATES for s in TUNE_SEEDS]
    sweep = run_all(run_sine, sweep_keys, workers)
    cells = {lr: cell([r for r in sweep if r["lr"] == lr]) for lr in RMSPROP_RATES}  # rates as keys
    best = min(RMSPROP_RATES, key=lambda lr: (cells[lr]["final"]["median"], lr))
    s3_best = {o: float(v) for o, v in old["analysis"]["test"]["best_lr"].items()}
    test_keys = [(o, s3_best[o], s) for o in OPTIMIZERS for s in TEST_SEEDS]
    if best != s3_best["rmsprop"]:
        test_keys += [("rmsprop", best, s) for s in TEST_SEEDS]
    test = run_all(run_sine, test_keys, workers)

    s3_sweep = {(r["optimizer"], float(r["lr"]), r["seed"]): r for r in old["runs"]["sweep"]}
    s3_test = {(r["optimizer"], float(r["lr"]), r["seed"]): r for r in old["runs"]["test"]}
    checked = [
        (r, s3_sweep[("rmsprop", r["lr"], r["seed"])]) for r in sweep if r["lr"] in LEARNING_RATES
    ]
    checked += [
        (r, s3_test[(r["optimizer"], r["lr"], r["seed"])])
        for r in test
        if (r["optimizer"], r["lr"], r["seed"]) in s3_test
    ]
    mismatched = sum(not same_as_s3(r, o) for r, o in checked)

    def rows(o, lr):
        return sorted(
            (r for r in test if r["optimizer"] == o and r["lr"] == lr), key=lambda r: r["seed"]
        )

    at_best = {o: rows(o, s3_best[o]) for o in OPTIMIZERS if o != "rmsprop"}
    at_best["rmsprop"] = rows("rmsprop", best)
    test_cells = {
        o: {"lr": (best if o == "rmsprop" else s3_best[o]), **cell(r)} for o, r in at_best.items()
    }
    if best != s3_best["rmsprop"]:
        test_cells["rmsprop_s3_rate"] = {
            "lr": s3_best["rmsprop"],
            **cell(rows("rmsprop", s3_best["rmsprop"])),
        }
    comparisons = {
        "rmsprop-sgd": paired(at_best["rmsprop"], at_best["sgd"]),
        "momentum-rmsprop": paired(at_best["momentum"], at_best["rmsprop"]),
        "adam-rmsprop": paired(at_best["adam"], at_best["rmsprop"]),
    }
    if best != s3_best["rmsprop"]:
        comparisons["rmsprop_new-rmsprop_s3"] = paired(
            at_best["rmsprop"], rows("rmsprop", s3_best["rmsprop"])
        )
    ranking = sorted(test_cells, key=lambda o: test_cells[o]["final"]["median"])
    ranking = [o for o in ranking if o in OPTIMIZERS]
    part = {
        "design": {
            "rates": list(RMSPROP_RATES),
            "tune_seeds": list(TUNE_SEEDS),
            "test_seeds": list(TEST_SEEDS),
            "epochs": EPOCHS,
        },
        "reproduction": {"compared": len(checked), "mismatched": mismatched},
        "sweep": {str(lr): c for lr, c in cells.items()},
        "best_lr": best,
        "s3_best_lr": s3_best,
        "test": test_cells,
        "ranking": ranking,
        "comparisons": comparisons,
        "runs": {
            "sweep": [{k: v for k, v in r.items() if k != "curve"} for r in sweep],
            "test": [{k: v for k, v in r.items() if k != "curve"} for r in test],
        },
    }
    part["hypotheses"] = judge_part1(part)
    return as_json(part)


def judge_part1(p: dict) -> dict:
    sweep, best = p["sweep"], p["best_lr"]
    comp = p["comparisons"]
    below = {k: v["ci95"][1] < 0 for k, v in comp.items()}
    return {
        "H1_reproduction": {"holds": p["reproduction"]["mismatched"] == 0, **p["reproduction"]},
        "H2_best_inside": {
            "holds": best == 0.0003
            and sweep["0.0003"]["final"]["median"] < sweep["0.001"]["final"]["median"]
            and sweep["0.0001"]["final"]["median"] > sweep["0.0003"]["final"]["median"],
            "best_lr": best,
            "median_final": {lr: sweep[str(lr)]["final"]["median"] for lr in RMSPROP_RATES[:4]},
        },
        "H3_still_third": {
            "holds": p["ranking"] == ["adam", "momentum", "rmsprop", "sgd"]
            and below["adam-rmsprop"]
            and below["momentum-rmsprop"],
            "ranking": p["ranking"],
        },
        "H4_still_beats_sgd": {"holds": below["rmsprop-sgd"], **comp["rmsprop-sgd"]},
    }


# ── figures ─────────────────────────────────────────────────────────────────────────────────

COLOURS = {"sgd": "#2a78d6", "momentum": "#eb6834", "rmsprop": "#1baf7a", "adam": "#eda100"}


def figure_part1(p: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    old = s3()["analysis"]["sweep"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for o in OPTIMIZERS:
        if o == "rmsprop":
            lrs = RMSPROP_RATES
            med = [p["sweep"][str(lr)]["final"]["median"] for lr in lrs]
        else:
            lrs = LEARNING_RATES
            med = [old[f"{o}|{lr}"]["final"]["median"] for lr in lrs]
        med = [m if isinstance(m, float) and m < 1e6 else np.nan for m in med]
        ax.plot(lrs, med, color=COLOURS[o], marker="o", lw=2, label=o)
    ax.axvspan(SMALL_RATES[0] * 0.8, SMALL_RATES[-1] * 1.25, color="#f0f0f0", zorder=0)
    ax.axhline(THRESHOLD, color="#888", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("learning rate (log; grey = S3b's new RMSProp rates)")
    ax.set_ylabel("median final loss, seeds 0-4 (log)")
    ax.set_title("S3b part 1: RMSProp at smaller rates, beside S3's sweep (sine, 3,000 epochs)")
    ax.grid(True, which="major", color="#e5e5e5", lw=0.8)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "s3b_part1_rmsprop.png", dpi=130)
    plt.close(fig)


# ── main ────────────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rmsprop", action="store_true", help="part 1 (L4.1): RMSProp")
    parser.add_argument("--figures", action="store_true", help="draw the figures")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    results = {}
    if RESULTS_FILE.exists():
        results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    if args.rmsprop:
        results["part1_rmsprop_small_rates"] = run_part1(args.workers)
    if args.rmsprop:
        text = json.dumps(results, indent=1) + "\n"
        RESULTS_FILE.write_text(text, encoding="utf-8", newline="\n")
    for key, part in results.items():
        if "hypotheses" in part:
            print(key, json.dumps(part["hypotheses"], indent=1))
    if args.figures:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        if "part1_rmsprop_small_rates" in results:
            figure_part1(results["part1_rmsprop_small_rates"])
        print(f"figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
