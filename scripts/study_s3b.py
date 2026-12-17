"""Study S3b: optimisers, continued (limitations Phase 4, docs/studies/S3b.md).

Run from the repository root:

    uv run python scripts/study_s3b.py --rmsprop             # part 1 (L4.1): RMSProp's small rates
    uv run python scripts/study_s3b.py --decay               # part 2 (L4.2): both kinds of decay
    uv run python scripts/study_s3b.py --decay-posthoc       # part 2, post hoc: pinned hidden units
    uv run python scripts/study_s3b.py --spirals --validation # part 3 (L4.3): a second task, more
                                                              # validation points
    uv run python scripts/study_s3b.py --spirals-posthoc     # part 3, post hoc: larger rates for
                                                              # SGD and Momentum, output confidence
    uv run --with matplotlib python scripts/study_s3b.py --figures   # redraw from the results

S3 (task 4.8) trained the sine network [1, 16, 1] with SGD, Momentum, RMSProp and Adam at eight
learning rates (0.001 to 3) on the tuning seeds 0-4, chose each optimiser's best rate, compared
them at those rates on the test seeds 5-14, and showed overfitting on noisy_sine. S3b repeats it
with one thing changed at a time, one part per limitation of Phase 4:

* part 1 (L4.1): RMSProp also at 0.0001 and 0.0003, because its best rate in S3 (0.001) was the
  smallest one tried.
* part 2 (L4.2): learning-rate decay (the rate halves every h steps) on S3's sine runs where a
  fixed rate hovered, and at each optimiser's best rate; weight decay λ on S3's overfitting
  network (noisy_sine, [1, 64, 64, 1], Adam 0.01, 5,000 epochs).
* part 3 (L4.3): S3's parts A and B on a second task and network, two spirals [2, 16, 16, 1]
  (``--spirals``); S3's overfitting runs measured on 192 fresh validation points besides S3's 16
  (``--validation``).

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
    CURVE_EPOCHS,
    EPOCHS,
    LEARNING_RATES,
    NOISE_LEVEL,
    OPTIMIZERS,
    OVERFIT_CURVE_EPOCHS,
    OVERFIT_EPOCHS,
    OVERFIT_NETWORKS,
    OVERFIT_SEEDS,
    TEST_SEEDS,
    THRESHOLD,
    TUNE_SEEDS,
    run_sine,
    sig,
    summary_dict,
)

from neurodrive.core.nn.forward import forward  # noqa: E402
from neurodrive.core.rng import child_rng, make_rng  # noqa: E402
from neurodrive.experiment.stats import bootstrap_median_difference  # noqa: E402
from neurodrive.learn.supervised.toy_tasks import NOISY_SINE_NOISE  # noqa: E402
from neurodrive.learn.supervised.train_toy import ToyConfig, ToyLearner  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S3b_results.json"
S3_RESULTS = ROOT / "docs" / "studies" / "S3_results.json"
S2D_RESULTS = ROOT / "docs" / "studies" / "S2d_results.json"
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


def paired(a: list[dict], b: list[dict], key: str = "final") -> dict:
    """Median(log10 ``key`` of a) - median(log10 ``key`` of b), paired by seed, 95 % bootstrap."""
    assert [r["seed"] for r in a] == [r["seed"] for r in b]
    interval = bootstrap_median_difference(
        [math.log10(r[key]) for r in a],
        [math.log10(r[key]) for r in b],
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


# ── part 2 (L4.2): learning-rate decay and weight decay ─────────────────────────────────────

HALF_LIVES = (250, 500, 1000)
"""h in optimiser steps (= epochs: the sine runs are full batch). Over S3's 3,000 epochs the rate
ends 2^-12, 2^-6 and 2^-3 times the start: 1/4096, 1/64 and 1/8."""
MAIN_HALF_LIFE = 500
TAIL = 100  # the last epochs over which "hovering" is measured
WEIGHT_DECAYS = (0.0, 0.001, 0.01, 0.1, 1.0)


def hovering_conditions(sweep: dict) -> list[tuple[str, float]]:
    """S3's (optimiser, rate) pairs where a fixed rate hovered, by a rule fixed before any run:
    on the tuning seeds no run diverged, the median final loss stayed above 0.01, and the rate is
    above that optimiser's best rate. (SGD and Momentum have none: above their best they diverge.)
    """
    out = []
    for o in OPTIMIZERS:
        cells = {lr: sweep[f"{o}|{lr}"] for lr in LEARNING_RATES}
        finite = {lr: c["final"]["median"] for lr, c in cells.items() if c["diverged"] == 0}
        best = min(finite, key=lambda lr: (finite[lr], lr))
        out += [
            (o, lr)
            for lr in LEARNING_RATES
            if lr > best and cells[lr]["diverged"] == 0 and cells[lr]["final"]["median"] > THRESHOLD
        ]
    return out


def tail_range(curve: list[float]) -> float:
    """log10(max / min) of the loss over the last ``TAIL`` epochs: 0 = settled, 1 = a factor 10."""
    tail = np.asarray(curve[-TAIL:], dtype=np.float64)
    return float(np.log10(tail.max() / tail.min()))


def run_decay(key: tuple[str, float, int | None, int]) -> dict:
    """One sine run as S3's ``run_sine``, with the rate halving every h steps (h None = fixed)."""
    optimizer, lr, half_life, seed = key
    settings = {} if half_life is None else {"lr_half_life": half_life}
    config = ToyConfig.for_task(
        "sine",
        optimizer=optimizer,
        learning_rate=lr,
        seed=seed,
        epochs=EPOCHS,
        optimizer_settings=settings,
    )
    learner = ToyLearner(config, make_rng(seed))
    curve = [learner.loss()]
    diverged_at = None
    for epoch in range(1, EPOCHS + 1):
        result = learner.train_unit()
        if result.diverged:
            diverged_at = epoch
            break
        curve.append(result.metrics["loss"])
    below = next((e for e, loss in enumerate(curve) if loss < THRESHOLD), None)
    return {
        "optimizer": optimizer,
        "lr": lr,
        "half_life": half_life,
        "seed": seed,
        "final": math.inf if diverged_at is not None else curve[-1],
        "diverged_at": diverged_at,
        "first_below": below,
        "tail_range": math.inf if diverged_at is not None else tail_range(curve),
        "curve": [curve[e] for e in CURVE_EPOCHS if e < len(curve)],
    }


def parameter_norm(network) -> float:
    """‖θ‖: the square root of the sum of every weight and bias squared."""
    return float(math.sqrt(sum(float(np.sum(a**2)) for a in (*network.weights, *network.biases))))


def run_weight_decay(key: tuple[float, int]) -> dict:
    """One run of S3's overfitting set-up (``run_overfit``, big network) with weight decay λ."""
    lam, seed = key
    base = ToyConfig.for_task("noisy_sine")
    settings = dict(base.optimizer_settings)
    if lam > 0:
        settings["weight_decay"] = lam
    config = ToyConfig.for_task(
        "noisy_sine",
        layer_sizes=OVERFIT_NETWORKS["big"],
        seed=seed,
        epochs=OVERFIT_EPOCHS,
        optimizer_settings=settings,
    )
    learner = ToyLearner(config, make_rng(seed))
    start_norm = parameter_norm(learner.network)
    train, val = [learner.loss()], [learner.val_loss()]
    for _ in range(OVERFIT_EPOCHS):
        metrics = learner.train_unit().metrics
        train.append(metrics["loss"])
        val.append(metrics["val_loss"])
    best = int(np.argmin(val))
    return {
        "weight_decay": lam,
        "seed": seed,
        "best_val_epoch": best,
        "best_val": val[best],
        "final_val": val[-1],
        "final_train": train[-1],
        "ratio": val[-1] / val[best],
        "start_norm": start_norm,
        "final_norm": parameter_norm(learner.network),
        "train_curve": [train[e] for e in OVERFIT_CURVE_EPOCHS],
        "val_curve": [val[e] for e in OVERFIT_CURVE_EPOCHS],
    }


def median_curve(rows: list[dict], key: str = "curve") -> list[float]:
    """The per-epoch median over runs (runs that diverged early are left out where they stop)."""
    longest = max(len(r[key]) for r in rows)
    return [float(np.median([r[key][i] for r in rows if len(r[key]) > i])) for i in range(longest)]


def run_part2(workers: int) -> dict:
    """Decay on the hovering and the best rates, seeds 5-14; weight decay on seeds 0-9."""
    old = s3()
    hovering = hovering_conditions(old["analysis"]["sweep"])
    s3_best = {o: float(v) for o, v in old["analysis"]["test"]["best_lr"].items()}
    best = [(o, s3_best[o]) for o in OPTIMIZERS]
    conditions = hovering + best
    keys = [(o, lr, h, s) for o, lr in conditions for h in (None, *HALF_LIVES) for s in TEST_SEEDS]
    decay_runs = run_all(run_decay, keys, workers)
    wd_keys = [(lam, s) for lam in WEIGHT_DECAYS for s in OVERFIT_SEEDS]
    wd_runs = run_all(run_weight_decay, wd_keys, workers)

    # S3 reproduced: the fixed-rate runs at the best rates are S3's test runs; λ = 0 is S3's
    # overfitting part (big network).
    s3_test = {(r["optimizer"], float(r["lr"]), r["seed"]): r for r in old["runs"]["test"]}
    checked = [
        (r, s3_test[(r["optimizer"], r["lr"], r["seed"])])
        for r in decay_runs
        if r["half_life"] is None and (r["optimizer"], r["lr"]) in best
    ]
    mismatched = sum(not same_as_s3(r, o) for r, o in checked)
    s3_over = {r["seed"]: r for r in old["runs"]["overfit"] if r["network"] == "big"}
    over_keys = ("best_val_epoch", "best_val", "final_val", "final_train", "ratio")
    wd_checked = [r for r in wd_runs if r["weight_decay"] == 0.0]
    wd_mismatched = sum(
        any(sig(r[k]) != s3_over[r["seed"]][k] for k in over_keys) for r in wd_checked
    )

    def rows(o, lr, h):
        return sorted(
            (r for r in decay_runs if (r["optimizer"], r["lr"], r["half_life"]) == (o, lr, h)),
            key=lambda r: r["seed"],
        )

    decay_cells = {}
    for o, lr in conditions:
        fixed = rows(o, lr, None)
        entry = {"kind": "hovering" if (o, lr) in hovering else "best"}
        for h in (None, *HALF_LIVES):
            rs = rows(o, lr, h)
            entry["fixed" if h is None else f"h{h}"] = {
                **cell(rs),
                "tail_range": summary_dict([r["tail_range"] for r in rs]),
                "median_curve": median_curve(rs),
            }
            if h is not None and all(math.isfinite(r["final"]) for r in rs + fixed):
                entry[f"h{h}"]["versus_fixed"] = paired(rs, fixed)
        decay_cells[f"{o}|{lr}"] = entry

    def wd_rows(lam):
        return sorted((r for r in wd_runs if r["weight_decay"] == lam), key=lambda r: r["seed"])

    wd_cells = {}
    for lam in WEIGHT_DECAYS:
        rs = wd_rows(lam)
        wd_cells[str(lam)] = {
            k: summary_dict([r[k] for r in rs])
            for k in (
                "best_val_epoch",
                "best_val",
                "final_val",
                "final_train",
                "ratio",
                "start_norm",
                "final_norm",
            )
        }
        wd_cells[str(lam)]["median_train_curve"] = median_curve(rs, "train_curve")
        wd_cells[str(lam)]["median_val_curve"] = median_curve(rs, "val_curve")
        if lam > 0:
            wd_cells[str(lam)]["final_val_versus_none"] = paired(rs, wd_rows(0.0), "final_val")
    part = {
        "design": {
            "hovering_rule": "tuning seeds: no run diverged, median final > 0.01, rate above best",
            "hovering": [[o, lr] for o, lr in hovering],
            "best": [[o, lr] for o, lr in best],
            "half_lives": list(HALF_LIVES),
            "main_half_life": MAIN_HALF_LIFE,
            "tail_epochs": TAIL,
            "decay_seeds": list(TEST_SEEDS),
            "epochs": EPOCHS,
            "curve_epochs": list(CURVE_EPOCHS),
            "weight_decays": list(WEIGHT_DECAYS),
            "weight_decay_seeds": list(OVERFIT_SEEDS),
            "overfit_epochs": OVERFIT_EPOCHS,
            "overfit_curve_epochs": list(OVERFIT_CURVE_EPOCHS),
            "noise_level": NOISE_LEVEL,
        },
        "reproduction": {
            "compared": len(checked) + len(wd_checked),
            "mismatched": mismatched + wd_mismatched,
        },
        "decay": decay_cells,
        "weight_decay": wd_cells,
        "runs": {
            "decay": [{k: v for k, v in r.items() if k != "curve"} for r in decay_runs],
            "weight_decay": [
                {k: v for k, v in r.items() if not k.endswith("_curve")} for r in wd_runs
            ],
        },
    }
    part["hypotheses"] = judge_part2(as_json(part))
    return as_json(part)


def judge_part2(p: dict) -> dict:
    d, w = p["decay"], p["weight_decay"]
    h = f"h{MAIN_HALF_LIFE}"
    hovering = [f"{o}|{lr}" for o, lr in p["design"]["hovering"]]
    rescuable = [k for k in hovering if k in ("rmsprop|0.1", "rmsprop|0.3", "adam|1.0")]
    wrecked = [k for k in hovering if k in ("rmsprop|1.0", "rmsprop|3.0")]
    s3_test = {o: c["final"]["median"] for o, c in s3()["analysis"]["test"]["optimizers"].items()}

    def med(k, which):
        return d[k][which]["final"]["median"]

    def lower(k, which):
        v = d[k][which].get("versus_fixed")
        return v is not None and v["ci95"][1] < 0

    lowered = {k: lower(k, h) for k in hovering}
    settled = {
        k: d[k][h]["tail_range"]["median"] < d[k]["fixed"]["tail_range"]["median"] for k in hovering
    }
    best_h = {k: min(HALF_LIVES, key=lambda hl: num(med(k, f"h{hl}"))) for k in rescuable + wrecked}
    rescued = {
        k: num(med(k, f"h{best_h[k]}")) <= 10 * num(s3_test[k.split("|")[0]]) for k in rescuable
    }
    not_rescued = {k: all(num(med(k, f"h{hl}")) > THRESHOLD for hl in HALF_LIVES) for k in wrecked}
    slow = [f"{o}|{lr}" for o, lr in p["design"]["best"] if o != "adam"]
    adam_best = next(f"{o}|{lr}" for o, lr in p["design"]["best"] if o == "adam")
    norms = [w[str(lam)]["final_norm"]["median"] for lam in WEIGHT_DECAYS]
    val_better = {
        str(lam): w[str(lam)]["final_val_versus_none"]["ci95"][1] < 0 for lam in WEIGHT_DECAYS[1:]
    }
    return {
        "H5_reproduction": {"holds": p["reproduction"]["mismatched"] == 0, **p["reproduction"]},
        "H6_decay_lowers_hovering": {
            "holds": sum(lowered.values()) >= len(hovering) - 1,
            "lowered": lowered,
            "median_final_fixed": {k: med(k, "fixed") for k in hovering},
            f"median_final_{h}": {k: med(k, h) for k in hovering},
        },
        "H7_decay_settles": {
            "holds": all(settled.values()),
            "settled": settled,
            "tail_fixed": {k: d[k]["fixed"]["tail_range"]["median"] for k in hovering},
            f"tail_{h}": {k: d[k][h]["tail_range"]["median"] for k in hovering},
        },
        "H8_rescued_within_10x": {
            "holds": all(rescued.values()),
            "rescued": rescued,
            "best_half_life": {k: best_h[k] for k in rescuable},
            "s3_test_median_at_best_rate": s3_test,
        },
        "H9_wrecked_not_rescued": {
            "holds": all(not_rescued.values()),
            "not_rescued": not_rescued,
            "median_final_best_h": {k: med(k, f"h{best_h[k]}") for k in wrecked},
        },
        "H10_decay_slows_the_slow": {
            "holds": all(med(k, h) > med(k, "fixed") for k in slow),
            "median_final_fixed": {k: med(k, "fixed") for k in slow},
            f"median_final_{h}": {k: med(k, h) for k in slow},
        },
        "H11_adam_best_settles": {
            "holds": med(adam_best, "h1000") < med(adam_best, "fixed"),
            "median_final_fixed": med(adam_best, "fixed"),
            "median_final_h1000": med(adam_best, "h1000"),
        },
        "H12_smaller_weights": {
            "holds": all(a > b for a, b in zip(norms, norms[1:], strict=False)),
            "median_final_norm": dict(zip(map(str, WEIGHT_DECAYS), norms, strict=True)),
        },
        "H13_less_overfitting": {
            "holds": w["0.1"]["ratio"]["median"] < 1.5
            and w["0.01"]["ratio"]["median"] < w["0.0"]["ratio"]["median"],
            "median_ratio": {str(lam): w[str(lam)]["ratio"]["median"] for lam in WEIGHT_DECAYS},
        },
        "H14_better_validation": {
            "holds": any(val_better.values()),
            "ci_below_zero": val_better,
            "median_final_val": {
                str(lam): w[str(lam)]["final_val"]["median"] for lam in WEIGHT_DECAYS
            },
        },
        "H15_too_much_underfits": {
            "holds": w["1.0"]["final_train"]["median"] > NOISE_LEVEL,
            "median_final_train": {
                str(lam): w[str(lam)]["final_train"]["median"] for lam in WEIGHT_DECAYS
            },
            "noise_level": NOISE_LEVEL,
        },
    }


PINNED = 0.99  # a hidden unit with |tanh| above this for every input is "pinned" at ±1


def pinned_units(network, x) -> int:
    """How many hidden units of a one-hidden-layer network sit at +1 or −1 for every training
    input: |tanh(w·x + b)| > ``PINNED`` everywhere. Their slope 1 − tanh² is below 0.02 at every
    input, so almost no gradient reaches their weights and they stay pinned. (A first version of
    this post hoc look counted *flat* units, output range below 0.1; that also counted units
    switched off by small weights, whose slope is near 1 and which can come back.)"""
    out = np.tanh(np.asarray(x) @ network.weights[0].T + network.biases[0])
    return int(np.sum(np.abs(out).min(axis=0) > PINNED))


def posthoc_one(key: tuple[str, float, int | None, int]) -> dict:
    """Post hoc (after part 2's results): one decay run again, with its pinned hidden units."""
    optimizer, lr, half_life, seed = key
    settings = {} if half_life is None else {"lr_half_life": half_life}
    config = ToyConfig.for_task(
        "sine",
        optimizer=optimizer,
        learning_rate=lr,
        seed=seed,
        epochs=EPOCHS,
        optimizer_settings=settings,
    )
    learner = ToyLearner(config, make_rng(seed))
    pinned_at = {}
    for epoch in range(1, EPOCHS + 1):
        learner.train_unit()
        if epoch in (100, 500, EPOCHS):
            pinned_at[epoch] = pinned_units(learner.network, learner.x_train)
    return {
        "optimizer": optimizer,
        "lr": lr,
        "half_life": half_life,
        "seed": seed,
        "final": learner.loss(),
        "pinned": pinned_at,
        "largest_bias": float(np.abs(learner.network.biases[0]).max()),
    }


def run_part2_posthoc(part2: dict, workers: int) -> dict:
    """Post hoc: pinned hidden units at epochs 100, 500 and 3,000 in the hovering conditions, fixed
    rate and h = 250, and at the best rates with a fixed rate, seeds 5-14."""
    hovering = [tuple(c) for c in part2["design"]["hovering"]]
    best = [tuple(c) for c in part2["design"]["best"]]
    keys = [(o, lr, h, s) for o, lr in hovering for h in (None, 250) for s in TEST_SEEDS]
    keys += [(o, lr, None, s) for o, lr in best for s in TEST_SEEDS]
    runs = run_all(posthoc_one, keys, workers)
    stored = {
        (r["optimizer"], r["lr"], r["half_life"], r["seed"]): r for r in part2["runs"]["decay"]
    }
    same = sum(
        sig(r["final"]) == stored[(r["optimizer"], r["lr"], r["half_life"], r["seed"])]["final"]
        for r in runs
    )
    cells = {}
    for o, lr in hovering + best:
        for h in (None, 250):
            rs = [r for r in runs if (r["optimizer"], r["lr"], r["half_life"]) == (o, lr, h)]
            if not rs:
                continue
            cells[f"{o}|{lr}|{'fixed' if h is None else f'h{h}'}"] = {
                "median_final": float(np.median([r["final"] for r in rs])),
                "median_pinned": {
                    e: float(np.median([r["pinned"][e] for r in rs])) for e in (100, 500, EPOCHS)
                },
                "median_largest_bias": float(np.median([r["largest_bias"] for r in rs])),
            }
    finals = np.array([r["final"] for r in runs])
    pins = np.array([r["pinned"][EPOCHS] for r in runs])
    return as_json(
        {
            "post_hoc": True,
            "pinned_threshold": PINNED,
            "hidden_units": 16,
            "reproduced_final": {"same": same, "of": len(runs)},
            "cells": cells,
            "runs_above_0_01_with_8_or_more_pinned": int(
                np.sum((finals > THRESHOLD) & (pins >= 8))
            ),
            "runs_above_0_01": int(np.sum(finals > THRESHOLD)),
            "runs_below_0_01_with_8_or_more_pinned": int(
                np.sum((finals < THRESHOLD) & (pins >= 8))
            ),
            "runs_below_0_01": int(np.sum(finals < THRESHOLD)),
        }
    )


# ── part 3 (L4.3): a second task, and a larger validation set ───────────────────────────────

SPIRALS_RATES = (0.0001, 0.0003, *LEARNING_RATES)
SPIRALS_EPOCHS = 2000  # the shipped two-spirals length (ADR-102)
SPIRALS_CURVE_EPOCHS = tuple(e for e in CURVE_EPOCHS if e <= SPIRALS_EPOCHS) + (SPIRALS_EPOCHS,)
ADAM = {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}
EXTRA_VALIDATION = 192  # 12 times S3's 16 validation points


def spirals_between() -> tuple[np.ndarray, np.ndarray]:
    """S2d part 4's held-out points: on each arm, the 99 midpoints between training points."""
    t = np.linspace(0.05, 1.0, 100)
    t = (t[:-1] + t[1:]) / 2
    arm = np.stack([t * np.cos(3 * np.pi * t), t * np.sin(3 * np.pi * t)], axis=1)
    x = np.concatenate([arm, -arm])
    y = np.concatenate([np.zeros(len(t)), np.ones(len(t))]).reshape(-1, 1)
    return x, y


def spirals_score(network, x: np.ndarray, y: np.ndarray) -> dict:
    """S2d part 4's score: MSE, accuracy (right side of 0.5), solved = all right and MSE < 0.01."""
    out = forward(network, x).output
    mse = float(np.mean((out - y) ** 2))
    accuracy = float(np.mean((out > 0.5) == (y > 0.5)))
    return {"loss": mse, "accuracy": accuracy, "solved": accuracy == 1.0 and mse < THRESHOLD}


def run_spirals(key: tuple[str, float, int]) -> dict:
    """One two-spirals run of S3's kind: the shipped network and length, one optimiser and rate."""
    optimizer, lr, seed = key
    config = ToyConfig.for_task(
        "two_spirals",
        optimizer=optimizer,
        learning_rate=lr,
        seed=seed,
        epochs=SPIRALS_EPOCHS,
        optimizer_settings=ADAM if optimizer == "adam" else {},
    )
    learner = ToyLearner(config, make_rng(seed))
    curve = [learner.loss()]
    diverged_at = None
    for epoch in range(1, SPIRALS_EPOCHS + 1):
        result = learner.train_unit()
        if result.diverged:
            diverged_at = epoch
            break
        curve.append(result.metrics["loss"])
    below = next((e for e, loss in enumerate(curve) if loss < THRESHOLD), None)
    if diverged_at is None:
        score = spirals_score(learner.network, learner.x_train, learner.y_train)
        between = spirals_score(learner.network, *spirals_between())["accuracy"]
    else:
        score, between = {"loss": math.inf, "accuracy": 0.0, "solved": False}, 0.0
    return {
        "optimizer": optimizer,
        "lr": lr,
        "seed": seed,
        "final": math.inf if diverged_at is not None else curve[-1],
        "diverged_at": diverged_at,
        "first_below": below,
        "accuracy": score["accuracy"],
        "solved": score["solved"],
        "between_accuracy": between,
        "curve": [curve[e] for e in SPIRALS_CURVE_EPOCHS if e < len(curve)],
    }


def spirals_cell(rows: list[dict]) -> dict:
    return {
        **cell(rows),
        "task_solved": sum(r["solved"] for r in rows),
        "accuracy": summary_dict([r["accuracy"] for r in rows]),
        "between_accuracy": summary_dict([r["between_accuracy"] for r in rows]),
    }


def s2d_spirals() -> dict:
    return json.loads(S2D_RESULTS.read_text(encoding="utf-8"))["part4_two_spirals"]


def run_part3_spirals(workers: int) -> dict:
    """S3 parts A and B on two spirals: ten rates per optimiser on seeds 0-4, each optimiser's
    best on seeds 5-14, paired comparisons; S2d part 4's runs as the reproduction check."""
    sweep_keys = [(o, lr, s) for o in OPTIMIZERS for lr in SPIRALS_RATES for s in TUNE_SEEDS]
    sweep = run_all(run_spirals, sweep_keys, workers)

    def rows(runs, o, lr):
        return sorted(
            (r for r in runs if r["optimizer"] == o and r["lr"] == lr), key=lambda r: r["seed"]
        )

    cells = {
        f"{o}|{lr}": spirals_cell(rows(sweep, o, lr)) for o in OPTIMIZERS for lr in SPIRALS_RATES
    }
    best = {
        o: min(SPIRALS_RATES, key=lambda lr: (cells[f"{o}|{lr}"]["final"]["median"], lr))
        for o in OPTIMIZERS
    }
    test_keys = [(o, best[o], s) for o in OPTIMIZERS for s in TEST_SEEDS]
    if best["adam"] != 0.003:
        test_keys += [("adam", 0.003, s) for s in TEST_SEEDS]  # S2d's confirmation, reproduced
    test = run_all(run_spirals, test_keys, workers)

    # Reproduction: S2d part 4 stored, at epoch 2,000 and per setting, the solved count and the
    # median loss on its tuning seeds 0-4 (Adam 0.003, 0.01, 0.03; SGD 1.0 at width 16) and on
    # its confirmation seeds 5-14 (Adam 0.003).
    old = s2d_spirals()
    checks = []
    for name, entry in old["tuning"].items():
        o, lr, width = name.split("|")
        if width != "16" or float(lr) not in SPIRALS_RATES:
            continue
        rs = rows(sweep, o, float(lr))
        mine = {
            "solved": sum(r["solved"] for r in rs),
            "median_loss": sig(float(np.median([r["final"] for r in rs]))),
        }
        theirs = {k: entry["summary"]["2000"][k] for k in ("solved", "median_loss")}
        checks.append(
            {"setting": name, "seeds": "0-4", "ours": mine, "s2d": theirs, "same": mine == theirs}
        )
    rs = rows(test, "adam", 0.003)
    mine = {
        "solved": sum(r["solved"] for r in rs),
        "median_loss": sig(float(np.median([r["final"] for r in rs]))),
    }
    theirs = {k: old["confirmation"]["2000"][k] for k in ("solved", "median_loss")}
    checks.append(
        {
            "setting": "adam|0.003|16",
            "seeds": "5-14",
            "ours": mine,
            "s2d": theirs,
            "same": mine == theirs,
        }
    )

    at_best = {o: rows(test, o, best[o]) for o in OPTIMIZERS}
    test_cells = {o: {"lr": best[o], **spirals_cell(at_best[o])} for o in OPTIMIZERS}
    ranking = sorted(OPTIMIZERS, key=lambda o: test_cells[o]["final"]["median"])
    comparisons = {}
    for a, b in zip(ranking, ranking[1:], strict=False):
        comparisons[f"{a}-{b}"] = paired(at_best[a], at_best[b])
    for o in OPTIMIZERS:
        if o != "sgd":
            comparisons.setdefault(f"{o}-sgd", paired(at_best[o], at_best["sgd"]))
        if o != "adam":
            comparisons.setdefault(f"adam-{o}", paired(at_best["adam"], at_best[o]))
    usable = {
        o: [lr for lr in SPIRALS_RATES if cells[f"{o}|{lr}"]["final"]["median"] < THRESHOLD]
        for o in OPTIMIZERS
    }
    part = {
        "design": {
            "task": "two_spirals",
            "layer_sizes": [2, 16, 16, 1],
            "rates": list(SPIRALS_RATES),
            "tune_seeds": list(TUNE_SEEDS),
            "test_seeds": list(TEST_SEEDS),
            "epochs": SPIRALS_EPOCHS,
            "curve_epochs": list(SPIRALS_CURVE_EPOCHS),
        },
        "reproduction": {
            "compared": len(checks),
            "mismatched": sum(not c["same"] for c in checks),
            "checks": checks,
        },
        "sweep": cells,
        "best_lr": best,
        "usable": usable,
        "s3_usable": s3()["analysis"]["edges"],
        "test": {o: {**c, "median_curve": median_curve(at_best[o])} for o, c in test_cells.items()},
        "ranking": ranking,
        "comparisons": comparisons,
        "runs": {
            "sweep": [{k: v for k, v in r.items() if k != "curve"} for r in sweep],
            "test": [{k: v for k, v in r.items() if k != "curve"} for r in test],
        },
    }
    part["hypotheses"] = judge_part3_spirals(as_json(part))
    return as_json(part)


def judge_part3_spirals(p: dict) -> dict:
    t, comp = p["test"], p["comparisons"]
    s3_usable = {o: [float(x) for x in v["usable"]] for o, v in p["s3_usable"].items()}
    best = {o: float(v) for o, v in p["best_lr"].items()}
    rates = [float(r) for r in p["design"]["rates"]]
    others = [o for o in OPTIMIZERS if o != "adam"]
    adam_beats = {
        o: (comp.get(f"adam-{o}") or {"ci95": [None, math.inf]})["ci95"][1] < 0 for o in others
    }
    return {
        "H16_reproduction": {
            "holds": p["reproduction"]["mismatched"] == 0,
            "compared": p["reproduction"]["compared"],
            "mismatched": p["reproduction"]["mismatched"],
        },
        "H17_same_ranking": {
            "holds": p["ranking"] == ["adam", "momentum", "rmsprop", "sgd"],
            "ranking": p["ranking"],
            "median_final": {o: t[o]["final"]["median"] for o in OPTIMIZERS},
        },
        "H18_adam_beats_every_other": {
            "holds": p["ranking"][0] == "adam" and all(adam_beats.values()),
            "interval_below_zero": adam_beats,
        },
        "H19_sgd_solves_fewer_than_adam": {
            "holds": t["sgd"]["task_solved"] < t["adam"]["task_solved"],
            "task_solved": {o: t[o]["task_solved"] for o in OPTIMIZERS},
        },
        "H20_best_inside_grid_except_sgd": {
            "holds": all(rates[0] < best[o] < rates[-1] for o in others + ["adam"] if o != "sgd")
            and best["sgd"] == rates[-1],
            "best_lr": best,
        },
        "H21_fewer_usable_rates": {
            "holds": all(len(p["usable"][o]) < len(s3_usable[o]) for o in OPTIMIZERS),
            "usable_spirals": p["usable"],
            "usable_sine": s3_usable,
        },
        "H22_adam_best_is_0_03": {
            "holds": best["adam"] == 0.03,
            "best_lr": best["adam"],
            "median_final": {
                lr: p["sweep"][f"adam|{lr}"]["final"]["median"] for lr in (0.003, 0.01, 0.03, 0.1)
            },
        },
    }


EXTENDED_RATES = (10.0, 30.0, 100.0)  # post hoc: SGD's and Momentum's best was the grid's top


def spirals_confidence(key: tuple[str, float, int]) -> dict:
    """Post hoc: one two-spirals run again, with how sure its output is at the end: z is the
    output neuron's sum before the sigmoid, |z| the distance from the 0.5 boundary in its own
    units (|z| = 5 gives 0.993 or 0.007; the MSE of a right point is then about 0.00005)."""
    optimizer, lr, seed = key
    config = ToyConfig.for_task(
        "two_spirals",
        optimizer=optimizer,
        learning_rate=lr,
        seed=seed,
        epochs=SPIRALS_EPOCHS,
        optimizer_settings=ADAM if optimizer == "adam" else {},
    )
    learner = ToyLearner(config, make_rng(seed))
    for _ in range(SPIRALS_EPOCHS):
        learner.train_unit()
    z = forward(learner.network, learner.x_train).weighted_sums[-1].ravel()
    sign = np.where(learner.y_train.ravel() > 0.5, 1.0, -1.0)
    margin = sign * z  # positive when the point is on the right side
    return {
        "optimizer": optimizer,
        "lr": lr,
        "seed": seed,
        "final": learner.loss(),
        "median_abs_z": float(np.median(np.abs(z))),
        "min_margin": float(margin.min()),
        "largest_output_weight": float(np.abs(learner.network.weights[-1]).max()),
        "between_accuracy": spirals_score(learner.network, *spirals_between())["accuracy"],
    }


def run_part3_posthoc(part3: dict, workers: int) -> dict:
    """Post hoc: (a) SGD and Momentum at 10, 30 and 100 on the tuning seeds, the best rate chosen
    again by S3's rule over the extended grid, and tested on the test seeds; (b) the output's
    confidence at every optimiser's best rate on the test seeds."""
    ext_keys = [
        (o, lr, s) for o in ("sgd", "momentum") for lr in EXTENDED_RATES for s in TUNE_SEEDS
    ]
    ext = run_all(run_spirals, ext_keys, workers)
    cells = {
        f"{o}|{lr}": spirals_cell([r for r in ext if r["optimizer"] == o and r["lr"] == lr])
        for o in ("sgd", "momentum")
        for lr in EXTENDED_RATES
    }
    all_cells = {**part3["sweep"], **as_json(cells)}
    rates = (*SPIRALS_RATES, *EXTENDED_RATES)
    best = {
        o: min(
            (lr for lr in rates if f"{o}|{lr}" in all_cells),
            key=lambda lr: (num(all_cells[f"{o}|{lr}"]["final"]["median"]), lr),
        )
        for o in OPTIMIZERS
    }
    new_test_keys = [
        (o, best[o], s)
        for o in ("sgd", "momentum")
        if best[o] != float(part3["best_lr"][o])
        for s in TEST_SEEDS
    ]
    new_test = run_all(run_spirals, new_test_keys, workers) if new_test_keys else []
    stored = [r for r in part3["runs"]["test"]]
    test_rows = {
        o: sorted(
            (r for r in [*stored, *new_test] if r["optimizer"] == o and float(r["lr"]) == best[o]),
            key=lambda r: r["seed"],
        )
        for o in OPTIMIZERS
    }
    test_cells = {o: {"lr": best[o], **spirals_cell(rs)} for o, rs in test_rows.items()}
    ranking = sorted(OPTIMIZERS, key=lambda o: num(test_cells[o]["final"]["median"]))
    comparisons = {
        f"{a}-{b}": paired(test_rows[a], test_rows[b])
        for a, b in zip(ranking, ranking[1:], strict=False)
    }
    conf_keys = [(o, best[o], s) for o in OPTIMIZERS for s in TEST_SEEDS]
    conf = run_all(spirals_confidence, conf_keys, workers)
    confidence = {
        o: {
            "lr": best[o],
            **{
                k: summary_dict([r[k] for r in conf if r["optimizer"] == o])
                for k in (
                    "final",
                    "median_abs_z",
                    "min_margin",
                    "largest_output_weight",
                    "between_accuracy",
                )
            },
        }
        for o in OPTIMIZERS
    }
    return as_json(
        {
            "post_hoc": True,
            "extended_rates": list(EXTENDED_RATES),
            "extended_sweep": cells,
            "best_lr": best,
            "test": test_cells,
            "ranking": ranking,
            "comparisons": comparisons,
            "confidence": confidence,
            "runs": {
                "extended_sweep": [{k: v for k, v in r.items() if k != "curve"} for r in ext],
                "new_test": [{k: v for k, v in r.items() if k != "curve"} for r in new_test],
                "confidence": conf,
            },
        }
    )


def run_overfit_extra(key: tuple[str, int]) -> dict:
    """S3's overfitting run (``run_overfit``), also measured on ``EXTRA_VALIDATION`` fresh points
    of the same distribution: x uniform on [-pi, pi], y = sin(x) + Gaussian noise of std 0.2,
    from the generator ``child_rng(make_rng(seed), "s3b_validation")``, which training never
    touches, so the training is S3's exactly."""
    network, seed = key
    learner = ToyLearner(
        ToyConfig.for_task(
            "noisy_sine", layer_sizes=OVERFIT_NETWORKS[network], seed=seed, epochs=OVERFIT_EPOCHS
        ),
        make_rng(seed),
    )
    rng = child_rng(make_rng(seed), "s3b_validation")
    x = rng.uniform(-math.pi, math.pi, size=(EXTRA_VALIDATION, 1))
    y = np.sin(x) + NOISY_SINE_NOISE * rng.standard_normal((EXTRA_VALIDATION, 1))
    perfect = float(np.mean((np.sin(x) - y) ** 2))  # the loss of the true curve on these points

    def extra() -> float:
        return float(np.mean((forward(learner.network, x).output - y) ** 2))

    train, val, big = [learner.loss()], [learner.val_loss()], [extra()]
    for _ in range(OVERFIT_EPOCHS):
        metrics = learner.train_unit().metrics
        train.append(metrics["loss"])
        val.append(metrics["val_loss"])
        big.append(extra())
    best16, best192 = int(np.argmin(val)), int(np.argmin(big))
    return {
        "network": network,
        "seed": seed,
        "final_train": train[-1],
        "best_val_epoch": best16,
        "best_val": val[best16],
        "final_val": val[-1],
        "ratio": val[-1] / val[best16],
        "best_val192_epoch": best192,
        "best_val192": big[best192],
        "final_val192": big[-1],
        "ratio192": big[-1] / big[best192],
        "val192_at_best16": big[best16],
        "perfect192": perfect,
        "val_curve": [val[e] for e in OVERFIT_CURVE_EPOCHS],
        "val192_curve": [big[e] for e in OVERFIT_CURVE_EPOCHS],
        "train_curve": [train[e] for e in OVERFIT_CURVE_EPOCHS],
    }


def run_part3_validation(workers: int) -> dict:
    keys = [(n, s) for n in OVERFIT_NETWORKS for s in OVERFIT_SEEDS]
    runs = run_all(run_overfit_extra, keys, workers)
    s3_over = {(r["network"], r["seed"]): r for r in s3()["runs"]["overfit"]}
    over_keys = ("best_val_epoch", "best_val", "final_val", "final_train", "ratio")
    mismatched = sum(
        any(sig(r[k]) != s3_over[(r["network"], r["seed"])][k] for k in over_keys) for r in runs
    )
    nets = {}
    for n in OVERFIT_NETWORKS:
        rs = sorted((r for r in runs if r["network"] == n), key=lambda r: r["seed"])
        rel = [abs(r["final_val"] / r["final_val192"] - 1) for r in rs]
        epoch_factor = [max(r["best_val_epoch"], 1) / max(r["best_val192_epoch"], 1) for r in rs]
        nets[n] = {
            "layer_sizes": list(OVERFIT_NETWORKS[n]),
            **{
                k: summary_dict([r[k] for r in rs])
                for k in (
                    "final_train",
                    "best_val_epoch",
                    "best_val",
                    "final_val",
                    "ratio",
                    "best_val192_epoch",
                    "best_val192",
                    "final_val192",
                    "ratio192",
                    "val192_at_best16",
                    "perfect192",
                )
            },
            "ratio_at_least_1_5": sum(r["ratio"] >= 1.5 for r in rs),
            "ratio192_at_least_1_5": sum(r["ratio192"] >= 1.5 for r in rs),
            "ratio_within_1_2": sum(r["ratio"] <= 1.2 for r in rs),
            "ratio192_within_1_2": sum(r["ratio192"] <= 1.2 for r in rs),
            "relative_gap_16_vs_192": summary_dict(rel),
            "best_epoch_factor_16_over_192": summary_dict(epoch_factor),
            "best_epoch_off_by_1_5": sum(f > 1.5 or f < 1 / 1.5 for f in epoch_factor),
            "median_val_curve": median_curve(rs, "val_curve"),
            "median_val192_curve": median_curve(rs, "val192_curve"),
            "median_train_curve": median_curve(rs, "train_curve"),
        }
    big = sorted((r for r in runs if r["network"] == "big"), key=lambda r: r["seed"])
    small = sorted((r for r in runs if r["network"] == "small"), key=lambda r: r["seed"])
    part = {
        "design": {
            "extra_validation_points": EXTRA_VALIDATION,
            "s3_validation_points": 16,
            "training_points": 48,
            "seeds": list(OVERFIT_SEEDS),
            "epochs": OVERFIT_EPOCHS,
            "curve_epochs": list(OVERFIT_CURVE_EPOCHS),
            "generator": "child_rng(make_rng(seed), 's3b_validation')",
            "noise_level": NOISE_LEVEL,
        },
        "reproduction": {"compared": len(runs), "mismatched": mismatched},
        "networks": nets,
        "big_minus_small_final_val192": paired(big, small, "final_val192"),
        "big_minus_small_final_val16": paired(big, small, "final_val"),
        "runs": [{k: v for k, v in r.items() if not k.endswith("_curve")} for r in runs],
    }
    part["hypotheses"] = judge_part3_validation(as_json(part))
    return as_json(part)


def judge_part3_validation(p: dict) -> dict:
    b, s = p["networks"]["big"], p["networks"]["small"]
    return {
        "H23_reproduction": {"holds": p["reproduction"]["mismatched"] == 0, **p["reproduction"]},
        "H24_big_still_overfits": {
            "holds": b["ratio192_at_least_1_5"] >= 8 and b["ratio192"]["median"] >= 2,
            "ratio192_at_least_1_5": b["ratio192_at_least_1_5"],
            "median_ratio192": b["ratio192"]["median"],
            "median_ratio16": b["ratio"]["median"],
        },
        "H25_small_does_not": {
            "holds": s["ratio192_within_1_2"] >= 6,
            "ratio192_within_1_2": s["ratio192_within_1_2"],
            "median_ratio192": s["ratio192"]["median"],
        },
        "H26_sixteen_points_are_noisy": {
            "holds": b["relative_gap_16_vs_192"]["median"] > 0.2
            and b["best_epoch_off_by_1_5"] >= 3,
            "median_relative_gap": b["relative_gap_16_vs_192"]["median"],
            "best_epoch_off_by_1_5": b["best_epoch_off_by_1_5"],
        },
        "H27_big_worse_than_small": {
            "holds": p["big_minus_small_final_val192"]["ci95"][0] > 0,
            **p["big_minus_small_final_val192"],
        },
    }


def num(x) -> float:
    """A JSON number back as a float ("inf" -> inf)."""
    return math.inf if x == "inf" else float(x)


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


def figure_part2(p: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = p["design"]["curve_epochs"]
    keys = [f"{o}|{lr}" for o, lr in p["design"]["hovering"] + p["design"]["best"]]
    cols = 5
    fig, axes = plt.subplots(2, cols, figsize=(16, 6.4), sharex=True)
    shades = {"fixed": "#555555", "h1000": "#9ecae1", "h500": "#3182bd", "h250": "#08519c"}
    for ax, k in zip(axes.flat, keys, strict=False):
        entry = p["decay"][k]
        for which, colour in shades.items():
            curve = [num(v) for v in entry[which]["median_curve"]]
            label = "fixed rate" if which == "fixed" else f"h = {which[1:]}"
            ax.plot(epochs[: len(curve)], curve, color=colour, lw=1.6, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        o, lr = k.split("|")
        ax.set_title(f"{o} {lr} ({entry['kind']})", fontsize=9)
        ax.axhline(THRESHOLD, color="#bbb", lw=0.8, ls="--")
        ax.grid(True, which="major", color="#eee", lw=0.6)
    for ax in axes.flat[len(keys) :]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.supxlabel("epoch (log)")
    fig.supylabel("median training loss, seeds 5-14 (log)")
    fig.suptitle("S3b part 2: the rate halving every h steps, against a fixed rate (sine)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "s3b_part2_lr_decay.png", dpi=130)
    plt.close(fig)

    w = p["weight_decay"]
    lams = WEIGHT_DECAYS
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    epochs = p["design"]["overfit_curve_epochs"]
    blues = ["#555555", "#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    for lam, colour in zip(lams, blues, strict=True):
        axes[0].plot(
            epochs, w[str(lam)]["median_val_curve"], color=colour, lw=1.6, label=f"λ = {lam}"
        )
        axes[0].plot(epochs, w[str(lam)]["median_train_curve"], color=colour, lw=1, ls=":")
    axes[0].axhline(NOISE_LEVEL, color="#bbb", lw=0.8, ls="--")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch (log)")
    axes[0].set_ylabel("median loss (solid validation, dotted training)")
    axes[0].legend(frameon=False, fontsize=8)
    x = np.arange(len(lams))
    for ax, key, label in (
        (axes[1], "final_norm", "‖θ‖ after 5,000 epochs"),
        (axes[2], "ratio", "final / best validation loss"),
    ):
        med = [w[str(lam)][key]["median"] for lam in lams]
        lo = [w[str(lam)][key]["q1"] for lam in lams]
        hi = [w[str(lam)][key]["q3"] for lam in lams]
        ax.bar(x, med, color=blues, edgecolor="#333", lw=0.6)
        ax.errorbar(
            x,
            med,
            yerr=[np.subtract(med, lo), np.subtract(hi, med)],
            fmt="none",
            ecolor="#333",
            capsize=3,
        )
        ax.set_xticks(x, [str(lam) for lam in lams])
        ax.set_xlabel("weight decay λ")
        ax.set_ylabel(label + " (median, IQR)")
    axes[2].axhline(1.5, color="#bbb", lw=0.8, ls="--")
    fig.suptitle("S3b part 2: weight decay on S3's overfitting network (noisy_sine, seeds 0-9)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "s3b_part2_weight_decay.png", dpi=130)
    plt.close(fig)


def figure_part3(spirals: dict | None, validation: dict | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if spirals is not None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        rates = spirals["design"]["rates"]
        old = s3()["analysis"]["sweep"]
        for o in OPTIMIZERS:
            med = [num(spirals["sweep"][f"{o}|{lr}"]["final"]["median"]) for lr in rates]
            med = [m if m < 1e6 else np.nan for m in med]
            axes[0].plot(rates, med, color=COLOURS[o], marker="o", lw=2, label=f"{o} (spirals)")
            sine = [num(old[f"{o}|{lr}"]["final"]["median"]) for lr in LEARNING_RATES]
            sine = [m if m < 1e6 else np.nan for m in sine]
            axes[0].plot(LEARNING_RATES, sine, color=COLOURS[o], lw=1, ls=":", alpha=0.8)
        axes[0].axhline(THRESHOLD, color="#888", lw=1, ls="--")
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[0].set_xlabel("learning rate (log); dotted: S3's sine sweep")
        axes[0].set_ylabel("median final loss, seeds 0-4 (log)")
        axes[0].legend(frameon=False, fontsize=8)
        epochs = spirals["design"]["curve_epochs"]
        for o in OPTIMIZERS:
            curve = [num(v) for v in spirals["test"][o]["median_curve"]]
            lr = spirals["best_lr"][o]
            axes[1].plot(epochs[: len(curve)], curve, color=COLOURS[o], lw=2, label=f"{o} {lr}")
        axes[1].axhline(THRESHOLD, color="#888", lw=1, ls="--")
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("epoch (log)")
        axes[1].set_ylabel("median training loss at the best rate, seeds 5-14 (log)")
        axes[1].legend(frameon=False, fontsize=8)
        fig.suptitle("S3b part 3: S3's optimiser comparison on two spirals [2, 16, 16, 1]")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "s3b_part3_spirals.png", dpi=130)
        plt.close(fig)
    if validation is not None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
        epochs = validation["design"]["curve_epochs"]
        for ax, n in zip(axes, ("big", "small"), strict=True):
            net = validation["networks"][n]
            ax.plot(
                epochs, net["median_train_curve"], color="#999", lw=1, ls=":", label="training (48)"
            )
            ax.plot(
                epochs,
                net["median_val_curve"],
                color="#eb6834",
                lw=1.4,
                label="S3's validation (16)",
            )
            ax.plot(
                epochs,
                net["median_val192_curve"],
                color="#2a78d6",
                lw=2,
                label="fresh validation (192)",
            )
            ax.axhline(NOISE_LEVEL, color="#bbb", lw=0.8, ls="--")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("epoch (log)")
            ax.set_title(f"{n} network {net['layer_sizes']}", fontsize=10)
        axes[0].set_ylabel("median loss over seeds 0-9 (log)")
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle("S3b part 3: S3's overfitting runs measured on 192 fresh points")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "s3b_part3_validation.png", dpi=130)
        plt.close(fig)


# ── main ────────────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rmsprop", action="store_true", help="part 1 (L4.1): RMSProp")
    parser.add_argument("--decay", action="store_true", help="part 2 (L4.2): both decays")
    parser.add_argument("--decay-posthoc", action="store_true", help="part 2: pinned units")
    parser.add_argument("--spirals", action="store_true", help="part 3 (L4.3): two spirals")
    parser.add_argument("--validation", action="store_true", help="part 3 (L4.3): 192 points")
    parser.add_argument("--spirals-posthoc", action="store_true", help="part 3: post hoc")
    parser.add_argument("--figures", action="store_true", help="draw the figures")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    results = {}
    if RESULTS_FILE.exists():
        results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    if args.rmsprop:
        results["part1_rmsprop_small_rates"] = run_part1(args.workers)
    if args.decay:
        results["part2_decay"] = run_part2(args.workers)
    if args.decay_posthoc:
        results["part2_decay_posthoc"] = run_part2_posthoc(results["part2_decay"], args.workers)
        print(json.dumps({k: v for k, v in results["part2_decay_posthoc"].items()}, indent=1))
    if args.spirals:
        results["part3_spirals"] = run_part3_spirals(args.workers)
    if args.validation:
        results["part3_validation"] = run_part3_validation(args.workers)
    if args.spirals_posthoc:
        results["part3_spirals_posthoc"] = run_part3_posthoc(results["part3_spirals"], args.workers)
    if any(
        (
            args.rmsprop,
            args.decay,
            args.decay_posthoc,
            args.spirals,
            args.validation,
            args.spirals_posthoc,
        )
    ):
        text = json.dumps(results, indent=1) + "\n"
        RESULTS_FILE.write_text(text, encoding="utf-8", newline="\n")
    for key, part in results.items():
        if "hypotheses" in part:
            print(key, json.dumps(part["hypotheses"], indent=1))
    if args.figures:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        if "part1_rmsprop_small_rates" in results:
            figure_part1(results["part1_rmsprop_small_rates"])
        if "part2_decay" in results:
            figure_part2(results["part2_decay"])
        if "part3_spirals" in results or "part3_validation" in results:
            figure_part3(results.get("part3_spirals"), results.get("part3_validation"))
        print(f"figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
