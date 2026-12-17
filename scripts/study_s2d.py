"""Study S2d: learning by backpropagation, continued (limitations Phase 3, docs/studies/S2d.md).

Run from the repository root:

    uv run python scripts/study_s2d.py --he                 # part 1 (L3.1): ReLU with He
    uv run python scripts/study_s2d.py --sigmoid            # part 2 (L3.2): sigmoid's rates
    uv run python scripts/study_s2d.py --fresh-seeds --widths --batches   # part 3 (L3.3)
    uv run python scripts/study_s2d.py --spirals            # part 4 (L3.4): two spirals
    uv run --with matplotlib python scripts/study_s2d.py --figures   # redraw from the results

S2b (task 3.9) trained small networks on the toy tasks sine and XOR with full-batch gradient
descent, Xavier starting weights, one width per task and 10 seeds, and compared the hidden
activations sigmoid, tanh, ReLU and linear at depths 1, 3 and 5. S2d repeats it with one thing
changed at a time, one part per limitation of Phase 3:

* part 1 (L3.1): ReLU with He starting weights beside ReLU with Xavier, S2b's rates plus one
  smaller rate;
* part 2 (L3.2): sigmoid at S2b's rates plus three larger ones, for 30,000 epochs;
* part 3 (L3.3): S2b's best rates on 30 fresh seeds, three more widths per task, minibatches;
* part 4 (L3.4): the two-spirals config checked, and settings that solve it searched for.

One function, ``run_one``, trains every run: with S2b's settings it is S2b's ``run_one`` (a guard
test checks that), and it also takes a starting-weight scheme, a width, a batch size and a longer
budget. A seed fixes the data, the starting weights and the batch order, and the same seeds are
used for every condition, so comparisons are paired. Every number depends only on its own run,
so spreading the runs over worker processes changes nothing. Results go to
``docs/studies/S2d_results.json`` (one key per part), figures to ``docs/studies/figures/``.
"""

import argparse
import functools
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from study_s2b import (  # noqa: E402  (the S2b script sits beside this one)
    THRESHOLD,
    bootstrap_median_difference,
    hidden_stats,
    log10_or_inf,
    quartiles,
    sig,
)

from neurodrive.core.nn.forward import forward  # noqa: E402
from neurodrive.core.rng import make_rng  # noqa: E402
from neurodrive.learn.supervised.train_toy import ToyConfig, ToyLearner  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S2d_results.json"
S2B_RESULTS = ROOT / "docs" / "studies" / "S2b_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"

# S2b's fixed settings per task (its TASKS), repeated so S2d can change them one at a time.
S2B = {
    "sine": {"n_in": 1, "width": 16, "output": "linear", "lrs": (0.01, 0.03, 0.1, 0.3)},
    "xor": {"n_in": 2, "width": 8, "output": "sigmoid", "lrs": (0.1, 0.3, 1.0, 3.0)},
}
TASKS = tuple(S2B)
DEPTHS = (1, 3, 5)
SEEDS = tuple(range(10))
EPOCHS = 3000


def layer_sizes(task: str, depth: int, width: int | None = None) -> tuple[int, ...]:
    t = S2B[task]
    return (t["n_in"], *([width or t["width"]] * depth), 1)


def make_config(key: dict) -> ToyConfig:
    """The ToyConfig of one run; ``key`` holds task, depth, activation, lr, seed and optionally
    init (default xavier), width (default S2b's), batch (default None = full batch), epochs."""
    task = key["task"]
    return ToyConfig(
        task,
        layer_sizes(task, key["depth"], key.get("width")),
        hidden_activation=key["activation"],
        output_activation=S2B[task]["output"],
        learning_rate=key["lr"],
        epochs=key.get("epochs", EPOCHS),
        seed=key["seed"],
        init_scheme=key.get("init", "xavier"),
        batch_size=key.get("batch"),
        tag=f"s2d_{key['activation']}_d{key['depth']}_s{key['seed']}",
    )


def run_one(key: dict) -> dict:
    """Train one run in memory and measure it the way S2b does.

    Returns the key plus: final_loss (+inf if diverged), solved (final < 0.01),
    epochs_to_threshold (first epoch with loss < 0.01, or None), diverged_at, rho (first weight
    layer's gradient size over the output layer's at epoch 1), the saturated / dead shares at the
    start and the end, the start's output on the training inputs (``output_start``, only when
    ``key["keep_output"]``), and ``loss_at``: the loss after each epoch listed in
    ``key["loss_at"]`` (+inf from a divergence on).
    """
    config = make_config(key)
    learner = ToyLearner(config, make_rng(key["seed"]))
    x = learner.dataset.x
    start = hidden_stats(learner.network, x)
    output_start = forward(learner.network, x).output.ravel() if key.get("keep_output") else None
    keep = set(key.get("loss_at", ()))
    loss_at: dict[int, float] = {}
    loss = learner.loss()
    first_below = 0 if loss < THRESHOLD else None
    rho = None
    diverged_at = None
    for epoch in range(1, config.epochs + 1):
        result = learner.train_unit()
        if result.diverged:
            diverged_at = epoch
            break
        if epoch == 1:
            norms = result.metrics["grad_norm"]
            rho = norms[0] / norms[-1] if norms[-1] > 0 else math.inf
        loss = result.metrics["loss"]
        if first_below is None and loss < THRESHOLD:
            first_below = epoch
        if epoch in keep:
            loss_at[epoch] = loss
    for epoch in keep:
        loss_at.setdefault(epoch, math.inf)
    final = math.inf if diverged_at else loss
    end = hidden_stats(learner.network, x)
    out = {
        **{k: v for k, v in key.items() if k not in ("loss_at", "keep_output")},
        "final_loss": final,
        "solved": final < THRESHOLD,
        "epochs_to_threshold": first_below,
        "diverged_at": diverged_at,
        "rho": rho,
        "saturated_start": start["saturated"],
        "dead_start": start["dead"],
        "saturated_end": end["saturated"],
        "dead_end": end["dead"],
        "loss_at": {str(k): loss_at[k] for k in sorted(loss_at)},
    }
    if output_start is not None:
        out["output_start"] = output_start.tolist()
    return out


def run_all(keys: list[dict], workers: int) -> list[dict]:
    print(f"{len(keys)} training runs on {workers} worker processes ...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_one, keys, chunksize=2))


# ── shared analysis ─────────────────────────────────────────────────────────────────────────


def condition_key(run: dict, fields: tuple[str, ...]) -> str:
    return "|".join(str(run[f]) for f in fields)


def summarise(rows: list[dict]) -> dict:
    """Median and IQR over the seeds of one condition (rows sorted by seed)."""
    finals = [r["final_loss"] for r in rows]
    med, q1, q3 = quartiles(finals)
    epochs = [
        r["epochs_to_threshold"] if r["epochs_to_threshold"] is not None else math.inf for r in rows
    ]
    rho = [r["rho"] for r in rows if r["rho"] is not None]
    out = {
        "seeds": [r["seed"] for r in rows],
        "final_loss": dict(zip(("median", "q1", "q3"), (med, q1, q3), strict=True)),
        "finals": finals,
        "solved": sum(r["solved"] for r in rows),
        "diverged": sum(r["diverged_at"] is not None for r in rows),
        "epochs_to_threshold": quartiles(epochs)[0],
        "rho": dict(zip(("median", "q1", "q3"), quartiles(rho), strict=True)) if rho else None,
    }
    for name in ("saturated_start", "saturated_end", "dead_start", "dead_end"):
        values = [r[name] for r in rows if r[name] is not None]
        out[name] = quartiles(values)[0] if values else None
    if rows[0]["loss_at"]:
        out["loss_at"] = {
            e: dict(
                zip(("median", "q1", "q3"), quartiles([r["loss_at"][e] for r in rows]), strict=True)
            )
            | {"solved": sum(r["loss_at"][e] < THRESHOLD for r in rows)}
            for e in rows[0]["loss_at"]
        }
    return out


def group(runs: list[dict], fields: tuple[str, ...]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in runs:
        out.setdefault(condition_key(r, fields), []).append(r)
    for rows in out.values():
        rows.sort(key=lambda r: r["seed"])
    return out


def best_rate(conditions: dict, prefix: str, lrs) -> float:
    """The rate with the lowest median final loss among ``prefix|lr`` (ties: the smaller rate)."""
    return min(lrs, key=lambda lr: (conditions[f"{prefix}|{lr}"]["final_loss"]["median"], lr))


@functools.cache
def s2b() -> dict:
    return json.loads(S2B_RESULTS.read_text(encoding="utf-8"))


def s2b_runs(activation: str) -> dict[tuple, dict]:
    """S2b's per-run records of one activation, by (task, depth, lr, seed)."""
    return {
        (r["task"], r["depth"], float(r["lr"]), r["seed"]): r
        for r in s2b()["runs"]
        if r["activation"] == activation
    }


def matches_s2b(run: dict, old: dict, fields: tuple[str, ...]) -> bool:
    """True when every field of ``run``, rounded as S2b rounded it, equals S2b's record."""
    return all(sig(run[f]) == old[f] for f in fields)


def s2b_best(task: str, depth: int, activation: str) -> dict:
    """S2b's summary of one activation at its best rate (median final loss, solved, rate)."""
    r = s2b()["analysis"]
    lr = r["best_lr"][f"{task}|{depth}|{activation}"]
    c = r["conditions"][f"{task}|{depth}|{activation}|{lr}"]
    final = c["final_loss"]["median"]
    return {
        "lr": lr,
        "median_final_loss": math.inf if final == "inf" else final,
        "solved": c["solved"],
    }


def as_json(value):
    """Round floats to 4 significant digits; inf becomes "inf" (as S2b's results file)."""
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


# ── part 1 (L3.1): ReLU with He starting weights ───────────────────────────────────────────

PART1_LRS = {"sine": (0.003, 0.01, 0.03, 0.1, 0.3), "xor": (0.03, 0.1, 0.3, 1.0, 3.0)}
PART1_INITS = ("xavier", "he")


def scale_factor(task: str, depth: int) -> float:
    """K = c_1 c_2 ... c_L, with c = a_He / a_Xavier = sqrt((n_in + n_out) / n_in) per layer.

    With zero biases a ReLU network is positively homogeneous, so the He network (the same
    uniform draws, each layer scaled by its c) computes exactly K times the Xavier network's
    output at the start, when the output layer is linear (sine). For XOR the sigmoid output
    receives K times the Xavier network's weighted sum.
    """
    sizes = layer_sizes(task, depth)
    return float(np.prod([math.sqrt((a + b) / a) for a, b in zip(sizes, sizes[1:], strict=False)]))


def part1_keys() -> list[dict]:
    return [
        {
            "task": task,
            "depth": depth,
            "activation": "relu",
            "init": init,
            "lr": lr,
            "seed": seed,
            "keep_output": True,
        }
        for task in TASKS
        for depth in DEPTHS
        for init in PART1_INITS
        for lr in PART1_LRS[task]
        for seed in SEEDS
    ]


def run_part1(workers: int) -> dict:
    runs = run_all(part1_keys(), workers)
    old = s2b_runs("relu")
    fields = ("final_loss", "solved", "epochs_to_threshold", "rho", "dead_start", "dead_end")
    compared = mismatched = 0
    for r in runs:
        k = (r["task"], r["depth"], r["lr"], r["seed"])
        if r["init"] == "xavier" and k in old:
            compared += 1
            mismatched += not matches_s2b(r, old[k], fields)
    by = {(r["task"], r["depth"], r["init"], r["lr"], r["seed"]): r for r in runs}
    homogeneity = []
    for task in TASKS:
        for depth in DEPTHS:
            k_theory = scale_factor(task, depth)
            for lr in PART1_LRS[task]:
                for seed in SEEDS:
                    he, xa = (
                        by[(task, depth, "he", lr, seed)],
                        by[(task, depth, "xavier", lr, seed)],
                    )
                    o_he, o_xa = np.array(he["output_start"]), np.array(xa["output_start"])
                    if task == "sine":
                        ratio_err = float(
                            np.max(np.abs(o_he - k_theory * o_xa)) / np.max(np.abs(k_theory * o_xa))
                        )
                    else:  # sigmoid output: compare the weighted sums, logit(o)
                        z_he, z_xa = np.log(o_he / (1 - o_he)), np.log(o_xa / (1 - o_xa))
                        ratio_err = float(
                            np.max(np.abs(z_he - k_theory * z_xa)) / np.max(np.abs(k_theory * z_xa))
                        )
                    homogeneity.append(
                        {
                            "task": task,
                            "depth": depth,
                            "lr": lr,
                            "seed": seed,
                            "same_dead_start": he["dead_start"] == xa["dead_start"],
                            "output_ratio_error": ratio_err,
                        }
                    )
    for r in runs:
        r.pop("output_start", None)
    groups = group(runs, ("task", "depth", "init", "lr"))
    conditions = {k: summarise(v) for k, v in groups.items()}
    best = {
        f"{t}|{d}|{i}": best_rate(conditions, f"{t}|{d}|{i}", PART1_LRS[t])
        for t in TASKS
        for d in DEPTHS
        for i in PART1_INITS
    }
    comparisons = {}
    for t in TASKS:
        for d in DEPTHS:
            he = groups[f"{t}|{d}|he|{best[f'{t}|{d}|he']}"]
            xa = groups[f"{t}|{d}|xavier|{best[f'{t}|{d}|xavier']}"]
            comparisons[f"{t}|{d}"] = {
                "log10_final_loss_he_minus_xavier": bootstrap_median_difference(
                    [log10_or_inf(r["final_loss"]) for r in he],
                    [log10_or_inf(r["final_loss"]) for r in xa],
                ),
                # rho does not depend on the rate: compare at the same (smallest) rate
                "log10_rho_he_minus_xavier": bootstrap_median_difference(
                    [log10_or_inf(r["rho"]) for r in groups[f"{t}|{d}|he|{PART1_LRS[t][0]}"]],
                    [log10_or_inf(r["rho"]) for r in groups[f"{t}|{d}|xavier|{PART1_LRS[t][0]}"]],
                ),
            }
    part = {
        "design": {
            "lrs": {t: list(v) for t, v in PART1_LRS.items()},
            "inits": list(PART1_INITS),
            "depths": list(DEPTHS),
            "seeds": list(SEEDS),
            "epochs": EPOCHS,
            "widths": {t: S2B[t]["width"] for t in TASKS},
            "scale_factor_K": {f"{t}|{d}": scale_factor(t, d) for t in TASKS for d in DEPTHS},
        },
        "reproduction": {"compared": compared, "mismatched": mismatched},
        "homogeneity": {
            "runs": len(homogeneity),
            "same_dead_start": sum(h["same_dead_start"] for h in homogeneity),
            "max_output_ratio_error": max(h["output_ratio_error"] for h in homogeneity),
        },
        "conditions": conditions,
        "best_lr": best,
        "comparisons": comparisons,
        "s2b_reference": {
            f"{t}|{d}|{a}": s2b_best(t, d, a)
            for t in TASKS
            for d in DEPTHS
            for a in ("tanh", "relu")
        },
    }
    part["hypotheses"] = judge_part1(part)
    return as_json(part)


def judge_part1(p: dict) -> dict:
    c, best, ref = p["conditions"], p["best_lr"], p["s2b_reference"]
    rho_factor = {}
    for t in TASKS:
        for d in DEPTHS:
            lr = PART1_LRS[t][0]
            rho_factor[f"{t}|{d}"] = (
                c[f"{t}|{d}|xavier|{lr}"]["rho"]["median"] / c[f"{t}|{d}|he|{lr}"]["rho"]["median"]
            )
    h3 = all(
        (2 <= rho_factor[f"sine|{d}"] <= 8) and (1.3 <= rho_factor[f"xor|{d}"] <= 4) for d in DEPTHS
    )
    smaller = sum(best[f"{t}|{d}|he"] <= best[f"{t}|{d}|xavier"] for t in TASKS for d in DEPTHS)

    def at_best(t, d, i):
        return c[f"{t}|{d}|{i}|{best[f'{t}|{d}|{i}']}"]

    sine_below_tanh = {
        d: at_best("sine", d, "he")["final_loss"]["median"]
        < ref[f"sine|{d}|tanh"]["median_final_loss"]
        for d in DEPTHS
    }
    xor_solved = {d: at_best("xor", d, "he")["solved"] for d in DEPTHS}
    within3 = {}
    for t in TASKS:
        for d in DEPTHS:
            a = at_best(t, d, "he")["final_loss"]["median"]
            b = at_best(t, d, "xavier")["final_loss"]["median"]
            within3[f"{t}|{d}"] = (max(a, b) / min(a, b)) <= 3 if min(a, b) > 0 else False
    stuck_he = c["xor|5|he|3.0"]["solved"]
    return {
        "H1_reproduction": {"holds": p["reproduction"]["mismatched"] == 0, **p["reproduction"]},
        "H2_homogeneity": {
            "holds": p["homogeneity"]["same_dead_start"] == p["homogeneity"]["runs"]
            and p["homogeneity"]["max_output_ratio_error"] < 1e-9,
            **p["homogeneity"],
        },
        "H3_rho_falls": {"holds": h3, "xavier_over_he": rho_factor},
        "H4_smaller_best_rate": {"holds": smaller >= 5, "cases_he_rate_not_larger": smaller},
        "H5_sine_below_tanh": {
            "holds": all(sine_below_tanh.values()),
            "per_depth": sine_below_tanh,
        },
        "H6_xor_solved": {
            "holds": all(v >= 8 for v in xor_solved.values()),
            "per_depth": xor_solved,
        },
        "H7_same_quality": {"holds": sum(within3.values()) >= 5, "within_factor_3": within3},
        "H8_large_steps_still_kill": {"holds": stuck_he <= 2, "he_xor_d5_rate3_solved": stuck_he},
    }


def kinks(network) -> np.ndarray:
    """Where each first-layer ReLU neuron of a 1-input network switches on: x* = -b / w.

    With one input, neuron j's weighted sum is w_j x + b_j, which crosses 0 at x* = -b_j / w_j.
    In a network with one hidden layer these are exactly the places where the output's slope
    can change, so a piecewise-linear fit of sine on [-pi, pi] needs them spread over that range.
    """
    w, b = network.weights[0].ravel(), network.biases[0]
    with np.errstate(divide="ignore"):
        return -b / w


def posthoc_one(key: dict) -> dict:
    """One sine, depth-1 ReLU run: its starting loss and its kinks at the end (post hoc, L3.1)."""
    learner = ToyLearner(make_config(key), make_rng(key["seed"]))
    start_loss = learner.loss()
    for _ in range(EPOCHS):
        if learner.train_unit().diverged:
            break
    k = kinks(learner.network)
    inside = k[np.abs(k) < math.pi]
    return {
        **key,
        "start_loss": start_loss,
        "final_loss": learner.loss(),
        "kinks_inside": float(np.mean(np.abs(k) < math.pi)),
        "kink_spread": float(np.std(inside)) if len(inside) > 1 else 0.0,
        "mean_abs_w1": float(np.mean(np.abs(learner.network.weights[0]))),
    }


def run_part1_posthoc(workers: int, best: dict) -> dict:
    """Why He is worse on sine (written after part 1's results): sine, depth 1, both schemes, at
    each scheme's best rate and at the shared rate 0.03; starting loss and where the kinks end."""
    rates = {"xavier": best["sine|1|xavier"], "he": best["sine|1|he"]}
    keys = [
        {"task": "sine", "depth": 1, "activation": "relu", "init": init, "lr": lr, "seed": seed}
        for init in PART1_INITS
        for lr in sorted({rates[init], 0.03})
        for seed in SEEDS
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(posthoc_one, keys))
    out = {"uniform_spread": math.pi / math.sqrt(3)}
    for init in PART1_INITS:
        for lr in sorted({rates[init], 0.03}):
            rows = [r for r in runs if r["init"] == init and r["lr"] == lr]
            out[f"{init}|{lr}"] = {
                name: quartiles([r[name] for r in rows])[0]
                for name in (
                    "start_loss",
                    "final_loss",
                    "kinks_inside",
                    "kink_spread",
                    "mean_abs_w1",
                )
            }
    return out


# ── part 2 (L3.2): sigmoid with larger rates and ten times the epochs ──────────────────────

PART2_LRS = {
    "sine": (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
    "xor": (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
}
PART2_EPOCHS = 30_000
PART2_CHECKPOINTS = (3000, 10_000, 30_000)


def part2_keys() -> list[dict]:
    return [
        {
            "task": task,
            "depth": depth,
            "activation": "sigmoid",
            "lr": lr,
            "seed": seed,
            "epochs": PART2_EPOCHS,
            "loss_at": PART2_CHECKPOINTS,
        }
        for task in TASKS
        for depth in DEPTHS
        for lr in PART2_LRS[task]
        for seed in SEEDS
    ]


def best_rate_at(conditions: dict, prefix: str, lrs, epoch: int) -> float:
    """The rate with the lowest median loss after ``epoch`` epochs (ties: the smaller rate)."""

    def score(lr):
        return (conditions[f"{prefix}|{lr}"]["loss_at"][str(epoch)]["median"], lr)

    return min(lrs, key=score)


def run_part2(workers: int) -> dict:
    runs = run_all(part2_keys(), workers)
    old = s2b_runs("sigmoid")
    compared = mismatched = 0
    for r in runs:
        k = (r["task"], r["depth"], r["lr"], r["seed"])
        if k not in old:
            continue
        compared += 1
        o = old[k]
        at3000 = r["loss_at"]["3000"]
        first = r["epochs_to_threshold"]
        same = (
            sig(at3000) == o["final_loss"]
            and sig(r["rho"]) == o["rho"]
            and (first if first is not None and first <= EPOCHS else None)
            == o["epochs_to_threshold"]
        )
        mismatched += not same
    groups = group(runs, ("task", "depth", "lr"))
    conditions = {k: summarise(v) for k, v in groups.items()}
    best = {
        f"{t}|{d}|{e}": best_rate_at(conditions, f"{t}|{d}", PART2_LRS[t], e)
        for t in TASKS
        for d in DEPTHS
        for e in PART2_CHECKPOINTS
    }
    part = {
        "design": {
            "lrs": {t: list(v) for t, v in PART2_LRS.items()},
            "epochs": PART2_EPOCHS,
            "checkpoints": list(PART2_CHECKPOINTS),
            "depths": list(DEPTHS),
            "seeds": list(SEEDS),
            "widths": {t: S2B[t]["width"] for t in TASKS},
        },
        "reproduction": {"compared": compared, "mismatched": mismatched},
        "conditions": conditions,
        "best_lr": best,
        "s2b_reference": {
            f"{t}|{d}|{a}": s2b_best(t, d, a)
            for t in TASKS
            for d in DEPTHS
            for a in ("tanh", "sigmoid")
        },
    }
    part["hypotheses"] = judge_part2(part)
    return as_json(part)


def judge_part2(p: dict) -> dict:
    c, best, ref = p["conditions"], p["best_lr"], p["s2b_reference"]

    def at(t, d, e, lr=None):
        lr = best[f"{t}|{d}|{e}"] if lr is None else lr
        return c[f"{t}|{d}|{lr}"]["loss_at"][str(e)]

    inside = {f"{t}|{d}": best[f"{t}|{d}|3000"] != PART2_LRS[t][-1] for t in TASKS for d in DEPTHS}
    above = {t: best[f"{t}|1|3000"] > S2B[t]["lrs"][-1] for t in TASKS}
    solved_d1 = {t: at(t, 1, 3000)["solved"] for t in TASKS}
    gap = {t: at(t, 5, 3000)["median"] / ref[f"{t}|5|tanh"]["median_final_loss"] for t in TASKS}
    d3 = {t: at(t, 3, PART2_EPOCHS)["solved"] for t in TASKS}
    xor5 = max(at("xor", 5, PART2_EPOCHS, lr)["solved"] for lr in PART2_LRS["xor"])
    gap30 = {
        t: at(t, 5, PART2_EPOCHS)["median"] / ref[f"{t}|5|tanh"]["median_final_loss"] for t in TASKS
    }
    return {
        "H9_reproduction": {"holds": p["reproduction"]["mismatched"] == 0, **p["reproduction"]},
        "H10_grid_brackets": {"holds": all(inside.values()), "best_not_top": inside},
        "H11_depth1_faster": {
            "holds": any(above.values()) and all(v == 10 for v in solved_d1.values()),
            "best_above_s2b_grid": above,
            "solved_at_3000": solved_d1,
        },
        "H12_depth5_gap_at_3000": {
            "holds": all(g >= 10 for g in gap.values()),
            "sigmoid_over_tanh": gap,
        },
        "H13_depth3_with_patience": {"holds": all(v >= 8 for v in d3.values()), "solved": d3},
        "H14_xor_depth5_stuck": {"holds": xor5 <= 5, "most_solved_at_any_rate": xor5},
        "H15_still_behind_tanh": {
            "holds": all(g > 1 for g in gap30.values()),
            "sigmoid_30000_over_tanh_3000": gap30,
        },
    }


# ── part 3 (L3.3): fresh seeds, other widths, minibatches ──────────────────────────────────

ACTIVATIONS = ("sigmoid", "tanh", "relu", "linear")
NONLINEAR = ("sigmoid", "tanh", "relu")
FRESH_SEEDS = tuple(range(10, 40))
WIDTHS = {"sine": (8, 32, 64), "xor": (4, 16, 32)}
BATCHES = {"sine": (8, 32), "xor": (1,)}
STUCK = 0.1  # a final loss at or above this (or a divergence) counts as stuck


def s2b_best_lr(task: str, depth: int, activation: str) -> float:
    return float(s2b()["analysis"]["best_lr"][f"{task}|{depth}|{activation}"])


def part3_keys(which: str) -> list[dict]:
    if which == "seeds":
        return [
            {"task": t, "depth": d, "activation": a, "lr": s2b_best_lr(t, d, a), "seed": seed}
            for t in TASKS
            for d in DEPTHS
            for a in ACTIVATIONS
            for seed in FRESH_SEEDS
        ]
    if which == "widths":
        return [
            {"task": t, "depth": d, "activation": a, "lr": lr, "seed": seed, "width": w}
            for t in TASKS
            for w in WIDTHS[t]
            for d in DEPTHS
            for a in NONLINEAR
            for lr in S2B[t]["lrs"]
            for seed in SEEDS
        ]
    return [
        {"task": t, "depth": d, "activation": a, "lr": lr, "seed": seed, "batch": b}
        for t in TASKS
        for b in BATCHES[t]
        for d in DEPTHS
        for a in NONLINEAR
        for lr in S2B[t]["lrs"]
        for seed in SEEDS
    ]


def stuck_count(finals) -> int:
    return sum(1 for f in finals if not (f < STUCK))


def s2b_condition(task: str, depth: int, activation: str, lr: float) -> dict:
    """S2b's summary of one condition (seeds 0-9, full batch, S2b's width)."""
    c = s2b()["analysis"]["conditions"][f"{task}|{depth}|{activation}|{lr}"]
    finals = [
        math.inf if r["final_loss"] == "inf" else r["final_loss"]
        for r in s2b()["runs"]
        if (r["task"], r["depth"], r["activation"], float(r["lr"])) == (task, depth, activation, lr)
    ]
    final = c["final_loss"]["median"]
    epochs = c["epochs_to_threshold"]["median"]
    return {
        "final_loss": {"median": math.inf if final == "inf" else final},
        "solved": c["solved"],
        "diverged": c["diverged"],
        "epochs_to_threshold": math.inf if epochs == "inf" else epochs,
        "rho": c["rho"],
        "stuck": stuck_count(finals),
    }


def run_part3_seeds(workers: int) -> dict:
    runs = run_all(part3_keys("seeds"), workers)
    groups = group(runs, ("task", "depth", "activation"))
    conditions = {k: summarise(v) for k, v in groups.items()}
    for k, rows in groups.items():
        conditions[k]["stuck"] = stuck_count(r["final_loss"] for r in rows)
        conditions[k]["s2b"] = s2b_condition(*_split(k), s2b_best_lr(*_split(k)))
    comparisons = {}
    for t in TASKS:
        for d in DEPTHS:
            for a, b in (("tanh", "sigmoid"), ("relu", "tanh")):
                comparisons[f"{t}|{d}|{a}-{b}"] = bootstrap_median_difference(
                    [log10_or_inf(r["final_loss"]) for r in groups[f"{t}|{d}|{a}"]],
                    [log10_or_inf(r["final_loss"]) for r in groups[f"{t}|{d}|{b}"]],
                )
    return {"seeds": list(FRESH_SEEDS), "conditions": conditions, "comparisons": comparisons}


def _split(key: str) -> tuple[str, int, str]:
    t, d, a = key.split("|")
    return t, int(d), a


def run_part3_variants(workers: int, which: str) -> dict:
    """Widths or batch sizes: every condition at S2b's four rates, seeds 0-9; best rate each."""
    field = "width" if which == "widths" else "batch"
    runs = run_all(part3_keys(which), workers)
    groups = group(runs, ("task", field, "depth", "activation", "lr"))
    conditions = {k: summarise(v) for k, v in groups.items()}
    for k, rows in groups.items():
        conditions[k]["stuck"] = stuck_count(r["final_loss"] for r in rows)
    values = WIDTHS if which == "widths" else BATCHES
    best = {
        f"{t}|{v}|{d}|{a}": best_rate(conditions, f"{t}|{v}|{d}|{a}", S2B[t]["lrs"])
        for t in TASKS
        for v in values[t]
        for d in DEPTHS
        for a in NONLINEAR
    }
    return {
        "values": {t: list(v) for t, v in values.items()},
        "conditions": conditions,
        "best_lr": best,
    }


def per_layer_factor(rho_d1: float, rho_d5: float) -> float:
    """How many times weaker the signal gets per extra layer: (rho_1 / rho_5) ** (1 / 4)."""
    return (rho_d1 / rho_d5) ** 0.25


def judge_part3(p: dict) -> dict:
    out = {}
    if "fresh_seeds" in p:
        f = p["fresh_seeds"]
        c, comp = f["conditions"], f["comparisons"]
        n = len(f["seeds"])
        extremes = {}
        for k, v in c.items():
            old = v["s2b"]["solved"]
            if old == 10:
                extremes[k] = v["solved"] / n >= 0.8
            elif old == 0:
                extremes[k] = v["solved"] / n <= 0.2
        relu_sine = {d: _below0(comp[f"sine|{d}|relu-tanh"]) for d in DEPTHS}
        sig_worse = {
            f"{t}|{d}": _below0(comp[f"{t}|{d}|tanh-sigmoid"]) for t in TASKS for d in (3, 5)
        }
        relu5 = c["xor|5|relu"]
        finals = [math.inf if x == "inf" else x for x in relu5["finals"]]
        between = sum(1 for x in finals if THRESHOLD <= x < STUCK)
        share = relu5["stuck"] / n
        out |= {
            "H16_extremes_hold": {"holds": all(extremes.values()), "per_condition": extremes},
            "H17_relu_best_on_sine": {"holds": all(relu_sine.values()), "per_depth": relu_sine},
            "H18_sigmoid_worse_deep": {"holds": all(sig_worse.values()), "per_case": sig_worse},
            "H19_relu_all_or_nothing": {
                "holds": 0.05 <= share <= 0.4 and between == 0,
                "stuck_share": share,
                "in_between": between,
            },
        }
    if "widths" in p:
        w = p["widths"]
        c = w["conditions"]

        def at_best(t, v, d, a, part=w):
            return part["conditions"][f"{t}|{v}|{d}|{a}|{part['best_lr'][f'{t}|{v}|{d}|{a}']}"]

        factors = {}
        for t in TASKS:
            for v in WIDTHS[t]:
                lr = S2B[t]["lrs"][0]  # rho does not depend on the rate
                factors[f"{t}|{v}"] = per_layer_factor(
                    c[f"{t}|{v}|1|sigmoid|{lr}"]["rho"]["median"],
                    c[f"{t}|{v}|5|sigmoid|{lr}"]["rho"]["median"],
                )
        sig5 = {f"{t}|{v}": at_best(t, v, 5, "sigmoid")["solved"] for t in TASKS for v in WIDTHS[t]}
        wide = {
            f"{t}|{v}|{a}": at_best(t, v, 5, a)["solved"]
            for t in TASKS
            for v in WIDTHS[t]
            if v > S2B[t]["width"]
            for a in ("tanh", "relu")
        }
        stuck = {
            4: at_best("xor", 4, 5, "relu")["stuck"],
            8: s2b_condition("xor", 5, "relu", s2b_best_lr("xor", 5, "relu"))["stuck"],
            32: at_best("xor", 32, 5, "relu")["stuck"],
        }
        out |= {
            "H20_vanishing_any_width": {
                "holds": all(3 <= x <= 6 for x in factors.values()),
                "per_layer_factor": factors,
            },
            "H21_deep_sigmoid_fails_any_width": {
                "holds": all(x <= 1 for x in sig5.values()),
                "solved": sig5,
            },
            "H22_tanh_relu_learn_wider": {
                "holds": all(x >= 8 for x in wide.values()),
                "solved": wide,
            },
            "H23_width_protects_relu": {
                "holds": stuck[4] >= stuck[8] >= stuck[32],
                "stuck_by_width": stuck,
            },
        }
    if "batches" in p:
        b = p["batches"]

        def bat(t, v, d, a):
            return b["conditions"][f"{t}|{v}|{d}|{a}|{b['best_lr'][f'{t}|{v}|{d}|{a}']}"]

        faster = {}
        for t in TASKS:
            for v in BATCHES[t]:
                for a in ("tanh", "relu"):
                    full = s2b_condition(t, 1, a, s2b_best_lr(t, 1, a))["epochs_to_threshold"]
                    faster[f"{t}|{v}|{a}"] = num(bat(t, v, 1, a)["epochs_to_threshold"]) < full
        plateau = {
            "xor|1": bat("xor", 1, 5, "sigmoid")["solved"],
            "sine|8": bat("sine", 8, 5, "sigmoid")["solved"],
        }
        ranking = {}
        for t in TASKS:
            for v in BATCHES[t]:
                s = num(bat(t, v, 5, "sigmoid")["final_loss"]["median"])
                ranking[f"{t}|{v}"] = all(
                    s > num(bat(t, v, 5, a)["final_loss"]["median"]) for a in ("tanh", "relu")
                )
        top = {}
        for t, v in (("sine", 8), ("xor", 1)):
            lr = S2B[t]["lrs"][-1]
            mini = sum(
                b["conditions"][f"{t}|{v}|{d}|{a}|{lr}"]["stuck"] for d in DEPTHS for a in NONLINEAR
            )
            full = sum(s2b_condition(t, d, a, lr)["stuck"] for d in DEPTHS for a in NONLINEAR)
            top[f"{t}|{v}"] = {"minibatch_stuck": mini, "full_batch_stuck": full}
        out |= {
            "H24_minibatches_faster_depth1": {"holds": all(faster.values()), "per_case": faster},
            "H25_more_steps_shorten_plateau": {
                "holds": all(x >= 5 for x in plateau.values()),
                "solved": plateau,
            },
            "H26_ranking_unchanged_depth5": {"holds": all(ranking.values()), "per_case": ranking},
            "H27_top_rate_noisier": {
                "holds": all(v["minibatch_stuck"] > v["full_batch_stuck"] for v in top.values()),
                "per_case": top,
            },
        }
    return out


def num(x) -> float:
    """A number read back from the results file: "inf" becomes infinity."""
    return math.inf if x == "inf" else float(x)


def _below0(d: dict) -> bool:
    return d["ci95"] is not None and d["ci95"][1] < 0


# ── part 4 (L3.4): settings that solve two spirals ──────────────────────────────────────────

SPIRALS_DEFAULT_SETTING = {"optimizer": "sgd", "lr": 0.5, "width": 16}
SPIRALS_DEFAULT = {**SPIRALS_DEFAULT_SETTING, "epochs": 5000}  # task 3.7's config
SPIRALS_CANDIDATES = (
    {"optimizer": "sgd", "lr": 0.5, "width": 16},
    {"optimizer": "sgd", "lr": 1.0, "width": 16},
    {"optimizer": "sgd", "lr": 2.0, "width": 16},
    {"optimizer": "adam", "lr": 0.003, "width": 16},
    {"optimizer": "adam", "lr": 0.01, "width": 16},
    {"optimizer": "adam", "lr": 0.03, "width": 16},
    {"optimizer": "sgd", "lr": 1.0, "width": 32},
    {"optimizer": "adam", "lr": 0.01, "width": 32},
)
SPIRALS_CHECKPOINTS = (2000, 5000, 10_000, 20_000)
TUNING_SEEDS = tuple(range(5))
CONFIRM_SEEDS = tuple(range(5, 15))
ADAM_SETTINGS = {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}


def spirals_config(setting: dict, seed: int, epochs: int) -> ToyConfig:
    """Two spirals with the task-3.7 shape [2, w, w, 1] (tanh hidden, sigmoid output, MSE)."""
    w = setting["width"]
    return ToyConfig(
        "two_spirals",
        (2, w, w, 1),
        hidden_activation="tanh",
        output_activation="sigmoid",
        learning_rate=setting["lr"],
        epochs=epochs,
        seed=seed,
        optimizer=setting["optimizer"],
        optimizer_settings=ADAM_SETTINGS if setting["optimizer"] == "adam" else {},
        tag="s2d_spirals",
    )


def spirals_score(network, x: np.ndarray, y: np.ndarray) -> dict:
    """Loss (MSE), accuracy (share of points on the right side of 0.5) and solved.

    Solved = every point classified right and MSE below 0.01. Example: outputs 0.02, 0.97 and
    0.45 for labels 0, 1, 1 put the third point on the wrong side, so not solved.
    """
    out = forward(network, x).output
    mse = float(np.mean((out - y) ** 2))
    accuracy = float(np.mean((out > 0.5) == (y > 0.5)))
    return {"loss": mse, "accuracy": accuracy, "solved": accuracy == 1.0 and mse < THRESHOLD}


def spirals_between() -> tuple[np.ndarray, np.ndarray]:
    """Points the network never trains on: on each arm, halfway between two training points.

    The training arm has t = 0.05 ... 1 in 100 even steps (angle 3 pi t, radius t, plus noise);
    these are the 99 midpoints, without noise, on both arms (label 0 and, turned by 180°, label 1).
    A network that learned the two curves classifies them right; one that only fenced off its
    200 training points need not.
    """
    t = np.linspace(0.05, 1.0, 100)
    t = (t[:-1] + t[1:]) / 2
    arm = np.stack([t * np.cos(3 * np.pi * t), t * np.sin(3 * np.pi * t)], axis=1)
    x = np.concatenate([arm, -arm])
    y = np.concatenate([np.zeros(len(t)), np.ones(len(t))]).reshape(-1, 1)
    return x, y


def spirals_run(job: tuple[dict, int, tuple[int, ...]]) -> dict:
    """Train one setting on one seed, scoring it at each checkpoint on the training points and
    on the points between them (``spirals_between``)."""
    setting, seed, checkpoints = job
    learner = ToyLearner(spirals_config(setting, seed, max(checkpoints)), make_rng(seed))
    x_mid, y_mid = spirals_between()
    at = {}
    diverged_at = None
    for epoch in range(1, max(checkpoints) + 1):
        if learner.train_unit().diverged:
            diverged_at = epoch
            break
        if epoch in checkpoints:
            train = spirals_score(learner.network, learner.x_train, learner.y_train)
            between = spirals_score(learner.network, x_mid, y_mid)
            at[str(epoch)] = {**train, "between_accuracy": between["accuracy"]}
    for epoch in checkpoints:
        at.setdefault(
            str(epoch),
            {"loss": math.inf, "accuracy": 0.0, "solved": False, "between_accuracy": 0.0},
        )
    return {**setting, "seed": seed, "diverged_at": diverged_at, "at": at}


def summarise_spirals(rows: list[dict], checkpoints) -> dict:
    return {
        str(e): {
            "solved": sum(r["at"][str(e)]["solved"] for r in rows),
            "median_loss": quartiles([r["at"][str(e)]["loss"] for r in rows])[0],
            "min_accuracy": min(r["at"][str(e)]["accuracy"] for r in rows),
            "median_accuracy": quartiles([r["at"][str(e)]["accuracy"] for r in rows])[0],
            "median_between_accuracy": quartiles(
                [r["at"][str(e)]["between_accuracy"] for r in rows]
            )[0],
        }
        for e in checkpoints
    }


def choose_spirals(tuning: dict) -> dict | None:
    """The cheapest (setting, epochs) that solves every tuning seed: fewest epochs first, then
    SGD before Adam (the simpler optimiser), then the smaller width, then the smaller rate."""
    options = []
    for name, s in tuning.items():
        setting = s["setting"]
        for e in SPIRALS_CHECKPOINTS:
            if s["summary"][str(e)]["solved"] == len(TUNING_SEEDS):
                options.append(
                    (e, setting["optimizer"] != "sgd", setting["width"], setting["lr"], name)
                )
                break
    if not options:
        return None
    e, _, _, _, name = min(options)
    return {"name": name, "setting": tuning[name]["setting"], "epochs": e}


def setting_name(setting: dict) -> str:
    return f"{setting['optimizer']}|{setting['lr']}|{setting['width']}"


def run_part4(workers: int) -> dict:
    default_jobs = [(SPIRALS_DEFAULT_SETTING, s, (SPIRALS_DEFAULT["epochs"],)) for s in SEEDS]
    tuning_jobs = [(c, s, SPIRALS_CHECKPOINTS) for c in SPIRALS_CANDIDATES for s in TUNING_SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        default_runs = list(pool.map(spirals_run, default_jobs))
        tuning_runs = list(pool.map(spirals_run, tuning_jobs))
    tuning = {}
    for c in SPIRALS_CANDIDATES:
        rows = [r for r in tuning_runs if setting_name(r) == setting_name(c)]
        tuning[setting_name(c)] = {
            "setting": c,
            "summary": summarise_spirals(rows, SPIRALS_CHECKPOINTS),
            "diverged": sum(r["diverged_at"] is not None for r in rows),
        }
    chosen = choose_spirals(tuning)
    part = {
        "design": {
            "default": SPIRALS_DEFAULT,
            "candidates": list(SPIRALS_CANDIDATES),
            "checkpoints": list(SPIRALS_CHECKPOINTS),
            "tuning_seeds": list(TUNING_SEEDS),
            "confirm_seeds": list(CONFIRM_SEEDS),
            "adam": ADAM_SETTINGS,
        },
        "default": summarise_spirals(default_runs, (SPIRALS_DEFAULT["epochs"],)),
        "tuning": tuning,
        "chosen": chosen,
    }
    if chosen is not None:
        jobs = [(chosen["setting"], s, (chosen["epochs"],)) for s in CONFIRM_SEEDS]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            confirm = list(pool.map(spirals_run, jobs))
        part["confirmation"] = summarise_spirals(confirm, (chosen["epochs"],))
    part["hypotheses"] = judge_part4(part)
    return as_json(part)


def judge_part4(p: dict) -> dict:
    default = p["default"][str(SPIRALS_DEFAULT["epochs"])]
    sgd = p["tuning"][setting_name(SPIRALS_DEFAULT_SETTING)]["summary"][
        str(SPIRALS_CHECKPOINTS[-1])
    ]
    adam5000 = {
        name: t["summary"]["5000"]["solved"]
        for name, t in p["tuning"].items()
        if t["setting"]["optimizer"] == "adam"
    }
    out = {
        "H28_default_does_not_solve": {
            "holds": default["solved"] <= 2 and default["median_accuracy"] >= 0.95,
            "solved": default["solved"],
            "median_accuracy": default["median_accuracy"],
        },
        "H29_patience_alone": {
            "holds": sgd["solved"] == len(TUNING_SEEDS),
            "solved": sgd["solved"],
        },
        "H30_adam_faster": {
            "holds": any(v == len(TUNING_SEEDS) for v in adam5000.values()),
            "solved_by_5000": adam5000,
        },
    }
    if p.get("confirmation") is not None:
        conf = p["confirmation"][str(p["chosen"]["epochs"])]
        out["H31_choice_holds"] = {"holds": conf["solved"] >= 9, "solved": conf["solved"]}
        out["H32_learned_the_curves"] = {
            "holds": conf["median_between_accuracy"] >= 0.95,
            "median_between_accuracy": conf["median_between_accuracy"],
        }
    else:
        out["H31_choice_holds"] = {"holds": False, "solved": None}
        out["H32_learned_the_curves"] = {"holds": False, "median_between_accuracy": None}
    return out


# ── figures ─────────────────────────────────────────────────────────────────────────────────

# Categorical slots of the dataviz reference palette (light), as in S2b's figures.
INIT_COLOURS = {"xavier": "#1baf7a", "he": "#7b3fbf"}


def figure_part1(p: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = p["conditions"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey="row")
    for row, t in enumerate(TASKS):
        lrs = PART1_LRS[t]
        for col, d in enumerate(DEPTHS):
            ax = axes[row, col]
            for init in PART1_INITS:
                med = [c[f"{t}|{d}|{init}|{lr}"]["final_loss"]["median"] for lr in lrs]
                med = [m if isinstance(m, float) else np.nan for m in med]
                ax.plot(lrs, med, color=INIT_COLOURS[init], marker="o", lw=2, label=f"ReLU, {init}")
            tanh = p["s2b_reference"][f"{t}|{d}|tanh"]
            ax.axhline(
                tanh["median_final_loss"],
                color="#eb6834",
                lw=1.2,
                ls=":",
                label=f"S2b tanh (lr {tanh['lr']})",
            )
            ax.axhline(THRESHOLD, color="#888", lw=1, ls="--")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{t}, {d} hidden layer{'s' if d > 1 else ''}")
            ax.grid(True, which="major", color="#e5e5e5", lw=0.8)
            if col == 0:
                ax.set_ylabel("median final loss (log)")
            if row == 1:
                ax.set_xlabel("learning rate (log); missing point = diverged")
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("S2d part 1: ReLU with Xavier and He starting weights, 3,000 epochs, 10 seeds")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "s2d_part1_he.png", dpi=130)
    plt.close(fig)


def figure_part2(p: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = p["conditions"]
    shades = {3000: "#9ec5f0", 10_000: "#4d94e0", 30_000: "#1a4f8f"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey="row")
    for row, t in enumerate(TASKS):
        lrs = PART2_LRS[t]
        for col, d in enumerate(DEPTHS):
            ax = axes[row, col]
            for e in PART2_CHECKPOINTS:
                med = [c[f"{t}|{d}|{lr}"]["loss_at"][str(e)]["median"] for lr in lrs]
                med = [m if isinstance(m, float) else np.nan for m in med]
                ax.plot(lrs, med, color=shades[e], marker="o", lw=2, label=f"sigmoid, {e:,} epochs")
            tanh = p["s2b_reference"][f"{t}|{d}|tanh"]
            ax.axhline(
                tanh["median_final_loss"],
                color="#eb6834",
                lw=1.2,
                ls=":",
                label="S2b tanh, 3,000 epochs",
            )
            ax.axvspan(S2B[t]["lrs"][0], S2B[t]["lrs"][-1], color="#f2f2f2", zorder=0)
            ax.axhline(THRESHOLD, color="#888", lw=1, ls="--")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{t}, {d} hidden layer{'s' if d > 1 else ''}")
            ax.grid(True, which="major", color="#e5e5e5", lw=0.8)
            if col == 0:
                ax.set_ylabel("median loss (log)")
            if row == 1:
                ax.set_xlabel("learning rate (log; grey = S2b's grid); missing = diverged")
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("S2d part 2: sigmoid at larger rates, after 3,000, 10,000 and 30,000 epochs")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "s2d_part2_sigmoid.png", dpi=130)
    plt.close(fig)


ACT_COLOURS = {"sigmoid": "#2a78d6", "tanh": "#eb6834", "relu": "#1baf7a"}


def figure_part3(p: dict) -> None:
    """Median final loss at the best rate against the width and against the batch size."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for which, field in (("widths", "width"), ("batches", "batch size")):
        if which not in p:
            continue
        part = p[which]
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey="row")
        for row, t in enumerate(TASKS):
            full = S2B[t]["width"] if which == "widths" else (128 if t == "sine" else 4)
            xs = sorted({*part["values"][t], full})
            for col, d in enumerate(DEPTHS):
                ax = axes[row, col]
                for a in NONLINEAR:
                    ys = []
                    for v in xs:
                        if v == full:
                            c = s2b_condition(t, d, a, s2b_best_lr(t, d, a))
                        else:
                            k = f"{t}|{v}|{d}|{a}"
                            c = part["conditions"][f"{k}|{part['best_lr'][k]}"]
                        m = num(c["final_loss"]["median"])
                        ys.append(m if math.isfinite(m) else np.nan)
                    ax.plot(xs, ys, color=ACT_COLOURS[a], marker="o", lw=2, label=a)
                ax.axvline(full, color="#bbb", lw=1, ls=":")
                ax.axhline(THRESHOLD, color="#888", lw=1, ls="--")
                ax.set_xscale("log", base=2)
                ax.set_yscale("log")
                ax.set_xticks(xs, [str(x) for x in xs])
                ax.set_title(f"{t}, {d} hidden layer{'s' if d > 1 else ''}")
                ax.grid(True, which="major", color="#e5e5e5", lw=0.8)
                if col == 0:
                    ax.set_ylabel("median final loss at the best rate (log)")
                if row == 1:
                    ax.set_xlabel(f"{field} (dotted: S2b's)")
                if row == 0 and col == 0:
                    ax.legend(frameon=False, fontsize=8)
        fig.suptitle(
            f"S2d part 3: each activation at its best rate against the {field}, "
            "3,000 epochs, 10 seeds"
        )
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"s2d_part3_{which}.png", dpi=130)
        plt.close(fig)


def figure_part4(p: dict) -> None:
    """The output over the plane for seed 5 (the first confirmation seed): the old default after
    5,000 epochs and the chosen setting after its epochs, with the training points."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if p.get("chosen") is None:
        return
    seed = CONFIRM_SEEDS[0]
    panels = [("old default: SGD 0.5, 5,000 epochs", SPIRALS_DEFAULT_SETTING, 5000)]
    chosen = p["chosen"]
    st = chosen["setting"]
    panels.append(
        (
            f"chosen: {st['optimizer']} {st['lr']}, width {st['width']}, "
            f"{chosen['epochs']:,} epochs",
            st,
            chosen["epochs"],
        )
    )
    g = np.linspace(-1.2, 1.2, 241)
    grid = np.array([(a, b) for b in g for a in g])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5))
    for ax, (title, setting, epochs) in zip(axes, panels, strict=True):
        learner = ToyLearner(spirals_config(setting, seed, epochs), make_rng(seed))
        for _ in range(epochs):
            learner.train_unit()
        z = forward(learner.network, grid).output.reshape(len(g), len(g))
        ax.contourf(g, g, z, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.55)
        ax.contour(g, g, z, levels=[0.5], colors="#222", linewidths=1.2)
        x, y = learner.x_train, learner.y_train.ravel()
        ax.scatter(x[y == 0, 0], x[y == 0, 1], s=9, c="#2a5fa8", label="label 0")
        ax.scatter(x[y == 1, 0], x[y == 1, 1], s=9, c="#c0392b", label="label 1")
        score = spirals_score(learner.network, x, learner.y_train)
        ax.set_title(
            f"{title}\naccuracy {score['accuracy']:.3f}, loss {score['loss']:.4f}", fontsize=10
        )
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(f"S2d part 4: two spirals, seed {seed}; black line = output 0.5")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "s2d_part4_spirals.png", dpi=130)
    plt.close(fig)


# ── main ────────────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--he", action="store_true", help="part 1 (L3.1): ReLU with He")
    parser.add_argument(
        "--he-posthoc", action="store_true", help="part 1's post hoc look at the kinks (sine)"
    )
    parser.add_argument(
        "--sigmoid", action="store_true", help="part 2 (L3.2): sigmoid, larger rates, 30,000 epochs"
    )
    parser.add_argument("--fresh-seeds", action="store_true", help="part 3a (L3.3): seeds 10-39")
    parser.add_argument("--widths", action="store_true", help="part 3b (L3.3): other widths")
    parser.add_argument("--batches", action="store_true", help="part 3c (L3.3): minibatches")
    parser.add_argument("--spirals", action="store_true", help="part 4 (L3.4): two spirals")
    parser.add_argument("--figures", action="store_true", help="draw the figures")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    results = {}
    if RESULTS_FILE.exists():
        results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    if args.he:
        results["part1_relu_he"] = run_part1(args.workers)
    if args.he_posthoc:
        part = results["part1_relu_he"]
        part["post_hoc_kinks"] = as_json(run_part1_posthoc(args.workers, part["best_lr"]))
    if args.sigmoid:
        results["part2_sigmoid_rates"] = run_part2(args.workers)
    part3 = args.fresh_seeds or args.widths or args.batches
    if part3:
        p3 = results.setdefault("part3_seeds_widths_batches", {})
        if args.fresh_seeds:
            p3["fresh_seeds"] = as_json(run_part3_seeds(args.workers))
        if args.widths:
            p3["widths"] = as_json(run_part3_variants(args.workers, "widths"))
        if args.batches:
            p3["batches"] = as_json(run_part3_variants(args.workers, "batches"))
        p3["hypotheses"] = as_json(judge_part3(p3))
    if args.spirals:
        results["part4_two_spirals"] = run_part4(args.workers)
    if args.he or args.he_posthoc or args.sigmoid or part3 or args.spirals:
        text = json.dumps(results, indent=1) + "\n"
        RESULTS_FILE.write_text(text, encoding="utf-8", newline="\n")
    for key, part in results.items():
        if "hypotheses" in part:
            print(key, json.dumps(part["hypotheses"], indent=1))
    if args.figures:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        if "part1_relu_he" in results:
            figure_part1(results["part1_relu_he"])
        if "part2_sigmoid_rates" in results:
            figure_part2(results["part2_sigmoid_rates"])
        if "part3_seeds_widths_batches" in results:
            figure_part3(results["part3_seeds_widths_batches"])
        if "part4_two_spirals" in results:
            figure_part4(results["part4_two_spirals"])
        print(f"figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
