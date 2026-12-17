"""Study S2d: learning by backpropagation, continued (limitations Phase 3, docs/studies/S2d.md).

Run from the repository root:

    uv run python scripts/study_s2d.py --he                 # part 1 (L3.1): ReLU with He
    uv run --with matplotlib python scripts/study_s2d.py --figures   # redraw from the results

S2b (task 3.9) trained small networks on the toy tasks sine and XOR with full-batch gradient
descent, Xavier starting weights, one width per task and 10 seeds, and compared the hidden
activations sigmoid, tanh, ReLU and linear at depths 1, 3 and 5. S2d repeats it with one thing
changed at a time, one part per limitation of Phase 3:

* part 1 (L3.1): ReLU with He starting weights beside ReLU with Xavier, S2b's rates plus one
  smaller rate.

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


# ── main ────────────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--he", action="store_true", help="part 1 (L3.1): ReLU with He")
    parser.add_argument(
        "--he-posthoc", action="store_true", help="part 1's post hoc look at the kinks (sine)"
    )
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
    if args.he or args.he_posthoc:
        text = json.dumps(results, indent=1) + "\n"
        RESULTS_FILE.write_text(text, encoding="utf-8", newline="\n")
    for key, part in results.items():
        if "hypotheses" in part:
            print(key, json.dumps(part["hypotheses"], indent=1))
    if args.figures:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        if "part1_relu_he" in results:
            figure_part1(results["part1_relu_he"])
        print(f"figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
