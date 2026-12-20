"""The pictures of Study S11b (limitation L5.2), drawn from docs/studies/S11b_results.json.
Called by ``scripts/study_s11b.py --figures`` / ``--only-figures`` with matplotlib available
(``uv run --with matplotlib``). S11's palette and names are reused (``study_s11_figures``).

S11b_ties.png: per method, the share of runs that lap where two or more different networks tie for
  the top, under the training rule (grey, the old rule as context) and the validation rule.
S11b_delta.png: per method, every run's Delta = Q(validation pick) - Q(training pick) on the 40
  test roads, the median as a tick.
S11b_v_vs_q.png: every sampled checkpoint's V against its Q on the test roads, one colour per kind
  of feedback, with each kind's median Spearman rho.
"""

from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

OLD_RULE = "#9a9a9a"  # context: the rule being replaced
NEW_RULE = "#257de0"


def _style(plt: Any) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def ties(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    arms = [a for a in f.NAMES if a in made["arms"]]
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    for i, arm in enumerate(arms):
        a, y = made["arms"][arm], len(arms) - 1 - i
        laps = max(a["laps"], 1)
        for dy, rule, colour in ((0.19, "training", OLD_RULE), (-0.19, "validation", NEW_RULE)):
            n = a["ties"][rule]
            ax.barh(y + dy, n / laps, height=0.34, color=colour, edgecolor="white", linewidth=2)
            ax.text(n / laps + 0.01, y + dy, f"{n}/{a['laps']}", va="center", fontsize=8,
                    color=f.INK_2)  # fmt: skip
    ax.set_yticks(range(len(arms)), [f.NAMES[a] for a in reversed(arms)])
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("share of the runs that lap with two or more different networks tied for the top")
    ax.grid(axis="x", color=f.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch

    handles = [
        Patch(color=OLD_RULE, label="chosen on the training track (old rule)"),
        Patch(color=NEW_RULE, label="chosen on the validation roads (V)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    v1 = made["predictions"]["V1"]
    ax.set_title(
        f"Ties for the top: training rule {v1['ties_training']}/{v1['runs_that_lap']} runs,"
        f" validation rule {v1['ties_validation']}/{v1['runs_that_lap']}",
        fontsize=11, loc="left", color=f.INK,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "S11b_ties.png", dpi=150)
    plt.close(fig)


def delta(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    arms = [a for a in f.NAMES if a in made["arms"]]
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    for i, arm in enumerate(arms):
        y = len(arms) - 1 - i
        values = [r["lost"] * -1.0 for r in made["per_run"] if r["arm"] == arm]
        spread = 0.4 * (np.arange(len(values)) / max(len(values) - 1, 1) - 0.5)
        ax.scatter(values, y + spread, s=30, color=f.COLOUR[arm], edgecolor="white",
                   linewidth=0.9, zorder=3)  # fmt: skip
        middle = float(np.median(values))
        ax.plot([middle, middle], [y - 0.36, y + 0.36], color=f.INK, linewidth=2.2, zorder=4)
    ax.axvline(0.0, color=f.INK_2, linewidth=1.0)
    ax.axhline(3.5, color=f.GRID, linewidth=1.2)  # from scratch above, hybrids below
    ax.set_yticks(range(len(arms)), [f.NAMES[a] for a in reversed(arms)])
    ax.set_ylim(-0.6, len(arms) - 0.4)
    ax.set_xlabel("Δ = Q(validation pick) − Q(training pick) on the 40 test roads (dot = a run)")
    ax.grid(axis="x", color=f.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    d = made["predictions"]["V3"]["delta"]
    lo, hi = d["ci_seeds"]
    ax.set_title(
        f"From scratch, median Δ {d['estimate']:+.3f} [{lo:+.3f}, {hi:+.3f}] (black tick: median)",
        fontsize=11, loc="left", color=f.INK,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "S11b_delta.png", dpi=150)
    plt.close(fig)


def v_vs_q(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    for kind, (colour, arms) in f.KINDS.items():
        rows = [r for r in made["per_run"] if r["arm"] in arms]
        vs = [v for r in rows for v in r["rho"]["V"]]
        qs = [q for r in rows for q in r["rho"]["Q"]]
        rhos = [r["rho"]["rho"] for r in rows if r["rho"]["rho"] is not None]
        rho = f"median ρ {np.median(rhos):.2f}" if rhos else "no ρ"
        ax.scatter(vs, qs, s=16, color=colour, edgecolor="white", linewidth=0.6, alpha=0.85,
                   label=f"{kind} ({rho})", zorder=3)  # fmt: skip
    ax.plot([0, 1], [0, 1], color=f.GRID, linewidth=1.0, zorder=1)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("V: average progress on the 8 validation roads")
    ax.set_ylabel("Q: average progress on the 40 test roads")
    ax.grid(color=f.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    v2 = made["predictions"]["V2"]
    ax.set_title(
        f"Sampled checkpoints of every run; median ρ within a run {v2['median_rho']:.2f}",
        fontsize=11, loc="left", color=f.INK,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "S11b_v_vs_q.png", dpi=150)
    plt.close(fig)


def draw_figures(study: ModuleType, made: dict[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    f = study.script("study_s11_figures")
    out.mkdir(parents=True, exist_ok=True)
    ties(plt, f, made, out)
    delta(plt, f, made, out)
    v_vs_q(plt, f, made, out)
    print(f"figures: {', '.join(p.name for p in sorted(out.glob('S11b_*.png')))}")
