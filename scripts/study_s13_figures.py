"""The pictures of Study S13 (limitation L5.1c), drawn from docs/studies/S13_results.json.
Called by ``scripts/study_s13.py --figures`` / ``--only-figures`` with matplotlib available
(``uv run --with matplotlib``). S11's palette and names are reused (``study_s11_figures``).

S13_delta.png: per method, every seed's gain Delta = Q(several roads) - Q(one road) on the gentle
  and on the tight test roads, the median as a black tick, "clear" when both intervals agree.
S13_one_sided.png: per method, the median one-sidedness |M| with one road (grey) and with several
  (the method's colour).
S13_order.png: each method's median Q on the 40 test roads with one road and with several, a
  line per method, named at both ends.
S13_first_lap.png: per method, every run's X_lap (experience at the first checkpoint that finishes
  every training start) with one road and with several, "never" at the right.
"""

from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

ONE_ROAD = "#9a9a9a"  # context: S11's one-road twins
SIGN = {1: "clearly above 0", -1: "clearly below 0", 0: "not clear"}


def _style(plt: Any) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def _arms(f: ModuleType, made: dict[str, Any]) -> list[str]:
    return [a for a in f.NAMES if a in made["arms"]]


def delta(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    arms = _arms(f, made)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 6.2), sharey=True)
    for ax, band in zip(axes, ("gentle", "tight"), strict=True):
        key = f"Q_test_{band}"
        for i, arm in enumerate(arms):
            y = len(arms) - 1 - i
            rows = [r for r in made["per_run"] if r["arm"] == arm]
            values = [r["multi"][key] - r["one"][key] for r in rows]
            spread = 0.4 * (np.arange(len(values)) / max(len(values) - 1, 1) - 0.5)
            ax.scatter(values, y + spread, s=28, color=f.COLOUR[arm], edgecolor="white",
                       linewidth=0.9, zorder=3)  # fmt: skip
            c = made["arms"][arm]["delta_test"][band]
            m = c["estimate"]
            ax.plot([m, m], [y - 0.36, y + 0.36], color=f.INK, linewidth=2.2, zorder=4)
            mark = {1: "▲", -1: "▼", 0: ""}[c["sign"]]
            ax.text(1.02, y, mark, transform=ax.get_yaxis_transform(), va="center",
                    color=f.INK, fontsize=9)  # fmt: skip
        ax.axvline(0.0, color=f.INK_2, linewidth=1.0)
        ax.set_yticks(range(len(arms)), [f.NAMES[a] for a in reversed(arms)])
        ax.set_ylim(-0.6, len(arms) - 0.4)
        ax.set_xlabel(f"Δ on the 20 {band} test roads (dot = a seed's pair of twins)")
        ax.grid(axis="x", color=f.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{band.capitalize()} roads", fontsize=11, loc="left", color=f.INK)
    fig.suptitle(
        "Gain of training on 10 roads: Q(several roads) − Q(one road), black tick: median,"
        " ▲/▼: clearly above/below 0",
        fontsize=11, x=0.01, ha="left", color=f.INK,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "S13_delta.png", dpi=150)
    plt.close(fig)


def one_sided(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    arms = _arms(f, made)
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    for i, arm in enumerate(arms):
        y, m = len(arms) - 1 - i, made["arms"][arm]["abs_M"]
        ax.plot([m["one"], m["multi"]], [y, y], color=f.GRID, linewidth=3, zorder=1)
        ax.scatter([m["one"]], [y], s=70, color=ONE_ROAD, edgecolor="white", linewidth=2,
                   zorder=3)  # fmt: skip
        ax.scatter([m["multi"]], [y], s=70, color=f.COLOUR[arm], edgecolor="white", linewidth=2,
                   zorder=3)  # fmt: skip
    ax.set_yticks(range(len(arms)), [f.NAMES[a] for a in reversed(arms)])
    ax.set_xlim(left=0)
    ax.set_xlabel("median one-sidedness |M| = |Q(original layouts) − Q(mirror images)|")
    ax.grid(axis="x", color=f.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", linestyle="", color=ONE_ROAD, label="one road (S11's twins)"),
        Line2D([], [], marker="o", linestyle="", color=f.INK_2, label="10 roads (method colour)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    m4 = made["predictions"]["M4"]
    ax.set_title(
        f"Less one-sided with 10 roads: {m4['count']} of {len(arms)} methods",
        fontsize=11, loc="left", color=f.INK,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "S13_one_sided.png", dpi=150)
    plt.close(fig)


def order(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    arms = _arms(f, made)
    one, multi = made["order"]["median_one"], made["order"]["median_multi"]
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    for arm in arms:
        ax.plot([0, 1], [one[arm], multi[arm]], color=f.COLOUR[arm], linewidth=2, marker="o",
                markersize=7, markeredgecolor="white", zorder=3)  # fmt: skip
    for side, x, values, ha in ((0, -0.04, one, "right"), (1, 1.04, multi, "left")):
        placed = _spread(sorted(arms, key=lambda a: values[a]), values, gap=0.022)
        for arm, y in placed.items():
            label = f"{f.NAMES[arm]} {values[arm]:.2f}"
            ax.text(x, y, label, ha=ha, va="center", fontsize=8.5, color=f.INK)
            if abs(y - values[arm]) > 1e-9:
                ax.plot([side, x * 0.6 + side * 0.4], [values[arm], y], color=f.GRID, lw=0.8)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1], ["one road", "10 roads"])
    ax.set_ylabel("median Q on the 40 test roads (validation pick)")
    ax.grid(axis="y", color=f.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    m6 = made["predictions"]["M6"]
    ahead = sum(s > 0 for s in m6["imitation_clearly_ahead"].values())
    ax.set_title(
        f"The order of the methods; with 10 roads imitation is clearly ahead of {ahead} of 7",
        fontsize=11, loc="left", color=f.INK,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "S13_order.png", dpi=150)
    plt.close(fig)


def _spread(arms: list[str], values: dict[str, float], gap: float) -> dict[str, float]:
    """Label heights: each method at its value, pushed up just enough to keep ``gap`` apart."""
    placed: dict[str, float] = {}
    last = -np.inf
    for arm in arms:
        y = max(values[arm], last + gap)
        placed[arm] = y
        last = y
    return placed


def first_lap(plt: Any, f: ModuleType, made: dict[str, Any], out: Path) -> None:
    arms = _arms(f, made)
    budget = made["design"]["budget_x"]
    never = budget * 1.6
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    for i, arm in enumerate(arms):
        y = len(arms) - 1 - i
        for dy, side, colour in ((0.18, "one", ONE_ROAD), (-0.18, "multi", f.COLOUR[arm])):
            xs = [never if x is None else x for x in made["arms"][arm]["x_lap"][side]]
            jitter = 0.12 * (np.arange(len(xs)) / max(len(xs) - 1, 1) - 0.5)
            ax.scatter(xs, y + dy + jitter, s=22, color=colour, edgecolor="white",
                       linewidth=0.7, zorder=3)  # fmt: skip
    ax.set_xscale("log")
    ax.axvline(budget * 1.25, color=f.INK_2, linewidth=1.0)
    ax.text(never, len(arms) - 0.3, "never", ha="center", fontsize=8.5, color=f.INK_2)
    ax.set_yticks(range(len(arms)), [f.NAMES[a] for a in reversed(arms)])
    ax.set_ylim(-0.6, len(arms) - 0.1)
    ax.set_xlabel("X_lap: experience at the first checkpoint finishing every training start")
    ax.grid(axis="x", color=f.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", linestyle="", color=ONE_ROAD, label="one road: train_loop_01"),
        Line2D([], [], marker="o", linestyle="", color=f.INK_2, label="10 roads: one start each"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    m5 = made["predictions"]["M5"]
    multi = m5["ga_x_lap_median_multi"]
    shown = "never" if multi is None else f"{multi / 1e6:.2f} M"
    ax.set_title(
        f"The first lap's cost; GA median {m5['ga_x_lap_median_one'] / 1e6:.2f} M → {shown}",
        fontsize=11, loc="left", color=f.INK,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "S13_first_lap.png", dpi=150)
    plt.close(fig)


def draw_figures(study: ModuleType, made: dict[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    f = study.script("study_s11_figures")
    out.mkdir(parents=True, exist_ok=True)
    delta(plt, f, made, out)
    one_sided(plt, f, made, out)
    order(plt, f, made, out)
    first_lap(plt, f, made, out)
    print(f"figures: {', '.join(p.name for p in sorted(out.glob('S13_*.png')))}")
