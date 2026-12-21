"""The figures of Study S6c (docs/studies/S6c.md), drawn from S6c_results.json by
``scripts/study_s6c.py --figures`` (matplotlib is fetched for that run only:
``uv run --with matplotlib python scripts/study_s6c.py --figures``).

Colours as in S6's figures: grey for S6's 5 pairs, blue for the 10 pairs, aqua for seeds 5-9
alone; one x-axis per panel; text in ink colours, never a series colour.
"""

from pathlib import Path
from typing import Any

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GREY, INK, INK_2, GRID, SURFACE = "#8a8984", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ARM_LABELS = {
    "ga": "GA default",
    "random_search": "random search",
    "n20": "N = 20",
    "n100": "N = 100",
    "p005": "p = 0.005",
    "p01": "p = 0.1",
    "s002": "σ = 0.02",
    "s02": "σ = 0.2",
    "finish_bonus": "finish bonus",
    "progress": "progress only",
}
PANELS = (
    ("best_fitness", "best fitness, arm − default"),
    ("L", "lap time L (s), arm − default"),
    ("P", "held-out progress P, arm − default"),
)
SERIES = (("s6", "S6, seeds 0–4", GREY), ("s6c", "S6c, seeds 0–9", BLUE))
SERIES_FRESH = ("fresh", "seeds 5–9 alone", AQUA)


def _style(plt) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "font.size": 9,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )


def comparisons(made: dict[str, Any], out: Path, plt) -> None:
    """Every arm's paired difference with the default: S6's interval beside the new ones."""
    rows = {(r["arm"], r["key"]): r for r in made["comparisons"]}
    fig, axes = plt.subplots(1, len(PANELS), figsize=(13, 4.6), sharey=True)
    for ax, (key, title) in zip(axes, PANELS, strict=True):
        arms = [a for a in made["design"]["arms"] if (a, key) in rows]
        for i, arm in enumerate(arms):
            for j, (name, label, colour) in enumerate((*SERIES, SERIES_FRESH)):
                c = rows[(arm, key)][name]
                if not c["testable"]:
                    continue
                y = i + 0.25 * (j - 1)
                ax.plot(c["ci"], [y, y], color=colour, lw=2.4, solid_capstyle="butt")
                ax.plot(c["estimate"], y, "o", color=colour, ms=5, label=label if i == 0 else None)
        ax.axvline(0, color=INK_2, lw=0.9)
        ax.set_yticks(range(len(arms)), [ARM_LABELS[a] for a in arms])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(
        "Median paired difference with its 95 % interval: 5 pairs (S6) and 10 pairs (S6c)",
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(out / "S6c_comparisons.png", dpi=150)
    plt.close(fig)


def picks(made: dict[str, Any], out: Path, plt) -> None:
    """Q on the 40 test roads of S6's pick and of the validation pick, per run and arm."""
    arms = [a for a in ARM_LABELS if a in made["picks"]]  # the default first, as S6 orders
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for i, arm in enumerate(arms):
        for j, (rule, label, colour) in enumerate(
            (
                ("train", "S6's pick (best training fitness)", GREY),
                ("valid", "validation pick", BLUE),
            )
        ):
            x = i + 0.18 * (2 * j - 1)
            qs = [r[rule]["Q"] for r in made["picks"][arm].values()]
            ax.plot([x] * len(qs), qs, "o", color=colour, ms=3.5, alpha=0.6)
            median = made["picks_summary"][arm][f"Q_{rule}"]["median"]
            ax.plot(
                [x - 0.12, x + 0.12],
                [median] * 2,
                color=colour,
                lw=2.6,
                label=label if i == 0 else None,
            )
    ax.set_xticks(range(len(arms)), [ARM_LABELS[a] for a in arms], rotation=20, ha="right")
    ax.set_ylabel("Q, average progress on the 40 test roads")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.set_title("Each run's two picks on roads never trained on (bars: median of 10 seeds)")
    fig.tight_layout()
    fig.savefig(out / "S6c_picks.png", dpi=150)
    plt.close(fig)


def draw(made: dict[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    out.mkdir(parents=True, exist_ok=True)
    comparisons(made, out, plt)
    picks(made, out, plt)
