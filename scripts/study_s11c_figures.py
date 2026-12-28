"""The pictures of Study S11c (limitation L12.1), drawn from docs/studies/S11c_results.json.
Called by ``scripts/study_s11c.py --figures`` / ``--only-figures`` with matplotlib available
(``uv run --with matplotlib``).

Colour encodes the road set, never the arm (15 arms are named on the axis): tracks/test/ in grey
(the worn set, context), the 40 fresh same-recipe roads in blue, the 20 hairpin roads in orange
(the validated default palette's first two slots on a white surface).

S11c_order.png: per arm, the median Q on tracks/test/, on the fresh roads and on the hairpins, arms
  sorted by their fresh Q; the title gives Spearman's rho of the first two orders.
S11c_hairpin.png: per arm, every seed's Q(hairpin) - Q(fresh tight), the median as a black tick,
  a down-triangle where the drop is clear (O4).
"""

from pathlib import Path
from typing import Any

import numpy as np

INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
TEST, FRESH, HAIRPIN = "#9a9a9a", "#257de0", "#f47230"
OUT = Path(__file__).resolve().parent.parent / "docs" / "studies" / "figures"
NAMES = {
    "imitation": "Imitation",
    "dagger": "DAgger",
    "random_search": "Random search",
    "ga": "GA",
    "es": "ES",
    "neat": "NEAT",
    "reinforce": "REINFORCE",
    "actor_critic": "Actor-critic",
    "ppo": "PPO",
    "ga_tuned": "GA, tuned (S6e)",
    "es_tuned": "ES, tuned (S8f)",
    "imitation_both": "Imitation, lesson 'both' (S5e)",
    "imitation_wide": "Imitation, lesson 'wide' (S5e)",
    "imitation_ppo_ten": "Imitation → PPO, 10 roads (S10b)",
    "ga_ppo_warm": "GA → PPO, warm critic, 1 road (S10b)",
}


def _style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK,
        }
    )


def _sorted(made: dict[str, Any]) -> list[str]:
    """The arms by median fresh Q, highest at the top (ties: the study's arm order)."""
    arms = list(made["arms"])
    return sorted(arms, key=lambda a: (-made["arms"][a]["Q_fresh"]["median"], arms.index(a)))


def order(plt: Any, made: dict[str, Any]) -> None:
    arms = _sorted(made)
    fig, ax = plt.subplots(figsize=(9.0, 7.0))
    for i, arm in enumerate(arms):
        y = len(arms) - 1 - i
        q = {k: made["arms"][arm][k]["median"] for k in ("Q_test", "Q_fresh", "Q_hairpin")}
        ax.plot([min(q.values()), max(q.values())], [y, y], color=GRID, linewidth=2, zorder=1)
        for key, colour, marker in (
            ("Q_test", TEST, "o"),
            ("Q_fresh", FRESH, "o"),
            ("Q_hairpin", HAIRPIN, "D"),
        ):
            ax.scatter([q[key]], [y], s=64, color=colour, marker=marker, edgecolor="white",
                       linewidth=2, zorder=3)  # fmt: skip
    ax.set_yticks(range(len(arms)), [NAMES.get(a, a) for a in reversed(arms)])
    ax.set_ylim(-0.6, len(arms) - 0.4)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("median Q over seeds 20–29 (share of two laps driven; 1 = every drive finished)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    handles = [
        plt.Line2D([], [], marker=m, linestyle="", markersize=8, color=c, label=label)
        for m, c, label in (
            ("o", TEST, "tracks/test/ (worn)"),
            ("o", FRESH, "fresh, same recipe"),
            ("D", HAIRPIN, "fresh hairpins (8–11 m)"),
        )
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3,
              frameon=False, fontsize=9, borderaxespad=0.3)  # fmt: skip
    o1 = made["predictions"]["O1"]
    low, high = o1["ci"]
    rho = "undefined" if o1["rho"] is None else f"{o1['rho']:.2f}"
    fig.suptitle(
        f"The best setups on fresh roads. Order on tracks/test/ vs fresh roads: Spearman's ρ ="
        f" {rho} [{low:.2f}, {high:.2f}]",
        fontsize=11, x=0.01, ha="left", color=INK,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "S11c_order.png", dpi=150)
    plt.close(fig)


def hairpin(plt: Any, made: dict[str, Any]) -> None:
    arms = _sorted(made)
    o4 = made["predictions"]["O4"]["hairpin_minus_fresh_tight"]
    fig, ax = plt.subplots(figsize=(9.0, 7.0))
    for i, arm in enumerate(arms):
        y = len(arms) - 1 - i
        values = o4[arm]["per_seed"]
        spread = 0.4 * (np.arange(len(values)) / max(len(values) - 1, 1) - 0.5)
        ax.scatter(values, y + spread, s=26, color=HAIRPIN, edgecolor="white", linewidth=0.9,
                   zorder=3)  # fmt: skip
        m = o4[arm]["estimate"]
        ax.plot([m, m], [y - 0.36, y + 0.36], color=INK, linewidth=2.2, zorder=4)
        mark = {1: "▲", -1: "▼", 0: ""}[o4[arm]["sign"]]
        ax.text(1.01, y, mark, transform=ax.get_yaxis_transform(), va="center", color=INK,
                fontsize=9)  # fmt: skip
    ax.axvline(0.0, color=INK_2, linewidth=1.0)
    ax.set_yticks(range(len(arms)), [NAMES.get(a, a) for a in reversed(arms)])
    ax.set_ylim(-0.6, len(arms) - 0.4)
    ax.set_xlabel("Q(hairpin roads) − Q(fresh tight roads), the same network (dot = a seed)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(
        "How much the hairpins cost: black tick median, ▼ clearly below 0 (O4)",
        fontsize=11, loc="left", color=INK,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "S11c_hairpin.png", dpi=150)
    plt.close(fig)


def draw(made: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    OUT.mkdir(parents=True, exist_ok=True)
    order(plt, made)
    hairpin(plt, made)
    print(f"figures written to {OUT.relative_to(OUT.parents[2]).as_posix()}/S11c_*.png")
