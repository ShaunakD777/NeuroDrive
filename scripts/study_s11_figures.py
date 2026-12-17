"""The pictures of Study S11 (task 12.1), drawn from docs/studies/S11_results.json; the failure
drives its network again. Called by ``scripts/study_s11.py --figures`` / ``--only-figures`` with
matplotlib available (``uv run --with matplotlib``).

S11_methods.png: every seed of every arm on the training loop, the gentle and the tight roads.
S11_mirror.png: M, how much better each network is on the originals than on their mirror images.
S11_failure.png: the picked failure on its road, with the expert's answers to the same views.
"""

from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# One hue per kind of feedback; every row is also named, so colour never carries identity alone.
KINDS = {
    "learns from the expert": ("#257de0", ("imitation", "dagger")),
    "learns from scores of whole drives": ("#00b894", ("random_search", "ga", "es", "neat")),
    "learns from rewards": ("#9b5de5", ("reinforce", "actor_critic", "ppo")),
    "hybrid": ("#f47230", ("imitation_ga", "imitation_ppo", "ga_ppo", "ga_student")),
}
NAMES = {
    "imitation": "imitation",
    "dagger": "DAgger",
    "random_search": "random search",
    "ga": "GA",
    "es": "ES",
    "neat": "NEAT",
    "reinforce": "REINFORCE",
    "actor_critic": "actor-critic",
    "ppo": "PPO",
    "imitation_ga": "imitation → GA (fastest)",
    "imitation_ppo": "imitation → PPO (fastest)",
    "ga_ppo": "GA → PPO (fastest)",
    "ga_student": "GA → student",
}
COLOUR = {arm: colour for colour, arms in KINDS.values() for arm in arms}


def _rule(study: ModuleType, arm: str) -> str:
    return study.rules_of(arm)[0]


def _rows(ax, study: ModuleType, made: dict[str, Any], key: str) -> None:
    """One row per arm: a dot per seed, spread a little, and the median as a tick."""
    for i, arm in enumerate(NAMES):
        y = len(NAMES) - 1 - i
        values = [r[_rule(study, arm)][key] for r in made["per_seed"][arm]]
        spread = 0.4 * (np.arange(len(values)) / max(len(values) - 1, 1) - 0.5)
        ax.scatter(
            values, y + spread, s=30, color=COLOUR[arm], edgecolor="white", linewidth=0.9, zorder=3
        )
        middle = float(np.median(values))
        ax.plot([middle, middle], [y - 0.36, y + 0.36], color=INK, linewidth=2.2, zorder=4)
    ax.set_ylim(-0.6, len(NAMES) - 0.4)
    ax.axhline(3.5, color=GRID, linewidth=1.2)  # from scratch above, hybrids below
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_yticks(range(len(NAMES)), list(reversed(NAMES.values())))
    ax.tick_params(axis="y", length=0, labelcolor=INK)


def _legend(fig, plt) -> None:
    handles = [
        plt.Line2D([], [], marker="o", linestyle="none", color=colour, label=kind)
        for kind, (colour, _) in KINDS.items()
    ]
    fig.legend(handles=handles, loc="upper left", ncols=4, frameon=False, fontsize=8.5)


def _methods(plt, study: ModuleType, made: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.2), sharey=True, sharex=True)
    panels = (
        ("Q_training", "The training loop", None),
        ("Q_gentle", "New roads, gentle bends", "Q_gentle"),
        ("Q_tight", "New roads, tight bends", "Q_tight"),
    )
    for ax, (key, title, baseline) in zip(axes, panels, strict=True):
        _rows(ax, study, made, key)
        ax.set_xlim(-0.02, 1.04)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("average progress (1 = every drive finished)")
        if baseline is not None:
            at = made["baselines"]["hand_neuron"][baseline]["median"]
            ax.axvline(at, color=INK_2, linewidth=1.1, linestyle="--", zorder=2)
            right = at > 0.6
            ax.annotate(
                "one hand-wired neuron",
                (at, -0.52),
                xytext=(-4 if right else 4, 0),
                textcoords="offset points",
                ha="right" if right else "left",
                color=INK_2,
                fontsize=7.5,
            )
    _legend(fig, plt)
    fig.text(
        0.01,
        0.01,
        "One dot per seed (20-29); tick: the median. Network chosen on the training loop alone, at "
        "most 10 M car-steps and frames. The scripted expert finishes every drive on every road.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out / "S11_methods.png", dpi=150)
    plt.close(fig)


def _mirror(plt, study: ModuleType, made: dict[str, Any], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    _rows(ax, study, made, "M")
    ax.axvline(0, color=INK_2, linewidth=1.2, zorder=2)
    ax.set_xlabel(
        "M: average progress on the originals minus the mirror images\n"
        "← better on mostly-right roads       better on mostly-left roads, like the training loop →"
    )
    _legend(fig, plt)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "S11_mirror.png", dpi=150)
    plt.close(fig)


def _failure(plt, study: ModuleType, made: dict[str, Any], runs_dir: Path, out: Path) -> None:
    f = made["failure"]
    track, d = study.roads()[f["road_index"]], study.failure_drive(runs_dir, f)
    n, colour = d["steps"], COLOUR[f["arm"]]
    fig = plt.figure(figsize=(11, 5.4))
    grid = fig.add_gridspec(3, 2, width_ratios=(1, 1.2), hspace=0.45)
    ax = fig.add_subplot(grid[:, 0])
    for edge in (track.left, track.right):
        closed = np.vstack([edge, edge[:1]])
        ax.plot(closed[:, 0], closed[:, 1], color=INK_2, linewidth=0.8)
    ax.plot(d["x"], d["y"], color=colour, linewidth=2.2)
    ax.plot(d["x"][0], d["y"][0], marker="o", color=INK, markersize=6, linestyle="none")
    ax.plot(d["x"][-1], d["y"][-1], marker="X", color=INK, markersize=9, linestyle="none")
    for i, word in ((0, "start"), (-1, f["status"])):
        ax.annotate(word, (d["x"][i], d["y"][i]), xytext=(9, 7), textcoords="offset points")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{f['road']}, start {f['start_index'] + 1}", loc="left", fontsize=9.5)
    time = np.arange(n) / study.FPS
    panels = (
        ("steering (−1 left, +1 right)", 0, (-1.05, 1.05)),
        ("throttle (−1 brake, +1 accelerate)", 1, (-1.05, 1.05)),
        ("speed (m/s)", None, (0, 32)),
    )
    for i, (title, output, limits) in enumerate(panels):
        a = fig.add_subplot(grid[i, 1])
        if output is None:
            a.plot(time, d["v"][:-1][:n], color=colour, linewidth=1.6)
        else:
            a.plot(
                time, d["label"][:, output],
                color=INK, linewidth=1.2, linestyle="--", label="the expert, seeing the same",
            )  # fmt: skip
            a.plot(time, d["action"][:, output], color=colour, linewidth=1.6, label="the network")
        a.axhline(0, color=GRID, linewidth=1)
        a.set_ylim(*limits)
        a.grid(axis="y", color=GRID, linewidth=0.6)
        a.set_title(title, loc="left", fontsize=9)
        if i == 0:
            a.legend(
                frameon=False, fontsize=8, ncols=2, loc="lower right", bbox_to_anchor=(1.0, 0.98)
            )
        if i < 2:
            a.tick_params(labelbottom=False)
        else:
            a.set_xlabel("time since the start (s)")
    fig.text(
        0.01,
        0.01,
        f"{NAMES[f['arm']]}, seed {f['seed']}, checkpoint {f['unit']}: it finishes all 10 starts "
        "on the training loop.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.13, wspace=0.12)
    fig.savefig(out / "S11_failure.png", dpi=150)
    plt.close(fig)


def draw_figures(study: ModuleType, made: dict[str, Any], runs_dir: Path, out: Path) -> None:
    """Draw all three pictures into ``out``. ``study`` is the running study_s11 module."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    _methods(plt, study, made, out)
    _mirror(plt, study, made, out)
    _failure(plt, study, made, runs_dir, out)
    print(f"figures: {out.name}/S11_methods, S11_mirror, S11_failure (.png)")
