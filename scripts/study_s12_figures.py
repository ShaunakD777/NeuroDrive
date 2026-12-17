"""The pictures of Study S12 (task 12.2), drawn from docs/studies/S12_results.json; the failures
drive their networks again. Called by ``scripts/study_s12.py --figures`` / ``--only-figures`` with
matplotlib available (``uv run --with matplotlib``).

S12_curves.png: how far each method still gets as the sensors, the grip and the drag get worse.
S12_kinds.png: every network that counts, its robustness to each kind of change.
S12_failures.png: the two picked failures on the loop, with the expert's answers to the same views.
"""

from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# One hue per kind of feedback, as in S11; every line and row is also named.
KINDS_OF_FEEDBACK = {
    "learns from the expert": ("#257de0", ("imitation", "dagger")),
    "learns from scores of whole drives": ("#00b894", ("random_search", "ga", "es", "neat")),
    "learns from rewards": ("#9b5de5", ("reinforce", "actor_critic", "ppo")),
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
}
COLOUR = {arm: colour for colour, arms in KINDS_OF_FEEDBACK.values() for arm in arms}


def _curves(plt, study: ModuleType, made: dict[str, Any], out: Path) -> None:
    """One row per kind of feedback, one column per kind of change: the methods of the row in
    colour, the others in grey behind them, the neuron dashed."""
    columns = (
        ("noise", "sensor error, typical size (m)", (0.0, *study.NOISE_M)),
        ("grip", "grip, share of normal", (1.0, *study.CAR["grip"])),
        ("drag", "drag, times normal", (0.5, 0.75, 1.0, 1.5, 2.0)),
    )
    styles = ("-", "--", ":", "-.")
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 8.6), sharey=True, sharex="col")

    def curve(summary: dict[str, Any], kind: str) -> list[float]:
        unchanged = summary["Q_nothing"]["median"]
        values = [b["median"] for b in summary["by_size"][kind]]
        if kind == "drag":  # the unchanged car lies between x 0.75 and x 1.5
            return [*values[:2], unchanged, *values[2:]]
        return [unchanged, *values]

    for i, (label, (colour, arms)) in enumerate(KINDS_OF_FEEDBACK.items()):
        for j, (kind, title, sizes) in enumerate(columns):
            ax = axes[i, j]
            for arm in NAMES:
                if arm not in arms:
                    ax.plot(sizes, curve(made["arms"][arm], kind), color="#d4d4d4", linewidth=1)
            neuron = curve(made["baselines"]["hand_neuron"], kind)
            ax.plot(sizes, neuron, color=INK, linewidth=1.2, linestyle=(0, (5, 2)), label="neuron")
            for arm, style in zip(arms, styles, strict=False):
                values = curve(made["arms"][arm], kind)
                ax.plot(
                    sizes, values, color=colour, linewidth=2, linestyle=style,
                    marker="o", markersize=4, markeredgecolor="white", label=NAMES[arm],
                )  # fmt: skip
            ax.set_ylim(-0.03, 1.05)
            ax.grid(axis="y", color=GRID, linewidth=0.7)
            ax.set_axisbelow(True)
            if kind == "grip" and i == 0:
                ax.invert_xaxis()  # shared by the column: worse is always further right
            if i == 2:
                ax.set_xlabel(title)
            if j == 0:
                ax.set_ylabel("average progress")
                ax.set_title(label, loc="left", fontsize=10, color=INK)
            if j == 2:  # the only corner without lines
                ax.legend(frameon=False, fontsize=8, loc="lower right", handlelength=3.4)
    fig.text(
        0.01,
        0.008,
        "Medians over the networks that finish the unchanged training loop. Grey: the other "
        "methods. 1 = every drive finished both laps. Less drag: a faster car; more: a slower one.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(out / "S12_curves.png", dpi=150)
    plt.close(fig)


def _kinds(plt, study: ModuleType, made: dict[str, Any], out: Path) -> None:
    """A dot per network, the median as a tick, the neuron dashed."""
    panels = (
        ("R_noise", "Noisy sensors"),
        ("R_grip", "Less grip"),
        ("R_drag", "Other drag"),
        ("R_starts", "Odd starts"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 5.2), sharey=True, sharex=True)
    for ax, (key, title) in zip(axes, panels, strict=True):
        for i, arm in enumerate(NAMES):
            y = len(NAMES) - 1 - i
            values = [r[key] for r in study.counting(made["per_network"][arm])]
            spread = 0.4 * (np.arange(len(values)) / max(len(values) - 1, 1) - 0.5)
            ax.scatter(
                values, y + spread, s=28, color=COLOUR[arm],
                edgecolor="white", linewidth=0.8, zorder=3,
            )  # fmt: skip
            middle = float(np.median(values))
            ax.plot([middle, middle], [y - 0.36, y + 0.36], color=INK, linewidth=2.2, zorder=4)
        at = made["baselines"]["hand_neuron"][key]["median"]
        ax.axvline(at, color=INK_2, linewidth=1.1, linestyle="--", zorder=2)
        ax.annotate(
            "neuron", (at, -0.52), xytext=(-4 if at > 0.6 else 4, 0), textcoords="offset points",
            ha="right" if at > 0.6 else "left", color=INK_2, fontsize=7.5,
        )  # fmt: skip
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("R: average progress over the sizes", fontsize=8)
        ax.set_xlim(-0.02, 1.04)
        ax.set_ylim(-0.65, len(NAMES) - 0.4)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(NAMES)), list(NAMES.values())[::-1])
    handles = [
        plt.Line2D([], [], marker="o", linestyle="none", color=colour, label=label)
        for label, (colour, _) in KINDS_OF_FEEDBACK.items()
    ]
    fig.legend(handles=handles, loc="upper left", ncols=3, frameon=False, fontsize=8.5)
    fig.text(
        0.01,
        0.01,
        "One dot per network that finishes the unchanged training loop (seeds 20-29); tick: the "
        "median. 1 = every drive finished.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(out / "S12_kinds.png", dpi=150)
    plt.close(fig)


def _side(value: float, unit: str) -> str:
    """-15 -> "15° to the right"; positive is left."""
    side = "left" if value > 0 else "right"
    return f"{abs(value):g}{unit} to the {side}"


def _what(f: dict[str, Any]) -> str:
    if f["kind"] == "starts":
        return (
            f"started {_side(f['start_lateral_m'], ' m')} of the centre, "
            f"turned {_side(f['start_heading_deg'], '°')}"
        )
    if f["kind"] == "noise":
        return f"sensor error {f['size']:g} m"
    return f"{f['kind']} × {f['size']:g}"


def _failures(plt, study: ModuleType, made: dict[str, Any], runs_dir: Path, out: Path) -> None:
    """One column per failure: the road where it ends, then steering, throttle and speed."""
    track = study.loop()
    fig = plt.figure(figsize=(11.5, 9))
    grid = fig.add_gridspec(4, 2, height_ratios=(2.5, 1, 1, 1), hspace=0.42, wspace=0.14)
    for column, f in enumerate(made["failures"].values()):
        d = study.failure_drive(runs_dir, f, study.condition_of(f), f["car_index"])
        n, colour = d["steps"], COLOUR[f["arm"]]
        ax = fig.add_subplot(grid[0, column])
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
        ax.set_title(
            f"{NAMES[f['arm']]}, seed {f['seed']}, checkpoint {f['unit']}, car "
            f"{f['car_index'] + 1}\n{_what(f)}",
            loc="left",
            fontsize=9.5,
        )
        time = np.arange(n) / study.FPS
        rows = (
            ("steering (−1 left, +1 right)", 0, (-1.05, 1.05)),
            ("throttle (−1 brake, +1 accelerate)", 1, (-1.05, 1.05)),
            ("speed (m/s)", None, (0, 32)),
        )
        for i, (title, output, limits) in enumerate(rows):
            a = fig.add_subplot(grid[i + 1, column])
            if output is None:
                a.plot(time, d["v"][:n], color=colour, linewidth=1.6)
                a.set_xlabel("time since the start (s)")
            else:
                a.plot(
                    time, d["label"][:, output], color=INK, linewidth=1.2, linestyle="--",
                    label="the expert, in the same place",
                )  # fmt: skip
                a.plot(
                    time, d["action"][:, output], color=colour, linewidth=1.6, label="the network"
                )
                a.tick_params(labelbottom=False)
            a.axhline(0, color=GRID, linewidth=1)
            a.set_ylim(*limits)
            a.grid(axis="y", color=GRID, linewidth=0.6)
            a.set_title(title, loc="left", fontsize=9)
            if i == 0:
                a.legend(
                    frameon=False, fontsize=8, ncols=2, loc="lower right", bbox_to_anchor=(1, 0.98)
                )
    fig.text(
        0.01,
        0.008,
        "Both networks finish all 10 starts on the unchanged training loop. In a changed car the "
        "expert knows about the change.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.subplots_adjust(left=0.04, right=0.98, top=0.94, bottom=0.07)
    fig.savefig(out / "S12_failures.png", dpi=150)
    plt.close(fig)


def draw_figures(study: ModuleType, made: dict[str, Any], runs_dir: Path, out: Path) -> None:
    """Draw all three pictures into ``out``. ``study`` is the running study_s12 module."""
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
    _curves(plt, study, made, out)
    _kinds(plt, study, made, out)
    _failures(plt, study, made, runs_dir, out)
    print(f"figures: {out.name}/S12_curves, S12_kinds, S12_failures (.png)")
