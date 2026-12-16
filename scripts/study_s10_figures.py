"""The pictures of Study S10 (task 11.4), drawn from docs/studies/S10_results.json; the failure
drives its two networks again. Called by ``scripts/study_s10.py --figures`` / ``--only-figures``
with matplotlib available (``uv run --with matplotlib``).

S10_curves.png: one panel per hybrid: the lap time of the network each arm would report after X
car-steps and frames in all, the hybrid beside its two parts.
S10_seeds.png: every seed of every arm on the three measures (X30, L, P).
S10_failure.png: the picked failure: the handed-over network and the reported one, same start.
"""

from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
HYBRID = "#f47230"
# Imitation and the GA keep their colours from S7 to S9. PPO is dashed ink here: its violet is too
# close to imitation's blue for lines that cross (validated: 4.9 for deuteranopia, 8 needed).
PART = {"imitation": ("#257de0", "-"), "ga": ("#00b894", "-"), "ppo": (INK, "--")}
NAMES = {
    "imitation": "imitation",
    "ga": "GA",
    "ppo": "PPO",
    "imitation_ga": "imitation → GA",
    "imitation_ppo": "imitation → PPO",
    "ga_ppo": "GA → PPO",
    "ga_student": "GA → student",
}
LEGEND_AT = {"imitation_ga": "upper center", "ga_ppo": "upper left", "ga_student": "upper center"}
SLOWEST = 46.0  # the lap-time axis ends here; slower or no lap is above it


def reported_lap(study: ModuleType, run: dict[str, Any], x: float) -> float:
    """The lap of the checkpoint the study's rule would report if the run had stopped at total
    experience ``x``: one of its own, or before its second stage began one of its first stage's
    (92 s: no lap yet). A student's random first network is left out: it has not read anything."""
    own = [p for p in run["points"] if p["X"] <= x]
    if run["arm"] == "ga_student":
        own = [p for p in own if p["unit"] > 0]
    seen = own or [p for p in run.get("first_stage_points", []) if p["X"] <= x]
    if not seen:
        return study.NO_LAP_S
    lap = study.pick(seen, "lap")["L"]
    return study.NO_LAP_S if lap is None else lap


def _curves(plt, study: ModuleType, made: dict[str, Any], out: Path) -> None:
    grid = np.logspace(np.log10(3.0e4), 7, 400)
    laps = {
        arm: np.array([[reported_lap(study, r, x) for x in grid] for r in rows])
        for arm, rows in made["per_seed"].items()
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey=True)
    for ax, (hybrid, parts) in zip(axes.flat, study.HYBRIDS.items(), strict=True):
        q1, middle, q3 = np.percentile(laps[hybrid], (25, 50, 75), axis=0)
        ax.fill_between(grid, q1, q3, color=HYBRID, alpha=0.18, linewidth=0)
        for part in parts:
            colour, style = PART[part]
            ax.plot(
                grid, np.median(laps[part], axis=0),
                color=colour, linestyle=style, linewidth=1.8, label=NAMES[part],
            )  # fmt: skip
        ax.plot(grid, middle, color=HYBRID, linewidth=2.6, label=NAMES[hybrid])
        ax.axhline(study.FAST_LAP_S, color=INK_2, linewidth=0.9, linestyle=":")
        ax.set_xscale("log")
        ax.set_xlim(3.0e4, 1.0e7)
        ax.set_ylim(27, SLOWEST)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_title(NAMES[hybrid], loc="left", fontsize=10, color=INK)
        ax.legend(frameon=False, fontsize=8, loc=LEGEND_AT.get(hybrid, "upper right"))
    axes[0, 0].text(3.2e4, 29.9, "30 s", color=INK_2, fontsize=7.5, va="top")
    for ax in axes[:, 0]:
        ax.set_ylabel("training lap (s), lower is better")
    for ax in axes[1]:
        ax.set_xlabel("total experience X: car-steps + frames, both stages (log)")
    fig.text(
        0.01,
        0.01,
        "Lap time of the checkpoint the study would report at X. Lines: the median of 10 seeds; "
        "band: the hybrid's middle half. A line above the frame means no lap yet in most seeds.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "S10_curves.png", dpi=150)
    plt.close(fig)


def _dots(ax, values, y, colour, missing_at=None, hollow=False) -> None:
    """One row: a dot per seed, spread a little so equal values show; a missing value is an x at
    ``missing_at``; the median as a tick when every seed has a value."""
    n = max(len(values) - 1, 1)
    for i, v in enumerate(values):
        at = y + 0.4 * (i / n - 0.5)
        if v is None:
            ax.scatter(missing_at, at, s=24, marker="x", color=colour, linewidth=1.4, zorder=3)
        else:
            ax.scatter(
                v, at, s=32, zorder=3, linewidth=1.2,
                color="white" if hollow else colour, edgecolor=colour if hollow else "white",
            )  # fmt: skip
    if all(v is not None for v in values):
        middle = float(np.median(values))
        ax.plot([middle, middle], [y - 0.34, y + 0.34], color=INK, linewidth=2, zorder=4)


def _seeds(plt, study: ModuleType, made: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
    for i, arm in enumerate(NAMES):
        y, rows = len(NAMES) - 1 - i, made["per_seed"][arm]
        colour = PART[arm][0] if arm in PART else HYBRID
        laps = [r["lap"]["L"] for r in rows]
        _dots(axes[0], [r["x30"] for r in rows], y, colour, missing_at=2.4e7)
        _dots(axes[1], [v if v < SLOWEST else None for v in laps], y, colour, missing_at=47.0)
        _dots(axes[2], [r["lap"]["P"] for r in rows], y, colour)
    axes[0].set_xscale("log")
    axes[0].set_xlim(3e4, 4e7)
    axes[0].axvline(study.BUDGET, color=INK_2, linewidth=0.9, linestyle=":")
    axes[2].set_xlim(-0.02, 1.04)
    hand = made["baselines"]["hand_neuron"]["P"]
    axes[2].axvline(hand, color=INK_2, linewidth=0.9, linestyle="--")
    axes[2].text(hand + 0.01, len(NAMES) - 0.55, "hand-wired neuron", color=INK_2, fontsize=7.5)
    titles = (
        ("Experience to a 30 s lap", "X₃₀, both stages (log); × = never within 10 M"),
        ("Training lap", "L (s), lower is better; × = no lap under 46 s"),
        ("Unseen tracks", "held-out progress P (share of 2 laps)"),
    )
    for ax, (title, label) in zip(axes, titles, strict=True):
        ax.set_yticks(range(len(NAMES)), list(reversed(NAMES.values())))
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.set_ylim(-0.6, len(NAMES) - 0.4)
        ax.axhline(3.5, color=GRID, linewidth=1.2)  # parts above, hybrids below
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel(label)
    fig.text(
        0.01,
        0.01,
        "One dot per seed (20-29), the checkpoint chosen on the training track with ties going to "
        "the fastest lap, 10 M total experience. Tick: the median, if every seed has a dot.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "S10_seeds.png", dpi=150)
    plt.close(fig)


def _failure(plt, study: ModuleType, made: dict[str, Any], runs_dir: Path, out: Path) -> None:
    f = made["failure"]
    track = study.script("study_s9").load_track(f["track"])
    drives = study.failure_drives(runs_dir, f)
    before, after = drives["before"], drives["after"]
    shown = min(after["steps"] + 60, before["steps"])  # 2 s past the other drive's end
    first = study.HYBRIDS[f["arm"]][0]
    styles = (
        (before, shown, PART[first][0], f"before: {NAMES[first]}'s network"),
        (after, after["steps"], HYBRID, f"after: {NAMES[f['arm']]}"),
    )
    fig = plt.figure(figsize=(11, 5.4))
    grid = fig.add_gridspec(3, 2, width_ratios=(1, 1.2), hspace=0.45)
    ax = fig.add_subplot(grid[:, 0])
    for edge in (track.left, track.right):
        closed = np.vstack([edge, edge[:1]])
        ax.plot(closed[:, 0], closed[:, 1], color=INK_2, linewidth=0.8)
    for d, n, colour, name in styles:
        ax.plot(d["x"][: n + 1], d["y"][: n + 1], color=colour, linewidth=2.2, label=name)
    ax.plot(after["x"][-1], after["y"][-1], marker="X", color=INK, markersize=9, linestyle="none")
    ax.annotate(
        after["episode"]["status"],
        (after["x"][-1], after["y"][-1]),
        xytext=(9, 7),
        textcoords="offset points",
    )
    xs = np.concatenate([after["x"], before["x"][: shown + 1]])
    ys = np.concatenate([after["y"], before["y"][: shown + 1]])
    ax.set_xlim(xs.min() - 20, xs.max() + 20)
    ax.set_ylim(ys.min() - 20, ys.max() + 20)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="best", fontsize=8)
    ax.set_title(f"{f['track']}, start {f['start_index'] + 1}", loc="left", fontsize=9.5)
    panels = (
        ("steering (−1 left, +1 right)", lambda d: d["action"][:, 0], (-1.05, 1.05)),
        ("throttle (−1 brake, +1 accelerate)", lambda d: d["action"][:, 1], (-1.05, 1.05)),
        ("speed (m/s)", lambda d: d["v"][:-1], (0, 32)),
    )
    for i, (title, value, limits) in enumerate(panels):
        a = fig.add_subplot(grid[i, 1])
        for d, n, colour, _ in styles:
            a.plot(np.arange(n) / study.FPS, value(d)[:n], color=colour, linewidth=1.5)
        a.axhline(0, color=GRID, linewidth=1)
        a.axvline(after["steps"] / study.FPS, color=INK_2, linewidth=1, linestyle=":")
        a.set_ylim(*limits)
        a.grid(axis="y", color=GRID, linewidth=0.6)
        a.set_title(title, loc="left", fontsize=9)
        if i < 2:
            a.tick_params(labelbottom=False)
        else:
            a.set_xlabel("time since the start (s)")
    fig.text(
        0.01,
        0.01,
        f"{NAMES[f['arm']]}, seed {f['seed']}: checkpoint {f['unit']} beside the network it grew "
        f"from (checkpoint {f['from_unit']} of its first stage), same start. Dotted: the second "
        "drive ends.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.13, wspace=0.12)
    fig.savefig(out / "S10_failure.png", dpi=150)
    plt.close(fig)


def draw_figures(study: ModuleType, made: dict[str, Any], runs_dir: Path, out: Path) -> None:
    """Draw all three pictures into ``out``. ``study`` is the running study_s10 module."""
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
    _seeds(plt, study, made, out)
    _failure(plt, study, made, runs_dir, out)
    print(f"figures: {out.name}/S10_curves, S10_seeds, S10_failure (.png)")
