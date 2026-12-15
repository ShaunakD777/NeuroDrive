"""The pictures of Study S9 (task 10.9), drawn from docs/studies/S9_results.json; the two that show
paths drive the checkpoints again. Called by ``scripts/study_s9.py --figures`` / ``--only-figures``
with matplotlib available (``uv run --with matplotlib``).

S9_methods.png: experience to the first lap and held-out progress per method and seed.
S9_ablations.png: what each change of PPO's settings did, one row per arm.
S9_noise.png: every default seed's last checkpoint by the exam and with its noise.
S9_lines.png: one lap of a default and a centring run beside the expert's, and e_in per arm.
S9_failure.png: the picked failure, the mean network and the noisy driver from the same start.
"""

from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

# The reference categorical palette's slots, fixed per method as in S7 (violet for PPO, a new
# method). Validated; some colours sit below 3:1 against white, so every row is named directly.
COLOURS = {
    "imitation": "#257de0",
    "dagger": "#f47230",
    "ppo": "#6a4ce2",
    "ga": "#00b894",
    "random_search": "#f2a600",
}
METHODS = {
    "imitation": "imitation",
    "dagger": "DAgger-wide",
    "ppo": "PPO (default)",
    "ga": "GA",
    "random_search": "random search",
}
ARM_NAMES = {
    "default": "default",
    "gamma_095": "γ 0.95",
    "gamma_0999": "γ 0.999",
    "entropy_0003": "entropy 0.003",
    "entropy_001": "entropy 0.01",
    "no_crash_penalty": "no crash penalty",
    "centring": "centring penalty",
}
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
PPO, MUTED, OTHER = COLOURS["ppo"], "#a9a9a9", "#f47230"


def _dots(ax, values, y, colour, missing_at=None, hollow=False):
    """One row: a dot per seed (equal values spread a little up and down so each shows), the
    median as a tick; a missing value is an x at ``missing_at``."""
    present = [(i, v) for i, v in enumerate(values) if v is not None]
    n = max(len(values) - 1, 1)
    for i, v in enumerate(values):
        at = y + 0.36 * (i / n - 0.5)
        if v is not None:
            face = "white" if hollow else colour
            edge = colour if hollow else "white"
            ax.scatter(v, at, s=34, color=face, edgecolor=edge, linewidth=1.2, zorder=3)
        elif missing_at is not None:
            ax.scatter(missing_at, at, s=26, marker="x", color=colour, linewidth=1.5, zorder=3)
    if present:
        m = float(np.median([v for _, v in present]))
        if len(present) == len(values):
            ax.plot([m, m], [y - 0.32, y + 0.32], color=INK, linewidth=2, zorder=4)


def _rows(ax, names, title, xlabel):
    ax.set_yticks(range(len(names)), list(reversed(names)))
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_title(title, loc="left", color=INK, fontsize=9.5)
    ax.set_xlabel(xlabel)


def _methods(plt, made: dict[str, Any], out: Path) -> None:
    rows = {
        m: made["per_seed"]["default" if m == "ppo" else m] for m in METHODS
    }  # S7's runs cut at 10 M steps, as the hypotheses read them
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, m in enumerate(METHODS):
        y = len(METHODS) - 1 - i
        _dots(ax1, [r["x_lap"] for r in rows[m]], y, COLOURS[m], missing_at=2.5e7)
        _dots(ax2, [r["rule"]["P"] for r in rows[m]], y, COLOURS[m])
    ax1.set_xscale("log")
    ax1.axvline(1e7, color=INK_2, linewidth=1, linestyle=":")
    ax1.set_xlim(2.5e4, 5e7)
    _rows(
        ax1,
        list(METHODS.values()),
        "Driving needed to lap the training loop",
        "car-steps read before the first 10-of-10 exam (log; × = never within 10 M)",
    )
    _rows(
        ax2,
        list(METHODS.values()),
        "Unseen tracks, checkpoint chosen on the training loop",
        "median held-out progress P in the exam (share of 2 laps)",
    )
    ax2.set_xlim(-0.02, 1.04)
    ax2.axvline(made["baselines"]["hand_neuron"]["P"], color=INK_2, linewidth=1, linestyle="--")
    ax2.text(
        made["baselines"]["hand_neuron"]["P"] + 0.01,
        len(METHODS) - 0.62,
        "hand-wired neuron",
        color=INK_2,
        fontsize=7.5,
    )
    fig.text(
        0.01,
        0.01,
        "One dot per seed (10-19). Tick: the median (not drawn when a seed never lapped). "
        "Everything by the Driving Exam, which drives PPO without its noise.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "S9_methods.png", dpi=150)
    plt.close(fig)


def _ablations(plt, made: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.0), sharey=True)
    no_lap = 92.0
    laps = [
        r["last"]["noisy"]["L"]
        for a in ARM_NAMES
        for r in made["per_seed"][a]
        if r["last"]["noisy"]["L"] < no_lap
    ]
    lap_x = max(laps) + 0.12 * (max(laps) - min(laps) + 1)
    for i, arm in enumerate(ARM_NAMES):
        y, c = len(ARM_NAMES) - 1 - i, PPO if arm == "default" else MUTED
        rows = made["per_seed"][arm]
        noisy = [r["last"]["noisy"] for r in rows]
        _dots(axes[0], [r["e_fin"] for r in rows], y, c, missing_at=2.5e7)
        _dots(axes[1], [None if n["L"] >= no_lap else n["L"] for n in noisy], y, c, lap_x)
        _dots(axes[2], [n["P"] for n in noisy], y, c)
        _dots(axes[3], [n["off_centre"] for n in noisy], y, c)
    names = list(ARM_NAMES.values())
    axes[0].set_xscale("log")
    axes[0].axvline(1e7, color=INK_2, linewidth=1, linestyle=":")
    _rows(axes[0], names, "Learning to finish", "E until 90 % of drives finish (log)")
    _rows(axes[1], names, "Lap time", "training lap with noise (s)")
    _rows(axes[2], names, "Unseen tracks", "held-out progress P with noise")
    _rows(axes[3], names, "Distance from the centreline", "mean |e| with noise (m)")
    axes[2].set_xlim(-0.02, 1.04)
    axes[3].set_xlim(left=0)
    fig.text(
        0.01,
        0.01,
        "One dot per seed (10-19), last checkpoint (10 M steps), each driven with its own learned "
        "noise: not the Driving Exam. × = never finished, or no finished drive. "
        "Tick: the median, drawn when every seed has a value.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "S9_ablations.png", dpi=150)
    plt.close(fig)


def _noise(plt, made: dict[str, Any], out: Path) -> None:
    rows = made["per_seed"]["default"]
    names = [f"seed {r['seed']}" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, key in zip(axes, ("T", "P"), strict=True):
        for i, r in enumerate(rows):
            y = len(rows) - 1 - i
            exam, noisy = r["last"][key], r["last"]["noisy"][key]
            ax.plot([exam, noisy], [y, y], color=MUTED, linewidth=2, zorder=2)
            ax.scatter(
                noisy, y, s=46, color=PPO, edgecolor="white", linewidth=1.2, zorder=3,
                label="with its learned noise" if i == 0 else None,
            )  # fmt: skip
            ax.scatter(
                exam, y, s=46, color="white", edgecolor=INK, linewidth=1.5, zorder=4,
                label="Driving Exam (no noise)" if i == 0 else None,
            )  # fmt: skip
        ax.set_xlim(-0.04, 1.04)
    _rows(axes[0], names, "Training loop", "share of drives finished, T")
    _rows(axes[1], names, "Unseen tracks", "median progress P (share of 2 laps)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower right", ncols=2, fontsize=8)
    fig.text(
        0.01,
        0.02,
        "Default PPO, last checkpoint. Noise: 5 seeded repeats.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "S9_noise.png", dpi=150)
    plt.close(fig)


def typical_seed(made: dict[str, Any]) -> int:
    """The seed drawn on the map: both arms finish with noise, and the default's e_in is the
    closest to the default arm's median (ties: the lowest seed)."""
    rows = zip(made["per_seed"]["default"], made["per_seed"]["centring"], strict=True)
    both = [
        (d["seed"], d["last"]["noisy"]["e_in"])
        for d, c in rows
        if d["last"]["noisy"]["e_in"] is not None and c["last"]["noisy"]["e_in"] is not None
    ]
    middle = float(np.median([e for _, e in both]))
    return min(both, key=lambda p: (abs(p[1] - middle), p[0]))[0]


def _road(ax, track) -> None:
    for edge in (track.left, track.right):
        closed = np.vstack([edge, edge[:1]])
        ax.plot(closed[:, 0], closed[:, 1], color=INK_2, linewidth=0.8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def _lines(plt, study: ModuleType, made: dict[str, Any], runs_dir: Path, out: Path) -> None:
    seed = typical_seed(made)
    track = study.load_track(study.TRAINING_TRACK)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": (1.4, 1)})
    _road(ax1, track)
    part, rec = study.exam_track(track, study.ScriptedExpert)
    drives = [("scripted expert", INK, "--", part, rec, 0)]
    for arm, colour in (("default", PPO), ("centring", OTHER)):
        row = next(r for r in made["per_seed"][arm] if r["seed"] == seed)
        unit, std = row["last"]["unit"], row["last"]["std"]
        network = study.RunStore.open(runs_dir / row["run_id"]).load_checkpoint(unit)
        rng = study.noise_rng(seed, unit, 0, track.name)
        driver = study.NoisyDriver(network, std, rng)
        part, rec = study.exam_track(track, lambda world, d=driver: d)
        car = next(i for i, e in enumerate(part.episodes) if e["completed"])
        drives.append((f"PPO, {ARM_NAMES[arm]}", colour, "-", part, rec, car))
    for name, colour, style, _, rec, car in drives:
        p = rec.progress[:, car]
        lap = (p >= track.length) & (p <= 2 * track.length)  # the second, flying lap
        x, y = rec.x[lap, car], rec.y[lap, car]
        ax1.plot(x, y, color=colour, linewidth=1.8, linestyle=style, label=name)
    ax1.legend(frameon=False, loc="center", fontsize=8)
    ax1.set_title(f"One flying lap of the training loop, seed {seed}", loc="left", fontsize=9.5)
    for i, arm in enumerate(ARM_NAMES):
        y = len(ARM_NAMES) - 1 - i
        c = PPO if arm == "default" else OTHER if arm == "centring" else MUTED
        _dots(ax2, [r["last"]["noisy"]["e_in"] for r in made["per_seed"][arm]], y, c)
    expert = made["expert_line"]["e_in"]
    ax2.axvline(expert, color=INK, linewidth=1.2, linestyle="--")
    ax2.text(expert, len(ARM_NAMES) - 0.52, " expert", color=INK_2, fontsize=7.5)
    _rows(
        ax2,
        list(ARM_NAMES.values()),
        "Inside offset at the apex",
        "e_in (m): right = cuts the bend, left = runs wide",
    )
    fig.text(
        0.01,
        0.01,
        "Last checkpoints with their learned noise. Right: one dot per seed whose drives finish; "
        "a tick marks the median when all 10 do.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "S9_lines.png", dpi=150)
    plt.close(fig)


def _failure(plt, study: ModuleType, made: dict[str, Any], runs_dir: Path, out: Path) -> None:
    f = made["failure"]
    track = study.load_track(f["track"])
    drives = study.failure_drives(
        runs_dir, f["run_id"], f["unit"], f["std"], f["seed"], f["track"], f["start_index"]
    )
    mean, noisy = drives["mean"], drives["noisy"]
    shown = min(mean["steps"] + 60, noisy["steps"])  # the noisy drive, 2 s past the other's end
    fig = plt.figure(figsize=(11, 5.4))
    grid = fig.add_gridspec(3, 2, width_ratios=(1, 1.2), hspace=0.45)
    ax = fig.add_subplot(grid[:, 0])
    _road(ax, track)
    for d, n, colour, name in (
        (noisy, shown, PPO, "with its noise"),
        (mean, mean["steps"], OTHER, "mean network (exam)"),
    ):
        ax.plot(d["x"][: n + 1], d["y"][: n + 1], color=colour, linewidth=2.2, label=name)
    ax.plot(mean["x"][-1], mean["y"][-1], marker="X", color=INK, markersize=9, linestyle="none")
    ax.annotate(
        f["card"]["status"],
        (mean["x"][-1], mean["y"][-1]),
        xytext=(8, 6),
        textcoords="offset points",
    )
    xs = np.concatenate([mean["x"], noisy["x"][: shown + 1]])
    ys = np.concatenate([mean["y"], noisy["y"][: shown + 1]])
    ax.set_xlim(xs.min() - 20, xs.max() + 20)
    ax.set_ylim(ys.min() - 20, ys.max() + 20)
    ax.legend(frameon=False, loc="best", fontsize=8)
    ax.set_title(f"{f['track']}, start {f['start_index'] + 1}", loc="left", fontsize=9.5)
    panels = (
        ("steering (−1 left, +1 right)", lambda d: d["action"][:, 0], (-1.05, 1.05)),
        ("throttle (−1 brake, +1 accelerate)", lambda d: d["action"][:, 1], (-1.05, 1.05)),
        ("speed (m/s)", lambda d: d["v"][:-1], (0, 32)),
    )
    for i, (title, value, limits) in enumerate(panels):
        a = fig.add_subplot(grid[i, 1])
        for d, n, colour in ((noisy, shown, PPO), (mean, mean["steps"], OTHER)):
            a.plot(np.arange(n) / study.FPS, value(d)[:n], color=colour, linewidth=1.5)
        a.axhline(0, color=GRID, linewidth=1)
        a.axvline(mean["steps"] / study.FPS, color=INK_2, linewidth=1, linestyle=":")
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
        f"Default PPO, seed {f['seed']}, checkpoint {f['unit']}: the same network from the same "
        f"start, σ = ({f['std'][0]:.2f}, {f['std'][1]:.2f}). Dotted: the mean network's drive "
        "ends.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.13, wspace=0.12)
    fig.savefig(out / "S9_failure.png", dpi=150)
    plt.close(fig)


def draw_figures(study: ModuleType, made: dict[str, Any], runs_dir: Path, out: Path) -> None:
    """Draw all five pictures into ``out``. ``study`` is the running study_s9 module."""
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
    _methods(plt, made, out)
    _ablations(plt, made, out)
    _noise(plt, made, out)
    _lines(plt, study, made, runs_dir, out)
    _failure(plt, study, made, runs_dir, out)
    print(f"figures: {out.name}/S9_methods, S9_ablations, S9_noise, S9_lines, S9_failure (.png)")
