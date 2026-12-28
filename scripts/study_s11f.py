"""Study S11f: why do some drivers do better on right-hand roads? (limitation L12.5)

Run from the repository root:

    uv run python scripts/study_s11f.py --drive --workers 11              # drive, then analyse
    uv run python scripts/study_s11f.py                                   # only analyse
    uv run --with matplotlib python scripts/study_s11f.py --only-figures  # redraw from the JSON

Predictions and rules: docs/studies/S11f.md, committed before any drive. Nothing is trained.

The mirror image o' of an observation o swaps the left and right rays, keeps the middle ray and the
speed, and negates the heading error. With steering s and throttle u, a driver without a side has
s(o') = -s(o) and u(o') = u(o). Its **leans** measure how far it is from that:

    steering lean a_s = (s(o) + s(o')) / 2        throttle lean a_u = (u(o) - u(o')) / 2

``Symmetrised`` removes one lean or both while driving: s - a_s, u - a_u. The mirror gap M that is
left (S11: average progress on the original roads minus their mirror images) shows which output
carried it. Drives are cached in ``runs/.s11f_drives/``; S11's cache is only read.
"""

import argparse
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from neurodrive.core.rng import make_rng
from neurodrive.env.policies import Policy, network_policy
from neurodrive.experiment.exam import exam_track
from neurodrive.experiment.store import RunStore

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S11f_results.json"
FIGURE = ROOT / "docs" / "studies" / "figures" / "S11f_lean.png"
DATASETS = ROOT / "data" / "demos"

GROUPS = {  # the networks driven again: name -> (S11's arm, S11's rule)
    "imitation_normal": ("imitation", "normal"),
    "imitation_fast": ("imitation", "fast"),
    "imitation_ga": ("imitation_ga", "fast"),
    "imitation_ppo": ("imitation_ppo", "fast"),
}
LEANERS = ("imitation_fast", "imitation_ga")  # the arms L1 and L2 are about
VARIANTS = ("none", "steer", "throttle", "both")  # which output is symmetrised
KEPT = ("progress_frac", "status", "steps", "end_s_m", "best_lap_s")  # S11's fields
MIRROR_ORDER = [4, 3, 2, 1, 0, 5, 6]


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s11() -> ModuleType:
    return script("study_s11")


# ── the mirror ──────────────────────────────────────────────────────────────────────────────


def mirrored(observations: np.ndarray) -> np.ndarray:
    """What a car would see with left and right exchanged. Applied twice it changes nothing."""
    out = np.asarray(observations, dtype=np.float64)[..., MIRROR_ORDER].copy()
    out[..., 6] = 0.0 - out[..., 6]
    return out


def leans(policy: Policy, observations: np.ndarray) -> np.ndarray:
    """(a_s, a_u) per observation, shape (n, 2)."""
    here, there = policy.act(observations), policy.act(mirrored(observations))
    return np.stack([(here[:, 0] + there[:, 0]) / 2.0, (here[:, 1] - there[:, 1]) / 2.0], axis=1)


class Symmetrised:
    """A driver with its steering lean, its throttle lean, both or neither taken out."""

    def __init__(self, policy: Policy, variant: str) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.policy, self.variant = policy, variant

    def act(self, observations: np.ndarray) -> np.ndarray:
        action = self.policy.act(observations)
        if self.variant == "none":
            return action
        out = np.array(action, dtype=np.float64)
        there = self.policy.act(mirrored(observations))
        if self.variant in ("steer", "both"):
            out[:, 0] = (action[:, 0] - there[:, 0]) / 2.0
        if self.variant in ("throttle", "both"):
            out[:, 1] = (action[:, 1] + there[:, 1]) / 2.0
        return out


# ── the networks and their drives ───────────────────────────────────────────────────────────


@cache
def stored() -> dict[str, Any]:
    return json.loads(s11().RESULTS_FILE.read_text(encoding="utf-8"))


def networks(group: str) -> list[dict[str, Any]]:
    """The group's ten networks, seeds in order: run, unit and S11's M."""
    arm, rule = GROUPS[group]
    return [
        {"seed": r["seed"], "run_id": r["run_id"], "unit": r[rule]["unit"], "M": r[rule]["M"]}
        for r in stored()["per_seed"][arm]
    ]


def drive_file(runs_dir: Path, run_id: str, unit: int, variant: str) -> Path:
    return runs_dir / ".s11f_drives" / f"{run_id}-u{unit}-{variant}.json"


def _drive_job(job: tuple[str, str, int, str]) -> None:
    folder, run_id, unit, variant = job
    network = RunStore.open(Path(folder) / run_id).load_checkpoint(unit)
    study, drives = s11(), {}
    for track in study.roads():
        policy = Symmetrised(network_policy(network), variant)
        part, _ = exam_track(track, lambda world, p=policy: p, study.starts_on(track))
        drives[track.name] = [{k: e[k] for k in (*KEPT, "mean_speed")} for e in part.episodes]
    path = drive_file(Path(folder), run_id, unit, variant)
    path.parent.mkdir(exist_ok=True)
    text = json.dumps({"roads": study.roads_digest(), "drives": drives}, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")


def load(runs_dir: Path, run_id: str, unit: int, variant: str) -> dict[str, Any] | None:
    path = drive_file(runs_dir, run_id, unit, variant)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == s11().roads_digest() else None


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    wanted = dict.fromkeys(
        (n["run_id"], n["unit"], v) for g in GROUPS for n in networks(g) for v in VARIANTS
    )
    jobs = [(str(runs_dir), *w) for w in wanted if again or load(runs_dir, *w) is None]
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} drivers on 40 roads", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(_drive_job, jobs), start=1):
            if i % 20 == 0 or i == len(jobs):
                print(f"{datetime.now():%H:%M:%S} {i} of {len(jobs)}", flush=True)


# ── the numbers ─────────────────────────────────────────────────────────────────────────────


@cache
def expert_frames() -> np.ndarray:
    with np.load(DATASETS / s11().DATASET / "dataset.npz") as data:
        return np.array(data["observation"], dtype=np.float64)


def lean_numbers(runs_dir: Path, run_id: str, unit: int) -> dict[str, float]:
    """Over the expert's frames: the average size of each lean, and its signed average."""
    network = RunStore.open(runs_dir / run_id).load_checkpoint(unit)
    a = leans(network_policy(network), expert_frames())
    size, mean = np.abs(a).mean(axis=0), a.mean(axis=0)
    return {
        "size_steer": float(size[0]),
        "size_throttle": float(size[1]),
        "mean_steer": float(mean[0]),
        "mean_throttle": float(mean[1]),
    }


def larger_lean(n: dict[str, float]) -> float:
    """The signed average of the output that leans more (by average size)."""
    return n["mean_steer"] if n["size_steer"] > n["size_throttle"] else n["mean_throttle"]


def share_removed(before: float, after: float) -> float:
    """1 - |M after| / |M before|: 1 = the gap is gone, 0 = unchanged, below 0 = it grew."""
    return 1.0 - abs(after) / abs(before)


def paired(a: list[float], b: list[float]) -> dict[str, Any]:
    d = script("study_s7").paired(a, b, s11().BOOTSTRAP_SEED)
    low, high = d["ci"]
    return {"estimate": d["estimate"], "ci": [low, high], "sign": int(low > 0) - int(high < 0)}


def spearman_interval(x: list[float], y: list[float]) -> dict[str, Any]:
    """Spearman's rho over networks, 95 % bootstrap interval over networks."""
    s11b, rng = script("study_s11b"), make_rng(s11().BOOTSTRAP_SEED)
    a, b = np.array(x), np.array(y)
    rho = [s11b.spearman(list(a[i]), list(b[i])) for i in rng.integers(0, len(a), (2000, len(a)))]
    low, high = np.percentile([r for r in rho if r is not None], (2.5, 97.5))
    return {
        "rho": s11b.spearman(x, y),
        "ci": [float(low), float(high)],
        "sign": int(low > 0) - int(high < 0),
        "n": len(x),
    }


def by_side(drives: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, float]]:
    """Originals and mirror images apart: average speed and how the 200 drives ended."""
    out = {}
    for side, odd in (("original", 0), ("mirror", 1)):
        e = [x for i, t in enumerate(s11().roads()) if i % 2 == odd for x in drives[t.name]]
        ends = [x["status"] for x in e]
        out[side] = {
            "mean_speed": float(np.mean([x["mean_speed"] for x in e])),
            **{k: ends.count(k) / len(e) for k in ("finished", "crashed", "stalled", "timeout")},
        }
    return out


def road_gap(drives: dict[str, list[dict[str, Any]]]) -> tuple[float, float]:
    """(M, Q) of one driver over the 40 roads, S11's way."""
    table = s11().progress_table(drives)[None]
    both = s11().BANDS["all"]
    return (
        float(s11().seed_values(s11().mirror_gap(table), both)[0]),
        float(s11().seed_values(s11().quality(table), both)[0]),
    )


def failure(runs_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    """The picked network on the road where the original lags its mirror image most (ties: the
    first), from the original's start that gets least far (ties: the first), beside the same
    start on the mirror image; read 1 s, 0.5 s and 1 step before the original's drive ends."""
    study, s9 = s11(), script("study_s9")
    drives = load(runs_dir, row["run_id"], row["unit"], "none")
    table = study.progress_table(drives)
    r = int(np.argmin(table[:, 0] - table[:, 1]))
    left, right = study.roads()[2 * r], study.roads()[2 * r + 1]
    car = min(range(10), key=lambda i: drives[left.name][i]["progress_frac"])
    policy = network_policy(RunStore.open(runs_dir / row["run_id"]).load_checkpoint(row["unit"]))
    a = s9.labelled_drive(policy, left, car, study.starts_on(left))
    b = s9.labelled_drive(policy, right, car, study.starts_on(right))

    def moment(back: int) -> dict[str, Any]:
        t = max(0, a["steps"] - back)
        obs = a["observation"][t]
        # the mirror drive at the same distance along the road
        k = int(np.searchsorted(b["progress_m"][: b["steps"]], a["progress_m"][t]))
        k = min(k, b["steps"] - 1)
        return {
            "time_s": round(t / study.FPS, 2),
            "progress_m": round(float(a["progress_m"][t]), 1),
            "speed_mps": round(float(a["v"][t]), 2),
            "rays_m": [round(float(o) * 50.0, 1) for o in obs[:5]],
            "heading_error_deg": round(float(obs[6]) * 180.0, 1),
            "action": [round(float(x), 3) for x in a["action"][t]],
            "answer_to_the_mirror_image": [
                round(float(x), 3) for x in policy.act(mirrored(obs[None]))[0]
            ],
            "expert_label": [round(float(x), 3) for x in a["label"][t]],
            "mirror_drive_speed_mps": round(float(b["v"][k]), 2),
            "mirror_drive_action": [round(float(x), 3) for x in b["action"][k]],
        }

    return {
        "run_id": row["run_id"],
        "unit": row["unit"],
        "seed": row["seed"],
        "road": left.name,
        "start_index": car,
        "road_progress": [float(x) for x in table[r]],
        "status": [a["episode"]["status"], b["episode"]["status"]],
        "progress_frac": [a["episode"]["progress_frac"], b["episode"]["progress_frac"]],
        "end": script("study_s7_followup").where_on_track(left, float(a["episode"]["end_s_m"])),
        "moments": {n: moment(k) for n, k in (("1 s", 30), ("0.5 s", 15), ("last step", 1))},
    }


def judge(groups: dict[str, list[dict[str, Any]]], everyone: list[dict[str, Any]]) -> dict:
    """L1-L3 by the rules of S11f.md."""

    def col(group: str, key: str) -> list[float]:
        return [n[key] for n in groups[group]]

    l1 = {
        g: {
            k: paired(col(g, f"size_{k}"), col("imitation_normal", f"size_{k}"))
            for k in ("steer", "throttle")
        }
        for g in ("imitation_fast", "imitation_ga", "imitation_ppo")
    }
    l2 = {}
    for g in GROUPS:
        m = {v: float(np.median([n["drives"][v]["M"] for n in groups[g]])) for v in VARIANTS}
        l2[g] = {
            "median_M": m,
            "share_removed": {v: share_removed(m["none"], m[v]) for v in ("steer", "throttle")},
            "M_minus_none": {
                v: paired(
                    [n["drives"][v]["M"] for n in groups[g]],
                    [n["drives"]["none"]["M"] for n in groups[g]],
                )
                for v in ("steer", "throttle")
            },
        }
    m = [n["M"] for n in everyone]
    l3 = {
        "larger": spearman_interval([larger_lean(n) for n in everyone], m),
        "steer": spearman_interval([n["mean_steer"] for n in everyone], m),
        "throttle": spearman_interval([n["mean_throttle"] for n in everyone], m),
    }
    shares = [l2[g]["share_removed"] for g in LEANERS]
    return {
        "L1": {
            "holds": all(max(c["sign"] for c in l1[g].values()) == 1 for g in LEANERS),
            "size_minus_normal": l1,
        },
        "L2": {
            "holds": all(s["throttle"] >= 0.5 and s["steer"] < s["throttle"] for s in shares),
            "groups": l2,
        },
        "L3": {"holds": l3["larger"]["sign"] != 0, "rank_correlation_with_M": l3},
    }


def analyse(runs_dir: Path) -> dict[str, Any]:
    study, groups, same = s11(), {}, 0
    for g in GROUPS:
        groups[g] = []
        for n in networks(g):
            row = {**n, **lean_numbers(runs_dir, n["run_id"], n["unit"]), "drives": {}}
            for v in VARIANTS:
                d = load(runs_dir, n["run_id"], n["unit"], v)
                if d is None:
                    raise SystemExit(f"no drives of {n['run_id']} ({v}); run --drive")
                gap, q = road_gap(d)
                row["drives"][v] = {"M": gap, "Q": q, "sides": by_side(d)}
                if v == "none":  # guard: S11's own drives, to the last digit
                    old = study.load_drives(runs_dir, n["run_id"], n["unit"])
                    new = {t: [{k: e[k] for k in KEPT} for e in x] for t, x in d.items()}
                    if new != old or gap != n["M"]:
                        raise SystemExit(f"{n['run_id']} no longer drives as in S11")
                    same += 1
            groups[g].append(row)
    everyone = []
    for arm in study.ARMS:
        rule = "fast" if arm in study.ONLY_FAST else "normal"
        for r in stored()["per_seed"][arm]:
            unit = r[rule]["unit"]
            leaning = lean_numbers(runs_dir, r["run_id"], unit)
            everyone.append({"arm": arm, "seed": r["seed"], "M": r[rule]["M"], **leaning})
    leftover = max(abs(n["drives"]["both"]["M"]) for g in groups.values() for n in g)
    summary = {
        g: {
            **{k: float(np.median([n[k] for n in rows])) for k in LEAN_KEYS},
            "Q": {v: float(np.median([n["drives"][v]["Q"] for n in rows])) for v in VARIANTS},
            "size_of_M": {
                v: float(np.median([abs(n["drives"][v]["M"]) for n in rows])) for v in VARIANTS
            },
            "sides": {
                side: {
                    k: float(np.mean([n["drives"]["none"]["sides"][side][k] for n in rows]))
                    for k in ("mean_speed", "finished", "crashed", "stalled", "timeout")
                }
                for side in ("original", "mirror")
            },
        }
        for g, rows in groups.items()
    }
    pick = min(groups["imitation_ga"], key=lambda n: (n["M"], n["seed"]))
    made = {
        "study": "S11f",
        "guards": {"driven_again_equal_to_s11": same, "largest_M_fully_symmetrised": leftover},
        "predictions": judge(groups, everyone),
        "summary": summary,
        "networks": groups,
        "all_130": everyone,
        "failure": failure(runs_dir, pick),
    }
    text = json.dumps(made, indent=1, sort_keys=True)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8", newline="\n")
    return made


LEAN_KEYS = ("size_steer", "size_throttle", "mean_steer", "mean_throttle")


def figures(made: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    colours = {"none": "#52514e", "steer": "#2a78d6", "throttle": "#eb6834"}
    names = {"none": "as trained", "steer": "steering made even", "throttle": "throttle made even"}
    for i, (v, colour) in enumerate(colours.items()):
        for g, rows in enumerate(made["networks"].values()):
            m, x = [n["drives"][v]["M"] for n in rows], g + (i - 1) * 0.25
            left.plot([x] * len(m), m, "o", color=colour, alpha=0.35, ms=4)
            label = names[v] if g == 0 else None
            left.plot([x - 0.09, x + 0.09], [np.median(m)] * 2, color=colour, lw=3, label=label)
    left.axhline(0, color="#999999", lw=0.8)
    left.set_xticks(range(4), [g.replace("_", "\n") for g in made["networks"]])
    left.set_ylabel("Mirror gap M (below 0: better on mirror images)")
    left.set_title("Gap with one output made even (bar: median)", fontsize=10)
    left.legend(frameon=False, fontsize=8)
    rows = made["all_130"]
    right.plot([n["mean_throttle"] for n in rows], [n["M"] for n in rows], "o", ms=4, alpha=0.6)
    right.axhline(0, color="#999999", lw=0.8)
    right.axvline(0, color="#999999", lw=0.8)
    right.set_xlabel("Throttle lean a_u (above 0: more throttle on left-hand views)")
    right.set_ylabel("Mirror gap M")
    right.set_title("S11's 130 networks", fontsize=10)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURE, dpi=130)


def main() -> None:
    parser = argparse.ArgumentParser(description="Study S11f (limitation L12.5)")
    parser.add_argument("--drive", action="store_true", help="make the missing drives")
    parser.add_argument("--drive-again", action="store_true", help="make every drive again")
    parser.add_argument("--figures", action="store_true")
    parser.add_argument("--only-figures", action="store_true")
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if args.only_figures:
        figures(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    if args.drive or args.drive_again:
        drive(args.runs_dir, args.workers, args.drive_again)
    made = analyse(args.runs_dir)
    shown = {k: made[k] for k in ("guards", "predictions", "summary", "failure")}
    print(json.dumps(shown, indent=1))
    if args.figures:
        figures(made)


if __name__ == "__main__":
    main()
