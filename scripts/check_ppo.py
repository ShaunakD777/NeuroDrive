"""Task 10.7's check: PPO on the corridor and on the track, against REINFORCE and the actor-critic.

Written down in the task Brief (2026-12-10) before any run:

- **C1 (the corridor):** in every seed 0-4, 100 updates of 16 episodes bring the deterministic
  mini-exam to at least 95; the first unit at 95 (measured every 5 updates) is compared with the
  actor-critic's (task 10.6).
- **T1 (the phase criterion, previewed):** on ``train_loop_01``, seeds 0-4, ``--units`` updates of
  20 cars from random starts, the mean network laps from all 10 exam starts at some checkpoint in
  at least 3 of the 5 seeds.
- **T2:** in seeds 0-2, where REINFORCE or the actor-critic lapped from all 10 starts, PPO's first
  such checkpoint needs no more environment steps than the earlier of the two.

How: ``--corridor`` runs in this process (about 40 s); ``--track`` trains the track seeds through
``experiment/runner.run`` (checkpoints and Driving Exams as for every learner, exam time outside
the training clock) into ``runs/.ppo_check/`` (git-ignored), one process per seed, tag
``check-s<k>``. REINFORCE's and the actor-critic's run folders are read from
``runs/.reinforce_check/`` and ``runs/.actor_critic_check/`` (tasks 10.5 and 10.6, same seeds and
the same cars); the actor-critic's corridor numbers from its ``results.json``. Without options it
only analyses what is there; results go to ``runs/.ppo_check/results.json`` and are printed. A
check for the task Report, not a study (Study S9 is task 10.9).

Reproduce: ``uv run python scripts/check_ppo.py --corridor --track``.
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from neurodrive.core.nn.forward import forward
from neurodrive.core.rng import make_rng
from neurodrive.env.track import Track
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.experiment.runner import Budget, run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.rl.ppo import CORRIDOR_PPO_SETTINGS, PPOLearner, PPOSettings
from neurodrive.learn.rl.rollout import CorridorEnv, TrackEnv
from neurodrive.learn.rl.toy_env import evaluate

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "runs" / ".ppo_check"
OTHERS = {
    "reinforce": REPO / "runs" / ".reinforce_check",
    "actor_critic": REPO / "runs" / ".actor_critic_check",
}
TRACK_NAME = "train_loop_01"
TRACK_CARS = 20
CORRIDOR_CARS = 16
CORRIDOR_UNITS = 100
SEEDS = range(5)
PAIRED_SEEDS = (0, 1, 2)


class _Mean:
    """Drives a network's output: the policy's deterministic mode (the mean action)."""

    def __init__(self, network) -> None:
        self.network = network

    def act(self, observations: np.ndarray) -> np.ndarray:
        return forward(self.network, observations).output


def _settings_dict(settings: PPOSettings) -> dict[str, Any]:
    d = asdict(settings)
    d["spec"] = list(settings.spec.layer_sizes)
    d["critic_spec"] = list(settings.critic_spec.layer_sizes)
    return d


def _first_unit_at(exams: list[list[float]], level: float) -> int | None:
    return next((int(u) for u, v in exams if v >= level), None)


# ── C1: the corridor ─────────────────────────────────────────────────────────────────────────


def corridor() -> dict[str, Any]:
    ac_file = OTHERS["actor_critic"] / "results.json"
    ac = json.loads(ac_file.read_text(encoding="utf-8")) if ac_file.is_file() else {}
    ac_seeds = {s["seed"]: s for s in ac.get("corridor", {}).get("seeds", [])}
    seeds = []
    for seed in SEEDS:
        learner = PPOLearner(CORRIDOR_PPO_SETTINGS, CorridorEnv(CORRIDOR_CARS), make_rng(seed))
        exams = [(0, evaluate(_Mean(learner.policy.network)).mean_return)]
        lines = []
        t0 = time.perf_counter()
        for unit in range(1, CORRIDOR_UNITS + 1):
            m = learner.train_unit().metrics
            lines.append(
                {
                    k: m[k]
                    for k in ("mean_return", "explained_variance", "clip_fraction", "approx_kl")
                }
                | {"next_std": m["next_std"]}
            )
            if unit % 5 == 0:
                exams.append((unit, evaluate(_Mean(learner.policy.network)).mean_return))
        other = ac_seeds.get(seed)
        seeds.append(
            {
                "seed": seed,
                "exam": exams,
                "lines": lines,
                "seconds": time.perf_counter() - t0,
                "first_95": _first_unit_at(exams, 95.0),
                "actor_critic_first_95": other["first_95"] if other else None,
                "actor_critic_last": other["exam"][-1][1] if other else None,
            }
        )
    return {
        "settings": _settings_dict(CORRIDOR_PPO_SETTINGS),
        "cars": CORRIDOR_CARS,
        "units": CORRIDOR_UNITS,
        "seeds": seeds,
        "C1": all(s["exam"][-1][1] >= 95.0 for s in seeds),
    }


# ── T1, T2: the track ────────────────────────────────────────────────────────────────────────


def _train_track(job: tuple[int, int]) -> str:
    seed, units = job
    track = Track.from_json(DEFAULT_TRACKS_DIR / f"{TRACK_NAME}.json")
    settings = PPOSettings()
    config = {
        "method": "ppo",
        "seed": seed,
        "track": TRACK_NAME,
        "cars": TRACK_CARS,
        "ppo": _settings_dict(settings),
        "budget": {"units": units},
    }
    store = RunStore.create(OUT, "ppo", f"check-s{seed}", config)
    learner = PPOLearner(settings, TrackEnv(track, TRACK_CARS), make_rng(seed))
    run(learner, store, Budget(units=units), exams=True, mirror=False)
    return store.path.name


def train_track(units: int, workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name in pool.map(_train_track, [(s, units) for s in SEEDS]):
            print("trained", name, flush=True)


def _newest_runs(folder: Path, method: str) -> dict[int, Path]:
    found: dict[int, Path] = {}
    for run_folder in sorted(folder.glob(f"*-{method}-check-s*")):
        seed = int(run_folder.name.rsplit("-s", 1)[1].split("-")[0])
        found[seed] = run_folder  # names start with the time: the newest wins
    return found


def _loop_card(store: RunStore, unit: int) -> dict[str, Any]:
    card = json.loads((store.path / "exams" / f"unit_{unit}.json").read_text(encoding="utf-8"))
    (loop,) = [t for t in card["tracks"] if t["track"] == TRACK_NAME]
    a = loop["aggregate"]
    return {
        "unit": unit,
        "progress_median": a["progress_frac_median"],
        "completion_rate": a["completion_rate"],
        "crash_rate": a["crash_rate"],
        "best_lap_s": a.get("median_best_lap_s"),
        "heldout_progress_median": card["heldout"]["progress_frac_median"],
        "heldout_completion_rate": card["heldout"]["completion_rate"],
    }


def _quarters(values: list[float]) -> list[float | None]:
    return [float(np.median(q)) if len(q) else None for q in np.array_split(values, 4)]


def summarise(folder: Path) -> dict[str, Any]:
    """One run folder: its exam cards on the training loop, the first 10/10 and its cost."""
    store = RunStore.open(folder)
    lines = store.read_metrics()
    steps = {m["unit"]: m["env_steps_total"] for m in lines}
    units = sorted(int(p.stem.split("_")[1]) for p in (folder / "exams").glob("unit_*.json"))
    cards = [_loop_card(store, u) for u in units]
    chosen = max(cards, key=lambda c: (c["progress_median"], c["completion_rate"], -c["unit"]))
    full = next((c["unit"] for c in cards if c["completion_rate"] == 1.0), None)
    returns = [m["mean_return"] for m in lines]
    out: dict[str, Any] = {
        "run": folder.name,
        "status": store.read_meta()["status"],
        "units": len(lines),
        "env_steps": lines[-1]["env_steps_total"] if lines else 0,
        "training_s": lines[-1]["wall_clock_s"] if lines else 0.0,
        "untrained": cards[0],
        "chosen": chosen,
        "last": cards[-1],
        "full_lap_units": [c["unit"] for c in cards if c["completion_rate"] == 1.0],
        "first_unit_all_10_laps": full,
        "env_steps_at_first_10_laps": steps.get(full) if full else None,
        "first_unit_a_drive_finished": next(
            (m["unit"] for m in lines if m["finished_share"] > 0), None
        ),
        "mean_return_first_10": float(np.mean(returns[:10])),
        "mean_return_last_10": float(np.mean(returns[-10:])),
        "best_mean_return": max(returns),
        "finished_share_last_10": float(np.mean([m["finished_share"] for m in lines[-10:]])),
        "std_last": lines[-1]["next_std"],
    }
    if lines and "approx_kl" in lines[0]:
        ok = [m for m in lines if m["approx_kl"] is not None]
        out["approx_kl_median_by_quarter"] = _quarters([m["approx_kl"] for m in ok])
        out["approx_kl_max"] = max(m["approx_kl"] for m in ok)
        out["clip_fraction_median_by_quarter"] = _quarters([m["clip_fraction"] for m in ok])
        out["explained_variance_median_by_quarter"] = _quarters(
            [m["explained_variance"] for m in ok if m["explained_variance"] is not None]
        )
        out["diverged_units"] = sum(1 for m in lines if m["diverged"])
    return out


def analyse_track() -> dict[str, Any]:
    others = {
        method: {s: summarise(f) for s, f in _newest_runs(folder, method).items()}
        for method, folder in OTHERS.items()
    }
    seeds = []
    for seed, folder in sorted(_newest_runs(OUT, "ppo").items()):
        s = {"seed": seed, **summarise(folder)}
        s["others"] = {
            method: None
            if seed not in runs
            else {
                k: runs[seed][k]
                for k in (
                    "first_unit_all_10_laps",
                    "env_steps_at_first_10_laps",
                    "chosen",
                    "env_steps",
                    "training_s",
                    "first_unit_a_drive_finished",
                )
            }
            for method, runs in others.items()
        }
        seeds.append(s)
    lapped = [s["seed"] for s in seeds if s["first_unit_all_10_laps"] is not None]
    t2 = []
    for s in seeds:
        if s["seed"] not in PAIRED_SEEDS:
            continue
        theirs = [
            o["env_steps_at_first_10_laps"]
            for o in s["others"].values()
            if o and o["env_steps_at_first_10_laps"] is not None
        ]
        if not theirs:
            continue
        mine = s["env_steps_at_first_10_laps"]
        t2.append(
            {
                "seed": s["seed"],
                "ppo": mine,
                "earliest_other": min(theirs),
                "holds": mine is not None and mine <= min(theirs),
            }
        )
    return {
        "seeds": seeds,
        "lapped": lapped,
        "T1": len(lapped) >= 3,
        "T2_pairs": t2,
        "T2": bool(t2) and all(p["holds"] for p in t2),
    }


def _fmt(v: float | None, digits: int = 3) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{digits}f}"


def _steps(v: int | None) -> str:
    return "-" if v is None else f"{v / 1e6:.2f} M"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--corridor", action="store_true", help="train the corridor seeds 0-4")
    parser.add_argument("--track", action="store_true", help="train the track seeds 0-4")
    parser.add_argument("--units", type=int, default=300, help="track updates per seed")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results_path = OUT / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else {}
    if args.corridor:
        results["corridor"] = corridor()
    if args.track:
        train_track(args.units, args.workers)
    results["track"] = analyse_track()
    results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")

    if "corridor" in results:
        print("corridor (mini-exam, optimal 99.53; first unit >= 95, actor-critic in brackets):")
        for s in results["corridor"]["seeds"]:
            marks = dict((int(u), v) for u, v in s["exam"])
            print(
                f"  seed {s['seed']}: unit 0 {marks[0]:.2f}, 25 {marks[25]:.2f}, "
                f"50 {marks[50]:.2f}, 100 {marks[100]:.2f} [{_fmt(s['actor_critic_last'], 2)}]; "
                f"first >= 95 at {s['first_95']} [{s['actor_critic_first_95']}]; "
                f"sigma {s['lines'][-1]['next_std'][0]:.3f}; {s['seconds']:.1f} s"
            )
        print("  C1 (>= 95 in every seed):", results["corridor"]["C1"])
    print(f"track {TRACK_NAME} (training-loop exam: median progress / completion / crashes):")
    for s in results["track"]["seeds"]:
        u, c, last = s["untrained"], s["chosen"], s["last"]
        print(
            f"  seed {s['seed']} ({s['units']} units, {s['env_steps']:,} env steps, "
            f"{s['training_s'] / 60:.1f} min): unit 0 {_fmt(u['progress_median'])}; chosen unit "
            f"{c['unit']} {_fmt(c['progress_median'])} / {_fmt(c['completion_rate'])} / "
            f"{_fmt(c['crash_rate'])}; last {_fmt(last['progress_median'])} / "
            f"{_fmt(last['completion_rate'])}; 10/10 laps from unit {s['first_unit_all_10_laps']}"
            f" ({_steps(s['env_steps_at_first_10_laps'])}); sigma "
            f"{', '.join(f'{x:.3f}' for x in s['std_last'])}"
        )
        for method, o in s["others"].items():
            if o:
                print(
                    f"    {method}: 10/10 from unit {o['first_unit_all_10_laps']} "
                    f"({_steps(o['env_steps_at_first_10_laps'])}); chosen unit "
                    f"{o['chosen']['unit']} {_fmt(o['chosen']['progress_median'])} / "
                    f"{_fmt(o['chosen']['completion_rate'])}"
                )
        print(
            "    approx KL by quarter:",
            ", ".join(_fmt(v, 4) for v in s["approx_kl_median_by_quarter"]),
            "; clip fraction:",
            ", ".join(_fmt(v, 3) for v in s["clip_fraction_median_by_quarter"]),
            "; explained variance:",
            ", ".join(_fmt(v, 2) for v in s["explained_variance_median_by_quarter"]),
        )
    t = results["track"]
    print(f"  T1 (10/10 in >= 3 of 5 seeds): {t['T1']} (seeds {t['lapped']})")
    print(f"  T2 (no more steps than REINFORCE / actor-critic): {t['T2']} {t['T2_pairs']}")


if __name__ == "__main__":
    main()
