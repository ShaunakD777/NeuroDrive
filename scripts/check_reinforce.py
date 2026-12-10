"""Task 10.5's check: REINFORCE on the toy corridor, then on the track (ADR-084).

Written down in the task Brief (2026-12-10) before any run:

- **C1 (the sanity check):** on the corridor (10.4), in every seed 0-4, 100 updates of 16
  episodes ([1, 4, 1] network, sigma 0.5 to start, gamma 0.99, Adam eta 0.01) bring the
  deterministic mini-exam score to at least 95 (the optimal driver scores 99.53), including
  the seeds whose random network starts by steering into the walls. (Also a slow test.)
- **T1 (the track pilot):** on ``train_loop_01``, seeds 0-2, ``--units`` updates of 20 cars
  from random starts (the shared [7, 16, 16, 2] network, sigma 0.5, gamma 0.99, Adam eta
  0.001), the training-loop Driving Exam of the checkpoint chosen on the training loop (the
  best median progress, ties to the earlier unit) and of the last unit shows a clear rise in
  progress over the untrained network (unit 0). Success is a rise, not a lap: lapping is
  PPO's target (Phase 10's goal). Reported whatever it shows.

How: ``--corridor`` trains the corridor seeds in this process (about 15 s) and keeps every
update's mean return, sigma and, every 5 updates, the mini-exam score. ``--track`` trains the
track seeds through ``experiment/runner.run`` (checkpoints and Driving Exams as for every
learner, exam time outside the training clock) into ``runs/.reinforce_check/`` (git-ignored),
one process per seed, tag ``check-s<k>``. Without options it only analyses what is there; the
results go to ``runs/.reinforce_check/results.json`` and are printed. A check for the task
Report, not a study: REINFORCE against the other methods belongs to Study S9 (10.9), once
10.7b has made RL runs first-class.

Reproduce: ``uv run python scripts/check_reinforce.py --corridor --track``.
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
from neurodrive.learn.rl.reinforce import CORRIDOR_SETTINGS, ReinforceLearner, ReinforceSettings
from neurodrive.learn.rl.rollout import CorridorEnv, TrackEnv
from neurodrive.learn.rl.toy_env import evaluate

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "runs" / ".reinforce_check"
TRACK_NAME = "train_loop_01"
TRACK_CARS = 20
CORRIDOR_CARS = 16
CORRIDOR_UNITS = 100
CORRIDOR_SEEDS = range(5)
TRACK_SEEDS = (0, 1, 2)


class _Mean:
    """Drives a network's output: the policy's deterministic mode (the mean action)."""

    def __init__(self, network) -> None:
        self.network = network

    def act(self, observations: np.ndarray) -> np.ndarray:
        return forward(self.network, observations).output


def _settings_dict(settings: ReinforceSettings) -> dict[str, Any]:
    d = asdict(settings)
    d["spec"] = list(settings.spec.layer_sizes)
    return d


# ── the corridor (C1) ───────────────────────────────────────────────────────────────────────


def corridor() -> dict[str, Any]:
    seeds = []
    for seed in CORRIDOR_SEEDS:
        learner = ReinforceLearner(CORRIDOR_SETTINGS, CorridorEnv(CORRIDOR_CARS), make_rng(seed))
        exams = [(0, evaluate(_Mean(learner.policy.network)).mean_return)]
        returns, stds = [], []
        t0 = time.perf_counter()
        for unit in range(1, CORRIDOR_UNITS + 1):
            m = learner.train_unit().metrics
            returns.append(m["mean_return"])
            stds.append(m["next_std"][0])
            if unit % 5 == 0:
                exams.append((unit, evaluate(_Mean(learner.policy.network)).mean_return))
        seeds.append(
            {
                "seed": seed,
                "exam": exams,
                "mean_return": returns,
                "std": stds,
                "seconds": time.perf_counter() - t0,
            }
        )
    return {
        "settings": _settings_dict(CORRIDOR_SETTINGS),
        "cars": CORRIDOR_CARS,
        "units": CORRIDOR_UNITS,
        "seeds": seeds,
        "C1": all(s["exam"][-1][1] >= 95.0 for s in seeds),
    }


# ── the track (T1) ──────────────────────────────────────────────────────────────────────────


def _train_track(job: tuple[int, int]) -> str:
    seed, units = job
    track = Track.from_json(DEFAULT_TRACKS_DIR / f"{TRACK_NAME}.json")
    settings = ReinforceSettings()
    config = {
        "method": "reinforce",
        "seed": seed,
        "track": TRACK_NAME,
        "cars": TRACK_CARS,
        "reinforce": _settings_dict(settings),
        "budget": {"units": units},
    }
    store = RunStore.create(OUT, "reinforce", f"check-s{seed}", config)
    learner = ReinforceLearner(settings, TrackEnv(track, TRACK_CARS), make_rng(seed))
    run(learner, store, Budget(units=units), exams=True, mirror=False)
    return store.path.name


def train_track(units: int, workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name in pool.map(_train_track, [(s, units) for s in TRACK_SEEDS]):
            print("trained", name, flush=True)


def _newest_runs() -> dict[int, Path]:
    found: dict[int, Path] = {}
    for folder in sorted(OUT.glob("*-reinforce-check-s*")):
        seed = int(folder.name.rsplit("-s", 1)[1].split("-")[0])
        found[seed] = folder  # names start with the time: the newest wins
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


def analyse_track() -> dict[str, Any]:
    seeds = []
    for seed, folder in sorted(_newest_runs().items()):
        store = RunStore.open(folder)
        meta = store.read_meta()
        lines = store.read_metrics()
        units = sorted(int(p.stem.split("_")[1]) for p in (folder / "exams").glob("unit_*.json"))
        cards = [_loop_card(store, u) for u in units]
        chosen = max(cards, key=lambda c: (c["progress_median"], c["completion_rate"], -c["unit"]))
        returns = [m["mean_return"] for m in lines]
        first_lap = next((m["unit"] for m in lines if m["finished_share"] > 0), None)
        seeds.append(
            {
                "seed": seed,
                "run": folder.name,
                "status": meta["status"],
                "units": len(lines),
                "env_steps": lines[-1]["env_steps_total"] if lines else 0,
                "training_s": lines[-1]["wall_clock_s"] if lines else 0.0,
                "exam_s": meta.get("exam_wall_clock_s"),
                "untrained": cards[0],
                "chosen": chosen,
                "last": cards[-1],
                "mean_return_first_10": float(np.mean(returns[:10])),
                "mean_return_last_10": float(np.mean(returns[-10:])),
                "best_mean_return": max(returns),
                "first_unit_a_drive_finished": first_lap,
                "finished_share_last_10": float(
                    np.mean([m["finished_share"] for m in lines[-10:]])
                ),
                "std_last": lines[-1]["next_std"],
                "std_clipped_units": sum(bool(m["std_clipped"]) for m in lines),
            }
        )
    rise = [s["chosen"]["progress_median"] - s["untrained"]["progress_median"] for s in seeds]
    return {"seeds": seeds, "T1_rise": rise, "T1": bool(seeds) and all(r > 0.1 for r in rise)}


def _fmt(v: float | None, digits: int = 3) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--corridor", action="store_true", help="train the corridor seeds 0-4")
    parser.add_argument("--track", action="store_true", help="train the track seeds 0-2")
    parser.add_argument("--units", type=int, default=300, help="track updates per seed")
    parser.add_argument("--workers", type=int, default=3)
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
        print("corridor (mini-exam, optimal 99.53):")
        for s in results["corridor"]["seeds"]:
            marks = {u: v for u, v in s["exam"]}
            print(
                f"  seed {s['seed']}: unit 0 {marks[0]:.2f}, 25 {marks[25]:.2f}, "
                f"50 {marks[50]:.2f}, 100 {marks[100]:.2f}; sigma {s['std'][-1]:.3f}; "
                f"{s['seconds']:.1f} s"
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
            f"{_fmt(last['completion_rate'])}; held-out completion chosen "
            f"{_fmt(c['heldout_completion_rate'])}"
        )
    print("  T1 (progress rises by > 0.1 in every seed):", results["track"]["T1"])


if __name__ == "__main__":
    main()
