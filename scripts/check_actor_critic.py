"""Task 10.6's check: the critic as a baseline, on the corridor and on the track.

Written down in the task Brief (2026-12-10) before any run:

- **V1 (the variance):** on the corridor, for a fixed policy (the untrained [1, 4, 1] network of
  each seed 0-4) and a critic fitted on other rollouts, the critic baseline at least halves the
  summed variance of g_hat over every parameter, against no baseline (the same bootstrapped
  returns), and the two agree on average. The batch's mean return as a constant baseline is
  measured too, for comparison.
- **C1 (the corridor):** in every seed 0-4, 100 updates of 16 episodes bring the deterministic
  mini-exam to at least 95 (as REINFORCE did); the paired number of updates to first reach 95
  (measured every 5 updates) is compared with REINFORCE's.
- **T1 (the track):** on ``train_loop_01``, seeds 0-2, ``--units`` updates of 20 cars from random
  starts (REINFORCE's actor and eta 0.001, plus the [7, 16, 16, 1] critic), the mean network laps
  from all 10 exam starts in at least the seeds REINFORCE lapped (0 and 2), no later than
  REINFORCE did. Reported whatever it shows, seed 1 included.

How: ``--variance`` and ``--corridor`` run in this process (about 40 s); ``--track`` trains the
track seeds through ``experiment/runner.run`` (checkpoints and Driving Exams as for every
learner, exam time outside the training clock) into ``runs/.actor_critic_check/`` (git-ignored),
one process per seed, tag ``check-s<k>``. REINFORCE's numbers are read from
``runs/.reinforce_check/results.json`` (task 10.5's check, same seeds). Without options it only
analyses what is there; results go to ``runs/.actor_critic_check/results.json`` and are printed.
A check for the task Report, not a study (Study S9 is task 10.9).

Reproduce: ``uv run python scripts/check_actor_critic.py --variance --corridor --track``.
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
from neurodrive.learn.rl.actor_critic import (
    CORRIDOR_AC_SETTINGS,
    ActorCriticLearner,
    ActorCriticSettings,
    critic_values,
    value_targets,
)
from neurodrive.learn.rl.rollout import CorridorEnv, TrackEnv, collect
from neurodrive.learn.rl.toy_env import evaluate

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "runs" / ".actor_critic_check"
REINFORCE_RESULTS = REPO / "runs" / ".reinforce_check" / "results.json"
TRACK_NAME = "train_loop_01"
TRACK_CARS = 20
CORRIDOR_CARS = 16
CORRIDOR_UNITS = 100
SEEDS = range(5)
TRACK_SEEDS = (0, 1, 2)
FIT_ROLLOUTS = 40
MEASURE_ROLLOUTS = 400


class _Mean:
    """Drives a network's output: the policy's deterministic mode (the mean action)."""

    def __init__(self, network) -> None:
        self.network = network

    def act(self, observations: np.ndarray) -> np.ndarray:
        return forward(self.network, observations).output


def _settings_dict(settings: ActorCriticSettings) -> dict[str, Any]:
    d = asdict(settings)
    d["spec"] = list(settings.spec.layer_sizes)
    d["critic_spec"] = list(settings.critic_spec.layer_sizes)
    return d


def _reinforce() -> dict[str, Any]:
    if not REINFORCE_RESULTS.is_file():
        return {}
    return json.loads(REINFORCE_RESULTS.read_text(encoding="utf-8"))


def _first_unit_at(exams: list[list[float]], level: float) -> int | None:
    return next((int(u) for u, v in exams if v >= level), None)


# ── V1: the variance of g_hat with and without a baseline ────────────────────────────────────


def variance() -> dict[str, Any]:
    settings = CORRIDOR_AC_SETTINGS
    seeds = []
    for seed in SEEDS:
        learner = ActorCriticLearner(settings, CorridorEnv(CORRIDOR_CARS), make_rng(seed))
        policy = learner.policy  # held fixed; only the critic learns
        rng, starts = make_rng(1000 + seed), make_rng(2000 + seed)
        for _ in range(FIT_ROLLOUTS):
            ro = collect(policy, CorridorEnv(CORRIDOR_CARS), rng, starts)
            g = value_targets(
                ro, settings.gamma, critic_values(learner.critic, ro.final_observations)
            )
            learner.critic, _ = learner._critic_steps(ro.observations, g)
        critic = learner.critic
        est: dict[str, list[np.ndarray]] = {"none": [], "mean": [], "critic": []}
        ev = []
        for _ in range(MEASURE_ROLLOUTS):
            ro = collect(policy, CorridorEnv(4), rng, starts)
            v = critic_values(critic, ro.observations)
            g = value_targets(ro, settings.gamma, critic_values(critic, ro.final_observations))
            m = ro.n_episodes
            for name, base in (("none", 0.0), ("mean", g.mean()), ("critic", v)):
                w = (g - base) / m
                est[name].append(policy.log_prob_gradient(ro.observations, ro.actions, w).flatten())
            ev.append(1.0 - np.var(g - v) / np.var(g) if np.var(g) > 0 else np.nan)
        arr = {k: np.array(v) for k, v in est.items()}
        total = {k: float(a.var(0).sum()) for k, a in arr.items()}
        se = np.sqrt(
            arr["none"].var(0) / MEASURE_ROLLOUTS + arr["critic"].var(0) / MEASURE_ROLLOUTS
        )
        gap = np.abs(arr["none"].mean(0) - arr["critic"].mean(0)) / np.maximum(se, 1e-300)
        seeds.append(
            {
                "seed": seed,
                "exam_score": evaluate(_Mean(policy.network)).mean_return,
                "total_variance": total,
                "ratio_critic": total["critic"] / total["none"],
                "ratio_mean": total["mean"] / total["none"],
                "max_mean_gap_in_se": float(gap.max()),
                "median_explained_variance": float(np.nanmedian(ev)),
            }
        )
    return {
        "fit_rollouts": FIT_ROLLOUTS,
        "measure_rollouts": MEASURE_ROLLOUTS,
        "seeds": seeds,
        "V1": all(s["ratio_critic"] <= 0.5 and s["max_mean_gap_in_se"] < 4 for s in seeds),
    }


# ── C1: the corridor ─────────────────────────────────────────────────────────────────────────


def corridor() -> dict[str, Any]:
    rf = {s["seed"]: s for s in _reinforce().get("corridor", {}).get("seeds", [])}
    seeds = []
    for seed in SEEDS:
        learner = ActorCriticLearner(
            CORRIDOR_AC_SETTINGS, CorridorEnv(CORRIDOR_CARS), make_rng(seed)
        )
        exams = [(0, evaluate(_Mean(learner.policy.network)).mean_return)]
        lines = []
        t0 = time.perf_counter()
        for unit in range(1, CORRIDOR_UNITS + 1):
            m = learner.train_unit().metrics
            lines.append(
                {k: m[k] for k in ("mean_return", "explained_variance", "value_loss", "next_std")}
            )
            if unit % 5 == 0:
                exams.append((unit, evaluate(_Mean(learner.policy.network)).mean_return))
        other = rf.get(seed)
        seeds.append(
            {
                "seed": seed,
                "exam": exams,
                "lines": lines,
                "seconds": time.perf_counter() - t0,
                "first_95": _first_unit_at(exams, 95.0),
                "reinforce_first_95": _first_unit_at(other["exam"], 95.0) if other else None,
                "reinforce_last": other["exam"][-1][1] if other else None,
            }
        )
    return {
        "settings": _settings_dict(CORRIDOR_AC_SETTINGS),
        "cars": CORRIDOR_CARS,
        "units": CORRIDOR_UNITS,
        "seeds": seeds,
        "C1": all(s["exam"][-1][1] >= 95.0 for s in seeds),
    }


# ── T1: the track ────────────────────────────────────────────────────────────────────────────


def _train_track(job: tuple[int, int]) -> str:
    seed, units = job
    track = Track.from_json(DEFAULT_TRACKS_DIR / f"{TRACK_NAME}.json")
    settings = ActorCriticSettings()
    config = {
        "method": "actor_critic",
        "seed": seed,
        "track": TRACK_NAME,
        "cars": TRACK_CARS,
        "actor_critic": _settings_dict(settings),
        "budget": {"units": units},
    }
    store = RunStore.create(OUT, "actor_critic", f"check-s{seed}", config)
    learner = ActorCriticLearner(settings, TrackEnv(track, TRACK_CARS), make_rng(seed))
    run(learner, store, Budget(units=units), exams=True, mirror=False)
    return store.path.name


def train_track(units: int, workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name in pool.map(_train_track, [(s, units) for s in TRACK_SEEDS]):
            print("trained", name, flush=True)


def _newest_runs() -> dict[int, Path]:
    found: dict[int, Path] = {}
    for folder in sorted(OUT.glob("*-actor_critic-check-s*")):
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
    rf = {s["seed"]: s for s in _reinforce().get("track", {}).get("seeds", [])}
    seeds = []
    for seed, folder in sorted(_newest_runs().items()):
        store = RunStore.open(folder)
        meta = store.read_meta()
        lines = store.read_metrics()
        units = sorted(int(p.stem.split("_")[1]) for p in (folder / "exams").glob("unit_*.json"))
        cards = [_loop_card(store, u) for u in units]
        chosen = max(cards, key=lambda c: (c["progress_median"], c["completion_rate"], -c["unit"]))
        full = next((c["unit"] for c in cards if c["completion_rate"] == 1.0), None)
        returns = [m["mean_return"] for m in lines]
        ev = [m["explained_variance"] for m in lines if m["explained_variance"] is not None]
        other = rf.get(seed)
        seeds.append(
            {
                "seed": seed,
                "run": folder.name,
                "status": meta["status"],
                "units": len(lines),
                "env_steps": lines[-1]["env_steps_total"] if lines else 0,
                "training_s": lines[-1]["wall_clock_s"] if lines else 0.0,
                "untrained": cards[0],
                "chosen": chosen,
                "last": cards[-1],
                "first_unit_all_10_laps": full,
                "first_unit_a_drive_finished": next(
                    (m["unit"] for m in lines if m["finished_share"] > 0), None
                ),
                "mean_return_first_10": float(np.mean(returns[:10])),
                "mean_return_last_10": float(np.mean(returns[-10:])),
                "best_mean_return": max(returns),
                "explained_variance_median_by_quarter": [
                    float(np.median(q)) if len(q) else None for q in np.array_split(ev, 4)
                ],
                "value_loss_last_10": float(np.mean([m["value_loss"] for m in lines[-10:]])),
                "bootstrapped_rows": int(sum(m["bootstrapped"] for m in lines)),
                "std_last": lines[-1]["next_std"],
                "reinforce": None
                if other is None
                else {
                    "chosen": other["chosen"],
                    "last_completion": other["last"]["completion_rate"],
                    "first_unit_a_drive_finished": other["first_unit_a_drive_finished"],
                    "env_steps": other["env_steps"],
                },
            }
        )
    lapped_rf = {
        s["seed"]
        for s in seeds
        if s["reinforce"] and s["reinforce"]["chosen"]["completion_rate"] == 1.0
    }
    lapped_ac = {s["seed"] for s in seeds if s["first_unit_all_10_laps"] is not None}
    no_later = all(
        s["first_unit_all_10_laps"] is not None
        and s["first_unit_all_10_laps"] <= s["reinforce"]["chosen"]["unit"]
        for s in seeds
        if s["seed"] in lapped_rf
    )
    return {
        "seeds": seeds,
        "lapped_reinforce": sorted(lapped_rf),
        "lapped_actor_critic": sorted(lapped_ac),
        "T1": bool(seeds) and lapped_rf <= lapped_ac and no_later,
    }


def _fmt(v: float | None, digits: int = 3) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--variance", action="store_true", help="measure V1 on the corridor")
    parser.add_argument("--corridor", action="store_true", help="train the corridor seeds 0-4")
    parser.add_argument("--track", action="store_true", help="train the track seeds 0-2")
    parser.add_argument("--units", type=int, default=300, help="track updates per seed")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results_path = OUT / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.is_file() else {}
    if args.variance:
        results["variance"] = variance()
    if args.corridor:
        results["corridor"] = corridor()
    if args.track:
        train_track(args.units, args.workers)
    results["track"] = analyse_track()
    results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")

    if "variance" in results:
        print("variance of g_hat on the corridor (summed over parameters, share of no baseline):")
        for s in results["variance"]["seeds"]:
            print(
                f"  seed {s['seed']} (exam {s['exam_score']:.2f}): none "
                f"{s['total_variance']['none']:.4g}, mean baseline {s['ratio_mean']:.4f}, "
                f"critic {s['ratio_critic']:.4f}; largest mean gap "
                f"{s['max_mean_gap_in_se']:.2f} SE;"
                f" explained variance {s['median_explained_variance']:.2f}"
            )
        print("  V1 (critic <= half, means agree):", results["variance"]["V1"])
    if "corridor" in results:
        print("corridor (mini-exam, optimal 99.53; first unit >= 95, REINFORCE in brackets):")
        for s in results["corridor"]["seeds"]:
            marks = dict((int(u), v) for u, v in s["exam"])
            print(
                f"  seed {s['seed']}: unit 0 {marks[0]:.2f}, 25 {marks[25]:.2f}, "
                f"50 {marks[50]:.2f}, 100 {marks[100]:.2f} [{_fmt(s['reinforce_last'], 2)}]; "
                f"first >= 95 at {s['first_95']} [{s['reinforce_first_95']}]; "
                f"value loss {s['lines'][-1]['value_loss']:.3f}; {s['seconds']:.1f} s"
            )
        print("  C1 (>= 95 in every seed):", results["corridor"]["C1"])
    print(f"track {TRACK_NAME} (training-loop exam: median progress / completion / crashes):")
    for s in results["track"]["seeds"]:
        u, c, last, rf = s["untrained"], s["chosen"], s["last"], s["reinforce"]
        print(
            f"  seed {s['seed']} ({s['units']} units, {s['env_steps']:,} env steps, "
            f"{s['training_s'] / 60:.1f} min): unit 0 {_fmt(u['progress_median'])}; chosen unit "
            f"{c['unit']} {_fmt(c['progress_median'])} / {_fmt(c['completion_rate'])} / "
            f"{_fmt(c['crash_rate'])}; last {_fmt(last['progress_median'])} / "
            f"{_fmt(last['completion_rate'])}; 10/10 laps from unit {s['first_unit_all_10_laps']}"
        )
        if rf:
            print(
                f"    REINFORCE: chosen unit {rf['chosen']['unit']} "
                f"{_fmt(rf['chosen']['progress_median'])} / "
                f"{_fmt(rf['chosen']['completion_rate'])}; first finished drive in training "
                f"{rf['first_unit_a_drive_finished']} (actor-critic "
                f"{s['first_unit_a_drive_finished']})"
            )
        print(
            "    explained variance by quarter:",
            ", ".join(_fmt(v, 2) for v in s["explained_variance_median_by_quarter"]),
        )
    print("  T1 (laps where REINFORCE lapped, no later):", results["track"]["T1"])


if __name__ == "__main__":
    main()
