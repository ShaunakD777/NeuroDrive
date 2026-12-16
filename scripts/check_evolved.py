"""Task 11.3's verification: does PPO get further, or fail less, from a network the GA evolved?

Two arms, one pair per seed k = 13 ... 19 (Study S7's GA runs; the Brief's pilot used 10-12):

- **evolved**: ``configs/ppo_evolved.yaml`` from S7's GA run of seed k, handed over early: at the
  training-track rule's checkpoint, the first network that finishes all 10 training starts. Seed
  19's GA never finished a lap; it stays in, because leaving it out would flatter evolution.
- **scratch**: ``configs/ppo.yaml`` from random weights. Same seed (300 + k) and budget (4 million
  car-steps), so only the start differs.

A run **learns to finish** at the first update where at least 90 % of its practice cars (which
drive with noise) finish; E_fin is its car-steps by then, as in Study S9. F is the GA's fitness of
the network without noise on the 10 training starts. Predictions, written in the task Brief
(2026-12-16) before any of these runs:

- **P1 (reliability):** all 7 evolved runs learn to finish.
- **P2 (the noise gap):** at the end the network without noise finishes all 10 starts in at most
  3 of the 7 evolved runs.

Reported without a prediction: what both stages cost together, and held-out progress.

Reproduce: ``uv run python scripts/check_evolved.py --train`` (needs S7's GA runs; 8 processes,
one BLAS thread each; tags ``check113-evolved-s<300 + k>`` and ``check113-scratch-s<300 + k>``).
Without options it only analyses and writes ``runs/.evolved_check/results.json``.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # before NumPy loads: one thread per process

import argparse  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from neurodrive.core.nn.network import Network  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.env.world import Status  # noqa: E402
from neurodrive.experiment.config import (  # noqa: E402
    load_config,
    parse_config,
    resolved,
    to_ga_settings,
)
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR  # noqa: E402
from neurodrive.experiment.runner import train_rl_run  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.experiment.teachers import find_run  # noqa: E402
from neurodrive.learn.evolution.random_search import evaluate  # noqa: E402
from neurodrive.learn.hybrid.pretrain_finetune import hybrid_experience  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
RESULTS = RUNS_DIR / ".evolved_check" / "results.json"
SEEDS = (13, 14, 15, 16, 17, 18, 19)
REFINE_SEED = 300  # added to the GA run's seed, so the stages share no random numbers
CONFIGS = {"evolved": "ppo_evolved.yaml", "scratch": "ppo.yaml"}
ENV_STEPS = 4_000_000
FINISH_SHARE = 0.9
P2_MOST = 3
WORKERS = 8


def tag(arm: str, seed: int) -> str:
    return f"check113-{arm}-s{REFINE_SEED + seed}"


def train_one(job: tuple[str, int]) -> str:
    arm, seed = job
    data = resolved(load_config(ROOT / "configs" / CONFIGS[arm]))
    if arm == "evolved":
        data["pretrained"] = {"run": f"ga-s7-ga-s{seed}"}
    data["budget"] = {"units": None, "env_steps": ENV_STEPS}
    found = train_rl_run(parse_config(data, seed=REFINE_SEED + seed, tag=tag(arm, seed)), RUNS_DIR)
    return f"{arm} {seed}: {found.store.path.name} {found.status}"


def fitness(network: Network, track: Track) -> tuple[float, int]:
    """F of one network and how many of the 10 starts it finishes (the GA's own scoring)."""
    settings = to_ga_settings(load_config(ROOT / "configs" / "ga.yaml")).evaluation()
    scored = evaluate([network], track, replace(settings, candidates=1))
    return float(scored.fitness[0]), int((scored.status == Status.FINISHED).sum())


def row(store: RunStore, unit: int, track: Track) -> dict[str, Any]:
    """One checkpoint without noise: F, finished training starts, lap time, held-out progress."""
    card = store.load_exam(unit)
    f, finished = fitness(store.load_checkpoint(unit), track)
    return {
        "unit": unit,
        "F": f,
        "finished": finished,
        "lap_s": card.training["median_best_lap_s"],
        "P": card.heldout["progress_frac_median"],
    }


def first_finish(metrics: list[dict[str, Any]]) -> dict[str, int] | None:
    """The first update where at least 90 % of the practice cars finish, and E_fin."""
    for m in metrics:
        if m["finished_share"] >= FINISH_SHARE:
            return {"unit": m["unit"], "env_steps": m["env_steps_total"]}
    return None


def analyse() -> dict[str, Any]:
    track = Track.from_json(DEFAULT_TRACKS_DIR / "train_loop_01.json")
    rows = []
    for seed in SEEDS:
        ga = RunStore.open(find_run(RUNS_DIR, f"ga-s7-ga-s{seed}")).read_metrics()
        for arm in CONFIGS:
            store = RunStore.open(find_run(RUNS_DIR, f"ppo-{tag(arm, seed)}"))
            source = store.read_meta().get("pretrained")
            metrics = store.read_metrics()
            by_unit = [row(store, u, track) for u in store.checkpoint_units()]
            fin = first_finish(metrics)
            cost = source["cost"] if source else {"env_steps": 0, "demo_frames": 0}
            last10 = [m["finished_share"] for m in metrics[-10:]]
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "run": store.path.name,
                    "pretrained": source,
                    "updates": metrics[-1]["unit"],
                    "env_steps": metrics[-1]["env_steps_total"],
                    "experience": hybrid_experience(cost, metrics[-1]["env_steps_total"]),
                    "train_s": metrics[-1]["wall_clock_s"],
                    "first_finish": fin,
                    "experience_at_finish": (
                        None if fin is None else hybrid_experience(cost, fin["env_steps"])
                    ),
                    "noisy_finished_last10": sum(last10) / len(last10),
                    "start": by_unit[0],
                    "best": max(by_unit, key=lambda r: (r["finished"], r["F"])),
                    "last": by_unit[-1],
                    "by_unit": by_unit,
                    "s7_ga_40M": max(m["best_fitness"] for m in ga),
                }
            )
    evolved = [r for r in rows if r["arm"] == "evolved"]
    return {
        "P1": all(r["first_finish"] is not None for r in evolved),
        "P2": sum(r["last"]["finished"] == 10 for r in evolved) <= P2_MOST,
        "runs": rows,
    }


def show(results: dict[str, Any]) -> None:
    for r in results["runs"]:
        fin = r["first_finish"]
        learned = (
            "never learns to finish"
            if fin is None
            else f"learns to finish at update {fin['unit']}, {fin['env_steps']:,} car-steps "
            f"({r['experience_at_finish']:,} with evolution)"
        )
        print(
            f"{r['arm']} {r['seed']}: {learned}; {r['updates']} updates, {r['env_steps']:,} "
            f"car-steps ({r['experience']:,} in all), {r['train_s']:.0f} s; practice cars "
            f"finishing in the last 10: {r['noisy_finished_last10']:.0%}; S7's GA at 40 M: "
            f"{r['s7_ga_40M']:.3f}"
        )
        for who in ("start", "best", "last"):
            d = r[who]
            lap = "-" if d["lap_s"] is None else f"{d['lap_s']:.1f} s"
            print(
                f"  {who:5s} unit {d['unit']:4d}  F {d['F']:.3f}  {d['finished']:2d}/10  "
                f"lap {lap:>6s}  P {d['P']:.3f}"
            )
    for arm in CONFIGS:
        mine = [r for r in results["runs"] if r["arm"] == arm]
        print(
            f"{arm}: learns to finish {sum(r['first_finish'] is not None for r in mine)}/7, "
            f"finishes all 10 without noise at the end "
            f"{sum(r['last']['finished'] == 10 for r in mine)}/7, at some checkpoint "
            f"{sum(r['best']['finished'] == 10 for r in mine)}/7"
        )
    print(f"P1 (all 7 evolved starts learn to finish): {results['P1']}")
    print(f"P2 (at most {P2_MOST} of 7 finish all 10 without noise at the end): {results['P2']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="train the 14 runs first")
    if parser.parse_args().train:
        jobs = [(arm, seed) for seed in SEEDS for arm in CONFIGS]
        with ProcessPoolExecutor(WORKERS) as pool:
            for done in as_completed([pool.submit(train_one, job) for job in jobs]):
                print(done.result(), flush=True)
    results = analyse()
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    show(results)


if __name__ == "__main__":
    main()
