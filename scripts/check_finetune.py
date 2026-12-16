"""Task 11.2's verification: does a cloned network get better when the GA or PPO trains it on?

Written down in the task Brief (2026-12-15) before any of these runs, but after a PPO pilot on
seeds 10-12, which these seeds avoid. F is the GA's fitness of one network on the exam's 10
starts of ``train_loop_01`` (progress up to 1, plus up to 1 for time left over):

- **P1 (GA):** each fine-tuned run ends with a higher F than Study S7's GA run of the same seed
  number reached after **40** million car-steps (1.190, 1.254 and 1.273 for seeds 13, 14, 15).
  Seed 13's network starts above its bar, so only 14 and 15 test this.
- **P2 (PPO):** at update 100 each network still finishes all 10 training starts and has gained
  at least 0.05 in F.

Reported without a prediction: held-out progress before and after (three seeds cannot settle it;
that is Study S10, task 11.4), and how far each network moved from its first teacher: its mean
squared error on the expert's demonstrations, the frames it was cloned from.

How: the pretrained networks are Study S7's imitation runs of seeds 13, 14 and 15 at their
training-track rule's checkpoint. ``--train`` trains ``configs/ga_finetune.yaml`` for 10 million
car-steps and ``configs/ppo_finetune.yaml`` for 100 updates from each, with seed 200 + k (tag
``check112-t<k>-s<200 + k>``), one process per run and one BLAS thread each. Without options it
only analyses and writes ``runs/.finetune_check/results.json``.

Reproduce: ``uv run python scripts/check_finetune.py --train`` (needs S7's runs).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # before NumPy loads: one thread per process

import argparse  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.nn.forward import predict  # noqa: E402
from neurodrive.core.nn.network import Network  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.env.world import Status  # noqa: E402
from neurodrive.experiment.compare import run_series, select_checkpoint  # noqa: E402
from neurodrive.experiment.config import (  # noqa: E402
    load_config,
    parse_config,
    resolved,
    to_ga_settings,
)
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR  # noqa: E402
from neurodrive.experiment.runner import train_ga_run, train_rl_run  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.experiment.teachers import find_run  # noqa: E402
from neurodrive.learn.evolution.random_search import evaluate  # noqa: E402
from neurodrive.learn.hybrid.pretrain_finetune import hybrid_experience  # noqa: E402
from neurodrive.learn.supervised.demos import DEFAULT_DATASETS_DIR, DemoDataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
RESULTS = RUNS_DIR / ".finetune_check" / "results.json"
SEEDS = (13, 14, 15)
TUNE_SEED = 200  # added to the pretrained run's seed, so the stages share no random numbers
BUDGETS = {
    "ga": {"units": None, "env_steps": 10_000_000},
    "ppo": {"units": 100, "env_steps": None},
}
P2_GAIN = 0.05


def tag(seed: int) -> str:
    return f"check112-t{seed}-s{TUNE_SEED + seed}"


def train_one(job: tuple[str, int]) -> str:
    method, seed = job
    data = resolved(load_config(ROOT / "configs" / f"{method}_finetune.yaml"))
    data["pretrained"] = {"run": f"imitation-s7-imitation-s{seed}"}
    data["budget"] = BUDGETS[method]
    config = parse_config(data, seed=TUNE_SEED + seed, tag=tag(seed))
    found = (train_ga_run if method == "ga" else train_rl_run)(config, RUNS_DIR)
    return f"{method} {seed}: {found.store.path.name} {found.status}"


def fitness(network: Network, track: Track) -> tuple[float, int]:
    """F of one network and how many of the 10 starts it finishes (the GA's own scoring)."""
    settings = to_ga_settings(load_config(ROOT / "configs" / "ga.yaml")).evaluation()
    scored = evaluate([network], track, replace(settings, candidates=1))
    return float(scored.fitness[0]), int((scored.status == Status.FINISHED).sum())


def row(store: RunStore, unit: int, track: Track, demos: DemoDataset) -> dict[str, Any]:
    """One checkpoint: F, finished starts, exam numbers, and its error on the expert's frames."""
    network, card = store.load_checkpoint(unit), store.load_exam(unit)
    f, finished = fitness(network, track)
    return {
        "unit": unit,
        "F": f,
        "finished": finished,
        "lap_s": card.training["median_best_lap_s"],
        "P": card.heldout["progress_frac_median"],
        "C": card.heldout["completion_rate"],
        "expert_mse": float(np.mean((predict(network, demos.observation) - demos.label) ** 2)),
    }


def best_fitness(method_tag: str, env_steps: float) -> float:
    """The best F of an S7 GA run within its first ``env_steps`` car-steps."""
    lines = RunStore.open(find_run(RUNS_DIR, method_tag)).read_metrics()
    return max(m["best_fitness"] for m in lines if m["env_steps_total"] <= env_steps)


def analyse() -> dict[str, Any]:
    track = Track.from_json(DEFAULT_TRACKS_DIR / "train_loop_01.json")
    rows = []
    for seed in SEEDS:
        for method in BUDGETS:
            store = RunStore.open(find_run(RUNS_DIR, f"{method}-{tag(seed)}"))
            source = store.read_meta()["pretrained"]
            first = RunStore.open(RUNS_DIR / source["run"])
            demos = DemoDataset.load(DEFAULT_DATASETS_DIR / first.read_config()["data"]["dataset"])
            metrics, series = store.read_metrics(), run_series(store)
            units = [c.unit for c in series.checkpoints]
            start = store.load_checkpoint(0).flatten()
            rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "run": store.path.name,
                    "pretrained": source,
                    "env_steps": metrics[-1]["env_steps_total"],
                    "experience": hybrid_experience(source["cost"], metrics[-1]["env_steps_total"]),
                    "train_s": metrics[-1]["wall_clock_s"],
                    "start": row(store, 0, track, demos),
                    "last": row(store, units[-1], track, demos),
                    "rule": row(store, select_checkpoint(series, "training").unit, track, demos),
                    "by_unit": [row(store, u, track, demos) for u in units],
                    "moved": float(
                        np.linalg.norm(store.load_checkpoint(units[-1]).flatten() - start)
                    ),
                    "size": float(np.linalg.norm(start)),
                    "s7_ga_40M": best_fitness(f"ga-s7-ga-s{seed}", np.inf),
                    "s7_ga_10M": best_fitness(f"ga-s7-ga-s{seed}", 10_000_000),
                }
            )
    ga = [r for r in rows if r["method"] == "ga"]
    ppo = [r for r in rows if r["method"] == "ppo"]
    return {
        "P1": all(r["last"]["F"] > r["s7_ga_40M"] for r in ga),
        "P2": all(
            r["last"]["finished"] == 10 and r["last"]["F"] - r["start"]["F"] >= P2_GAIN for r in ppo
        ),
        "runs": rows,
    }


def show(results: dict[str, Any]) -> None:
    for r in results["runs"]:
        print(
            f"{r['method']} from imitation seed {r['seed']}: {r['env_steps']:,} car-steps, "
            f"experience {r['experience']:,}, {r['train_s']:.0f} s; moved {r['moved']:.2f} "
            f"(the network's size is {r['size']:.2f}); S7's GA: {r['s7_ga_10M']:.3f} at 10 M, "
            f"{r['s7_ga_40M']:.3f} at 40 M"
        )
        for who in ("start", "rule", "last"):
            d = r[who]
            lap = "-" if d["lap_s"] is None else f"{d['lap_s']:.1f} s"
            print(
                f"  {who:5s} unit {d['unit']:3d}  F {d['F']:.3f}  {d['finished']:2d}/10  "
                f"lap {lap:>6s}  P {d['P']:.3f}  C {d['C']:.3f}  expert mse {d['expert_mse']:.4f}"
            )
        print("  F by unit:", " ".join(f"{u['unit']}:{u['F']:.2f}" for u in r["by_unit"]))
    print(f"P1 (GA: every last F above S7's GA at 40 M): {results['P1']}")
    print(f"P2 (PPO: 10/10 and +{P2_GAIN} at update 100): {results['P2']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="train the six runs first")
    if parser.parse_args().train:
        jobs = [(method, seed) for method in BUDGETS for seed in SEEDS]
        with ProcessPoolExecutor(len(jobs)) as pool:
            for line in pool.map(train_one, jobs):
                print(line, flush=True)
    results = analyse()
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    show(results)


if __name__ == "__main__":
    main()
