"""Limitation L7.6: how long does one stored GA generation take to score, and is it unchanged?

Run from the repository root (pin the process to one core for steady numbers, see below):

    uv run python scripts/time_road_generation.py --run runs/<GA run id> --unit 15

What it does, step by step:

1. Read the run's ``config.yaml`` and the networks of generation ``--unit`` from
   ``extra/generations/unit_<g>.npz`` (task 7.6 saves every generation's genomes).
2. Score that generation once on the run's own roads with today's code (this also builds the
   wall grids, so it is not timed) and compare every number with the outcomes stored beside the
   genomes: the fitness of every start, the endings, the progress and the finishing times. Any
   difference stops the script with exit code 1.
3. Score it again ``--repeats`` times (default 5) and print every time, the median and the best.

A generation lasts as long as its longest drive, so a late generation of a ten-road run (S13's
GA, 50 networks x 10 starts, about 1.5 million car-steps) is the realistic heavy case. Timings
vary by up to 2x between the performance and efficiency cores of a laptop processor; on
Windows, ``cmd /c start /B /WAIT /AFFINITY 4 uv run python scripts\\time_road_generation.py ...``
keeps the process on one core. To compare with older code, run the same command in a checkout
of that code (``git worktree add``), one after the other, never side by side.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from neurodrive.env.track import load_tracks
from neurodrive.experiment.config import load_config, to_ga_settings
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.learn.evolution.ga import evaluate_genomes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="a GA run folder with saved generations")
    parser.add_argument("--unit", type=int, required=True, help="the generation to score")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tracks-dir", default=str(DEFAULT_TRACKS_DIR))
    args = parser.parse_args(argv)

    run = Path(args.run)
    config = load_config(run / "config.yaml")
    settings = to_ga_settings(config)
    roads = load_tracks(config.fitness.roads, args.tracks_dir)
    stored = np.load(run / "extra" / "generations" / f"unit_{args.unit}.npz")

    result = evaluate_genomes(stored["genomes"], roads, settings).evaluation
    same = all(
        np.array_equal(got, want, equal_nan=True)
        for got, want in (
            (result.per_start, stored["start_fitness"]),
            (result.status, stored["status"]),
            (result.progress_frac, stored["progress"]),
            (result.finish_time, stored["finish_time"]),
        )
    )
    print(
        f"{run.name}, generation {args.unit}: {len(roads)} road(s), "
        f"{result.env_steps:,} car-steps; same numbers as stored: {same}"
    )
    if not same:
        return 1
    times = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        evaluate_genomes(stored["genomes"], roads, settings)
        times.append(time.perf_counter() - start)
    print("times (s):", ", ".join(f"{t:.2f}" for t in times))
    print(f"median {statistics.median(times):.2f} s, best {min(times):.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
