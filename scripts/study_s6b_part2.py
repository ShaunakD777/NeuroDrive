"""Study S6b part 2: does hugging the inside matter for the score? (limitation L7.2)

Run from the repository root:

    uv run python scripts/study_s6b_part2.py --train --only-train --workers 10   # 10 runs, ~20 min
    uv run python scripts/study_s6b_part2.py --validate --drive --workers 11     # the drives
    uv run --with matplotlib python scripts/study_s6b_part2.py --figures         # analyse and draw

Design and predictions: docs/studies/S6b.md, "Part 2" (written before any of these runs).

The GA on one road (``train_loop_01``, the exam's 10 starts), 40 M environment steps, seeds 20-29,
scored in two ways:

* ``time_bonus``: today's score f = p + c (1 - t / T). Study S8a's GA, reused (part 1's
  ``one_fixed`` arm).
* ``true_speed``: f = p + c max(0, 1 - t' / T) with t' = t * 2L / l, l the metres really driven,
  counted as at most 2L (ADR-124). The same config with only ``fitness.formula`` changed.

Until some drive finishes, the two scores are equal, so each new run must equal its twin through
every generation before the first finish (a check).

Measures, per run. On the training loop, the champion of the last generation from the 10 training
starts, medians over its finished drives: the distance share delta = l / 2L and the true speed
u = l / t. On unseen roads, exactly as part 1: the validation pick among the champions of every
second generation, and its Q on the 40 test roads.

Drives are cached with part 1's in ``runs/.s6b_drives/``. Numbers go to
docs/studies/S6b_part2_results.json (the same bytes on every analysis of the same runs and
drives); with --figures the picture goes to docs/studies/figures/S6b_part2.png.
"""

import os

# One thread per process, as part 1 (set before NumPy is imported).
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.env.policies import network_policy  # noqa: E402
from neurodrive.env.track import load_tracks  # noqa: E402
from neurodrive.env.world import Status, time_limit_for  # noqa: E402
from neurodrive.experiment.config import parse_config, to_ga_settings  # noqa: E402
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, exam_track  # noqa: E402
from neurodrive.experiment.racing_line import drive_offsets  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.learn.evolution.ga import evaluate_genomes  # noqa: E402
from neurodrive.learn.evolution.random_search import start_fitness  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S6b_part2_results.json"
FIGURE_FILE = ROOT / "docs" / "studies" / "figures" / "S6b_part2.png"

SEEDS = tuple(range(20, 30))
ARMS = ("time_bonus", "true_speed")
NEW = "one_speed"  # the new arm's name in the run tags (part 1: one_fresh, ten_fixed, ...)
ALLOWED = {"tag", "fitness.formula"}
SHARED = ("genomes", "start_fitness", "status", "progress", "finish_time")  # in every saved file


def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded once and registered under its name, so that
    worker processes find its functions."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def part1() -> ModuleType:
    return script("study_s6b")


# ── configs and training ────────────────────────────────────────────────────────────────────


def tag_of(seed: int) -> str:
    return part1().tag_of(NEW, seed)


def arm_config(twin: dict[str, Any], seed: int) -> dict[str, Any]:
    """S8a's stored GA config with only the tag and the score changed."""
    if twin.get("seed") != seed:
        raise ValueError(f"the twin has seed {twin.get('seed')}, not {seed}")
    data = copy.deepcopy(twin)
    data["tag"] = tag_of(seed)
    data["fitness"]["formula"] = "true_speed"
    check_config(twin, data)
    return data


def check_config(twin: dict[str, Any], mine: dict[str, Any]) -> None:
    extra = part1().s13().changed_keys(twin, mine) - ALLOWED
    if extra:
        raise ValueError(f"the config changes more than the score: {sorted(extra)}")


def train(runs_dir: Path, workers: int) -> None:
    """Make the missing runs and finish killed ones."""
    found, twins = part1().study_runs(runs_dir), part1().twins(runs_dir)["s8a"]
    sweep = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-s6b-{NEW}"
    jobs = []
    for seed in SEEDS:
        if not any(status == "completed" for status, _ in found.get(tag_of(seed), [])):
            config = arm_config(RunStore.open(twins[seed]).read_config(), seed)
            jobs.append((NEW, seed, sweep, str(runs_dir), config))
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs to make with {workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(part1()._train_job, job): job[1] for job in jobs}
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED seed {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} runs failed; run --train again to finish them")


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{"time_bonus": S8a's GA runs, "true_speed": the new ones}, by seed."""
    runs, mine = part1().study_runs(runs_dir), {}
    for seed in SEEDS:
        done = [p for status, p in runs.get(tag_of(seed), []) if status == "completed"]
        if len(done) != 1:
            raise SystemExit(f"{tag_of(seed)}: {len(done)} completed runs; run --train")
        mine[seed] = done[0]
    return {"time_bonus": part1().twins(runs_dir)["s8a"], "true_speed": mine}


# ── validation and test drives (part 1's jobs and cache) ────────────────────────────────────


def validate(runs_dir: Path, workers: int) -> None:
    """Every scheduled champion of the 20 runs on the 8 validation roads, skipping what is done."""
    p1, jobs = part1(), []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            for unit in p1.schedule(p1.last_unit(RunStore.open(path))):
                if p1.load_v(runs_dir, path.name, unit) is None:
                    jobs.append((str(runs_dir), str(path), unit))
    p1.s11b()._run(jobs, p1._validate_job, workers, "champions on 8 validation roads")


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """Every run's validation pick on the 40 test roads."""
    p1, jobs = part1(), []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            unit = p1.validation_pick(p1.v_of_run(runs_dir, path))
            if again or p1.load_q(runs_dir, path.name, unit) is None:
                jobs.append((str(runs_dir), str(path), unit))
    p1.s11b()._run(jobs, p1._drive_job, workers, "picks to drive on the 40 test roads")


# ── the training loop: how far and how fast ─────────────────────────────────────────────────


def distance_and_speed(
    distance: np.ndarray, finish_time: np.ndarray, two_laps: float
) -> dict[str, Any]:
    """Medians over the finished drives (finish time not NaN) of the distance share l / 2L, the
    true speed l / t and the lap time t / 2. Example: 1,433 m in 68.89 s with 2L = 1,462 m gives
    0.980, 20.8 m/s and 34.4 s. Without a finished drive every value is None."""
    done = ~np.isnan(finish_time)
    out: dict[str, Any] = {"finished_drives": int(done.sum())}
    if not done.any():
        return {**out, "distance_share": None, "true_speed": None, "lap_s": None}
    far, t = distance[done], finish_time[done]
    out["distance_share"] = float(np.median(far / two_laps))
    out["true_speed"] = float(np.median(far / t))
    out["lap_s"] = float(np.median(t / 2.0))
    return out


def ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks, ties sharing one (for a rank correlation)."""
    return np.asarray(part1().s11b()._ranks(list(values)), dtype=np.float64)


def _loop_job(folder: str) -> dict[str, Any]:
    """The last generation of one run on the training loop: scored again by its own score (every
    outcome must equal the stored one), its champion's distance, speed and side of the road, and
    what the *other* score would have made of the same drives."""
    store = RunStore.open(folder)
    config = parse_config(store.read_config())
    settings = to_ga_settings(config)
    track = load_tracks(config.fitness.roads, DEFAULT_TRACKS_DIR)[0]
    unit = int(store.read_metrics()[-1]["unit"])
    saved = store.load_unit_arrays("generations", unit)
    champion = int({r["unit"]: r for r in store.read_extra_lines("population")}[unit]["champion"])
    two_laps = settings.target_laps * track.length
    ev = evaluate_genomes(saved["genomes"], track, settings).evaluation
    same = all(
        np.array_equal(got, saved[key], equal_nan=True)
        for got, key in (
            (ev.per_start, "start_fitness"),
            (ev.status, "status"),
            (ev.progress_frac, "progress"),
            (ev.finish_time, "finish_time"),
        )
    )
    # the same drives under both scores
    limit = time_limit_for(track.length, settings.target_laps)
    done = ev.status == Status.FINISHED
    both = {
        name: start_fitness(
            ev.progress_frac, done, ev.finish_time, limit, name, ev.distance, two_laps
        ).mean(axis=1)
        for name in ARMS
    }
    top = {name: int(np.argmax(f)) for name, f in both.items()}
    rho = float(np.corrcoef(ranks(both["time_bonus"]), ranks(both["true_speed"]))[0, 1])
    # the champion once more as an exam, for its side of the road
    network = part1().champion_network(store, unit)
    part, rec = exam_track(track, lambda world: network_policy(network))
    offsets, steps_far = [], []
    for car, episode in enumerate(part.episodes):
        if episode["completed"]:
            n = int(rec.alive[:, car].sum()) + 1
            x, y = rec.x[:n, car], rec.y[:n, car]
            offsets.append(drive_offsets(track, x, y, rec.progress[:n, car], rec.start_s0[car])[1])
            steps_far.append(float(np.hypot(np.diff(x), np.diff(y)).sum()))
    finished = ~np.isnan(ev.finish_time[champion])
    agree = len(steps_far) == int(finished.sum()) and bool(
        np.allclose(steps_far, ev.distance[champion][finished], rtol=1e-9, atol=1e-6)
    )
    return {
        "run_id": store.path.name,
        "unit": unit,
        "same_as_stored": bool(same),
        "distance_equals_recorded_steps": agree,
        **distance_and_speed(ev.distance[champion], ev.finish_time[champion], two_laps),
        "median_offset_m": float(np.median(np.concatenate(offsets))) if offsets else None,
        "champion_scores": {name: float(f[champion]) for name, f in both.items()},
        "other_score": {
            "same_champion": top["time_bonus"] == top["true_speed"],
            "rank_correlation": rho,
        },
    }


# ── checks ──────────────────────────────────────────────────────────────────────────────────


def first_finish(metrics: list[dict[str, Any]]) -> int | None:
    """The first generation in which any drive finished, or None."""
    return next((int(m["unit"]) for m in metrics if m["finished_share"] > 0), None)


def twin_check(twin: Path, mine: Path) -> dict[str, Any]:
    """Until some drive finishes the two scores are equal, so both runs must be identical: every
    metrics (but the clock), population and lineage line and saved array of the generations before
    the first finish; and the first generation with a finish has the same networks, driving the
    same drives. Then every score of ``mine`` must follow from its saved distances."""
    a, b = RunStore.open(twin), RunStore.open(mine)
    ma, mb = a.read_metrics(), b.read_metrics()
    g0 = first_finish(ma)
    if g0 is None or first_finish(mb) != g0:
        return {"first_finish": [g0, first_finish(mb)], "same": False}
    clock = part1()._no_clock
    same = [clock(x) for x in ma[: g0 - 1]] == [clock(x) for x in mb[: g0 - 1]]
    for name in ("population", "lineage"):
        same &= a.read_extra_lines(name)[: g0 - 1] == b.read_extra_lines(name)[: g0 - 1]
    for unit in range(1, g0 + 1):
        x, y = a.load_unit_arrays("generations", unit), b.load_unit_arrays("generations", unit)
        keys = [k for k in SHARED if unit < g0 or k != "start_fitness"]
        same &= all(np.array_equal(x[k], y[k], equal_nan=True) for k in keys)
    config = parse_config(b.read_config())
    track = load_tracks(config.fitness.roads, DEFAULT_TRACKS_DIR)[0]
    laps = config.fitness.target_laps
    limit = time_limit_for(track.length, laps)
    scored = True
    for m in mb:
        s = b.load_unit_arrays("generations", int(m["unit"]))
        f = start_fitness(
            s["progress"],
            s["status"] == Status.FINISHED,
            s["finish_time"],
            limit,
            "true_speed",
            s["distance"],
            laps * track.length,
        )
        scored &= np.array_equal(f, s["start_fitness"])
    return {"first_finish": [g0, g0], "same": bool(same), "scores_follow": bool(scored)}


def parting(twin: Path, mine: Path) -> dict[str, Any]:
    """POST HOC (added after seeing that most Q differences are exactly 0): the first generation
    in which the two runs hold different networks (None: never), and the first in which their
    champions differ. A finish on ``l >= 2L`` scores the same under both, so a run may part late
    or never."""
    a, b = RunStore.open(twin), RunStore.open(mine)
    last = min(part1().last_unit(a), part1().last_unit(b))
    champion = [
        {r["unit"]: int(r["champion"]) for r in s.read_extra_lines("population")} for s in (a, b)
    ]
    genomes = champions = None
    for unit in range(1, last + 1):
        x = a.load_unit_arrays("generations", unit)["genomes"]
        y = b.load_unit_arrays("generations", unit)["genomes"]
        if genomes is None and not np.array_equal(x, y):
            genomes = unit
        if champions is None and not np.array_equal(x[champion[0][unit]], y[champion[1][unit]]):
            champions = unit
        if genomes is not None and champions is not None:
            break
    return {"networks": genomes, "champions": champions}


def _pair_job(pair: tuple[str, str]) -> dict[str, Any]:
    twin, mine = Path(pair[0]), Path(pair[1])
    return {"check": twin_check(twin, mine), "parting": parting(twin, mine)}


# ── analysis ────────────────────────────────────────────────────────────────────────────────


def predictions(records: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """E6 and E7 (docs/studies/S6b.md, Part 2), new score minus today's, paired by seed."""

    def diff(key: str) -> dict[str, Any]:
        value = {arm: {s: r[key] for s, r in records[arm].items()} for arm in ARMS}
        return part1().s6().paired_by_seed(value["true_speed"], value["time_bonus"], direction=1)

    speed, q, share = diff("true_speed"), diff("Q"), diff("distance_share")
    clear = part1().clear
    both = bool(speed["testable"] and q["testable"])
    return {
        "E6": {
            "true speed": speed,
            "Q": q,
            "holds": both and not clear(speed) and not clear(q),
        },
        "E7": {"distance share": share, "holds": bool(share["supported"])},
    }


def exploratory(records: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """Decides nothing: other paired differences, and all 20 champions by side of the road."""
    out: dict[str, Any] = {}
    for key in ("lap_s", "median_offset_m", "V_pick", "V_last", "late_loss"):
        value = {arm: {s: r[key] for s, r in records[arm].items()} for arm in ARMS}
        out[key] = part1().s6().paired_by_seed(value["true_speed"], value["time_bonus"])
    rows = [r for by in records.values() for r in by.values() if r["median_offset_m"] is not None]
    sides = {
        "inside": [r for r in rows if r["median_offset_m"] > 1.0],
        "middle": [r for r in rows if abs(r["median_offset_m"]) <= 1.0],
        "outside": [r for r in rows if r["median_offset_m"] < -1.0],
    }
    band = part1().s6().band
    out["by_side"] = {
        side: {
            "networks": len(rs),
            "per_arm": {arm: sum(r["arm"] == arm for r in rs) for arm in ARMS},
            **{k: band([r[k] for r in rs]) for k in ("distance_share", "true_speed", "lap_s")},
        }
        for side, rs in sides.items()
    }
    return out


def failure(runs_dir: Path, found: dict[int, Path], records: dict[int, dict]) -> dict[str, Any]:
    """The rule written before the runs: the new run whose validation pick has the lowest Q (ties:
    the lowest seed), on the test road where it got least far on average (ties: the earliest
    road), from the start where it got least far (ties: the lowest); the expert's answer beside
    the network's in its last second."""
    p1, seed = part1(), min(records, key=lambda s: (records[s]["Q"], s))
    path, unit = found[seed], records[seed]["pick"]
    cached = json.loads(
        p1.cache_file(runs_dir, "test", path.name, unit).read_text(encoding="utf-8")
    )
    s11b, roads = p1.s11b(), p1.s11b().test_roads()
    means = [s11b.s11()._mean_progress(cached["drives"][n]) for n in roads.names]
    track = roads.tracks[int(np.argmin(means))]
    episodes = cached["drives"][track.name]
    start = min(range(len(episodes)), key=lambda i: episodes[i]["progress_frac"])
    network = p1.champion_network(RunStore.open(path), unit)
    d = script("study_s9").labelled_drive(
        network_policy(network), track, start, s11b.spec_on("test", track)
    )
    n, e = d["steps"], d["episode"]
    last = slice(max(0, n - 30), n)
    return {
        "seed": seed,
        "run_id": path.name,
        "generation": unit,
        "road": track.name,
        "road_progress": min(means),
        "start_index": start,
        "status": e["status"],
        "progress_frac": e["progress_frac"],
        "steps": n,
        "end_s_m": round(float(e["end_s_m"]), 1),
        "bend_at_end": s11b.bend_at(track, float(e["end_s_m"])),
        "last_second": {
            "speed_mps": round(float(np.mean(d["v"][max(1, n - 29) : n + 1])), 2),
            "steer": round(float(np.mean(d["action"][last, 0])), 3),
            "throttle": round(float(np.mean(d["action"][last, 1])), 3),
            "expert_steer": round(float(np.mean(d["label"][last, 0])), 3),
            "expert_throttle": round(float(np.mean(d["label"][last, 1])), 3),
        },
    }


def post_hoc(
    found: dict[str, dict[int, Path]],
    records: dict[str, dict[int, dict[str, Any]]],
    pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """POST HOC: when each pair of runs parted, and whether both validation picks are the very
    same network (then their Q must be equal)."""
    rows = {}
    for seed, pair in zip(SEEDS, pairs, strict=True):
        picks = [
            part1()
            .champion_network(RunStore.open(found[arm][seed]), records[arm][seed]["pick"])
            .flatten()
            for arm in ARMS
        ]
        rows[seed] = {
            **pair["parting"],
            "same_pick": bool(np.array_equal(*picks)),
            "seconds_corrected": corrected_seconds(records["true_speed"][seed]),
        }
    return {
        "per_seed": rows,
        "same_pick": sum(r["same_pick"] for r in rows.values()),
        "never_parted": sum(r["networks"] is None for r in rows.values()),
    }


def corrected_seconds(record: dict[str, Any]) -> float:
    """What the correction adds to the last champion's two laps, from its median distance share
    and lap time: 2 lap (1 / min(share, 1) - 1). Example: 0.98 and 34.4 s give 1.4 s."""
    return 2.0 * record["lap_s"] * (1.0 / min(record["distance_share"], 1.0) - 1.0)


def arm_summary(records: dict[int, dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "distance_share",
        "true_speed",
        "lap_s",
        "median_offset_m",
        "Q",
        "V_pick",
        "V_last",
        "late_loss",
        "generations",
    )
    out = {k: part1().s6().band([r[k] for r in records.values()]) for k in keys}
    out["champions_finishing_all_10"] = sum(r["finished_drives"] == 10 for r in records.values())
    out["other_score_keeps_the_champion"] = sum(
        r["other_score"]["same_champion"] for r in records.values()
    )
    out["rank_correlation_of_the_scores"] = (
        part1().s6().band([r["other_score"]["rank_correlation"] for r in records.values()])
    )
    return out


def analyse(runs_dir: Path, workers: int) -> dict[str, Any]:
    p1, found = part1(), find_runs(runs_dir)
    for seed in SEEDS:
        check_config(
            RunStore.open(found["time_bonus"][seed]).read_config(),
            RunStore.open(found["true_speed"][seed]).read_config(),
        )
    jobs = [(arm, seed) for arm in ARMS for seed in SEEDS]
    with ProcessPoolExecutor(workers) as pool:
        loops = pool.map(_loop_job, [str(found[a][s]) for a, s in jobs])
        pairs = pool.map(_pair_job, [tuple(str(found[a][s]) for a in ARMS) for s in SEEDS])
        loops, pairs = list(loops), list(pairs)
    twins = {s: p["check"] for s, p in zip(SEEDS, pairs, strict=True)}
    records: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in ARMS}
    for (arm, seed), loop in zip(jobs, loops, strict=True):
        records[arm][seed] = {"arm": arm, **p1.read_run(runs_dir, found[arm][seed]), **loop}
    checks = {
        "twins": twins,
        "twins_same": all(t["same"] for t in twins.values()),
        "scores_follow_from_saved_distances": all(t.get("scores_follow") for t in twins.values()),
        "last_generations_same_as_stored": all(r["same_as_stored"] for r in loops),
        "distance_equals_recorded_steps": all(r["distance_equals_recorded_steps"] for r in loops),
    }
    checks["passed"] = all(v for k, v in checks.items() if k != "twins")
    if not checks["passed"]:
        print(json.dumps(p1.plain(checks), indent=2))
        raise SystemExit("a check failed")
    made = {
        "study": "S6b part 2",
        "seeds": list(SEEDS),
        "budget_env_steps": p1.BUDGET,
        "checks": checks,
        "arms": {arm: arm_summary(by) for arm, by in records.items()},
        "predictions": predictions(records),
        "exploratory": exploratory(records),
        "posthoc_parting": post_hoc(found, records, pairs),
        "failure": failure(runs_dir, found["true_speed"], records["true_speed"]),
        "runs": records,
    }
    return p1.plain(made)


def print_results(made: dict[str, Any]) -> None:
    for arm, a in made["arms"].items():
        print(
            f"{arm:10s} distance share {a['distance_share']['median']:.4f}  "
            f"true speed {a['true_speed']['median']:.2f} m/s  lap {a['lap_s']['median']:.2f} s  "
            f"offset {a['median_offset_m']['median']:+.2f} m  Q {a['Q']['median']:.3f}"
        )
    for name, p in made["predictions"].items():
        for what, c in p.items():
            if what != "holds" and c["testable"]:
                low, high = c["ci"]
                print(f"{name} {what}: {c['estimate']:+.4f} [{low:+.4f}, {high:+.4f}]")
        print(f"{name} {'holds' if p['holds'] else 'does not hold'}")


def draw_figure(made: dict[str, Any]) -> None:
    """Three panels, one per measure: each seed's two runs joined by a line, the medians black."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"time_bonus": "#257de0", "true_speed": "#f47230"}
    panels = (
        ("distance_share", "distance driven / two laps", "Distance share on the loop"),
        ("true_speed", "m/s", "True speed on the loop"),
        ("Q", "average share of two laps", "Q on 40 unseen roads"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, (key, unit, title) in zip(axes, panels, strict=True):
        pairs = [
            (made["runs"]["time_bonus"][s][key], made["runs"]["true_speed"][s][key])
            for s in made["runs"]["time_bonus"]
        ]
        for a, b in pairs:
            if a is not None and b is not None:
                ax.plot([0, 1], [a, b], color="#c8c8c8", linewidth=1, zorder=1)
        for i, arm in enumerate(ARMS):
            values = [p[i] for p in pairs if p[i] is not None]
            ax.scatter([i] * len(values), values, s=45, color=colours[arm], zorder=2,
                       edgecolors="white", linewidths=1)  # fmt: skip
            middle = float(np.median(values))
            ax.hlines(middle, i - 0.22, i + 0.22, color="#191919", linewidth=2, zorder=3)
        ax.set_xticks([0, 1], ["today's score\n(time bonus)", "corrected score\n(true speed)"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel(unit)
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ebebeb", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("S6b part 2: the same ten seeds under both scores (black: median)", fontsize=12)
    fig.tight_layout()
    FIGURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_FILE, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the missing runs")
    parser.add_argument("--only-train", action="store_true", help="stop after training")
    parser.add_argument("--validate", action="store_true", help="validate the scheduled champions")
    parser.add_argument("--drive", action="store_true", help="drive the picks on the test roads")
    parser.add_argument("--drive-again", action="store_true", help="drive every pick again")
    parser.add_argument("--only-drive", action="store_true", help="stop after the drives")
    parser.add_argument("--figures", action="store_true", help="draw the figure")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the results")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.only_figures:
        draw_figure(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    if args.train:
        train(args.runs_dir, args.workers)
        if args.only_train:
            return
    if args.validate:
        validate(args.runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(args.runs_dir, args.workers, args.drive_again)
    if args.only_drive:
        return
    made = analyse(args.runs_dir, args.workers)
    RESULTS_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print_results(made)
    if args.figures:
        draw_figure(made)


if __name__ == "__main__":
    main()
