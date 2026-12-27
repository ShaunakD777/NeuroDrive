"""Study S10b part 3: evolve, then refine, where PPO fails alone (limitation L11.3).

Run from the repository root:

    uv run python scripts/study_s10b_part3.py --dry-check            # update 1 against S10
    uv run python scripts/study_s10b_part3.py --train --workers 11   # the 20 runs (~1.2 h)
    uv run python scripts/study_s10b_part3.py                        # only analyse

Design and predictions: limitation L11.3's Brief and docs/studies/S10b.md part 3, written before
any run.

**The setting.** PPO is paid only for the lap time: the finish-only reward (ADR-142), a car
finishing its 2 laps at t s earns B (1 - t / T) in that step and every other step earns 0 (B =
146.2 and T = 92 s on ``train_loop_01``), with gamma 0.999 so a finish 30 s ahead is still seen
(L10.4). Cars that never finish earn nothing, so PPO from random weights has nothing to learn
from; a network that already finishes does.

**Two arms**, seeds k = 20-29, each the stored config of one of S10's runs of seed k (its
*twin*) with only the reward, gamma and the tag changed:

* ``finish_ppo``: PPO from random weights (twin: S10's ``ppo``, 10 M car-steps);
* ``finish_ga_ppo``: PPO from S8a's evolved network (twin: S10's ``ga_ppo``, the same hand-over
  and the budget the GA left), with the second stage :func:`second_stage` reads from L11.2's
  results (rule in S10b.md part 3: sigma_0 the largest of part A's noise levels at which the
  evolved hand-overs' median T_sigma is above 0; a critic warm-up of 5 if L11.2 tuned GA -> PPO
  to ``warm_critic`` or N4 holds).

The GA alone is S8a's runs at 10 M, as S10 read them. Measures on the training loop's exam
(S10's): T, the share of the 10 starts finished, and L, the median best lap, at S10's fast pick;
the practice cars that finished, per update. Results go to docs/studies/S10b_results.json under
``part3``.
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

from neurodrive.experiment.exam import TRAINING_TRACK  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.experiment.teachers import checkpoint_sha256  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S10b_results.json"
S10_RESULTS = ROOT / "docs" / "studies" / "S10_results.json"
STUDY = "S10b"
PART = "part3"
SEEDS = tuple(range(20, 30))  # S10's
ARMS = ("finish_ppo", "finish_ga_ppo")
TWIN = {"finish_ppo": "ppo", "finish_ga_ppo": "ga_ppo"}  # S10's arm of each arm's twin
PART3_TAGS = tuple(f"s10b-{arm}-" for arm in ARMS)
FINISH_ONLY = {"finish_only": True, "finish_bonus": 1.0, "crash_penalty": 0.0}
GAMMA = 0.999  # L10.4's: a finish 30 s ahead weighs 0.999^900 = 0.41
SIGMAS = (("0p5", 0.5), ("0p2", 0.2), ("0p1", 0.1))  # part A's noise levels, largest first
WARMUP = 5  # L11.2's critic warm-up
ALLOWED = frozenset({"tag", "returns.gamma", *(f"reward.{key}" for key in FINISH_ONLY)})
MOST_FASTER = 8  # T2: at least this many of 10 hybrid seeds end faster than their hand-over
NO_LAP_S = 92.0  # S10's L when no drive finished


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s7() -> ModuleType:
    return script("study_s7")


def s10() -> ModuleType:
    return script("study_s10")


def s10b() -> ModuleType:
    return script("study_s10b")


def s11() -> ModuleType:
    return script("study_s11")


def s13() -> ModuleType:
    return script("study_s13")


@cache
def second_stage() -> dict[str, Any]:
    """The hybrid's second stage by S10b.md part 3's rule, from L11.2's stored results:

    1. sigma_0 is the largest of part A's noise levels (0.5, 0.2, 0.1) at which the evolved
       hand-overs' median T_sigma is above 0 (an evolved driver must finish some practice drives,
       or the finish-only reward never pays);
    2. a critic warm-up of 5 updates if L11.2's tuning named ``warm_critic`` for GA -> PPO or its
       N4 holds."""
    results = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.is_file() else {}
    part2 = results.get("part2") or {}
    if "part_a" not in part2 or "tuning" not in part2:
        raise SystemExit("part 3 needs L11.2's analysis (study_s10b.py --part part2) first")
    medians = part2["part_a"]["summary"]["ga_ppo"]["T_sigma"]
    sigma = next((s for label, s in SIGMAS if medians[label]["median"] > 0.0), None)
    if sigma is None:
        raise SystemExit("no part A noise level lets the evolved hand-overs finish")
    out: dict[str, Any] = {"policy.initial_std": sigma}
    warm = part2["tuning"]["ga_ppo"]["winner"] == "warm_critic"
    if warm or part2["predictions"]["N4"]["holds"]:
        out["ppo.critic_warmup"] = WARMUP
    return out


# ── configs ─────────────────────────────────────────────────────────────────────────────────


def tag_of(arm: str, seed: int) -> str:
    return f"s10b-{arm}-s{seed}"


def twins(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """S10's ppo and ga_ppo runs by seed: the twins of part 3."""
    found = s10().find_runs(runs_dir)["arms"]
    return {arm: found[TWIN[arm]] for arm in ARMS}


def set_key(data: dict[str, Any], dotted: str, value: Any) -> None:
    *path, last = dotted.split(".")
    for part in path:
        data = data[part]
    data[last] = value


def arm_config(twin: dict[str, Any], arm: str, seed: int) -> dict[str, Any]:
    """The twin's stored config with only the finish-only reward, gamma 0.999, the tag and, for
    the hybrid, :func:`second_stage` changed."""
    data = copy.deepcopy(twin)
    data["tag"] = tag_of(arm, seed)
    data["reward"].update(FINISH_ONLY)
    data["returns"]["gamma"] = GAMMA
    if arm == "finish_ga_ppo":
        for key, value in second_stage().items():
            set_key(data, key, value)
    elif arm != "finish_ppo":
        raise ValueError(f"unknown arm {arm!r}")
    return data


def check_config(arm: str, twin: dict[str, Any], mine: dict[str, Any]) -> None:
    allowed = ALLOWED | (set(second_stage()) if arm == "finish_ga_ppo" else set())
    extra = s13().changed_keys(twin, mine) - allowed
    if extra:
        raise ValueError(f"a part 3 config changes more than it may: {sorted(extra)}")


def main_configs(runs_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    """(arm, config) of the 20 runs, checked; PPO alone first (its runs are the longest)."""
    found = twins(runs_dir)
    out = []
    for arm in ARMS:
        for k in SEEDS:
            twin = RunStore.open(found[arm][k]).read_config()
            data = arm_config(twin, arm, k)
            check_config(arm, twin, data)
            out.append((arm, data))
    return out


# ── training ────────────────────────────────────────────────────────────────────────────────


def _train_job(job: tuple[str, str, str, dict[str, Any]]) -> str:
    """Train one config, or finish its killed run exactly where it stopped (``nd resume``).
    A function of this script, so the worker pool can find it (the others are loaded by path)."""
    tag, sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in s10b().study_runs(runs_dir).get(tag, []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        learner = learner_from_config(store.read_config(), runs_dir=runs_dir, run=store.path)
        resume(learner, store)
    else:
        store = s13().train_from(data, runs_dir, {"sweep": sweep_id, "study": STUDY})
    metrics = store.read_metrics()
    last = metrics[-1]
    return (
        f"{tag}: {store.path.name}, {len(metrics)} units, E {last['env_steps_total']:,}, "
        f"{last['wall_clock_s'] / 60:.1f} min training"
    )


def train(runs_dir: Path, workers: int) -> None:
    found, when = s10b().study_runs(runs_dir), f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = [
        (data["tag"], f"{when}-s10b-part3", str(runs_dir), data)
        for _, data in main_configs(runs_dir)
        if s10b().done(found, data["tag"]) is None
    ]
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs, {workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): job[0] for job in jobs}
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} runs failed; run the same command again to finish them")


def find_main(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """The 20 runs {arm: {seed: path}}; SystemExit when one is missing."""
    found = s10b().study_runs(runs_dir)
    out: dict[str, dict[int, Path]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for k in SEEDS:
            path = s10b().done(found, tag_of(arm, k))
            if path is None:
                raise SystemExit(f"missing or unfinished: {tag_of(arm, k)}; --train")
            out[arm][k] = path
    return out


# ── the dry check ───────────────────────────────────────────────────────────────────────────


def dry_check(runs_dir: Path) -> dict[str, Any]:
    """PPO alone of seed 20 for one update against its twin: the same network drives the same
    starts with the same noise, so the cars' lengths and endings are the twin's, and under the
    finish-only reward every return is 0 (no car finishes). The hybrid's learner of seed 20
    starts from its twin's checkpoint 0."""
    found, k = twins(runs_dir), SEEDS[0]
    out: dict[str, Any] = {}
    for arm in ARMS:
        twin_store = RunStore.open(found[arm][k])
        data = arm_config(twin_store.read_config(), arm, k)
        check_config(arm, twin_store.read_config(), data)
        learner = learner_from_config(data, runs_dir=runs_dir)
        start = learner.current_networks()[0]
        if not start.equals(twin_store.load_checkpoint(0)):
            raise SystemExit(f"{arm} seed {k} does not start from its twin's network")
        out[arm] = {"start_equal": True}
        if arm != "finish_ppo":
            continue
        mine, theirs = learner.train_unit().metrics, twin_store.read_metrics()[0]
        same = ("mean_length", "crashed_share", "finished_share", "stalled_share", "std")
        for key in same:
            if mine[key] != theirs[key]:
                raise SystemExit(f"update 1's {key} differs from the twin's: {mine[key]}")
        if not (mine["mean_return"] == mine["max_return"] == mine["min_return"] == 0.0):
            raise SystemExit(f"update 1 earned a reward: {mine['max_return']}")
        out[arm].update({"update_1_same_drives": list(same), "returns_all_zero": True})
    print(f"dry check passed: {out}")
    return out


# ── reading a run ───────────────────────────────────────────────────────────────────────────


def practice(store: RunStore) -> dict[str, Any]:
    """How many practice cars finished, in all and in the first 10 updates, and the first update
    with one (None if none ever did)."""
    path = store.path / "extra" / "episodes.jsonl"
    total = early = updates = 0
    first = None
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            n = sum(s == "finished" for s in row["status"])
            updates += 1
            total += n
            early += n if row["unit"] <= 10 else 0
            if n and first is None:
                first = int(row["unit"])
    return {"finished": total, "finished_first_10": early, "first_unit": first, "updates": updates}


def read_run(path: Path, arm: str) -> dict[str, Any]:
    """S10's measures of one run: its checkpoints within 10 M, the fast pick, whether any
    checkpoint finishes a start, whether it lost every start before its 30 s lap."""
    store = RunStore.open(path)
    spent = s10b().spent_meta(store) if arm == "finish_ga_ppo" else 0
    points = s10().read_points(store, spent)
    fast = s10()._lap(s10().pick(points, "lap"))
    at = s10().x30(points)
    before = [p for p in points if p["X"] <= at]
    low = min(p["T"] for p in before)
    first_finish = next((p for p in points if p["T"] > 0.0), None)
    return {
        "run_id": path.name,
        "own_seed": store.read_config()["seed"],
        "spent_before": spent,
        "checkpoints": len(points),
        "fast": fast,
        "last": s10()._lap(points[-1]),
        "max_T": max(p["T"] for p in points),
        "finishes": first_finish is not None,
        "first_finish_X": None if first_finish is None else first_finish["X"],
        "x30": s10b().finite(at),
        "lost_all": low == 0.0,
        "lowest_T": {"T": low, "unit": next(p for p in before if p["T"] == low)["unit"]},
        "practice": practice(store),
        "training_min": points[-1]["wall_s"] / 60,
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def s10_rows() -> dict[str, list[dict[str, Any]]]:
    """S10's stored rows of the GA alone, GA -> PPO and PPO alone, in seed order."""
    stored = json.loads(S10_RESULTS.read_text(encoding="utf-8"))["per_seed"]
    out = {}
    for arm in ("ga", "ga_ppo", "ppo"):
        rows = sorted(stored[arm], key=lambda r: r["seed"])
        if [r["seed"] for r in rows] != list(SEEDS):
            raise SystemExit(f"S10's {arm} rows are not seeds {list(SEEDS)}")
        out[arm] = rows
    return out


def guards(runs_dir: Path, rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Every config differs from its twin's only in the allowed keys, and every run starts from
    its twin's network (the hybrid: the same hand-over, at the same cost)."""
    found = twins(runs_dir)
    stored = s10_rows()
    for arm in ARMS:
        for i, k in enumerate(SEEDS):
            mine = runs_dir / rows[arm][i]["run_id"]
            twin = found[arm][k]
            check_config(arm, RunStore.open(twin).read_config(), RunStore.open(mine).read_config())
            if checkpoint_sha256(mine, 0) != checkpoint_sha256(twin, 0):
                raise SystemExit(f"{arm} seed {k} does not start from its twin's network")
            if arm == "finish_ga_ppo":
                if rows[arm][i]["spent_before"] != stored["ga_ppo"][i]["spent_before"]:
                    raise SystemExit(f"seed {k}: the hand-over's cost differs from S10's")
    n = len(SEEDS) * len(ARMS)
    return {"configs_only_allowed_keys": n, "start_equal": n}


def judge(rows: dict[str, list[dict[str, Any]]], s10r: dict[str, list[dict[str, Any]]]) -> dict:
    """T1-T3 by the rules of S10b.md part 3."""
    seed = s11().BOOTSTRAP_SEED
    alone = rows["finish_ppo"]
    hybrid = rows["finish_ga_ppo"]
    learned = [k for k, r in zip(SEEDS, alone, strict=True) if r["finishes"]]
    t1 = {"holds": not learned, "seeds_that_finish": learned, "of": len(SEEDS)}
    handed = [r["handed_over"]["L"] for r in s10r["ga_ppo"]]
    faster = [
        k
        for k, r, h in zip(SEEDS, hybrid, handed, strict=True)
        if r["fast"]["T"] >= 1.0 and r["fast"]["L"] < h
    ]
    t2 = {
        "holds": len(faster) >= MOST_FASTER,
        "faster_seeds": faster,
        "count": len(faster),
        "needed": MOST_FASTER,
        "L_vs_handed_over": s7().paired([r["fast"]["L"] for r in hybrid], handed, seed),
    }
    vs_ga = s7().paired([r["fast"]["L"] for r in hybrid], [r["lap"]["L"] for r in s10r["ga"]], seed)
    t3 = {
        "holds": vs_ga["ci"][1] < 0.0 and t1["holds"],
        "L_vs_ga_alone": vs_ga,
        "ppo_alone_never_finishes": t1["holds"],
    }
    return {"T1": t1, "T2": t2, "T3": t3}


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    band = s11().band
    return {
        "finishes": sum(r["finishes"] for r in rows),
        "lost_all": sum(r["lost_all"] for r in rows),
        "fast_T": band([r["fast"]["T"] for r in rows]),
        "fast_L": band([r["fast"]["L"] for r in rows]),
        "fast_P": band([r["fast"]["P"] for r in rows]),
        "max_T": band([r["max_T"] for r in rows]),
        "practice_finished": band([r["practice"]["finished"] for r in rows]),
        "practice_finished_first_10": band([r["practice"]["finished_first_10"] for r in rows]),
        "training_min": band([r["training_min"] for r in rows]),
    }


def descriptive(
    rows: dict[str, list[dict[str, Any]]], s10r: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Beside the predictions: the hybrid against S10's GA -> PPO (reward v1), on the lap and on
    the held-out tracks' progress P, both paired by seed."""
    seed = s11().BOOTSTRAP_SEED
    hybrid = rows["finish_ga_ppo"]
    return {
        "L_vs_s10_ga_ppo": s7().paired(
            [r["fast"]["L"] for r in hybrid], [r["lap"]["L"] for r in s10r["ga_ppo"]], seed
        ),
        "P_vs_s10_ga_ppo": s7().paired(
            [r["fast"]["P"] for r in hybrid], [r["lap"]["P"] for r in s10r["ga_ppo"]], seed
        ),
        "P_vs_ga_alone": s7().paired(
            [r["fast"]["P"] for r in hybrid], [r["lap"]["P"] for r in s10r["ga"]], seed
        ),
        "s10": {
            "ga_L": s11().band([r["lap"]["L"] for r in s10r["ga"]]),
            "ga_ppo_L": s11().band([r["lap"]["L"] for r in s10r["ga_ppo"]]),
            "handed_over_L": s11().band([r["handed_over"]["L"] for r in s10r["ga_ppo"]]),
        },
    }


def pick_failure(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The hybrid run with the slowest lap at its fast pick (ties: the lowest T there, then the
    lowest seed)."""
    k, r = max(
        zip(SEEDS, rows["finish_ga_ppo"], strict=True),
        key=lambda c: (c[1]["fast"]["L"], -c[1]["fast"]["T"], -c[0]),
    )
    return {"seed": k, "run": r}


def failure(runs_dir: Path, rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """S10b.md part 3's failure: at the picked run's fast pick, the training start whose drive got
    least far (ties: the slowest lap, then the lowest start), replayed from that checkpoint and
    from the handed-over network with S11b's replay."""
    f = pick_failure(rows)
    r = f["run"]
    unit = r["fast"]["unit"]
    path = runs_dir / r["run_id"]
    card = RunStore.open(path).load_exam(unit)
    part = next(p for p in card.tracks if p.track == TRAINING_TRACK)
    eps = part.episodes

    def key(i: int) -> tuple[float, float, int]:
        lap = eps[i].get("best_lap_s")
        return (eps[i]["progress_frac"], -(NO_LAP_S if lap is None else lap), i)

    start = min(range(len(eps)), key=key)
    track = s10b().training_track()
    s11b = script("study_s11b")
    return {
        "seed": f["seed"],
        "run_id": r["run_id"],
        "unit": unit,
        "L": r["fast"]["L"],
        "T": r["fast"]["T"],
        "start_index": start,
        "fast_replay": s11b.replay(path, unit, track, start),
        "handed_replay": s11b.replay(path, 0, track, start),
    }


def analyse(runs_dir: Path, dry: dict[str, Any] | None) -> dict[str, Any]:
    """Read every run, check, judge T1-T3, replay the failure, write the ``part3`` key."""
    found = find_main(runs_dir)
    rows = {arm: [read_run(found[arm][k], arm) for k in SEEDS] for arm in ARMS}
    s10r = s10_rows()
    checks = guards(runs_dir, rows)
    old = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.is_file() else {}
    kept = (old.get(PART) or {}).get("dry_check")
    made = {
        "design": {
            "seeds": list(SEEDS),
            "arms": {arm: f"S10's {TWIN[arm]}" for arm in ARMS},
            "reward": FINISH_ONLY,
            "gamma": GAMMA,
            "second_stage": second_stage(),
            "budget_x": s10().BUDGET,
            "bootstrap": {"resamples": 10_000, "seed": s11().BOOTSTRAP_SEED},
        },
        "dry_check": dry if dry is not None else kept,
        "checks": checks,
        "database": s10b().database_check(runs_dir, PART3_TAGS),
        "per_seed": {
            arm: [{"seed": k, **r} for k, r in zip(SEEDS, rows[arm], strict=True)] for arm in ARMS
        },
        "arms": {arm: summary(rows[arm]) for arm in ARMS},
        "predictions": judge(rows, s10r),
        "descriptive": descriptive(rows, s10r),
        "failure": failure(runs_dir, rows),
    }
    data = {**old, "study": STUDY, PART: made}
    text = json.dumps(data, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    for arm, s in made["arms"].items():
        print(
            f"{arm}: {s['finishes']}/10 finish a start; fast T {s['fast_T']['median']:.2f}, "
            f"L {s['fast_L']['median']:.2f} s; practice finishes {s['practice_finished']['median']}"
        )
    for name, p in made["predictions"].items():
        print(f"{name}: {'holds' if p['holds'] else 'does not hold'}")
    f = made["failure"]
    print(f"failure: seed {f['seed']} unit {f['unit']} start {f['start_index']}, L {f['L']:.2f}")


def save_dry(dry: dict[str, Any]) -> None:
    old = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.is_file() else {}
    data = {**old, "study": STUDY, PART: {**(old.get(PART) or {}), "dry_check": dry}}
    text = json.dumps(data, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-check", action="store_true", help="update 1 against S10's twin")
    parser.add_argument("--train", action="store_true", help="make the missing runs")
    parser.add_argument("--skip-analysis", action="store_true", help="stop after the steps asked")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    dry = dry_check(runs_dir) if args.dry_check else None
    if args.train:
        train(runs_dir, args.workers)
    if args.skip_analysis or (dry is not None and not args.train):
        if dry is not None:
            save_dry(dry)
        return
    analyse(runs_dir, dry)


if __name__ == "__main__":
    main()
