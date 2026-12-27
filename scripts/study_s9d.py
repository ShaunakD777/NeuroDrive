"""Study S9d: S9's unsettled verdicts with 20 seeds, and two more centring strengths (L10.7).

Run from the repository root, after Studies S7, S8a, S9 and S10:

    uv run python scripts/study_s9d.py --train --only-train --workers 11   # the 60 runs (~4.5 h)
    uv run --with matplotlib python scripts/study_s9d.py --figures         # analyse them

Design and predictions: limitation L10.7's Brief and docs/studies/S9d.md, written before any
S9d run.

**The runs.** S9's own configs (``study_s9.study_config``) with only the seed changed, S9's tags,
``"study": "S9d"``: ``centring`` (centring penalty b 0.01) and ``gamma_095`` on seeds 20-29, and
S9's ``default`` with ``reward.centre_penalty`` 0.003 (``centring_0003``) or 0.03
(``centring_003``) on seeds 10-29. 60 runs of 10 M environment steps on ``train_loop_01``.

**Reused.** S9's ten runs of each arm on seeds 10-19, read as S9 stored them in S9_results.json;
S10's ``ppo`` runs on seeds 20-29 as the ``default`` arm (S9's default config with only the seed
and the tag changed, checked); the GA of S7 (seeds 10-19) and S8a (20-29), each cut at 10 M
environment steps as S9 cut it.

**Judged again** by S9's own rules (``study_s9.paired``, ``study_s9.measure``, S7's bootstrap):
W2 and R2 (``centring`` against ``default``), Y1 (``gamma_095`` against ``default``) and L1
(PPO's E_lap against the GA's), on all 20 seeds and on seeds 20-29 alone. New: B1 (the distance
from the centre falls as b grows, 0.003 -> 0.01 -> 0.03) and B2 (fewer seeds learn to finish as b
grows). New runs' checkpoints are driven with their noise by S9's own drive function. Numbers go
to docs/studies/S9d_results.json.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.experiment.config import parse_config, resolved  # noqa: E402
from neurodrive.experiment.db import run_folders  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume, train_ppo_run  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S9d_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
STUDY = "S9d"
OLD_SEEDS = tuple(range(10, 20))  # S9's
NEW_SEEDS = tuple(range(20, 30))
ALL_SEEDS = OLD_SEEDS + NEW_SEEDS
STRENGTHS = {"centring_0003": 0.003, "centring": 0.01, "centring_003": 0.03}  # b per arm
# arm -> (the S9 arm whose config it starts from, its extra changes, the seeds to train)
ARMS: dict[str, tuple[str, dict[str, Any], tuple[int, ...]]] = {
    "centring": ("centring", {}, NEW_SEEDS),
    "gamma_095": ("gamma_095", {}, NEW_SEEDS),
    "centring_0003": ("default", {"reward.centre_penalty": 0.003}, ALL_SEEDS),
    "centring_003": ("default", {"reward.centre_penalty": 0.03}, ALL_SEEDS),
}

PREDICTIONS = {
    "W2": "S9's W2 on 20 seeds: the centring penalty brings the noisy driver closer to the "
    "centreline (paired off_centre, default - centring, interval above 0).",
    "R2": "S9's R2 on 20 seeds: the centring penalty cuts the apex less (paired e_in, default - "
    "centring, interval above 0).",
    "Y1": "S9's Y1 on 20 seeds: gamma 0.95 learns to finish later (paired log10 E_fin, gamma_095 "
    "- default, interval above 0).",
    "L1": "S9's L1 on 20 seeds: PPO laps within fewer environment steps than the GA (median "
    "log10 E_lap PPO - GA, both within 10 M, unpaired, interval below 0).",
    "B1": "The distance from the centre falls as b grows (0.003 -> 0.01 -> 0.03): Spearman's rho "
    "of off_centre against b per seed, median over the seeds with all three, interval below 0.",
    "B2": "Fewer seeds learn to finish (E_fin reached) with b 0.03 than with b 0.003, out of 20.",
    "rule": "W2, R2, Y1 and L1 are judged on all 20 seeds; seeds 20-29 alone are reported beside "
    "them. S9's verdicts on seeds 10-19 stay as S9 reported them.",
}


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded once by path and registered under its own
    name, so worker processes can unpickle its functions (S9's noisy drive job)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def s9() -> ModuleType:
    return script("study_s9")


def tag_of(arm: str, seed: int) -> str:
    return s9().tag_of(arm, seed)  # S9's tags; the study field tells the runs apart


def study_config(arm: str, seed: int):
    base, changes, _ = ARMS[arm]
    data = resolved(s9().study_config(base, seed))
    for key, value in changes.items():
        section, last = key.split(".")
        data[section][last] = value
    return parse_config(data, seed=seed, tag=tag_of(arm, seed))


def study_runs(runs_dir: Path, study: str = STUDY) -> dict[str, list[tuple[str, Path]]]:
    out: dict[str, list[tuple[str, Path]]] = {}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") == study:
            out.setdefault(meta["tag"], []).append((meta["status"], path))
    return out


def _train_job(job: tuple[str, int, str, str]) -> str:
    arm, seed, sweep_id, folder = job
    runs = study_runs(Path(folder)).get(tag_of(arm, seed), [])
    unfinished = [p for s, p in runs if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        resume(learner_from_config(store.read_config()), store)
    else:
        meta = {"sweep": sweep_id, "study": STUDY}
        store = train_ppo_run(study_config(arm, seed), folder, extra_meta=meta).store
    return f"{arm} seed {seed}: {store.path.name}, {len(store.read_metrics())} units"


def train(runs_dir: Path, workers: int) -> None:
    found = study_runs(runs_dir)
    when = f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = [
        (arm, seed, f"{when}-ppo-s9d-{arm}", str(runs_dir))
        for arm, (_, _, seeds) in ARMS.items()
        for seed in seeds
        if not any(s == "completed" for s, _ in found.get(tag_of(arm, seed), []))
    ]
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs, {workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): f"{job[0]} seed {job[1]}" for job in jobs}
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} runs failed; run --train again to finish them")


def ours(runs_dir: Path, arm: str) -> dict[int, Path]:
    found = study_runs(runs_dir)
    out = {}
    for seed in ARMS[arm][2]:
        done = [p for s, p in found.get(tag_of(arm, seed), []) if s == "completed"]
        if len(done) != 1:
            raise SystemExit(f"S9d needs one completed {arm} run for seed {seed} (--train)")
        out[seed] = done[0]
    return out


def default_20_29(runs_dir: Path) -> tuple[dict[int, Path], dict[str, list[str]]]:
    """S10's PPO runs (seeds 20-29), each checked to be S9's default config but for the seed and
    the tag (and ``pretrained``, null in both)."""
    paths = script("study_s10").find_runs(runs_dir)["arms"]["ppo"]
    diffs = {}
    for seed in NEW_SEEDS:
        theirs = RunStore.open(paths[seed]).read_config()
        mine = resolved(s9().study_config("default", seed))
        got = script("study_s13").changed_keys(mine, theirs) - {"tag"}
        if got:
            raise SystemExit(f"S10's ppo seed {seed} differs from S9's default in {sorted(got)}")
        diffs[str(seed)] = sorted(script("study_s13").changed_keys(mine, theirs))
    return {s: paths[s] for s in NEW_SEEDS}, diffs


def ga_runs(runs_dir: Path) -> dict[int, Path]:
    """The GA: S7's seeds 10-19 and S8a's seeds 20-29."""
    s7 = script("study_s7").find_runs(runs_dir)["arms"]["ga"]
    s8a = script("study_s8a").find_runs(runs_dir)["arms"]["ga"]
    return {**{s: s7[s] for s in OLD_SEEDS}, **{s: s8a[s] for s in NEW_SEEDS}}


def stored_rows(arm: str) -> list[dict[str, Any]]:
    """S9's per-seed records of ``arm`` (seeds 10-19), as S9 stored them."""
    stored = json.loads((ROOT / "docs" / "studies" / "S9_results.json").read_text("utf-8"))
    rows = sorted(stored["per_seed"][arm], key=lambda r: r["seed"])
    for r in rows:
        for key in ("x_lap", "e_fin"):  # JSON wrote "never" as null
            r[key] = math.inf if r[key] is None else r[key]
    return rows


def versus(rows: dict[str, list[dict]], arm: str, name: str, sign: int) -> dict[str, Any]:
    """S9's ``versus``: supported when sign x (arm - default) is above 0, interval above 0."""
    a, b = s9().measure(rows[arm], name), s9().measure(rows["default"], name)
    d = s9().paired(a, b) if sign > 0 else s9().paired(b, a)
    text = f"{arm} - default" if sign > 0 else f"default - {arm}"
    return {
        "compares": f"paired {name}: {text}",
        **d,
        "supported": d["ci"] is not None and d["ci"][0] > 0,
    }


def lap_rule(ppo: list[dict], ga: list[dict]) -> dict[str, Any]:
    """S9's L1: median log10 E_lap of PPO - the GA's, unpaired, both within 10 M."""
    log = s9().log_steps
    d = script("study_s7").unpaired(
        [log(r["x_lap"]) for r in ppo], [log(r["x_lap"]) for r in ga], s9().BOOTSTRAP_SEED
    )
    return {
        "compares": "median log10 E_lap(PPO) - median log10 E_lap(GA), both within 10 M steps",
        **d,
        "supported": d["ci"][1] < 0,
    }


def spearman(xs: list[float], ys: list[float]) -> float:
    """Spearman's rho of two short lists without ties in xs (ties in ys get average ranks)."""

    def ranks(v: list[float]) -> np.ndarray:
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for value in set(v):  # average ranks of ties
            same = [i for i, x in enumerate(v) if x == value]
            r[same] = np.mean(r[same])
        return r

    a, b = ranks(xs), ranks(ys)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def strength_rules(rows: dict[str, list[dict]]) -> dict[str, Any]:
    """B1 and B2 over the 20 seeds."""
    arms = list(STRENGTHS)
    rhos, per_seed = [], {}
    for i, seed in enumerate(ALL_SEEDS):
        values = [s9().MEASURES["off_centre"](rows[a][i]) for a in arms]
        per_seed[str(seed)] = values
        if all(v is not None for v in values):
            rhos.append(spearman([STRENGTHS[a] for a in arms], values))
    d = s9().paired(rhos, [0.0] * len(rhos))
    learned = {a: sum(math.isfinite(r["e_fin"]) for r in rows[a]) for a in arms}
    return {
        "B1": {
            "compares": "Spearman's rho of off_centre against b (0.003, 0.01, 0.03) per seed",
            "rhos": rhos,
            "off_centre_per_seed": per_seed,
            **d,
            "supported": d["ci"] is not None and d["ci"][1] < 0,
        },
        "B2": {
            "compares": "seeds out of 20 that reach E_fin, per strength",
            "learned": learned,
            "supported": learned["centring_003"] < learned["centring_0003"],
        },
    }


def summary(rows: list[dict]) -> dict[str, Any]:
    """S9's ``arm_summary`` without the exams' wall clock: S9's stored rows leave it out."""
    out = s9().arm_summary([{**r, "exam_wall_clock_s": 0.0} for r in rows])
    del out["exam_wall_clock_s"]
    return out


def analyse(runs_dir: Path, workers: int) -> dict[str, Any]:
    s7 = script("study_s7")
    budget = s9().BUDGET_STEPS
    default_paths, default_check = default_20_29(runs_dir)
    new_paths = {arm: ours(runs_dir, arm) for arm in ARMS}
    fresh: dict[str, list[dict]] = {
        "default": [s9().run_record(default_paths[s]) for s in NEW_SEEDS],
        **{
            arm: [s9().run_record(p) for _, p in sorted(by.items())]
            for arm, by in new_paths.items()
        },
    }
    expert = s9().add_drives(runs_dir, fresh, workers)
    rows: dict[str, list[dict]] = {}
    for arm in ("default", "centring", "gamma_095"):
        rows[arm] = stored_rows(arm) + fresh[arm]
    for arm in ("centring_0003", "centring_003"):
        rows[arm] = fresh[arm]
    ga = [s9().run_record(p, budget) for _, p in sorted(ga_runs(runs_dir).items())]
    for name, group in rows.items():
        seeds = [r["seed"] for r in group]
        if seeds != list(ALL_SEEDS):
            raise SystemExit(f"{name}: seeds {seeds}")
    late = {a: group[len(OLD_SEEDS) :] for a, group in rows.items()}

    def judged(r: dict[str, list[dict]], ga_rows: list[dict]) -> dict[str, Any]:
        return {
            "W2": versus(r, "centring", "off_centre", -1),
            "R2": versus(r, "centring", "e_in", -1),
            "Y1": versus(r, "gamma_095", "log10_e_fin", +1),
            "L1": lap_rule(r["default"], ga_rows),
        }

    stored = json.loads((ROOT / "docs" / "studies" / "S9_results.json").read_text("utf-8"))
    hidden = ("series", "git_commit", "git_dirty", "exam_wall_clock_s")
    ids = sorted(r["run_id"] for by in fresh.values() for r in by if r["run_id"])
    commits = sorted({(r["git_commit"], r["git_dirty"]) for a in ARMS for r in fresh[a]})
    made = {
        "study": STUDY,
        "design": {
            "arms": {
                a: {"from": b, "changes": c, "seeds": list(s)} for a, (b, c, s) in ARMS.items()
            },
            "strengths": STRENGTHS,
            "budget_env_steps": budget,
            "reused": {
                "S9": "seeds 10-19 of default, centring, gamma_095 (S9_results.json)",
                "S10": "ppo seeds 20-29 as default",
                "GA": "S7 seeds 10-19, S8a seeds 20-29, cut at 10 M",
            },
            "bootstrap": {"resamples": 10_000, "seed": s9().BOOTSTRAP_SEED},
        },
        "predictions": PREDICTIONS,
        "checks": {
            "s10_default_differs_only_in": default_check,
            "expert_line_as_S9": expert == stored["expert_line"],
        },
        "hypotheses": {**judged(rows, ga), **strength_rules(rows)},
        "seeds_20_29": judged(late, ga[len(OLD_SEEDS) :]),
        "s9_on_seeds_10_19": {k: stored["hypotheses"][k] for k in ("W2", "R2", "Y1", "L1")},
        "arms": {a: summary(group) for a, group in rows.items()},
        "ga_at_10M": summary(ga),
        "per_seed": {
            a: [{k: v for k, v in r.items() if k not in hidden} for r in group]
            for a, group in fresh.items()
        },
        "run_ids": ids,
        "made_from": [{"git_commit": c and c[:7], "git_dirty": d} for c, d in commits],
    }
    return s7._finite(made)


def print_results(made: dict[str, Any]) -> None:
    print(f"checks: {made['checks']['expert_line_as_S9']}")
    for scope in ("hypotheses", "seeds_20_29"):
        for name, h in made[scope].items():
            print(
                f"{scope} {name}: {h['compares']}: {h.get('estimate')} {h.get('ci')} "
                f"-> {h['supported']}"
            )
    print(f"B2 learned: {made['hypotheses']['B2']['learned']}")


def draw(made: dict[str, Any], out: Path) -> None:
    """The noisy driver's distance from the centre per strength, seed by seed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per_seed = made["hypotheses"]["B1"]["off_centre_per_seed"]
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = list(STRENGTHS.values())
    for values in per_seed.values():
        if all(v is not None for v in values):
            ax.plot(xs, values, "o-", lw=0.8, ms=3, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("centring penalty b (per metre off-centre per step)")
    ax.set_ylabel("noisy driver's mean |e|, m")
    ax.set_title("S9d: distance from the centreline by strength (seeds 10-29)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "S9d_strengths.png", dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="make the missing runs first")
    parser.add_argument("--only-train", action="store_true", help="skip the analysis")
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--figures", action="store_true", help="draw the figure (matplotlib)")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the JSON")
    args = parser.parse_args()
    if args.train:
        train(args.runs_dir, args.workers)
    if args.only_train:
        return
    if args.only_figures:
        made = json.loads(RESULTS_FILE.read_text("utf-8"))
    else:
        made = analyse(args.runs_dir, args.workers)
        RESULTS_FILE.write_text(
            json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
        print_results(made)
    if args.figures or args.only_figures:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        draw(made, FIGURES_DIR)


if __name__ == "__main__":
    main()
