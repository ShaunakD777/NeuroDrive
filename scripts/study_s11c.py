"""Study S11c: the best setups on freshly drawn roads (limitation L12.1, ADR-146).

Run from the repository root:

    uv run python scripts/study_s11c.py --roads-check                 # the expert on all 60 roads
    uv run python scripts/study_s11c.py --validate --workers 11       # missing validation records
    uv run python scripts/study_s11c.py --drive --workers 11          # every drive, cached
    uv run --with matplotlib python scripts/study_s11c.py --figures   # analyse and draw
    uv run python scripts/study_s11c.py                               # only analyse

Design and predictions: limitation L12.1's Brief and docs/studies/S11c.md, written before any road
of tracks/final/ was drawn.

**Roads.** tracks/final/ (seed 161): 10 gentle and 10 tight layouts with their mirror images, the
recipe of tracks/test/, and 10 hairpin layouts (sharpest bend 8-11 m) with theirs. Every network
also drives tracks/test/. Both are driven as S11 drove its roads: the exam's 10 starts, 2 laps,
mirrored sideways offsets on a mirror road. The scripted expert must finish every fresh road
first (--roads-check), or no network drives them.

**Arms.** 15 stored best setups, seeds 20-29 (``ARMS``); nothing is trained. **Pick:** for every
run the validation rule (ADR-109) among its examined checkpoints within 10 M of experience X, a
hybrid's first stage counted (S11b's ``points_of``).

**Scores.** q a drive's progress; Q_r the mean of a road's 10 drives; a pair the mean of a layout
and its mirror; Q of a band the mean of its 10 pairs; of a same-recipe set the mean of its gentle
and tight bands; an arm's Q the median over its seeds. "Clearly" means both 95 % bootstrap
intervals, over seeds and over seeds and roads, exclude 0 on the same side.

Numbers go to docs/studies/S11c_results.json, pictures to docs/studies/figures/.
"""

import os

# One thread per process: the drives go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.rng import make_rng  # noqa: E402
from neurodrive.env.generate import HAIRPIN_BANDS, tightest_radius  # noqa: E402
from neurodrive.experiment import validate as val  # noqa: E402
from neurodrive.experiment.baselines import make_baselines  # noqa: E402
from neurodrive.experiment.compare import select_checkpoint  # noqa: E402
from neurodrive.experiment.db import run_folders  # noqa: E402
from neurodrive.experiment.exam import exam_track  # noqa: E402
from neurodrive.experiment.store import RunStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FINAL_DIR = ROOT / "tracks" / "final"
STUDIES = ROOT / "docs" / "studies"
RESULTS_FILE = STUDIES / "S11c_results.json"
FIGURES_DIR = STUDIES / "figures"
CACHE = ".s11c_drives"  # under the runs folder
KINDS = ("final", "test")  # the longest drives first
# Caches of earlier studies that hold drives of tracks/test/ in the same format; read only.
OTHER_TEST_CACHES = (".s13_drives", ".s11b_drives")

STUDY = "S11c"
SEEDS = tuple(range(20, 30))
BUDGET = 10_000_000  # X, as in S10, S11, S11b and S13
PER_BAND = 10  # layouts per band; each also mirrored
BANDS = tuple(HAIRPIN_BANDS)  # gentle, tight, hairpin: the order of the files and the pairs
# arm -> (study, tag with {seed}); the order is the tie order everywhere.
ARMS: dict[str, tuple[str, str]] = {
    **{
        m: ("S13", f"s13-{m}-s{{seed}}")
        for m in (
            "imitation",
            "dagger",
            "random_search",
            "ga",
            "es",
            "neat",
            "reinforce",
            "actor_critic",
            "ppo",
        )
    },
    "ga_tuned": ("S6e", "s6e-p005_s040-s{seed}"),
    "es_tuned": ("S8f", "s8f-s010_e010-s{seed}"),
    "imitation_both": ("S5e", "s5e-both-s{seed}"),
    "imitation_wide": ("S5e", "s5e-wide-s{seed}"),
    "imitation_ppo_ten": ("S10b", "s10b-ten_roads-s{seed}"),
    "ga_ppo_warm": ("S10b", "s10b-ga_ppo-warm_critic-s{seed}"),
}
ONE_ROAD = ("ga_ppo_warm",)
BEST = ("dagger", "imitation_both", "imitation_wide", "ga_tuned", "es_tuned", "ppo")  # O5
O1_MIN_RHO, O2_MAX_MOVED = 0.8, 2
GRIP = 9.0  # m/s^2, the grip limit a: v = sqrt(a r)


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once (S11b's reader, roads and
    replay, and through it S11's, S10's and S7's helpers)."""
    if name not in ("study_s11b", "study_s11c_figures"):
        return script("study_s11b").script(name)
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s11() -> ModuleType:
    return script("study_s11")


def s11b() -> ModuleType:
    return script("study_s11b")


# ── the roads ───────────────────────────────────────────────────────────────────────────────


def final_files() -> list[Path]:
    """The 60 fresh roads in pair order: gentle_01, gentle_01_mirror, ..., hairpin_10_mirror."""
    return [
        FINAL_DIR / f"final_{band}_{i:02d}{end}.json"
        for band in BANDS
        for i in range(1, PER_BAND + 1)
        for end in ("", "_mirror")
    ]


@cache
def final_roads() -> val.RoadSet:
    files = final_files()
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise SystemExit(f"tracks/final/ lacks {len(missing)} roads; run make_road_sets.py")
    return val.RoadSet.from_files(files)


def road_set(kind: str) -> val.RoadSet:
    return final_roads() if kind == "final" else s11b().test_roads()


# Pair columns of each score: tracks/test/ has 20 pairs (gentle, tight), tracks/final/ 30
# (gentle, tight, hairpin). A score is a list of bands, each a range of pair columns.
TEST_BANDS = {"gentle": range(0, 10), "tight": range(10, 20)}
FINAL_BANDS = {"gentle": range(0, 10), "tight": range(10, 20), "hairpin": range(20, 30)}
SCORES: dict[str, tuple[str, tuple[str, ...]]] = {
    "Q_test": ("test", ("gentle", "tight")),
    "Q_test_gentle": ("test", ("gentle",)),
    "Q_test_tight": ("test", ("tight",)),
    "Q_fresh": ("final", ("gentle", "tight")),
    "Q_fresh_gentle": ("final", ("gentle",)),
    "Q_fresh_tight": ("final", ("tight",)),
    "Q_hairpin": ("final", ("hairpin",)),
}


def groups_of(score: str) -> list[range]:
    kind, bands = SCORES[score]
    table = FINAL_BANDS if kind == "final" else TEST_BANDS
    return [table[b] for b in bands]


def value_of(pairs: np.ndarray, groups: list[range]) -> np.ndarray:
    """Per seed, the mean over the bands of each band's mean pair: (seeds, pairs) -> (seeds,).
    Example: pairs 0.8, 0.5 in one band and 1.0, 1.0 in another give (0.65 + 1.0) / 2 = 0.825."""
    return np.mean([pairs[:, list(g)].mean(axis=1) for g in groups], axis=0)


# ── the arms and their picks ────────────────────────────────────────────────────────────────


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    """{arm: {seed: run folder}} of the 150 stored runs; stops when one is missing or not
    exactly once completed."""
    by_tag: dict[tuple[str, str], list[tuple[str, Path]]] = {}
    studies = {study for study, _ in ARMS.values()}
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        if meta.get("study") in studies:
            by_tag.setdefault((meta["study"], meta["tag"]), []).append((meta["status"], path))
    out: dict[str, dict[int, Path]] = {arm: {} for arm in ARMS}
    problems = []
    for arm, (study, tag) in ARMS.items():
        for seed in SEEDS:
            done = [
                p for s, p in by_tag.get((study, tag.format(seed=seed)), []) if s == "completed"
            ]
            if len(done) != 1:
                problems.append(f"{tag.format(seed=seed)} ({len(done)} completed)")
            else:
                out[arm][seed] = done[0]
    if problems:
        raise SystemExit(f"S11c needs its stored runs: {', '.join(problems)}")
    return out


def find_baselines(runs_dir: Path) -> dict[str, dict[int | None, Path]]:
    """{method: {seed: run}}: S11's (random networks 0-9, neuron, expert), S1c's braking neuron
    and S11c's own two racing experts."""
    out = s11().find_baselines(runs_dir)
    for path in run_folders(runs_dir):
        meta = RunStore.open(path).read_meta()
        mine = meta.get("study") == STUDY and meta["method"] in (
            "racing_expert",
            "racing_expert_full",
        )
        if (meta.get("study") == "S1c" and meta["method"] == "two_neurons") or mine:
            if meta["status"] == "completed":
                out.setdefault(meta["method"], {})[None] = path
    missing = {"two_neurons", "racing_expert", "racing_expert_full"} - set(out)
    if missing:
        raise SystemExit(f"missing baselines {sorted(missing)}; run --drive (racing experts)")
    return out


def ensure_racing_baselines(runs_dir: Path) -> None:
    """Make the two racing experts as baseline runs tagged S11c, once."""
    have = {
        RunStore.open(p).read_meta()["method"]
        for p in run_folders(runs_dir)
        if RunStore.open(p).read_meta().get("study") == STUDY
    }
    names = tuple(n for n in ("racing_expert", "racing_expert_full") if n not in have)
    if names:
        made = make_baselines(runs_dir, names=names, study=STUDY)
        print(f"made {len(made)} racing expert baselines", flush=True)


def checkpoints_within(store: RunStore) -> Any:
    """The run's examined checkpoints within 10 M of experience, all stages counted (S11b)."""
    return s11b().within(store, s11b().points_of(store))


def read_pick(path: Path) -> dict[str, Any]:
    """The validation rule's pick among the checkpoints within 10 M, with its V and X."""
    store = RunStore.open(path)
    points = s11b().points_of(store)
    series = s11b().within(store, points)
    try:
        chosen = select_checkpoint(series, "validation")
    except ValueError:
        raise SystemExit(f"{path.name} lacks validation drives; run --validate first") from None
    x_of = {p["unit"]: p["X"] for p in points}
    return {
        "run_id": path.name,
        "unit": chosen.unit,
        "V": chosen.validation,
        "X": float(x_of[chosen.unit]),
        "checkpoints": len(points),
    }


def _validate_job(job: tuple[str, int]) -> str:
    """One checkpoint on the 8 validation roads, saved into its run folder (S11b's job; defined
    here so that worker processes can find it by this script's name)."""
    folder, unit = job
    store = RunStore.open(folder)
    roads = val.validation_roads()
    if not val.is_current(store.load_selection("validation", unit), roads):
        record = val.drive_validation(val.policy_of(store, unit), roads, unit)
        store.save_selection("validation", unit, record)
    return f"{store.path.name} u{unit}"


def validate(runs_dir: Path, workers: int) -> None:
    """Every checkpoint within 10 M without a current validation record gets one (S11b's job)."""
    roads = val.validation_roads()
    jobs = []
    for by in find_runs(runs_dir).values():
        for path in by.values():
            store = RunStore.open(path)
            for c in checkpoints_within(store).checkpoints:
                if not val.is_current(store.load_selection("validation", c.unit), roads):
                    jobs.append((str(path), c.unit))
    s11b()._run(jobs, _validate_job, workers, "checkpoints on the validation roads")
    print(f"{len(jobs)} checkpoints validated", flush=True)


def stored_picks() -> dict[str, dict[str, Any]]:
    """{run id: {"unit": stored pick, "rule": "same" or "other"}} from the source studies'
    results files. S13, S5e and S10b used this study's rule; S6e and S8f did not."""
    out: dict[str, dict[str, Any]] = {}

    def load(name: str) -> Any:
        return json.loads((STUDIES / name).read_text(encoding="utf-8"))

    for r in load("S13_results.json")["per_run"]:
        out[r["multi"]["run_id"]] = {"unit": r["multi"]["valid"]["unit"], "rule": "same"}
    for r in load("S5e_results.json")["per_run"]:
        out[r["new"]["run_id"]] = {"unit": r["new"]["valid"]["unit"], "rule": "same"}
    s10b = load("S10b_results.json")
    for r in (
        s10b["part1"]["per_run"]["ten_roads"] + s10b["part2"]["per_run"]["ga_ppo"]["warm_critic"]
    ):
        out[r["run_id"]] = {"unit": r["picks"]["valid"]["unit"], "rule": "same"}
    for r in load("S6e_results.json")["runs"]["best_fixed"].values():
        out[r["run_id"]] = {"unit": r["pick"], "rule": "other", "steps": r["pick_steps"]}
    for r in load("S8f_results.json")["confirmation"]["per_seed"]:
        out[r["tuned"]["run_id"]] = {"unit": r["tuned"]["unit"], "rule": "other"}
    return out


# ── the drives ──────────────────────────────────────────────────────────────────────────────


def drive_file(runs_dir: Path, kind: str, run_id: str, unit: int, cache_dir: str = CACHE) -> Path:
    return runs_dir / cache_dir / kind / f"{run_id}-u{unit}.json"


def _read(path: Path, sha: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["drives"] if data["roads"] == sha else None


def load_drives(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any] | None:
    """Saved drives of one network on one road set, or None. On tracks/test/ S13's and S11b's
    caches are read after this study's own (the same drives, the same format)."""
    sha = road_set(kind).sha256
    found = _read(drive_file(runs_dir, kind, run_id, unit), sha)
    if found is None and kind == "test":
        for other in OTHER_TEST_CACHES:
            found = _read(drive_file(runs_dir, kind, run_id, unit, other), sha)
            if found is not None:
                break
    return found


def drive_roads(folder: Path, run_id: str, unit: int, kind: str) -> dict[str, Any]:
    """One network on every road of one set from S11's starts; what S11 keeps of each drive."""
    policy_for = val.policy_of(RunStore.open(folder / run_id), unit)
    drives = {}
    for track in road_set(kind).tracks:
        part, _ = exam_track(track, policy_for, s11().starts_on(track))
        drives[track.name] = [{k: e[k] for k in s11().KEPT} for e in part.episodes]
    return drives


def _drive_job(job: tuple[str, str, str, int]) -> str:
    folder, kind, run_id, unit = job
    drives = drive_roads(Path(folder), run_id, unit, kind)
    path = drive_file(Path(folder), kind, run_id, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"roads": road_set(kind).sha256, "drives": drives}, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path.name


def expert_run(runs_dir: Path) -> Path:
    """S11's scripted expert baseline: the expert check needs nothing else."""
    return s11().find_baselines(runs_dir)["scripted_expert"][None]


def expert_unfinished(drives: dict[str, Any]) -> list[str]:
    """Every fresh road and start the expert did not finish."""
    return [
        f"{road} start {i}"
        for road, episodes in drives.items()
        for i, e in enumerate(episodes)
        if e["status"] != "finished"
    ]


def roads_check(runs_dir: Path) -> dict[str, Any]:
    """The scripted expert on all 60 fresh roads (cached). The set is refused if any drive does
    not finish: then the study stops, and nothing is redrawn (ADR-146)."""
    path = expert_run(runs_dir)
    drives = load_drives(runs_dir, "final", path.name, 0)
    if drives is None:
        _drive_job((str(runs_dir), "final", path.name, 0))
        drives = load_drives(runs_dir, "final", path.name, 0)
    assert drives is not None
    bad = expert_unfinished(drives)
    out = {
        "roads": len(drives),
        "drives": sum(len(e) for e in drives.values()),
        "unfinished": bad,
        "passed": not bad,
        "sharpest_bend_m": {t.name: round(tightest_radius(t), 2) for t in final_roads().tracks},
        "roads_sha256": final_roads().sha256,
    }
    print(f"expert on the fresh roads: {out['drives']} drives, unfinished {len(bad)}", flush=True)
    return out


def recheck_s13(runs_dir: Path, runs: dict[str, dict[int, Path]]) -> dict[str, Any]:
    """S13's seed-20 pick of each of its methods driven on tracks/test/ again, compared with
    S13's cached drives (in this process: nothing is written)."""
    out = {}
    sha = s11b().test_roads().sha256
    for arm, (study, _) in ARMS.items():
        if study != "S13":
            continue
        pick = read_pick(runs[arm][SEEDS[0]])
        stored = _read(
            drive_file(runs_dir, "test", pick["run_id"], pick["unit"], ".s13_drives"), sha
        )
        if stored is None:
            raise SystemExit(f"S13's cache lacks {pick['run_id']} unit {pick['unit']}")
        again = drive_roads(runs_dir, pick["run_id"], pick["unit"], "test")
        out[arm] = again == stored
        print(f"  S13 {arm} seed {SEEDS[0]} on tracks/test/ again: {out[arm]}", flush=True)
    if not all(out.values()):
        raise SystemExit(f"S13's drives were not repeated: {out}")
    return out


RECHECK_FILE = "recheck_s13.json"  # under the cache folder


def wanted(runs_dir: Path) -> dict[str, list[tuple[str, int]]]:
    """Every (run, unit) each road set needs: all picks and all baselines on both."""
    pairs = [(p["run_id"], p["unit"]) for p in picks_of(runs_dir).values()]
    pairs += [(p.name, 0) for by in find_baselines(runs_dir).values() for p in by.values()]
    return {kind: list(dict.fromkeys(pairs)) for kind in KINDS}


@cache
def _picks(runs_dir: str) -> dict[tuple[str, int], dict[str, Any]]:
    found = find_runs(Path(runs_dir))
    return {(arm, seed): read_pick(path) for arm, by in found.items() for seed, path in by.items()}


def picks_of(runs_dir: Path) -> dict[tuple[str, int], dict[str, Any]]:
    return _picks(str(runs_dir))


def drive(runs_dir: Path, workers: int, again: bool) -> None:
    """The expert check, the racing experts, S13's re-check, then every missing drive."""
    check = roads_check(runs_dir)
    if not check["passed"]:
        raise SystemExit("the expert does not finish every fresh road: the set is refused")
    ensure_racing_baselines(runs_dir)
    found = find_runs(runs_dir)
    recheck = recheck_s13(runs_dir, found)
    target = runs_dir / CACHE / RECHECK_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(recheck, sort_keys=True) + "\n", encoding="utf-8")
    jobs = [
        (str(runs_dir), kind, run_id, unit)
        for kind, pairs in wanted(runs_dir).items()
        for run_id, unit in pairs
        if again or load_drives(runs_dir, kind, run_id, unit) is None
    ]
    s11b()._run(jobs, _drive_job, workers, "networks to drive (fresh roads, test roads)")


# ── the statistics ──────────────────────────────────────────────────────────────────────────


def _saved(runs_dir: Path, kind: str, run_id: str, unit: int) -> dict[str, Any]:
    found = load_drives(runs_dir, kind, run_id, unit)
    if found is None:
        raise SystemExit(f"no {kind} drives for {run_id} unit {unit}; run --drive first")
    return found


def pair_table(drives: dict[str, Any], kind: str) -> np.ndarray:
    """Average progress per road, (pairs, 2): column 0 a layout, column 1 its mirror image."""
    return s11b().table_of(drives, road_set(kind))


def verdict(seeds_ci: list[float], wide_ci: list[float], estimate: float) -> dict[str, Any]:
    """Clear (+1 or -1) only when both intervals exclude 0 on the same side, else 0."""
    up = min(seeds_ci[0], wide_ci[0]) > 0
    down = max(seeds_ci[1], wide_ci[1]) < 0
    return {
        "estimate": float(estimate),
        "ci_seeds": [float(x) for x in seeds_ci],
        "ci_seeds_and_roads": [float(x) for x in wide_ci],
        "sign": int(up) - int(down),
    }


def _road_draws(rng: Any, groups: list[range], n: int) -> list[np.ndarray]:
    """For each band, ``n`` resamples of its pair columns with replacement: (n, len(band))."""
    return [np.asarray(g)[rng.integers(0, len(g), (n, len(g)))] for g in groups]


def _resampled(v: np.ndarray, seeds: np.ndarray, draws: list[np.ndarray]) -> np.ndarray:
    """Per resample and resampled seed, the mean over bands of the band's mean pair:
    v (seeds, pairs), seeds (n, s) -> (n, s)."""
    return np.mean([v[seeds[:, :, None], d[:, None, :]].mean(axis=2) for d in draws], axis=0)


def paired(a: np.ndarray, sa: str, b: np.ndarray, sb: str) -> dict[str, Any]:
    """median over seeds of value(a) - value(b), seed by seed (the same network or twins).
    Scores on the same roads share their road resamples; other roads are resampled apart."""
    s7, rng, n = script("study_s7"), make_rng(s11().BOOTSTRAP_SEED), s11().RESAMPLES
    va, vb = value_of(a, groups_of(sa)), value_of(b, groups_of(sb))
    seeds_only = s7.paired([float(x) for x in va], [float(x) for x in vb], s11().BOOTSTRAP_SEED)
    da = _road_draws(rng, groups_of(sa), n)
    same = SCORES[sa] == SCORES[sb]
    db = da if same else _road_draws(rng, groups_of(sb), n)
    seeds = rng.integers(0, len(va), (n, len(va)))
    diff = np.median(_resampled(a, seeds, da) - _resampled(b, seeds, db), axis=1)
    wide = np.percentile(diff, (2.5, 97.5))
    out = verdict(seeds_only["ci"], list(wide), seeds_only["estimate"])
    return out | {"per_seed": [float(x) for x in va - vb]}


def unpaired(a: np.ndarray, b: np.ndarray, score: str) -> dict[str, Any]:
    """median(a) - median(b) of two arms on the same roads (their seeds unrelated)."""
    s7, rng, n = script("study_s7"), make_rng(s11().BOOTSTRAP_SEED), s11().RESAMPLES
    va, vb = value_of(a, groups_of(score)), value_of(b, groups_of(score))
    seeds_only = s7.unpaired([float(x) for x in va], [float(x) for x in vb], s11().BOOTSTRAP_SEED)
    draws = _road_draws(rng, groups_of(score), n)
    sa = rng.integers(0, len(va), (n, len(va)))
    sb = rng.integers(0, len(vb), (n, len(vb)))
    diff = np.median(_resampled(a, sa, draws), axis=1) - np.median(_resampled(b, sb, draws), axis=1)
    return verdict(seeds_only["ci"], list(np.percentile(diff, (2.5, 97.5))), seeds_only["estimate"])


def rank_rows(m: np.ndarray) -> np.ndarray:
    """Average ranks along the last axis, row by row (S11b's ``_ranks``)."""
    return np.array([s11b()._ranks(list(row)) for row in m])


def rho_interval(tables: dict[str, dict[str, np.ndarray]], sa: str, sb: str) -> list[float]:
    """95 % interval of Spearman's rho between the arms' medians of two scores: each resample
    draws every arm's seeds again (the same for both scores: the same networks) and every band's
    roads again (the same for every arm)."""
    rng, n = make_rng(s11().BOOTSTRAP_SEED), s11().RESAMPLES
    da, db = _road_draws(rng, groups_of(sa), n), _road_draws(rng, groups_of(sb), n)
    ma, mb = [], []
    for arm in ARMS:
        a, b = tables[arm][SCORES[sa][0]], tables[arm][SCORES[sb][0]]
        seeds = rng.integers(0, a.shape[0], (n, a.shape[0]))
        ma.append(np.median(_resampled(a, seeds, da), axis=1))
        mb.append(np.median(_resampled(b, seeds, db), axis=1))
    ra, rb = rank_rows(np.array(ma).T), rank_rows(np.array(mb).T)
    ra, rb = ra - ra.mean(axis=1, keepdims=True), rb - rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra**2).sum(axis=1) * (rb**2).sum(axis=1))
    rho = np.where(den > 0, (ra * rb).sum(axis=1) / np.where(den > 0, den, 1.0), np.nan)
    return [float(x) for x in np.nanpercentile(rho, (2.5, 97.5))]


# ── the predictions ─────────────────────────────────────────────────────────────────────────


def judge(
    tables: dict[str, dict[str, np.ndarray]], medians: dict[str, dict[str, float]]
) -> dict[str, Any]:
    """O1-O5 of the Brief from the per-seed pair tables (``tables[arm][kind]``: (seeds, pairs))
    and the arms' medians."""
    t = tables
    test = [medians[a]["Q_test"] for a in ARMS]
    fresh = [medians[a]["Q_fresh"] for a in ARMS]
    rho = s11b().spearman(test, fresh)
    o2 = {a: paired(t[a]["final"], "Q_fresh", t[a]["test"], "Q_test") for a in ARMS}
    moved = [a for a in ARMS if o2[a]["sign"] != 0]
    o3 = paired(t["ga_tuned"]["final"], "Q_fresh", t["ga"]["final"], "Q_fresh")
    o4 = {a: paired(t[a]["final"], "Q_hairpin", t[a]["final"], "Q_fresh_tight") for a in ARMS}
    pairs = [(a, b) for i, a in enumerate(BEST) for b in BEST[i + 1 :]]
    o5 = {
        score: {
            f"{a} - {b}": unpaired(t[a][SCORES[score][0]], t[b][SCORES[score][0]], score)
            for a, b in pairs
        }
        for score in ("Q_hairpin", "Q_test")
    }
    clear = {s: [k for k, c in o5[s].items() if c["sign"] != 0] for s in o5}
    return {
        "O1": {
            "holds": rho is not None and rho >= O1_MIN_RHO,
            "rho": rho,
            "ci": rho_interval(t, "Q_test", "Q_fresh"),
            "at_least": O1_MIN_RHO,
        },
        "O2": {
            "holds": len(moved) <= O2_MAX_MOVED,
            "moved": moved,
            "count": len(moved),
            "fresh_minus_test": o2,
        },
        "O3": {"holds": o3["sign"] > 0, "ga_tuned_minus_ga_fresh": o3},
        "O4": {
            "holds": all(o4[a]["sign"] < 0 for a in ARMS),
            "not_clearly_lower": [a for a in ARMS if o4[a]["sign"] >= 0],
            "hairpin_minus_fresh_tight": o4,
        },
        "O5": {
            "holds": len(clear["Q_hairpin"]) >= 1
            and len(clear["Q_hairpin"]) > len(clear["Q_test"]),
            "clear_on_hairpin": clear["Q_hairpin"],
            "clear_on_test": clear["Q_test"],
            "contrasts": o5,
        },
    }


# ── the failure ─────────────────────────────────────────────────────────────────────────────


def pick_failure(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rule written before the drives: among the six best setups, the network with the
    lowest hairpin Q (ties: the lowest seed, then the arm order)."""
    place = {a: i for i, a in enumerate(ARMS)}
    best = [r for r in rows if r["arm"] in BEST]
    worst = min(best, key=lambda r: (r["Q_hairpin"], r["seed"], place[r["arm"]]))
    return {k: worst[k] for k in ("arm", "seed", "run_id", "unit", "Q_hairpin")}


def failure(runs_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Its hairpin road with the lowest mean progress and that road's worst start, replayed with
    the expert's labels (S11b's ``replay``)."""
    f = pick_failure(rows)
    drives = _saved(runs_dir, "final", f["run_id"], f["unit"])
    roads = final_roads()
    hairpins = [i for i, n in enumerate(roads.names) if n.startswith("final_hairpin_")]
    means = {i: s11()._mean_progress(drives[roads.names[i]]) for i in hairpins}
    road = min(hairpins, key=lambda i: (means[i], i))
    episodes = drives[roads.names[road]]
    start = min(range(len(episodes)), key=lambda i: (episodes[i]["progress_frac"], i))
    track = roads.tracks[road]
    replay = s11b().replay(runs_dir / f["run_id"], f["unit"], track, start)
    bend = replay["bend_at_end"]
    return {
        **f,
        "road": track.name,
        "road_sharpest_bend_m": round(tightest_radius(track), 2),
        "road_progress": means[road],
        "start_index": start,
        "replay": replay,
        "fastest_through_that_bend_mps": None
        if bend is None
        else round(math.sqrt(GRIP * bend["radius_m"]), 2),
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def scores_of(final: np.ndarray, test: np.ndarray) -> dict[str, float]:
    """One network's Q under every score, and its mirror gap M on the fresh same-recipe roads
    and on the hairpins (layouts minus mirror images)."""
    pairs = {"final": final.mean(axis=1)[None], "test": test.mean(axis=1)[None]}
    out = {s: float(value_of(pairs[k], groups_of(s))[0]) for s, (k, _) in SCORES.items()}
    gap = final[:, 0] - final[:, 1]
    out["M_fresh"] = float(value_of(gap[None], groups_of("Q_fresh"))[0])
    out["M_hairpin"] = float(value_of(gap[None], groups_of("Q_hairpin"))[0])
    return out


def guards(runs_dir: Path, rows: list[dict[str, Any]], check: dict[str, Any]) -> dict[str, Any]:
    """Before any new number is trusted: the expert finished every fresh road, the picks of the
    studies that used this rule are their stored ones, and S13's drives were repeated."""
    if not check["passed"]:
        raise SystemExit("the expert does not finish every fresh road: the set is refused")
    stored = stored_picks()
    same, other = 0, []
    for r in rows:
        s = stored.get(r["run_id"])
        if s is None:
            raise SystemExit(f"{r['run_id']}: no stored pick in its study's results")
        if s["rule"] == "same":
            if s["unit"] != r["unit"]:
                raise SystemExit(f"{r['run_id']}: pick {r['unit']}, its study stored {s['unit']}")
            same += 1
        else:
            other.append(
                {"arm": r["arm"], "seed": r["seed"], "stored": s["unit"], "now": r["unit"]}
            )
    recheck_path = runs_dir / CACHE / RECHECK_FILE
    if not recheck_path.is_file():
        raise SystemExit("S13's drives were not re-checked; run --drive")
    recheck = json.loads(recheck_path.read_text(encoding="utf-8"))
    if not all(recheck.values()):
        raise SystemExit(f"S13's drives were not repeated: {recheck}")
    return {
        "expert_finishes_every_fresh_road": True,
        "picks_equal_stored": same,
        "picks_other_rule": other,
        "s13_test_drives_repeated": recheck,
    }


def describe(values: list[float]) -> dict[str, float]:
    return {
        "median": float(np.median(values)),
        "q1": float(np.percentile(values, 25)),
        "q3": float(np.percentile(values, 75)),
    }


def analyse(runs_dir: Path) -> dict[str, Any]:
    """Score every pick and baseline, check, judge, replay the failure, write the file."""
    check = roads_check(runs_dir)
    rows: list[dict[str, Any]] = []
    tables: dict[str, dict[str, np.ndarray]] = {}
    for arm in ARMS:
        per: dict[str, list[np.ndarray]] = {"final": [], "test": []}
        for seed in SEEDS:
            p = picks_of(runs_dir)[arm, seed]
            final = pair_table(_saved(runs_dir, "final", p["run_id"], p["unit"]), "final")
            test = pair_table(_saved(runs_dir, "test", p["run_id"], p["unit"]), "test")
            rows.append({"arm": arm, "seed": seed, **p, **scores_of(final, test)})
            per["final"].append(final.mean(axis=1))
            per["test"].append(test.mean(axis=1))
        tables[arm] = {k: np.stack(v) for k, v in per.items()}
    guard = guards(runs_dir, rows, check)
    keys = (*SCORES, "M_fresh", "M_hairpin", "V", "X")
    arms = {
        a: {k: describe([r[k] for r in rows if r["arm"] == a]) for k in keys}
        | {"one_road": a in ONE_ROAD, "study": ARMS[a][0]}
        for a in ARMS
    }
    medians = {a: {k: arms[a][k]["median"] for k in SCORES} for a in ARMS}
    baselines = {}
    for method, by in find_baselines(runs_dir).items():
        per_run = []
        for path in by.values():
            final = pair_table(_saved(runs_dir, "final", path.name, 0), "final")
            test = pair_table(_saved(runs_dir, "test", path.name, 0), "test")
            per_run.append(scores_of(final, test))
        baselines[method] = {k: float(np.median([s[k] for s in per_run])) for k in per_run[0]} | {
            "runs": len(per_run)
        }
    made = {
        "study": STUDY,
        "design": {
            "seeds": list(SEEDS),
            "budget_x": BUDGET,
            "arms": {a: {"study": s, "tag": t} for a, (s, t) in ARMS.items()},
            "best": list(BEST),
            "fresh_roads": {
                "folder": "tracks/final",
                "count": len(final_roads().names),
                "sha256": final_roads().sha256,
                "bands_m": {b: list(HAIRPIN_BANDS[b]) for b in BANDS},
            },
            "test_roads": {
                "count": len(s11b().test_roads().names),
                "sha256": s11b().test_roads().sha256,
            },
            "validation_roads": val.validation_roads().names,
            "bootstrap": {"resamples": s11().RESAMPLES, "seed": s11().BOOTSTRAP_SEED},
        },
        "roads_check": check,
        "guards": guard,
        "predictions": judge(tables, medians),
        "arms": arms,
        "order": {
            score: sorted(ARMS, key=lambda a: (-medians[a][score], list(ARMS).index(a)))
            for score in ("Q_test", "Q_fresh", "Q_hairpin")
        },
        "baselines": baselines,
        "failure": failure(runs_dir, rows),
        "per_run": rows,
    }
    text = json.dumps(made, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    print(f"S11c: written to {RESULTS_FILE.relative_to(ROOT).as_posix()}")
    print(
        f"  guards: picks equal {made['guards']['picks_equal_stored']}, other rule "
        f"{len(made['guards']['picks_other_rule'])}"
    )
    for name, p in made["predictions"].items():
        shown = {
            k: v
            for k, v in p.items()
            if k in ("rho", "ci", "moved", "not_clearly_lower", "clear_on_hairpin", "clear_on_test")
        }
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {shown}")
    for arm, a in made["arms"].items():
        q = {k: a[k]["median"] for k in SCORES}
        print(
            f"  {arm:18s} test {q['Q_test']:.3f} (g {q['Q_test_gentle']:.3f} t "
            f"{q['Q_test_tight']:.3f})  fresh {q['Q_fresh']:.3f} (g {q['Q_fresh_gentle']:.3f} "
            f"t {q['Q_fresh_tight']:.3f})  hairpin {q['Q_hairpin']:.3f}"
        )
    f = made["failure"]
    print(f"  failure: {f['arm']} seed {f['seed']} on {f['road']} start {f['start_index']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--roads-check", action="store_true", help="the expert on the fresh roads")
    parser.add_argument("--validate", action="store_true", help="missing validation records")
    parser.add_argument("--drive", action="store_true", help="every missing drive")
    parser.add_argument("--drive-again", action="store_true", help="all of this study's drives")
    parser.add_argument("--skip-analysis", action="store_true", help="stop after the steps asked")
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    parser.add_argument("--only-figures", action="store_true", help="redraw from the results file")
    args = parser.parse_args()
    runs_dir = args.runs_dir.resolve()
    if args.only_figures:
        script("study_s11c_figures").draw(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    if args.roads_check:
        check = roads_check(runs_dir)
        if not check["passed"]:
            raise SystemExit(f"refused: the expert did not finish {check['unfinished']}")
    if args.validate:
        validate(runs_dir, args.workers)
    if args.drive or args.drive_again:
        drive(runs_dir, args.workers, args.drive_again)
    if args.skip_analysis:
        return
    made = analyse(runs_dir)
    if args.figures:
        script("study_s11c_figures").draw(made)


if __name__ == "__main__":
    main()
