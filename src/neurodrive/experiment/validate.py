"""Validation drives: choosing a checkpoint on roads it never trained on (limitation L5.2, ADR-109).

A run saves many checkpoints. The protocol's training rule ranks them by what they do on the
training track; once several finish every training start it cannot tell them apart, and takes
the earliest. This module drives each checkpoint on roads set aside for choosing, so that the
choice still sees differences:

* **The validation roads** are ``tracks/validation/`` (split ``validation``, ADR-105): 8 roads,
  2 gentle and 2 tight layouts, each with its mirror image. They are never trained on and never
  reported as a result.
* **The drives.** On every road the exam's 5 start positions, centred (at 0, 0.2, 0.4, 0.6 and
  0.8 of the road's length L), 2 laps, the road's exam time limit ceil(2 L / 16 m/s): M = 40
  drives a checkpoint. Each road's 5 starts go as one batch of 5 cars, in start order, always
  (a network's output differs in the last bits between batch sizes; ``exam.py``).
* **The validation score** V = (q_1 + ... + q_M) / M, where q_j is the share of its 2 laps
  drive j covered (0 to 1). Example: four drives reaching 1.0, 1.0, 0.5 and 0.74 give
  V = 3.24 / 4 = 0.81.
* **The rule** (``compare.select_checkpoint(series, "validation")``): the highest V, among
  equals the earliest. Its selection steps are the car-steps of every checkpoint's drives.

A run trained on several roads (``tracks`` lists, ADR-106; a dataset on several roads, ADR-108)
also gets **its training rule** here: the exam's 10 starts dealt as training dealt them, start k
on road k mod K, at its fraction of that road's length with its sideways offset. T is the share
of the 10 drives that finish and G their median progress, the numbers the exam's training row
gives a one-road run. Example with K = 2: road A gets starts 0, 2, 4, 6, 8 and road B 1, 3, 5,
7, 9; finishing all 5 on A and 3 on B (0.4 and 0.6 on the other two) gives T = 0.8, G = 1.0.

Both are written into the run folder, ``validation/unit_<n>.json`` and
``training_roads/unit_<n>.json``, by ``nd validate`` after training; training itself is
unchanged. A record names the SHA-256 of its roads' files, so drives on other roads are never
reused. There is no randomness: the same checkpoint always gives the same file, byte for byte.
"""

import hashlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from neurodrive.env.episode import run_episode
from neurodrive.env.policies import network_policy
from neurodrive.env.track import Track
from neurodrive.env.world import World, WorldConfig
from neurodrive.experiment.baselines import ALL_BASELINES, baseline_policy
from neurodrive.experiment.compare import SCHEDULES, equal_schedule
from neurodrive.experiment.exam import (
    DEFAULT_TRACKS_DIR,
    EXAM_V1,
    PolicyFactory,
    exam_starts,
    exam_track,
)
from neurodrive.experiment.metrics import aggregate, episode_metrics
from neurodrive.experiment.store import RunStore
from neurodrive.learn.evolution.random_search import road_of_start
from neurodrive.learn.supervised.demos import road_file

VALIDATION_VERSION = 1
VALIDATION_FOLDER = "validation"  # under the tracks folder
# The exam's 5 start positions, centred: symmetric, so a mirrored road gets the same starts.
VALIDATION_SPEC = replace(EXAM_V1, lateral_offsets=(0.0,))
TRAINING_DEAL = "start k on road k mod K"
BASELINES = frozenset(ALL_BASELINES)


@dataclass(frozen=True)
class RoadSet:
    """Roads to drive, in order, with the SHA-256 of their files (line endings unified)."""

    tracks: tuple[Track, ...]
    files: tuple[Path, ...]
    sha256: str

    @classmethod
    def from_files(cls, files: Sequence[Path]) -> "RoadSet":
        if not files:
            raise ValueError("a road set needs at least one road")
        files = tuple(Path(f) for f in files)
        digest = hashlib.sha256()
        for f in files:
            digest.update(f.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8"))
        return cls(tuple(Track.from_json(f) for f in files), files, digest.hexdigest())

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tracks]


def validation_roads(tracks_dir: str | Path = DEFAULT_TRACKS_DIR) -> RoadSet:
    """The validation roads, ``<tracks_dir>/validation/*.json`` in name order; every one must
    have split ``validation``."""
    files = sorted((Path(tracks_dir) / VALIDATION_FOLDER).glob("*.json"))
    if not files:
        where = f"{Path(tracks_dir).name}/{VALIDATION_FOLDER}/"
        raise FileNotFoundError(f"no validation roads in {where}")
    roads = RoadSet.from_files(files)
    for t in roads.tracks:
        if t.split != "validation":
            raise ValueError(f"{t.name!r} has split {t.split!r}, not 'validation'")
    return roads


def run_training_roads(
    config: dict[str, Any], meta: dict[str, Any], tracks_dir: str | Path = DEFAULT_TRACKS_DIR
) -> RoadSet | None:
    """The roads a run learned on when there are several, in its own order; None for a run on
    one road (its training rule reads the exam's training row).

    1. The config's list: ``fitness.tracks`` (score methods), ``environment.tracks`` (RL) or
       ``dagger.tracks`` (DAgger's collection roads), names relative to the tracks folder.
    2. Then the roads of a dataset on several roads (``meta.json``'s ``dataset.tracks``,
       imitation and DAgger), not already listed.
    A road named twice counts once. More than the exam's 10 starts is refused: a road would get
    no start (there are 10 training roads).
    """
    folder = Path(tracks_dir)
    files: list[Path] = []
    for section in ("fitness", "environment", "dagger"):
        part = config.get(section)
        if isinstance(part, dict) and part.get("tracks"):
            files += [folder / f"{name}.json" for name in part["tracks"]]
    dataset = meta.get("dataset")
    if isinstance(dataset, dict) and len(dataset.get("tracks") or []) > 1:
        files += [road_file(name, folder) for name in dataset["tracks"]]
    if not files:  # the same test as compare.trained_on_several_roads
        return None
    unique: dict[str, Path] = {}
    for f in files:
        unique.setdefault(f.stem, f)
    starts = len(EXAM_V1.start_fractions) * len(EXAM_V1.lateral_offsets)
    if len(unique) > starts:
        raise ValueError(f"{len(unique)} training roads but {starts} starts to deal")
    return RoadSet.from_files(list(unique.values()))


def _summary(episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    progress = [float(e["progress_frac"]) for e in episodes]
    done = [bool(e["completed"]) for e in episodes]
    return {
        "score": float(np.mean(progress)),
        "completion_rate": float(np.mean(done)),
        "progress_frac_median": float(np.median(progress)),
        "drives": len(episodes),
        "steps": int(sum(int(e["steps"]) for e in episodes)),
    }


def drive_validation(policy_for: PolicyFactory, roads: RoadSet, unit: int = 0) -> dict[str, Any]:
    """The validation record of one driver: the 5 centred starts on every road, scored. The
    summary's ``score`` is V."""
    parts = []
    for track in roads.tracks:
        part, _ = exam_track(track, policy_for, VALIDATION_SPEC)
        parts.append(part.to_dict())
    every = [e for p in parts for e in p["episodes"]]
    return {
        "validation_version": VALIDATION_VERSION,
        "kind": "validation",
        "unit": unit,
        "roads": roads.names,
        "roads_sha256": roads.sha256,
        "spec": {
            "start_fractions": list(VALIDATION_SPEC.start_fractions),
            "lateral_offsets": list(VALIDATION_SPEC.lateral_offsets),
            "target_laps": VALIDATION_SPEC.target_laps,
            "deal": "every start on every road",
        },
        "tracks": parts,
        "summary": _summary(every),
    }


def training_deal(roads: int) -> list[list[int]]:
    """Which of the exam's 10 starts each of K roads gets: start k on road k mod K, in start
    order. K = 2 gives [[0, 2, 4, 6, 8], [1, 3, 5, 7, 9]]."""
    starts = len(EXAM_V1.start_fractions) * len(EXAM_V1.lateral_offsets)
    road = road_of_start(starts, roads)
    return [[int(k) for k in np.flatnonzero(road == r)] for r in range(roads)]


def drive_training_roads(
    policy_for: PolicyFactory, roads: RoadSet, unit: int = 0
) -> dict[str, Any]:
    """The training-road record of one driver: the exam's 10 starts dealt over the roads, each
    road's starts as one batch in start order. The summary's ``completion_rate`` and
    ``progress_frac_median`` are T and G."""
    parts = []
    for track, dealt in zip(roads.tracks, training_deal(len(roads.tracks)), strict=True):
        world = World(track, WorldConfig.for_track(track, EXAM_V1.target_laps))
        s0_all, lateral_all = exam_starts(track.length, EXAM_V1)
        s0, lateral = s0_all[dealt], lateral_all[dealt]
        world.reset(s0=s0, lateral=lateral)
        recording = run_episode(
            world, policy_for(world), policy_ref={"kind": "training_roads", "track": track.name}
        )
        metrics = episode_metrics(recording, track.length)
        episodes = [
            {
                "start_index": dealt[i],
                "start_s0_m": float(s0[i]),
                "start_lateral_m": float(lateral[i]),
                **m.to_dict(),
            }
            for i, m in enumerate(metrics)
        ]
        parts.append(
            {
                "track": track.name,
                "split": track.split,
                "length_m": track.length,
                "time_limit_s": world.config.time_limit,
                "episodes": episodes,
                "aggregate": aggregate(metrics).to_dict(),
            }
        )
    every = sorted((e for p in parts for e in p["episodes"]), key=lambda e: e["start_index"])
    return {
        "validation_version": VALIDATION_VERSION,
        "kind": "training_roads",
        "unit": unit,
        "roads": roads.names,
        "roads_sha256": roads.sha256,
        "spec": {
            "start_fractions": list(EXAM_V1.start_fractions),
            "lateral_offsets": list(EXAM_V1.lateral_offsets),
            "target_laps": EXAM_V1.target_laps,
            "deal": TRAINING_DEAL,
        },
        "tracks": parts,
        "summary": _summary(every),
    }


def policy_of(store: RunStore, unit: int) -> PolicyFactory:
    """The driver of checkpoint ``unit`` (a baseline's fixed driver for a baseline run)."""
    config = store.read_config()
    if store.read_meta()["method"] in BASELINES:
        return baseline_policy(config)
    network = store.load_checkpoint(unit)
    return lambda world: network_policy(network)


def is_current(record: dict[str, Any] | None, roads: RoadSet) -> bool:
    """Whether a saved record holds drives of this version on exactly these roads."""
    return (
        record is not None
        and record.get("validation_version") == VALIDATION_VERSION
        and record.get("roads_sha256") == roads.sha256
    )


@cache
def _road_set(files: tuple[str, ...]) -> RoadSet:
    return RoadSet.from_files([Path(f) for f in files])


def _job(job: tuple[str, int, str, tuple[str, ...]]) -> tuple[int, str, dict[str, Any]]:
    """One checkpoint, one kind of drive, in a worker process."""
    folder, unit, kind, files = job
    store = RunStore.open(folder)
    drive = drive_validation if kind == "validation" else drive_training_roads
    return unit, kind, drive(policy_of(store, unit), _road_set(files), unit)


@dataclass(frozen=True)
class Validated:
    """What ``validate_run`` did: the units it drove now, and every unit's V and pick."""

    run_id: str
    driven: dict[str, list[int]]  # kind -> units driven in this call
    scores: dict[int, float]  # unit -> V, for every examined unit that has one
    training_roads: list[str] | None  # the run's training roads, if several


def validate_run(
    run: str | Path,
    units: Sequence[int] | None = None,
    workers: int = 1,
    tracks_dir: str | Path = DEFAULT_TRACKS_DIR,
    again: bool = False,
    schedule: str = "all",
) -> Validated:
    """Drive the examined checkpoints of ``run`` (or only ``units``) on the validation roads,
    and for a run on several roads also on its training roads, saving each record in the run
    folder. Under ``schedule="equal"`` (limitation L8.2, ADR-129) only the equal schedule's
    candidates are driven (``compare.equal_schedule``), the only ones a rule then reads. A unit
    whose record is current is skipped unless ``again``. ``workers`` > 1 drives several
    checkpoints at once in separate processes; the files are the same either way."""
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {schedule!r}; valid: {', '.join(SCHEDULES)}")
    store = RunStore.open(run)
    examined = store.exam_units()
    wanted = examined if units is None else [u for u in examined if u in set(units)]
    if schedule == "equal":
        keep = set(equal_schedule(examined))
        wanted = [u for u in wanted if u in keep]
    if units is not None and len(wanted) != len(set(units)):
        missing = sorted(set(units) - set(examined))
        raise ValueError(f"run {store.path.name} has no exam card for units {missing}")
    sets = {"validation": validation_roads(tracks_dir)}
    several = run_training_roads(store.read_config(), store.read_meta(), tracks_dir)
    if several is not None:
        sets["training_roads"] = several
    jobs = [
        (str(store.path), u, kind, tuple(str(f) for f in roads.files))
        for kind, roads in sets.items()
        for u in wanted
        if again or not is_current(store.load_selection(kind, u), roads)
    ]
    driven: dict[str, list[int]] = {kind: [] for kind in sets}
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_job, jobs))
    else:
        results = [_job(j) for j in jobs]
    for unit, kind, record in results:
        store.save_selection(kind, unit, record)
        driven[kind].append(unit)
    scores = {}
    for u in examined:
        record = store.load_selection("validation", u)
        if is_current(record, sets["validation"]):
            scores[u] = float(record["summary"]["score"])  # type: ignore[index]
    return Validated(
        run_id=store.path.name,
        driven=driven,
        scores=scores,
        training_roads=None if several is None else several.names,
    )
