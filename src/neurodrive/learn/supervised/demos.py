"""Demonstration datasets (dataset v1, ARCHITECTURE §6.16, ADR-044): what a teacher saw and did.

Behavioural cloning learns from pairs (o, y): o is the 7-number observation the student will see
and y the teacher's action in that moment, its *label*. A **demonstration frame** is one such
row: one car at one step while it was still driving. Frames are a budget currency (protocol §2
rule 4): an imitation learner is charged for the frames it reads.

Which frames count. Car i drove n_i steps before its episode ended (crash, finish, stall or time
limit); its rows are steps t = 0 .. n_i - 1, so a dataset of N episodes has
F = n_1 + ... + n_N frames. The episode runner keeps logging a stopped car's frozen state while
the others drive on; those steps are left out. Example: car A crashes after 3 steps, car B
finishes after 5, the episode lasted 5 steps: 10 recorded actions, F = 3 + 5 = 8 frames.

The label of a demonstration frame is the (clipped) action the teacher drove with, y_t = a_t; it
has its own column because DAgger (task 6.6, ``learn/supervised/dagger.py``) labels states that
someone else drove: its datasets have teacher kind ``dagger``, the network drove and the expert
labelled.

Keyboard demonstrations (task 6.1b, ADR-051): :class:`DemoRecorder` is filled one step at a time
by the live session while a person drives one car; its dataset has teacher ``keyboard`` and the
label is the clipped action the car was given.

Live drives (limitation L1.8, ADR-115): :func:`live_dataset` turns the drive a live session
remembers into a dataset with teacher ``live``, whoever was driving: a hand-wired neuron, an
expert, a saved network. ``teacher.params`` says who (``driver``).

Network demonstrations (task 11.1, ADR-088): ``learn/hybrid/distill.py`` records a trained network
through the same :func:`record_driver` as the expert; its dataset has teacher kind ``network``.

The racing experts (limitation L5.3, ADR-112) record like the expert; their datasets have teacher
kind ``racing_expert`` or ``racing_expert_full``.

Relabelled datasets (limitation L6.7, ADR-121): :func:`relabel_dataset` keeps a dataset's states
and replaces every label by a scripted expert's answer; the teacher kind is ``relabelled``.

A dataset is a folder ``<out_dir>/<YYYYMMDD-HHMMSS>-<teacher>-<tag>/`` with

* ``dataset.npz``: ``observation`` (F, 7), ``label`` (F, 2), ``episode`` and ``step`` (F,)
  whole numbers, and ``x``, ``y``, ``psi``, ``v`` (F,) for drawing (never inputs). Rows are in
  episode order, and within an episode in step order;
* ``meta.json``: dataset version, teacher, track, starts, every episode's start, outcome and
  frame count, ``demo_frames`` = F, the contract versions, the world rules and provenance.

The expert records from the Driving Exam's starts on a training track plus seeded random starts
(ADR-044), so the data is not tied to the ten starts the exam measures.

Several roads (dataset v2, limitation L5.1b, ADR-108): a recording on K > 1 training roads deals
its starts as L5.1a dealt the score methods' (ADR-106): exam-like start k drives road k mod K, at
its fraction of that road's length, and random start j drives road j mod K, each road's random
starts drawn from the one ``starts`` generator, road after road. Episodes keep their start order.
Its metadata lists ``tracks`` and one ``world_configs`` entry per road (the time limit depends on
the road's length), and every episode names its ``track``; ``dataset.npz`` is unchanged, since a
frame's road is its episode's. A recording on one road is still written as v1, byte for byte.
:func:`dataset_roads` and :func:`episode_roads` read the roads of either version. Example: roads
A and B, 4 exam-like starts and 2 random ones: starts 0, 2 and 4 drive A, starts 1, 3 and 5 drive
B; with 2 laps, A of 966 m gets ceil(2 * 966 / 16) = 121 s and B of 870 m 109 s.

Recovery drives (limitation L6.1a, ADR-120): the random starts can begin faster than the expert
plans to be there (``random_overspeed_mps`` X) and their drives can be cut after T seconds
(``random_cut_s``), so that one dataset holds whole laps and many short rescues. A car's start
speed is v_0 = min(v_max, v_plan(s) + u X), with u uniform on [0, 1) and v_plan the first expert's
speed profile at the car's place, whoever the teacher is: the same seed gives every teacher the
same starts. A cut drive keeps its first round(T / dt) steps and gets status ``truncated``.
Example: v_plan 13.6 m/s, X = 8 and u = 0.75 give 13.6 + 6 = 19.6 m/s; v_plan 27 gives 33, capped
at 30. T = 2 s keeps 60 frames. Without the two options nothing is drawn or written for them, so
earlier commands give the same files as before.

Finding a dataset by name (task 6.3, ADR-047): :func:`find_dataset` accepts a dataset id (the
folder name) or a selector ``<teacher>-<tag>``, meaning the newest dataset of that teacher and
tag; :func:`dataset_sha256` fingerprints ``dataset.npz`` so a run can tell whether the frames it
learned from have changed since.
"""

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

import neurodrive
from neurodrive.core.rng import Rng, child_rng, make_rng
from neurodrive.env.car import ACTION_NAMES, ACTION_SIZE, ACTION_VERSION, DT
from neurodrive.env.episode import PHYSICS_VERSION, EpisodeRecording, run_episode
from neurodrive.env.experts import (
    DEFAULT_EXPERT,
    ExpertParams,
    expert_kind,
    make_expert,
    speed_profile,
)
from neurodrive.env.policies import Policy
from neurodrive.env.sensors import (
    OBSERVATION_NAMES,
    OBSERVATION_SIZE,
    OBSERVATION_VERSION,
    edge_grid,
    observe,
)
from neurodrive.env.track import Track
from neurodrive.env.world import Status, World, WorldConfig

Array = NDArray[np.float64]

DATASET_VERSION = 1  # a dataset on one road (ADR-044)
DATASET_V2 = 2  # a dataset on several roads (limitation L5.1b, ADR-108)
DATASET_VERSIONS = (DATASET_VERSION, DATASET_V2)
DEFAULT_DATASETS_DIR = Path(__file__).resolve().parents[4] / "data" / "demos"  # git-ignored
TRACKS_DIR = Path(__file__).resolve().parents[4] / "tracks"  # where a dataset's roads are found
DATASET_FILE = "dataset.npz"
META_FILE = "meta.json"
RANDOM_START_LATERAL = 1.0  # metres: random starts are shifted sideways by up to this (live server)
RANDOM_START_HEADING = 0.1  # radians: and turned by up to this
STRAIGHT_STEER = 0.1  # |steer| below this counts as "nearly straight" in straight_share

_FLOAT_FIELDS = ("observation", "label", "x", "y", "psi", "v")
_INT_FIELDS = ("episode", "step")
_ARRAY_FIELDS = _FLOAT_FIELDS + _INT_FIELDS
ARRAY_FIELDS = _ARRAY_FIELDS  # the arrays of a dataset, in file order (used by DAgger)
_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass
class DemoDataset:
    """A demonstration dataset: one row per frame (see the module docstring) plus metadata."""

    meta: dict[str, Any]
    observation: Array
    label: Array
    episode: NDArray[np.int64]
    step: NDArray[np.int64]
    x: Array
    y: Array
    psi: Array
    v: Array

    def __post_init__(self) -> None:
        f = self.n_frames
        if self.observation.shape != (f, OBSERVATION_SIZE):
            raise ValueError(
                f"observation must be ({f}, {OBSERVATION_SIZE}), got {self.observation.shape}"
            )
        if self.label.shape != (f, ACTION_SIZE):
            raise ValueError(f"label must be ({f}, {ACTION_SIZE}), got {self.label.shape}")
        for name in ("episode", "step", "x", "y", "psi", "v"):
            if getattr(self, name).shape != (f,):
                raise ValueError(f"{name} must have shape ({f},), got {getattr(self, name).shape}")

    @property
    def n_frames(self) -> int:
        """F, the number of frames (rows): the dataset's demonstration budget."""
        return int(self.observation.shape[0])

    def save(self, folder: str | Path) -> Path:
        """Write ``dataset.npz`` and ``meta.json`` into ``folder`` (created if missing)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / DATASET_FILE, **{name: getattr(self, name) for name in _ARRAY_FIELDS})
        text = json.dumps(self.meta, indent=2, sort_keys=True) + "\n"
        (folder / META_FILE).write_text(text, encoding="utf-8")
        return folder

    @property
    def roads(self) -> list[str]:
        """The names of the roads the dataset was recorded on (:func:`dataset_roads`)."""
        return dataset_roads(self.meta)

    @classmethod
    def load(cls, folder: str | Path) -> "DemoDataset":
        """Read a dataset folder written by :meth:`save`; ``ValueError`` if it fits neither v1
        nor v2 (:func:`check_roads`)."""
        folder = Path(folder)
        if not (folder / META_FILE).is_file() or not (folder / DATASET_FILE).is_file():
            raise FileNotFoundError(f"{folder.as_posix()} is not a dataset folder")
        meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
        if meta.get("dataset_version") not in DATASET_VERSIONS:
            raise ValueError(
                f"unsupported dataset version {meta.get('dataset_version')!r}; "
                f"expected one of {', '.join(map(str, DATASET_VERSIONS))}"
            )
        check_roads(meta)
        with np.load(folder / DATASET_FILE, allow_pickle=False) as data:
            missing = [name for name in _ARRAY_FIELDS if name not in data]
            if missing:
                raise ValueError(f"dataset is missing array(s): {', '.join(missing)}")
            dataset = cls(meta=meta, **{name: data[name] for name in _ARRAY_FIELDS})
        if meta.get("demo_frames") != dataset.n_frames:
            raise ValueError(
                f"meta.json says {meta.get('demo_frames')} frames but the arrays hold "
                f"{dataset.n_frames}"
            )
        return dataset

    def identical_to(self, other: "DemoDataset") -> bool:
        """True when metadata and every array match exactly, bit for bit."""
        return self.meta == other.meta and all(
            np.array_equal(getattr(self, name), getattr(other, name)) for name in _ARRAY_FIELDS
        )


def dataset_roads(meta: dict[str, Any]) -> list[str]:
    """The roads of a dataset: ``tracks`` for v2, the one ``track`` for v1."""
    if meta.get("dataset_version") == DATASET_V2:
        return list(meta["tracks"])
    return [meta["track"]]


def episode_roads(meta: dict[str, Any]) -> list[str]:
    """The road of every episode, in episode order (v1: the one track for all of them)."""
    if meta.get("dataset_version") == DATASET_V2:
        return [e["track"] for e in meta["episodes"]]
    return [meta["track"]] * len(meta["episodes"])


def world_configs(meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The world rules of every road, {road: rules} (v1: its one ``world_config``)."""
    if meta.get("dataset_version") == DATASET_V2:
        return dict(meta["world_configs"])
    return {meta["track"]: meta["world_config"]}


def check_roads(meta: dict[str, Any]) -> None:
    """Refuse v2 metadata whose roads do not fit together: an empty or repeated ``tracks``, an
    episode on a road the list does not name, or world rules not given for exactly those roads.
    v1 metadata names one road and is not checked here."""
    if meta.get("dataset_version") != DATASET_V2:
        return
    roads = meta.get("tracks")
    if not isinstance(roads, list) or not roads or len(set(roads)) != len(roads):
        raise ValueError("a dataset v2 needs a list 'tracks' of different roads")
    if any(e.get("track") not in roads for e in meta["episodes"]):
        raise ValueError("an episode of the dataset names a road that 'tracks' does not list")
    if set(meta.get("world_configs", {})) != set(roads):
        raise ValueError("a dataset v2 needs world rules ('world_configs') for every road")


def training_roads(
    track: Track | Sequence[Track], who: str = "demonstrations"
) -> tuple[Track, ...]:
    """``track`` as a tuple of roads. Refuses an empty list, a road given twice and any road whose
    split is not ``train`` (validation roads, test roads, circuits and exam tracks:
    EXPERIMENT_PROTOCOL rule 7)."""
    roads = (track,) if isinstance(track, Track) else tuple(track)
    if not roads:
        raise ValueError("give at least one training road")
    for road in roads:
        if road.split != "train":
            kind = "a validation road" if road.split == "validation" else "a held-out track"
            raise ValueError(
                f"{road.name!r} is {kind}; {who} may only use training tracks "
                "(EXPERIMENT_PROTOCOL rule 7)"
            )
    names = [road.name for road in roads]
    if len(set(names)) != len(names):
        raise ValueError("a road is given twice")
    return roads


def road_file(name: str, tracks_dir: str | Path = TRACKS_DIR) -> Path:
    """The file of the road a dataset names: ``<tracks_dir>/<name>.json``, else the one file of
    that name in a folder under ``tracks_dir`` (``training/train_gentle_01.json`` for
    ``train_gentle_01``; every track name under ``tracks/`` is unique). ``FileNotFoundError``
    when there is none or more than one."""
    if not _NAME.match(name):
        raise ValueError(f"a road name must be letters, digits, '_' or '-', got {name!r}")
    folder = Path(tracks_dir)
    if (folder / f"{name}.json").is_file():
        return folder / f"{name}.json"
    found = sorted(folder.glob(f"*/{name}.json"))
    if len(found) != 1:
        raise FileNotFoundError(f"no single road {name!r} under {folder.name}/")
    return found[0]


def driven_steps(recording: EpisodeRecording) -> NDArray[np.int64]:
    """n_i for every car: the number of steps it took before its episode ended.

    A car is running in frame t exactly when ``alive[t]`` is true (the world clears it in the
    step that ends the episode and never sets it again), so n_i counts its true frames among
    0 .. T - 1.
    """
    return recording.alive[: recording.n_steps].sum(axis=0).astype(np.int64)


def frames_from_recording(
    recording: EpisodeRecording, first_episode: int = 0, labels: Array | None = None
) -> dict[str, np.ndarray]:
    """The dataset rows of one recording: car i's steps 0 .. n_i - 1, labelled with its actions.

    Car i becomes episode ``first_episode + i``. Returns the arrays of :class:`DemoDataset`.
    ``labels`` (T, N, 2), when given, replaces the actions as the labels: DAgger (task 6.6)
    records what the teacher *would* have done in states the student drove into.
    """
    steps = driven_steps(recording)
    if labels is not None and labels.shape != recording.action.shape:
        raise ValueError(f"labels must be {recording.action.shape}, got {labels.shape}")
    source = recording.action if labels is None else labels
    parts: dict[str, list[np.ndarray]] = {name: [] for name in _ARRAY_FIELDS}
    for car, n in enumerate(steps):
        parts["observation"].append(recording.observation[:n, car])
        parts["label"].append(source[:n, car])
        parts["episode"].append(np.full(n, first_episode + car, dtype=np.int64))
        parts["step"].append(np.arange(n, dtype=np.int64))
        for name in ("x", "y", "psi", "v"):
            parts[name].append(getattr(recording, name)[:n, car])
    return {name: np.concatenate(chunks) for name, chunks in parts.items()}


def straight_share(label: Array, threshold: float = STRAIGHT_STEER) -> float:
    """q, the share of frames whose steering label is nearly straight (|steer| < threshold).

    Example: steers [0.02, -0.05, 0.4, 0.01, -0.6] give q = 3 / 5 = 0.6.
    """
    steer = np.asarray(label, dtype=np.float64)[:, 0]
    return float(np.mean(np.abs(steer) < threshold)) if len(steer) else 0.0


def exam_like_starts(
    length: float, start_fractions: tuple[float, ...], lateral_offsets: tuple[float, ...]
) -> tuple[Array, Array]:
    """Arc lengths and sideways offsets of every fraction x offset, offsets in the outer loop
    (the order of ``experiment/exam.py: exam_starts``)."""
    fractions = np.asarray(start_fractions, dtype=np.float64)
    s0 = np.tile(fractions * length, len(lateral_offsets))
    lateral = np.repeat(np.asarray(lateral_offsets, dtype=np.float64), len(fractions))
    return s0, lateral


def planned_speeds(world: World) -> Array:
    """v_plan for every car of ``world``: the speed the first expert (``DEFAULT_EXPERT``) aims for
    at the car's place on the road, read from its speed profile as the expert itself reads it."""
    s = world.track.s
    sample = np.clip(np.searchsorted(s, world.s, side="right") - 1, 0, len(s) - 1)
    return speed_profile(world.track, world.params, DEFAULT_EXPERT)[sample]


def _start_too_fast(world: World, rng: Rng, overspeed: float) -> None:
    """Give every car of a world just reset the speed min(v_max, v_plan + u X), X = ``overspeed``
    and u X drawn from ``rng`` (N numbers); place, sideways offset and heading stay."""
    extra = rng.uniform(0.0, overspeed, size=world.n)
    speed = np.minimum(world.params.v_max, planned_speeds(world) + extra)
    world.reset(**{**world.start, "speed": speed})


def _cut(
    recording: EpisodeRecording, numbers: NDArray[np.int64], labels: Array | None = None
) -> dict[str, np.ndarray]:
    """The rows of one recording (:func:`frames_from_recording`), car c renumbered as episode
    ``numbers[c]``."""
    arrays = frames_from_recording(recording, labels=labels)
    arrays["episode"] = numbers[arrays["episode"]]
    return arrays


def _in_episode_order(rows: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Join the rows of several recordings and order them by episode, each episode's rows kept
    in step order (a stable sort; rows already in episode order stay exactly as they are)."""
    arrays = {name: np.concatenate([r[name] for r in rows]) for name in _ARRAY_FIELDS}
    order = np.argsort(arrays["episode"], kind="stable")
    return {name: value[order] for name, value in arrays.items()}


def _episode(
    number: int, kind: str, recording: EpisodeRecording, car: int, n: int, road: str | None
) -> dict[str, Any]:
    """One episode's record: its start, outcome and frames (and its road, in a dataset v2). A car
    still driving when the recording was cut (limitation L6.1a) has status ``truncated``."""
    status = Status(int(recording.status[car]))
    return {
        "index": int(number),
        **({} if road is None else {"track": road}),
        "start_kind": kind,
        "start_s0_m": float(recording.start_s0[car]),
        "start_lateral_m": float(recording.start_lateral[car]),
        "start_heading_offset_rad": float(recording.start_heading_offset[car]),
        "start_speed_mps": float(recording.start_speed[car]),
        "status": "truncated" if status == Status.RUNNING else status.name.lower(),
        "frames": int(n),
    }


def roads_meta(roads: tuple[Track, ...], configs: list[WorldConfig]) -> dict[str, Any]:
    """The metadata that names the roads: v1's ``track``, ``track_split`` and ``world_config`` for
    one road, v2's ``tracks``, ``track_split`` and ``world_configs`` for several."""
    if len(roads) == 1:
        return {
            "dataset_version": DATASET_VERSION,
            "track": roads[0].name,
            "track_split": roads[0].split,
            "world_config": asdict(configs[0]),
        }
    return {
        "dataset_version": DATASET_V2,
        "tracks": [road.name for road in roads],
        "track_split": "train",
        "world_configs": {
            road.name: asdict(config) for road, config in zip(roads, configs, strict=True)
        },
    }


def contracts_meta(world: World) -> dict[str, Any]:
    """The contract versions and names, the time step and the car of a dataset's metadata."""
    return {
        "observation_version": OBSERVATION_VERSION,
        "observation_names": list(OBSERVATION_NAMES),
        "action_version": ACTION_VERSION,
        "action_names": list(ACTION_NAMES),
        "physics_version": PHYSICS_VERSION,
        "dt": world.dt,
        "car_params": asdict(world.params),
    }


def record_driver(
    track: Track | Sequence[Track],
    make_policy: Callable[[World], Policy],
    teacher: dict[str, Any],
    *,
    start_fractions: tuple[float, ...],
    lateral_offsets: tuple[float, ...],
    random_starts: int,
    seed: int,
    target_laps: int = 2,
    random_lateral_m: float = RANDOM_START_LATERAL,
    random_heading_rad: float = RANDOM_START_HEADING,
    random_overspeed_mps: float | None = None,
    random_cut_s: float | None = None,
) -> DemoDataset:
    """Let a teacher drive and keep what it saw and did, on one training road or several.

    ``make_policy(world)`` gives the teacher's driver for one world (the scripted expert needs
    the world it drives in, a network ignores it); ``teacher`` describes it in the metadata and
    must have a ``kind``.

    1. Refuse a road that is not a training road, or a road given twice (rule 7,
       :func:`training_roads`), and fewer starts than roads.
    2. Number the starts: the exam-like ones 0 .. S_e - 1 (every fraction x offset, offsets in
       the outer loop), then ``random_starts`` random ones S_e, S_e + 1, ...
    3. For road r of K: group "exam", the exam-like starts k with k mod K = r, at their
       fractions of road r's length (at rest, along the road), one world. Group "random", the
       random starts j with j mod K = r: arc length uniform on the lap, sideways uniform on
       ±``random_lateral_m`` (default 1 m), heading offset on ±``random_heading_rad`` (default
       0.1 rad; ADR-050), drawn from the ``starts`` stream of ``make_rng(seed)``, which every road
       draws from in turn; one world. Each world has road r's rules for ``target_laps``.
       With ``random_overspeed_mps`` X the random cars do not start at rest but up to X m/s
       above the expert's plan (module docstring, "Recovery drives"): one more draw per car,
       after the road's other draws.
    4. Drive every group with its own driver (``run_episode``) and cut its frames out
       (:func:`frames_from_recording`). With ``random_cut_s`` T the random cars drive at most
       round(T / dt) steps. Episodes and rows are put in start order.
    5. One road: dataset v1, exactly as before L5.1b. Several: dataset v2 (module docstring).

    The metadata has no ``created_at`` or provenance: :func:`save_dataset` adds them, so two
    recordings with the same arguments are identical.
    """
    roads = training_roads(track)
    if random_starts < 0:
        raise ValueError(f"random_starts must be 0 or more, got {random_starts}")
    if not (random_lateral_m >= 0.0 and random_heading_rad >= 0.0):
        raise ValueError("the random starts' sideways and heading ranges must be 0 or more")
    if random_overspeed_mps is not None and not 0.0 <= random_overspeed_mps < np.inf:
        raise ValueError(f"the extra start speed must be 0 or more, got {random_overspeed_mps}")
    if random_cut_s is not None and not DT <= random_cut_s < np.inf:
        raise ValueError(f"the cut must keep at least one step ({DT:.3f} s), got {random_cut_s}")
    if random_starts == 0 and (random_overspeed_mps is not None or random_cut_s is not None):
        raise ValueError("the extra start speed and the cut need random starts")
    k_roads = len(roads)
    n_exam = len(start_fractions) * len(lateral_offsets)
    if n_exam == 0 and random_starts == 0:
        raise ValueError("no starts: give start fractions and offsets, or random starts")
    if max(n_exam, random_starts) < k_roads:
        raise ValueError(
            f"{k_roads} roads but only {n_exam} exam-like and {random_starts} random starts: "
            "every road needs at least one start"
        )
    configs = [WorldConfig.for_track(road, target_laps) for road in roads]
    starts = child_rng(make_rng(seed), "starts") if random_starts else None
    groups: list[tuple[str, int, World, NDArray[np.int64]]] = []
    for r, (road, config) in enumerate(zip(roads, configs, strict=True)):
        mine = np.arange(r, n_exam, k_roads, dtype=np.int64)
        if len(mine):
            s0, lateral = exam_like_starts(road.length, start_fractions, lateral_offsets)
            world = World(road, config)
            world.reset(s0=s0[mine], lateral=lateral[mine])
            groups.append(("exam", r, world, mine))
        mine = np.arange(r, random_starts, k_roads, dtype=np.int64)
        if len(mine):
            world = World(road, config)
            world.reset(
                n=len(mine),
                rng=starts,
                random_s0=True,
                lateral_jitter=random_lateral_m,
                heading_jitter=random_heading_rad,
            )
            if random_overspeed_mps is not None:
                _start_too_fast(world, starts, random_overspeed_mps)
            groups.append(("random", r, world, n_exam + mine))

    several = k_roads > 1
    rows: list[dict[str, np.ndarray]] = []
    episodes: list[dict[str, Any]] = []
    for kind, r, world, numbers in groups:
        random = kind == "random"
        recording = run_episode(
            world,
            make_policy(world),
            seed=seed if random else None,
            max_steps=round(random_cut_s / world.dt) if random and random_cut_s else None,
        )
        rows.append(_cut(recording, numbers))
        road = roads[r].name if several else None
        for car, n in enumerate(driven_steps(recording)):
            episodes.append(_episode(numbers[car], kind, recording, car, n, road))
    episodes.sort(key=lambda e: e["index"])
    arrays = _in_episode_order(rows)
    frames = int(arrays["observation"].shape[0])
    named = roads_meta(roads, configs)
    recovery = {"random_overspeed_mps": random_overspeed_mps, "random_cut_s": random_cut_s}
    meta = {
        "dataset_version": named.pop("dataset_version"),
        "teacher": teacher,
        **named,
        "starts": {
            "start_fractions": list(start_fractions),
            "lateral_offsets": list(lateral_offsets),
            "random_starts": random_starts,
            "seed": seed,
            "random_lateral_m": random_lateral_m,
            "random_heading_rad": random_heading_rad,
            **{key: value for key, value in recovery.items() if value is not None},
        },
        "episodes": episodes,
        "demo_frames": frames,
        "env_steps": frames,  # car-steps driven while recording: one per frame
        "straight_share": straight_share(arrays["label"]),
        **contracts_meta(groups[0][2]),
    }
    return DemoDataset(meta=meta, **arrays)


def record_expert(
    track: Track | Sequence[Track],
    *,
    start_fractions: tuple[float, ...],
    lateral_offsets: tuple[float, ...],
    random_starts: int,
    seed: int,
    target_laps: int = 2,
    params: ExpertParams = DEFAULT_EXPERT,
    random_lateral_m: float = RANDOM_START_LATERAL,
    random_heading_rad: float = RANDOM_START_HEADING,
    random_overspeed_mps: float | None = None,
    random_cut_s: float | None = None,
) -> DemoDataset:
    """Let a scripted expert drive and keep what it saw and did, on one training road or
    several (:func:`record_driver`). ``params`` says which expert (``env/experts.py: EXPERTS``);
    its name is the dataset's teacher kind."""
    return record_driver(
        track,
        lambda world: make_expert(world, params),
        {"kind": expert_kind(params), "params": asdict(params)},
        start_fractions=start_fractions,
        lateral_offsets=lateral_offsets,
        random_starts=random_starts,
        seed=seed,
        target_laps=target_laps,
        random_lateral_m=random_lateral_m,
        random_heading_rad=random_heading_rad,
        random_overspeed_mps=random_overspeed_mps,
        random_cut_s=random_cut_s,
    )


class DemoRecorder:
    """Collects the frames of a drive that someone else is steering, one step at a time.

    Used by the live session for keyboard demonstrations (task 6.1b, ADR-051). The session calls
    :meth:`begin_episode` at step 0 of a drive (with the start the world used), :meth:`add` once
    per physics step in which the car is still running, just before the world moves (the
    observation o_t the car saw and the action a_t it was given, clipped to [-1, 1]), and
    :meth:`end_episode` when the drive ends or is cut short. Rows therefore follow the dataset
    rule of ADR-044: one per step in which the car was driving. Example: a first drive that
    crashes after 3 steps and a second that is stopped after 5 give F = 3 + 5 = 8.

    The recorder computes nothing about driving; it stores what it is given, so the dataset is
    exactly what the session did.
    """

    def __init__(
        self,
        track: Track,
        config: WorldConfig,
        dt: float,
        car_params: Any,
        *,
        seed: int | None = None,
        teacher_params: dict[str, Any] | None = None,
    ) -> None:
        if track.split != "train":
            raise ValueError(
                f"{track.name!r} is a held-out track; demonstrations may only use training tracks "
                "(EXPERIMENT_PROTOCOL rule 7)"
            )
        self.track, self.config, self.dt = track, config, dt
        self.car_params, self.seed = car_params, seed
        # How the person drove, beyond "keyboard": empty for the plain keys, as always (ADR-125).
        self.teacher_params: dict[str, Any] = dict(teacher_params or {})
        self._chunks: dict[str, list[np.ndarray]] = {name: [] for name in _ARRAY_FIELDS}
        self._episodes: list[dict[str, Any]] = []
        self._open: dict[str, Any] | None = None
        self._rows: list[tuple[np.ndarray, np.ndarray, float, float, float, float]] = []

    @property
    def is_open(self) -> bool:
        """True while an episode is being recorded."""
        return self._open is not None

    @property
    def n_frames(self) -> int:
        """Frames recorded so far, the open episode's included."""
        return sum(e["frames"] for e in self._episodes) + len(self._rows)

    @property
    def n_episodes(self) -> int:
        """Episodes with at least one frame, the open one included."""
        return len(self._episodes) + (1 if self._rows else 0)

    def begin_episode(self, start: dict[str, np.ndarray]) -> None:
        """Open an episode for car 0 at the world's start (``World.start``): s0, lateral,
        heading_offset and speed arrays. Refused while one is open."""
        if self._open is not None:
            raise RuntimeError("an episode is already open")
        self._open = {
            "start_s0_m": float(start["s0"][0]),
            "start_lateral_m": float(start["lateral"][0]),
            "start_heading_offset_rad": float(start["heading_offset"][0]),
            "start_speed_mps": float(start["speed"][0]),
        }
        self._rows = []

    def add(
        self, observation: Array, action: Array, x: float, y: float, psi: float, v: float
    ) -> None:
        """One frame: the observation (7,), the action given (clipped to [-1, 1] here, as the
        world does) and the car's pose for drawing."""
        if self._open is None:
            raise RuntimeError("no episode is open")
        clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._rows.append((np.array(observation, dtype=np.float64), clipped, x, y, psi, v))

    def end_episode(self, status: str) -> None:
        """Close the open episode with its outcome (``crashed``, ``finished``, ``stalled``,
        ``timeout`` or, for a drive cut short, ``stopped``). An episode with no frames is
        dropped. Does nothing when none is open."""
        if self._open is None:
            return
        rows, start = self._rows, self._open
        self._open, self._rows = None, []
        if not rows:
            return
        index = len(self._episodes)
        n = len(rows)
        self._chunks["observation"].append(np.stack([r[0] for r in rows]))
        self._chunks["label"].append(np.stack([r[1] for r in rows]))
        self._chunks["episode"].append(np.full(n, index, dtype=np.int64))
        self._chunks["step"].append(np.arange(n, dtype=np.int64))
        for k, name in enumerate(("x", "y", "psi", "v"), start=2):
            self._chunks[name].append(np.array([r[k] for r in rows], dtype=np.float64))
        self._episodes.append(
            {"index": index, "start_kind": "live", **start, "status": status, "frames": n}
        )

    def to_dataset(self) -> DemoDataset:
        """The recorded frames as dataset v1 (teacher ``keyboard``). Episodes must be closed."""
        if self._open is not None:
            raise RuntimeError("close the open episode first")
        if not self._episodes:
            raise ValueError("nothing recorded: there are no frames")
        arrays = {name: np.concatenate(chunks) for name, chunks in self._chunks.items()}
        frames = int(arrays["observation"].shape[0])
        meta = {
            "dataset_version": DATASET_VERSION,
            "teacher": {"kind": "keyboard", "params": dict(self.teacher_params)},
            "track": self.track.name,
            "track_split": self.track.split,
            "starts": {"kind": "live", "seed": self.seed},
            "episodes": self._episodes,
            "demo_frames": frames,
            "env_steps": frames,
            "straight_share": straight_share(arrays["label"]),
            "observation_version": OBSERVATION_VERSION,
            "observation_names": list(OBSERVATION_NAMES),
            "action_version": ACTION_VERSION,
            "action_names": list(ACTION_NAMES),
            "physics_version": PHYSICS_VERSION,
            "dt": self.dt,
            "world_config": asdict(self.config),
            "car_params": asdict(self.car_params),
        }
        return DemoDataset(meta=meta, **arrays)


LIVE_TEACHER = "live"  # the teacher kind of every drive saved from the live view (ADR-115)


def live_dataset(
    world: World,
    drives: Sequence[tuple[int, dict[str, np.ndarray]]],
    driver: dict[str, Any],
    *,
    seed: int | None = None,
) -> DemoDataset:
    """The drives a live session remembers as dataset v1, teacher ``live`` (limitation L1.8).

    ``drives`` lists (car, arrays) for the cars to keep, one episode each in this order. A car's
    arrays hold its running steps 0 .. n_i - 1: ``observation`` (n_i, 7), ``label`` (n_i, 2) the
    clipped actions it drove with, and ``x``, ``y``, ``psi``, ``v``. ``world`` is the world they
    drove in: it gives each car's start and outcome (``stopped`` for a car still driving), and the
    road, which must be a training road (rule 7). ``driver`` describes who drove
    (``teacher.params``, with its name under ``driver``); ``seed`` is the scenario's.

    Example: car 0 crashed after 3 steps, car 1 is still driving after 5: episodes of 3
    (``crashed``) and 5 (``stopped``) frames, F = 8.
    """
    (road,) = training_roads(world.track)
    episodes: list[dict[str, Any]] = []
    parts: dict[str, list[np.ndarray]] = {name: [] for name in _ARRAY_FIELDS}
    for index, (car, arrays) in enumerate(drives):
        n = len(arrays["observation"])
        for name in _FLOAT_FIELDS:
            parts[name].append(arrays[name])
        parts["episode"].append(np.full(n, index, dtype=np.int64))
        parts["step"].append(np.arange(n, dtype=np.int64))
        status = Status(int(world.status[car]))
        episodes.append(
            {
                "index": index,
                "start_kind": "live",
                "start_s0_m": float(world.start["s0"][car]),
                "start_lateral_m": float(world.start["lateral"][car]),
                "start_heading_offset_rad": float(world.start["heading_offset"][car]),
                "start_speed_mps": float(world.start["speed"][car]),
                "status": "stopped" if status == Status.RUNNING else status.name.lower(),
                "frames": n,
            }
        )
    frames = sum(e["frames"] for e in episodes)
    if frames == 0:
        raise ValueError("nothing driven yet: there are no frames")
    rows = {name: np.concatenate(chunks) for name, chunks in parts.items()}
    meta = {
        "teacher": {"kind": LIVE_TEACHER, "params": driver},
        **roads_meta((road,), [world.config]),
        "starts": {"kind": "live", "seed": seed},
        "episodes": episodes,
        "demo_frames": frames,
        "env_steps": frames,
        "straight_share": straight_share(rows["label"]),
        **contracts_meta(world),
    }
    return DemoDataset(meta=meta, **rows)


def record_expert_from_starts(
    track: Track | Sequence[Track],
    source: DemoDataset,
    *,
    match_frames: bool,
    target_laps: int = 2,
    params: ExpertParams = DEFAULT_EXPERT,
) -> DemoDataset:
    """Let the scripted expert drive from the starts another dataset used (task 6.7, ADR-052).

    Episode i of ``source`` has a start pose (arc length, sideways offset, heading offset, speed)
    and a road. The expert drives from that same pose on that road, each road's episodes as one
    batch, and its frames are cut out by :func:`frames_from_recording`. With ``match_frames``
    only its first n_i frames of episode i are kept, n_i being the number of frames of
    ``source``'s episode i, so the two datasets have the same starts and the same size. Example:
    source episodes of 3 and 5 frames give the expert's first 3 and first 5 frames, F = 8 in
    both. They are the expert's own states, not the source teacher's. An episode cut short that
    way has status ``truncated``; without ``match_frames`` every drive runs to its own end.
    ``track`` must be the source's roads, in its order (one for a v1 source); roads that are not
    training roads are refused (rule 7). A source on several roads gives a dataset v2
    (limitation L5.1b, ADR-108).
    """
    roads = training_roads(track)
    names = [road.name for road in roads]
    theirs = dataset_roads(source.meta)
    if names != theirs:
        wanted = theirs[0] if len(theirs) == 1 else theirs
        got = names[0] if len(names) == 1 else names
        raise ValueError(f"the source dataset was recorded on {wanted!r}, not {got!r}")
    episodes = source.meta["episodes"]
    if not episodes:
        raise ValueError("the source dataset has no episodes")
    road_of = [names.index(name) for name in episode_roads(source.meta)]
    configs = [WorldConfig.for_track(road, target_laps) for road in roads]
    several = len(roads) > 1
    rows: list[dict[str, np.ndarray]] = []
    records: list[dict[str, Any]] = []
    first_world: World | None = None
    for r, (road, config) in enumerate(zip(roads, configs, strict=True)):
        mine = np.array([i for i, at in enumerate(road_of) if at == r], dtype=np.int64)
        if not len(mine):
            continue
        world = World(road, config)
        first_world = first_world or world
        ours = [episodes[i] for i in mine]
        world.reset(
            s0=[e["start_s0_m"] for e in ours],
            lateral=[e["start_lateral_m"] for e in ours],
            heading_offset=[e["start_heading_offset_rad"] for e in ours],
            speed=[e["start_speed_mps"] for e in ours],
        )
        recording = run_episode(world, make_expert(world, params), seed=None)
        arrays = _cut(recording, mine)
        own = driven_steps(recording)
        if match_frames:
            limit = np.array([e["frames"] for e in episodes], dtype=np.int64)
            arrays = {k: v[arrays["step"] < limit[arrays["episode"]]] for k, v in arrays.items()}
        kept = np.bincount(arrays["episode"], minlength=len(episodes))
        rows.append(arrays)
        for car, i in enumerate(mine):
            record = _episode(
                i, "from_dataset", recording, car, kept[i], names[r] if several else None
            )
            record["source_index"] = episodes[i]["index"]
            if match_frames and kept[i] < own[car]:
                record["status"] = "truncated"
            records.append(record)
    assert first_world is not None
    records.sort(key=lambda e: e["index"])
    arrays = _in_episode_order(rows)
    frames = int(arrays["observation"].shape[0])
    named = roads_meta(roads, configs)
    meta = {
        "dataset_version": named.pop("dataset_version"),
        "teacher": {"kind": expert_kind(params), "params": asdict(params)},
        **named,
        "starts": {
            "kind": "from_dataset",
            "source_dataset": source.meta.get("dataset_id"),
            "match_frames": match_frames,
        },
        "episodes": records,
        "demo_frames": frames,
        "env_steps": frames,
        "straight_share": straight_share(arrays["label"]),
        **contracts_meta(first_world),
    }
    return DemoDataset(meta=meta, **arrays)


RELABELLED_TEACHER = "relabelled"  # someone else's states, a scripted expert's answers (ADR-121)
SAME_OBSERVATION = 1e-9  # how far a recomputed reading may be from the stored one: rounding only
_RELABEL_BATCH = 1000  # frames asked about at once, to keep the arrays small


def relabel_dataset(
    track: Track | Sequence[Track],
    source: DemoDataset,
    params: ExpertParams = DEFAULT_EXPERT,
) -> DemoDataset:
    """Ask a scripted expert what it would do in every state of a recorded dataset
    (limitation L6.7, ADR-121). It is one round of DAgger with ``source``'s driver at the wheel.

    1. ``track`` must be the source's roads, in its order; all must be training roads (rule 7).
    2. For every road, put one car at the pose of every frame recorded there (:meth:`World.place`).
    3. Compute what each car sees. If any reading differs from the stored one by more than
       ``SAME_OBSERVATION``, refuse: the dataset was recorded with another road, car or sensor, and
       the expert would be answering about other moments than the network learns from.
    4. The expert's (steer, throttle) there, limited to [-1, 1], becomes the frame's label. States,
       episodes and steps stay as they are.

    Example: a person takes a bend at 18.7 m/s with the accelerator down, label (-1, +1). The
    expert plans 12.7 m/s there, so its throttle is 0.5 x (12.7 - 18.7) = -3, limited to -1. The
    frame keeps its state and gets the expert's answer, full braking.

    The teacher is ``{kind: "relabelled", labeller, params, driver}``: which expert answered, and
    the source's teacher, who drove (of a relabelled source: its driver). ``teacher_queries``
    equals the number of frames.
    """
    roads = training_roads(track, "relabelling")
    names, theirs = [road.name for road in roads], dataset_roads(source.meta)
    if names != theirs:
        raise ValueError(f"the source dataset was recorded on {theirs!r}, not {names!r}")
    road_of = np.array([names.index(name) for name in episode_roads(source.meta)], dtype=np.int64)
    label = np.empty_like(source.label)
    for r, road in enumerate(roads):
        world = World(road, WorldConfig.for_track(road))
        expert, segments = make_expert(world, params), edge_grid(road)
        mine = np.flatnonzero(road_of[source.episode] == r)
        for rows in np.array_split(mine, max(1, -(-len(mine) // _RELABEL_BATCH))):
            if not len(rows):
                continue
            world.place(source.x[rows], source.y[rows], source.psi[rows], source.v[rows])
            off = np.abs(observe(world, segments) - source.observation[rows]).max()
            if not off <= SAME_OBSERVATION:
                raise ValueError(
                    f"the sensor readings recomputed on {road.name!r} differ from the stored ones "
                    f"by up to {off:.3g}: the dataset was recorded with another road, car or sensor"
                )
            label[rows] = np.clip(expert.label(), -1.0, 1.0)
    drove = source.meta["teacher"]
    meta = {
        **{k: v for k, v in source.meta.items() if k not in _OF_ONE_FOLDER},
        "teacher": {
            "kind": RELABELLED_TEACHER,
            "labeller": expert_kind(params),
            "params": asdict(params),
            "driver": drove["driver"] if drove["kind"] == RELABELLED_TEACHER else drove,
        },
        "relabelled_from": source.meta.get("dataset_id"),
        "teacher_queries": source.n_frames,
        "straight_share": straight_share(label),
    }
    arrays = {name: getattr(source, name) for name in _ARRAY_FIELDS if name != "label"}
    return DemoDataset(meta=meta, label=label, **arrays)


# What ``save_dataset`` and the commands write about one folder: a copy must not inherit it.
_OF_ONE_FOLDER = (
    "dataset_id",
    "tag",
    "created_at",
    "neurodrive_version",
    "git_commit",
    "git_dirty",
    "merged_from",
)

_SAME_IN_ALL = (
    "observation_version",
    "action_version",
    "physics_version",
    "dt",
    "car_params",
)


def merge_datasets(datasets: list[DemoDataset]) -> DemoDataset:
    """Join several datasets of one teacher into one (task 6.7, ADR-052; several roads since
    limitation L5.1b, ADR-108).

    1. Refuse fewer than one dataset, a mix of teachers, datasets that differ in contract
       versions, time step or car parameters, or that give one road different world rules.
    2. Put their rows one after the other, renumbering episodes 0 .. k - 1 in order. Every episode
       keeps ``source_dataset`` (the source's id) and ``source_index`` (its number there).
    3. ``demo_frames`` and ``env_steps`` are the sums, ``straight_share`` is recomputed.
    4. The roads are every source's roads, in order of first appearance. On one road the result
       is a dataset v1, as before; on several a dataset v2 in which every episode keeps its road.

    Example: datasets of 3 + 5 frames (two episodes) and 4 frames (one episode) give 12 frames
    and episodes 0, 1, 2 with 3, 5 and 4 frames; if the first is on road A and the second on B,
    the result lists roads [A, B] and episodes 0 and 1 on A, 2 on B.
    """
    if not datasets:
        raise ValueError("nothing to merge: give at least one dataset")
    first = datasets[0].meta
    rules: dict[str, dict[str, Any]] = {}
    for d in datasets:
        if d.meta["teacher"] != first["teacher"]:
            raise ValueError(
                f"cannot merge different teachers: {first['teacher']['kind']!r} and "
                f"{d.meta['teacher']['kind']!r}"
            )
        for key in _SAME_IN_ALL:
            if d.meta.get(key) != first.get(key):
                raise ValueError(f"cannot merge datasets that differ in {key!r}")
        if d.meta.get("track_split") != first.get("track_split"):
            raise ValueError("cannot merge datasets that differ in 'track_split'")
        for road, config in world_configs(d.meta).items():
            if rules.setdefault(road, config) != config:
                raise ValueError(f"cannot merge datasets that differ in 'world_config' on {road!r}")
    several = len(rules) > 1
    episodes: list[dict[str, Any]] = []
    parts: dict[str, list[np.ndarray]] = {name: [] for name in _ARRAY_FIELDS}
    for d in datasets:
        offset = len(episodes)
        for e, road in zip(d.meta["episodes"], episode_roads(d.meta), strict=True):
            episodes.append(
                {
                    **e,
                    **({"track": road} if several else {}),
                    "index": offset + e["index"],
                    "source_dataset": d.meta.get("dataset_id"),
                    "source_index": e["index"],
                }
            )
        for name in _ARRAY_FIELDS:
            values = getattr(d, name)
            parts[name].append(values + offset if name == "episode" else values)
    arrays = {name: np.concatenate(chunks) for name, chunks in parts.items()}
    frames = int(arrays["observation"].shape[0])
    if several:
        named = {
            "dataset_version": DATASET_V2,
            "tracks": list(rules),
            "world_configs": rules,
        }
    else:
        road = next(iter(rules))
        named = {
            "dataset_version": DATASET_VERSION,
            "track": road,
            "world_config": rules[road],
        }
    meta = {
        "teacher": first["teacher"],
        **named,
        **{key: first[key] for key in _SAME_IN_ALL},
        "track_split": first["track_split"],
        "starts": {"kind": "merged", "sources": [d.meta.get("dataset_id") for d in datasets]},
        "episodes": episodes,
        "demo_frames": frames,
        "env_steps": frames,
        "straight_share": straight_share(arrays["label"]),
        "observation_names": first["observation_names"],
        "action_names": first["action_names"],
    }
    return DemoDataset(meta=meta, **arrays)


def save_dataset(
    dataset: DemoDataset,
    out_dir: str | Path,
    tag: str = "default",
    provenance: dict[str, Any] | None = None,
    when: datetime | None = None,
) -> Path:
    """Save ``dataset`` as a new folder ``<out_dir>/<YYYYMMDD-HHMMSS>-<teacher>-<tag>/``.

    Adds ``dataset_id`` (the folder name), ``tag``, ``created_at`` (UTC), the NeuroDrive version
    and ``provenance`` (for example the git commit, given by the caller: it is found in
    ``experiment/store.py``, which ``learn/`` may not import) to the metadata. An existing
    folder name gets ``-2``, ``-3``, ... appended, as run folders do.
    """
    if not _NAME.match(tag):
        raise ValueError(f"tag must be letters, digits, '_' or '-', got {tag!r}")
    when = when or datetime.now(UTC)
    base = Path(out_dir) / f"{when:%Y%m%d-%H%M%S}-{dataset.meta['teacher']['kind']}-{tag}"
    path, n = base, 1
    while path.exists():
        n += 1
        path = base.with_name(f"{base.name}-{n}")
    dataset.meta.update(
        {
            "dataset_id": path.name,
            "tag": tag,
            "created_at": when.isoformat(timespec="seconds"),
            "neurodrive_version": neurodrive.__version__,
            **(provenance or {}),
        }
    )
    return dataset.save(path)


def _is_dataset_folder(path: Path) -> bool:
    return (path / META_FILE).is_file() and (path / DATASET_FILE).is_file()


def find_dataset(datasets_dir: str | Path, name: str) -> Path:
    """The dataset folder ``name`` refers to in ``datasets_dir``.

    1. If a dataset folder is called exactly ``name``, that is the one (a dataset id).
    2. Otherwise ``name`` is a selector ``<teacher>-<tag>``: among the folders named
       ``<YYYYMMDD-HHMMSS>-<teacher>-<tag>``, or with ``-2``, ``-3``, ... after it (two recordings
       in the same second), the newest one: latest time first, then highest suffix.
    3. Nothing matches: ``FileNotFoundError`` listing the datasets that are there.

    Example: ``expert-default`` with folders ``20261104-084617-expert-default`` and
    ``20261105-090000-expert-default`` gives the second.
    """
    if not _NAME.match(name):
        raise ValueError(f"a dataset name must be letters, digits, '_' or '-', got {name!r}")
    folder = Path(datasets_dir)
    exact = folder / name
    if _is_dataset_folder(exact):
        return exact
    pattern = re.compile(rf"^(\d{{8}}-\d{{6}})-{re.escape(name)}(?:-(\d+))?$")
    found: list[tuple[str, int, Path]] = []
    present: list[str] = []
    if folder.is_dir():
        for path in folder.iterdir():
            if not _is_dataset_folder(path):
                continue
            present.append(path.name)
            match = pattern.match(path.name)
            if match:
                found.append((match.group(1), int(match.group(2) or 1), path))
    if not found:
        listed = ", ".join(sorted(present)) or "none"
        raise FileNotFoundError(
            f"no dataset {name!r} in {folder.name}/ (a dataset id, or <teacher>-<tag> for the "
            f"newest such dataset); datasets there: {listed}"
        )
    return max(found)[2]


def dataset_sha256(folder: str | Path) -> str:
    """The SHA-256 checksum of ``dataset.npz`` in ``folder``, as 64 hexadecimal digits.

    Any change to any frame changes it, so it tells whether a dataset is still the one a run
    learned from.
    """
    digest = hashlib.sha256()
    with open(Path(folder) / DATASET_FILE, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
