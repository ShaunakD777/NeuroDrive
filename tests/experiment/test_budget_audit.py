"""The budget audit (task 8.2, ADR-070): every driving learner's metrics lines against an
independent count of what it spent.

The ledger (ARCHITECTURE §6.12): an **environment step** is one step of one car the learner's
own network drove while training (a car still running at the start of the step); a
**demonstration frame** is one step the teacher drove and labelled, counted once when the dataset
is first read; a **teacher query** is one label the teacher gave on a state the learner reached;
**training time** leaves exams and the database mirror out.

Each test trains a small run through the real runner and counts again by another route:
random search, the GA, ES (task 9A.2) and NEAT (task 9B.4a) by re-driving every network they
scored *alone* through
``run_episode`` (not their batched evaluation loop) and adding up each car's driven steps;
imitation by the rows of the dataset file; DAgger by the frames per round of the dataset it saved;
REINFORCE, the actor-critic and PPO (task 10.7b) by counting, at every step of their training
world, the cars still running when it starts (their draws are random, so they are counted where
they drive rather than re-driven), and by the episode lengths of ``extra/episodes.jsonl``.
"""

import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from neurodrive.env.episode import run_episode
from neurodrive.env.policies import network_policy
from neurodrive.env.track import Track
from neurodrive.env.world import World, WorldConfig
from neurodrive.experiment.config import parse_config
from neurodrive.experiment.runner import (
    train_dagger_run,
    train_es_run,
    train_ga_run,
    train_imitation_run,
    train_neat_run,
    train_random_search_run,
    train_rl_run,
)
from neurodrive.experiment.store import RunStore
from neurodrive.learn.evolution import es as es_module
from neurodrive.learn.evolution import ga as ga_module
from neurodrive.learn.evolution import random_search as rs_module
from neurodrive.learn.evolution.neat import learner as neat_module
from neurodrive.learn.rl.rollout import TrackEnv
from neurodrive.learn.supervised.demos import driven_steps, record_expert, save_dataset

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[2]
TRACKS = REPO / "tracks"
WHEN = datetime(2026, 12, 7, 12, 0, 0, tzinfo=UTC)
TOTALS = ("env_steps_total", "demo_frames_total", "teacher_queries_total", "wall_clock_s")


def increments(store: RunStore, field: str) -> list[float]:
    """What each unit added to ``field``, from the run folder's metrics lines."""
    totals = [0, *(line[field] for line in store.read_metrics())]
    return [b - a for a, b in zip(totals, totals[1:], strict=False)]


def check_lines(store: RunStore) -> None:
    """Every line has all four totals; none decreases."""
    lines = store.read_metrics()
    assert lines, "the run wrote no metrics line"
    for field in TOTALS:
        assert all(field in line for line in lines), f"a line has no {field}"
        assert all(d >= 0 for d in increments(store, field)), f"{field} decreases"


def drive_alone(network, roads: rs_module.Roads, settings: rs_module.RandomSearchSettings) -> int:
    """Car-steps ``network`` drives from every start of ``settings``, in a world of its own. The
    learners hand their roads over as a tuple (L5.1a); these audits use one road."""
    (track,) = rs_module.as_roads(roads)
    s0, lateral = settings.starts(track.length)
    world = World(track, WorldConfig.for_track(track, settings.target_laps))
    world.reset(s0=s0, lateral=lateral)
    return int(driven_steps(run_episode(world, network_policy(network))).sum())


@pytest.fixture
def recount(monkeypatch) -> list[int]:
    """Wrap the batched evaluation that random search, the GA and ES use: for every call (one per
    unit), re-drive each of its networks alone and keep the total car-steps."""
    counted: list[int] = []
    real = rs_module.evaluate

    def counting(networks, track, settings):
        counted.append(sum(drive_alone(n, track, settings) for n in networks))
        return real(networks, track, settings)

    monkeypatch.setattr(rs_module, "evaluate", counting)
    monkeypatch.setattr(ga_module, "evaluate", counting)
    monkeypatch.setattr(es_module, "evaluate", counting)
    return counted


def test_random_search_reports_the_car_steps_its_candidates_drove(recount, tmp_path):
    """Exams on, so the training clock can be checked against the real time too."""
    config = parse_config(
        {
            "method": "random_search",
            "tag": "audit",
            "search": {"candidates_per_unit": 4},
            "fitness": {"start_fractions": [0.0, 0.5], "lateral_offsets": [0.0]},
            "budget": {"units": 2},
            "exams": True,
        }
    )
    t0 = time.perf_counter()
    store = train_random_search_run(config, tmp_path).store
    elapsed = time.perf_counter() - t0
    check_lines(store)
    assert len(recount) == 2 and all(n > 0 for n in recount)
    assert increments(store, "env_steps_total") == recount
    assert increments(store, "demo_frames_total") == [0, 0]
    assert increments(store, "teacher_queries_total") == [0, 0]
    # Training time leaves the exams out: together they fit inside the real time.
    exam_s = store.read_meta()["exam_wall_clock_s"]
    assert exam_s > 0 and store.read_metrics()[-1]["wall_clock_s"] + exam_s <= elapsed


def test_the_ga_reports_the_car_steps_of_every_network_elites_included(recount, tmp_path):
    config = parse_config(
        {
            "method": "ga",
            "tag": "audit",
            "population": {"size": 5, "elite": 1},
            "variation": {"mutation_rate": 0.1, "mutation_strength": 0.2},
            "fitness": {"start_fractions": [0.0, 0.5], "lateral_offsets": [0.0]},
            "budget": {"units": 3},
            "exams": False,
        }
    )
    store = train_ga_run(config, tmp_path).store
    check_lines(store)
    assert len(recount) == 3 and all(n > 0 for n in recount)
    assert increments(store, "env_steps_total") == recount
    assert increments(store, "demo_frames_total") == [0, 0, 0]
    assert increments(store, "teacher_queries_total") == [0, 0, 0]


def test_es_reports_the_car_steps_of_the_centre_and_every_nudge(recount, tmp_path, monkeypatch):
    """ES scores N + 1 networks per generation: the centre (row 0) and its N nudges."""
    config = parse_config(
        {
            "method": "es",
            "tag": "audit",
            "es": {"population": 4, "sigma": 0.2},
            "fitness": {"start_fractions": [0.0, 0.5], "lateral_offsets": [0.0]},
            "budget": {"units": 3},
            "exams": False,
        }
    )
    networks: list[int] = []
    counting = es_module.evaluate  # the recount wrapper; also note how many networks it scored

    def noting(nets, track, settings):
        networks.append(len(nets))
        return counting(nets, track, settings)

    monkeypatch.setattr(es_module, "evaluate", noting)
    store = train_es_run(config, tmp_path).store
    check_lines(store)
    assert networks == [5, 5, 5]  # the centre and 4 nudges, every generation
    assert len(recount) == 3 and all(n > 0 for n in recount)
    assert increments(store, "env_steps_total") == recount
    assert increments(store, "demo_frames_total") == [0, 0, 0]
    assert increments(store, "teacher_queries_total") == [0, 0, 0]


def test_neat_reports_the_car_steps_of_every_genome_the_kept_ones_included(tmp_path, monkeypatch):
    """NEAT scores all N genomes of a generation, the unchanged copies (elites) included; its
    networks are DAGs, re-driven alone through ``DagPolicy``."""
    config = parse_config(
        {
            "method": "neat",
            "tag": "audit",
            "population": {"size": 5},
            "mutation": {"add_node_rate": 0.5, "add_connection_rate": 0.5},
            "fitness": {"start_fractions": [0.0, 0.5], "lateral_offsets": [0.0]},
            "budget": {"units": 3},
            "exams": False,
        }
    )
    counted: list[int] = []
    networks: list[int] = []
    real = neat_module.evaluate_dag_networks

    def counting(nets, track, settings):
        networks.append(len(nets))
        counted.append(sum(drive_alone(n, track, settings) for n in nets))
        return real(nets, track, settings)

    monkeypatch.setattr(neat_module, "evaluate_dag_networks", counting)
    store = train_neat_run(config, tmp_path).store
    check_lines(store)
    assert networks == [5, 5, 5]
    assert len(counted) == 3 and all(n > 0 for n in counted)
    assert increments(store, "env_steps_total") == counted
    assert increments(store, "demo_frames_total") == [0, 0, 0]
    assert increments(store, "teacher_queries_total") == [0, 0, 0]


@pytest.mark.parametrize("method", ["reinforce", "actor_critic", "ppo"])
def test_rl_reports_the_car_steps_of_every_running_car(method, tmp_path, monkeypatch):
    """An RL update's environment steps are the steps of the cars still running in its rollout:
    counted at the world's every step, and equal to the sum of the episodes' lengths."""
    config = parse_config(
        {
            "method": method,
            "tag": "audit",
            "environment": {"cars": 4, "target_laps": 1},
            "budget": {"units": 3},
            "exams": False,
        }
    )
    counted: list[int] = []
    real = TrackEnv.step

    def counting(self, actions, rng=None):
        if not counted or self._starting:  # a reset since the last step: a new rollout
            counted.append(0)
            self._starting = False
        counted[-1] += int(self.running.sum())
        return real(self, actions, rng)

    real_reset = TrackEnv.reset

    def noting_reset(self, rng=None):
        self._starting = True
        return real_reset(self, rng)

    monkeypatch.setattr(TrackEnv, "step", counting)
    monkeypatch.setattr(TrackEnv, "reset", noting_reset)
    store = train_rl_run(config, tmp_path).store
    check_lines(store)
    assert len(counted) == 3 and all(n > 0 for n in counted)
    assert increments(store, "env_steps_total") == counted
    lengths = [sum(line["lengths"]) for line in store.read_extra_lines("episodes")]
    assert lengths == counted
    assert increments(store, "demo_frames_total") == [0, 0, 0]
    assert increments(store, "teacher_queries_total") == [0, 0, 0]


@pytest.fixture(scope="module")
def recorded(tmp_path_factory) -> Path:
    """A folder with one small expert dataset: 2 exam-like starts and 2 random starts."""
    folder = tmp_path_factory.mktemp("demos")
    track = Track.from_json(TRACKS / "train_loop_01.json")
    demo = record_expert(
        track, start_fractions=(0.0, 0.5), lateral_offsets=(0.0,), random_starts=2, seed=0
    )
    save_dataset(demo, folder, tag="t", when=WHEN)
    return folder


@pytest.fixture
def datasets(recorded, tmp_path) -> Path:
    """A fresh copy per test (DAgger saves its collected frames into it)."""
    copy = tmp_path / "demos"
    shutil.copytree(recorded, copy)
    return copy


def rows(folder: Path) -> int:
    """The frame count F of the dataset in ``folder``: the rows of its observation array."""
    with np.load(folder / "dataset.npz") as data:
        return int(data["observation"].shape[0])


def test_imitation_reports_its_dataset_once_and_never_drives(datasets, tmp_path):
    config = parse_config(
        {
            "method": "imitation",
            "tag": "audit",
            "data": {"dataset": "expert-t"},
            "training": {"epochs": 3, "batch_size": 512},
            "optimizer": {"name": "adam", "learning_rate": 0.003},
            "exams": False,
        }
    )
    store = train_imitation_run(config, tmp_path / "runs", datasets_dir=datasets).store
    check_lines(store)
    (source,) = datasets.iterdir()
    f = rows(source)
    assert f > 0
    assert increments(store, "demo_frames_total") == [f, 0, 0]  # read once, used three times
    assert increments(store, "env_steps_total") == [0, 0, 0]
    assert increments(store, "teacher_queries_total") == [0, 0, 0]


def test_dagger_reports_one_step_and_one_query_per_collected_frame(datasets, tmp_path):
    config = parse_config(
        {
            "method": "dagger",
            "tag": "audit",
            "data": {"dataset": "expert-t"},
            "training": {"epochs_per_round": 2, "batch_size": 512},
            "optimizer": {"name": "adam", "learning_rate": 0.003},
            "dagger": {"rounds": 3, "random_starts": 2},
            "exams": False,
        }
    )
    (source,) = datasets.iterdir()
    result = train_dagger_run(config, tmp_path / "runs", datasets_dir=datasets)
    store = result.store
    check_lines(store)
    saved = datasets / store.read_meta()["dagger_dataset"]
    episodes = json.loads((saved / "meta.json").read_text(encoding="utf-8"))["episodes"]
    per_round = [sum(e["frames"] for e in episodes if e["round"] == r) for r in (2, 3)]
    assert all(n > 0 for n in per_round) and sum(per_round) == rows(saved)
    assert increments(store, "env_steps_total") == [0, *per_round]
    assert increments(store, "teacher_queries_total") == [0, *per_round]
    assert increments(store, "demo_frames_total") == [rows(source), 0, 0]
