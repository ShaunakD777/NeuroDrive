"""Tests for saving a live drive after it was driven (api v1.41, limitation L1.8, ADR-115).

The central checks: every saved row is the drive's own, bit for bit. The neuron with the saved
settings gives every saved action again (within ``SAME``), the expert's live drive from the exam's
starts is the dataset ``nd demo-record`` writes for them, and a car driven again from its saved
start by its saved actions meets its saved observations.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neurodrive.core.nn.init import init_population
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import child_rng, make_rng
from neurodrive.env.experts import EXPERTS
from neurodrive.env.policies import MLPPolicy, NeuronPolicy, PopulationPolicy
from neurodrive.env.sensors import edge_grid, observe
from neurodrive.env.track import Track
from neurodrive.env.world import Status, World, WorldConfig
from neurodrive.experiment.config import parse_config
from neurodrive.experiment.exam import EXAM_V1
from neurodrive.experiment.runner import (
    train_ga_run,
    train_imitation_run,
    train_random_search_run,
)
from neurodrive.experiment.store import RunStore
from neurodrive.learn.hybrid.distill import total_experience
from neurodrive.learn.supervised.demos import (
    ARRAY_FIELDS,
    DemoDataset,
    merge_datasets,
    record_expert,
    straight_share,
)
from neurodrive.server import live
from neurodrive.server.app import create_app
from neurodrive.server.live import LiveSession, TrackLibrary
from neurodrive.server.runs import RunLibrary
from neurodrive.server.schemas import DatasetDetail, DatasetSavedMessage, ErrorMessage

TRACKS = Path(__file__).resolve().parents[2] / "tracks"
TRACK = "train_loop_01"
ROAD = Track.from_json(TRACKS / f"{TRACK}.json")
NEURON = {"w_left": -12.0, "w_right": 12.0, "throttle": 0.24}  # Study S1's neuron
# A drive computes a few cars at a time, the tests all its rows at once. Some processors (AVX-512)
# round the last digit of a value by its place in the batch, so recomputed actions may differ there.
SAME = 1e-12


def send(session: LiveSession, **command) -> list:
    return session.handle_text(json.dumps(command))


def session_in(folder, *, runs: Path | None = None, policy="neuron", **scenario) -> LiveSession:
    library = None if runs is None else RunLibrary(runs)
    session = LiveSession(TrackLibrary(TRACKS), library, datasets_dir=folder)
    replies = send(
        session, type="load_scenario", policy=policy, **({"track": TRACK, "n_cars": 1} | scenario)
    )
    assert replies[0].type == "scenario", replies
    return session


def wire(session: LiveSession, **params) -> None:
    for name, value in params.items():
        assert send(session, type="set_param", name=name, value=value)[0].type == "frame"


def save(session: LiveSession, tag: str = "unit") -> DemoDataset:
    """Save the drive and load the file back."""
    (reply,) = send(session, type="save_drive", tag=tag)
    assert isinstance(reply, DatasetSavedMessage), reply
    dataset = DemoDataset.load(session.datasets_dir / reply.dataset_id)
    assert reply.frames == dataset.n_frames and reply.episodes == len(dataset.meta["episodes"])
    assert dataset.meta["teacher"]["kind"] == "live"
    return dataset


def refusal(session: LiveSession, **command) -> str:
    (reply,) = send(session, **({"type": "save_drive", "tag": "x"} | command))
    assert isinstance(reply, ErrorMessage), reply
    return reply.message


def driver_of(dataset: DemoDataset) -> dict:
    return dataset.meta["teacher"]["params"]


# ── the rows are the drive's own ────────────────────────────────────────────────────────────


def test_worked_example_one_row_of_the_neuron():
    """d_L = 0.3, d_R = 0.4: z = -3.6 + 4.8 = 1.2, steer = tanh(1.2) = 0.8337, throttle 0.24."""
    neuron = NeuronPolicy(weights=(-12.0, 12.0), throttle=0.24)
    action = neuron.act(np.array([[0.3, 1.0, 1.0, 1.0, 0.4, 0.0, 0.0]]))
    assert np.round(action, 4).tolist() == [[0.8337, 0.24]]


def test_a_car_that_crashed_keeps_its_steps_and_one_still_driving_is_stopped(tmp_path):
    """The Brief's count F = n_A + n_B: car A crashes after n_A steps, car B drives on."""
    session = session_in(tmp_path, n_cars=8, seed=1)
    wire(session, throttle=1.0)  # straight on, full throttle: the cars leave the road in turn
    world = session._world
    while (world.status == Status.RUNNING).all() or world.step_count < 5:
        session._advance(1)
    n_a = int(session._end_step.max())
    session._advance(2)  # the crashed cars stand still while the others go on
    assert not world.done
    dataset = save(session)
    crashed = world.status == Status.CRASHED
    expected = np.where(session._end_step >= 0, session._end_step, world.step_count)
    episodes = dataset.meta["episodes"]
    assert [e["frames"] for e in episodes] == expected.tolist()
    assert [e["status"] for e in episodes] == ["crashed" if c else "stopped" for c in crashed]
    assert dataset.n_frames == expected.sum() and n_a < world.step_count
    for e in episodes:  # rows in episode order, steps 0 .. n_i - 1
        assert dataset.step[dataset.episode == e["index"]].tolist() == list(range(e["frames"]))


def test_the_neuron_with_the_saved_settings_gives_every_saved_action_again(tmp_path):
    session = session_in(tmp_path, n_cars=3, seed=3)
    wire(session, **NEURON)
    session._advance(400)
    dataset = save(session)
    (setting,) = driver_of(dataset)["settings"]
    assert setting == {
        "from_step": 0,
        "weights": [-12.0, 12.0],
        "bias": 0.0,
        "activation": "tanh",
        "throttle": 0.24,
    }
    neuron = NeuronPolicy(tuple(setting["weights"]), setting["bias"], "tanh", setting["throttle"])
    assert np.allclose(neuron.act(dataset.observation), dataset.label, rtol=0, atol=SAME)
    assert dataset.meta["starts"] == {"kind": "live", "seed": 3}


def test_weights_moved_while_driving_are_listed_with_the_step_they_drove_from(tmp_path):
    session = session_in(tmp_path)
    session._advance(90)
    wire(session, bias=5.0)  # moved twice while paused: only the last one drives
    wire(session, bias=0.0, **NEURON)
    session._advance(60)
    wire(session, w_left=-6.0)  # moved after the last step: it drove nothing
    dataset = save(session)
    settings = driver_of(dataset)["settings"]
    assert [s["from_step"] for s in settings] == [0, 90]
    assert [s["weights"] for s in settings] == [[0.0, 0.0], [-12.0, 12.0]]
    for k, s in enumerate(settings):
        until = settings[k + 1]["from_step"] if k + 1 < len(settings) else 10**9
        rows = (dataset.step >= s["from_step"]) & (dataset.step < until)
        neuron = NeuronPolicy(tuple(s["weights"]), s["bias"], s["activation"], s["throttle"])
        again = neuron.act(dataset.observation[rows])
        assert np.allclose(again, dataset.label[rows], rtol=0, atol=SAME)
    send(session, type="reset")  # a new drive: the list starts again
    session._advance(3)
    assert [s["from_step"] for s in driver_of(save(session))["settings"]] == [0]


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(EXPERTS))
def test_the_experts_live_drive_is_the_dataset_demo_record_writes(tmp_path, name):
    session = session_in(tmp_path, policy=name, start_shift={"lateral_m": 0.0, "heading_rad": 0.0})
    session._advance(10**7)
    saved = save(session)
    recorded = record_expert(
        ROAD,
        start_fractions=EXAM_V1.start_fractions,
        lateral_offsets=EXAM_V1.lateral_offsets,
        random_starts=0,
        seed=0,
        target_laps=EXAM_V1.target_laps,
        params=EXPERTS[name],
    )
    for field in ARRAY_FIELDS:
        assert np.array_equal(getattr(saved, field), getattr(recorded, field)), field
    same = set(recorded.meta) - {"teacher", "starts", "episodes"}
    assert {k: saved.meta[k] for k in same} == {k: recorded.meta[k] for k in same}
    for mine, theirs in zip(saved.meta["episodes"], recorded.meta["episodes"], strict=True):
        assert {**mine, "start_kind": "exam"} == theirs
    assert driver_of(saved) == {"driver": name, "expert": recorded.meta["teacher"]["params"]}


def test_each_saved_drive_replays_from_its_saved_start(tmp_path):
    session = session_in(tmp_path, n_cars=3, seed=5)
    wire(session, **NEURON)
    session._advance(300)
    dataset = save(session)
    segments = edge_grid(ROAD)
    for e in dataset.meta["episodes"]:
        rows = dataset.episode == e["index"]
        world = World(ROAD, WorldConfig.for_track(ROAD))
        world.reset(
            s0=[e["start_s0_m"]],
            lateral=[e["start_lateral_m"]],
            heading_offset=[e["start_heading_offset_rad"]],
            speed=[e["start_speed_mps"]],
        )
        for obs, label in zip(dataset.observation[rows], dataset.label[rows], strict=True):
            assert np.array_equal(observe(world, segments)[0], obs)
            world.step(label[:1], label[1:])


def test_saving_changes_nothing_about_the_drive(tmp_path):
    """Saved in the middle and at the end: the second file starts with the first one's rows, and
    the drive is the one nobody saved."""
    session, other = (session_in(tmp_path, seed=3) for _ in range(2))
    for s in (session, other):
        wire(s, **NEURON)
    send(session, type="play")
    session._advance(50)
    first = save(session)
    assert session.playing  # it goes on driving
    session._advance(50)
    other._advance(100)
    second = save(session)
    assert first.n_frames == 50 and second.n_frames == 100
    assert np.array_equal(second.observation[:50], first.observation)
    assert np.array_equal(session._world.cars.x, other._world.cars.x)


# ── every driver is named, and its cars share it ────────────────────────────────────────────


def test_the_constant_driver(tmp_path):
    session = session_in(tmp_path, policy="constant", n_cars=2, seed=0)
    session._advance(10)
    dataset = save(session)
    assert driver_of(dataset) == {"driver": "constant", "steer": 0.0, "throttle": 0.3}
    assert len(dataset.meta["episodes"]) == 2
    assert np.array_equal(dataset.label, np.tile([0.0, 0.3], (20, 1)))


def test_random_networks_save_only_the_selected_car(tmp_path):
    session = session_in(tmp_path, policy="random_networks", n_cars=5, seed=7)
    send(session, type="select_car", index=3)
    session._advance(20)
    dataset = save(session)
    assert len(dataset.meta["episodes"]) == 1
    who = driver_of(dataset)
    assert who == {
        "driver": "random_networks",
        "layer_sizes": [7, 16, 16, 2],
        "seed": 7,
        "n_cars": 5,
        "car": 3,
    }
    spec = NetworkSpec(layer_sizes=tuple(who["layer_sizes"]))
    brains = PopulationPolicy(
        init_population(spec, who["n_cars"], child_rng(make_rng(who["seed"]), "init"))
    )
    again = MLPPolicy(brains.network_of(who["car"])).act(dataset.observation)
    assert np.allclose(again, dataset.label, rtol=0, atol=1e-12)


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> Path:
    """A small random-search run and a small GA run of 3 generations."""
    folder = tmp_path_factory.mktemp("runs")
    search = {"candidates_per_unit": 4}
    train_random_search_run(
        parse_config(
            {
                "method": "random_search",
                "seed": 4,
                "tag": "save",
                "search": search,
                "budget": {"units": 2},
                "exams": False,
            }
        ),
        folder,
    )
    train_ga_run(
        parse_config(
            {
                "method": "ga",
                "seed": 2,
                "tag": "save",
                "population": {"size": 6, "elite": 1},
                "fitness": {
                    "start_fractions": [0.0, 0.5],
                    "lateral_offsets": [0.0],
                    "target_laps": 1,
                },
                "budget": {"units": 3},
                "exams": False,
            }
        ),
        folder,
    )
    return folder


def store_of(runs: Path, method: str) -> RunStore:
    (path,) = [p for p in runs.iterdir() if f"-{method}-" in p.name]
    return RunStore.open(path)


@pytest.mark.slow
def test_a_replayed_checkpoint_names_its_run_and_its_cost(tmp_path, runs):
    store = store_of(runs, "random_search")
    unit = store.checkpoint_units()[-1]
    session = session_in(
        tmp_path, runs=runs, policy="checkpoint", checkpoint={"run": store.path.name, "unit": unit}
    )
    session._advance(40)
    dataset = save(session)
    who = driver_of(dataset)
    (spent,) = [r["env_steps_total"] for r in store.read_metrics() if r["unit"] == unit]
    assert (who["driver"], who["run"], who["unit"]) == ("checkpoint", store.path.name, unit)
    assert who["method"] == "random_search" and who["cost"]["env_steps"] == spent > 0
    assert total_experience(dataset) == spent + dataset.n_frames
    assert len(dataset.meta["episodes"]) == 10  # the exam's starts, all on this one network
    again = MLPPolicy(store.load_checkpoint(unit)).act(dataset.observation)
    assert np.allclose(again, dataset.label, rtol=0, atol=1e-12)


@pytest.mark.slow
def test_a_raced_generation_saves_the_selected_network_or_the_ghost(tmp_path, runs):
    store = store_of(runs, "ga")
    run = store.path.name
    session = session_in(
        tmp_path,
        runs=runs,
        policy="population",
        population={"run": run, "unit": 3, "start": 1, "ghost_unit": 1},
    )
    lines = {r["unit"]: r for r in store.read_extra_lines("population")}
    spent = {r["unit"]: r["env_steps_total"] for r in store.read_metrics()}
    for car, unit, row in [(4, 3, 4), (6, 1, lines[1]["champion"])]:  # car 6 is the ghost
        send(session, type="reset")
        send(session, type="select_car", index=car)
        session._advance(30)
        dataset = save(session)
        who = driver_of(dataset)
        assert {k: who[k] for k in ("driver", "run", "unit", "row")} == {
            "driver": "population",
            "run": run,
            "unit": unit,
            "row": row,
        }
        assert len(dataset.meta["episodes"]) == 1
        assert total_experience(dataset) == spent[unit] + dataset.n_frames
        genomes = store.load_unit_arrays("generations", unit)["genomes"]
        network = live.Population.from_genomes(NetworkSpec(), genomes[[row]])
        again = PopulationPolicy(network).network_of(0)
        assert np.allclose(MLPPolicy(again).act(dataset.observation), dataset.label, atol=1e-12)


@pytest.mark.slow
def test_a_run_folder_that_is_gone_is_a_refusal_not_a_crash(tmp_path, runs):
    store = store_of(runs, "random_search")
    session = session_in(
        tmp_path / "data",
        runs=runs,
        policy="checkpoint",
        checkpoint={"run": store.path.name, "unit": store.checkpoint_units()[-1]},
    )
    session._advance(5)
    session.runs = RunLibrary(tmp_path)  # the folder was moved away
    assert "run folder" in refusal(session)
    assert not (tmp_path / "data").exists()


# ── refusals write nothing ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("track", ["hairpins_01", "monza_ccw"])
def test_held_out_tracks_are_refused(tmp_path, track):
    session = session_in(tmp_path, track=track)
    session._advance(5)
    assert "training tracks" in refusal(session)
    assert list(tmp_path.iterdir()) == []


def test_other_refusals(tmp_path, monkeypatch):
    session = session_in(tmp_path)
    assert "nothing driven" in refusal(session)
    session._advance(5)
    assert "invalid message" in refusal(session, tag="../evil")
    keyboard = session_in(tmp_path, policy="keyboard")
    keyboard._advance(5)
    assert "Record" in refusal(keyboard)
    bare = LiveSession(TrackLibrary(TRACKS))
    assert "no scenario" in refusal(bare)
    send(bare, type="load_scenario", track=TRACK, policy="constant")
    bare._advance(5)
    assert "datasets folder" in refusal(bare)
    monkeypatch.setattr(live, "DRIVE_MEMORY_BYTES", 20 * live.DriveMemory.step_bytes(1))
    short = session_in(tmp_path)  # it remembers 20 steps
    short._advance(20)
    assert save(short).n_frames == 20
    short._advance(1)
    assert "first 1 steps" in refusal(short)
    assert len(list(tmp_path.iterdir())) == 1


# ── the saved file is a dataset like any other ──────────────────────────────────────────────


def test_saved_over_the_socket_listed_and_described(tmp_path):
    client = TestClient(create_app(datasets_dir=tmp_path, runs_dir=tmp_path / "runs"))
    with client.websocket_connect("/ws/live") as ws:
        ws.receive_text()  # hello

        def talk(**command) -> dict:
            ws.send_text(json.dumps(command))
            return json.loads(ws.receive_text())

        assert talk(type="load_scenario", track=TRACK, policy="neuron")["type"] == "scenario"
        assert json.loads(ws.receive_text())["type"] == "frame"
        for name, value in NEURON.items():
            talk(type="set_param", name=name, value=value)
        for _ in range(6):
            talk(type="step")
        saved = talk(type="save_drive", tag="neuron")
    assert saved == {
        "type": "dataset_saved",
        "dataset_id": saved["dataset_id"],
        "frames": 6,
        "episodes": 1,
    }
    assert saved["dataset_id"].endswith("-live-neuron")
    (listed,) = client.get("/api/datasets").json()["datasets"]
    assert listed["teacher"] == "live" and listed["demo_frames"] == 6
    detail = client.get(f"/api/datasets/{saved['dataset_id']}").json()
    assert sum(DatasetDetail.model_validate(detail).labels[0].counts) == 6
    dataset = DemoDataset.load(tmp_path / saved["dataset_id"])
    assert dataset.meta["straight_share"] == straight_share(dataset.label)


def test_drives_of_the_same_neuron_merge_and_of_another_do_not(tmp_path):
    drives = []
    for seed, weight in [(1, 12.0), (2, 12.0), (3, 8.0)]:
        session = session_in(tmp_path, seed=seed)
        wire(session, **{**NEURON, "w_right": weight})
        session._advance(10 * seed)
        drives.append(save(session))
    merged = merge_datasets(drives[:2])
    assert merged.n_frames == 30 and len(merged.meta["episodes"]) == 2
    with pytest.raises(ValueError, match="different teachers"):
        merge_datasets(drives)


@pytest.mark.slow
def test_imitation_learns_from_a_saved_neuron_drive(tmp_path):
    session = session_in(tmp_path / "demos", n_cars=5, seed=1)
    wire(session, **NEURON)
    session._advance(600)
    dataset = save(session, "neuron")
    config = parse_config(
        {
            "method": "imitation",
            "seed": 0,
            "tag": "clone",
            "data": {"dataset": "live-neuron"},
            "training": {"epochs": 2, "batch_size": 256},
            "optimizer": {"name": "adam", "learning_rate": 0.003},
            "exams": False,
        }
    )
    result = train_imitation_run(config, tmp_path / "runs", datasets_dir=tmp_path / "demos")
    (run,) = (tmp_path / "runs").glob("*-imitation-clone")
    store = RunStore.open(run)
    assert store.read_meta()["status"] == "completed" and result is not None
    assert store.read_config()["data"]["dataset"] == dataset.meta["dataset_id"]
