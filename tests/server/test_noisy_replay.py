"""Tests for the noisy driver in the app (limitation L10.1b, ADR-134, api v1.48): the replay with
noise drives exactly its noisy card's drives (and Reset drives them again), only RL runs offer it,
the noisy card's endpoint, and Compare methods' noisy table.
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neurodrive.env.world import Status
from neurodrive.experiment.config import parse_config
from neurodrive.experiment.runner import train_random_search_run, train_rl_run
from neurodrive.experiment.store import RunStore
from neurodrive.server.app import create_app
from neurodrive.server.live import LiveSession, TrackLibrary
from neurodrive.server.runs import RunLibrary

TRACKS = Path(__file__).resolve().parents[2] / "tracks"


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> Path:
    """Two updates of PPO with exams (checkpoints 0, 1, 2) and one unit of random search."""
    folder = tmp_path_factory.mktemp("noisyruns")
    ppo = {
        "method": "ppo",
        "seed": 7,
        "tag": "noisy",
        "environment": {"cars": 4, "target_laps": 1},
        "budget": {"units": 2},
    }
    train_rl_run(parse_config(ppo), folder)
    search = {
        "method": "random_search",
        "seed": 4,
        "tag": "noisy",
        "search": {"candidates_per_unit": 2},
        "budget": {"units": 1},
    }
    train_random_search_run(parse_config(search), folder)
    return folder


def store_of(runs: Path, method: str) -> RunStore:
    (path,) = [p for p in runs.iterdir() if f"-{method}-" in p.name]
    return RunStore.open(path)


def send(session: LiveSession, **command) -> list:
    return session.handle_text(json.dumps(command))


def load(session: LiveSession, run: str, unit: int, track: str, noisy: bool = True) -> list:
    ref = {"run": run, "unit": unit, "noisy": noisy}
    return send(session, type="load_scenario", track=track, policy="checkpoint", checkpoint=ref)


def ends(session: LiveSession) -> list[tuple[str, float]]:
    world = session._world
    assert world is not None and world.done
    return [
        (Status(int(world.status[car])).name.lower(), float(world.progress[car]))
        for car in range(world.n)
    ]


@pytest.mark.slow
@pytest.mark.parametrize("track", ["train_loop_01", "train_loop_01_mirror"])
def test_the_replay_with_noise_drives_its_noisy_card(runs, track):
    store = store_of(runs, "ppo")
    for unit in store.noisy_exam_units():
        session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
        scenario = load(session, store.path.name, unit, track)[0]
        assert scenario.type == "scenario" and scenario.checkpoint.noisy is True
        assert scenario.n_cars == 10 and scenario.network_kind == "layered"
        session._advance(10**7)  # play to the end
        (part,) = [t for t in store.load_noisy_exam(unit).tracks if t.track == track]
        want = [(e["status"], e["progress_m"]) for e in part.episodes]
        assert ends(session) == want  # every car, to the last digit
        assert session._world.step_count == max(e["steps"] for e in part.episodes)
        send(session, type="reset")  # the same nudges again
        session._advance(10**7)
        assert ends(session) == want
        # the plain replay of the same checkpoint is the mean card's drive, not this one
        plain = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
        load(plain, store.path.name, unit, track, noisy=False)
        plain._advance(10**7)
        (mean,) = [t for t in store.load_exam(unit).tracks if t.track == track]
        assert ends(plain) == [(e["status"], e["progress_m"]) for e in mean.episodes]


@pytest.mark.slow
def test_only_an_rl_run_has_noise_to_replay(runs):
    store = store_of(runs, "random_search")
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
    (reply,) = load(session, store.path.name, 0, "train_loop_01")
    assert reply.type == "error" and "reinforcement-learning run" in reply.message
    assert session._scenario is None  # nothing was loaded


@pytest.mark.slow
def test_the_noisy_card_endpoint_and_compares_noisy_table(runs):
    client = TestClient(create_app(runs_dir=runs, datasets_dir=runs / "none"))
    ppo, search = store_of(runs, "ppo"), store_of(runs, "random_search")
    got = client.get(f"/api/runs/{ppo.path.name}/noisy_exams/2")
    assert got.status_code == 200
    assert got.json()["card"] == ppo.load_noisy_exam(2).to_dict()
    assert got.json()["card"]["policy"]["kind"] == "noisy_checkpoint"
    missing = client.get(f"/api/runs/{search.path.name}/noisy_exams/0")
    assert missing.status_code == 404 and "nd exam --noisy" in missing.json()["detail"]
    body = {"run_ids": [ppo.path.name, search.path.name], "selection": "last"}
    answer = client.post("/api/compare", json=body)
    assert answer.status_code == 200, answer.text
    rl, other = answer.json()["groups"]
    assert rl["units"] == [2] and rl["noisy_units"] == [2]
    card = ppo.load_noisy_exam(2).to_dict()
    assert rl["noisy_table"]["training_completion"]["median"] == pytest.approx(
        card["training"]["completion_rate"]
    )
    assert other["noisy_units"] == [None] and other["noisy_table"] is None


@pytest.mark.slow
def test_a_squashed_runs_replay_with_noise_drives_its_squashed_card(tmp_path):
    """L10.6 (ADR-135, D4c): a run trained with squashed noise replays tanh(z + sigma * eps)."""
    data = {
        "method": "ppo",
        "seed": 7,
        "tag": "squash",
        "environment": {"cars": 4, "target_laps": 1},
        "policy": {"squash": True},
        "budget": {"units": 1},
    }
    store = train_rl_run(parse_config(data), tmp_path).store
    unit = store.noisy_exam_units()[-1]
    card = store.load_noisy_exam(unit)
    assert card.policy["squash"] is True
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(tmp_path))
    load(session, store.path.name, unit, "train_loop_01")
    assert session._policy.policy.squash
    session._advance(10**7)
    (part,) = [t for t in card.tracks if t.track == "train_loop_01"]
    assert ends(session) == [(e["status"], e["progress_m"]) for e in part.episodes]
