"""Smooth steering in the live session (api v1.43, limitation L6.6, ADR-125)."""

import json
from pathlib import Path

import numpy as np
import pytest

from neurodrive.learn.supervised.demos import DemoDataset, merge_datasets
from neurodrive.server.live import LiveSession, TrackLibrary
from neurodrive.server.schemas import (
    API_VERSION,
    DatasetSavedMessage,
    ErrorMessage,
    ScenarioMessage,
)

TRACKS = Path(__file__).resolve().parents[2] / "tracks"
TRACK = "train_loop_01"


def send(session: LiveSession, **command) -> list:
    return session.handle_text(json.dumps(command))


def session_in(tmp_path, **load) -> tuple[LiveSession, list]:
    session = LiveSession(TrackLibrary(TRACKS), datasets_dir=tmp_path)
    messages = send(session, type="load_scenario", track=TRACK, policy="keyboard", n_cars=1, **load)
    return session, messages


def drive(session: LiveSession, keys: list[tuple[float, float]]) -> None:
    for steer, throttle in keys:
        send(session, type="key_state", steer=steer, throttle=throttle)
        send(session, type="step")


def record(tmp_path, keys, **load) -> DemoDataset:
    session, _ = session_in(tmp_path, **load)
    send(session, type="record_start")
    drive(session, keys)
    messages = send(session, type="record_stop", save=True, tag="unit")
    saved = next(m for m in messages if isinstance(m, DatasetSavedMessage))
    return DemoDataset.load(tmp_path / saved.dataset_id)


KEYS = [(0.0, 1.0)] * 5 + [(1.0, 1.0)] * 12 + [(0.0, 1.0)] * 12


def test_the_api_version_and_the_scenario_say_which_steering_drives():
    assert API_VERSION == "v1.45"
    _, messages = session_in(Path("."), steering="smooth")
    scenario = next(m for m in messages if isinstance(m, ScenarioMessage))
    assert scenario.steering == "smooth"
    _, plain = session_in(Path("."))
    assert next(m for m in plain if isinstance(m, ScenarioMessage)).steering == "plain"


def test_other_drivers_ignore_the_option_and_say_plain():
    session = LiveSession(TrackLibrary(TRACKS))
    messages = send(
        session, type="load_scenario", track=TRACK, policy="expert", n_cars=1, steering="smooth"
    )
    assert next(m for m in messages if isinstance(m, ScenarioMessage)).steering == "plain"


def test_a_smooth_recording_labels_the_smoothed_steering(tmp_path):
    """Right key for 12 steps, then released: the wheel climbs 0.1 a step to 1.0 and comes back."""
    data = record(tmp_path, KEYS, steering="smooth")
    steer = data.label[:, 0]
    assert steer[:5].tolist() == [0.0] * 5
    climb = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0]
    back = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0]
    assert steer[5:17] == pytest.approx(climb)
    assert steer[17:29] == pytest.approx(back)
    assert np.max(np.abs(np.diff(steer))) <= 0.1 + 1e-12
    assert data.meta["teacher"] == {
        "kind": "keyboard",
        "params": {"steering": "smooth", "rate": 0.1},
    }


def test_a_plain_recording_is_what_it_was_before(tmp_path):
    data = record(tmp_path, KEYS)
    assert np.array_equal(data.label, np.clip(np.array(KEYS), -1.0, 1.0))
    assert data.meta["teacher"] == {"kind": "keyboard", "params": {}}
    named = record(tmp_path / "named", KEYS, steering="plain")
    assert np.array_equal(named.label, data.label) and named.meta["teacher"] == data.meta["teacher"]


def test_reset_straightens_the_wheel(tmp_path):
    session, _ = session_in(tmp_path, steering="smooth")
    drive(session, [(1.0, 1.0)] * 5)
    send(session, type="reset")
    send(session, type="key_state", steer=0.0, throttle=1.0)
    send(session, type="step")
    assert session._action[0, 0] == 0.0
    send(session, type="key_state", steer=1.0, throttle=1.0)
    send(session, type="step")
    assert session._action[0, 0] == pytest.approx(0.1)


def test_smooth_and_plain_recordings_are_never_merged(tmp_path):
    smooth = record(tmp_path / "s", KEYS, steering="smooth")
    plain = record(tmp_path / "p", KEYS)
    with pytest.raises(ValueError, match="different teachers"):
        merge_datasets([smooth, plain])
    assert merge_datasets([smooth, smooth]).n_frames == 2 * smooth.n_frames


def test_a_bad_mode_is_refused_by_the_message_check():
    session = LiveSession(TrackLibrary(TRACKS))
    (reply,) = send(
        session, type="load_scenario", track=TRACK, policy="keyboard", steering="wobbly"
    )
    assert isinstance(reply, ErrorMessage) and "steering" in reply.message
