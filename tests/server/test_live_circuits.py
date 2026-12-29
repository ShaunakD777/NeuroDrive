"""Every real circuit the Track menu lists loads and drives in a live session (limitation LV.9).

A file of its own, so the parallel suite gives these slow loads a worker to themselves.
"""

import json
from pathlib import Path

import pytest

from neurodrive.server.live import LiveSession, TrackLibrary

TRACKS = Path(__file__).resolve().parents[2] / "tracks"
CIRCUITS = sorted(p.stem for p in (TRACKS / "circuits").glob("*.json"))


# One test per circuit: the first load builds its wall lists for the sensors, 2 to 6 s.
@pytest.mark.slow
@pytest.mark.parametrize("name", CIRCUITS)
def test_a_listed_circuit_loads_and_drives(name):
    session = LiveSession(TrackLibrary(TRACKS, circuits=TRACKS / "circuits"))
    messages = session.handle_text(
        json.dumps({"type": "load_scenario", "track": name, "policy": "expert"})
    )
    assert next(m for m in messages if m.type == "scenario").track == name
    for _ in range(30):
        messages = session.handle_text(json.dumps({"type": "step"}))
    frame = next(m for m in messages if m.type == "frame")
    assert frame.step == 30 and frame.cars.alive == [True] and frame.cars.progress[0] > 0
