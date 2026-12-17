"""``nd serve --tracks-dir`` (task 12.1): another folder of tracks for the app, without a server."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from neurodrive.cli import app

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


@pytest.fixture
def served(monkeypatch):
    """Catch the app that would be served instead of listening on a port."""
    import uvicorn

    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app_, **_: apps.append(app_))
    return apps


def _names(app_) -> list[str]:
    return [t["name"] for t in TestClient(app_).get("/api/tracks").json()["tracks"]]


def test_serve_offers_the_usual_tracks_unless_told_otherwise(served):
    assert runner.invoke(app, ["serve"]).exit_code == 0
    names = _names(served[0])
    assert "train_loop_01" in names and "gentle_01" not in names


def test_serve_offers_the_generated_roads(served):
    folder = str(ROOT / "tracks" / "generated")
    assert runner.invoke(app, ["serve", "--tracks-dir", folder]).exit_code == 0
    names = _names(served[0])
    assert len(names) == 40 and "tight_10_mirror" in names


def test_serve_refuses_a_folder_without_tracks(served, tmp_path):
    result = runner.invoke(app, ["serve", "--tracks-dir", str(tmp_path)])
    assert result.exit_code == 2 and not served
