"""PPO's kept frames in a config and a run (limitation L11.1, ADR-140): the section, its pinned
dataset, a short run on the training loop, an exact resume, a sweep and ``nd train``."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.env.track import Track
from neurodrive.experiment.config import parse_config, resolved, to_ppo_settings
from neurodrive.experiment.runner import (
    Budget,
    learner_from_config,
    pin_keep_frames,
    resume,
    run,
    sweep_seeds,
    train_ppo_run,
)
from neurodrive.experiment.store import RunStore
from neurodrive.learn.rl.ppo import KeepFrames, PPOLearner
from neurodrive.learn.supervised.demos import DATASET_FILE, record_expert, save_dataset

REPO = Path(__file__).resolve().parents[2]
WHEN = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)
runner = CliRunner()


def config_data(coef: float | None = 1.0, **overrides) -> dict:
    """A small PPO config: 2 cars, 2 updates of 2 epochs, exams off, the kept frames named."""
    ppo: dict = {"epochs": 2, "minibatches": 4}
    if coef is not None:
        ppo["keep_frames"] = {"dataset": "expert-t", "coef": coef, "batch_size": 32}
    data = {
        "method": "ppo",
        "tag": "keep",
        "environment": {"cars": 2},
        "ppo": ppo,
        "budget": {"units": 2},
        "exams": False,
    }
    return {**data, **overrides}


@pytest.fixture(scope="module")
def datasets(tmp_path_factory) -> Path:
    """A folder with one small expert dataset: 2 exam-like starts."""
    folder = tmp_path_factory.mktemp("demos")
    track = Track.from_json(REPO / "tracks" / "train_loop_01.json")
    demo = record_expert(
        track, start_fractions=(0.0, 0.5), lateral_offsets=(0.0,), random_starts=0, seed=0
    )
    save_dataset(demo, folder, tag="t", when=WHEN)
    return folder


def metrics_of(store: RunStore) -> list[dict]:
    return [{k: v for k, v in m.items() if k != "wall_clock_s"} for m in store.read_metrics()]


def test_the_section_reaches_the_settings_and_is_stored_only_when_set() -> None:
    config = parse_config(config_data(0.5))
    assert to_ppo_settings(config).keep_frames == KeepFrames(0.5, 32)
    assert resolved(config)["ppo"]["keep_frames"]["coef"] == 0.5
    plain = resolved(parse_config(config_data(None)))
    assert "keep_frames" not in plain["ppo"]  # an old run's config stays as it was
    assert to_ppo_settings(parse_config(plain)).keep_frames is None
    with pytest.raises(ValueError):
        parse_config(config_data(-1.0))
    with pytest.raises(ValueError):  # only PPO keeps frames
        parse_config({"method": "actor_critic", "budget": {"units": 1}, "ppo": {"keep_frames": {}}})


def test_pinning_names_the_exact_dataset_and_its_checksum(datasets) -> None:
    pinned, demos = pin_keep_frames(parse_config(config_data()), datasets)
    keep = pinned.ppo.keep_frames
    (folder,) = [p for p in datasets.iterdir() if p.is_dir()]
    assert keep.dataset == folder.name and len(keep.sha256) == 64
    assert demos is not None and demos[0].shape[1] == 7 and demos[1].shape == (len(demos[0]), 2)
    same, _ = pin_keep_frames(pinned, datasets)  # a pinned config pins to itself
    assert same == pinned
    other = config_data(None)
    assert pin_keep_frames(parse_config(other), datasets) == (parse_config(other), None)


def test_a_changed_dataset_is_refused(datasets, tmp_path) -> None:
    pinned, _ = pin_keep_frames(parse_config(config_data()), datasets)
    data = resolved(pinned)
    data["ppo"]["keep_frames"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="has changed"):
        learner_from_config(data, datasets_dir=datasets)


def test_a_short_run_keeps_the_frames_and_resumes_exactly(datasets, tmp_path, monkeypatch) -> None:
    done = train_ppo_run(parse_config(config_data()), tmp_path / "a", datasets_dir=datasets)
    store = done.store
    config = store.read_config()
    assert config["ppo"]["keep_frames"]["sha256"] is not None
    metrics = store.read_metrics()
    assert all(m["keep_frames_loss"] > 0 for m in metrics)
    (folder,) = [p for p in datasets.iterdir() if p.is_dir()]
    frames = len(np.load(folder / DATASET_FILE)["observation"])
    assert [m["demo_frames_total"] for m in metrics] == [frames, frames]

    original = PPOLearner.train_unit

    def dies_in_unit_2(self):
        if self.units == 1:
            raise RuntimeError("the process died")
        return original(self)

    data = resolved(parse_config(config))
    fresh = RunStore.create(tmp_path / "b", "ppo", "keep", data)
    monkeypatch.setattr(PPOLearner, "train_unit", dies_in_unit_2)
    with pytest.raises(RuntimeError):
        run(learner_from_config(data, datasets_dir=datasets), fresh, Budget(units=2), exams=False)
    monkeypatch.undo()
    learner = learner_from_config(fresh.read_config(), datasets_dir=datasets)
    assert resume(learner, fresh) == "completed"
    assert metrics_of(fresh) == metrics_of(store)


def test_a_sweep_and_nd_train_take_the_datasets_dir(datasets, tmp_path) -> None:
    _, results = sweep_seeds(
        parse_config(config_data(budget={"units": 1})), [0, 1], tmp_path, datasets_dir=datasets
    )
    keeps = [r.store.read_config()["ppo"]["keep_frames"] for r in results]
    assert keeps[0] == keeps[1] and keeps[0]["sha256"] is not None
    path = tmp_path / "keep.yaml"
    path.write_text(yaml.safe_dump(config_data(budget={"units": 1})), encoding="utf-8")
    command = ["train", "--config", str(path), "--runs-dir", str(tmp_path / "cli")]
    result = runner.invoke(app, [*command, "--datasets-dir", str(datasets)])
    assert result.exit_code == 0, result.output
