"""Tests for `nd demo-record` (cli.py), task 6.1."""

import pytest
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.learn.supervised.demos import DemoDataset

runner = CliRunner()


@pytest.mark.slow
def test_records_the_expert_into_a_dataset_folder(tmp_path):
    args = ["demo-record", "--random-starts", "1", "--seed", "2", "--tag", "t"]
    result = runner.invoke(app, [*args, "--out-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    (folder,) = list(tmp_path.iterdir())
    assert folder.name.endswith("-expert-t")
    assert f"dataset folder: {folder.as_posix()}" in result.stdout
    dataset = DemoDataset.load(folder)
    meta = dataset.meta
    assert len(meta["episodes"]) == 11 and meta["starts"]["seed"] == 2
    assert f"frames: {dataset.n_frames:,} from 11 episodes (11 finished)" in result.stdout
    assert f"{meta['straight_share']:.3f} of the frames" in result.stdout
    assert meta["track"] == "train_loop_01" and meta["teacher"]["kind"] == "expert"
    assert {"git_commit", "git_dirty", "created_at", "neurodrive_version"} <= meta.keys()


def test_refusals_create_nothing(tmp_path):
    for args, message in (
        (["--track", "hairpins_01"], "held-out track"),
        (["--track", "nowhere"], "unknown track"),
        (["--teacher", "keyboard"], "task 6.1b"),
        (["--random-starts", "-1"], "random_starts must be 0 or more"),
        (["--start-overspeed", "-1"], "extra start speed must be 0 or more"),
        (["--cut-after", "0"], "at least one step"),
        (["--starts-from", "expert-a", "--cut-after", "2"], "do not go with --starts-from"),
    ):
        result = runner.invoke(app, ["demo-record", *args, "--out-dir", str(tmp_path)])
        assert result.exit_code == 2, args
        assert message in result.output
    assert not tmp_path.exists() or list(tmp_path.iterdir()) == []


@pytest.mark.slow
def test_records_a_racing_expert_from_another_datasets_starts(tmp_path):
    """Limitation L5.3 (ADR-112): `--teacher racing_expert --starts-from`, as Study S5d records."""
    out = ["--out-dir", str(tmp_path)]
    first = ["demo-record", "--teacher", "racing_expert", "--random-starts", "0", "--tag", "a"]
    assert runner.invoke(app, [*first, *out]).exit_code == 0
    again = ["demo-record", "--teacher", "racing_expert_full", "--starts-from", "racing_expert-a"]
    result = runner.invoke(app, [*again, "--tag", "b", *out])
    assert result.exit_code == 0, result.output
    a, b = (DemoDataset.load(p) for p in sorted(tmp_path.iterdir(), key=lambda p: p.name[-1]))
    assert a.meta["teacher"]["kind"] == "racing_expert"
    assert b.meta["teacher"]["kind"] == "racing_expert_full"
    starts = [[e["start_s0_m"], e["start_lateral_m"]] for e in a.meta["episodes"]]
    assert starts == [[e["start_s0_m"], e["start_lateral_m"]] for e in b.meta["episodes"]]
    assert b.n_frames < a.n_frames  # the same starts, the faster driver
    refused = runner.invoke(app, ["demo-record", "--teacher", "racer", *out])
    assert refused.exit_code == 2 and "racing_expert_full" in refused.output


@pytest.mark.slow
def test_records_short_recovery_drives(tmp_path):
    """Limitation L6.1a (ADR-120): whole laps from the exam's starts plus cut, too fast drives."""
    args = ["demo-record", "--random-starts", "30", "--start-lateral", "3", "--start-heading"]
    args += ["0.35", "--start-overspeed", "8", "--cut-after", "2", "--tag", "r"]
    result = runner.invoke(app, [*args, "--out-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    (folder,) = list(tmp_path.iterdir())
    episodes = DemoDataset.load(folder).meta["episodes"]
    assert [e["status"] for e in episodes[:10]] == ["finished"] * 10
    assert {e["status"] for e in episodes[10:]} == {"truncated", "crashed"}
    assert max(e["frames"] for e in episodes[10:]) == 60
    cut = sum(e["status"] == "truncated" for e in episodes)
    assert f"{cut} truncated" in result.stdout
