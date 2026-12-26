"""Tests for the noisy exam card (limitation L10.1b, ADR-134): an RL checkpoint's exam driven by
its policy with noise, beside the unchanged mean card.

What is checked: the action rule and the brief's worked examples; sigma from metrics line
max(1, u); S9's generator names; the card is the exam with that driver, one generator per track,
and repeatable; the runner writes a noisy card beside every RL mean card (checkpoint 0's after
line 1) and none for other methods; the mean cards are exactly ``run_exam``'s; ``cut_back``;
``nd exam --noisy``; Compare's noisy table; and ``reproduce.compare_runs``.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import child_rng, make_rng
from neurodrive.env.policies import MLPPolicy, network_policy
from neurodrive.env.track import Track
from neurodrive.experiment.compare import EXAM_METRICS, compare_series, run_series
from neurodrive.experiment.config import parse_config
from neurodrive.experiment.exam import (
    DEFAULT_TRACKS_DIR,
    EXAM_V1,
    ExamResult,
    exam_track,
    run_exam,
)
from neurodrive.experiment.noisy_exam import (
    NOISY_KIND,
    NoisyDriver,
    checkpoint_std,
    noise_rng,
    noise_stream,
    noisy_policy_ref,
    run_noisy_exam,
)
from neurodrive.experiment.reproduce import compare_runs
from neurodrive.experiment.runner import train_random_search_run, train_rl_run
from neurodrive.experiment.stats import summarise
from neurodrive.experiment.store import RunStore

cli = CliRunner()


@pytest.fixture(scope="module")
def network():
    return init_network(NetworkSpec(), make_rng(5))  # a random [7, 16, 16, 2] driver


# ── the driver, sigma and the generators ───────────────────────────────────────────────────────


def test_the_worked_example_of_one_noisy_action():
    mu, sigma, eps = np.array([0.30, 0.90]), np.array([0.05, 0.40]), np.array([-1.2, 0.6])
    np.testing.assert_allclose(np.clip(mu + sigma * eps, -1.0, 1.0), [0.24, 1.00])


def test_the_noisy_driver_is_the_mean_plus_seeded_clipped_noise(network):
    obs = make_rng(1).uniform(-1.0, 1.0, (4, 7))
    mean = MLPPolicy(network).act(obs)
    driver = NoisyDriver(network, [0.2, 0.4], noise_rng(10, 3, 0, "x"))
    eps = child_rng(make_rng(10), "s9-noise-3-0-x").standard_normal((4, 2))
    np.testing.assert_allclose(driver.act(obs), np.clip(mean + [0.2, 0.4] * eps, -1, 1), atol=1e-12)
    # an MLPPolicy of the mean network: the views see the mean network's own forward pass
    assert isinstance(driver, MLPPolicy) and driver.network is network
    assert driver.last_trace is not None
    np.testing.assert_array_equal(driver.last_trace.output, mean)
    assert np.abs(NoisyDriver(network, [50.0, 50.0], noise_rng(1, 0, 0, "x")).act(obs)).max() == 1


def test_sigma_is_that_of_metrics_line_max_1_u():
    lines = [{"unit": 1, "std": [0.5, 0.5]}, {"unit": 2, "std": [0.49, 0.52]}, {"unit": 3}]
    assert checkpoint_std(lines, 0) == checkpoint_std(lines, 1) == [0.5, 0.5]
    assert checkpoint_std(lines, 2) == [0.49, 0.52]
    for unit in (3, 4):  # a line without std, and no line at all
        with pytest.raises(ValueError, match="std"):
            checkpoint_std(lines, unit)


def test_the_generators_are_study_s9s():
    assert noise_stream(300, 0, "hairpins_01") == "s9-noise-300-0-hairpins_01"
    a = noise_rng(10, 300, 0, "hairpins_01").standard_normal(3)
    b = child_rng(make_rng(10), "s9-noise-300-0-hairpins_01").standard_normal(3)
    assert np.array_equal(a, b)
    ref = noisy_policy_ref("run-x", 7, [0.1, 0.2])
    assert ref == {
        "kind": NOISY_KIND,
        "run": "run-x",
        "unit": 7,
        "std": [0.1, 0.2],
        "noise": "s9-noise-7-0-<track>",
    }


def test_a_noisy_card_refuses_a_bad_sigma(network):
    for std in ([0.1], [0.1, 0.0]):
        with pytest.raises(ValueError, match="std"):
            run_noisy_exam(network, std, 0, 0, "r")


# ── the card ───────────────────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_the_noisy_card_is_the_exam_with_one_generator_per_track(network):
    std = [0.1, 0.3]
    card = run_noisy_exam(network, std, 10, 4, "run-x")
    assert card.exam_version == EXAM_V1.version and card.spec == EXAM_V1.to_dict()
    assert card.policy == noisy_policy_ref("run-x", 4, std)
    assert [t.track for t in card.tracks] == list(EXAM_V1.tracks)
    assert card.to_dict() == run_noisy_exam(network, std, 10, 4, "run-x").to_dict()  # repeatable
    # each track: exactly the batch drive with that track's own generator (S9's repeat 0)
    for part in card.tracks[:2]:
        track = Track.from_json(DEFAULT_TRACKS_DIR / f"{part.track}.json")
        rng = noise_rng(10, 4, 0, part.track)
        direct, _ = exam_track(track, lambda world, r=rng: NoisyDriver(network, std, r))
        assert direct.to_dict() == part.to_dict()
    mean = run_exam(lambda world: MLPPolicy(network), {})
    assert mean.tracks[0].episodes != card.tracks[0].episodes  # the noise changed the drives


# ── during training ────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def rl_runs(tmp_path_factory) -> Path:
    """Two updates of PPO with exams (checkpoints 0, 1, 2) and one unit of random search."""
    folder = tmp_path_factory.mktemp("noisy")
    data = {
        "method": "ppo",
        "seed": 3,
        "tag": "noisy",
        "environment": {"cars": 4, "target_laps": 1},
        "budget": {"units": 2},
    }
    train_rl_run(parse_config(data), folder)
    search = {
        "method": "random_search",
        "seed": 4,
        "tag": "noisy",
        "search": {"candidates_per_unit": 2},
        "budget": {"units": 1},
    }
    train_random_search_run(parse_config(search), folder)
    return folder


def store_of(folder: Path, method: str) -> RunStore:
    (path,) = [p for p in folder.iterdir() if f"-{method}-" in p.name]
    return RunStore.open(path)


@pytest.mark.slow
def test_the_runner_writes_a_noisy_card_beside_every_rl_mean_card(rl_runs):
    store = store_of(rl_runs, "ppo")
    units = store.exam_units()
    assert units == [0, 1, 2] and store.noisy_exam_units() == units
    metrics = store.read_metrics()
    for unit in units:
        network = store.load_checkpoint(unit)
        std = checkpoint_std(metrics, unit)
        noisy = store.load_noisy_exam(unit)
        assert noisy.to_dict() == run_noisy_exam(network, std, 3, unit, store.path.name).to_dict()
        # the mean card is exactly the exam of the mean network, as before
        ref = {"kind": "checkpoint", "run": store.path.name, "unit": unit}
        mean = run_exam(lambda world, n=network: network_policy(n), ref)
        assert store.load_exam(unit).to_dict() == mean.to_dict()
    assert checkpoint_std(metrics, 0) == [0.5, 0.5]  # checkpoint 0 drives with the first sigma
    assert not (store_of(rl_runs, "random_search").path / "noisy_exams").exists()


@pytest.mark.slow
def test_nd_exam_noisy_writes_the_same_card(rl_runs, tmp_path):
    source = store_of(rl_runs, "ppo")
    copy = tmp_path / source.path.name
    shutil.copytree(source.path, copy)
    shutil.rmtree(copy / "noisy_exams")
    out = cli.invoke(app, ["exam", "--run", str(copy), "--units", "1-5", "--noisy"])
    assert out.exit_code == 0, out.output
    assert out.stdout.count("noisy card: ") == 2 and NOISY_KIND in out.stdout
    for unit in (1, 2):
        made = json.loads((copy / "noisy_exams" / f"unit_{unit}.json").read_text("utf-8"))
        assert made == source.load_noisy_exam(unit).to_dict()
    assert RunStore.open(copy).exam_units() == [0, 1, 2]  # the mean cards are not touched
    search = store_of(rl_runs, "random_search").path
    refused = cli.invoke(app, ["exam", "--run", str(search), "--unit", "0", "--noisy"])
    assert refused.exit_code == 2 and "reinforcement-learning run" in refused.output
    both = cli.invoke(app, ["exam", "--run", str(copy), "--unit", "0", "--units", "0"])
    assert both.exit_code == 2 and "either --unit or --units" in both.output


def test_cut_back_forgets_later_noisy_cards(tmp_path):
    store = RunStore.create(tmp_path, "ppo", "cut", {"seed": 0})
    card = ExamResult(1, {}, {}, [], {}, {}, 0)
    for unit in (0, 1, 2):
        store.save_noisy_exam(unit, card)
    (store.path / "metrics.jsonl").write_text("", encoding="utf-8")
    store.save_checkpoint(0, init_network(NetworkSpec(), make_rng(0)))
    store.cut_back(1)
    assert store.noisy_exam_units() == [0, 1]


# ── reading the cards ──────────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_compare_shows_the_noisy_cards_at_the_rules_checkpoints(rl_runs):
    ppo, search = store_of(rl_runs, "ppo"), store_of(rl_runs, "random_search")
    series = [run_series(ppo), run_series(search)]
    assert all(c.noisy is not None for c in series[0].checkpoints)
    result = compare_series(series, "heldout_progress", "env_steps", "last")
    rl, other = result.groups
    assert rl.units == [2] and rl.noisy_units == [2]
    want = ppo.load_noisy_exam(2).to_dict()
    for name, (part, field) in EXAM_METRICS.items():
        assert rl.noisy_table[name] == summarise([float(want[part][field])])
    assert other.noisy_table is None and other.noisy_units == [None]
    # a run whose chosen checkpoint has no noisy card counts as missing
    (ppo.path / "noisy_exams" / "unit_2.json").rename(ppo.path / "noisy_exams" / "x.tmp")
    try:
        group = compare_series([run_series(ppo)], "heldout_progress", "env_steps", "last").groups[0]
        assert group.noisy_units == [None] and group.noisy_table is None
    finally:
        (ppo.path / "noisy_exams" / "x.tmp").rename(ppo.path / "noisy_exams" / "unit_2.json")


@pytest.mark.slow
def test_reproduce_compares_the_noisy_cards_the_stored_run_has(rl_runs, tmp_path):
    stored = store_of(rl_runs, "ppo").path
    again = tmp_path / "again"
    shutil.copytree(stored, again)
    assert not compare_runs(stored, again).differences
    # cards only in the run made again are fine (older runs have none) ...
    keep = tmp_path / "stored"
    shutil.copytree(stored, keep)
    (keep / "noisy_exams" / "unit_1.json").unlink()
    assert not compare_runs(keep, again).differences
    # ... but a stored card must be made again, and equal
    (again / "noisy_exams" / "unit_0.json").unlink()
    path = again / "noisy_exams" / "unit_2.json"
    card = json.loads(path.read_text("utf-8"))
    card["training"]["completion_rate"] += 0.5
    path.write_text(json.dumps(card), encoding="utf-8")
    found = {(d.file, d.unit) for d in compare_runs(stored, again).differences}
    assert found == {("noisy_exams/unit_0", 0), ("noisy_exams/unit_2.json", 2)}


# ── a run trained with squashed noise (limitation L10.6, ADR-135, D4c) ─────────────────────────


def test_the_squashed_noisy_driver_draws_tanh_of_z_plus_noise(network):
    obs = make_rng(1).uniform(-1.0, 1.0, (4, 7))
    driver = NoisyDriver(network, [0.2, 0.4], noise_rng(10, 3, 0, "x"), squash=True)
    eps = child_rng(make_rng(10), "s9-noise-3-0-x").standard_normal((4, 2))
    acted = driver.act(obs)
    z = driver.last_trace.weighted_sums[-1]
    np.testing.assert_allclose(acted, np.tanh(z + [0.2, 0.4] * eps), atol=1e-12)
    big = NoisyDriver(network, [50.0, 50.0], noise_rng(1, 0, 0, "x"), squash=True).act(obs)
    assert np.abs(big).max() <= 1.0
    np.testing.assert_array_equal(driver.last_trace.output, MLPPolicy(network).act(obs))
    assert noisy_policy_ref("r", 1, [0.1, 0.2], squash=True)["squash"] is True
    assert "squash" not in noisy_policy_ref("r", 1, [0.1, 0.2])  # every other card as before


@pytest.mark.slow
def test_a_squashed_runs_noisy_cards_drive_squashed(tmp_path):
    data = {
        "method": "ppo",
        "seed": 3,
        "tag": "squash",
        "environment": {"cars": 4, "target_laps": 1},
        "policy": {"squash": True},
        "budget": {"units": 1},
    }
    store = train_rl_run(parse_config(data), tmp_path).store
    assert store.read_config()["policy"]["squash"] is True
    metrics = store.read_metrics()
    assert 0.0 <= metrics[0]["saturated_share"] <= 1.0
    for unit in store.exam_units():
        card = store.load_noisy_exam(unit)
        assert card.policy["squash"] is True
        std = checkpoint_std(metrics, unit)
        again = run_noisy_exam(
            store.load_checkpoint(unit), std, 3, unit, store.path.name, squash=True
        )
        assert card.to_dict() == again.to_dict()
    unit = store.exam_units()[-1]
    shutil.rmtree(store.path / "noisy_exams")
    out = cli.invoke(app, ["exam", "--run", str(store.path), "--unit", str(unit), "--noisy"])
    assert out.exit_code == 0, out.output
    assert store.load_noisy_exam(unit).to_dict() == again.to_dict()
