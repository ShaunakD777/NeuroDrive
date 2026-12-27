"""Tests for GA and PPO runs that start from a pretrained run (task 11.2, ADR-089): finding and
pinning the run, what the run folder records, exact resume, refusals and the command line; since
limitation L11.6 (ADR-138) the run's own copy of its start network, which resume reads."""

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.core.nn.dag import DagNetwork
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.io import save_any_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.experiment.baselines import hand_neuron_network, load_hand_neuron
from neurodrive.experiment.config import (
    ConfigError,
    load_config,
    parse_config,
    resolved,
)
from neurodrive.experiment.reproduce import compare_runs
from neurodrive.experiment.runner import (
    learner_from_config,
    pin_pretrained,
    sweep_seeds,
    train_ga_run,
    train_rl_run,
)
from neurodrive.experiment.store import RunStore
from neurodrive.experiment.teachers import checkpoint_sha256, find_run
from neurodrive.learn.evolution.ga import GALearner
from neurodrive.learn.rl.ppo import PPOLearner

REPO = Path(__file__).resolve().parents[2]
runner = CliRunner()
DRIVER = hand_neuron_network(load_hand_neuron())  # a 7 -> 2 network that drives without training
SMALL = {
    "ga": {
        "network": {"layer_sizes": [7, 2]},
        "population": {"size": 4, "elite": 1},
        "variation": {"mutation_rate": 0.2, "mutation_strength": 0.05},
        "fitness": {"start_fractions": [0.0], "lateral_offsets": [0.0], "target_laps": 1},
    },
    "ppo": {
        "network": {"layer_sizes": [7, 2]},
        "environment": {"cars": 2, "target_laps": 1},
        "ppo": {"epochs": 2, "minibatches": 4},
    },
}
CLASSES = {"ga": GALearner, "ppo": PPOLearner}


def small(method: str, units: int = 3, **pretrained):
    section = {"run": "imitation-first", **pretrained}
    data = {"method": method, "tag": "tuned", "seed": 3, "budget": {"units": units}}
    return parse_config({**data, "exams": False, "pretrained": section, **SMALL[method]})


def train(config, runs_dir):
    return (train_ga_run if config.method == "ga" else train_rl_run)(config, runs_dir).store


def card(done: float, progress: float, steps: int) -> dict:
    return {
        "exam_version": 1,
        "training": {"completion_rate": done, "progress_frac_median": progress},
        "heldout": {"completion_rate": 0.0, "progress_frac_median": 0.0, "crash_rate": 0.0},
        "tracks": [{"split": "train", "episodes": [{"steps": steps}]}],
    }


def pretrained_run(runs: Path, hour: int = 9, tag: str = "first", status: str = "completed"):
    """A hand-written imitation run of 2 epochs; its cards make epoch 1 the rule's choice."""
    when = datetime(2026, 12, 1, hour, tzinfo=UTC)
    store = RunStore.create(runs, "imitation", tag, {"method": "imitation", "seed": 4}, when=when)
    (store.path / "exams").mkdir()
    beginner = init_network(DRIVER.spec, make_rng(8))
    for unit, network, done in ((0, beginner, 0.0), (1, DRIVER, 1.0), (2, beginner, 0.5)):
        store.save_checkpoint(unit, network)
        text = json.dumps(card(done, done, 10 * (unit + 1)))
        (store.path / "exams" / f"unit_{unit}.json").write_text(text, "utf-8")
        if unit:
            line = {"unit": unit, "demo_frames_total": 500, "wall_clock_s": 1.0}
            store.append_metrics(line)
    if status != "running":
        store.finish(status)
    return store


@pytest.fixture
def runs(tmp_path) -> Path:
    pretrained_run(tmp_path / "runs")
    return tmp_path / "runs"


def metrics_of(store: RunStore) -> list[dict]:
    return [{k: v for k, v in m.items() if k != "wall_clock_s"} for m in store.read_metrics()]


# ── the configs and finding the run ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["ga", "ppo"])
def test_the_shipped_configs_differ_from_the_plain_ones_only_in_the_start(method):
    tuned = resolved(load_config(REPO / "configs" / f"{method}_finetune.yaml"))
    plain = resolved(load_config(REPO / "configs" / f"{method}.yaml"))
    assert plain["pretrained"] is None
    assert tuned["pretrained"] == {"run": "imitation-default", "unit": None, "sha256": None}
    changed = {key for key in plain if plain[key] != tuned[key]}
    assert changed == {"pretrained", "seed", "tag"}


def test_only_the_ga_and_ppo_take_a_pretrained_section():
    for method in ("es", "reinforce", "actor_critic", "random_search", "neat"):
        data = {"method": method, "budget": {"units": 1}, "pretrained": {"run": "x"}}
        with pytest.raises(ConfigError, match="pretrained: unknown field"):
            parse_config(data)
    with pytest.raises(ConfigError, match=r"pretrained\.run"):
        small("ga", run="../elsewhere")
    with pytest.raises(ConfigError, match=r"pretrained\.sha256"):
        small("ga", sha256="abc")


def test_a_run_is_found_by_id_or_as_the_newest_completed_one(tmp_path):
    early = pretrained_run(tmp_path, hour=9)
    late = pretrained_run(tmp_path, hour=10)
    twin = pretrained_run(tmp_path, hour=10)  # the same second: "-2"
    pretrained_run(tmp_path, hour=11, status="failed")
    pretrained_run(tmp_path, hour=12, tag="first-more")
    assert twin.path.name == f"{late.path.name}-2"
    assert find_run(tmp_path, "imitation-first") == twin.path
    assert find_run(tmp_path, early.path.name) == early.path
    for name in ("imitation-none", "first", "ga-first"):
        with pytest.raises(FileNotFoundError, match="no run"):
            find_run(tmp_path, name)


@pytest.mark.parametrize("method", ["ga", "ppo"])
def test_the_start_is_pinned_exactly(runs, method):
    pinned, start = pin_pretrained(small(method), runs)
    folder = find_run(runs, "imitation-first")
    checksum = checkpoint_sha256(folder, 1)
    assert pinned.pretrained.model_dump() == {"run": folder.name, "unit": 1, "sha256": checksum}
    assert start.network.equals(DRIVER)
    assert start.source == {
        "run": folder.name,
        "unit": 1,  # the only checkpoint that finishes its training starts
        "method": "imitation",
        "seed": 4,
        "chosen_by": "training",
        "cost": {"env_steps": 0, "demo_frames": 500, "teacher_queries": 0},
        "selection_steps": 10 + 20 + 30,
        "sha256": checksum,
    }
    # a named checkpoint is used as it is
    named, other = pin_pretrained(small(method, unit=2), runs)
    assert named.pretrained.unit == 2 and not other.network.equals(DRIVER)
    learner = learner_from_config(resolved(pinned), runs_dir=runs)
    assert isinstance(learner, CLASSES[method])
    assert learner.current_networks()[0].equals(DRIVER)


# ── runs ────────────────────────────────────────────────────────────────────────────────────


def test_a_ga_run_keeps_at_least_the_pretrained_fitness(runs):
    store = train(small("ga"), runs)
    folder = find_run(runs, "imitation-first")
    assert store.read_config()["pretrained"]["run"] == folder.name
    assert store.read_meta()["pretrained"]["cost"]["demo_frames"] == 500
    assert store.load_checkpoint(0).equals(DRIVER)
    first = store.load_unit_arrays("generations", 1)["genomes"]
    assert np.array_equal(first[0], DRIVER.flatten())
    lines = store.read_extra_lines("population")
    start = lines[0]["fitness"][0]  # the pretrained network itself
    assert start > 0.9  # it drives almost the whole lap (a random network hardly moves)
    assert all(m["best_fitness"] >= start for m in store.read_metrics())
    rows = store.read_extra_lines("lineage")[0]["rows"]
    assert rows[0] == {"origin": "pretrained", "mutated": []}
    for row, record in zip(first, rows, strict=True):
        assert record["mutated"] == np.flatnonzero(row != first[0]).tolist()
    # the run's own budget holds only its own driving
    assert store.read_metrics()[-1]["demo_frames_total"] == 0


def test_a_ppo_run_drives_the_pretrained_network_first(runs):
    store = train(small("ppo", units=2), runs)
    assert store.load_checkpoint(0).equals(DRIVER)
    assert store.load_checkpoint(1).equals(DRIVER)  # unit 1's rollout was driven by it
    assert not store.load_checkpoint(2).equals(DRIVER)
    assert store.read_meta()["pretrained"]["unit"] == 1


@pytest.mark.slow
@pytest.mark.parametrize("method", ["ga", "ppo"])
def test_a_failed_run_resumes_exactly(method, runs, tmp_path, monkeypatch):
    shutil.copytree(runs, tmp_path / "b")
    reference = train(small(method, units=4), runs)
    cls, original = CLASSES[method], CLASSES[method].train_unit

    def fails_in_unit_3(self):
        if self.units == 2:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(cls, "train_unit", fails_in_unit_3)
    with pytest.raises(RuntimeError):
        train(small(method, units=4), tmp_path / "b")
    monkeypatch.undo()
    (folder,) = (tmp_path / "b").glob(f"*-{method}-tuned")
    answer = runner.invoke(app, ["resume", "--run", str(folder)])
    assert answer.exit_code == 0, answer.output
    store = RunStore.open(folder)
    assert metrics_of(store) == metrics_of(reference) and len(metrics_of(store)) == 4
    for name in reference.extra_line_names():
        assert store.read_extra_lines(name) == reference.read_extra_lines(name)
    assert store.load_checkpoint(4).equals(reference.load_checkpoint(4))


def test_a_sweep_pins_the_start_once(runs):
    _, results = sweep_seeds(small("ga", units=1), [1, 2], runs)
    metas = [r.store.read_meta()["pretrained"] for r in results]
    assert metas[0] == metas[1] and metas[0]["chosen_by"] == "training"
    first = [r.store.load_unit_arrays("generations", 1)["genomes"] for r in results]
    assert np.array_equal(first[0][0], first[1][0])  # the same network ...
    assert not np.array_equal(first[0][1:], first[1][1:])  # ... and each seed's own copies
    copies = [r.store.start_network_file().read_bytes() for r in results]  # L11.6: each its own
    assert copies[0] == copies[1]


# ── the start network's own copy (limitation L11.6, ADR-138) ───────────────────────────────


def killed_run(method: str, runs_dir: Path, monkeypatch) -> Path:
    """A 4-unit fine-tuned run in ``runs_dir`` whose process dies in unit 3, left as a killed
    process leaves it (status "running", no end time; the runner itself would write "failed")."""
    cls, original = CLASSES[method], CLASSES[method].train_unit

    def dies_in_unit_3(self):
        if self.units == 2:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(cls, "train_unit", dies_in_unit_3)
    with pytest.raises(RuntimeError):
        train(small(method, units=4), runs_dir)
    monkeypatch.undo()
    (folder,) = runs_dir.glob(f"*-{method}-tuned")
    RunStore.open(folder).update_meta(status="running", ended_at=None)
    return folder


def assert_same_run(reference: RunStore, folder: Path) -> None:
    """``folder`` equals the uninterrupted ``reference`` file by file (``compare_runs``: metrics
    without clocks, checkpoints by SHA-256, cards, extra files), over all 4 units."""
    comparison = compare_runs(reference.path, folder)
    assert comparison.same, [d.describe() for d in comparison.differences]
    assert comparison.units == 4 and len(RunStore.open(folder).read_metrics()) == 4
    assert RunStore.open(folder).read_meta()["status"] == "completed"
    for unit in reference.checkpoint_units():
        assert checkpoint_sha256(folder, unit) == checkpoint_sha256(reference.path, unit)


@pytest.mark.parametrize("method", ["ga", "ppo"])
def test_a_run_keeps_a_copy_of_its_start_network(runs, method):
    store = train(small(method, units=1), runs)
    pinned = store.read_config()["pretrained"]
    source = find_run(runs, "imitation-first") / "checkpoints" / f"unit_{pinned['unit']}.npz"
    copy = store.start_network_file()
    assert copy == store.path / "pretrained.npz"
    assert copy.read_bytes() == source.read_bytes()  # byte for byte, so the same checksum
    assert hashlib.sha256(copy.read_bytes()).hexdigest() == pinned["sha256"]
    assert not (store.path / "pretrained.tmp.npz").exists()


def test_a_run_from_random_weights_keeps_no_copy(tmp_path):
    data = {"method": "ppo", "tag": "plain", "budget": {"units": 1}, "exams": False}
    store = train_rl_run(parse_config({**data, **SMALL["ppo"]}), tmp_path).store
    assert store.start_network_file() is None
    assert not list(store.path.glob("pretrained*"))


@pytest.mark.parametrize("method", ["ga", "ppo"])
def test_the_learner_is_built_from_the_copy_when_the_first_run_is_gone(runs, tmp_path, method):
    store = train(small(method, units=1), runs)
    shutil.move(find_run(runs, "imitation-first"), tmp_path / "elsewhere")
    with pytest.raises(FileNotFoundError, match="no run"):  # without the run folder: as before
        learner_from_config(store.read_config(), runs_dir=runs)
    learner = learner_from_config(store.read_config(), runs_dir=runs, run=store.path)
    assert isinstance(learner, CLASSES[method])
    assert learner.current_networks()[0].equals(DRIVER)


def test_a_changed_copy_is_refused(runs):
    store = train(small("ppo", units=1), runs)
    other = init_network(NetworkSpec(layer_sizes=(7, 2)), make_rng(1))
    save_any_network(other, store.path / "pretrained.npz")
    with pytest.raises(ValueError, match="copy of the start network in run .* has changed"):
        learner_from_config(store.read_config(), runs_dir=runs, run=store.path)
    answer = runner.invoke(app, ["resume", "--run", str(store.path)])
    assert answer.exit_code == 2 and "has changed" in answer.output


@pytest.mark.slow
@pytest.mark.parametrize("method", ["ga", "ppo"])
def test_a_killed_run_resumes_without_its_first_run(method, runs, tmp_path, monkeypatch):
    shutil.copytree(runs, tmp_path / "b")
    reference = train(small(method, units=4), runs)
    folder = killed_run(method, tmp_path / "b", monkeypatch)
    shutil.move(find_run(tmp_path / "b", "imitation-first"), tmp_path / "elsewhere")
    answer = runner.invoke(app, ["resume", "--run", str(folder)])
    assert answer.exit_code == 0, answer.output
    assert_same_run(reference, folder)


@pytest.mark.slow
def test_a_run_without_the_copy_resumes_from_its_first_run_as_before(runs, tmp_path, monkeypatch):
    shutil.copytree(runs, tmp_path / "b")
    reference = train(small("ppo", units=4), runs)
    folder = killed_run("ppo", tmp_path / "b", monkeypatch)
    (folder / "pretrained.npz").unlink()  # as in every run made before limitation L11.6
    first = find_run(tmp_path / "b", "imitation-first")
    shutil.move(first, tmp_path / "elsewhere")
    gone = runner.invoke(app, ["resume", "--run", str(folder)])
    assert gone.exit_code == 2 and "no run" in gone.output  # today's refusal, nothing changed
    assert RunStore.open(folder).read_meta()["status"] == "running"
    shutil.move(tmp_path / "elsewhere", first)
    answer = runner.invoke(app, ["resume", "--run", str(folder)])
    assert answer.exit_code == 0, answer.output
    assert_same_run(reference, folder)


# ── refusals and the command line ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["ga", "ppo"])
def test_what_cannot_be_started_from_is_refused(runs, method):
    with pytest.raises(FileNotFoundError, match="no run 'imitation-gone'"):
        pin_pretrained(small(method, run="imitation-gone"), runs)
    with pytest.raises(ValueError, match="no checkpoint for unit 7"):
        pin_pretrained(small(method, unit=7), runs)
    # another shape than the config's
    big = resolved(small(method))
    big["network"]["layer_sizes"] = [7, 16, 16, 2]
    with pytest.raises(ValueError, match=r"holds a \[7, 2\] tanh / tanh network"):
        pin_pretrained(parse_config(big), runs)
    # a checkpoint that changed after the run was pinned
    pinned, _ = pin_pretrained(small(method), runs)
    store = RunStore.open(find_run(runs, "imitation-first"))
    store.save_checkpoint(1, init_network(NetworkSpec(layer_sizes=(7, 2)), make_rng(1)))
    with pytest.raises(ValueError, match="has changed: its checksum"):
        learner_from_config(resolved(pinned), runs_dir=runs)


def test_a_neat_network_is_refused(runs):
    store = RunStore.open(find_run(runs, "imitation-first"))
    wires = [(i, o) for i in range(7) for o in (7, 8)]
    store.save_checkpoint(
        1,
        DagNetwork(
            n_inputs=7,
            n_outputs=2,
            nodes=np.array([7, 8]),
            activations=("tanh", "tanh"),
            biases=np.zeros(2),
            sources=np.array([i for i, _ in wires]),
            targets=np.array([o for _, o in wires]),
            weights=np.zeros(14),
        ),
    )
    with pytest.raises(ValueError, match="NEAT network"):
        pin_pretrained(small("ga"), runs)


def test_nd_train_takes_the_run_on_the_command_line(runs, tmp_path):
    data = resolved(small("ga", units=1, run="imitation-other", unit=2))
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    command = ["train", "--config", str(path), "--runs-dir", str(runs)]
    missing = runner.invoke(app, command)
    assert missing.exit_code == 2 and "no run 'imitation-other'" in missing.output
    assert not list(runs.glob("*-ga-*"))  # refused before a folder was made
    answer = runner.invoke(app, [*command, "--pretrained", "imitation-first"])
    assert answer.exit_code == 0, answer.output
    folder = find_run(runs, "imitation-first")
    assert f"pretrained: checkpoint 1 of {folder.name}" in answer.output  # not the config's unit 2
    assert "0 environment steps and 500 demonstration frames" in answer.output
