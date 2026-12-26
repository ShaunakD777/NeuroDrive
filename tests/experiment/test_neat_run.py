"""Tests for NEAT runs (task 9B.4a, ADR-080): the config, a short run folder with DAG checkpoints,
exam cards and one line each of ``extra/population.jsonl`` and ``extra/species.jsonl`` per
generation, an exact resume through ``nd resume``, the command line, the database mirror, and the
server: a NEAT checkpoint replays exactly its exam drive, and the layered-network endpoints refuse
it in plain words."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from neurodrive.cli import app
from neurodrive.core.nn.dag import DagNetwork, dag_forward
from neurodrive.env.world import Status
from neurodrive.experiment.config import (
    ConfigError,
    NeatRunConfig,
    load_config,
    parse_config,
    resolved,
    to_neat_settings,
)
from neurodrive.experiment.db import DB_NAME, check, connect
from neurodrive.experiment.runner import learner_from_config, sweep_seeds, train_neat_run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.evolution.neat.genome import genome_from_dict
from neurodrive.learn.evolution.neat.learner import NeatLearner, NeatSettings
from neurodrive.learn.evolution.neat.phenotype import genome_to_network
from neurodrive.learn.evolution.neat.reproduction import ReproductionSettings
from neurodrive.learn.evolution.neat.speciation import SpeciationSettings
from neurodrive.learn.evolution.neat.variation import MutationSettings
from neurodrive.server.app import create_app
from neurodrive.server.live import LiveSession, TrackLibrary
from neurodrive.server.runs import RunLibrary

REPO = Path(__file__).resolve().parents[2]
runner = CliRunner()


def config_data(**overrides) -> dict:
    """A small NEAT config: 6 genomes, 1 start, 1 lap, 3 generations, exams off."""
    data = {
        "method": "neat",
        "tag": "small",
        "population": {"size": 6},
        "mutation": {"add_node_rate": 0.3, "add_connection_rate": 0.3},
        "fitness": {"start_fractions": [0.0], "lateral_offsets": [0.0], "target_laps": 1},
        "budget": {"units": 3},
        "exams": False,
    }
    return {**data, **overrides}


def metrics_of(store: RunStore) -> list[dict]:
    return [{k: v for k, v in m.items() if k != "wall_clock_s"} for m in store.read_metrics()]


def same_dag(a: DagNetwork, b: DagNetwork) -> bool:
    return (
        a.nodes == b.nodes
        and a.sources == b.sources
        and a.targets == b.targets
        and a.activations == b.activations
        and np.array_equal(a.weights, b.weights)
        and np.array_equal(a.biases, b.biases)
    )


# ── the config ──────────────────────────────────────────────────────────────────────────────


def test_the_shipped_config_is_the_learners_defaults():
    config = load_config(REPO / "configs" / "neat.yaml")
    assert isinstance(config, NeatRunConfig) and config.budget.units == 100
    settings = to_neat_settings(config)
    assert settings == NeatSettings()
    assert settings.population == 50 and settings.starts_per_network == 10  # ADR-080, D3A
    assert settings.speciation.normalise_from == 20  # D4A: the paper's rule, exposed
    assert load_config(REPO / "configs" / "neat.yaml", units=7).budget.units == 7


def test_a_neat_config_gets_its_defaults():
    config = parse_config({"method": "neat", "budget": {"units": 2}})
    assert to_neat_settings(config) == NeatSettings()
    assert config.fitness.track == "train_loop_01" and config.exams is True
    assert parse_config(resolved(config)) == config  # the run folder's config re-creates it


def test_every_setting_reaches_the_learner():
    config = parse_config(
        config_data(
            network={"output_activation": "linear"},
            population={"size": 9},
            speciation={
                "excess_coefficient": 2.0,
                "disjoint_coefficient": 1.5,
                "weight_coefficient": 0.5,
                "normalise_from": 0,
                "threshold": 2.0,
                "target_species": None,
                "threshold_step": 0.1,
                "threshold_min": 0.2,
            },
            reproduction={
                "elite": 2,
                "elite_min_size": 3,
                "survival_rate": 0.5,
                "min_parents": 1,
                "crossover_rate": 0.1,
                "disable_rate": 0.5,
                "stagnation_limit": 4,
                "protected_species": 1,
            },
            mutation={
                "perturb_rate": 0.5,
                "replace_rate": 0.2,
                "strength": 0.3,
                "weight_limit": 1.5,
                "add_node_rate": 0.1,
                "add_connection_rate": 0.2,
            },
            fitness={
                "start_fractions": [0.1, 0.6],
                "lateral_offsets": [0.5],
                "target_laps": 3,
                "formula": "progress",
            },
        )
    )
    s = to_neat_settings(config)
    assert (s.population, s.output_activation) == (9, "linear")
    assert s.speciation == SpeciationSettings(2.0, 1.5, 0.5, 0, 2.0, None, 0.1, 0.2)
    assert s.reproduction == ReproductionSettings(
        2, 3, 0.5, 1, 0.1, 0.5, 4, 1, MutationSettings(0.5, 0.2, 0.3, 1.5, 0.1, 0.2)
    )
    assert (s.start_fractions, s.lateral_offsets) == ((0.1, 0.6), (0.5,))
    assert (s.target_laps, s.fitness_formula) == (3, "progress")


@pytest.mark.parametrize(
    "change, message",
    [
        ({"population": {"size": 1}}, "population.size"),
        ({"population": {"elite": 2}}, "unknown field"),
        ({"network": {"layer_sizes": [7, 2]}}, "unknown field"),
        ({"network": {"output_activation": "softmax"}}, "unknown activation 'softmax'"),
        ({"speciation": {"threshold": 0.0}}, "speciation.threshold"),
        ({"speciation": {"weight_coefficient": -1.0}}, "speciation.weight_coefficient"),
        ({"speciation": {"target_species": 0}}, "speciation.target_species"),
        ({"reproduction": {"survival_rate": 0.0}}, "reproduction.survival_rate"),
        ({"reproduction": {"crossover_rate": 1.5}}, "reproduction.crossover_rate"),
        ({"mutation": {"perturb_rate": 0.8, "replace_rate": 0.3}}, "at most 1"),
        ({"mutation": {"strength": -0.1}}, "mutation.strength"),
        ({"fitness": {"track": "hairpins_01"}}, "held-out track"),
        ({"budget": {}}, "give at least one of"),
    ],
)
def test_bad_neat_configs_are_refused(change, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(config_data(**change))


def test_epochs_are_not_for_neat():
    with pytest.raises(ConfigError, match="--epochs is for toy and imitation configs"):
        parse_config(config_data(), epochs=3)
    assert parse_config(config_data(), units=9).budget.units == 9


# ── a short run with exams ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def examined(tmp_path_factory) -> RunStore:
    """A 2-generation NEAT run with exams on (the exam's 10 starts on the training track)."""
    folder = tmp_path_factory.mktemp("runs")
    data = config_data(
        exams=True,
        budget={"units": 2},
        fitness={"target_laps": 1},
        population={"size": 5},
    )
    return train_neat_run(parse_config(data), folder).store


@pytest.mark.slow
def test_a_short_run_writes_dag_checkpoints_exams_and_lines(examined):
    store = examined
    assert store.path.name.endswith("-neat-small") and store.read_meta()["status"] == "completed"
    metrics = store.read_metrics()
    population, species = store.read_extra_lines("population"), store.read_extra_lines("species")
    assert [m["unit"] for m in metrics] == [1, 2]
    assert [line["unit"] for line in population] == [1, 2] == [line["unit"] for line in species]
    assert all(len(line["fitness"]) == 5 for line in population)
    assert 0 < metrics[0]["env_steps_total"] < metrics[1]["env_steps_total"]
    assert metrics[1]["elite_drift"] == 0.0
    assert store.checkpoint_units() == store.exam_units()
    assert {0, 2} <= set(store.checkpoint_units())
    for unit in store.checkpoint_units():
        assert isinstance(store.load_checkpoint(unit), DagNetwork)
    # the checkpoint of unit g is generation g's champion, whose genome the line holds
    for line in population:
        if line["unit"] in store.checkpoint_units():
            genome = genome_from_dict(line["champion_genome"])
            assert same_dag(store.load_checkpoint(line["unit"]), genome_to_network(genome))
    with np.load(store.path / "checkpoints" / "unit_2.npz") as data:
        assert "dag" in data.files and "spec" not in data.files
    learner = learner_from_config(store.read_config())
    assert isinstance(learner, NeatLearner) and learner.settings.population == 5
    assert store.unit_array_names() == []  # no per-generation genome files (ADR-080, D2A)


@pytest.mark.slow
def test_nd_exam_and_the_database_mirror_take_dag_checkpoints(examined):
    store = examined
    answer = runner.invoke(app, ["exam", "--run", str(store.path), "--unit", "0"])
    assert answer.exit_code == 0, answer.output
    assert "train_loop_01 (train)" in answer.output
    assert check(store.path.parent) == []  # the mirror the runner wrote equals the folders
    conn = connect(store.path.parent / DB_NAME)
    row = conn.execute(
        "SELECT layer_sizes, n_parameters FROM checkpoints WHERE run_id = ? AND unit = 0",
        (store.path.name,),
    ).fetchone()
    conn.close()
    assert json.loads(row[0]) == {"dag": [7, 0, 2], "wires": 14} and row[1] == 16


@pytest.mark.slow
def test_a_replayed_neat_checkpoint_drives_exactly_its_exam_drive(examined):
    store = examined
    unit = store.checkpoint_units()[-1]
    session = LiveSession(TrackLibrary(REPO / "tracks"), RunLibrary(store.path.parent))
    command = {
        "type": "load_scenario",
        "track": "train_loop_01",
        "policy": "checkpoint",
        "checkpoint": {"run": store.path.name, "unit": unit},
    }
    replies = session.handle_text(json.dumps(command))
    # no layered network message: a dag_network one instead (api v1.31, task 9B.5)
    assert [r.type for r in replies] == ["scenario", "dag_network", "frame"]
    assert replies[0].network_kind == "dag" and replies[0].n_cars == 10
    frame = replies[2]
    assert frame.selected.trace is None and frame.selected.explain is None
    assert frame.selected.dag_trace is not None and frame.selected.dag_explain is not None
    world = session._world
    session._advance(10**7)
    assert world.done
    (part,) = [
        t for t in store.load_exam(unit).to_dict()["tracks"] if t["track"] == "train_loop_01"
    ]
    for car, episode in enumerate(part["episodes"]):
        assert Status(int(world.status[car])).name.lower() == episode["status"]
        assert float(world.progress[car]) == episode["progress_m"]  # to the last digit
    replies = session.handle_text(json.dumps({"type": "select_car", "index": 3}))
    assert [r.type for r in replies] == ["dag_network", "frame"]
    (answer,) = session.handle_text(json.dumps({"type": "what_if", "overrides": {"0": 1.0}}))
    assert answer.type == "explanation"  # since limitation L9.6 (ADR-132)
    assert answer.car == 3 and answer.dag_trace is not None and answer.trace is None


@pytest.mark.slow
def test_the_layered_endpoints_refuse_a_neat_checkpoint(examined):
    store = examined
    run = store.path.name
    with TestClient(create_app(runs_dir=store.path.parent)) as client:
        answer = client.get(f"/api/runs/{run}/checkpoints/0")
        assert answer.status_code == 400 and "NEAT" in answer.json()["detail"]
        answer = client.get(f"/api/runs/{run}/checkpoints/2/diff", params={"from": 0})
        assert answer.status_code == 400 and "NEAT" in answer.json()["detail"]
        assert client.get(f"/api/runs/{run}/exams/0").status_code == 200
        assert client.get(f"/api/runs/{run}/checkpoints").json()["units"] == (
            store.checkpoint_units()
        )


# ── resuming, determinism ───────────────────────────────────────────────────────────────────


def test_a_failed_run_resumes_exactly_through_nd_resume(tmp_path, monkeypatch):
    config = parse_config(config_data(budget={"units": 4}))
    reference = train_neat_run(config, tmp_path / "a").store
    original = NeatLearner.train_unit

    def fails_in_generation_3(self):
        if self.units == 2:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(NeatLearner, "train_unit", fails_in_generation_3)
    with pytest.raises(RuntimeError):
        train_neat_run(config, tmp_path / "b")
    monkeypatch.undo()
    (folder,) = [p for p in (tmp_path / "b").iterdir() if p.is_dir()]
    store = RunStore.open(folder)
    assert store.read_meta()["status"] == "failed" and len(store.read_metrics()) == 2
    # lines that a kill left behind after the saved state must be cut away on resume
    store.append_extra_line("population", {"unit": 3, "fitness": [9.9]})
    store.append_extra_line("species", {"unit": 3, "species": []})
    answer = runner.invoke(app, ["resume", "--run", str(folder)])
    assert answer.exit_code == 0, answer.output
    assert "status: completed after 4 units (2 were kept)" in answer.output
    assert metrics_of(store) == metrics_of(reference)
    for name in ("population", "species"):
        assert store.read_extra_lines(name) == reference.read_extra_lines(name)
    assert store.checkpoint_units() == reference.checkpoint_units()
    for unit in store.checkpoint_units():
        assert same_dag(store.load_checkpoint(unit), reference.load_checkpoint(unit))
    (state_a, _), (state_b, _) = store.load_state(), reference.load_state()
    assert state_a.info == state_b.info


@pytest.mark.slow
def test_the_same_config_twice_gives_the_same_run(tmp_path):
    config = parse_config(config_data())
    a = train_neat_run(config, tmp_path / "a").store
    b = train_neat_run(config, tmp_path / "b").store
    assert metrics_of(a) == metrics_of(b)
    assert a.read_extra_lines("population") == b.read_extra_lines("population")
    other = train_neat_run(parse_config(config_data(seed=1)), tmp_path / "c").store
    assert other.read_extra_lines("population") != a.read_extra_lines("population")


def test_a_checkpoint_drives_as_its_genome(tmp_path):
    store = train_neat_run(parse_config(config_data(budget={"units": 2})), tmp_path).store
    line = store.read_extra_lines("population")[-1]
    net = store.load_checkpoint(2)
    genome = genome_from_dict(line["champion_genome"])
    x = np.linspace(0.0, 1.0, 7)
    assert np.array_equal(
        dag_forward(net, x).output, dag_forward(genome_to_network(genome), x).output
    )


# ── the command line ────────────────────────────────────────────────────────────────────────


def test_nd_train_and_sweep(tmp_path):
    config_file = tmp_path / "small.yaml"
    config_file.write_text(yaml.safe_dump(config_data()), encoding="utf-8")
    answer = runner.invoke(
        app,
        ["train", "--config", str(config_file), "--units", "2", "--runs-dir", str(tmp_path / "r")],
    )
    assert answer.exit_code == 0, answer.output
    assert "-neat-small" in answer.output
    assert "status: completed after 2 generations" in answer.output
    assert "best fitness:" in answer.output
    refused = runner.invoke(app, ["train", "--config", str(config_file), "--epochs", "2"])
    assert refused.exit_code == 2 and "--epochs is for toy and imitation" in refused.output
    sweep = runner.invoke(
        app,
        ["sweep", "--config", str(config_file), "--seeds", "0-1", "--units", "1"]
        + ["--runs-dir", str(tmp_path / "s")],
    )
    assert sweep.exit_code == 0, sweep.output
    assert "-neat-small" in sweep.output and "best fitness: median" in sweep.output


def test_a_sweep_tags_every_seed_and_trains_neat(tmp_path):
    _, results = sweep_seeds(parse_config(config_data(budget={"units": 1})), [0, 1], tmp_path)
    assert [r.store.read_config()["tag"] for r in results] == ["small-s0", "small-s1"]
    assert [r.store.read_meta()["method"] for r in results] == ["neat", "neat"]
    assert all(len(r.store.read_extra_lines("species")) == 1 for r in results)
