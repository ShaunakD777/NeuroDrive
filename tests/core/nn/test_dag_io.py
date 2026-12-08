"""Tests for the DAG network file (network file v2, task 9B.4a, ADR-080): the Brief's worked
example 3 bit for bit, random DAGs, the two kinds told apart, and damaged files refused."""

import json

import numpy as np
import pytest
from tests.core.nn.test_dag import example_a, random_dag

from neurodrive.core.nn.dag import DagNetwork, dag_forward
from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.io import (
    DAG_FORMAT,
    NETWORK_FILE_VERSION,
    load_any_network,
    load_dag_network,
    load_network,
    save_any_network,
    save_dag_network,
    save_network,
)
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng


def _same(a: DagNetwork, b: DagNetwork) -> None:
    assert (a.n_inputs, a.n_outputs) == (b.n_inputs, b.n_outputs)
    assert a.nodes == b.nodes and a.activations == b.activations
    assert a.sources == b.sources and a.targets == b.targets
    assert np.array_equal(a.biases, b.biases) and np.array_equal(a.weights, b.weights)


def test_worked_example_3_round_trip_bit_for_bit(tmp_path):
    net = example_a()
    path = tmp_path / "unit_0.npz"
    save_dag_network(net, path)
    with np.load(path, allow_pickle=False) as data:
        assert sorted(data.files) == ["biases", "dag", "nodes", "sources", "targets", "weights"]
        header = json.loads(str(data["dag"]))
        assert header == {
            "format": DAG_FORMAT,
            "n_inputs": 2,
            "n_outputs": 1,
            "activations": ["tanh", "tanh"],
        }
        assert data["nodes"].tolist() == [3, 2]
        assert data["sources"].tolist() == [0, 1, 3, 0]
        assert data["targets"].tolist() == [3, 3, 2, 2]
        assert data["weights"].tolist() == [0.5, -1.5, 2.0, 1.0]
        assert data["biases"].tolist() == [0.0, 0.5]
    loaded = load_dag_network(path)
    _same(net, loaded)
    out = dag_forward(loaded, [2.0, 1.0]).output
    assert out[0] == pytest.approx(0.91794, abs=1e-5)
    assert out[0] == dag_forward(net, [2.0, 1.0]).output[0]  # bit for bit
    assert loaded.n_parameters == 6


def test_random_dags_round_trip(tmp_path):
    rng = make_rng(7)
    for k in range(20):
        net = random_dag(rng, n_in=7, n_out=2)
        path = tmp_path / f"n{k}.npz"
        save_any_network(net, path)
        loaded = load_any_network(path)
        assert isinstance(loaded, DagNetwork)
        _same(net, loaded)
        x = rng.standard_normal((5, 7))
        assert np.array_equal(dag_forward(net, x).output, dag_forward(loaded, x).output)


def test_the_two_kinds_are_told_apart(tmp_path):
    layered = init_network(NetworkSpec(), make_rng(0))
    save_any_network(layered, tmp_path / "layered.npz")
    save_any_network(example_a(), tmp_path / "dag.npz")
    assert isinstance(load_any_network(tmp_path / "layered.npz"), Network)
    assert load_any_network(tmp_path / "layered.npz").equals(layered)
    assert isinstance(load_any_network(tmp_path / "dag.npz"), DagNetwork)
    with pytest.raises(ValueError, match="DAG network"):
        load_network(tmp_path / "dag.npz")
    with pytest.raises(ValueError, match="layered network"):
        load_dag_network(tmp_path / "layered.npz")
    with pytest.raises(TypeError):
        save_any_network("not a network", tmp_path / "x.npz")  # type: ignore[arg-type]
    assert NETWORK_FILE_VERSION == 2


def test_v1_layered_files_still_load(tmp_path):
    """A layered file written the v1 way (save_network) is a v2 file unchanged."""
    net = init_network(NetworkSpec(layer_sizes=(7, 2)), make_rng(3))
    save_network(net, tmp_path / "v1.npz")
    assert load_any_network(tmp_path / "v1.npz").equals(net)


def _write(path, **arrays):
    with open(path, "wb") as f:
        np.savez(f, **arrays)


def _good_arrays() -> dict:
    net = example_a()
    return {
        "dag": np.array(
            json.dumps({"format": 1, "n_inputs": 2, "n_outputs": 1, "activations": ["tanh"] * 2})
        ),
        "nodes": np.array(net.nodes),
        "biases": np.asarray(net.biases),
        "sources": np.array(net.sources),
        "targets": np.array(net.targets),
        "weights": np.asarray(net.weights),
    }


@pytest.mark.parametrize(
    "change, message",
    [
        ({"dag": np.array("not json")}, "not valid JSON"),
        ({"dag": np.array(json.dumps({"format": 99}))}, "unknown DAG file format"),
        ({"dag": np.array(json.dumps({"format": 1}))}, "not a valid DAG network"),
        ({"weights": None}, "missing array 'weights'"),
        ({"weights": np.array([0.5, -1.5, 2.0])}, "one source, target and weight"),
        ({"biases": np.array([[0.0, 0.5]])}, "one-dimensional"),
        ({"sources": np.array([0, 1, 3, 9])}, "does not exist"),
        ({"weights": np.array([0.5, np.nan, 2.0, 1.0])}, "finite"),
        ({"nodes": np.array([2, 3])}, "must come before"),
    ],
)
def test_damaged_files_are_refused(tmp_path, change, message):
    arrays = _good_arrays()
    for name, value in change.items():
        if value is None:
            del arrays[name]
        else:
            arrays[name] = value
    _write(tmp_path / "bad.npz", **arrays)
    with pytest.raises(ValueError, match=message):
        load_dag_network(tmp_path / "bad.npz")


def test_a_file_of_neither_kind_is_refused(tmp_path):
    _write(tmp_path / "other.npz", x=np.zeros(3))
    with pytest.raises(ValueError, match="no 'dag' entry"):
        load_dag_network(tmp_path / "other.npz")
    with pytest.raises(ValueError, match="no 'spec' entry"):
        load_any_network(tmp_path / "other.npz")
