"""Saving and loading networks as ``.npz`` files (docs/ARCHITECTURE.md §6.8, network file v2).

An ``.npz`` file is a zip of named NumPy arrays. Numbers are stored as 64-bit floats, so loading
gives back exactly the numbers that were saved. Two kinds of network file exist:

* a **layered** file (network file v1, unchanged in v2): ``W0, b0, W1, b1, ...`` (layer by layer)
  plus ``spec``, the :class:`NetworkSpec` as a JSON string;
* a **DAG** file (new in v2, task 9B.4a, ADR-080), for a feed-forward network of any shape
  (``core/nn/dag.py``, a NEAT genome's phenotype): ``dag``, a JSON header ``{"format": 1,
  "n_inputs", "n_outputs", "activations"}``, and five arrays: ``nodes`` (the computing nodes' ids
  in evaluation order), ``biases`` (one per node), ``sources``, ``targets`` and ``weights`` (one
  entry per wire, in the order each node adds them up).

A reader tells them apart by their entries (``spec`` or ``dag``): :func:`load_any_network`
returns whichever kind the file holds. Example: 9B.2's network (inputs 0, 1; hidden 3; output 2;
wires 0 → 3 0.5, 1 → 3 −1.5, 3 → 2 2, 0 → 2 1; biases 0 and 0.5) is stored as nodes (3, 2),
biases (0, 0.5), sources (0, 1, 3, 0), targets (3, 3, 2, 2), weights (0.5, −1.5, 2, 1), and on
x = (2, 1) both the saved and the loaded network output 0.91794.
"""

import json
from pathlib import Path

import numpy as np

from neurodrive.core.nn.dag import DagNetwork
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec

NETWORK_FILE_VERSION = 2  # v1: layered files only; v2 adds DAG files (task 9B.4a, ADR-080)
DAG_FORMAT = 1  # the version of the DAG file's header and arrays

AnyNetwork = Network | DagNetwork


def save_network(network: Network, path: str | Path) -> None:
    """Write the layered ``network`` to ``path`` (the file name is used exactly as given)."""
    arrays: dict[str, np.ndarray] = {"spec": np.array(network.spec.to_json())}
    for layer, (w, b) in enumerate(zip(network.weights, network.biases, strict=True)):
        arrays[f"W{layer}"] = w
        arrays[f"b{layer}"] = b
    with open(path, "wb") as f:  # an open file stops NumPy from adding ".npz" to the name
        np.savez(f, **arrays)


def load_network(path: str | Path) -> Network:
    """Read a layered network written by :func:`save_network`.

    The spec comes from the file; every array must exist and match the spec's shapes, otherwise
    ``ValueError`` is raised (also for a DAG file, which has no layers). Pickled data is never
    loaded.
    """
    with np.load(path, allow_pickle=False) as data:
        if "spec" not in data.files:
            if "dag" in data.files:
                raise ValueError(
                    f"{path} holds a DAG network (no layers); read it with load_dag_network"
                )
            raise ValueError(f"{path} is not a network file: it has no 'spec' entry")
        spec = NetworkSpec.from_json(str(data["spec"]))
        weights, biases = [], []
        for layer in range(spec.n_layers):
            for name in (f"W{layer}", f"b{layer}"):
                if name not in data.files:
                    raise ValueError(f"{path} is missing array {name!r}")
            weights.append(data[f"W{layer}"])
            biases.append(data[f"b{layer}"])
    return Network(spec, weights, biases)  # checks the shapes against the spec


_DAG_ARRAYS = ("nodes", "biases", "sources", "targets", "weights")


def save_dag_network(network: DagNetwork, path: str | Path) -> None:
    """Write the DAG ``network`` to ``path``: the ``dag`` header and its five arrays."""
    header = {
        "format": DAG_FORMAT,
        "n_inputs": network.n_inputs,
        "n_outputs": network.n_outputs,
        "activations": list(network.activations),
    }
    arrays = {
        "dag": np.array(json.dumps(header)),
        "nodes": np.array(network.nodes, dtype=np.int64),
        "biases": np.asarray(network.biases, dtype=np.float64),
        "sources": np.array(network.sources, dtype=np.int64),
        "targets": np.array(network.targets, dtype=np.int64),
        "weights": np.asarray(network.weights, dtype=np.float64),
    }
    with open(path, "wb") as f:
        np.savez(f, **arrays)


def load_dag_network(path: str | Path) -> DagNetwork:
    """Read a DAG network written by :func:`save_dag_network`.

    The header must have a known ``format``; every array must exist with one dimension. The
    ``DagNetwork`` constructor then checks everything else (one bias and activation per node,
    one source, target and weight per wire, each wire's source before its target, finite
    numbers). Raises ``ValueError`` otherwise, also for a layered file.
    """
    with np.load(path, allow_pickle=False) as data:
        if "dag" not in data.files:
            if "spec" in data.files:
                raise ValueError(f"{path} holds a layered network; read it with load_network")
            raise ValueError(f"{path} is not a network file: it has no 'dag' entry")
        try:
            header = json.loads(str(data["dag"]))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: the 'dag' header is not valid JSON ({exc})") from None
        if not isinstance(header, dict) or header.get("format") != DAG_FORMAT:
            found = header.get("format") if isinstance(header, dict) else header
            raise ValueError(f"{path}: unknown DAG file format {found!r}")
        arrays = {}
        for name in _DAG_ARRAYS:
            if name not in data.files:
                raise ValueError(f"{path} is missing array {name!r}")
            arrays[name] = data[name]
            if arrays[name].ndim != 1:
                raise ValueError(f"{path}: array {name!r} must be one-dimensional")
    try:
        return DagNetwork(
            header["n_inputs"],
            header["n_outputs"],
            [int(n) for n in arrays["nodes"]],
            arrays["biases"],
            list(header["activations"]),
            [int(s) for s in arrays["sources"]],
            [int(t) for t in arrays["targets"]],
            arrays["weights"],
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: not a valid DAG network ({exc})") from None


def load_any_network(path: str | Path) -> AnyNetwork:
    """Read a network file of either kind: layered (``spec`` entry) or DAG (``dag`` entry)."""
    with np.load(path, allow_pickle=False) as data:
        kind = "dag" if "dag" in data.files else "layered"
    return load_dag_network(path) if kind == "dag" else load_network(path)


def save_any_network(network: AnyNetwork, path: str | Path) -> None:
    """Write a network of either kind to ``path``."""
    if isinstance(network, DagNetwork):
        save_dag_network(network, path)
    elif isinstance(network, Network):
        save_network(network, path)
    else:
        raise TypeError(f"cannot save a {type(network).__name__} as a network file")
