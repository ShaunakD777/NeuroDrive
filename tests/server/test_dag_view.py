"""Tests for the Network view of DAG networks on the server side (task 9B.5, ADR-081, api v1.31):
the ``dag_network`` message, the per-frame ``dag_trace`` and ``dag_explain``, the same numbers in
``moment`` answers, and ``GET runs/{id}/checkpoints/{unit}/dag_diff``.

The run folders are built by hand (no training): a NEAT checkpoint is just a DAG network file.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neurodrive.core.nn.dag import DagNetwork, dag_forward
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.experiment.store import RunStore
from neurodrive.explain.dag import dag_contributions, dag_receipt, dag_sensitivity
from neurodrive.server.app import create_app
from neurodrive.server.live import LiveSession, TrackLibrary
from neurodrive.server.runs import RunLibrary
from neurodrive.server.schemas import (
    DagExplanation,
    DagNetworkMessage,
    DagNetworkTrace,
    FrameMessage,
    MomentMessage,
)

TRACKS = Path(__file__).resolve().parents[2] / "tracks"
PAIRS = [(i, o) for i in range(7) for o in (7, 8)]


def minimal(seed: int) -> DagNetwork:
    """A 7 x 2 network with random weights: what a NEAT run starts from."""
    rng = make_rng(seed)
    return DagNetwork(
        7,
        2,
        [7, 8],
        rng.normal(scale=0.2, size=2),
        ["tanh", "tanh"],
        [s for s, _ in PAIRS],
        [t for _, t in PAIRS],
        rng.normal(scale=0.5, size=14),
    )


def grown(seed: int) -> DagNetwork:
    """The minimal network after a split of wire 3 -> 8 by node 13 and an added skip wire into
    node 13 from input 0: hidden node 13 at depth 1, output 8 at depth 2, output 7 at depth 1."""
    base = minimal(seed)
    weights = {p: float(w) for p, w in zip(PAIRS, base.weights, strict=True)}
    old = weights.pop((3, 8))
    weights[(3, 13)] = 1.0
    weights[(13, 8)] = old
    weights[(0, 13)] = 0.7
    weights[(0, 7)] += 0.25
    return DagNetwork(
        7,
        2,
        [7, 13, 8],
        [base.biases[0], 0.0, base.biases[1]],
        ["tanh"] * 3,
        [s for s, _ in weights],
        [t for _, t in weights],
        list(weights.values()),
    )


@pytest.fixture
def runs(tmp_path) -> Path:
    """A NEAT-like run with checkpoints 0 (minimal) and 4 (grown), and a layered run."""
    store = RunStore.create(tmp_path, "neat", "dagview", {})
    store.save_checkpoint(0, minimal(1))
    store.save_checkpoint(4, grown(1))
    layered = RunStore.create(tmp_path, "hand", "layered", {})
    spec = NetworkSpec(layer_sizes=(7, 2))
    layered.save_checkpoint(0, Network(spec, [np.zeros((2, 7))], [np.zeros(2)]))
    return tmp_path


def run_id(runs: Path, kind: str) -> str:
    (path,) = [p for p in runs.iterdir() if p.is_dir() and f"-{kind}-" in p.name]
    return path.name


def send(session: LiveSession, **command) -> list:
    return session.handle_text(json.dumps(command))


def replay(runs: Path, unit: int) -> tuple[LiveSession, list]:
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
    replies = send(
        session,
        type="load_scenario",
        track="train_loop_01",
        policy="checkpoint",
        checkpoint={"run": run_id(runs, "neat"), "unit": unit},
    )
    return session, replies


def expected(net: DagNetwork, obs: np.ndarray) -> tuple[DagNetworkTrace, DagExplanation]:
    """What the frame must carry, computed here from explain/ and core/ directly."""
    trace = dag_forward(net, obs)
    receipts = []
    for m, node in enumerate((7, 8)):
        r = dag_receipt(net, trace, node)
        receipts.append(
            {
                "output": m,
                "node": node,
                "sources": list(r.sources),
                "inputs": np.round(r.inputs, 4).tolist(),
                "contributions": np.round(r.contributions, 4).tolist(),
                "bias": round(r.bias, 4),
                "z": round(r.z, 4),
                "value": round(r.output, 4),
            }
        )
    return (
        DagNetworkTrace(
            node_ids=list(net.node_ids),
            values=np.round(trace.values, 4).tolist(),
            weighted_sums=np.round(trace.weighted_sums, 4).tolist(),
        ),
        DagExplanation.model_validate(
            {
                "receipts": receipts,
                "sensitivity": np.round(dag_sensitivity(net, obs), 4).tolist(),
                "contributions": np.round(dag_contributions(net, trace), 4).tolist(),
            }
        ),
    )


# ── the live session ───────────────────────────────────────────────────────────────────────────


def test_a_neat_replay_sends_its_dag_and_every_frame_its_trace_and_explanation(runs):
    net = grown(1)
    session, replies = replay(runs, 4)
    assert [r.type for r in replies] == ["scenario", "dag_network", "frame"]
    scenario, message, frame = replies
    assert scenario.network_kind == "dag"
    assert isinstance(message, DagNetworkMessage) and message.car == 0
    assert (message.n_inputs, message.n_outputs) == (7, 2)
    assert message.node_ids == [0, 1, 2, 3, 4, 5, 6, 7, 13, 8]
    assert message.depths == [0] * 7 + [1, 1, 2]
    assert message.sources == list(net.sources) and message.targets == list(net.targets)
    assert message.weights == np.round(net.weights, 4).tolist()
    assert message.biases == np.round(net.biases, 4).tolist()
    assert message.activations == ["tanh"] * 3
    assert frame.selected.trace is None and frame.selected.explain is None  # no layered fields
    for _ in range(3):
        obs = session._observe()[0]
        trace, explain = expected(net, obs)
        assert frame.selected.dag_trace == trace
        assert frame.selected.dag_explain == explain
        # the outputs are the action the car is given (rounded the same way)
        assert trace.values[-3] == round(float(dag_forward(net, obs).output[0]), 4)
        for _ in range(20):
            (frame,) = send(session, type="step")
    # the receipt of each output adds up to its z
    for receipt in frame.selected.dag_explain.receipts:
        assert sum(receipt.contributions) + receipt.bias == pytest.approx(receipt.z, abs=1e-3)


def test_selecting_a_car_sends_its_dag_again(runs):
    session, _ = replay(runs, 4)
    send(session, type="step")
    replies = send(session, type="select_car", index=6)
    assert [r.type for r in replies] == ["dag_network", "frame"]
    assert replies[0].car == 6 and replies[1].selected.index == 6
    obs = session._observe()[6]
    trace, explain = expected(grown(1), obs)
    assert replies[1].selected.dag_trace == trace and replies[1].selected.dag_explain == explain


def test_a_moment_carries_the_dag_trace_the_frame_showed(runs):
    session, _ = replay(runs, 4)
    send(session, type="select_car", index=2)
    frames: list[FrameMessage] = []
    for _ in range(12):
        (frame,) = send(session, type="step")
        frames.append(frame)
    for t in (1, 5, 10):
        (moment,) = send(session, type="inspect_step", step=t)
        assert isinstance(moment, MomentMessage)
        assert moment.trace is None and moment.explain is None
        assert moment.dag_trace == frames[t - 1].selected.dag_trace
        assert moment.dag_explain == frames[t - 1].selected.dag_explain


def test_layered_drivers_send_no_dag_fields(runs):
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
    replies = send(
        session,
        type="load_scenario",
        track="train_loop_01",
        policy="random_networks",
        n_cars=2,
        seed=1,
    )
    assert [r.type for r in replies] == ["scenario", "network", "frame"]
    frame = replies[2]
    assert frame.selected.trace is not None and frame.selected.explain is not None
    assert frame.selected.dag_trace is None and frame.selected.dag_explain is None
    send(session, type="step")
    (moment,) = send(session, type="inspect_step", step=0)
    assert moment.dag_trace is None and moment.dag_explain is None


def test_what_if_answers_for_a_dag(runs):
    """Limitation L9.6 (ADR-132): a NEAT car's network on a changed observation, with its DAG
    trace and explanation, the real answer in ``outputs`` and the straight-line guess."""
    session, _ = replay(runs, 4)
    (frame,) = send(session, type="pause")
    real = np.asarray(frame.selected.observation)
    (same,) = send(session, type="what_if", overrides={})
    assert same.trace is None and same.explain is None and same.dag_trace is not None
    assert same.outputs == same.base_outputs == same.predicted_outputs
    (answer,) = send(session, type="what_if", overrides={"1": 0.2})
    network = session._policy.network_of(frame.selected.index)
    tried = session._observe()[frame.selected.index].copy()
    tried[1] = 0.2
    trace = dag_forward(network, tried)
    np.testing.assert_allclose(answer.outputs, trace.output, atol=5e-5)
    base = dag_forward(network, session._observe()[frame.selected.index]).output
    np.testing.assert_allclose(answer.base_outputs, base, atol=5e-5)
    guess = base + dag_sensitivity(network, session._observe()[frame.selected.index]) @ (
        tried - session._observe()[frame.selected.index]
    )
    np.testing.assert_allclose(answer.predicted_outputs, guess, atol=5e-5)
    np.testing.assert_allclose(
        answer.dag_explain.contributions, dag_contributions(network, trace), atol=5e-5
    )
    assert answer.observation[1] == 0.2 and np.allclose(answer.observation[2:], real[2:], atol=1e-4)


# ── GET runs/{id}/checkpoints/{unit}/dag_diff ──────────────────────────────────────────────────


def test_the_dag_diff_of_a_split(runs):
    run = run_id(runs, "neat")
    old, new = minimal(1), grown(1)
    with TestClient(create_app(runs_dir=runs)) as client:
        base = f"/api/runs/{run}/checkpoints"
        answer = client.get(f"{base}/4/dag_diff", params={"from": 0})
        assert answer.status_code == 200, answer.text
        d = answer.json()
        assert (d["unit"], d["from_unit"]) == (4, 0)
        assert d["new_nodes"] == [13]
        assert d["removed_wires"] == [[3, 8]]
        pairs = list(zip(new.sources, new.targets, strict=True))
        assert [p for p, n in zip(pairs, d["wire_new"], strict=True) if n] == [
            (3, 13),
            (13, 8),
            (0, 13),
        ]
        e = pairs.index((0, 7))
        assert d["weight_delta"][e] == pytest.approx(0.25)
        assert d["max_abs_delta"] == pytest.approx(0.25)  # the only matching change
        assert d["weight_change"][e] == 1.0
        assert d["bias_new"] == [False, True, False] and d["bias_change"] == [0.0, 0.0, 0.0]
        assert len(d["weight_delta"]) == new.n_wires and old.n_wires == 14
        same = client.get(f"{base}/0/dag_diff", params={"from": 0}).json()
        assert same["max_abs_delta"] == 0.0 and not any(same["wire_new"])
        backwards = client.get(f"{base}/0/dag_diff", params={"from": 4}).json()
        assert backwards["new_nodes"] == [] and backwards["wire_new"].count(True) == 1  # 3 -> 8
        assert sorted(backwards["removed_wires"]) == [[0, 13], [3, 13], [13, 8]]
        assert client.get(f"{base}/9/dag_diff", params={"from": 0}).status_code == 404
        assert client.get(f"{base}/4/dag_diff").status_code == 422  # "from" is required
        layered = run_id(runs, "hand")
        refused = client.get(f"/api/runs/{layered}/checkpoints/0/dag_diff", params={"from": 0})
        assert refused.status_code == 400 and "layered" in refused.json()["detail"]
        # the layered diff still refuses a NEAT checkpoint, and says where to look instead
        old_diff = client.get(f"{base}/4/diff", params={"from": 0})
        assert old_diff.status_code == 400 and "dag_diff" in old_diff.json()["detail"]
