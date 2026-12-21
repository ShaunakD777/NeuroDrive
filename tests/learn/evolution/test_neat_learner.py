"""Tests for the NEAT learner (learn/evolution/neat/learner.py, task 9B.4a, ADR-080).

Driving tests use small populations; the generation loop's bookkeeping is also tested with a
stand-in evaluation (a fitness computed from the genome's weights), which is deterministic like
driving and lets many generations run in a second."""

import json
from dataclasses import replace

import numpy as np
import pytest

from neurodrive.core.nn.dag import DagNetwork, dag_forward
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.track import Track
from neurodrive.env.world import Status
from neurodrive.learn.base import Learner, LearnerState, Resumable
from neurodrive.learn.evolution.neat import learner as neat_learner
from neurodrive.learn.evolution.neat.genome import genome_to_dict, minimal_genome
from neurodrive.learn.evolution.neat.innovation import InnovationTracker
from neurodrive.learn.evolution.neat.learner import (
    NeatLearner,
    NeatSettings,
    evaluate_dag_networks,
    speciation_state_from_dict,
    speciation_state_to_dict,
)
from neurodrive.learn.evolution.neat.phenotype import genome_to_network
from neurodrive.learn.evolution.neat.reproduction import ReproductionSettings
from neurodrive.learn.evolution.neat.speciation import SpeciationSettings
from neurodrive.learn.evolution.neat.variation import MutationSettings
from neurodrive.learn.evolution.random_search import Evaluation, RandomSearchSettings, evaluate

TRAIN = Track.from_json("tracks/train_loop_01.json")
HELDOUT = Track.from_json("tracks/hairpins_01.json")
TWO_STARTS = {"start_fractions": (0.0, 0.5), "lateral_offsets": (0.0,)}


def genomes_of(n: int, seed: int = 0):
    tracker = InnovationTracker(7, 2)
    rng = make_rng(seed)
    return [minimal_genome(tracker, rng) for _ in range(n)]


# ------------------------------------------------------------------------------ evaluation


def test_a_generation_scores_each_network_as_if_it_drove_alone():
    """One world with every network S times = each network in its own world, bit for bit."""
    nets = [genome_to_network(g) for g in genomes_of(4, seed=3)]
    settings = RandomSearchSettings(candidates=4, **TWO_STARTS)
    together = evaluate_dag_networks(nets, TRAIN, settings)
    steps = 0
    for i, net in enumerate(nets):
        alone = evaluate_dag_networks([net], TRAIN, settings)
        assert np.array_equal(alone.fitness, together.fitness[i : i + 1])
        assert np.array_equal(alone.per_start, together.per_start[i : i + 1])
        assert np.array_equal(alone.status, together.status[i : i + 1])
        steps += alone.env_steps
    assert steps == together.env_steps
    assert together.per_start.shape == (4, 2)


def test_the_minimal_start_scores_like_the_equal_layered_network():
    """The 7 x 2 start and the [7, 2] layered network with the same weights drive the same."""
    genomes = genomes_of(3, seed=1)
    layered = []
    for g in genomes:
        w = np.zeros((2, 7))
        for c in g.connections:
            w[c.target - 7, c.source] = c.weight
        layered.append(Network(NetworkSpec(layer_sizes=(7, 2)), [w], [np.zeros(2)]))
    spec = NetworkSpec(layer_sizes=(7, 2))
    settings = RandomSearchSettings(spec=spec, candidates=3, **TWO_STARTS)
    dag = evaluate_dag_networks([genome_to_network(g) for g in genomes], TRAIN, settings)
    mlp = evaluate(layered, TRAIN, settings)
    assert np.allclose(dag.fitness, mlp.fitness, rtol=0, atol=1e-6)
    assert np.array_equal(dag.status, mlp.status)


# ---------------------------------------------------------------- a stand-in evaluation


def fake_evaluation(networks: list[DagNetwork], track, settings) -> Evaluation:
    """Deterministic stand-in: F = mean |w| of a network's wires (>= 0), 10 car-steps each."""
    f = np.array([float(np.mean(np.abs(n.weights))) for n in networks])
    s = settings.starts_per_network
    n = len(networks)
    return Evaluation(
        fitness=f,
        per_start=np.repeat(f[:, None], s, axis=1),
        progress_frac=np.zeros((n, s)),
        status=np.full((n, s), int(Status.CRASHED), dtype=np.int8),
        finish_time=np.full((n, s), np.nan),
        env_steps=10 * n * s,
        distance=np.zeros((n, s)),
    )


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(neat_learner, "evaluate_dag_networks", fake_evaluation)


def small(n: int = 20, **reproduction) -> NeatSettings:
    mutation = MutationSettings(add_node_rate=0.2, add_connection_rate=0.3)
    return NeatSettings(
        population=n,
        **TWO_STARTS,
        reproduction=ReproductionSettings(mutation=mutation, **reproduction),
    )


def test_worked_example_1_champion_checkpoint_and_drift(monkeypatch):
    """N = 3, F = (0.4, 1.0, 0.5): genome 1 is the champion and the checkpoint; it is kept
    unchanged and scores 1.0 again, so the elite drift is 0 and the best does not fall."""
    scores = {}

    def evaluation(networks, track, settings):
        out = fake_evaluation(networks, track, settings)
        f = out.fitness.copy()
        for i, net in enumerate(networks):
            key = (net.sources, net.targets, tuple(net.weights), tuple(net.biases))
            if len(scores) < 3 and key not in scores:
                scores[key] = (0.4, 1.0, 0.5)[len(scores)]
            f[i] = scores.get(key, 0.1)
        return replace(out, fitness=f, env_steps=30)

    monkeypatch.setattr(neat_learner, "evaluate_dag_networks", evaluation)
    learner = NeatLearner(small(3), TRAIN, make_rng(0))
    first = learner.genomes
    r1 = learner.train_unit()
    assert r1.metrics["generation_best_fitness"] == 1.0 and r1.new_best
    assert r1.extra["population"]["champion"] == 1
    assert r1.extra["population"]["fitness"] == [0.4, 1.0, 0.5]
    assert learner.champion == first[1]
    assert np.array_equal(
        learner.current_networks()[0].weights, genome_to_network(first[1]).weights
    )
    assert first[1] in learner.genomes  # kept unchanged
    r2 = learner.train_unit()
    assert r2.metrics["elite_drift"] == 0.0
    assert r2.metrics["best_fitness"] == 1.0


def test_best_never_falls_and_elites_keep_their_fitness(fake):
    learner = NeatLearner(small(20), TRAIN, make_rng(2))
    best = -1.0
    for g in range(1, 31):
        r = learner.train_unit()
        m, line = r.metrics, r.extra["population"]
        assert m["best_fitness"] >= best
        best = m["best_fitness"]
        assert m["best_fitness"] == max(m["generation_best_fitness"], best)
        if g > 1:
            assert m["elite_drift"] == 0.0
            assert line["elite"] and line["champion"] in range(20)
        else:
            assert m["elite_drift"] is None and line["elite"] == []
        assert len(line["species"]) == len(line["fitness"]) == len(line["parameters"]) == 20
        assert m["species"] == len(set(line["species"])) == len(r.extra["species"]["species"])
        assert sum(s["seats"] for s in r.extra["species"]["species"]) == 20
        assert line["champion_genome"] == genome_to_dict(learner.champion)
        for genome in learner.genomes:
            learner.tracker.check(genome)
    assert m["max_hidden"] >= 1  # structure grew
    assert m["innovations"] > 14


def test_metrics_and_extra_lines_describe_the_generation(fake):
    learner = NeatLearner(small(12), TRAIN, make_rng(4))
    for _ in range(5):
        r = learner.train_unit()
    line, m = r.extra["population"], r.metrics
    f = np.array(line["fitness"])
    assert m["mean_fitness"] == pytest.approx(f.mean())
    assert m["worst_fitness"] == f.min()
    assert m["generation_best_fitness"] == f[line["champion"]] == f.max()
    hidden, wires, params = (np.array(line[k]) for k in ("hidden", "wires", "parameters"))
    assert np.array_equal(params, wires + hidden + 2)
    assert m["champion_parameters"] == params[line["champion"]]
    assert m["mean_parameters"] == pytest.approx(params.mean())
    assert r.env_steps == 10 * 12 * 2
    species = r.extra["species"]
    assert species["threshold"] == m["threshold"] > 0
    assert set(species) == {"threshold", "next_threshold", "species"}
    assert json.loads(json.dumps(r.extra)) == r.extra  # JSON-friendly


def test_the_checkpoint_before_the_first_unit_is_row_0():
    learner = NeatLearner(small(5), TRAIN, make_rng(0))
    net = learner.current_networks()[0]
    assert isinstance(net, DagNetwork)
    assert net.n_parameters == 16 and len(net.nodes) == 2
    x = np.linspace(0, 1, 7)
    assert np.array_equal(
        dag_forward(net, x).output, dag_forward(genome_to_network(learner.genomes[0]), x).output
    )


# ----------------------------------------------------------------------------- resuming


def through_json(state: LearnerState) -> LearnerState:
    """What the run folder does to a state: the info goes through JSON (no NaN)."""
    text = json.dumps(state.info, allow_nan=False)
    return LearnerState(arrays=dict(state.arrays), info=json.loads(text))


def snapshot(learner: NeatLearner) -> dict:
    return json.loads(json.dumps(learner.state().info))


def test_resume_continues_exactly(fake):
    settings = small(16)
    straight = NeatLearner(settings, TRAIN, make_rng(5))
    lines = [straight.train_unit() for _ in range(8)]
    cut = NeatLearner(settings, TRAIN, make_rng(5))
    for _ in range(4):
        cut.train_unit()
    saved = through_json(cut.state())
    resumed = NeatLearner(settings, TRAIN, make_rng(5))
    resumed.restore(saved)
    assert snapshot(resumed) == snapshot(cut)
    for k in range(4, 8):
        r = resumed.train_unit()
        assert r.metrics == lines[k].metrics
        assert r.extra == lines[k].extra
    assert snapshot(resumed) == snapshot(straight)
    assert resumed.tracker.state() == straight.tracker.state()


def test_resume_on_the_track_continues_exactly():
    settings = NeatSettings(population=6, **TWO_STARTS)
    straight = NeatLearner(settings, TRAIN, make_rng(1))
    results = [straight.train_unit() for _ in range(3)]
    cut = NeatLearner(settings, TRAIN, make_rng(1))
    cut.train_unit()
    resumed = NeatLearner(settings, TRAIN, make_rng(1))
    resumed.restore(through_json(cut.state()))
    for k in (1, 2):
        r = resumed.train_unit()
        assert r.metrics == results[k].metrics and r.env_steps == results[k].env_steps
    assert snapshot(resumed) == snapshot(straight)


def test_restore_refuses_another_state(fake):
    learner = NeatLearner(small(6), TRAIN, make_rng(0))
    learner.train_unit()
    state = through_json(learner.state())
    bad = LearnerState(info={**state.info, "version": 99})
    with pytest.raises(ValueError, match="state version"):
        NeatLearner(small(6), TRAIN, make_rng(0)).restore(bad)
    with pytest.raises(ValueError, match="6 genomes"):
        NeatLearner(small(7), TRAIN, make_rng(0)).restore(state)


def test_speciation_state_round_trip(fake):
    learner = NeatLearner(small(20), TRAIN, make_rng(3))
    for _ in range(6):
        learner.train_unit()
    data = json.loads(json.dumps(speciation_state_to_dict(learner.species_state)))
    assert speciation_state_from_dict(data) == learner.species_state


# ------------------------------------------------------------------------- determinism


def test_same_seed_same_run_other_seed_other_run(fake):
    a, b, c = (NeatLearner(small(12), TRAIN, make_rng(s)) for s in (8, 8, 9))
    for _ in range(4):
        ra, rb, rc = a.train_unit(), b.train_unit(), c.train_unit()
    assert ra.extra == rb.extra and snapshot(a) == snapshot(b)
    assert ra.extra != rc.extra


def test_a_new_best_is_reported_only_when_the_best_rises(fake):
    learner = NeatLearner(small(10), TRAIN, make_rng(6))
    best = None
    for _ in range(10):
        r = learner.train_unit()
        assert r.new_best == (best is None or r.metrics["generation_best_fitness"] > best)
        assert r.metrics["improved"] == r.new_best
        best = r.metrics["best_fitness"]


# ------------------------------------------------------------------------------ checks


def test_contract_and_refusals():
    learner = NeatLearner(small(4), TRAIN, make_rng(0))
    assert isinstance(learner, Learner) and isinstance(learner, Resumable)
    assert learner.name == "neat" and learner.feedback_kind == "episode_score"
    with pytest.raises(ValueError, match="held-out"):
        NeatLearner(small(4), HELDOUT, make_rng(0))
    with pytest.raises(ValueError, match="at least 2"):
        NeatSettings(population=1)
    with pytest.raises(ValueError, match="unknown activation"):
        NeatSettings(output_activation="nope")
    with pytest.raises(ValueError, match="fitness formula"):
        NeatSettings(fitness_formula="speed")
    with pytest.raises(TypeError):
        NeatSettings(speciation={"threshold": 3.0})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_dag_networks([], TRAIN, RandomSearchSettings())


def test_settings_reach_speciation_and_the_start(fake):
    settings = NeatSettings(
        population=8,
        **TWO_STARTS,
        output_activation="linear",
        speciation=SpeciationSettings(threshold=0.01, target_species=None),
        reproduction=ReproductionSettings(mutation=MutationSettings(weight_limit=0.1)),
    )
    learner = NeatLearner(settings, TRAIN, make_rng(0))
    assert all(n.activation == "linear" for g in learner.genomes for n in g.nodes)
    assert all(abs(c.weight) <= 0.1 for g in learner.genomes for c in g.connections)
    r = learner.train_unit()
    assert r.metrics["species"] == 8  # a tiny fixed threshold: every genome its own species
    assert r.extra["species"]["next_threshold"] == 0.01
