"""Guards for Study S8b (task 9B.6, ADR-082): every new arm is its shipped config with exactly the
listed changes, the GA arm is S8a's GA and only that; network size K, the training lap L with its
time-limit rule and the small GA's mutation rate on the Brief's worked examples; every hypothesis
rule on hand-made results, including results where it must fail; T1 and G2 paired; the failure
pick; and real NEAT and NEAT-fixed run folders of one seed read the way the study reads them."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.io import load_any_network, save_any_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.experiment.compare import BUDGETS, Checkpoint, RunSeries
from neurodrive.experiment.config import load_config, resolved
from neurodrive.experiment.runner import train_neat_run
from neurodrive.learn.evolution.neat.genome import ConnectionGene, minimal_genome
from neurodrive.learn.evolution.neat.innovation import InnovationTracker
from neurodrive.learn.evolution.neat.phenotype import genome_to_network
from neurodrive.learn.evolution.neat.variation import _rebuild, split_node

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def study():
    return _load("study_s8b")


def _flat(data: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in data.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def _checkpoint(unit, e=0.0, t=0.0, train_p=0.0, p=0.0) -> Checkpoint:
    budget = dict.fromkeys(BUDGETS, 0.0)
    budget.update(env_steps=e, unit=float(unit))
    exam = {
        "training_completion": t,
        "training_progress": train_p,
        "heldout_completion": 0.0,
        "heldout_progress": p,
        "heldout_crash": 0.0,
    }
    return Checkpoint(unit, budget, exam, 0)


# ── the arms ────────────────────────────────────────────────────────────────────────────────


def test_every_new_arm_is_its_shipped_config_with_exactly_the_listed_changes(study):
    for arm in study.NEW_ARMS:
        spec = study.ARMS[arm]
        shipped = _flat(resolved(load_config(spec["config"])))
        made = _flat(resolved(study.study_config(arm, 23)))
        changed = {k for k in shipped.keys() | made.keys() if shipped.get(k) != made.get(k)}
        assert changed == set(spec["changes"]) | {"seed", "tag"}, arm
        assert made["seed"] == 23 and made["tag"] == f"s8b-{arm}-s23"
        assert made["budget.env_steps"] == 40_000_000 and made["budget.units"] is None
        assert made["fitness.track"] == "train_loop_01"
        assert spec["study"] == "S8b"
    fixed = _flat(resolved(study.study_config("neat_fixed", 20)))
    # structure off means BOTH structural mutations off (a planted-bug guard)
    assert fixed["mutation.add_node_rate"] == 0.0 and fixed["mutation.add_connection_rate"] == 0.0
    grow = _flat(resolved(study.study_config("neat", 20)))
    assert grow["mutation.add_node_rate"] > 0 and grow["mutation.add_connection_rate"] > 0
    small = _flat(resolved(study.study_config("ga_small", 20)))
    assert small["network.layer_sizes"] == [7, 2]
    assert small["variation.mutation_rate"] == pytest.approx(0.5425)


def test_the_ga_arm_is_s8as_ga_and_only_that(study):
    s8a = _load("study_s8a")
    assert study.ARMS["ga"]["study"] == "S8a" == s8a.STUDY
    assert study.ARMS["ga"]["config"] == s8a.ARMS["ga"]["config"]
    assert study.ARMS["ga"]["changes"] == s8a.ARMS["ga"]["changes"]
    assert study.tag_of("ga", 21) == s8a.tag_of("ga", 21) == "s8a-ga-s21"
    assert study.SEEDS == s8a.SEEDS  # the same seeds, budget and exam as the reused runs
    assert study.BUDGET_STEPS == s8a.BUDGET_STEPS
    # which runs are read: S8a's GA, S8b's new arms, nothing else
    assert study.arm_of("s8a-ga-s21", "S8a") == "ga"
    assert study.arm_of("s8a-ga-s21", "S8b") is None
    assert study.arm_of("s8a-es-s21", "S8a") is None
    assert study.arm_of("s8b-neat-s21", "S8b") == "neat"
    assert study.arm_of("s8b-neat_fixed-s21", "S8b") == "neat_fixed"
    assert study.arm_of("s8b-ga_small-s21", "S8b") == "ga_small"
    assert study.arm_of("s8b-neat-s21", "S8a") is None
    assert study.arm_of("e2e", None) is None  # the browser tests' NEAT run
    assert study.arm_of("first-s0", "9B4a-first") is None  # 9B.4a's first runs
    assert study.arm_of("s8b-neat-s2x", "S8b") is None


def test_the_seeds_are_fresh_for_neat_and_the_small_ga(study):
    assert study.SEEDS == tuple(range(20, 30))
    assert not {0, 1} & set(study.SEEDS)  # 9B.4a's NEAT runs and the e2e run


# ── size, lap, mutation rate: the worked examples ───────────────────────────────────────────


def test_network_size_on_worked_example_1(study, tmp_path):
    """Start K 16; split wire 0 (input 0 -> steer): K 18, H 1; join input 3 -> the new neuron:
    K 19. Read from the network, and from a saved and loaded checkpoint file."""
    tracker = InnovationTracker(7, 2)
    start = minimal_genome(tracker, make_rng(0))
    grown, split = split_node(start, 0, tracker)
    joined = _rebuild(
        grown,
        list(grown.nodes),
        [*grown.connections, ConnectionGene(tracker.connection(3, split.node), 3, split.node, 0.5)],
    )
    expected = [(start, 16, 0), (grown, 18, 1), (joined, 19, 1)]
    for genome, k, h in expected:
        network = genome_to_network(genome)
        assert study.network_size(network) == {"K": k, "H": h}
        assert genome.n_parameters == k  # the learner's champion_parameters agrees
        path = tmp_path / f"unit_{k}.npz"
        save_any_network(network, path)
        assert study.network_size(load_any_network(path)) == {"K": k, "H": h}
    grew = study.what_grew(genome_to_network(start), genome_to_network(joined))
    assert grew["new_neurons"] == [split.node]
    assert sorted(map(tuple, grew["new_wires"])) == sorted(
        [(0, split.node), (split.node, 7), (3, split.node)]
    )
    assert grew["removed_wires"] == [[0, 7]]
    assert grew["hidden"] == [
        {"node": split.node, "from": ["ray_far_left", "ray_right"], "to": ["steer"]}
    ]


def test_layered_sizes(study):
    large = Network.zeros(NetworkSpec((7, 16, 16, 2)))
    small = Network.zeros(NetworkSpec((7, 2)))
    assert study.network_size(large) == {"K": 434, "H": 32}
    assert study.network_size(small) == {"K": 16, "H": 0}
    assert study.LARGE_K == 434 and study.START_K == 16


def test_the_small_gas_mutation_rate_on_worked_example_3(study):
    assert study.GA_SMALL_MUTATION_RATE == pytest.approx(0.5425)
    # the same expected number of moved genes per child on both networks: about 8.7
    assert 0.02 * 434 == pytest.approx(study.GA_SMALL_MUTATION_RATE * 16)
    assert 0.98**16 == pytest.approx(0.724, abs=1e-3)  # why the shipped p would not do


def test_the_training_lap_and_t1_on_worked_example_2(study):
    assert study.lap_or_limit(None) == 92.0  # never 0: a non-finisher is not the fastest
    assert study.lap_or_limit(31.5) == 31.5
    fixed = [study.lap_or_limit(x) for x in (33.0, 35.0, None)]
    grow = [study.lap_or_limit(x) for x in (31.0, 36.0, 34.0)]
    d = study.paired(fixed, grow)
    assert d["per_seed"] == pytest.approx([2.0, -1.0, 58.0])
    assert d["estimate"] == pytest.approx(2.0)


def test_log_e_lap_is_s8as(study):
    assert study.NEVER_LOG == pytest.approx(8.6021, abs=1e-4)
    assert study.log_e_lap(math.inf) == pytest.approx(8.6021, abs=1e-4)
    assert study.log_e_lap(3e6) == pytest.approx(6.4771, abs=1e-4)


def test_the_rule_reads_no_held_out_number(study):
    run = RunSeries(
        "run",
        "neat",
        "group",
        20,
        1,
        (
            _checkpoint(0, train_p=0.02, p=0.9),
            _checkpoint(2, t=1.0, train_p=1.0, p=0.1),
            _checkpoint(9, t=1.0, train_p=1.0, p=0.95),
        ),
        None,
    )
    assert study.chosen(run).unit == 2
    assert study.e_lap(run) == 0.0  # the first T = 1 checkpoint's steps (0 in this stand-in)


# ── the hypotheses ──────────────────────────────────────────────────────────────────────────


def _record(seed, e_lap, p_rule, p_last, k_last=16, l_last=33.0):
    return {
        "seed": seed,
        "e_lap": e_lap,
        "rule": {"P": p_rule, "K": 16, "L": 40.0},
        "last": {"P": p_last, "K": k_last, "L": l_last},
    }


def _supporting():
    """Results built so that every pre-registered rule holds."""
    s = list(range(20, 30))
    return {
        "neat": [
            _record(x, 5e5 + 1e4 * i, 0.3 + 0.01 * i, 0.2, 20 + i, 30.0) for i, x in enumerate(s)
        ],
        "neat_fixed": [_record(x, 6e5, 0.3, 0.3, 16, 33.0) for x in s],
        "ga_small": [_record(x, 2e6, 0.25 + 0.01 * i, 0.2) for i, x in enumerate(s)],
        "ga": [_record(x, 4e6 + 1e5 * i, 0.15 + 0.01 * i, 0.1) for i, x in enumerate(s)],
    }


NAMES = ("L1", "C1", "T1", "G2", "G1", "Z1", "R3")


def test_every_hypothesis_holds_on_results_built_to_support_it(study):
    h = study.hypotheses(_supporting())
    assert {k: v["supported"] for k, v in h.items()} == dict.fromkeys(NAMES, True)
    neat = (math.log10(5.4e5) + math.log10(5.5e5)) / 2
    ga = (math.log10(4.4e6) + math.log10(4.5e6)) / 2
    assert h["L1"]["estimate"] == pytest.approx(neat - ga)
    assert h["C1"]["per_seed"] == pytest.approx([4.0 + i for i in range(10)])  # K - 16
    assert h["T1"]["per_seed"] == pytest.approx([3.0] * 10)


def test_the_rules_fail_when_the_results_say_otherwise(study):
    def failing(change) -> dict:
        r = _supporting()
        change(r)
        return study.hypotheses(r)

    def never(r):
        for x in r["neat"][:6]:
            x["e_lap"] = math.inf

    h = failing(never)
    assert not h["L1"]["supported"] and h["L1"]["estimate"] > 0

    def no_growth(r):
        for x in r["neat"]:
            x["last"]["K"] = 16

    assert not failing(no_growth)["C1"]["supported"]

    def same_lap(r):
        for x in r["neat"]:
            x["last"]["L"] = 33.0

    assert not failing(same_lap)["T1"]["supported"]

    def same_generality(r):
        for x in r["neat"]:
            x["last"]["P"] = 0.3

    assert not failing(same_generality)["G2"]["supported"]

    def neat_like_ga(r):
        for x, g in zip(r["neat"], r["ga"], strict=True):
            x["rule"]["P"] = g["rule"]["P"]

    assert not failing(neat_like_ga)["G1"]["supported"]

    def small_like_large(r):
        for x, g in zip(r["ga_small"], r["ga"], strict=True):
            x["rule"]["P"] = g["rule"]["P"]

    assert not failing(small_like_large)["Z1"]["supported"]

    def kept(r):
        for x in r["neat"]:
            x["last"]["P"] = x["rule"]["P"] + 0.05

    assert not failing(kept)["R3"]["supported"]


def test_t1_and_g2_are_paired_by_seed(study):
    """Each seed's neat lap is 1 s faster than its own neat_fixed lap, while the seeds spread from
    25 to 43 s: a paired test sees it, an unpaired one would not. The same for P in G2."""
    r = _supporting()
    for i, (g, f) in enumerate(zip(r["neat"], r["neat_fixed"], strict=True)):
        g["last"]["L"] = 25.0 + 2 * i
        f["last"]["L"] = g["last"]["L"] + 1.0
        g["last"]["P"] = 0.1 + 0.08 * i
        f["last"]["P"] = g["last"]["P"] + 0.02
    h = study.hypotheses(r)
    assert h["T1"]["supported"] and h["T1"]["ci"] == pytest.approx([1.0, 1.0])
    assert h["G2"]["supported"] and h["G2"]["ci"] == pytest.approx([0.02, 0.02])
    unpaired = study.unpaired(
        [f["last"]["L"] for f in r["neat_fixed"]], [g["last"]["L"] for g in r["neat"]]
    )
    assert unpaired["ci"][0] < 0 < unpaired["ci"][1]  # what an unpaired T1 would have said


def test_t1_needs_the_same_seeds_in_both_neat_arms(study):
    r = _supporting()
    r["neat_fixed"][0]["seed"] = 99
    with pytest.raises(ValueError, match="same seeds"):
        study.hypotheses(r)


# ── the failure pick ────────────────────────────────────────────────────────────────────────


def test_the_failure_pick_is_the_most_grown_network(study):
    def rec(seed, h, k):
        return {
            "seed": seed,
            "run_id": f"run-{seed}",
            "rule": {"unit": 3},
            "last": {"unit": 80, "H": h, "K": k},
        }

    pick = study.pick_failure([rec(24, 1, 19), rec(22, 2, 21), rec(21, 2, 23), rec(20, 2, 23)])
    assert (pick["seed"], pick["run_id"], pick["H"], pick["K"]) == (20, "run-20", 2, 23)
    assert (pick["last_unit"], pick["rule_unit"]) == (80, 3)
    pick = study.pick_failure([rec(24, 0, 16), rec(22, 0, 18)])  # nothing grew a neuron
    assert pick["seed"] == 22


def test_the_worst_held_out_episode(study):
    def ep(i, p):
        return {"start_index": i, "progress_frac": p}

    card = {
        "tracks": [
            {"track": "train_loop_01", "split": "train", "episodes": [ep(0, 0.0)]},
            {"track": "sweeper_01", "split": "heldout", "episodes": [ep(0, 0.2), ep(3, 0.05)]},
            {"track": "hairpins_01", "split": "heldout", "episodes": [ep(4, 0.05), ep(5, 0.3)]},
        ]
    }
    worst = study.worst_heldout_episode(card)
    # a tie at 0.05: hairpins_01 comes before sweeper_01 in the exam; the training track never
    assert (worst["track"], worst["start_index"]) == ("hairpins_01", 4)


# ── real run folders ────────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_real_neat_and_neat_fixed_runs_of_one_seed(study, tmp_path):
    stores = {}
    for arm in ("neat", "neat_fixed"):
        data = resolved(study.study_config(arm, 20))
        data["budget"] = {"units": 3, "env_steps": None, "wall_clock_s": None}
        stores[arm] = train_neat_run(
            study.parse_config(data), tmp_path, extra_meta={"study": "S8b"}
        ).store
    grow, fixed = (stores[a].read_metrics() for a in ("neat", "neat_fixed"))

    def scored(m):  # what generation 1 scored; ``innovations`` already counts its breeding
        return {k: v for k, v in m.items() if k not in ("wall_clock_s", "innovations")}

    assert scored(grow[0]) == scored(fixed[0])  # the same first population: paired by seed
    first = [s.read_extra_lines("population")[0] for s in stores.values()]
    assert first[0]["fitness"] == first[1]["fitness"]
    assert all(m["champion_parameters"] == 16 for m in fixed)
    assert all(m["max_hidden"] == 0 and m["innovations"] == 14 for m in fixed)
    for store in stores.values():
        record = study.run_record(store.path)
        metrics = store.read_metrics()
        by_unit = {m["unit"]: m for m in metrics}
        last = record["last"]
        assert last["unit"] == 3 and record["generations"] == 3
        assert last["K"] == by_unit[3]["champion_parameters"]
        assert last["H"] == by_unit[3]["champion_hidden"]
        card = json.loads((store.path / "exams" / "unit_3.json").read_text(encoding="utf-8"))
        assert last["L"] == study.lap_or_limit(card["training"]["median_best_lap_s"])
        assert last["P"] == record["series"].checkpoints[-1].exam["heldout_progress"]
        assert record["native"]["champion_parameters"] == [
            m["champion_parameters"] for m in metrics
        ]
        assert set(record["grew"]) == {"new_neurons", "new_wires", "removed_wires", "hidden"}
        lapped = [
            c.unit for c in record["series"].checkpoints if c.exam["training_completion"] >= 1.0
        ]
        assert record["e_lap"] == (by_unit[lapped[0]]["env_steps_total"] if lapped else math.inf)
        assert np.isfinite(record["training_wall_clock_s"])
    with pytest.raises(SystemExit, match="exactly one"):  # two runs are not the whole study
        study.find_runs(tmp_path)
