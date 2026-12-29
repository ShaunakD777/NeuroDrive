"""Tests for the reproduction checks (task 12.6, ADR-097): a run made again from its config and
seed for fewer units is exactly the stored run's first units (the prefix property), and every kind
of planted difference is caught while clock times are not."""

import importlib.util
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from neurodrive.experiment.config import parse_config
from neurodrive.experiment.reproduce import (
    compare_runs,
    first_difference,
    last_unit,
    npz_difference,
    prefix_units,
    study_arms,
    tied_to_budget,
    without_timing,
)
from neurodrive.experiment.runner import train_ga_run
from neurodrive.experiment.store import RunStore

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "reproduce.py"


class Card:
    """A stand-in for an exam result: only what the comparison reads."""

    def __init__(self, ref):
        self.ref = ref

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"policy": self.ref, "score": 0.5}), encoding="utf-8")


def ga_config(units: int, seed: int = 0, exams: bool = False):
    """A small GA: 5 networks (1 elite), 1 start, 1 lap; exams off unless asked."""
    return parse_config(
        {
            "method": "ga",
            "tag": "small",
            "seed": seed,
            "population": {"size": 5, "elite": 1},
            "variation": {"mutation_rate": 0.1, "mutation_strength": 0.2},
            "fitness": {"start_fractions": [0.0], "lateral_offsets": [0.0], "target_laps": 1},
            "budget": {"units": units},
            "exams": exams,
        }
    )


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """A stored 4-generation run and the same config made again for 2 generations."""
    root = tmp_path_factory.mktemp("repro")
    stored = train_ga_run(ga_config(4), root / "stored").store.path
    again = train_ga_run(ga_config(2), root / "again").store.path
    return stored, again


def copy_of(run: Path, tmp_path: Path) -> Path:
    target = tmp_path / run.name
    shutil.copytree(run, target)
    return target


# ── the prefix property ─────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_a_run_made_again_for_fewer_units_is_the_stored_runs_first_units(pair):
    stored, again = pair
    assert last_unit(stored) == 4 and last_unit(again) == 2
    result = compare_runs(stored, again)
    assert result.same, [d.describe() for d in result.differences]
    assert result.units == 2
    # metrics (1 file) + checkpoints 0, 1, 2 + generations 1, 2 + population.jsonl + lineage.jsonl
    assert result.files >= 7 and result.numbers > 100 and result.arrays_bytes > 0


@pytest.mark.slow
def test_the_same_run_compared_with_itself_in_full_is_the_same(pair):
    stored, _ = pair
    result = compare_runs(stored, stored)
    assert result.same and result.units == 4


@pytest.mark.slow
def test_another_seed_is_not_the_same(pair, tmp_path):
    stored, _ = pair
    other = train_ga_run(ga_config(2, seed=1), tmp_path).store.path
    result = compare_runs(stored, other)
    assert not result.same
    assert result.differences[0].file == "metrics.jsonl"


@pytest.mark.slow
def test_exam_cards_are_compared_without_the_run_folder_name(tmp_path):
    stored = train_ga_run(ga_config(2, exams=True), tmp_path / "a").store.path
    again = train_ga_run(ga_config(1, exams=True), tmp_path / "b").store.path
    cards = sorted(p.name for p in (again / "exams").iterdir())
    assert (
        cards
        and json.loads((again / "exams" / cards[0]).read_text())["policy"]["run"]
        != (json.loads((stored / "exams" / cards[0]).read_text())["policy"]["run"])
    )
    result = compare_runs(stored, again)
    assert result.same, [d.describe() for d in result.differences]
    # a planted change inside an exam card is caught, with its path
    card = again / "exams" / cards[0]
    data = json.loads(card.read_text())
    data["tracks"][0]["episodes"][0]["steps"] += 1
    card.write_text(json.dumps(data))
    found = compare_runs(stored, again).differences
    assert found and found[0].where == "tracks[0].episodes[0].steps"


# ── planted differences ─────────────────────────────────────────────────────────────────────


def rewrite_metrics(run: Path, change) -> None:
    path = run / "metrics.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines() if x]
    path.write_text("".join(json.dumps(change(m)) + "\n" for m in lines))


@pytest.mark.slow
def test_a_number_changed_in_its_last_bit_is_caught(pair, tmp_path):
    stored, again = pair
    again = copy_of(again, tmp_path)
    value = json.loads((again / "metrics.jsonl").read_text().splitlines()[0])["best_fitness"]
    bumped = math.nextafter(value, math.inf)  # the next float up: only the last bit differs
    assert bumped != value and abs(bumped - value) < 1e-15

    def change(m):
        return {**m, "best_fitness": bumped} if m["unit"] == 1 else m

    rewrite_metrics(again, change)
    found = compare_runs(stored, again).differences
    assert [(d.file, d.unit, d.where) for d in found] == [("metrics.jsonl", 1, "best_fitness")]
    assert found[0].stored == value and found[0].again == bumped


@pytest.mark.slow
def test_a_different_clock_time_is_not_a_difference(pair, tmp_path):
    stored, again = pair
    again = copy_of(again, tmp_path)
    rewrite_metrics(again, lambda m: {**m, "wall_clock_s": m["wall_clock_s"] + 123.0})
    assert compare_runs(stored, again).same


@pytest.mark.slow
def test_a_flipped_byte_in_a_checkpoint_is_caught(pair, tmp_path):
    stored, again = pair
    again = copy_of(again, tmp_path)
    path = again / "checkpoints" / "unit_1.npz"
    data = bytearray(path.read_bytes())
    data[-40] ^= 1
    path.write_bytes(bytes(data))
    found = compare_runs(stored, again).differences
    assert [(d.file, d.where) for d in found] == [("checkpoints/unit_1.npz", "SHA-256")]


@pytest.mark.slow
def test_a_missing_checkpoint_and_a_changed_generation_are_caught(pair, tmp_path):
    stored, again = pair
    again = copy_of(again, tmp_path)
    (again / "checkpoints" / "unit_1.npz").unlink()
    generation = again / "extra" / "generations" / "unit_2.npz"
    data = bytearray(generation.read_bytes())
    data[-40] ^= 1
    generation.write_bytes(bytes(data))
    found = {(d.file, d.where) for d in compare_runs(stored, again).differences}
    assert ("checkpoints/unit_1", "missing in the run made again") in found
    assert ("extra/generations/unit_2.npz", "SHA-256") in found


@pytest.mark.slow
def test_a_dropped_or_changed_extra_line_is_caught(pair, tmp_path):
    stored, again = pair
    again = copy_of(again, tmp_path)
    path = again / "extra" / "population.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    found = compare_runs(stored, again).differences
    assert found and found[0].file == "extra/population.jsonl"
    assert found[0].where == "number of lines up to unit K"
    # the line kept, one fitness changed
    line = json.loads(lines[-1])
    line["fitness"][0] = line["fitness"][0] + 1.0
    path.write_text("\n".join([*lines[:-1], json.dumps(line)]) + "\n")
    found = compare_runs(stored, again).differences
    assert [(d.file, d.unit, d.where) for d in found] == [
        ("extra/population.jsonl", 2, "fitness[0]")
    ]


# ── small pieces ────────────────────────────────────────────────────────────────────────────


def test_without_timing_drops_clock_keys_at_any_depth():
    record = {"drive_s": 3.2, "arms": [{"wall_clock_s": 1.0, "q": 0.5}], "x": {"drive_s": 2}}
    assert without_timing(record) == {"arms": [{"q": 0.5}], "x": {}}


def test_a_cache_file_differing_only_in_its_drive_time_is_the_same(tmp_path):
    """S5b stores how long each network's drives took inside its cache file: a file driven again
    differs in those bytes, but in no number of the drives."""
    steps = np.array([12, 300, 7])
    progress = np.array([0.25, 1.0, np.nan])
    a, b, c = tmp_path / "a.npz", tmp_path / "b.npz", tmp_path / "c.npz"
    np.savez(a, steps=steps, progress_frac=progress, drive_s=np.array(230.25))
    np.savez(b, steps=steps, progress_frac=progress, drive_s=np.array(374.56))
    assert a.read_bytes() != b.read_bytes()
    assert npz_difference(a, b) is None
    changed = progress.copy()
    changed[0] = math.nextafter(0.25, 1.0)
    np.savez(c, steps=steps, progress_frac=changed, drive_s=np.array(230.25))
    assert npz_difference(a, c) == "progress_frac"
    np.savez(c, steps=steps.astype(np.int32), progress_frac=progress, drive_s=np.array(230.25))
    assert npz_difference(a, c) == "steps"
    np.savez(c, steps=steps, drive_s=np.array(230.25))
    assert npz_difference(a, c) == "<array names>"


def test_first_difference_names_the_path_and_both_values():
    a = {"x": 1.0, "y": [1, 2, {"z": 0.5}]}
    assert first_difference(a, json.loads(json.dumps(a))) is None
    b = {"x": 1.0, "y": [1, 2, {"z": 0.5000000000000001}]}
    assert first_difference(a, b) == ("y[2].z", 0.5, 0.5000000000000001)
    assert first_difference({"x": [1, 2]}, {"x": [1]}) == ("x (length)", 2, 1)
    assert first_difference({"x": 1}, {"y": 1}) == ("x", 1, "<missing>")
    assert first_difference({"v": float("nan")}, {"v": float("nan")}) is None
    assert first_difference({"v": 2}, {"v": 2.0}) is None
    assert first_difference({"v": True}, {"v": 1}) == ("v", True, 1)
    assert first_difference({"v": None}, {"v": 0.0}) == ("v", None, 0.0)


@pytest.mark.parametrize(
    ("total", "expected"), [(800, 200), (300, 75), (10, 3), (3, 3), (2, 2), (1, 1), (0, 0)]
)
def test_prefix_units_is_a_quarter_rounded_up_at_least_three(total, expected):
    assert prefix_units(total) == expected


def test_study_arms_groups_by_study_and_tag_without_the_seed(tmp_path):
    def make(name, study, method, tag, seed, units):
        folder = tmp_path / name
        folder.mkdir()
        meta = {"study": study, "method": method, "tag": tag, "status": "completed"}
        if study is None:
            del meta["study"]
        (folder / "meta.json").write_text(json.dumps(meta))
        (folder / "config.yaml").write_text(
            yaml.safe_dump({"seed": seed} if seed is not None else {})
        )
        (folder / "metrics.jsonl").write_text(
            "".join(json.dumps({"unit": u}) + "\n" for u in range(1, units + 1))
        )

    make("r3", "S6", "ga", "s6-ga-s3", 3, 8)
    make("r1", "S6", "ga", "s6-ga-s1", 1, 8)
    make("r2", "S6", "ga", "s6-n20-s1", 1, 5)
    make("b1", "S6", "hand_neuron", "baseline", None, 0)
    make("x", None, "ga", "e2e", 0, 2)
    (tmp_path / ".hidden").mkdir()
    arms = study_arms(tmp_path)
    assert list(arms) == ["S6"]
    assert sorted(arms["S6"]) == ["ga/s6-ga", "ga/s6-n20", "hand_neuron/baseline"]
    assert [r.seed for r in arms["S6"]["ga/s6-ga"]] == [1, 3]
    assert arms["S6"]["ga/s6-ga"][0].units == 8 and arms["S6"]["hand_neuron/baseline"][0].units == 0


def test_a_stopped_run_is_compared_only_up_to_the_unit_asked_for(pair, tmp_path):
    stored, again = pair
    stopped = tmp_path / "stopped"
    shutil.copytree(again, stopped)
    last = last_unit(stopped)
    lines = (stopped / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    changed = json.loads(lines[-1])
    changed["env_steps_total"] += 1  # the unit it was stopped in cannot be trusted
    (stopped / "metrics.jsonl").write_text(
        "\n".join([*lines[:-1], json.dumps(changed)]) + "\n", encoding="utf-8"
    )
    assert not compare_runs(stored, stopped).same
    result = compare_runs(stored, stopped, last - 1)
    assert result.same and result.units == last - 1


def test_only_schedules_that_read_the_budget_are_tied_to_it():
    assert not tied_to_budget({"policy": {"shrink": None}, "reward": {"crash_penalty": 5.0}})
    assert not tied_to_budget({"method": "ga"})
    assert tied_to_budget({"policy": {"shrink": {"start": 0.5}}})
    assert tied_to_budget({"reward": {"crash_growth": 0.3}})


def test_a_run_trained_without_exams_gets_the_stored_runs_later_exam(pair, tmp_path, monkeypatch):
    """S6's ablation arms were examined by their study after training, not while training."""
    spec = importlib.util.spec_from_file_location("reproduce_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "run_exam", lambda policy_for, ref, **_: Card(ref))
    stored, again = (copy_of(run, tmp_path / name) for run, name in zip(pair, "ab", strict=True))
    unit = RunStore.open(again).checkpoint_units()[0]
    RunStore.open(stored).save_exam(unit, Card({"kind": "checkpoint", "run": "x", "unit": unit}))
    assert not compare_runs(stored, again).same
    assert script.take_later_exams(stored, again, None) == [unit]
    assert compare_runs(stored, again).same
    assert script.take_later_exams(stored, again, None) == []  # it has its card now
