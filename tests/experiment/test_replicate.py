"""Guards for the replication check (limitation L12.7): its rules read the verdicts the studies
wrote, and a moved verdict or number is reported."""

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def replicate():
    spec = importlib.util.spec_from_file_location("replicate", ROOT / "scripts" / "replicate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def results(study: str) -> dict:
    path = ROOT / "docs" / "studies" / f"{study}_results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_rules_give_the_verdicts_s2b_and_s3_wrote_by_hand(replicate):
    s2b = replicate.verdicts("S2b", results("S2b"))
    assert [k for k, v in s2b.items() if not v] == ["H3 the dead share at the start predicts it"]
    s3 = replicate.verdicts("S3", results("S3"))
    assert [k for k, v in s3.items() if not v] == [
        "H1 Momentum's edge is 10 times lower",
        "H2 RMSProp only hovers at rate 3",
        "H4 the small network does not",
    ]


def test_stored_verdicts_are_all_read(replicate):
    s8a = replicate.verdicts("S8a", results("S8a"))
    assert {k: v for k, v in s8a.items() if not k.endswith("side")} == {
        "hypotheses/L1": False,
        "hypotheses/Q1": False,
        "hypotheses/G1": True,
        "hypotheses/R1": False,
        "hypotheses/R2": True,
        "hypotheses/E1": False,
    }
    assert s8a["hypotheses/E1 side"] == -1 and s8a["hypotheses/R1 side"] == 0
    assert all(replicate.verdicts("S5a", results("S5a")).values())


def test_a_moved_verdict_and_a_moved_number_are_told_apart(replicate):
    here = results("S8a")
    there = copy.deepcopy(here)
    there["hypotheses"]["G1"]["estimate"] += 1e-12
    got = replicate.compare_verdicts("S8a", here, there)
    assert got["same"] and got["first_difference_in_the_numbers"] == "hypotheses.G1.estimate"
    there["hypotheses"]["G1"]["supported"] = False
    got = replicate.compare_verdicts("S8a", here, there)
    assert not got["hypotheses_same"] and got["moved"] == {"hypotheses/G1": [True, False]}


def test_the_same_arrays_packed_differently_are_not_a_difference(replicate, tmp_path):
    here, there = tmp_path / "here", tmp_path / "there"
    for run, save in ((here, np.savez), (there, np.savez_compressed)):
        (run / "checkpoints").mkdir(parents=True)
        lines = [json.dumps({"unit": u, "loss": 1.0}) for u in (0, 1)]
        (run / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for unit in (0, 1):
            save(run / "checkpoints" / f"unit_{unit}.npz", w=np.arange(4.0))
    assert replicate.compare_runs(here, there).differences  # the bytes differ
    assert replicate.real_differences(here, there) == []
    np.savez(there / "checkpoints" / "unit_1.npz", w=np.nextafter(np.arange(4.0), 9.0))
    found = replicate.real_differences(here, there)
    assert [d.file for d in found] == ["checkpoints/unit_1.npz"]
