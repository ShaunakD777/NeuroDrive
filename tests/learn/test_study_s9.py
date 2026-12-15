"""Guards for Study S9 (task 10.9, ADR-087): every PPO arm is the shipped config with exactly its
one listed change; which runs are read; E_lap, E_fin and the 10 M cut on hand-made runs; the noisy
drive; every hypothesis rule, including results where it must fail; the failure pick."""

import importlib.util
import math
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.experts import ScriptedExpert
from neurodrive.env.policies import MLPPolicy
from neurodrive.experiment.compare import BUDGETS, Checkpoint, RunSeries
from neurodrive.experiment.config import load_config, parse_config, resolved
from neurodrive.experiment.exam import exam_track
from neurodrive.experiment.runner import train_ppo_run

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def study():
    return _load("study_s9")


def _flat(data: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in data.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


# ── the arms ────────────────────────────────────────────────────────────────────────────────


def test_every_arm_is_the_shipped_config_with_exactly_its_one_change(study):
    shipped = _flat(resolved(load_config(ROOT / "configs" / "ppo.yaml")))
    expected = {
        "default": {},
        "gamma_095": {"returns.gamma": 0.95},
        "gamma_0999": {"returns.gamma": 0.999},
        "entropy_0003": {"ppo.entropy_coef": 0.003},
        "entropy_001": {"ppo.entropy_coef": 0.01},
        "no_crash_penalty": {"reward.crash_penalty": 0.0},
        "centring": {"reward.centre_penalty": 0.01},
    }
    assert list(study.ARMS) == list(expected)
    always = {"budget.units": None, "budget.env_steps": 10_000_000}
    for arm, change in expected.items():
        made = _flat(resolved(study.study_config(arm, 13)))
        changed = {k: made.get(k) for k in shipped.keys() | made.keys() if shipped[k] != made[k]}
        assert changed == {**always, **change, "seed": 13, "tag": f"s9-{arm}-s13"}, arm
        assert made["environment.track"] == "train_loop_01" and made["exams"] is True


def test_only_s9_ppo_runs_are_arms_and_the_seeds_are_s7s(study):
    assert study.arm_of("s9-gamma_095-s12", "S9") == "gamma_095"
    assert study.arm_of("s9-default-s12", "S9") == "default"
    assert study.arm_of("s9-default-s12", None) is None
    assert study.arm_of("s9-default-s1x", "S9") is None
    assert study.arm_of("baseline-s1", "S9") is None
    s7 = _load("study_s7")
    assert study.SEEDS == s7.SEEDS and set(study.REFERENCE_ARMS) == set(s7.ARMS)
    assert study.REFERENCE_BUDGET_STEPS == s7.BUDGET_STEPS
    assert not {0, 1, 2, 3, 4, 91, 92} & set(study.SEEDS)  # the 10.7 check and its pilot


# ── steps to a lap, the 10 M cut, the checkpoint's sigma ────────────────────────────────────


def _checkpoint(unit, e=0.0, t=0.0, train_p=0.0, p=0.0, demos=0.0) -> Checkpoint:
    budget = dict.fromkeys(BUDGETS, 0.0)
    budget.update(env_steps=e, demo_frames=demos, unit=float(unit))
    exam = {
        "training_completion": t,
        "training_progress": train_p,
        "heldout_completion": 0.0,
        "heldout_progress": p,
        "heldout_crash": 0.0,
    }
    return Checkpoint(unit, budget, exam, 0)


def _series(*checkpoints, method="ga") -> RunSeries:
    return RunSeries("run", method, "group", 10, 1, checkpoints, None)


def test_a_run_cut_at_10M_forgets_everything_after_it(study):
    whole = _series(
        _checkpoint(0),
        _checkpoint(3, 4e6, 0.5, 0.9, 0.3),
        _checkpoint(7, 10e6, 0.8, 1.0, 0.2),
        _checkpoint(9, 10e6 + 1, 1.0, 1.0, 0.1),  # its first lap comes one step too late
    )
    cut = study.up_to(whole, study.BUDGET_STEPS)
    assert [c.unit for c in cut.checkpoints] == [0, 3, 7]
    assert study.x_lap(whole) == 10e6 + 1 and math.isinf(study.x_lap(cut))
    assert len(study.up_to(whole, math.inf).checkpoints) == 4
    # experience counts the teacher's frames too, as in S7
    taught = _series(_checkpoint(2, 100.0, 1.0, 1.0, 0.5, demos=39_338.0))
    assert study.x_lap(taught) == 39_438.0


def test_e_fin_is_the_first_update_with_nine_drives_in_ten_finished(study):
    lines = [
        {"unit": u, "env_steps_total": 1000 * u, "finished_share": f}
        for u, f in ((1, 0.0), (2, 0.85), (3, 0.9), (4, 0.2), (5, 1.0))
    ]
    assert study.e_fin(lines) == 3000.0
    assert math.isinf(study.e_fin(lines[:2]))
    assert study.log_steps(1e6) == 6.0
    assert study.log_steps(math.inf) == study.NEVER_LOG == 8.0  # 10 x 10 M


def test_a_checkpoint_goes_with_the_sigma_that_drove_its_update(study):
    metrics = [{"unit": u, "std": [0.5 / u, 0.6 / u]} for u in (1, 2, 3)]
    assert study.checkpoint_std(metrics, 2) == [0.25, 0.3]
    assert study.checkpoint_std(metrics, 0) == study.checkpoint_std(metrics, 1) == [0.5, 0.6]


# ── the noisy driver ────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def network():
    return init_network(NetworkSpec(), make_rng(5))


def test_the_noisy_driver_is_the_mean_plus_seeded_clipped_noise(study, network):
    obs = make_rng(1).uniform(-1.0, 1.0, (4, 7))
    mean = MLPPolicy(network).act(obs)
    quiet = study.NoisyDriver(network, [1e-12, 1e-12], study.noise_rng(10, 3, 0, "x")).act(obs)
    np.testing.assert_allclose(quiet, mean, atol=1e-10)

    def drive(seed=10, unit=3, repeat=0, track="x", std=(0.2, 0.4)):
        return study.NoisyDriver(network, std, study.noise_rng(seed, unit, repeat, track)).act(obs)

    assert np.array_equal(drive(), drive())  # the same seed draws the same noise
    draws = [drive(seed=11), drive(unit=4), drive(repeat=1), drive(track="y")]
    assert all(not np.array_equal(drive(), other) for other in draws)
    expected = mean + np.array([0.2, 0.4]) * study.noise_rng(10, 3, 0, "x").standard_normal((4, 2))
    np.testing.assert_allclose(drive(), np.clip(expected, -1.0, 1.0), atol=1e-12)
    assert np.abs(drive(std=(50.0, 50.0))).max() == 1.0


def test_drive_numbers_use_the_exam_cards_definitions(study):
    """The expert's drives scored by the study and by the exam card give the same numbers."""
    track = study.load_track("train_loop_01")
    part, rec = exam_track(track, ScriptedExpert)
    mine = study.drive_numbers(part.episodes, part.episodes)
    assert mine["T"] == mine["C"] == part.aggregate["completion_rate"] == 1.0
    assert mine["P"] == part.aggregate["progress_frac_median"]
    assert mine["L"] == pytest.approx(part.aggregate["median_best_lap_s"])
    line = study.line_numbers([study.line_of(track, part.episodes, rec)])
    assert line["e_in"] == pytest.approx(0.63, abs=0.01)  # Study S6's number
    assert 0.0 < line["off_centre"] < 1.0
    # no drive finished: no line, and the lap is the time limit
    crashed = [{**e, "completed": False} for e in part.episodes]
    assert study.drive_numbers(crashed, crashed)["L"] == 92.0
    assert study.line_numbers([study.line_of(track, crashed, rec)])["e_in"] is None


# ── the hypotheses ──────────────────────────────────────────────────────────────────────────


def _row(seed, **change) -> dict:
    v = {
        "x_lap": 2e6,
        "e_fin": 1e6,
        "P_rule": 0.2,
        "P": 0.1,
        "T": 1.0,
        "std": 0.06,
        "noisy_P": 0.5,
        "noisy_T": 1.0,
        "L": 28.0,
        "off": 3.0,
        "e_in": 2.0,
        **change,
    }
    wiggle = 0.01 * (seed - 10)  # so the seeds are not all equal
    noisy = {
        "T": v["noisy_T"],
        "P": v["noisy_P"] + wiggle,
        "L": v["L"] + wiggle,
        "off_centre": None if v["off"] is None else v["off"] + wiggle,
        "e_in": None if v["e_in"] is None else v["e_in"] + wiggle,
    }
    return {
        "seed": seed,
        "run_id": f"r{seed}",
        "x_lap": v["x_lap"] * (1 + wiggle),
        "e_fin": v["e_fin"] * (1 + wiggle),
        "rule": {"P": v["P_rule"] + wiggle},
        "last": {
            "T": v["T"],
            "P": v["P"] + wiggle,
            "std": [v["std"], 0.2],
            "noisy": noisy,
            "earliest_heldout_end": 500 - seed,
        },
    }


def _rows(**change) -> list[dict]:
    return [_row(s, **change) for s in range(10, 20)]


def _ppo(study, **arms) -> dict:
    return {arm: _rows(**arms.get(arm, {})) for arm in study.ARMS}


EXPECTED = {  # results in which every hypothesis holds
    "gamma_095": {"e_fin": 5e6},
    "gamma_0999": {"e_fin": 4e6},
    "entropy_001": {"std": 0.3, "L": 31.0},
    "no_crash_penalty": {"e_fin": 3e6},
    "centring": {"off": 1.0, "L": 30.0, "e_in": 0.5},
}
REFERENCE = {"imitation": {"x_lap": 4e4, "P_rule": 0.6}, "ga": {"x_lap": 7e6}}


def _verdicts(study, ppo, reference=REFERENCE) -> dict:
    ref = {a: _rows(**v) for a, v in reference.items()}
    return study.hypotheses(ppo, ref, 0.63)


def test_every_hypothesis_is_supported_when_the_numbers_say_so(study):
    h = _verdicts(study, _ppo(study, **EXPECTED))
    assert list(h) == "L1 L2 G1 N1 Y1 Y2 H1 H2 W1 W2 W3 R1 R2".split()
    assert all(v["supported"] for v in h.values()), {k: v for k, v in h.items()}
    assert h["L2"]["ratio"] == pytest.approx(4e4 / 2e6)
    assert h["W2"]["estimate"] == pytest.approx(2.0)  # default - centring, metres
    assert h["R1"]["estimate"] == pytest.approx(2.0 + 0.045 - 0.63)


def test_no_difference_or_the_wrong_sign_supports_nothing(study):
    same = _verdicts(
        study,
        _ppo(study, default={"noisy_P": 0.1, "e_in": 0.5}),
        {"imitation": {"x_lap": 1e6, "P_rule": 0.2}, "ga": {"x_lap": 2e6}},
    )
    assert not any(v["supported"] for k, v in same.items() if k not in ("W2", "R2"))
    reversed_ = {
        "gamma_095": {"e_fin": 2e5},
        "gamma_0999": {"e_fin": 2e5},
        "entropy_001": {"std": 0.05, "L": 25.0},
        "no_crash_penalty": {"e_fin": 2e5},
        "centring": {"off": 4.0, "L": 25.0, "e_in": 3.0},
    }
    h = _verdicts(study, _ppo(study, **reversed_), {**REFERENCE, "ga": {"x_lap": 1e5}})
    for name in ("L1", "Y1", "Y2", "H1", "H2", "W1", "W2", "W3", "R2"):
        assert not h[name]["supported"] and h[name]["excludes_zero"], name


def test_runs_that_never_lap_count_as_ten_budgets_and_missing_lines_drop_out(study):
    ppo = _ppo(study, **EXPECTED)
    for r in ppo["default"][:6]:
        r["x_lap"] = math.inf
    h = _verdicts(study, ppo)
    assert not h["L1"]["supported"]  # most PPO seeds never lap: worse than any GA run
    assert h["L2"]["ratio"] == pytest.approx(4e4 / 1e8, rel=0.1)
    for r in ppo["centring"][:8]:
        r["last"]["noisy"]["e_in"] = None
    few = _verdicts(study, ppo)["R2"]
    assert few["pairs"] == 2 and few["ci"] is None and not few["supported"]
    ppo["centring"][7]["last"]["noisy"]["e_in"] = 0.5
    assert _verdicts(study, ppo)["R2"]["pairs"] == 3


def test_ablations_are_paired_by_seed(study):
    ppo = _ppo(study)
    for i, (a, b) in enumerate(zip(ppo["centring"], ppo["default"], strict=True)):
        b["last"]["noisy"]["L"] = 20.0 + 5.0 * i  # seeds differ a lot ...
        a["last"]["noisy"]["L"] = 20.5 + 5.0 * i  # ... the arms by 0.5 s in every seed
    d = study.ablation_table(ppo)["centring"]["L_noisy"]
    assert d["ci"] == pytest.approx([0.5, 0.5]) and d["estimate"] == pytest.approx(0.5)


# ── the failure pick ────────────────────────────────────────────────────────────────────────


def test_the_failure_is_the_largest_noise_gap_then_the_earliest_heldout_end(study):
    rows = _rows()
    rows[4]["last"]["T"] = rows[6]["last"]["T"] = 0.0
    rows[2]["last"]["T"] = 0.5
    assert study.pick_failure(rows) == {
        "rule": "noise gap",
        "seed": 14,  # seeds 14 and 16 tie at 1.0
        "gap": 1.0,
        "run_id": "r14",
    }
    assert study.pick_failure(_rows())["rule"] == "held-out"
    assert study.pick_failure(_rows())["seed"] == 19  # ends after 481 steps
    card = {
        "tracks": [
            {"track": "t", "split": "train", "episodes": [{"steps": 1}]},
            {"track": "a", "split": "heldout", "episodes": [{"steps": 90}, {"steps": 70}]},
            {"track": "b", "split": "heldout", "episodes": [{"steps": 70}]},
        ]
    }
    assert study.earliest_heldout(card) == ("a", {"steps": 70})


# ── a real run folder ───────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_a_real_run_is_read_driven_and_inspected(study, tmp_path):
    config = study.study_config("centring", 10)
    data = resolved(config)
    data["budget"] = {"units": 2}
    data["environment"]["cars"] = 4
    store = train_ppo_run(parse_config(data), tmp_path, extra_meta={"study": "S9"}).store
    record = study.run_record(store.path)
    metrics = store.read_metrics()
    assert record["units"] == 2 and record["last"]["unit"] == 2
    assert record["last"]["std"] == metrics[1]["std"]
    assert record["last"]["E"] == metrics[1]["env_steps_total"]
    job = (str(tmp_path), store.path.name, 10, 2, record["last"]["std"])
    first, again = study._drive_job(job), study._drive_job(job)
    assert first == again and len(first["noisy"]["repeats"]) == 5
    record["last"].update(mean=first["mean"], noisy=first["noisy"], earliest_heldout_end=1)
    made = study.failure(tmp_path, [record])
    assert made["same_as_the_card"] and made["moments"]["last_step"]["mean"] is not None
    assert made["run_id"] == store.path.name and made["unit"] == 2


def test_a_failed_run_is_reported_and_does_not_stop_the_others(study, capsys):
    good, bad = Future(), Future()
    good.set_result("a run folder")
    bad.set_exception(PermissionError("locked"))
    assert not study._failed(("default", 10, "", ""), good)
    assert study._failed(("centring", 11, "", ""), bad)
    assert capsys.readouterr().out == "FAILED centring seed 11: PermissionError('locked')\n"


def test_standing_still_counts_only_updates_in_which_no_car_got_going(study):
    def m(stalled, length, total):
        return {"stalled_share": stalled, "mean_length": length, "env_steps_total": total}

    metrics = [m(1.0, 60.0, 1200), m(0.95, 66.0, 2520), m(1.0, 61.5, 3750), m(1.0, 60.0, 4950)]
    assert study.standing_still(metrics) == {"updates": 2, "share": 0.5, "last_E": 4950}
    assert study.standing_still(metrics[1:3]) == {"updates": 0, "share": 0.0, "last_E": 0}


def test_post_hoc_compares_laps_only_where_both_finish_and_names_the_line(study):
    def row(lap, e_in=None, e_wide=None, e_exit=None, side=None):
        line = {"e_in": e_in, "e_wide": e_wide, "e_exit": e_exit, "side": side}
        still = {"updates": 0, "share": 0.0, "last_E": 0}
        return {"last": {"noisy": {"L": lap, **line}}, "still": still}

    default = [row(92.0)] + [row(30.0, 3.0, -2.0, -2.0, 2.5)] * 6
    arm = [row(28.0, 1.5, 0.5, 0.5, 0.0)] + [row(31.0, 0.5, 1.5, 1.5, -1.2)] * 5 + [row(92.0)]
    out = study.post_hoc({"default": default, "centring": arm}, 0.63)
    assert out["lap_time_both_finish"]["centring"]["pairs"] == 5
    assert out["lap_time_both_finish"]["centring"]["estimate"] == pytest.approx(1.0)
    kept_left = {"finishing_seeds": 6, "left": 6, "right": 0, "out_in_out": 0}
    assert out["line"]["default"] == kept_left
    assert out["line"]["centring"] == {
        "finishing_seeds": 6, "left": 0, "right": 5, "out_in_out": 1
    }  # fmt: skip
