"""Guards for Study S6e (docs/studies/S6e.md; limitation L7.4): the 14 settings; the matched
relative strength of the Brief's worked example; each config changes only what it may (a planted
extra change is refused); the tie rule of the tuning; N1-N4 on numbers built to hold and to fail;
the tuned config file parses."""

import copy
import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study():
    name = "study_s6e"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def twin(seed: int) -> dict:
    return {
        "method": "ga",
        "seed": seed,
        "tag": f"s6b-ten_fixed-s{seed}",
        "variation": {"crossover_rate": 0.5, "mutation_rate": 0.02, "mutation_strength": 0.05},
        "fitness": {"track": None, "tracks": ["training/train_gentle_01"]},
        "budget": {"units": None, "env_steps": 40_000_000, "wall_clock_s": None},
        "exams": True,
    }


WINNER = {"setting": "p005_s020", "p": 0.05, "sigma": 0.2, "m": 0.217}


def test_fourteen_settings_in_their_tie_order(study):
    assert len(study.SETTINGS) == 14 and study.SETTINGS[0] == "default"
    assert study.FIXED["default"] == (0.02, 0.05)
    assert study.FIXED["p002_s010"] == (0.02, 0.1) and study.FIXED["p010_s040"] == (0.1, 0.4)
    assert list(study.SETTINGS[-4:]) == ["rel_f8", "rel_f4", "rel_f2", "rel_f34"]


def test_the_briefs_matched_relative_strengths(study):
    """sigma* = 0.2, m = 0.217: r = 0.914, 0.892, 0.798, 0.610 for the four floors."""
    rs = [study.matched_relative(0.2, 0.2 * f, 0.217) for f in (1 / 8, 1 / 4, 1 / 2, 3 / 4)]
    assert [round(r, 3) for r in rs] == [0.914, 0.892, 0.798, 0.610]
    for f, r in zip((1 / 8, 1 / 4, 1 / 2, 3 / 4), rs, strict=True):  # the median nudge is sigma*
        assert math.sqrt((0.2 * f) ** 2 + (r * 0.217) ** 2) == pytest.approx(0.2, abs=1e-12)
    with pytest.raises(ValueError, match="below sigma"):
        study.matched_relative(0.2, 0.2, 0.217)


def test_the_median_nudge_of_real_genes_is_sigma_star(study):
    """On random genes with some zeros, the median of sqrt(f^2 + (r g)^2) is sigma* exactly
    when r is matched to their median |g| (an odd count, so the median is one gene)."""
    import numpy as np

    g = np.concatenate([np.zeros(34), np.random.default_rng(0).normal(0, 0.27, 401)])
    m = float(np.median(np.abs(g)))
    r = study.matched_relative(0.2, 0.05, m)
    assert float(np.median(np.sqrt(0.05**2 + (r * g) ** 2))) == pytest.approx(0.2, abs=1e-12)


def test_variation_of_each_setting(study):
    assert study.variation_of("default") == {"mutation_rate": 0.02, "mutation_strength": 0.05}
    assert study.variation_of("p010_s020") == {"mutation_rate": 0.1, "mutation_strength": 0.2}
    rel = study.variation_of("rel_f4", WINNER)
    assert rel["mutation_rate"] == 0.05 and rel["mutation_strength"] == pytest.approx(0.05)
    assert round(rel["mutation_relative"], 3) == 0.892
    with pytest.raises(ValueError, match="winner"):
        study.variation_of("rel_f4")
    with pytest.raises(ValueError, match="not an S6e setting"):
        study.variation_of("p003_s010")


def test_tuning_configs_change_only_seed_tag_budget_and_variation(study):
    changed = study.s6b().s13().changed_keys
    base = twin(20)
    data = study.tune_config(base, "p010_s040", 42)
    assert data["seed"] == 42 and data["tag"] == "s6e-tune-p010_s040-s42"
    assert data["budget"]["env_steps"] == 10_000_000
    assert changed(base, data) == {
        "seed",
        "tag",
        "budget.env_steps",
        "variation.mutation_rate",
        "variation.mutation_strength",
    }
    rel = study.tune_config(base, "rel_f2", 40, WINNER)
    assert "variation.mutation_relative" in changed(base, rel)
    assert base["variation"]["mutation_rate"] == 0.02  # the template is untouched
    with pytest.raises(ValueError, match="template has seed"):
        study.tune_config(twin(21), "default", 40)


def test_confirmation_configs_change_only_tag_and_variation(study):
    changed = study.s6b().s13().changed_keys
    data = study.confirm_config(twin(23), "rel_f8", 23, WINNER)
    assert data["tag"] == "s6e-rel_f8-s23" and data["seed"] == 23
    assert changed(twin(23), data) == {
        "tag",
        "variation.mutation_rate",
        "variation.mutation_strength",
        "variation.mutation_relative",
    }
    with pytest.raises(ValueError, match="seed"):
        study.confirm_config(twin(23), "p005_s020", 24)
    with pytest.raises(ValueError, match="S6b's runs"):
        study.confirm_config(twin(23), "default", 23)


def test_a_config_with_one_more_change_is_refused(study):
    """Planted bug: an arm that also changes the crossover rate."""
    mine = copy.deepcopy(twin(23))
    mine["variation"]["crossover_rate"] = 0.9
    with pytest.raises(ValueError, match="more than the mutation"):
        study._check(twin(23), mine, study.CONFIRM_ALLOWED)
    mine = copy.deepcopy(twin(23))
    mine["seed"] = 24  # the confirmation may not reseed
    with pytest.raises(ValueError, match="more than the mutation"):
        study._check(twin(23), mine, study.CONFIRM_ALLOWED)


def test_the_tuning_winner_and_its_ties(study):
    scores = {
        "default": {"score": 0.80},
        "p005_s020": {"score": 0.83},
        "p010_s020": {"score": 0.83},
    }
    assert study.best_of(scores) == "p005_s020"
    scores["p010_s020"]["score"] = 0.84
    assert study.best_of(scores) == "p010_s020"


def records_of(q: dict[str, list[float]], v: dict[str, list[float]]) -> dict:
    return {
        arm: {s: {"Q": q[arm][i], "V_pick": v[arm][i]} for i, s in enumerate(range(20, 30))}
        for arm in q
    }


def test_the_predictions_hold_and_fail(study):
    base = [0.78, 0.80, 0.82, 0.79, 0.81, 0.80, 0.83, 0.77, 0.80, 0.81]
    up = [x + 0.05 + 0.001 * i for i, x in enumerate(base)]
    tuning = {"best_fixed": "p005_s020", "best_relative": "rel_f4"}
    made = study.predictions(
        records_of(
            {"default": base, "best_fixed": up, "best_relative": up},
            {"default": base, "best_fixed": up, "best_relative": up},
        ),
        tuning,
    )
    assert made["N1"]["holds"] and made["N2"]["holds"] and made["N4"]["holds"]
    assert made["N3"]["holds"]  # relative equal to the best fixed: not clearly better
    much = [x + 0.1 for x in up]
    made = study.predictions(
        records_of(
            {"default": base, "best_fixed": base, "best_relative": much},
            {"default": base, "best_fixed": base, "best_relative": much},
        ),
        {"best_fixed": "default", "best_relative": "rel_f4"},
    )
    assert not made["N1"]["holds"] and not made["N2"]["holds"] and not made["N4"]["holds"]
    assert not made["N3"]["holds"]


def test_the_tuned_config_writer_makes_a_valid_config(study, tmp_path, monkeypatch):
    import yaml

    from neurodrive.experiment.config import parse_config, to_ga_settings

    monkeypatch.setattr(study, "TUNED_CONFIG", tmp_path / "ga_tuned.yaml")
    study.write_tuned_config("rel_f4", study.variation_of("rel_f4", WINNER), 0.8312)
    config = parse_config(yaml.safe_load((tmp_path / "ga_tuned.yaml").read_text(encoding="utf-8")))
    breeding = to_ga_settings(config).breeding
    assert breeding.mutation_rate == 0.05 and breeding.mutation_strength == pytest.approx(0.05)
    assert breeding.mutation_relative == pytest.approx(0.892, abs=1e-3)
    assert config.budget.env_steps == 40_000_000 and config.budget.units is None
    assert config.tag == "tuned" and len(config.fitness.tracks) == 10
    study.write_tuned_config("p010_s020", study.variation_of("p010_s020"), 0.8)
    plain = parse_config(yaml.safe_load((tmp_path / "ga_tuned.yaml").read_text(encoding="utf-8")))
    assert plain.variation.mutation_relative == 0.0 and plain.variation.mutation_rate == 0.1
