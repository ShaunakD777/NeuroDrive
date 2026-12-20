"""Guards for Study S13 (limitation L5.1c): the multi-road configs change only the roads, every
twin pair starts from the same network, and the Brief's worked examples and predictions on
made-up numbers."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.io import save_any_network
from neurodrive.env.track import Track
from neurodrive.experiment.compare import Checkpoint, RunSeries
from neurodrive.experiment.config import load_config, resolved
from neurodrive.experiment.runner import learner_from_config
from neurodrive.learn.supervised.demos import record_expert, road_file, save_dataset

ROOT = Path(__file__).resolve().parents[2]
SEED = 20
# The shipped config each S11 twin was made from (S11's TRAINED and REUSED arms).
SHIPPED = {
    "imitation": "imitation",
    "dagger": "dagger_wide",
    "random_search": "random_search",
    "ga": "ga",
    "es": "es",
    "neat": "neat",
    "reinforce": "reinforce",
    "actor_critic": "actor_critic",
    "ppo": "ppo",
}


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("study_s13", ROOT / "scripts" / "study_s13.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def twin_of(arm: str) -> dict:
    """A one-road twin's config: the shipped YAML, resolved, with seed 20."""
    return resolved(load_config(ROOT / "configs" / f"{SHIPPED[arm]}.yaml", seed=SEED))


def first_bytes(learner, folder: Path, name: str) -> bytes:
    """The file of the learner's first network, as a run folder's unit-0 checkpoint stores it."""
    path = folder / f"{name}.npz"
    save_any_network(learner.current_networks()[0], path)
    return path.read_bytes()


# ── the configs ─────────────────────────────────────────────────────────────────────────────


def test_the_ten_training_roads_are_named_as_a_config_names_them(study):
    roads = study.training_roads()
    assert len(roads) == 10
    assert roads[0] == "training/train_gentle_01"
    assert sum("mirror" in r for r in roads) == 5
    assert sum("tight" in r for r in roads) == 4


@pytest.mark.parametrize("arm", list(SHIPPED))
def test_a_config_changes_only_the_roads_dataset_budget_and_tag(study, arm):
    twin = twin_of(arm)
    mine = study.s13_config(twin, arm, SEED, "20261218-000000-expert-s13")
    changed = study.changed_keys(twin, mine)
    assert changed <= study.ALLOWED
    assert "tag" in changed and mine["tag"] == f"s13-{arm}-s{SEED}"
    section = study.ROAD_SECTION[arm]
    if section is not None:
        assert mine[section]["track"] is None
        assert mine[section]["tracks"] == study.training_roads()
    if arm in study.TEACHER:
        assert mine["data"]["dataset"] == "20261218-000000-expert-s13"
    assert twin == twin_of(arm)  # the twin's config is not touched


def test_a_config_that_changes_anything_else_is_refused(study):
    twin = twin_of("ga")
    mine = study.s13_config(twin, "ga", SEED, None)
    study.check_config(twin, mine)
    mine["variation"]["mutation_rate"] = 0.5  # a planted change
    with pytest.raises(ValueError, match="variation.mutation_rate"):
        study.check_config(twin, mine)


def test_a_field_missing_from_an_older_config_counts_only_when_it_is_not_null(study):
    # S8a's GA configs were stored before task 11.2 added `pretrained`; S13's store it as null
    twin = twin_of("ga")
    twin.pop("pretrained", None)
    mine = study.s13_config(twin, "ga", SEED, None)
    mine["pretrained"] = None
    study.check_config(twin, mine)  # missing and null both mean the default
    mine["pretrained"] = {"run": "some-run"}
    with pytest.raises(ValueError, match="pretrained"):
        study.check_config(twin, mine)


def test_a_twin_of_another_seed_or_method_is_refused(study):
    with pytest.raises(ValueError, match="twin"):
        study.s13_config(twin_of("ga"), "ga", SEED + 1, None)
    with pytest.raises(ValueError, match="twin"):
        study.s13_config(twin_of("ga"), "es", SEED, None)
    with pytest.raises(ValueError, match="dataset"):
        study.s13_config(twin_of("imitation"), "imitation", SEED, None)


def test_the_dataset_must_be_s11s_recipe_on_the_ten_roads(study):
    names = [r.split("/")[1] for r in study.training_roads()]
    good = {"tracks": names, "starts": {**study.RECIPE, "lateral_offsets": [0.0, -1.5]}}
    study.check_dataset(good)
    with pytest.raises(SystemExit):
        study.check_dataset({**good, "tracks": names[:9]})
    with pytest.raises(SystemExit):
        study.check_dataset({**good, "starts": {**study.RECIPE, "seed": 1}})


# ── the twins start from the same network (Brief step 3) ────────────────────────────────────


@pytest.mark.parametrize(
    "arm", ["random_search", "ga", "es", "neat", "reinforce", "actor_critic", "ppo"]
)
def test_the_score_and_reward_twins_start_from_one_network(study, arm, tmp_path):
    twin = twin_of(arm)
    mine = study.s13_config(twin, arm, SEED, None)
    one = first_bytes(learner_from_config(twin), tmp_path, "one")
    several = first_bytes(learner_from_config(mine), tmp_path, "several")
    assert one == several
    other = study.s13_config(twin_of(arm) | {"seed": SEED + 1}, arm, SEED + 1, None)
    assert first_bytes(learner_from_config(other), tmp_path, "other") != one  # not trivially equal


@pytest.fixture(scope="module")
def datasets(tmp_path_factory) -> tuple[Path, str, str]:
    """A small expert dataset on one road and one on two roads (4 starts, 1 lap each)."""
    folder = tmp_path_factory.mktemp("demos")
    starts = {"start_fractions": (0.0, 0.25, 0.5, 0.75), "lateral_offsets": (0.0,), "seed": 0}
    roads = [Track.from_json(road_file(n)) for n in ("train_gentle_01", "train_tight_01")]
    one = record_expert(roads[0], random_starts=0, target_laps=1, **starts)
    two = record_expert(roads, random_starts=0, target_laps=1, **starts)
    return folder, save_dataset(one, folder, "one").name, save_dataset(two, folder, "two").name


@pytest.mark.parametrize("arm", ["imitation", "dagger"])
def test_the_teacher_twins_start_from_one_network(study, arm, datasets, tmp_path):
    folder, one_id, two_id = datasets
    twin = twin_of(arm)
    twin["data"]["dataset"] = one_id
    mine = study.s13_config(twin, arm, SEED, two_id)
    one = first_bytes(learner_from_config(twin, datasets_dir=folder), tmp_path, "one")
    several = first_bytes(learner_from_config(mine, datasets_dir=folder), tmp_path, "several")
    assert one == several


# ── the worked examples ─────────────────────────────────────────────────────────────────────


def test_the_gain_on_the_briefs_example(study):
    s7 = study.script("study_s7")
    one, several = [0.30, 0.20, 0.40], [0.45, 0.15, 0.50]
    d = s7.paired(several, one, 2026)
    assert d["estimate"] == pytest.approx(0.10)  # differences +0.15, -0.05, +0.10


def test_the_gain_pairs_twins_by_seed_not_by_position(study):
    """Planted bug (a): pairing seed k with another seed's twin changes the gain."""
    s7 = study.script("study_s7")
    one = {20: 0.30, 21: 0.20, 22: 0.40}
    several = {22: 0.50, 20: 0.45, 21: 0.15}  # the same runs, found in another order
    pairs = study.pair_runs(several, one, (20, 21, 22))
    assert [(k, m, o) for k, m, o in pairs] == [
        (20, 0.45, 0.30),
        (21, 0.15, 0.20),
        (22, 0.50, 0.40),
    ]
    d = s7.paired([m for _, m, _ in pairs], [o for _, _, o in pairs], 2026)
    assert d["estimate"] == pytest.approx(0.10)
    by_position = s7.paired(list(several.values()), list(one.values()), 2026)
    assert by_position["estimate"] != pytest.approx(0.10)


def test_the_mirror_gap_and_its_size_on_the_briefs_example(study):
    def table(original: float, mirror: float) -> np.ndarray:
        return np.tile([original, mirror], (20, 1))

    assert study.mirror(table(0.80, 0.50)) == pytest.approx(0.30)
    assert study.mirror(table(0.70, 0.60)) == pytest.approx(0.10)
    assert study.mirror(table(0.55, 0.75)) == pytest.approx(-0.20)
    assert study.one_sidedness([0.30]) == pytest.approx(0.30)
    assert study.one_sidedness([0.10]) < study.one_sidedness([0.30])
    assert study.one_sidedness([-0.20]) < study.one_sidedness([0.30])


def test_one_sidedness_is_the_size_not_the_signed_gap(study):
    """Planted bug (b): with the signed M, networks leaning both ways would look two-sided."""
    leaning = [0.30, -0.30, 0.20, -0.20]
    assert study.one_sidedness(leaning) == pytest.approx(0.25)
    assert float(np.median(leaning)) == pytest.approx(0.0)  # what the signed gap would say
    assert study.one_sidedness([0.30, -0.20]) == pytest.approx(0.25)


def test_the_first_lap_on_the_briefs_example(study):
    multi = study.x_lap([(2.0e6, 0.7), (4.0e6, 0.9), (6.0e6, 1.0)])
    one = study.x_lap([(1.0e6, 0.4), (3.0e6, 1.0), (5.0e6, 1.0)])
    assert multi == 6.0e6 and one == 3.0e6
    assert multi / one == pytest.approx(2.0)
    never = study.x_lap([(2.0e6, 0.7), (9.9e6, 0.9)])
    assert math.isinf(never) and never > 9.9e6  # above every finite first lap
    assert float(np.median([6.0e6, never, never])) == math.inf
    assert study.finite(never) is None and study.finite(6.0e6) == 6.0e6


def test_the_budget_cuts_at_ten_million_counting_frames(study):
    def c(unit: int, steps: float, frames: float) -> Checkpoint:
        return Checkpoint(unit, {"env_steps": steps, "demo_frames": frames}, {})

    points = (c(0, 0, 0), c(1, 9.0e6, 1.0e6), c(2, 9.0e6, 1.1e6), c(3, 9.5e6, 0))
    series = RunSeries("r", "imitation", "g", SEED, 1, points, None)
    assert [p.unit for p in study.within(series).checkpoints] == [0, 1]  # stops at the first past


class Clocks:
    """A run store with only its metrics: one training clock per unit."""

    def __init__(self, clocks: list[float]) -> None:
        self.clocks = clocks

    def read_metrics(self) -> list[dict]:
        return [{"unit": u + 1, "wall_clock_s": w} for u, w in enumerate(self.clocks)]


def test_a_sleep_is_taken_off_the_training_clock(study):
    # the docstring's example: 10 s, 20 s, then the laptop sleeps 35,760 s, then 35,790 s
    store = Clocks([10.0, 20.0, 35_780.0, 35_790.0])
    assert study.asleep_s(store, 4) == pytest.approx(35_760.0)  # 30 s trained
    assert study.asleep_s(store, 2) == 0.0  # before the sleep
    assert study.asleep_s(Clocks([60.0, 120.0, 180.0]), 3) == 0.0  # no step above 30 min


# ── the predictions on made-up numbers ──────────────────────────────────────────────────────


def made_up(study, over: dict | None = None) -> tuple[dict, dict]:
    """Every arm with a clear gain everywhere, less one-sided, the GA's lap twice as dear, and
    imitation clearly ahead of the 7; ``over`` changes one arm's numbers."""

    def c(estimate: float, sign: int) -> dict:
        return {"estimate": estimate, "sign": sign}

    stats = {}
    for i, arm in enumerate(study.arms()):
        gain = 0.02 if arm in study.TEACHER else 0.10 + 0.01 * i
        stats[arm] = {
            "delta_test": {"all": c(gain, 1), "gentle": c(0.0, 0), "tight": c(gain, 1)},
            "abs_M": {"one": 0.20, "multi": 0.10},
            "x_lap_raw": {"multi": [9.0e6] * 10, "one": [4.26e6] * 10},
        }
    for (arm, key), value in (over or {}).items():
        stats[arm][key] = value
    order = {"imitation_vs_multi": {a: c(0.2, 1) for a in study.SEVEN}}
    return stats, order


def test_every_prediction_holds_on_the_made_up_numbers(study):
    verdict = study.judge(*made_up(study))
    assert {k: v["holds"] for k, v in verdict.items()} == {f"M{i}": True for i in range(1, 7)}
    assert verdict["M5"]["ga_x_lap_median_one"] == 4.26e6


def test_m1_needs_five_clear_tight_gains(study):
    flat = {"all": {"estimate": 0.0, "sign": 0}, "gentle": {"estimate": 0.0, "sign": 0},
            "tight": {"estimate": 0.05, "sign": 0}}  # fmt: skip
    over = {(a, "delta_test"): flat for a in ("ga", "es", "neat")}
    verdict = study.judge(*made_up(study, over))
    assert verdict["M1"]["count"] == 4 and not verdict["M1"]["holds"]


def test_m2_fails_when_a_teacher_method_gains_as_much(study):
    stats, order = made_up(study)
    stats["dagger"]["delta_test"]["all"]["estimate"] = 0.5
    assert not study.judge(stats, order)["M2"]["holds"]


def test_m3_fails_on_one_clear_gentle_loss(study):
    stats, order = made_up(study)
    stats["ppo"]["delta_test"]["gentle"] = {"estimate": -0.03, "sign": -1}
    verdict = study.judge(stats, order)
    assert not verdict["M3"]["holds"] and verdict["M3"]["clear_gentle_losses"] == ["ppo"]


def test_m4_needs_seven_less_one_sided_methods(study):
    stats, order = made_up(study)
    for arm in ("ga", "es", "neat"):
        stats[arm]["abs_M"] = {"one": 0.10, "multi": 0.10}  # not smaller
    verdict = study.judge(stats, order)
    assert verdict["M4"]["count"] == 6 and not verdict["M4"]["holds"]


def test_m5_reads_the_medians_with_never_above_everything(study):
    stats, order = made_up(study)
    stats["ga"]["x_lap_raw"]["multi"] = [8.0e6] * 10
    assert not study.judge(stats, order)["M5"]["holds"]  # 8.0 M < 8.52 M
    stats["ga"]["x_lap_raw"]["multi"] = [8.0e6] * 4 + [math.inf] * 6
    verdict = study.judge(stats, order)
    assert verdict["M5"]["holds"] and verdict["M5"]["ga_x_lap_median_multi"] is None


def test_m6_fails_when_one_method_closes_the_gap(study):
    stats, order = made_up(study)
    order["imitation_vs_multi"]["ppo"] = {"estimate": 0.05, "sign": 0}
    verdict = study.judge(stats, order)
    assert not verdict["M6"]["holds"] and verdict["M6"]["imitation_clearly_ahead"]["ppo"] == 0


# ── the failure pick ────────────────────────────────────────────────────────────────────────


def row(arm: str, seed: int, lost: float, tight: float = 0.5) -> dict:
    side = {"run_id": f"{arm}-{seed}", "valid": {"unit": 3}, "Q_test_tight": tight}
    return {"arm": arm, "seed": seed, "lost": lost, "multi": side, "one": side}


def test_the_failure_is_the_largest_loss_then_the_lowest_seed_then_s11s_order(study):
    rows = [row("ppo", 21, 0.04), row("ga", 22, 0.08), row("es", 22, 0.08), row("neat", 20, 0.01)]
    picked = study.pick_failure(rows)
    assert (picked["arm"], picked["seed"], picked["lost_any"]) == ("ga", 22, True)
    rows.append(row("dagger", 22, 0.08))  # DAgger comes before the GA in S11's order
    assert study.pick_failure(rows)["arm"] == "dagger"


def test_without_a_loss_the_failure_is_the_lowest_tight_q(study):
    rows = [row("ppo", 21, -0.1, 0.4), row("ga", 22, -0.2, 0.3), row("es", 20, -0.05, 0.6)]
    picked = study.pick_failure(rows)
    assert (picked["arm"], picked["lost_any"]) == ("ga", False)
