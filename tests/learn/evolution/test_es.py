"""Tests for task 9A.1 (ADR-073): Evolution Strategies (``learn/evolution/es.py``).

The roadmap's check: on a quadratic the gradient estimated from fitness alone points the right
way. Also the Brief's worked example, the estimate's mean (the true gradient), antithetic
sampling, fitness shaping, ES with Adam closing in on a quadratic's best, and the learner on the
track: its scores, its exact update, determinism and an exact resume through the real runner.
"""

import dataclasses

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.optim import make_optimizer
from neurodrive.core.rng import child_rng, make_rng
from neurodrive.env.track import Track
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.experiment.runner import Budget, resume, run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.base import Resumable
from neurodrive.learn.evolution.es import (
    ESLearner,
    ESSettings,
    ascent_step,
    centered_ranks,
    draw_noise,
    es_gradient,
    utilities,
)
from neurodrive.learn.evolution.genome import networks_of
from neurodrive.learn.evolution.random_search import evaluate

TRACK = Track.from_json(DEFAULT_TRACKS_DIR / "train_loop_01.json")
HELD_OUT = Track.from_json(DEFAULT_TRACKS_DIR / "hairpins_01.json")
SMALL = ESSettings(
    population=4,
    sigma=0.1,
    learning_rate=0.05,
    start_fractions=(0.0, 0.5),
    lateral_offsets=(0.0,),
    target_laps=1,
)


def quadratic(x: np.ndarray) -> np.ndarray:
    """F(x) = -|x|^2 for each row: best at the origin, true gradient -2x."""
    return -(np.asarray(x) ** 2).sum(axis=-1)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# ── the Brief's worked example ─────────────────────────────────────────────────────────────

THETA = np.array([1.0, 2.0])
NOISE = np.array([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]])  # e1, -e1, e2, -e2


def test_the_briefs_worked_example():
    f = quadratic(THETA + 0.5 * NOISE)
    assert f.tolist() == [-8.5, -2.5, -4.5, -6.5]
    raw = es_gradient(utilities(f, "raw"), NOISE, 0.5)
    np.testing.assert_allclose(raw, [-2.0, -4.0], atol=1e-12)  # exactly the true gradient -2θ
    u = centered_ranks(f)
    np.testing.assert_allclose(u, [-0.5, 0.5, 1 / 6, -1 / 6], atol=1e-12)
    shaped = es_gradient(u, NOISE, 0.5)
    np.testing.assert_allclose(shaped, [-1 / 3, -2 / 3], atol=1e-12)
    assert cosine(shaped, -2 * THETA) == pytest.approx(1.0, abs=1e-12)  # same direction
    new = ascent_step(THETA, shaped, make_optimizer("adam", 0.1))
    np.testing.assert_allclose(new, [0.9, 1.9], atol=1e-8)  # Adam's first step: η per parameter
    assert quadratic(new) == pytest.approx(-4.42, abs=1e-7)  # up from -5


def test_antithetic_noise_is_interleaved_mirrors_from_one_draw():
    rng, again = make_rng(4), make_rng(4)
    n = draw_noise(rng, 6, 3)
    half = again.standard_normal((3, 3))
    assert np.array_equal(n[0::2], half) and np.array_equal(n[1::2], -half)
    plain = draw_noise(make_rng(4), 6, 3, antithetic=False)
    assert np.array_equal(plain, make_rng(4).standard_normal((6, 3)))
    with pytest.raises(ValueError, match="even"):
        draw_noise(make_rng(0), 5, 3)


# ── the gradient estimate on a quadratic (the roadmap's check) ─────────────────────────────


@pytest.mark.parametrize("shaping", ["raw", "centered_ranks"])
def test_the_estimated_gradient_points_uphill_every_time(shaping):
    # P = 20 parameters, N = 50 nudges (25 pairs), 200 different seeds and starting points
    cosines = []
    for seed in range(200):
        rng = make_rng(seed)
        theta = rng.standard_normal(20)
        noise = draw_noise(rng, 50, 20)
        g = es_gradient(utilities(quadratic(theta + 0.1 * noise), shaping), noise, 0.1)
        cosines.append(cosine(g, -2 * theta))
    assert min(cosines) > 0.3  # never a wrong-way step (the worst seen was 0.52)
    assert np.median(cosines) > 0.7  # typically well aligned (0.75 to 0.76)


def test_the_raw_estimate_averages_to_the_true_gradient():
    # J(θ) = -|θ|^2 - σ^2 P has the true gradient -2θ, so the mean of ĝ over many draws is -2θ
    rng = make_rng(1)
    theta = rng.standard_normal(20)
    total = np.zeros(20)
    for _ in range(2000):
        noise = draw_noise(rng, 50, 20)
        total += es_gradient(quadratic(theta + 0.1 * noise), noise, 0.1)
    mean = total / 2000
    error = np.linalg.norm(mean + 2 * theta) / np.linalg.norm(2 * theta)
    assert error < 0.03  # 1.4 % here; one estimate alone is typically about 30 % off


def test_antithetic_pairs_cancel_a_constant_added_to_the_fitness():
    def squared_error(antithetic: bool, offset: float) -> float:
        rng, theta, errors = make_rng(5), np.ones(20), []
        for _ in range(100):
            noise = draw_noise(rng, 50, 20, antithetic)
            g = es_gradient(offset + quadratic(theta + 0.1 * noise), noise, 0.1)
            errors.append(float(((g + 2 * theta) ** 2).sum()))
        return float(np.mean(errors))

    mirrored = squared_error(True, 0.0)
    assert squared_error(True, 1000.0) == pytest.approx(mirrored, rel=1e-6)  # the offset cancels
    independent = squared_error(False, 0.0)
    assert independent > 10 * mirrored  # mirrors also cancel the curvature's noise
    assert squared_error(False, 1000.0) > 1000 * independent  # independent nudges do not


def test_equally_fit_mirrors_contribute_nothing():
    noise = np.array([[1.0, 2.0], [-1.0, -2.0], [3.0, 0.5], [-3.0, -0.5]])
    f = np.array([0.4, 0.4, 0.9, 0.1])  # pair 1 ties, pair 2 does not
    u = centered_ranks(f)
    assert u[0] == u[1] == 0.0  # the tied pair shares places 1 and 2: (1.5 / 3) - 0.5
    g = es_gradient(u, noise, 1.0)
    np.testing.assert_allclose(g, (u[2] - u[3]) * noise[2] / 4, atol=1e-15)


# ── fitness shaping ────────────────────────────────────────────────────────────────────────


def test_centered_ranks_depend_only_on_the_order():
    f = np.array([0.3, 1.2, 0.3, 1.9, 0.0])
    u = centered_ranks(f)
    np.testing.assert_allclose(u, [-0.125, 0.25, -0.125, 0.5, -0.5])  # tied 0.3s share 1.5
    assert u.sum() == pytest.approx(0.0, abs=1e-15)
    for changed in (3 * f + 7, np.exp(f), f**3 - 100):  # any increasing change of F
        assert np.array_equal(centered_ranks(changed), u)
    assert centered_ranks([2.5]).tolist() == [0.0]
    assert centered_ranks([1.0, 1.0, 1.0]).tolist() == [0.0, 0.0, 0.0]
    for bad in ([], [[1.0]], [1.0, np.nan], [np.inf, 0.0]):
        with pytest.raises(ValueError):
            centered_ranks(bad)
    with pytest.raises(ValueError, match="shaping"):
        utilities(f, "z_score")


def test_es_with_adam_closes_in_on_a_quadratics_best():
    rng, theta = make_rng(0), np.full(10, 3.0)
    optimizer = make_optimizer("adam", 0.05)
    start = np.linalg.norm(theta)
    for _ in range(300):
        noise = draw_noise(rng, 20, 10)
        g = es_gradient(centered_ranks(quadratic(theta + 0.1 * noise)), noise, 0.1)
        theta = ascent_step(theta, g, optimizer)
    assert np.linalg.norm(theta) < 0.1 * start  # 9.49 -> 0.016 here


def test_bad_settings_and_shapes_are_refused():
    for change in (
        {"population": 1},
        {"population": 5},  # odd with antithetic pairs
        {"population": True},
        {"sigma": 0.0},
        {"sigma": -0.1},
        {"sigma": float("nan")},
        {"sigma": True},
        {"antithetic": 1},
        {"shaping": "z_score"},
        {"optimizer": "lbfgs"},
        {"learning_rate": 0.0},
        {"optimizer_settings": {"beta": 0.9}},  # Adam has no beta
        {"spec": NetworkSpec(layer_sizes=(7, 3))},
        {"target_laps": 0},
        {"fitness_formula": "lap_count"},
    ):
        with pytest.raises(ValueError):
            ESSettings(**change)
    assert ESSettings(population=5, antithetic=False).population == 5
    with pytest.raises(ValueError):
        es_gradient(np.zeros(3), np.zeros((4, 2)), 0.1)
    with pytest.raises(ValueError):
        es_gradient(np.zeros(4), np.zeros((4, 2)), 0.0)
    with pytest.raises(ValueError):
        ascent_step(np.zeros(3), np.zeros(2), make_optimizer("sgd", 0.1))


# ── the learner on the track ───────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def four_generations():
    """A small ES on the training loop for 4 generations, with θ before each unit."""
    learner = ESLearner(SMALL, TRACK, make_rng(3))
    before, results = [], []
    for _ in range(4):
        before.append(learner.theta.copy())
        results.append(learner.train_unit())
    return learner, before, results


def test_unit_zero_is_the_initial_centre():
    learner = ESLearner(SMALL, TRACK, make_rng(7))
    first = init_network(SMALL.spec, child_rng(make_rng(7), "init")).flatten()
    assert np.array_equal(learner.theta, first)
    assert np.array_equal(learner.current_networks()[0].flatten(), first)
    assert learner.best_fitness is None and isinstance(learner, Resumable)
    assert (learner.name, learner.feedback_kind) == ("es", "episode_score")


def test_every_score_and_every_step_can_be_recomputed(four_generations):
    # an independent noise generator, re-driven networks and a separate Adam give the same run
    learner, before, results = four_generations
    noise_rng = child_rng(make_rng(3), "noise")
    adam = make_optimizer("adam", SMALL.learning_rate)
    best = -np.inf
    for k, r in enumerate(results):
        theta = before[k]
        noise = draw_noise(noise_rng, 4, theta.size)
        genomes = np.vstack([theta, theta + SMALL.sigma * noise])
        again = evaluate(networks_of(SMALL.spec, genomes), TRACK, SMALL.evaluation())
        line, m = r.extra["population"], r.metrics
        assert line["fitness"] == again.fitness[1:].tolist()  # row order = nudge order
        assert line["centre_fitness"] == m["centre_fitness"] == again.fitness[0]
        assert r.env_steps == again.env_steps > 0  # the centre's car-steps included
        assert len(line["finished"]) == len(line["crashed"]) == 4
        assert line["best"] == int(np.argmax(again.fitness[1:]))
        assert m["member_best_fitness"] == again.fitness[1:].max()
        assert m["median_fitness"] == np.median(again.fitness[1:])
        g = es_gradient(centered_ranks(again.fitness[1:]), noise, SMALL.sigma)
        expected = adam.step([theta], [-g])[0]  # ascent: Adam minimises, so it is given -g
        following = before[k + 1] if k + 1 < len(before) else learner.theta
        assert np.array_equal(following, expected)  # exactly, not roughly
        assert m["grad_norm"] == pytest.approx(np.linalg.norm(g), rel=1e-12)
        assert m["step_norm"] == pytest.approx(np.linalg.norm(expected - theta), rel=1e-12)
        improved = m["centre_fitness"] > best
        assert m["improved"] == r.new_best == improved
        best = max(best, m["centre_fitness"])
        assert m["best_fitness"] == best and not r.diverged
    assert any(not np.array_equal(a, b) for a, b in zip(before, before[1:], strict=False))


def test_the_checkpoint_is_the_centre_the_unit_scored(four_generations):
    learner, before, _ = four_generations
    assert np.array_equal(learner.current_networks()[0].flatten(), before[-1])  # not θ_4
    assert not np.array_equal(learner.theta, before[-1])


def test_same_seed_same_run_other_seed_other(four_generations):
    learner, _, results = four_generations
    again = ESLearner(SMALL, TRACK, make_rng(3))
    for r in results:
        other = again.train_unit()
        assert other.metrics == r.metrics and other.extra == r.extra
        assert other.env_steps == r.env_steps
    assert np.array_equal(again.theta, learner.theta)
    assert not np.array_equal(ESLearner(SMALL, TRACK, make_rng(4)).theta, learner.centre)


DECAYED = dataclasses.replace(
    SMALL, optimizer_settings={**SMALL.optimizer_settings, "lr_half_life": 2, "weight_decay": 0.01}
)


@pytest.mark.parametrize("settings", [SMALL, DECAYED], ids=["plain", "with-decay"])
def test_state_and_restore_continue_exactly(settings):
    """Also with learning-rate decay and weight decay on (L4.2): the schedule resumes too."""
    a = ESLearner(settings, TRACK, make_rng(11))
    a.train_unit()
    a.train_unit()
    saved = a.state()
    b = ESLearner(settings, TRACK, make_rng(999))  # different generators and θ, then restored
    b.restore(saved)
    for _ in range(2):
        ra, rb = a.train_unit(), b.train_unit()
        assert ra.metrics == rb.metrics and ra.extra == rb.extra and ra.env_steps == rb.env_steps
    assert np.array_equal(a.theta, b.theta) and a.optimizer.t == b.optimizer.t == 4
    assert a.current_networks()[0].equals(b.current_networks()[0])
    fresh = ESLearner(settings, TRACK, make_rng(11))
    fresh.restore(ESLearner(settings, TRACK, make_rng(11)).state())  # an untrained learner too
    assert fresh.best_fitness is None and fresh.optimizer.t == 0


def test_a_step_that_is_not_finite_is_reported_and_not_taken():
    class Broken:
        def step(self, params, grads):
            return [np.full_like(params[0], np.inf)]

    learner = ESLearner(SMALL, TRACK, make_rng(2))
    theta = learner.theta.copy()
    learner.optimizer = Broken()
    r = learner.train_unit()
    assert r.diverged and r.metrics["step_norm"] is None
    assert np.array_equal(learner.theta, theta)


@pytest.mark.slow  # trains and resumes a run through the runner
def test_a_failed_run_resumes_exactly_through_the_runner(tmp_path, monkeypatch):
    def train(folder, learner) -> RunStore:
        store = RunStore.create(tmp_path / folder, "es", "t", {"seed": 5})
        run(learner, store, Budget(units=4), exams=False, mirror=False)
        return store

    reference = train("a", ESLearner(SMALL, TRACK, make_rng(5)))
    original = ESLearner.train_unit

    def fails_in_generation_3(self):
        if self.units == 2:
            raise RuntimeError("the process died")
        return original(self)

    monkeypatch.setattr(ESLearner, "train_unit", fails_in_generation_3)
    with pytest.raises(RuntimeError):
        train("b", ESLearner(SMALL, TRACK, make_rng(5)))
    monkeypatch.undo()
    (folder,) = [p for p in (tmp_path / "b").iterdir() if p.is_dir()]
    store = RunStore.open(folder)
    assert store.read_meta()["status"] == "failed" and len(store.read_metrics()) == 2
    store.append_extra_line("population", {"unit": 3, "fitness": [9.9]})  # left by a kill
    status = resume(ESLearner(SMALL, TRACK, make_rng(5)), store, mirror=False)
    assert status == "completed"

    def metrics(s: RunStore) -> list[dict]:
        return [{k: v for k, v in m.items() if k != "wall_clock_s"} for m in s.read_metrics()]

    assert metrics(store) == metrics(reference) and len(metrics(store)) == 4
    assert store.read_extra_lines("population") == reference.read_extra_lines("population")
    assert store.checkpoint_units() == reference.checkpoint_units()
    for unit in store.checkpoint_units():
        assert store.load_checkpoint(unit).equals(reference.load_checkpoint(unit))
    (state_a, _), (state_b, _) = store.load_state(), reference.load_state()
    assert state_a.info == state_b.info
    assert all(np.array_equal(state_a.arrays[k], state_b.arrays[k]) for k in state_b.arrays)


def test_held_out_tracks_are_refused():
    with pytest.raises(ValueError, match="held-out"):
        ESLearner(SMALL, HELD_OUT, make_rng(0))


# ── limitation L9.4: the rewind and the closing unit (ADR-131) ────────────────────────────


class _Planted:
    """An evaluation whose centre scores a planted sequence; the nudges score row order."""

    def __init__(self, centre_scores):
        self.scores, self.calls = list(centre_scores), 0

    def __call__(self, networks, tracks, settings):
        from types import SimpleNamespace

        n = len(networks)
        centre = self.scores[self.calls] if self.calls < len(self.scores) else 0.0
        self.calls += 1
        fitness = np.concatenate([[centre], np.arange(1, n, dtype=np.float64)])
        status = np.zeros((n, 2), dtype=np.int8)
        return SimpleNamespace(fitness=fitness, status=status, env_steps=7 * n)


def test_the_rewind_goes_back_to_the_best_centre_after_k_stale_generations(monkeypatch):
    # the Brief's example, k = 3: centres 0.40, 0.90, 0.85, 0.70, 0.60, then the best again
    import neurodrive.learn.evolution.es as es_module

    planted = _Planted([0.40, 0.90, 0.85, 0.70, 0.60, 0.90, 0.80, 0.70, 0.60])
    monkeypatch.setattr(es_module, "evaluate", planted)
    learner = ESLearner(dataclasses.replace(SMALL, rewind_after=3), TRACK, make_rng(1))
    before, rewound = [], []
    for _ in range(9):
        before.append(learner.theta.copy())
        memory = learner._memory()
        r = learner.train_unit()
        rewound.append(r.metrics["rewound"])
        if learner.units == 2:
            best_theta, best_memory = before[1].copy(), memory
    assert rewound == [False, False, False, False, True, False, False, True, False]
    assert learner.rewinds == 2 and learner.best_unit == 2
    # generation 6 started from generation 2's centre, with Adam's memory before its step
    assert np.array_equal(before[5], best_theta)
    assert np.array_equal(before[8], best_theta)
    learner2 = ESLearner(dataclasses.replace(SMALL, rewind_after=3), TRACK, make_rng(1))
    planted.calls = 0
    for _ in range(5):
        learner2.train_unit()
    assert learner2.optimizer.t == best_memory["t"]
    for a, b in zip(learner2.optimizer.first_moments, best_memory["first_moments"], strict=True):
        assert np.array_equal(a, b)


def test_without_the_options_nothing_changes(four_generations):
    learner, _, results = four_generations
    again = ESLearner(
        dataclasses.replace(SMALL, rewind_after=None, examine_final=False), TRACK, make_rng(3)
    )
    for r in results:
        other = again.train_unit()
        assert other.metrics == r.metrics and "rewound" not in other.metrics
    assert np.array_equal(again.theta, learner.theta)
    assert again.close_unit() is None
    info = again.state().info
    assert "rewind" not in info and "closed" not in info


def test_a_rewinding_learner_resumes_exactly(monkeypatch):
    import neurodrive.learn.evolution.es as es_module

    scores = [0.40, 0.90, 0.85, 0.70, 0.60, 0.90, 0.80, 0.70]
    settings = dataclasses.replace(SMALL, rewind_after=2)
    monkeypatch.setattr(es_module, "evaluate", _Planted(scores))
    a = ESLearner(settings, TRACK, make_rng(4))
    for _ in range(3):
        a.train_unit()
    saved = a.state()
    rest_a = [a.train_unit().metrics for _ in range(5)]
    monkeypatch.setattr(es_module, "evaluate", _Planted(scores[3:]))
    b = ESLearner(settings, TRACK, make_rng(99))
    b.restore(saved)
    rest_b = [b.train_unit().metrics for _ in range(5)]
    assert rest_a == rest_b and np.array_equal(a.theta, b.theta) and a.rewinds == b.rewinds


def test_bad_rewind_and_final_settings_are_refused():
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            dataclasses.replace(SMALL, rewind_after=bad)
    with pytest.raises(ValueError):
        dataclasses.replace(SMALL, examine_final=1)


@pytest.mark.slow  # trains a small run with Driving Exams
def test_the_closing_unit_checkpoints_the_last_step_through_the_runner(tmp_path):
    settings = dataclasses.replace(SMALL, examine_final=True)
    learner = ESLearner(settings, TRACK, make_rng(6))
    store = RunStore.create(tmp_path, "es", "t", {"seed": 6})
    assert run(learner, store, Budget(units=2), exams=True, mirror=False) == "completed"
    metrics = store.read_metrics()
    assert [m["unit"] for m in metrics] == [1, 2, 3]
    assert (
        metrics[2]["closing"] is True
        and metrics[2]["env_steps_total"] > metrics[1]["env_steps_total"]
    )
    assert 3 in store.checkpoint_units() and store.load_exam(3) is not None
    assert np.array_equal(store.load_checkpoint(3).flatten(), learner.theta)  # θ after step 2
    assert not np.array_equal(store.load_checkpoint(2).flatten(), learner.theta)
    assert learner.close_unit() is None  # never twice
    assert len(store.read_extra_lines("population")) == 2
