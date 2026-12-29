"""Per-car grip, drag and brakes (limitation L12.2, ADR-147): ``CarFactors`` in the physics.

Factors of 1 must give the old physics bit for bit; a factor must change exactly the constant it
names, as ``changed_car`` does for a whole world; a ``WorldGroup`` must join the worlds' factors
and step them exactly as the worlds step alone.
"""

from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.rng import make_rng
from neurodrive.env.car import DEFAULT_PARAMS, CarFactors, CarState, step_cars
from neurodrive.env.disturb import changed_car
from neurodrive.env.track import Track, load_tracks
from neurodrive.env.world import World, WorldConfig, WorldGroup
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR

REPO = Path(__file__).resolve().parents[2]
TRACK = Track.from_json(REPO / "tracks" / "train_loop_01.json")
CONFIG = WorldConfig.for_track(TRACK, 1)


def _random_state(rng: np.random.Generator, n: int) -> CarState:
    state = CarState.from_pose(
        rng.uniform(-50, 50, n),
        rng.uniform(-50, 50, n),
        rng.uniform(-3, 3, n),
        rng.uniform(0, 30, n),
    )
    return state.with_alive(rng.uniform(size=n) > 0.2)


def _same_state(a: CarState, b: CarState) -> None:
    for name in ("x", "y", "psi", "v", "alive"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


def _drive(world: World, steps: int, seed: int) -> list[np.ndarray]:
    """Drive the world with seeded random actions; return every step's speeds and positions."""
    rng = make_rng(seed)
    out = []
    for _ in range(steps):
        if world.done:
            break
        n = world.n
        world.step(rng.uniform(-1, 1, n), rng.uniform(-1, 1, n))
        out.append(np.concatenate([world.cars.x, world.cars.y, world.cars.v, world.status]))
    return out


def test_factors_of_one_give_the_old_step_bit_for_bit():
    rng = make_rng(3)
    for _ in range(20):
        state = _random_state(rng, 64)
        steer, throttle = rng.uniform(-1.2, 1.2, 64), rng.uniform(-1.2, 1.2, 64)
        old = step_cars(state, steer, throttle)
        new = step_cars(state, steer, throttle, DEFAULT_PARAMS, factors=CarFactors.ones(64))
        _same_state(old, new)


@pytest.mark.parametrize(
    ("name", "factor"), [("grip", 0.8), ("drag", 1.5), ("drag", 0.75), ("brakes", 0.5)]
)
def test_a_factor_changes_exactly_the_constant_it_names(name, factor):
    """A car with one factor drives exactly as a world built with ``changed_car`` of it: the same
    numbers to the last bit, over a whole seeded drive from the exam's starts."""
    n = 10
    values = {k: np.ones(n) for k in ("grip", "drag", "brakes")}
    values[name] = np.full(n, factor)
    s0 = np.linspace(0, TRACK.length, n, endpoint=False)
    whole = World(TRACK, CONFIG, changed_car({name: factor}))
    whole.reset(s0=s0)
    each = World(TRACK, CONFIG)
    each.reset(s0=s0, factors=CarFactors(**values))
    a, b = _drive(whole, 600, 5), _drive(each, 600, 5)
    assert len(a) == len(b) and len(a) > 30
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


def test_grip_and_brakes_do_what_their_names_say():
    """Grip limits the turn and brakes the slowing: one car of each, the same commands."""
    state = CarState.from_pose(np.zeros(3), np.zeros(3), np.zeros(3), np.full(3, 20.0))
    factors = CarFactors(np.array([1.0, 0.5, 1.0]), np.ones(3), np.array([1.0, 1.0, 0.5]))
    turned = step_cars(state, np.ones(3), np.zeros(3), factors=factors)
    assert turned.psi[1] == pytest.approx(turned.psi[0] / 2)  # half the grip, half the turn
    assert turned.psi[2] == turned.psi[0]  # brakes do not change a turn
    braked = step_cars(state, np.zeros(3), -np.ones(3), factors=factors)
    slow = 20.0 - braked.v
    assert slow[2] < slow[0] and slow[1] == slow[0]  # half the brakes slow less; grip does not


def test_a_world_group_joins_the_factors_exactly():
    roads = load_tracks(["training/train_gentle_01", "training/train_tight_01"], DEFAULT_TRACKS_DIR)
    rng = make_rng(11)
    factors = [
        CarFactors(rng.uniform(0.7, 1, 4), rng.uniform(0.75, 1.5, 4), rng.uniform(0.5, 1, 4)),
        None,  # one world with the normal car: ones in the joined arrays
    ]

    def worlds() -> list[World]:
        out = []
        for road, f in zip(roads, factors, strict=True):
            w = World(road, WorldConfig.for_track(road, 1))
            w.reset(s0=np.linspace(0, road.length, 4, endpoint=False), factors=f)
            out.append(w)
        return out

    alone, joined = worlds(), worlds()
    group = WorldGroup(joined)
    act = make_rng(2)
    for _ in range(300):
        active = [k for k, w in enumerate(alone) if not w.done]
        if not active:
            break
        steer = [act.uniform(-1, 1, 4) for _ in active]
        throttle = [act.uniform(-0.5, 1, 4) for _ in active]
        for k, s, u in zip(active, steer, throttle, strict=True):
            alone[k].step(s, u)
        group.step(active, steer, throttle)
        for a, b in zip(alone, joined, strict=True):
            _same_state(a.cars, b.cars)
            np.testing.assert_array_equal(a.status, b.status)


def test_bad_factors_are_refused():
    with pytest.raises(ValueError, match="positive"):
        CarFactors(np.array([1.0, 0.0]), np.ones(2), np.ones(2))
    with pytest.raises(ValueError, match="one number per car"):
        CarFactors(np.ones(2), np.ones(3), np.ones(2))
    state = CarState.from_pose(np.zeros(2), np.zeros(2), np.zeros(2))
    with pytest.raises(ValueError, match="factors for 3 cars"):
        step_cars(state, 0.0, 0.0, factors=CarFactors.ones(3))
    with pytest.raises(ValueError, match="factors for 3 cars"):
        World(TRACK, CONFIG).reset(s0=np.zeros(2), factors=CarFactors.ones(3))


def test_a_reset_without_factors_forgets_them():
    world = World(TRACK, CONFIG)
    world.reset(s0=np.zeros(2), factors=CarFactors.ones(2))
    assert world.factors is not None
    world.reset(s0=np.zeros(2))
    assert world.factors is None
