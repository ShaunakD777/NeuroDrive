"""Tests for ``World.distance``: the metres each car really drove (limitation L7.2, ADR-124)."""

from pathlib import Path

import numpy as np
import pytest

from neurodrive.env.car import CarParams
from neurodrive.env.track import load_tracks
from neurodrive.env.world import World, WorldConfig, WorldGroup

TRACKS = Path(__file__).resolve().parents[2] / "tracks"
ROADS = load_tracks(["train_loop_01", "monza_cw"], TRACKS)


def test_a_car_at_constant_speed_drives_speed_times_time():
    # 15 m/s for 30 steps of 1/30 s is 15 m; without drag and with the pedal at 0 it keeps 15 m/s
    world = World(ROADS[0], params=CarParams(drag=1e-12))
    world.reset(s0=[0.0, 0.0], lateral=[0.0, 1.0], speed=[15.0, 0.0])
    assert world.distance.tolist() == [0.0, 0.0]
    for _ in range(30):
        world.step([0.0, 0.0], [0.0, 0.0])
    assert world.distance == pytest.approx([15.0, 0.0])


def test_the_distance_is_the_length_of_the_path_and_stops_with_the_car():
    world = World(ROADS[0], WorldConfig.for_track(ROADS[0]))
    world.reset(s0=[0.0, 0.0, 200.0], speed=10.0)
    path = np.zeros(3)
    at_crash = None
    for step in range(200):
        x, y = world.cars.x.copy(), world.cars.y.copy()
        # car 0 turns into the wall at full lock; the others weave down the road
        weave = 0.05 * np.sin(step / 5.0)
        world.step([1.0, weave, -weave], [1.0, 0.1, 0.2])
        path += np.hypot(world.cars.x - x, world.cars.y - y)
        if at_crash is None and not world.running[0]:
            at_crash = world.distance[0]
            assert world.running.any()  # others drive on
    assert at_crash is not None and world.distance[0] == at_crash > 0
    assert world.distance == pytest.approx(path, rel=1e-9)
    world.reset(n=3)
    assert world.distance.tolist() == [0.0, 0.0, 0.0]


def test_driving_backwards_along_the_road_still_adds_metres():
    world = World(ROADS[0])
    world.reset(s0=50.0, heading_offset=np.pi, speed=10.0)
    for _ in range(15):
        world.step(0.0, 0.3)
    assert world.progress[0] < 0 < world.distance[0]
    assert world.distance[0] == pytest.approx(-world.progress[0], rel=0.05)


def test_a_group_of_worlds_measures_the_same_distance():
    alone, grouped = (
        [World(road, WorldConfig.for_track(road)) for road in ROADS] for _ in range(2)
    )
    for worlds in (alone, grouped):
        for world in worlds:
            world.reset(s0=[0.0, 100.0], speed=[5.0, 12.0])
    group = WorldGroup(grouped)
    for _ in range(120):
        active = [k for k, w in enumerate(alone) if not w.done]
        for k in active:
            alone[k].step([1.0, 0.02], [0.8, 0.5])
        group.step(active, [[1.0, 0.02]] * len(active), [[0.8, 0.5]] * len(active))
    for a, b in zip(alone, grouped, strict=True):
        assert not a.running[0]  # one car of each road has stopped
        assert a.distance.tobytes() == b.distance.tobytes()
