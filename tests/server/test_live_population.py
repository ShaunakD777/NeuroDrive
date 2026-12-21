"""Tests for racing a GA generation in the live session (task 7.6, ADR-057, api v1.22; a run
trained on several roads races start k on road k mod K since limitation L5.1d, ADR-110).

The central check: generation g raced from evaluation start k drives exactly the drives the GA
scored, car for car and to the last digit: every car ends with the status, progress, finish time
and per-start fitness that ``evaluate_genomes`` gives for that network at that start. The ghost
(an earlier generation's champion) drives exactly that champion's scored drive too.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.network import Network
from neurodrive.env.track import Track
from neurodrive.env.world import Status, World, WorldConfig
from neurodrive.experiment.config import parse_config, to_ga_settings
from neurodrive.experiment.runner import train_ga_run
from neurodrive.experiment.store import RunStore
from neurodrive.learn.evolution.ga import GASettings, evaluate_genomes, ranking
from neurodrive.server.live import LiveSession, TrackLibrary
from neurodrive.server.runs import RunLibrary

ROOT = Path(__file__).resolve().parents[2]
TRACKS = ROOT / "tracks"
TRAIN = Track.from_json(TRACKS / "train_loop_01.json")
N, STARTS = 6, 2


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> Path:
    """A runs folder with a small GA run (6 networks, 1 elite, 2 starts, 1 lap, 3 generations),
    a copy of it without saved generations (as a run trained before task 7.6) and a run of
    another method."""
    folder = tmp_path_factory.mktemp("runs")
    config = parse_config(
        {
            "method": "ga",
            "seed": 2,
            "tag": "race",
            "population": {"size": N, "elite": 1},
            "variation": {"mutation_rate": 0.2, "mutation_strength": 0.3},
            "fitness": {"start_fractions": [0.0, 0.5], "lateral_offsets": [0.0], "target_laps": 1},
            "budget": {"units": 3},
            "exams": False,
        }
    )
    store = train_ga_run(config, folder).store
    old = folder / store.path.name.replace("-race", "-old")
    shutil.copytree(store.path, old)
    shutil.rmtree(old / "extra" / "generations")
    RunStore.create(folder, "random_search", "other", {"method": "random_search"}).finish(
        "completed", "units"
    )
    return folder


def run_id(runs: Path, tag: str) -> str:
    (path,) = [p for p in runs.iterdir() if p.name.endswith(f"-{tag}")]
    return path.name


def settings_of(runs: Path) -> GASettings:
    return to_ga_settings(parse_config(RunStore.open(runs / run_id(runs, "race")).read_config()))


def generation(runs: Path, unit: int) -> np.ndarray:
    store = RunStore.open(runs / run_id(runs, "race"))
    return store.load_unit_arrays("generations", unit)["genomes"]


def line(runs: Path, unit: int) -> dict:
    store = RunStore.open(runs / run_id(runs, "race"))
    return {r["unit"]: r for r in store.read_extra_lines("population")}[unit]


def session_for(runs: Path) -> LiveSession:
    return LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))


def send(session: LiveSession, **command) -> list:
    return session.handle_text(json.dumps(command))


def race(session: LiveSession, run: str, unit: int, start: int = 0, ghost: int | None = None):
    population = {"run": run, "unit": unit, "start": start, "ghost_unit": ghost}
    # the track asked for is replaced by the run's fitness track
    return send(
        session,
        type="load_scenario",
        track="hairpins_01",
        policy="population",
        population=population,
    )


def play_to_the_end(session: LiveSession):
    replies = []
    while not session._world.done:
        session._advance(500)
        replies = session._frame_and_end()
    (end,) = [m for m in replies if m.type == "episode_end"]
    return end


# ── the race is the GA's evaluation ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("unit", [1, 2, 3])
@pytest.mark.parametrize("start", [0, 1])
def test_a_raced_generation_drives_exactly_the_drives_the_ga_scored(runs, unit, start):
    settings = settings_of(runs)
    run = run_id(runs, "race")
    ghost = None if unit == 1 else 1  # generation 1's champion races generations 2 and 3
    session = session_for(runs)
    replies = race(session, run, unit, start, ghost)
    assert [m.type for m in replies] == ["scenario", "network", "frame"]
    scored = evaluate_genomes(generation(runs, unit), TRAIN, settings).evaluation
    end = play_to_the_end(session)
    world = session._world
    cars = range(N + (ghost is not None))
    expected = [(scored, i) for i in range(N)]
    if ghost is not None:
        champion = line(runs, ghost)["champion"]
        expected.append(
            (evaluate_genomes(generation(runs, ghost), TRAIN, settings).evaluation, champion)
        )
    for car, (ev, row) in zip(cars, expected, strict=True):
        assert int(world.status[car]) == int(ev.status[row, start])
        progress = np.clip(world.progress[car] / TRAIN.length, 0.0, 1.0)
        assert progress == ev.progress_frac[row, start]  # to the last digit
        if world.status[car] == Status.FINISHED:
            assert session._end_step[car] * world.dt == ev.finish_time[row, start]
        assert end.fitness[car] == round(float(ev.per_start[row, start]), 6)
    assert len(end.fitness) == len(expected) == world.n


@pytest.mark.parametrize("start", [0, 1])
def test_the_saved_outcome_grid_is_what_the_race_shows(runs, start):
    """Task 7.7 follow-up (ADR-059): cell (car i, start k) of the saved per-start arrays is how
    car i ends when the generation races from start k, so clicking a cell shows that drive."""
    run = run_id(runs, "race")
    arrays = RunStore.open(runs / run).load_unit_arrays("generations", 3)
    session = session_for(runs)
    race(session, run, 3, start)
    end = play_to_the_end(session)
    world = session._world
    for car in range(N):
        assert int(world.status[car]) == int(arrays["status"][car, start])
        progress = np.clip(world.progress[car] / TRAIN.length, 0.0, 1.0)
        assert progress == arrays["progress"][car, start]
        if world.status[car] == Status.FINISHED:
            assert session._end_step[car] * world.dt == arrays["finish_time"][car, start]
        assert end.fitness[car] == round(float(arrays["start_fitness"][car, start]), 6)


def test_the_scenario_describes_the_generation(runs):
    run = run_id(runs, "race")
    session = session_for(runs)
    scenario = race(session, run, 3, start=1, ghost=2)[0]
    settings, saved = settings_of(runs), line(runs, 3)
    s0, lateral = settings.evaluation().starts(TRAIN.length)
    assert scenario.policy == "population" and scenario.track == "train_loop_01"
    assert scenario.n_cars == N + 1 and scenario.seed is None and scenario.target_laps == 1
    info = scenario.population
    assert (info.run, info.unit, info.last_unit, info.start, info.n_starts) == (run, 3, 3, 1, 2)
    assert info.start_s0_m == round(float(s0[1]), 3) and info.start_lateral_m == lateral[1]
    assert info.size == N and info.fitness == [float(f"{v:.6g}") for v in saved["fitness"]]
    assert info.ranks == ranking(saved["fitness"])[1].tolist()
    assert info.elite == [0] and info.champion == saved["champion"]
    assert (info.finished, info.crashed) == (saved["finished"], saved["crashed"])
    ghost_line = line(runs, 2)
    assert (info.ghost_unit, info.ghost_car) == (2, N)
    assert info.ghost_fitness == float(f"{ghost_line['fitness'][ghost_line['champion']]:.6g}")
    world = session._world
    assert np.allclose(world.s, s0[1]) and np.allclose(world.lateral_offset, lateral[1])
    first = race(session, run, 1)[0].population
    assert first.elite == [] and first.ghost_unit is None and first.ghost_car is None
    assert session._world.n == N


def test_the_colours_rank_exactly_as_the_ga_ranked(runs):
    # equal fitness keeps the lower row first (task 7.2's stable ranking), in every generation
    session, tied = session_for(runs), 0
    for unit in (1, 2, 3):
        info = race(session, run_id(runs, "race"), unit)[0].population
        fitness = line(runs, unit)["fitness"]
        assert info.ranks == ranking(fitness)[1].tolist()
        for a in range(N):
            for b in range(a + 1, N):
                if fitness[a] == fitness[b]:
                    tied += 1
                    assert info.ranks[a] < info.ranks[b]
    assert tied > 0  # the run has ties (networks at exactly 0), so the rule was really checked


def test_the_ghost_of_the_previous_generation_is_the_elite(runs):
    # with E = 1, row 0 of generation g is generation g - 1's champion: the two drive as one
    session = session_for(runs)
    race(session, run_id(runs, "race"), 3, start=0, ghost=2)
    world = session._world
    moved = False
    while not world.done:
        session._advance(1)
        cars = world.cars
        assert (cars.x[0], cars.y[0], cars.psi[0]) == (cars.x[N], cars.y[N], cars.psi[N])
        moved = moved or cars.v[0] > 0
    assert moved and world.status[0] == world.status[N]


def test_selecting_a_car_shows_its_own_network(runs):
    session = session_for(runs)
    race(session, run_id(runs, "race"), 2, ghost=1)
    genomes, spec = generation(runs, 2), settings_of(runs).spec
    for car in (0, 4):
        network = send(session, type="select_car", index=car)[0]
        assert network.type == "network" and network.car == car
        want = Network.unflatten(spec, genomes[car])
        for sent, w in zip(network.weights, want.weights, strict=True):
            assert np.array_equal(sent, np.round(w, 4))
    ghost = send(session, type="select_car", index=N)[0]
    champion = generation(runs, 1)[line(runs, 1)["champion"]]
    assert np.array_equal(
        ghost.biases[-1], np.round(Network.unflatten(spec, champion).biases[-1], 4)
    )
    frame = send(session, type="step")[0]
    assert frame.selected.trace is not None and frame.selected.explain is not None


def test_reset_races_the_same_generation_again(runs):
    session = session_for(runs)
    race(session, run_id(runs, "race"), 2, start=1)
    first = play_to_the_end(session)
    send(session, type="reset")
    assert session._world.step_count == 0 and (session._end_step == -1).all()
    assert play_to_the_end(session).fitness == first.fitness


@pytest.mark.parametrize(
    "tag, unit, start, ghost, message",
    [
        ("race", 4, 0, None, "has no saved generation 4; saved: 1 to 3"),
        ("race", 2, 2, None, "start 2 does not exist: the run has starts 0 to 1"),
        ("race", 2, 0, 2, "the ghost must come from an earlier generation than 2, got 2"),
        ("old", 1, 0, None, "has no saved generations (trained before task 7.6)"),
        ("other", 1, 0, None, "is a random_search run; population mode needs a GA run"),
    ],
)
def test_a_generation_that_cannot_race_is_refused_in_plain_words(
    runs, tag, unit, start, ghost, message
):
    session = session_for(runs)
    send(session, type="load_scenario", track="train_loop_01", policy="expert")
    (error,) = race(session, run_id(runs, tag), unit, start, ghost)
    assert error.type == "error" and message in error.message
    assert session._scenario.policy == "expert"  # the old scenario is kept


def test_other_refusals(runs):
    session = session_for(runs)
    (error,) = send(session, type="load_scenario", track="train_loop_01", policy="population")
    assert "needs population {run, unit, start}" in error.message
    (error,) = race(session, "20990101-000000-ga-nothing", 1)
    assert "unknown run" in error.message
    population = {"run": run_id(runs, "race"), "unit": 1}
    (error,) = send(
        session, type="load_scenario", track="train_loop_01", policy="expert", population=population
    )
    assert "population works only with the population driver" in error.message
    (error,) = LiveSession(TrackLibrary(TRACKS)).handle_text(
        json.dumps(
            {
                "type": "load_scenario",
                "track": "x",
                "policy": "population",
                "population": population,
            }
        )
    )
    assert "no run folders" in error.message


@pytest.mark.parametrize("formula", ["finish_bonus", "progress", "time_bonus", "true_speed"])
def test_the_race_scores_each_car_with_the_runs_own_formula(tmp_path, formula):
    # task 7.9 (ADR-062): a generation of hand-wired neurons (they finish the loop) in a run
    # trained with another formula shows the f that formula gives, as the GA computed it
    from neurodrive.experiment.baselines import hand_neuron_network, load_hand_neuron

    neuron = hand_neuron_network(load_hand_neuron())
    config = parse_config(
        {
            "method": "ga",
            "tag": "formula",
            "network": {"layer_sizes": [7, 2]},
            "population": {"size": 2, "elite": 1},
            "fitness": {"start_fractions": [0.0], "lateral_offsets": [0.0], "formula": formula},
            "budget": {"units": 1},
            "exams": False,
        }
    )
    store = train_ga_run(config, tmp_path).store
    genomes = np.stack([neuron.flatten(), neuron.flatten()])
    arrays = store.load_unit_arrays("generations", 1)
    store.save_unit_arrays("generations", 1, {**arrays, "genomes": genomes})
    session = session_for(tmp_path)
    race(session, store.path.name, 1)
    end = play_to_the_end(session)
    scored = evaluate_genomes(genomes, TRAIN, to_ga_settings(config)).evaluation
    assert (scored.status == Status.FINISHED).all()
    assert end.fitness == [round(float(v), 6) for v in scored.per_start[:, 0]]
    expected = {"finish_bonus": 2.0, "progress": 1.0}.get(formula)
    if expected is not None:
        assert end.fitness == [expected, expected]
    else:
        assert 1.0 < end.fitness[0] < 2.0


def test_other_drivers_send_no_race_fitness(runs):
    session = session_for(runs)
    send(session, type="load_scenario", track="train_loop_01", policy="constant", n_cars=2)
    end = play_to_the_end(session)
    assert end.fitness is None


# ── a run trained on several roads (limitation L5.1d, ADR-110, api v1.38) ─────────────────────

ROADS = ["training/train_gentle_01", "training/train_tight_01_mirror", "training/train_gentle_02"]
ROAD_TRACKS = [Track.from_json(TRACKS / f"{name}.json") for name in ROADS]
ROAD_STARTS = 4  # 2 fractions x 2 offsets: road 0 drives starts 0 and 3, roads 1, 2 one each


@pytest.fixture(scope="module")
def road_runs(tmp_path_factory) -> Path:
    """A runs folder with a small GA run on 3 training roads (6 networks, 4 starts, 1 lap,
    2 generations): start k is driven on road k mod 3."""
    folder = tmp_path_factory.mktemp("road_runs")
    config = parse_config(
        {
            "method": "ga",
            "seed": 3,
            "tag": "roads",
            "population": {"size": N, "elite": 1},
            "variation": {"mutation_rate": 0.2, "mutation_strength": 0.3},
            "fitness": {
                "tracks": ROADS,
                "start_fractions": [0.0, 0.5],
                "lateral_offsets": [0.0, 1.5],
                "target_laps": 1,
            },
            "budget": {"units": 2},
            "exams": False,
        }
    )
    train_ga_run(config, folder)
    return folder


def road_settings(road_runs: Path) -> GASettings:
    store = RunStore.open(road_runs / run_id(road_runs, "roads"))
    return to_ga_settings(parse_config(store.read_config()))


@pytest.mark.parametrize("unit", [1, 2])
@pytest.mark.parametrize("start", range(ROAD_STARTS))
def test_each_start_races_on_its_own_road_exactly_as_the_ga_scored_it(road_runs, unit, start):
    """Start k races on road k mod K, at that road's start and against its time limit: every car
    ends as ``evaluate_genomes`` scored that network at that start on the same 3 roads, and as
    the saved outcome grid records (progress and finish time to the last digit, f to the 6
    digits the message carries)."""
    run, settings = run_id(road_runs, "roads"), road_settings(road_runs)
    store = RunStore.open(road_runs / run)
    genomes = store.load_unit_arrays("generations", unit)["genomes"]
    arrays = store.load_unit_arrays("generations", unit)
    road = ROAD_TRACKS[start % len(ROADS)]
    session = session_for(road_runs)
    ghost = None if unit == 1 else 1
    scenario = race(session, run, unit, start, ghost)[0]
    assert scenario.type == "scenario" and scenario.track == road.name
    world = session._world
    assert world.track.name == road.name and world.config.time_limit == (
        WorldConfig.for_track(road, 1).time_limit
    )
    s0, lateral = settings.evaluation().starts(road.length)
    placed = World(road, WorldConfig.for_track(road, 1))  # placed as drive_population places it
    placed.reset(s0=np.full(world.n, s0[start]), lateral=np.full(world.n, lateral[start]))
    assert np.array_equal(world.cars.x, placed.cars.x) and np.array_equal(
        world.cars.y, placed.cars.y
    )
    assert np.array_equal(world.cars.psi, placed.cars.psi)
    scored = evaluate_genomes(genomes, ROAD_TRACKS, settings).evaluation
    end = play_to_the_end(session)
    for car in range(N):
        assert int(world.status[car]) == int(scored.status[car, start])
        assert int(world.status[car]) == int(arrays["status"][car, start])
        progress = np.clip(world.progress[car] / road.length, 0.0, 1.0)
        assert progress == scored.progress_frac[car, start] == arrays["progress"][car, start]
        if world.status[car] == Status.FINISHED:
            assert session._end_step[car] * world.dt == scored.finish_time[car, start]
        assert end.fitness[car] == round(float(scored.per_start[car, start]), 6)
        assert end.fitness[car] == round(float(arrays["start_fitness"][car, start]), 6)
    if ghost is not None:  # the ghost: generation 1's champion, at the same start on the same road
        champion = line_of(road_runs, 1)["champion"]
        ghost_scored = evaluate_genomes(
            store.load_unit_arrays("generations", 1)["genomes"], ROAD_TRACKS, settings
        ).evaluation
        assert end.fitness[N] == round(float(ghost_scored.per_start[champion, start]), 6)


def line_of(road_runs: Path, unit: int) -> dict:
    store = RunStore.open(road_runs / run_id(road_runs, "roads"))
    return {r["unit"]: r for r in store.read_extra_lines("population")}[unit]


def test_the_scenario_carries_the_roads_outline_and_every_starts_road(road_runs):
    session = session_for(road_runs)
    scenario = race(session, run_id(road_runs, "roads"), 2, start=1)[0]
    road = ROAD_TRACKS[1]
    assert scenario.track == "train_tight_01_mirror"
    assert scenario.population.start_roads == [
        "train_gentle_01",
        "train_tight_01_mirror",
        "train_gentle_02",
        "train_gentle_01",
    ]
    geometry = scenario.geometry
    assert geometry is not None and geometry.name == road.name and geometry.split == "train"
    assert geometry.length == round(road.length, 3) and geometry.width == road.width
    assert geometry.centerline == np.round(road.points, 2).tolist()
    # a server that lists the training roads itself sends no outline: the browser fetches it
    listed = LiveSession(TrackLibrary(TRACKS / "training"), RunLibrary(road_runs))
    assert race(listed, run_id(road_runs, "roads"), 2, start=1)[0].geometry is None


def test_a_race_on_one_road_sends_no_outline_and_no_start_roads(runs):
    scenario = race(session_for(runs), run_id(runs, "race"), 1)[0]
    assert scenario.geometry is None and scenario.population.start_roads is None


def test_another_start_moves_the_race_to_its_road_and_reset_keeps_it(road_runs):
    session = session_for(road_runs)
    run = run_id(road_runs, "roads")
    race(session, run, 2, start=0)
    first = play_to_the_end(session)
    assert race(session, run, 2, start=2)[0].track == "train_gentle_02"
    send(session, type="reset")
    assert session._world.track.name == "train_gentle_02"
    assert race(session, run, 2, start=3)[0].track == "train_gentle_01"  # 3 mod 3 = 0
    assert play_to_the_end(session).fitness != first.fitness  # start 3 is 1.5 m left of start 0


@pytest.mark.parametrize(
    "name, message",
    [
        ("validation/val_gentle_01", "whose split is 'validation', not a training road"),
        ("test/test_gentle_01", "whose split is 'heldout', not a training road"),
        ("training/no_such_road", "is not available"),
        ("../tracks/train_loop_01", "will not open"),
        ("training/../train_loop_01", "will not open"),
        ("C:/x", "will not open"),
    ],
)
def test_a_road_a_run_names_is_read_only_if_it_is_a_training_road(tmp_path, name, message):
    with pytest.raises(ValueError, match=message):
        RunLibrary(tmp_path).road(name)


def test_the_road_library_reads_training_roads_from_the_tracks_folder(tmp_path):
    library = RunLibrary(tmp_path, roads_dir=TRACKS)
    road = library.road("training/train_gentle_02")
    assert road.name == "train_gentle_02" and library.road("training/train_gentle_02") is road
    assert library.road("train_loop_01").name == "train_loop_01"
