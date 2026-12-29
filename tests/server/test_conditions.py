"""Changed conditions in the live view (limitation L12.8, ADR-144, api v1.50).

The central check: a drive under changed conditions in the live session is exactly the drive
``run_episode`` makes in a world built with ``changed_car`` and behind ``NoisySensors``, as
Study S12 drove them, to the last digit. With S12's stored runs present, S12's pre-stated failure
(PPO seed 26, brakes x 0.5) and a noisy drive of the same network end every car exactly as S12's
stored drives say.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import make_rng
from neurodrive.env.car import DEFAULT_PARAMS
from neurodrive.env.disturb import LIVE_CAR_CHANGES, NoisySensors, changed_car, noise_rng
from neurodrive.env.episode import run_episode
from neurodrive.env.experts import ScriptedExpert
from neurodrive.env.policies import MLPPolicy, network_policy
from neurodrive.env.sensors import edge_grid, observe
from neurodrive.env.track import Track
from neurodrive.env.world import Status, World, WorldConfig
from neurodrive.experiment.baselines import baseline_config, baseline_network
from neurodrive.experiment.exam import EXAM_V1, exam_starts, shifted_starts
from neurodrive.experiment.store import RunStore
from neurodrive.server.live import LiveSession, TrackLibrary
from neurodrive.server.runs import RunLibrary
from neurodrive.server.schemas import Conditions, ErrorMessage, ScenarioMessage

ROOT = Path(__file__).resolve().parents[2]
TRACKS = ROOT / "tracks"
RUNS = ROOT / "runs"
LOOP = "train_loop_01"
S12_RUN = "20261216-063039-ppo-s10-ppo-s26"  # S12's pre-stated changed-world failure
S12_UNIT = 55
S12_DRIVES = RUNS / ".s12_drives" / f"{S12_RUN}-u{S12_UNIT}.json"


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> Path:
    """A runs folder with one checkpoint: the hand-wired neuron as a network, which drives laps,
    and a random [7, 16, 16, 2] network, which does not get far."""
    folder = tmp_path_factory.mktemp("runs")
    store = RunStore.create(folder, "hand_neuron", "cond", baseline_config("hand_neuron"))
    store.save_checkpoint(0, baseline_network(baseline_config("hand_neuron")))
    store.save_checkpoint(1, init_network(NetworkSpec(), make_rng(5)))
    store.finish("completed", "units")
    return folder


def run_id(runs: Path) -> str:
    (path,) = runs.iterdir()
    return path.name


def send(session: LiveSession, **command) -> list:
    return session.handle_text(json.dumps(command))


def load(session: LiveSession, policy: str, conditions: dict | None = None) -> list:
    return send(session, type="load_scenario", track=LOOP, policy=policy, conditions=conditions)


def drive_to_end(session: LiveSession) -> None:
    world = session._world
    assert world is not None
    while not world.done:
        session._advance(500)


def reference(network, conditions: dict, track: Track, start_shift=(0.0, 0.0)):
    """The drive S12's way: ``changed_car`` world, the exam's starts, ``NoisySensors``."""
    factors = {k: conditions[k] for k in LIVE_CAR_CHANGES if k in conditions}
    params = changed_car(factors) if factors else DEFAULT_PARAMS
    world = World(track, WorldConfig.for_track(track, EXAM_V1.target_laps), params)
    if start_shift == (0.0, 0.0):
        s0, lateral = exam_starts(track.length)
        world.reset(s0=s0, lateral=lateral)
    else:
        s0, lateral, heading = shifted_starts(track.length, *start_shift)
        world.reset(s0=s0, lateral=lateral, heading_offset=heading)
    policy = network_policy(network)
    sigma = conditions.get("noise_m", 0.0)
    if sigma > 0:
        rng = noise_rng(conditions.get("noise_seed", 122), sigma, conditions.get("noise_repeat", 0))
        policy = NoisySensors(policy, sigma, rng)
    return run_episode(world, policy), world


def live_drive(runs: Path, unit: int, conditions: dict, **extra) -> LiveSession:
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
    out = send(
        session,
        type="load_scenario",
        track=LOOP,
        policy="checkpoint",
        checkpoint={"run": run_id(runs), "unit": unit},
        conditions=conditions,
        **extra,
    )
    assert isinstance(out[0], ScenarioMessage), out[0]
    drive_to_end(session)
    return session


def assert_same_drive(session: LiveSession, rec, world: World) -> None:
    live = session._world
    assert live is not None
    assert live.step_count == world.step_count
    assert np.array_equal(live.status, world.status)
    assert np.array_equal(live.progress, world.progress)  # bit for bit
    assert np.array_equal(live.cars.x, world.cars.x)
    assert np.array_equal(live.cars.v, world.cars.v)
    memory = session._memory
    n = rec.action.shape[0]
    assert memory.end == n
    # The memory holds what the driver was shown and did, step for step, as run_episode's.
    assert np.array_equal(memory.action[:n], rec.action)


@pytest.mark.parametrize(
    "conditions",
    [
        {"brakes": 0.5},
        {"grip": 0.6},
        {"drag": 2.0},
        {"grip": 0.8, "brakes": 0.25},
        {"top_speed": 1.5, "engine": 1.5},
        {"noise_m": 4.0, "noise_repeat": 2},
        {"noise_m": 8.0, "noise_seed": 7, "brakes": 0.5},
    ],
)
def test_live_drive_equals_run_episode(runs: Path, conditions: dict) -> None:
    track = Track.from_json(TRACKS / f"{LOOP}.json")
    network = RunStore.open(runs / run_id(runs)).load_checkpoint(0)
    rec, world = reference(network, conditions, track)
    session = live_drive(runs, 0, conditions)
    assert_same_drive(session, rec, world)
    if "noise_m" in conditions:  # the memory's observations are the noisy ones the driver saw
        n = rec.action.shape[0]
        assert not np.array_equal(session._memory.observation[:n], rec.observation[:n])


def test_shifted_start_and_changed_car_together(runs: Path) -> None:
    track = Track.from_json(TRACKS / f"{LOOP}.json")
    network = RunStore.open(runs / run_id(runs)).load_checkpoint(0)
    rec, world = reference(network, {"grip": 0.7}, track, start_shift=(1.5, 0.2))
    session = live_drive(runs, 0, {"grip": 0.7}, start_shift={"lateral_m": 1.5, "heading_rad": 0.2})
    assert_same_drive(session, rec, world)


def test_the_changes_matter(runs: Path) -> None:
    """Weak brakes and noise change the drive (else the checks above would prove nothing)."""
    track = Track.from_json(TRACKS / f"{LOOP}.json")
    network = RunStore.open(runs / run_id(runs)).load_checkpoint(0)
    normal, _ = reference(network, {}, track)
    for conditions in ({"grip": 0.5}, {"noise_m": 4.0}):
        changed_rec, _ = reference(network, conditions, track)
        assert not np.array_equal(changed_rec.x[-1], normal.x[-1]) or (
            changed_rec.n_steps != normal.n_steps
        )


def test_reset_drives_the_same_noise_again(runs: Path) -> None:
    session = live_drive(runs, 1, {"noise_m": 4.0})
    first = session._memory.observation[: session._memory.end].copy()
    send(session, type="reset")
    drive_to_end(session)
    assert np.array_equal(session._memory.observation[: session._memory.end], first)


def test_frames_show_what_the_driver_saw(runs: Path) -> None:
    """With noise, the frame's rays and observation are the noisy ones the network acted on, and
    its trace computes the action the car took."""
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
    out = send(
        session,
        type="load_scenario",
        track=LOOP,
        policy="checkpoint",
        checkpoint={"run": run_id(runs), "unit": 1},
        conditions={"noise_m": 8.0},
    )
    frame = out[-1]
    seen = session._observe()
    assert frame.selected.observation == np.round(seen[0], 4).tolist()
    assert frame.selected.rays == np.round(seen[0, :5] * 50.0, 3).tolist()
    world = session._world
    assert world is not None
    exact = observe(world, edge_grid(world.track))
    assert not np.array_equal(seen, exact)
    assert np.array_equal(seen[:, 5:], exact[:, 5:])  # speed and heading error stay exact
    send(session, type="step")
    network = RunStore.open(runs / run_id(runs)).load_checkpoint(1)
    expected = np.clip(MLPPolicy(network).act(seen), -1.0, 1.0)
    assert np.array_equal(session._action, expected)


def test_scenario_echoes_conditions_and_normal_ones_are_none(runs: Path) -> None:
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
    out = load(session, "expert", {"brakes": 0.5})
    scenario = out[0]
    assert isinstance(scenario, ScenarioMessage)
    assert scenario.conditions == Conditions(brakes=0.5)
    assert session._world is not None and session._world.params.a_brk == 8.0
    # The expert plans with the car it drives (S12's scripted expert, told).
    expert = session._policy
    assert isinstance(expert, ScriptedExpert)
    assert np.array_equal(expert.v_ref, ScriptedExpert(session._world).v_ref)
    out = send(session, type="load_scenario", track=LOOP, policy="expert", conditions={})
    assert out[0].conditions is None
    assert session._world.params == DEFAULT_PARAMS
    out = send(session, type="load_scenario", track=LOOP, policy="expert")
    assert out[0].conditions is None


@pytest.mark.parametrize(
    ("policy", "conditions", "words"),
    [
        ("keyboard", {"noise_m": 2.0}, "read the sensors"),
        ("constant", {"noise_m": 2.0}, "read the sensors"),
        ("expert", {"noise_m": 2.0}, "read the sensors"),
        ("racing_expert", {"noise_m": 2.0}, "read the sensors"),
    ],
)
def test_noise_is_refused_for_drivers_that_do_not_sense(
    runs: Path, policy: str, conditions: dict, words: str
) -> None:
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
    send(session, type="load_scenario", track=LOOP, policy="neuron")
    out = send(session, type="load_scenario", track=LOOP, policy=policy, conditions=conditions)
    assert isinstance(out[0], ErrorMessage) and words in out[0].message
    assert session._scenario is not None and session._scenario.policy == "neuron"  # kept


def test_sensing_drivers_and_keyboard_car_changes_are_accepted(runs: Path) -> None:
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
    for policy in ("neuron", "random_networks"):
        out = load(session, policy, {"noise_m": 2.0})
        assert isinstance(out[0], ScenarioMessage)
    out = load(session, "keyboard", {"grip": 0.5})
    assert isinstance(out[0], ScenarioMessage)


def test_population_is_refused(runs: Path) -> None:
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
    out = send(
        session,
        type="load_scenario",
        track=LOOP,
        policy="population",
        population={"run": run_id(runs), "unit": 1},
        conditions={"grip": 0.5},
    )
    assert isinstance(out[0], ErrorMessage)
    assert "GA's own scores" in out[0].message or "generation" in out[0].message


def test_out_of_range_factors_are_invalid(runs: Path) -> None:
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
    for bad in (
        {"brakes": 0.0},
        {"grip": 5.0},
        {"top_speed": 3.5},
        {"engine": 0.0},
        {"noise_m": -1.0},
        {"wind": 2.0},
    ):
        out = send(session, type="load_scenario", track=LOOP, policy="expert", conditions=bad)
        assert isinstance(out[0], ErrorMessage) and "conditions" in out[0].message


def test_saving_and_recording_are_refused_under_changed_conditions(runs: Path, tmp_path) -> None:
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs), datasets_dir=tmp_path)
    send(session, type="load_scenario", track=LOOP, policy="keyboard", conditions={"brakes": 0.5})
    out = send(session, type="record_start")
    assert isinstance(out[0], ErrorMessage) and "changed conditions" in out[0].message
    load(session, "expert", {"brakes": 0.5})
    send(session, type="step")
    out = send(session, type="save_drive", tag="cond")
    assert isinstance(out[0], ErrorMessage) and "changed conditions" in out[0].message
    assert not any(tmp_path.iterdir())


def test_a_faster_car_passes_the_old_top_speed(runs: Path) -> None:
    """LV.10: the expert, told of its car, passes 30 m/s and never 45; the speed input is the
    share of the car's own top speed, and factors of 1 are the normal car exactly."""
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(runs))
    tops = {}
    for factor in (1.0, 1.5):
        out = send(
            session,
            type="load_scenario",
            track="monza_cw",
            policy="expert",
            conditions={"top_speed": factor, "engine": factor},
        )
        assert out[0].v_max == 30.0 * factor
        assert (out[0].conditions is None) == (factor == 1.0)
        drive_to_end(session)
        memory = session._memory
        v = memory.v[: memory.end]
        tops[factor] = v.max()
        assert np.array_equal(memory.observation[: memory.end, :, 5], v / (30.0 * factor))
        if factor == 1.0:
            assert session._world.params == DEFAULT_PARAMS
    assert tops[1.0] <= 30.0 < tops[1.5] <= 45.0


# ── S12's own drives (need the stored runs) ───────────────────────────────────────────────────

needs_s12 = pytest.mark.skipif(
    not (RUNS / S12_RUN).is_dir() or not S12_DRIVES.is_file(),
    reason="needs S12's PPO seed 26 run and its stored drives in runs/",
)


@needs_s12
@pytest.mark.parametrize(
    ("key", "conditions"),
    [
        ("brakes 0.5", {"brakes": 0.5}),
        ("noise 4 #2", {"noise_m": 4.0, "noise_seed": 122, "noise_repeat": 2}),
        ("grip 0.6", {"grip": 0.6}),
        ("nothing", {}),
    ],
)
def test_s12_failure_replays_exactly(key: str, conditions: dict) -> None:
    """S12's PPO seed 26, checkpoint 55, replayed in the app under S12's condition: every car ends
    at the same step, with the same status and the same progress, bit for bit, as S12's stored
    drive (car 8, index 7, of "brakes 0.5": crashed at step 202, progress 0.0871...)."""
    stored = json.loads(S12_DRIVES.read_text(encoding="utf-8"))["drives"][key]
    session = LiveSession(TrackLibrary(TRACKS), RunLibrary(RUNS))
    out = send(
        session,
        type="load_scenario",
        track=LOOP,
        policy="checkpoint",
        checkpoint={"run": S12_RUN, "unit": S12_UNIT},
        conditions=conditions,
    )
    assert isinstance(out[0], ScenarioMessage), out[0]
    drive_to_end(session)
    world = session._world
    assert world is not None
    target = world.config.target_laps * world.track.length
    for car, episode in enumerate(stored):  # scored as experiment/metrics.py scores
        assert int(session._end_step[car]) == episode["steps"], car
        assert Status(int(world.status[car])).name.lower() == episode["status"], car
        frac = min(max(float(world.progress[car]) / target, 0.0), 1.0)
        assert frac == episode["progress_frac"], car
    if key == "brakes 0.5":
        assert int(session._end_step[7]) == 202
        assert stored[7]["progress_frac"] == 0.08710983770285684
