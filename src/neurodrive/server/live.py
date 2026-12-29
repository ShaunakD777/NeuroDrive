"""Live sessions: a simulation that runs on a clock while the browser sends commands (api v1.2).

``LiveSession`` is the whole live-driving logic with no sockets in it, which makes it easy to
test. It is used like this: feed it each text message the browser sends (``handle_text``) and call
``tick`` regularly with the current time; both return the messages to send back. The WebSocket
route in ``app.py`` only moves text between the socket and these two methods.

How time works. The physics always advances in fixed steps of ``dt`` = 1/30 s. The *speed factor*
changes how many steps are taken per second of real time, never their size: at speed 2 the world
needs 2 * 30 = 60 steps per real second. ``tick`` adds ``elapsed * 30 * speed`` to a running tally
of steps that are *due*. Once at least ``max(1, speed)`` steps are due it runs all the whole steps
and sends one frame, keeping the fraction. So a frame covers one step at speeds up to 1 and
``speed`` steps above it: frames per second = min(30, 30 * speed) on average, never more than 30,
and the pace stays smooth even when the timer ticks unevenly (Windows timers tick every ~15 ms).
Real time is passed in, never read, so tests can drive the clock by hand. ``next_frame_at`` says
when the next frame becomes due, so the server's ticker can wake exactly then and the frames come
evenly 1/30 s apart (limitation L12.13, ADR-145; ``server/clock.py``).

Replaying a checkpoint (task 5.9, ADR-042). The ``"checkpoint"`` driver loads a saved network
from a run folder and places one car at each of the Driving Exam's starts on the track, in the
exam's order, all driven by that one network as one batch. The session's step loop (observe, act,
step) is the exam's loop, so the drive is the exam drive: every car ends exactly as on the
checkpoint's exam card. Everything a network driver offers (trace, explanations, what-if, trail,
looking back) works on it.

Perturbed starts (task 6.5, ADR-048). With a ``start_shift`` (sideways metres, heading radians)
every exam start is moved by the same shift (``experiment/exam.py: shifted_starts``, the function
Study S5b drives), for the checkpoint driver and for the expert, which then drives the same 10
starts. Shift (0, 0) is the plain replay.

Keyboard demonstrations (task 6.1b, ADR-051, api v1.20). ``record_start`` (keyboard driver, one
car, a training track, step 0) opens a :class:`DemoRecorder`. ``_advance`` hands it the
observation and the clipped action of every step in which the car is running, just before the
world moves, so the frames are the session's own steps. A drive ends with the episode, a reset
or ``record_stop``; ``record_stop`` with ``save`` writes dataset v1 (teacher ``keyboard``) into
the session's datasets folder.

Smooth steering (limitation L6.6, ADR-125, api v1.43). ``load_scenario.steering = "smooth"`` makes
the keyboard driver move the wheel toward the held key by 0.1 a step instead of jumping to full
lock; the browser still sends only -1, 0 or +1. Reset straightens the wheel. A recording made that
way says so in its teacher params, so it is never merged with a plain one.

Racing a GA generation (task 7.6, ADR-057, api v1.22). The ``"population"`` driver loads one
saved generation of a GA run (``extra/generations/unit_<g>.npz``): car i is row i, every car
starts at one of the run's evaluation starts on its fitness track, and an earlier generation's
champion can drive along as the last car, the ghost. Cars never interact and every per-car
calculation (sensors, the car's own network, the physics) uses only that car's numbers, so car
i's drive is exactly the drive the GA scored for network i at that start: the ``episode_end``
message's per-car ``fitness`` equals the GA's per-start fitness f = p + c (1 - t / T) bit for
bit. The session notes the step at which each car stops (t = that step times dt) for it.
A run trained on K roads (limitation L5.1d, ADR-110, api v1.38) races start k on road k mod K, as
the GA dealt it, loaded by ``RunLibrary.road`` from where training found it. When the server's
track list does not offer that road, the scenario message carries its outline (``geometry``).
Since api v1.44 (limitation L7.7, ADR-127) ``population.track`` moves the race to any road of the
track list, held-out ones too, for watching only: every car starts at the start's share of that
road's length, with its offset and turn, against that road's time limit, and is scored with the
run's formula on that road. The colours stay the training ranks, and ``trained_road`` names the
road the start was trained on. Car i still drives exactly as network i would alone there.

Replaying with noise (limitation L10.1b, ADR-134, api v1.48). ``checkpoint.noisy`` replays an RL
checkpoint as its policy trained: every action is the network's output plus sigma times a seeded
draw, clipped to [-1, 1] (``experiment/noisy_exam.py``: sigma of metrics line max(1, unit), one
generator per track from the run's seed). The session asks for every car's action at every step,
as the exam does, so the draws line up with the noisy card's and every car ends as that card
says. Reset builds the generator again, so it drives the same nudges again.

Changed conditions (limitation L12.8, ADR-144, api v1.50). ``load_scenario.conditions`` changes
the car (grip, drag and brakes times a factor, ``env/disturb.py: changed_car``) and the sensors
(noise sigma in metres, drawn from S12's stream ``noise_rng(seed, sigma, repeat)``) for the drive,
exactly as Study S12 drove its tests: the world is built with the changed car, and ``_observe``
adds the sensor errors once per step, so the driver, the drive memory, the Network view and the
drawn rays all get the observation the driver was shown. Reset draws the same errors again. A
replayed checkpoint under S12's conditions ends every car exactly as S12's stored drive. Since api
v1.52 (limitation LV.10, ADR-155) the top speed and the engine can be multiplied too.

Rewards, values and returns (task 10.8, ADR-086, api v1.33). Every step of every driver is scored
with the step reward of ``env/feedback.py``, and the trail points carry it. A replayed
reinforcement-learning checkpoint uses its run's own reward and discount; an actor-critic or PPO
one also brings the critic that judged it, whose V(s) goes with every trail point. While paused,
frames carry the selected car's real returns G and the advantages G - V
(``experiment/rl_view.py``). None of this changes the drive.

Looking back over the whole drive (limitation L5.6, ADR-114, api v1.40). The session remembers as
many steps as the drive can have, or as many as fit in ``DRIVE_MEMORY_BYTES`` if that is fewer
(:func:`remembered_steps`). Until then it was always the last 60 s.

Saving a drive after it was driven (limitation L1.8, ADR-115, api v1.41). ``save_drive`` writes
the remembered drive of any driver but the keyboard as a dataset with teacher ``live``: every car
when one driver steers them all, else the selected one. While a neuron drives, ``_advance`` notes
its settings whenever they differ from those of the step before, so the file lists the settings
that really drove, not those at the moment of saving.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import ValidationError

from neurodrive.core.nn.dag import DagNetwork, DagTrace, dag_forward
from neurodrive.core.nn.forward import ForwardTrace, forward
from neurodrive.core.nn.init import init_population
from neurodrive.core.nn.io import AnyNetwork
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.population import Population
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import child_rng, make_rng
from neurodrive.env.car import DEFAULT_PARAMS, CarParams, CarState, step_cars
from neurodrive.env.disturb import LIVE_CAR_CHANGES, NoisySensors, changed_car, noise_rng
from neurodrive.env.experts import EXPERTS, make_expert
from neurodrive.env.feedback import step_with_feedback
from neurodrive.env.policies import (
    SMOOTH_STEER_RATE,
    ConstantPolicy,
    DagPolicy,
    KeyboardPolicy,
    MLPPolicy,
    NeuronPolicy,
    Policy,
    PopulationPolicy,
)
from neurodrive.env.sensors import RAY_ANGLES, RAY_RANGE, edge_grid, observe
from neurodrive.env.track import Track
from neurodrive.env.world import Status, World, WorldConfig
from neurodrive.experiment.exam import EXAM_V1, shifted_starts
from neurodrive.experiment.noisy_exam import (
    NOISY_METHODS,
    checkpoint_std,
    noisy_driver_for,
    run_squashes,
)
from neurodrive.experiment.rl_view import (
    DEFAULT_FEEDBACK,
    FeedbackSettings,
    checkpoint_critic,
    critic_unit,
    return_view,
    run_feedback,
)
from neurodrive.experiment.store import _git_info
from neurodrive.experiment.teachers import network_teacher, training_cost
from neurodrive.explain.contributions import layer_contributions, neuron_contributions
from neurodrive.explain.dag import dag_contributions, dag_receipt, dag_sensitivity
from neurodrive.explain.sensitivity import sensitivity
from neurodrive.learn.evolution.ga import ranking
from neurodrive.learn.evolution.random_search import start_fitness
from neurodrive.learn.rl.actor_critic import critic_values
from neurodrive.learn.supervised.demos import DemoRecorder, live_dataset, save_dataset
from neurodrive.server.runs import RunLibrary
from neurodrive.server.schemas import (
    COMMAND_ADAPTER,
    CarColumns,
    Conditions,
    DagExplanation,
    DagNetworkMessage,
    DagNetworkTrace,
    DagOutputReceipt,
    DatasetSavedMessage,
    EpisodeEndMessage,
    ErrorMessage,
    Explanation,
    ExplanationMessage,
    FeedbackInfo,
    FrameMessage,
    GhostPaths,
    InspectStep,
    KeyState,
    LoadScenario,
    MomentMessage,
    NetworkMessage,
    NetworkTrace,
    NeuronReadout,
    OutputReceipt,
    Pause,
    Play,
    PopulationInfo,
    RecordingMessage,
    RecordStart,
    RecordStop,
    Reset,
    ReturnTrace,
    SaveDrive,
    ScenarioMessage,
    SelectCar,
    SelectedCar,
    SetParam,
    SetSpeed,
    Step,
    TrackGeometry,
    TrackInfo,
    TrailPoints,
    WhatIf,
    WireModel,
)

MAX_CATCH_UP = 0.25  # real seconds of simulation owed after a stall; the rest is dropped
LONGEST_WAIT = 0.1  # the longest wait next_frame_at asks for, well under MAX_CATCH_UP (L12.13)
CONSTANT_THROTTLE = 0.3  # throttle of the "constant" policy
RANDOM_START_LATERAL = 1.0  # metres: random-start sideways range for seeded scenarios
RANDOM_START_HEADING = 0.1  # radians: random-start heading range for seeded scenarios
GHOST_SECONDS = 2.0  # how far ahead the what-if ghost car is drawn (slow cars need time to part)
DRIVE_MEMORY_BYTES = 100_000_000  # the most one session's drive memory may use (ADR-114)
MAX_POPULATION = 200  # the largest GA generation the live view races (plus the ghost)


# Drivers that read the sensors, so sensor noise changes what they do (L12.8).
SENSING_DRIVERS = ("neuron", "random_networks", "checkpoint")
UNDER_CONDITIONS = (
    "{what} under changed conditions cannot be saved: a dataset has no place to say so. "
    "Set the conditions back to normal first"
)


def changed(conditions: Conditions | None) -> Conditions | None:
    """``conditions``, or None when they change nothing (every factor 1, no noise)."""
    if conditions is None:
        return None
    normal = Conditions()
    if all(
        getattr(conditions, name) == getattr(normal, name)
        for name in (*LIVE_CAR_CHANGES, "noise_m")
    ):
        return None
    return conditions


def conditions_refusal(policy: str, conditions: Conditions | None) -> str | None:
    """Why ``policy`` cannot drive under ``conditions`` (in plain words), or None if it can."""
    if conditions is None:
        return None
    if policy == "population":
        return (
            "a raced GA generation shows the GA's own scores, so it drives only under normal "
            "conditions; replay its champion as a checkpoint instead"
        )
    if conditions.noise_m > 0.0 and policy not in SENSING_DRIVERS:
        return (
            "sensor noise changes only drivers that read the sensors "
            f"({', '.join(SENSING_DRIVERS)}); the {policy} driver does not"
        )
    return None


def car_params(conditions: Conditions | None) -> CarParams:
    """The car of ``conditions``: physics v1's with the changed constants multiplied
    (``changed_car``; only factors other than 1, as Study S12 built its cars)."""
    if conditions is None:
        return DEFAULT_PARAMS
    factors = {
        name: getattr(conditions, name)
        for name in LIVE_CAR_CHANGES
        if getattr(conditions, name) != 1.0
    }
    return changed_car(factors) if factors else DEFAULT_PARAMS


@dataclass(frozen=True)
class Race:
    """A loaded GA generation race: where every car starts, the target laps and what the browser
    is told about the generation (``info``)."""

    s0: float
    lateral: float
    target_laps: int
    info: PopulationInfo
    formula: str = "time_bonus"  # the run's fitness formula (task 7.9, ADR-062)
    heading: float = 0.0  # the start's turn: non-zero only for a fresh start (L7.1, ADR-123)


def remembered_steps(limit_steps: int, n_cars: int, *, values: bool = False) -> int:
    """How many steps of a drive the session keeps: R = min(L, M // b) (ADR-114).

    L = ``limit_steps`` is the most steps the drive can have (its time limit), M =
    ``DRIVE_MEMORY_BYTES`` the cap, b the bytes one step of ``n_cars`` cars needs
    (``DriveMemory.step_bytes``). Example: 10 cars on Monza need 1,218 bytes per step, so all
    10,890 steps fit (13.3 MB); 100 cars need 12,108, so the last 8,259 steps are kept (275 s).
    """
    return max(1, min(limit_steps, DRIVE_MEMORY_BYTES // DriveMemory.step_bytes(n_cars, values)))


class DriveMemory:
    """The last ``capacity`` steps of a live drive, for every car (ADR-027).

    Before each physics step t the session calls :meth:`record` with every car's state at step t:
    pose (x, y, psi), speed v, cumulative progress, status code (0 = still running),
    observation o_t (7 numbers), the action a_t chosen from it, and the time. Step t lives in
    row ``t % capacity`` of fixed-size arrays, so the oldest step is overwritten once
    ``capacity`` steps are stored and memory never grows. One step takes 121 bytes per car (15
    numbers of 8 bytes and a status byte; 129 with a critic) and 8 for the time, see
    :meth:`step_bytes`. The operating system hands out the arrays' memory only as rows are first
    written, so a short drive uses little of a large capacity. The observation is stored at full
    precision, so a past forward pass recomputed from it is bit-identical to the one made live.

    After the physics step, :meth:`record_reward` adds the reward that step earned to the same
    row, and ``value`` holds the critic's V(o_t) when the driver has a critic (task 10.8).
    """

    def __init__(self, capacity: int, n_cars: int, *, values: bool = False) -> None:
        self.capacity = capacity
        self.reward = np.zeros((capacity, n_cars))
        self.value = np.zeros((capacity, n_cars)) if values else None
        self.x = np.zeros((capacity, n_cars))
        self.y = np.zeros((capacity, n_cars))
        self.psi = np.zeros((capacity, n_cars))
        self.v = np.zeros((capacity, n_cars))
        self.progress = np.zeros((capacity, n_cars))
        self.status = np.zeros((capacity, n_cars), dtype=np.int8)
        self.observation = np.zeros((capacity, n_cars, 7))
        self.action = np.zeros((capacity, n_cars, 2))
        self.time = np.zeros(capacity)
        self.end = 0  # one past the last recorded step

    @staticmethod
    def step_bytes(n_cars: int, values: bool = False) -> int:
        """The bytes one remembered step of ``n_cars`` cars takes: b = (121 or 129) n + 8."""
        numbers = 6 + 7 + 2 + (1 if values else 0)  # reward, pose, v, progress; o; a; V
        return n_cars * (8 * numbers + 1) + 8

    @property
    def first(self) -> int:
        """The oldest step still remembered."""
        return max(0, self.end - self.capacity)

    def has(self, step: int) -> bool:
        return self.first <= step < self.end

    def record(
        self,
        world: World,
        observation: np.ndarray,
        action: np.ndarray,
        value: np.ndarray | None = None,
    ) -> None:
        """Store step ``world.step_count``: the state before the action, the action, and what the
        critic expected from that state."""
        t = world.step_count
        assert t == self.end, "steps must be recorded in order"
        row, cars = t % self.capacity, world.cars
        self.x[row], self.y[row], self.psi[row], self.v[row] = cars.x, cars.y, cars.psi, cars.v
        self.observation[row] = observation
        self.action[row] = action
        self.progress[row] = world.progress
        self.status[row] = world.status
        self.time[row] = world.time
        if self.value is not None:
            self.value[row] = value
        self.end = t + 1

    def record_reward(self, reward: np.ndarray) -> None:
        """Store what the last recorded step earned (known only after the world has moved)."""
        self.reward[(self.end - 1) % self.capacity] = reward

    def drive(self, car: int, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Car ``car``'s remembered steps from ``start`` on at which it was running, and the rows
        they are stored in."""
        steps = np.arange(max(start, self.first), self.end)
        rows = steps % self.capacity
        keep = self.status[rows, car] == Status.RUNNING
        return steps[keep], rows[keep]

    def trail(self, car: int, start: int, *, replace: bool) -> TrailPoints:
        """Car ``car``'s remembered steps from ``start`` on (only those where it was running)."""
        steps, rows = self.drive(car, start)
        return TrailPoints(
            replace=replace,
            steps=steps.tolist(),
            x=np.round(self.x[rows, car], 3).tolist(),
            y=np.round(self.y[rows, car], 3).tolist(),
            action=np.round(self.action[rows, car], 3).tolist(),
            reward=np.round(self.reward[rows, car], 4).tolist(),
            value=None if self.value is None else np.round(self.value[rows, car], 4).tolist(),
        )


class TrackLibrary:
    """The tracks the server can load: every ``*.json`` file in one folder, by file name, and
    after them those of ``circuits``, a second folder with the real circuits (api v1.51,
    limitation LV.9, ADR-148; None: only the first folder).

    Names are looked up in the listing of the folders, never turned into paths, so a request can
    only ever reach a file that is in one of them. A name in both means the first folder's file.
    """

    def __init__(self, directory: Path, circuits: Path | None = None) -> None:
        self.directory = Path(directory)
        self.circuits = None if circuits is None else Path(circuits)
        self._cache: dict[str, Track] = {}

    def _files(self) -> dict[str, Path]:
        """Every available track's file by name: the first folder's, then the circuits', each
        sorted by name."""
        files = {p.stem: p for p in sorted(self.directory.glob("*.json"))}
        if self.circuits is not None:
            for p in sorted(self.circuits.glob("*.json")):
                files.setdefault(p.stem, p)
        return files

    def names(self) -> list[str]:
        """Names of all available tracks: the first folder's sorted, then the circuits' sorted."""
        return list(self._files())

    def get(self, name: str) -> Track:
        """Load a track by name (cached). Raises ``KeyError`` for a name that is not available."""
        files = self._files()
        if name not in files:
            raise KeyError(name)
        if name not in self._cache:
            self._cache[name] = Track.from_json(files[name])
        return self._cache[name]

    def info(self) -> list[TrackInfo]:
        """Name, split, group and title of every track."""
        # Only the "split" field is needed, so read it from the file instead of building the
        # whole track (a long track takes a moment to build).
        infos = []
        for n, path in self._files().items():
            data = json.loads(path.read_text(encoding="utf-8"))
            circuit = self.circuits is not None and path.parent == self.circuits
            infos.append(
                TrackInfo(
                    name=n,
                    split=data["split"],
                    group="circuits" if circuit else "usual",
                    title=circuit_title(n) if circuit else n,
                )
            )
        return infos

    def geometry(self, name: str) -> TrackGeometry:
        """Everything the browser needs to draw a track (see :class:`TrackGeometry`)."""
        return track_geometry(self.get(name))


def circuit_title(name: str) -> str:
    """A circuit's name as people write it: ``circuit_las_vegas`` gives ``Las Vegas``."""
    return name.removeprefix("circuit_").replace("_", " ").title()


def track_geometry(track: Track) -> TrackGeometry:
    """Everything the browser needs to draw ``track`` (see :class:`TrackGeometry`; also the
    Datasets tab's map road, limitation L5.1b)."""
    return TrackGeometry(
        name=track.name,
        split=track.split,  # type: ignore[arg-type]
        width=track.width,
        length=round(track.length, 3),
        start_s0=track.start_s0,
        centerline=np.round(track.points, 2).tolist(),
        left=np.round(track.left, 2).tolist(),
        right=np.round(track.right, 2).tolist(),
    )


class LiveSession:
    """One browser connection's simulation: a loaded scenario, a clock and a selected car."""

    def __init__(
        self,
        tracks: TrackLibrary,
        runs: RunLibrary | None = None,
        datasets_dir: Path | None = None,
    ) -> None:
        self.tracks = tracks
        self.runs = runs  # where the "checkpoint" driver finds its networks (None: not offered)
        self.datasets_dir = datasets_dir  # where a keyboard recording is saved (None: no saving)
        self._recorder: DemoRecorder | None = None
        self.playing = False
        self.speed = 1.0
        self.selected = 0
        self._world: World | None = None
        self._policy: Policy | None = None
        self._keys: KeyboardPolicy | None = None
        self._neuron: NeuronPolicy | None = None
        self._neuron_settings: list[dict[str, Any]] = []  # those that drove, with ``from_step``
        # The neuron driver's settings live for the whole session: Reset, a new track, more cars,
        # a random start or a detour through another driver all keep the same weights.
        self._saved_neuron: NeuronPolicy | None = None
        self._scenario: LoadScenario | None = None
        self._race: Race | None = None
        self._end_step = np.zeros(0, dtype=np.int64)  # the step each car stopped at (-1: running)
        self._segments = np.zeros((0, 2, 2))
        self._action = np.zeros((0, 2))
        self._obs = np.zeros((0, 7))
        self._obs_step = -1
        self._due = 0.0
        self._last_tick: float | None = None
        self._memory = DriveMemory(1, 0)
        self._trail_sent = 0  # the next step whose trail point the browser has not been sent
        self._trail_full = True  # send the whole trail with the next frame (new car or new drive)
        self._feedback = DEFAULT_FEEDBACK  # the step reward and discount of the loaded drive
        self._critic: Network | None = None  # the replayed checkpoint's critic, if it has one
        # a replay with noise (ADR-134): the network, sigma, the run's seed and the unit
        self._noisy: tuple[Network, list[float], int, int, bool] | None = None
        self._returns: tuple[int, int, ReturnTrace] | None = None  # (car, end step, its returns)
        self._sensors: NoisySensors | None = None  # the sensor noise of changed conditions (L12.8)

    # ── incoming messages ───────────────────────────────────────────────────────────────────

    def handle_text(self, text: str) -> list[WireModel]:
        """Parse one message from the browser and run it; return the messages to send back."""
        try:
            command = COMMAND_ADAPTER.validate_json(text)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(part) for part in first["loc"])
            return [ErrorMessage(message=f"invalid message ({where}): {first['msg']}")]
        return self.handle(command)

    def handle(self, command: Any) -> list[WireModel]:
        """Run one validated command and return the messages to send back."""
        if isinstance(command, LoadScenario):
            return self._load(command)
        if isinstance(command, KeyState):
            if self._keys is not None:  # ignored unless the keyboard is driving
                self._keys.set_input(command.steer, command.throttle)
            return []
        if self._world is None:
            return [ErrorMessage(message="no scenario loaded: send load_scenario first")]
        if isinstance(command, Play):
            if self._world.done:
                return [ErrorMessage(message="the episode has ended: send reset to start again")]
            self.playing = True
            self._restart_clock()
            return [self._frame()]
        if isinstance(command, Pause):
            self.playing = False
            return [self._frame()]
        if isinstance(command, SetSpeed):
            self.speed = command.speed
            return [self._frame()]
        if isinstance(command, SelectCar):
            if command.index >= self._world.n:
                return [ErrorMessage(message=f"no car {command.index}: there are {self._world.n}")]
            self.selected = command.index
            self._trail_full = True  # the new car's whole trail goes with the next frame
            return [*self._network_messages(), self._frame()]
        if isinstance(command, SetParam):
            if self._neuron is None:
                return [ErrorMessage(message="set_param needs the neuron driver (policy 'neuron')")]
            try:
                self._neuron.set_param(command.name, command.value)
            except ValueError as exc:
                return [ErrorMessage(message=str(exc))]
            return [self._frame()]
        if isinstance(command, WhatIf):
            return self._what_if(command)
        if isinstance(command, InspectStep):
            return self._inspect(command)
        if isinstance(command, RecordStart):
            return self._record_start()
        if isinstance(command, RecordStop):
            return self._record_stop(command)
        if isinstance(command, SaveDrive):
            return self._save_drive(command)
        if isinstance(command, Reset):
            self._reset_world()
            self._restart_clock()
            return [self._frame(), *self._recording_messages()]
        if isinstance(command, Step):
            if self._world.done:
                return [ErrorMessage(message="the episode has ended: send reset to start again")]
            self._advance(1)
            return self._frame_and_end()
        return [ErrorMessage(message=f"unsupported command {type(command).__name__}")]

    # ── the clock ───────────────────────────────────────────────────────────────────────────

    def tick(self, now: float) -> list[WireModel]:
        """Advance the simulation to real time ``now`` (seconds); return any messages to send.

        Does nothing unless playing. A frame is produced only once ``max(1, speed)`` steps are due,
        which keeps the frame rate at or below 30 per second whatever the speed.
        """
        if not self.playing or self._world is None:
            return []
        if self._last_tick is None:
            self._last_tick = now
            return []
        elapsed = min(max(now - self._last_tick, 0.0), MAX_CATCH_UP)
        self._last_tick = now
        self._due += elapsed * (1.0 / self._world.dt) * self.speed
        if self._due < max(1.0, self.speed):  # one frame per max(1, speed) steps: at most 30 fps
            return []
        steps = int(self._due)
        self._due -= steps
        self._advance(steps)
        return self._frame_and_end()

    def next_frame_at(self) -> float | None:
        """When ``tick`` will next send a frame, in the clock of its ``now`` (limitation L12.13).

        None when nothing is coming (paused, ended, nothing loaded); minus infinity ("now") when
        the clock has not started, since the first tick only starts it. Otherwise the steps still
        missing before a frame, ``max(1, speed) - due``, take ``(max(1, speed) - due) / (30 speed)``
        real seconds after the last tick. Example at speed 1: last tick at 10.000 s with 0.03
        steps kept, the frame is due at 10.000 + 0.97 / 30 = 10.0323 s. A ticker that wakes at
        these times (a little after them) gives frames evenly 1/30 s apart, whatever its clock's
        step, because the deadline is computed from what each frame kept (ADR-145). The wait is
        never longer than ``LONGEST_WAIT``: a tick counts at most ``MAX_CATCH_UP`` of real time,
        and at speed 0.1 one frame is 1/3 s away; a tick in between only adds to the tally.
        """
        if not self.playing or self._world is None:
            return None
        if self._last_tick is None:
            return float("-inf")
        missing = max(1.0, self.speed) - self._due
        wait = max(missing, 0.0) * self._world.dt / self.speed
        return self._last_tick + min(wait, LONGEST_WAIT)

    # ── internals ───────────────────────────────────────────────────────────────────────────

    def _restart_clock(self) -> None:
        self._due = 0.0
        self._last_tick = None

    def _load(self, command: LoadScenario) -> list[WireModel]:
        if self._recorder is not None:
            return [
                ErrorMessage(
                    message="a recording is open: save or discard it before loading another one"
                )
            ]
        # Checked first (L12.8): refused conditions keep the old scenario.
        conditions = changed(command.conditions)
        refused = conditions_refusal(command.policy, conditions)
        if refused is not None:
            return [ErrorMessage(message=refused)]
        command = command.model_copy(update={"conditions": conditions})
        race: tuple[Race, Population, Track] | None = None
        if command.policy == "population":
            # Checked before anything changes: a refused generation keeps the old scenario.
            try:
                race = self._population(command)
            except ValueError as error:
                return [ErrorMessage(message=str(error))]
            # The road of the raced start and one car per network (plus the ghost).
            command = command.model_copy(
                update={"track": race[2].name, "n_cars": race[1].size, "seed": None}
            )
        elif command.population is not None:
            return [ErrorMessage(message="population works only with the population driver")]
        if race is not None:
            track = race[2]  # the run's own road, which the track list may not offer (L5.1d)
        else:
            try:
                track = self.tracks.get(command.track)
            except KeyError:
                return [ErrorMessage(message=f"unknown track {command.track!r}")]
        replayed: AnyNetwork | None = None
        noisy: tuple[Network, list[float], int, int, bool] | None = None
        feedback, critic = DEFAULT_FEEDBACK, None
        laps = WorldConfig.for_track(track).target_laps
        if command.start_shift is not None and command.policy not in (
            "checkpoint",
            *EXPERTS,
        ):
            return [
                ErrorMessage(message="start_shift works only with the checkpoint or expert drivers")
            ]
        exam_cars = command.policy == "checkpoint" or command.start_shift is not None
        if command.policy == "checkpoint":
            # Checked before anything changes: a refused checkpoint keeps the old scenario.
            try:
                replayed = self._checkpoint_network(command)
                noisy = self._checkpoint_noise(command, replayed)
                feedback, critic = self._checkpoint_feedback(command)
            except ValueError as error:
                return [ErrorMessage(message=str(error))]
        if exam_cars:
            n_starts = len(EXAM_V1.start_fractions) * len(EXAM_V1.lateral_offsets)
            command = command.model_copy(update={"n_cars": n_starts, "seed": None})
            laps = EXAM_V1.target_laps
        self._scenario = command
        self._feedback, self._critic = feedback, critic
        self._noisy = noisy
        self._race = None if race is None else race[0]
        if self._race is not None:
            laps = self._race.target_laps  # the GA's own lap count, as it scored the drives
        # Per-track time limit (ADR-022); a replay uses the exam's lap count.
        self._world = World(track, WorldConfig.for_track(track, laps), car_params(conditions))
        self._segments = edge_grid(track)
        keyboard = command.policy == "keyboard"
        self._keys = KeyboardPolicy(steering=command.steering) if keyboard else None
        if command.policy == "neuron":
            if self._saved_neuron is None:
                self._saved_neuron = NeuronPolicy()  # the first neuron of the session: all zeros
            self._neuron = self._saved_neuron
        else:
            self._neuron = None
        if command.policy == "random_networks":
            # One Xavier-initialised network per car, drawn from the seed's "init" stream (seed 0
            # when none is given). Built once per load, so Reset replays the same brains.
            rng = child_rng(make_rng(command.seed or 0), "init")
            self._policy = PopulationPolicy(init_population(NetworkSpec(), command.n_cars, rng))
        elif race is not None:
            # One network per car, row i for car i (and the ghost last): as the GA drove them.
            self._policy = PopulationPolicy(race[1])
        elif isinstance(replayed, DagNetwork):
            # A NEAT checkpoint (task 9B.4a): one DAG network for every car, as the exam drove
            # it. The scenario says network_kind "dag"; a dag_network message, DAG traces and DAG
            # explanations take the place of the layered ones (api v1.31, task 9B.5).
            self._policy = DagPolicy(replayed)
        elif noisy is not None:
            # The policy with its noise (ADR-134); _reset_world gives it a fresh generator.
            self._policy = noisy_driver_for(*noisy[:4], track.name, noisy[4])
        elif replayed is not None:
            # One network for every car, as one batch: exactly how the exam drove it.
            self._policy = MLPPolicy(replayed)
        elif command.policy in EXPERTS:
            # Bound to this world, which Reset reuses, so one expert lasts the whole scenario.
            self._policy = make_expert(self._world, EXPERTS[command.policy])
        else:
            self._policy = self._keys or self._neuron or ConstantPolicy(0.0, CONSTANT_THROTTLE)
        self.playing = False
        self.selected = 0
        self._reset_world()
        self._restart_clock()
        world = self._world
        scenario = ScenarioMessage(
            track=track.name,
            policy=command.policy,
            n_cars=command.n_cars,
            seed=command.seed,
            steering=command.steering if keyboard else "plain",
            checkpoint=command.checkpoint if replayed is not None else None,
            start_shift=command.start_shift,
            population=None if self._race is None else self._race.info,
            network_kind=self._network_kind(),
            dt=world.dt,
            time_limit=world.config.time_limit,
            target_laps=world.config.target_laps,
            v_max=world.params.v_max,
            wheelbase=world.params.wheelbase,
            car_half_width=world.params.half_width,
            ray_angles=[round(float(a), 6) for a in RAY_ANGLES],
            ray_range=RAY_RANGE,
            trail_seconds=round(self._memory.capacity * world.dt, 4),
            geometry=(
                track_geometry(track)
                if race is not None and track.name not in self.tracks.names()
                else None
            ),
            conditions=conditions,
            feedback=FeedbackInfo(
                progress_scale=feedback.reward.progress_scale,
                crash_penalty=feedback.reward.crash_penalty,
                gamma=feedback.gamma,
                from_run=feedback.from_run,
                critic_unit=(
                    None
                    if critic is None or command.checkpoint is None
                    else critic_unit(command.checkpoint.unit)
                ),
            ),
        )
        return [scenario, *self._network_messages(), self._frame()]

    def _reset_world(self) -> None:
        assert self._world is not None and self._scenario is not None
        scenario = self._scenario
        if self._race is not None:
            # Every network from the same evaluation start, as the GA placed it (at rest).
            n = scenario.n_cars
            race = self._race
            if race.heading == 0.0:
                self._world.reset(s0=np.full(n, race.s0), lateral=np.full(n, race.lateral))
            else:  # a fresh start's turn too (limitation L7.1)
                self._world.reset(
                    s0=np.full(n, race.s0),
                    lateral=np.full(n, race.lateral),
                    heading_offset=np.full(n, race.heading),
                )
        elif scenario.policy == "checkpoint" or scenario.start_shift is not None:
            # The exam's starts in the exam's order (car k = exam start k), shifted if asked.
            shift = scenario.start_shift
            s0, lateral, heading = shifted_starts(
                self._world.track.length,
                0.0 if shift is None else shift.lateral_m,
                0.0 if shift is None else shift.heading_rad,
                EXAM_V1,
            )
            self._world.reset(s0=s0, lateral=lateral, heading_offset=heading)
            if self._noisy is not None:  # the same nudges again, from the first step (ADR-134)
                network, std, seed, unit, squash = self._noisy
                self._policy = noisy_driver_for(
                    network, std, seed, unit, self._world.track.name, squash
                )
        elif scenario.seed is None:
            self._world.reset(n=scenario.n_cars)
        else:
            self._world.reset(
                n=scenario.n_cars,
                rng=make_rng(scenario.seed),
                random_s0=True,
                lateral_jitter=RANDOM_START_LATERAL,
                heading_jitter=RANDOM_START_HEADING,
            )
        self._action = np.zeros((scenario.n_cars, 2))
        self._end_step = np.full(scenario.n_cars, -1, dtype=np.int64)
        self._obs_step = -1
        # Sensor noise (L12.8): a fresh generator for every drive, so Reset meets the same errors.
        noisy = scenario.conditions is not None and scenario.conditions.noise_m > 0.0
        self._sensors = None
        if noisy:
            c = scenario.conditions
            assert c is not None and self._policy is not None
            rng = noise_rng(c.noise_seed, c.noise_m, c.noise_repeat)
            self._sensors = NoisySensors(self._policy, c.noise_m, rng)
        if self._keys is not None:
            self._keys.reset()  # a new drive starts with the wheel straight (smooth steering)
        if self._recorder is not None:  # a reset ends the drive in progress and opens the next
            self._recorder.end_episode("stopped")
            self._recorder.begin_episode(self._world.start)
        # A new drive: forget the old one. Keep all of this one if it fits (ADR-114).
        values = self._critic is not None
        capacity = remembered_steps(self._world.limit_steps, scenario.n_cars, values=values)
        self._memory = DriveMemory(capacity, scenario.n_cars, values=values)
        self._neuron_settings = []
        self._returns = None
        self._trail_sent = 0
        self._trail_full = True

    def _population(self, command: LoadScenario) -> tuple[Race, Population, Track]:
        """The generation ``command.population`` names, as a race, its networks (the ghost last)
        and the road to race on: ``population.track`` from the track list if given (L7.7), else
        start k's own road (k mod K for a run on K roads); ``ValueError`` (in plain words) if it
        cannot race."""
        ref = command.population
        if ref is None:
            raise ValueError("the population driver needs population {run, unit, start}")
        if self.runs is None:
            raise ValueError("this server has no run folders to race")
        gen = self.runs.ga_generation(ref.run, ref.unit)
        settings, line = gen.settings, gen.line
        n = len(gen.genomes)
        if n > MAX_POPULATION:
            raise ValueError(
                f"generation {ref.unit} has {n} networks; the live view races at most "
                f"{MAX_POPULATION}"
            )
        n_starts = settings.starts_per_network
        if ref.start >= n_starts:
            raise ValueError(
                f"start {ref.start} does not exist: the run has starts 0 to {n_starts - 1}"
            )
        trained_road = gen.start_track(ref.start)
        if ref.track is None:
            track = self.runs.road(trained_road)  # ValueError if it cannot be read
        else:  # another road (L7.7): any the track list offers, for watching only
            try:
                track = self.tracks.get(ref.track)
            except KeyError:
                raise ValueError(f"unknown track {ref.track!r}") from None
        # The same share of the road, offset and turn on any road: saved if fresh (L7.1).
        s0, lateral, heading = gen.start_pose(ref.start, track.length)
        genomes = gen.genomes
        ghost_fitness = None
        if ref.ghost_unit is not None:
            if ref.ghost_unit >= ref.unit:
                raise ValueError(
                    f"the ghost must come from an earlier generation than {ref.unit}, "
                    f"got {ref.ghost_unit}"
                )
            ghost = self.runs.ga_generation(ref.run, ref.ghost_unit)
            champion = int(ghost.line["champion"])
            genomes = np.vstack([genomes, ghost.genomes[champion]])
            ghost_fitness = float(ghost.line["fitness"][champion])
        fitness = np.asarray(line["fitness"], dtype=np.float64)
        _, places = ranking(fitness)  # the GA's own ranking: ties keep the lower row first
        info = PopulationInfo(
            run=gen.run,
            unit=gen.unit,
            last_unit=gen.last_unit,
            start=ref.start,
            n_starts=n_starts,
            start_s0_m=round(s0, 3),
            start_lateral_m=round(lateral, 3),
            size=n,
            fitness=[float(f"{v:.6g}") for v in fitness],
            ranks=places.astype(int).tolist(),
            finished=[int(v) for v in line["finished"]],
            crashed=[int(v) for v in line["crashed"]],
            elite=[int(v) for v in line["elite"]],
            champion=int(line["champion"]),
            ghost_unit=ref.ghost_unit,
            ghost_car=None if ref.ghost_unit is None else n,
            ghost_fitness=None if ghost_fitness is None else float(f"{ghost_fitness:.6g}"),
            start_roads=gen.start_roads(),
            trained_road=Path(trained_road).name,
        )
        race = Race(
            s0=s0,
            lateral=lateral,
            target_laps=settings.target_laps,
            info=info,
            formula=settings.fitness_formula,
            heading=heading,
        )
        return race, Population.from_genomes(settings.spec, genomes), track

    def _network_kind(self) -> Literal["layered", "dag"] | None:
        """What kind of network drives now (``ScenarioMessage.network_kind``, api v1.30)."""
        if isinstance(self._policy, DagPolicy):
            return "dag"
        if isinstance(self._policy, MLPPolicy | PopulationPolicy):
            return "layered"
        return None

    def _checkpoint_network(self, command: LoadScenario) -> AnyNetwork:
        """The network ``command.checkpoint`` names; ``ValueError`` (in plain words) if there is
        none or it cannot drive."""
        ref = command.checkpoint
        if ref is None:
            raise ValueError("the checkpoint driver needs checkpoint {run, unit}")
        if self.runs is None:
            raise ValueError("this server has no run folders to replay")
        try:
            store = self.runs.store(ref.run)
        except KeyError:
            raise ValueError(f"unknown run {ref.run!r}") from None
        if ref.unit not in store.checkpoint_units():
            raise ValueError(
                f"run {ref.run!r} has no checkpoint {ref.unit}; saved: {store.checkpoint_units()}"
            )
        network = store.load_checkpoint(ref.unit)  # layered, or a DAG for a NEAT run (ADR-080)
        if isinstance(network, DagNetwork):
            n_in, n_out = network.n_inputs, network.n_outputs
        else:
            n_in, n_out = network.spec.n_inputs, network.spec.n_outputs
        if (n_in, n_out) != (7, 2):
            raise ValueError(
                f"checkpoint {ref.unit} of {ref.run!r} is a {n_in} -> {n_out} "
                "network, not a driver (7 inputs -> 2 outputs)"
            )
        return network

    def _checkpoint_noise(
        self, command: LoadScenario, network: AnyNetwork
    ) -> tuple[Network, list[float], int, int, bool] | None:
        """For ``checkpoint.noisy``: the network, its sigma, the run's seed, the unit of the
        noisy replay (ADR-134) and whether the run's noise was squashed (ADR-135); None for a
        plain replay. ``ValueError`` (in plain words) when the
        run is not an RL run. Called after ``_checkpoint_network`` accepted the checkpoint."""
        ref = command.checkpoint
        assert ref is not None and self.runs is not None
        if not ref.noisy:
            return None
        store = self.runs.store(ref.run)
        method = store.read_meta().get("method")
        if method not in NOISY_METHODS or not isinstance(network, Network):
            raise ValueError(
                f"only a reinforcement-learning run ({', '.join(NOISY_METHODS)}) has a policy "
                f"with noise to replay; {ref.run!r} is a {method} run"
            )
        std = checkpoint_std(store.read_metrics(), ref.unit)
        config = store.read_config()
        return network, std, int(config["seed"]), ref.unit, run_squashes(config)

    def _checkpoint_feedback(
        self, command: LoadScenario
    ) -> tuple[FeedbackSettings, Network | None]:
        """The reward and discount to score ``command.checkpoint``'s drive with, and the critic
        that judged it (None without one). Called after ``_checkpoint_network`` accepted it."""
        assert command.checkpoint is not None and self.runs is not None
        store = self.runs.store(command.checkpoint.run)
        unit = command.checkpoint.unit
        feedback = run_feedback(store.read_config(), store.read_metrics(), unit)
        return feedback, checkpoint_critic(store, unit)

    def _observe(self) -> np.ndarray:
        """The (N, 7) observation of every car now (computed once per step)."""
        world = self._world
        assert world is not None
        if self._obs_step != world.step_count:
            self._obs = observe(world, self._segments)
            if self._sensors is not None:  # what the driver is shown: one draw per step (L12.8)
                self._obs = self._sensors.see(self._obs)
            self._obs_step = world.step_count
        return self._obs

    def _advance(self, steps: int) -> None:
        """Run up to ``steps`` physics steps: observe, let the policy act, step the world."""
        world, policy = self._world, self._policy
        assert world is not None and policy is not None
        for _ in range(steps):
            if world.done:
                break
            obs = self._observe()
            self._note_neuron(world.step_count)
            action = np.clip(np.asarray(policy.act(obs), dtype=np.float64), -1.0, 1.0)
            value = None if self._critic is None else critic_values(self._critic, obs)
            self._memory.record(world, obs, action, value)  # step t: the state, then the decision
            recorder = self._recorder
            if recorder is not None and recorder.is_open and world.running[0]:
                cars = world.cars
                recorder.add(obs[0], action[0], cars.x[0], cars.y[0], cars.psi[0], cars.v[0])
            feedback = step_with_feedback(world, action[:, 0], action[:, 1], self._feedback.reward)
            self._memory.record_reward(feedback.reward)
            self._action = action
            stopped = (world.status != Status.RUNNING) & (self._end_step < 0)
            self._end_step[stopped] = world.step_count  # t = this step x dt (the GA's finish time)
            if recorder is not None and recorder.is_open and world.done:
                recorder.end_episode(Status(int(world.status[0])).name.lower())

    def _frame(self) -> FrameMessage:
        world = self._world
        assert world is not None
        cars = world.cars
        obs = self._observe()
        i = self.selected
        return FrameMessage(
            step=world.step_count,
            time=round(world.time, 4),
            playing=self.playing,
            speed=self.speed,
            cars=CarColumns(
                x=np.round(cars.x, 3).tolist(),
                y=np.round(cars.y, 3).tolist(),
                psi=np.round(cars.psi, 4).tolist(),
                v=np.round(cars.v, 3).tolist(),
                alive=cars.alive.tolist(),
                progress=np.round(world.progress, 3).tolist(),
                status=world.status.astype(int).tolist(),
                action=np.round(self._action, 3).tolist(),
            ),
            selected=SelectedCar(
                index=i,
                rays=np.round(obs[i, :5] * RAY_RANGE, 3).tolist(),
                observation=np.round(obs[i], 4).tolist(),
                neuron=self._neuron_readout(obs[i]),
                trace=self._network_trace(obs, i),
                explain=self._explain(obs, i),
                trail=self._trail_update(),
                returns=None if self.playing else self._return_trace(i),
                dag_trace=self._dag_trace(obs, i),
                dag_explain=self._dag_explain(obs, i),
            ),
        )

    def _trail_update(self) -> TrailPoints:
        """The selected car's trail points the browser does not have yet (all of them after a
        load, a reset or a car change; otherwise the steps taken since the last frame)."""
        replace = self._trail_full
        start = self._memory.first if replace else self._trail_sent
        points = self._memory.trail(self.selected, start, replace=replace)
        self._trail_sent = self._memory.end
        self._trail_full = False
        return points

    def _return_trace(self, car: int) -> ReturnTrace:
        """Car ``car``'s returns and advantages over the remembered steps, worked out once per
        step and car (a paused session may send many frames of the same moment)."""
        memory, world = self._memory, self._world
        assert world is not None
        if self._returns is not None and self._returns[:2] == (car, memory.end):
            return self._returns[2]
        steps, rows = memory.drive(car)
        values = next_value = None
        if self._critic is not None and memory.value is not None:
            values = memory.value[rows, car]
            next_value = float(critic_values(self._critic, self._observe()[car : car + 1])[0])
        view = return_view(
            memory.reward[rows, car],
            int(world.status[car]),
            self._feedback.gamma,
            values,
            next_value,
        )
        start = view.provisional_from
        trace = ReturnTrace(
            steps=steps.tolist(),
            returns=np.round(view.returns, 4).tolist(),
            advantage=None if view.advantages is None else np.round(view.advantages, 4).tolist(),
            tail=view.tail,
            provisional_from=None if start is None or start >= len(steps) else int(steps[start]),
        )
        self._returns = (car, memory.end, trace)
        return trace

    def _inspect(self, command: InspectStep) -> list[WireModel]:
        """The selected car at a remembered step, recomputed from the stored observation."""
        if self.playing:
            return [ErrorMessage(message="inspect_step works while paused: send pause first")]
        memory, t = self._memory, command.step
        if not memory.has(t):
            span = "nothing yet" if memory.end == 0 else f"steps {memory.first} to {memory.end - 1}"
            return [ErrorMessage(message=f"step {t} is not remembered ({span})")]
        row, car = t % memory.capacity, self.selected
        observations = memory.observation[row]  # every car's observation at step t, full precision
        obs = observations[car]
        return [
            MomentMessage(
                car=car,
                step=t,
                time=round(float(memory.time[row]), 4),
                x=round(float(memory.x[row, car]), 3),
                y=round(float(memory.y[row, car]), 3),
                psi=round(float(memory.psi[row, car]), 4),
                v=round(float(memory.v[row, car]), 3),
                progress=round(float(memory.progress[row, car]), 3),
                status=int(memory.status[row, car]),
                rays=np.round(obs[:5] * RAY_RANGE, 3).tolist(),
                observation=np.round(obs, 4).tolist(),
                action=np.round(memory.action[row, car], 3).tolist(),
                # the same functions a live frame uses, on the same numbers: the same trace
                trace=self._network_trace(observations, car),
                explain=self._explain(observations, car),
                dag_trace=self._dag_trace(observations, car),
                dag_explain=self._dag_explain(observations, car),
            )
        ]

    def _network_messages(self) -> list[WireModel]:
        """The selected car's network as a ``network`` message, or a ``dag_network`` message for a
        DAG network (api v1.31); none for drivers without a network."""
        policy = self._policy
        if isinstance(policy, DagPolicy):
            return [_dag_message(self.selected, policy.network_of(self.selected))]
        if not isinstance(policy, MLPPolicy | PopulationPolicy):
            return []
        net = policy.network_of(self.selected)
        spec = net.spec
        return [
            NetworkMessage(
                car=self.selected,
                layer_sizes=list(spec.layer_sizes),
                activations=[spec.activation_name(i) for i in range(spec.n_layers)],  # type: ignore[misc]
                weights=[np.round(w, 4).tolist() for w in net.weights],
                biases=[np.round(b, 4).tolist() for b in net.biases],
            )
        ]

    def _network_trace(self, observations: np.ndarray, car: int) -> NetworkTrace | None:
        """Every value of the selected car's forward pass on its current observation."""
        policy = self._policy
        if not isinstance(policy, MLPPolicy | PopulationPolicy):
            return None
        return _wire_trace(policy.trace_of(observations, car))

    def _explain(self, observations: np.ndarray, car: int) -> Explanation | None:
        """Contributions and sensitivity of the selected car's two outputs, right now."""
        policy = self._policy
        if not isinstance(policy, MLPPolicy | PopulationPolicy):
            return None
        network = policy.network_of(car)
        return _explanation(network, policy.trace_of(observations, car), observations[car])

    def _dag_trace(self, observations: np.ndarray, car: int) -> DagNetworkTrace | None:
        """Every node's value of the selected car's DAG network (None unless a DAG drives)."""
        policy = self._policy
        if not isinstance(policy, DagPolicy):
            return None
        return _wire_dag_trace(policy.trace_of(observations, car))

    def _dag_explain(self, observations: np.ndarray, car: int) -> DagExplanation | None:
        """Receipts, sensitivity and every wire's contribution of the selected car's DAG network
        (``explain/dag.py``; None unless a DAG drives)."""
        policy = self._policy
        if not isinstance(policy, DagPolicy):
            return None
        network = policy.network_of(car)
        return _dag_explanation(network, policy.trace_of(observations, car), observations[car])

    def _what_if(self, command: WhatIf) -> list[WireModel]:
        """The selected car's network on a changed observation; the simulation is untouched."""
        policy, world = self._policy, self._world
        assert world is not None
        if not isinstance(policy, MLPPolicy | PopulationPolicy | DagPolicy):
            return [
                ErrorMessage(
                    message="what_if needs a network driver (policy 'random_networks' or "
                    "'checkpoint')"
                )
            ]
        if self.playing:
            return [ErrorMessage(message="what_if works while paused: send pause first")]
        car = self.selected
        real = self._observe()[car]
        tried = real.copy()
        for k, value in command.overrides.items():
            if not 0 <= k < len(real):
                return [
                    ErrorMessage(message=f"what_if input {k} does not exist (0 to {len(real) - 1})")
                ]
            if not np.isfinite(value):
                return [ErrorMessage(message="what_if values must be finite numbers")]
            tried[k] = value  # the other inputs keep their exact values
        if isinstance(policy, DagPolicy):  # a NEAT car (limitation L9.6, ADR-132)
            dag = policy.network_of(car)
            one = dag_forward(dag, tried)  # the same function for both: equal inputs, equal bits
            base_out, out = dag_forward(dag, real).output, one.output
            slopes = dag_sensitivity(dag, real)
            extra: dict[str, object] = {
                "dag_trace": _wire_dag_trace(one),
                "dag_explain": _dag_explanation(dag, one, tried),
            }
        else:
            network = policy.network_of(car)
            base = forward(network, real)  # same function as the what-if: equal inputs, equal bits
            slopes = sensitivity(network, real)
            trace = forward(network, tried)  # the car's own network on the tried observation
            base_out, out = base.output, trace.output
            extra = {"trace": _wire_trace(trace), "explain": _explanation(network, trace, tried)}
        predicted = base_out + slopes @ (tried - real)  # the straight-line guess
        return [
            ExplanationMessage(
                car=car,
                step=world.step_count,
                observation=np.round(tried, 4).tolist(),
                outputs=np.round(out, 4).tolist(),
                base_outputs=np.round(base_out, 4).tolist(),
                predicted_outputs=np.round(predicted, 4).tolist(),
                ghost=self._ghost(car, base_out, out),
                **extra,  # type: ignore[arg-type]
            )
        ]

    def _ghost(self, car: int, real_action: np.ndarray, what_if_action: np.ndarray) -> GhostPaths:
        """Roll the selected car forward twice with the car physics, once per held action.

        Two copies of the car start at its pose now; copy 0 holds the real action and copy 1 the
        what-if action (each clipped to [-1, 1], as the world does) for GHOST_SECONDS. Only the car
        moves: no track, crash or progress rules apply, so a path can cross the road edge.
        """
        world = self._world
        assert world is not None
        cars = world.cars
        actions = np.clip(np.stack([real_action, what_if_action]), -1.0, 1.0)
        state = CarState.from_pose(cars.x[car], cars.y[car], cars.psi[car], [cars.v[car]] * 2)
        points = [np.column_stack([state.x, state.y])]
        for _ in range(round(GHOST_SECONDS / world.dt)):
            state = step_cars(state, actions[:, 0], actions[:, 1], world.params, world.dt)
            points.append(np.column_stack([state.x, state.y]))
        path = np.round(np.stack(points), 3)  # (steps + 1, 2 copies, 2)
        return GhostPaths(
            seconds=GHOST_SECONDS,
            real_action=np.round(actions[0], 4).tolist(),
            what_if_action=np.round(actions[1], 4).tolist(),
            real=path[:, 0].tolist(),
            what_if=path[:, 1].tolist(),
            real_end=[*path[-1, 0].tolist(), round(float(state.psi[0]), 4)],
            what_if_end=[*path[-1, 1].tolist(), round(float(state.psi[1]), 4)],
        )

    def _neuron_readout(self, observation: np.ndarray) -> NeuronReadout | None:
        """The neuron driver's numbers for one car (None for the other drivers)."""
        if self._neuron is None:
            return None
        r = self._neuron.readout(observation)
        return NeuronReadout(
            inputs=[round(v, 4) for v in r.inputs],
            input_rays=list(r.input_rays),
            weights=list(r.weights),
            bias=r.bias,
            contributions=[round(v, 4) for v in r.contributions],
            z=round(r.z, 4),
            output=round(r.output, 4),
            activation=r.activation,  # type: ignore[arg-type]
            throttle=r.throttle,
        )

    def _note_neuron(self, step: int) -> None:
        """Remember the settings the neuron decides step ``step`` with, if they are new."""
        if self._neuron is None:
            return
        neuron = self._neuron.neuron
        now = {
            "weights": [float(w) for w in neuron.weights],
            "bias": float(neuron.bias),
            "activation": neuron.activation,
            "throttle": float(self._neuron.throttle),
        }
        if self._neuron_settings:
            last = self._neuron_settings[-1]
            if all(last[key] == value for key, value in now.items()):
                return
        self._neuron_settings.append({"from_step": step, **now})

    def _save_drive(self, command: SaveDrive) -> list[WireModel]:
        """Write the remembered drive as a dataset with teacher ``live`` (ADR-115), or say why not.

        1. Refuse: the keyboard, a track that is not for training, no step driven, a beginning
           that the memory has already overwritten, a server without a datasets folder.
        2. Take every car if they share one driver, else only the selected one.
        3. A car's rows are the remembered steps at which it was running.
        """
        world, scenario, memory = self._world, self._scenario, self._memory
        assert world is not None and scenario is not None
        if self.datasets_dir is None:
            return [ErrorMessage(message="this server has no datasets folder to save into")]
        if scenario.policy == "keyboard":
            return [
                ErrorMessage(message="keyboard drives are saved with Record: press it at step 0")
            ]
        if scenario.conditions is not None:
            return [ErrorMessage(message=UNDER_CONDITIONS.format(what="a drive"))]
        if world.track.split != "train":
            return [
                ErrorMessage(
                    message=f"{world.track.name!r} is not a training track; demonstrations may "
                    "only use training tracks"
                )
            ]
        if memory.end == 0:
            return [ErrorMessage(message="nothing driven yet: press Play first, then save")]
        if memory.first > 0:
            return [
                ErrorMessage(
                    message=f"the drive's first {memory.first} steps are no longer in memory; "
                    "Reset and save earlier, or drive fewer cars"
                )
            ]
        own_network = scenario.policy in ("random_networks", "population")
        cars = [self.selected] if own_network else list(range(world.n))
        drives = []
        for car in cars:
            _, rows = memory.drive(car)
            arrays = {
                "observation": memory.observation[rows, car],
                "label": memory.action[rows, car],
            }
            for name in ("x", "y", "psi", "v"):
                arrays[name] = getattr(memory, name)[rows, car]
            drives.append((car, arrays))
        try:
            driver = self._driver()
        except (KeyError, ValueError, OSError) as error:  # its run folder was moved or deleted
            return [ErrorMessage(message=f"cannot read the driver's run folder: {error}")]
        dataset = live_dataset(world, drives, driver, seed=scenario.seed)
        folder = save_dataset(dataset, self.datasets_dir, command.tag, provenance=_git_info())
        return [
            DatasetSavedMessage(
                dataset_id=folder.name, frames=dataset.n_frames, episodes=len(drives)
            )
        ]

    def _driver(self) -> dict[str, Any]:
        """Who drives the cars a saved drive keeps (its ``teacher.params``, JSON-friendly)."""
        scenario, policy = self._scenario, self._policy
        assert scenario is not None
        name = scenario.policy
        if name == "neuron":
            return {"driver": name, "settings": list(self._neuron_settings)}
        if name in EXPERTS:
            return {"driver": name, "expert": asdict(EXPERTS[name])}
        if name == "checkpoint":
            assert self.runs is not None and scenario.checkpoint is not None
            ref = scenario.checkpoint
            out = {
                "driver": name,
                **network_teacher(self.runs.store(ref.run).path, ref.unit).source,
            }
            if self._noisy is not None:  # driven with the policy's noise (ADR-134)
                out["noisy"] = {"std": list(self._noisy[1]), "seed": self._noisy[2]}
            return out
        if name == "random_networks":
            assert isinstance(policy, PopulationPolicy)
            return {
                "driver": name,
                "layer_sizes": list(policy.network_of(self.selected).spec.layer_sizes),
                "seed": scenario.seed or 0,
                "n_cars": scenario.n_cars,
                "car": self.selected,
            }
        if name == "population":
            assert self.runs is not None and self._race is not None
            info = self._race.info
            unit, row = info.unit, self.selected
            if info.ghost_car == row:  # the ghost is an earlier generation's champion
                assert info.ghost_unit is not None
                unit = info.ghost_unit
                row = int(self.runs.ga_generation(info.run, unit).line["champion"])
            cost = training_cost(self.runs.store(info.run), unit)
            return {"driver": name, "run": info.run, "unit": unit, "row": row, "cost": cost}
        return {"driver": name, "steer": 0.0, "throttle": CONSTANT_THROTTLE}

    def _recording_messages(self) -> list[WireModel]:
        """The ``recording`` status while a recording is open, else nothing."""
        rec = self._recorder
        if rec is None:
            return []
        return [RecordingMessage(on=True, episodes=rec.n_episodes, frames=rec.n_frames)]

    def _record_start(self) -> list[WireModel]:
        """Open a recording if the session allows one (ADR-051 D1A, D2A); else say why not."""
        world, scenario = self._world, self._scenario
        assert world is not None and scenario is not None
        if self._recorder is not None:
            return [ErrorMessage(message="already recording")]
        if self.datasets_dir is None:
            return [ErrorMessage(message="this server has no datasets folder to save into")]
        if scenario.policy != "keyboard":
            return [ErrorMessage(message="recording needs the keyboard driver (you drive)")]
        if scenario.conditions is not None:
            return [ErrorMessage(message=UNDER_CONDITIONS.format(what="a recording"))]
        if world.n != 1:
            return [ErrorMessage(message="recording needs exactly one car: set Cars to 1")]
        if world.track.split != "train":
            return [
                ErrorMessage(
                    message=f"{world.track.name!r} is a held-out track; demonstrations may only "
                    "use training tracks"
                )
            ]
        if world.step_count != 0:
            return [ErrorMessage(message="recording starts at step 0: press Reset first")]
        smooth = scenario.steering == "smooth"  # named in the dataset (ADR-125)
        self._recorder = DemoRecorder(
            world.track,
            world.config,
            world.dt,
            world.params,
            seed=scenario.seed,
            teacher_params={"steering": "smooth", "rate": SMOOTH_STEER_RATE} if smooth else None,
        )
        self._recorder.begin_episode(world.start)
        return self._recording_messages()

    def _record_stop(self, command: RecordStop) -> list[WireModel]:
        """End the recording; save it as a dataset or forget it. A drive cut short is kept as
        ``stopped``; saving with no frames is refused and the recording stays open."""
        rec, world = self._recorder, self._world
        if rec is None:
            return [ErrorMessage(message="not recording")]
        assert world is not None and self.datasets_dir is not None
        rec.end_episode("stopped")  # a drive cut short (no-op if it had already ended)
        saved: list[WireModel] = []
        if command.save:
            if rec.n_frames == 0:
                rec.begin_episode(world.start)
                return [ErrorMessage(message="nothing recorded yet: drive first, then save")]
            dataset = rec.to_dataset()
            folder = save_dataset(dataset, self.datasets_dir, command.tag, provenance=_git_info())
            saved = [
                DatasetSavedMessage(
                    dataset_id=folder.name, frames=dataset.n_frames, episodes=rec.n_episodes
                )
            ]
        self._recorder = None
        return [*saved, RecordingMessage(on=False, episodes=0, frames=0)]

    def _frame_and_end(self) -> list[WireModel]:
        """A frame, followed by ``episode_end`` (and a pause) if every car has now stopped."""
        world = self._world
        assert world is not None
        if world.done:
            self.playing = False  # so the frame already says "paused"
        messages: list[WireModel] = [self._frame(), *self._recording_messages()]
        if world.done:
            messages.append(
                EpisodeEndMessage(
                    step=world.step_count,
                    time=round(world.time, 4),
                    status=[Status(int(s)).name.lower() for s in world.status],
                    progress=np.round(world.progress, 3).tolist(),
                    laps=world.laps.astype(int).tolist(),
                    fitness=self._race_fitness(),
                )
            )
        return messages

    def _race_fitness(self) -> list[float] | None:
        """Every car's fitness on the raced start, computed exactly as the GA computed it
        (``start_fitness`` with the run's formula, f = p + c (1 - t / T) by default); None unless a
        GA generation is racing."""
        world, race = self._world, self._race
        if race is None or world is None:
            return None
        target = race.target_laps * world.track.length  # metres along the centreline
        progress = np.clip(world.progress / target, 0.0, 1.0)
        finished = world.status == Status.FINISHED
        finish_time = np.where(finished, self._end_step * world.dt, np.nan)
        f = start_fitness(
            progress,
            finished,
            finish_time,
            world.config.time_limit,
            race.formula,
            world.distance,  # the race's own metres, for true_speed (limitation L7.2)
            target,
        )
        return [round(float(v), 6) for v in f]


def _wire_trace(trace: ForwardTrace) -> NetworkTrace:
    """A single-observation trace, rounded for the wire."""
    return NetworkTrace(
        activations=[np.round(a, 4).tolist() for a in trace.activations],
        weighted_sums=[np.round(z, 4).tolist() for z in trace.weighted_sums],
    )


def _dag_message(car: int, network: DagNetwork) -> DagNetworkMessage:
    """A DAG network for the wire (api v1.31), rounded to 4 decimals."""
    return DagNetworkMessage(
        car=car,
        n_inputs=network.n_inputs,
        n_outputs=network.n_outputs,
        node_ids=list(network.node_ids),
        depths=list(network.depths),
        biases=np.round(network.biases, 4).tolist(),
        activations=list(network.activations),  # type: ignore[arg-type]
        sources=list(network.sources),
        targets=list(network.targets),
        weights=np.round(network.weights, 4).tolist(),
    )


def _wire_dag_trace(trace: DagTrace) -> DagNetworkTrace:
    """A single-observation DAG trace, rounded for the wire."""
    return DagNetworkTrace(
        node_ids=list(trace.node_ids),
        values=np.round(trace.values, 4).tolist(),
        weighted_sums=np.round(trace.weighted_sums, 4).tolist(),
    )


def _dag_explanation(
    network: DagNetwork, trace: DagTrace, observation: np.ndarray
) -> DagExplanation:
    """Both outputs' receipts, the exact sensitivity table and every wire's contribution of a DAG
    network (``explain/dag.py``, task 9B.5)."""
    receipts = []
    for m, node in enumerate(network.output_ids):
        r = dag_receipt(network, trace, node)
        receipts.append(
            DagOutputReceipt(
                output=m,
                node=node,
                sources=list(r.sources),
                inputs=np.round(r.inputs, 4).tolist(),
                contributions=np.round(r.contributions, 4).tolist(),
                bias=round(r.bias, 4),
                z=round(r.z, 4),
                value=round(r.output, 4),
            )
        )
    return DagExplanation(
        receipts=receipts,
        sensitivity=np.round(dag_sensitivity(network, observation), 4).tolist(),
        contributions=np.round(dag_contributions(network, trace), 4).tolist(),
    )


def _explanation(network: Network, trace: ForwardTrace, observation: np.ndarray) -> Explanation:
    """Receipts of both outputs, the output-by-input sensitivity table (explain/, task 2.9) and
    every layer's contributions W_l[j, i] * a_l[i] (step F1, ADR-068)."""
    last = network.spec.n_layers - 1
    receipts = []
    for m in range(network.spec.n_outputs):
        r = neuron_contributions(network, trace, last, m)
        receipts.append(
            OutputReceipt(
                output=m,
                inputs=np.round(r.inputs, 4).tolist(),
                contributions=np.round(r.contributions, 4).tolist(),
                bias=round(r.bias, 4),
                z=round(r.z, 4),
                value=round(r.output, 4),
            )
        )
    return Explanation(
        receipts=receipts,
        sensitivity=np.round(sensitivity(network, observation), 4).tolist(),
        contributions=[
            np.round(layer_contributions(network, trace, layer), 4).tolist()
            for layer in range(network.spec.n_layers)
        ],
    )
