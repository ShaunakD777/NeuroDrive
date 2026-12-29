"""Message shapes sent between the server and the browser (api v1.1, ADR-016).

Every shape is a Pydantic model, and the TypeScript types for the web app are generated from
these (task 0.4), so the two sides cannot drift apart.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

API_VERSION = "v1.52"


class WireModel(BaseModel):
    """Base class for everything the server sends.

    The server always fills in every field, so the generated schema marks fields that have a
    default value as required too. Without this, TypeScript would treat them as maybe-missing.
    """

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


class HealthResponse(WireModel):
    """Answer to ``GET /api/health``: the server is up, and which NeuroDrive it is running."""

    status: Literal["ok"] = "ok"
    version: str


class HelloMessage(WireModel):
    """First message on ``/ws/live``, sent as soon as a client connects.

    ``version`` is the NeuroDrive package version and ``api`` the message-contract version.
    """

    type: Literal["hello"] = "hello"
    version: str
    api: str = API_VERSION


class TrackInfo(WireModel):
    """One entry of ``GET /api/tracks``. Since api v1.35 (limitation L5.1a, ADR-105) a track v2
    may have the split ``validation``. Since api v1.51 (limitation LV.9, ADR-148) ``group`` says
    where the menu lists it, ``"usual"`` or ``"circuits"`` (the 23 real circuits), and ``title``
    is the name to show: a circuit's as people write it ("Las Vegas"), else ``name``."""

    name: str
    split: Literal["train", "validation", "heldout"]
    group: Literal["usual", "circuits"] = "usual"
    title: str


class TrackListResponse(WireModel):
    """Answer to ``GET /api/tracks``: the tracks the server can load."""

    tracks: list[TrackInfo]


class TrackGeometry(WireModel):
    """Answer to ``GET /api/tracks/{name}``: what the browser needs to draw a track.

    ``centerline``, ``left`` and ``right`` are closed loops of [x, y] points in metres, rounded to
    2 decimals, about 1 m apart (the first point is not repeated at the end). ``left`` and
    ``right`` are the road edges as seen when driving along the centreline. ``length`` is the loop
    length and ``start_s0`` the arc length of the start line.
    """

    name: str
    split: Literal["train", "validation", "heldout"]
    width: float
    length: float
    start_s0: float
    centerline: list[list[float]]
    left: list[list[float]]
    right: list[list[float]]


# ── client → server ────────────────────────────────────────────────────────────────────────────


class CommandModel(WireModel):
    """Base of every message the browser sends over ``/ws/live``: unknown fields are errors."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True, extra="forbid")


class CheckpointRef(CommandModel):
    """A saved network: checkpoint ``unit`` of run ``run`` (a run folder name).

    ``noisy`` (api v1.48, limitation L10.1b, ADR-134), for a REINFORCE, actor-critic or PPO run:
    replay the policy as it trained, every action the network's output plus its own noise
    (sigma of metrics line max(1, unit), the nudges from the run's seed and the track,
    ``experiment/noisy_exam.py``), exactly the drives of that checkpoint's noisy card
    (``noisy_exams/unit_<n>.json``). Reset drives the same nudges again."""

    run: str
    unit: int = Field(ge=0)
    noisy: bool = False


class StartShift(CommandModel):
    """One shift for every exam start (api v1.18, task 6.5, ADR-048): ``lateral_m`` metres added to
    each start's sideways offset (positive = left) and ``heading_rad`` radians added to its
    heading (positive = pointing left of the road). The cars still start at rest."""

    lateral_m: float = Field(ge=-5.0, le=5.0)
    heading_rad: float = Field(ge=-1.5708, le=1.5708)


class Conditions(CommandModel):
    """Changed conditions for a live drive (api v1.50, limitation L12.8, ADR-144), as Study S12
    tested them (``env/disturb.py``). The driver stays the same; the world or its sensors change.

    ``grip``, ``drag`` and ``brakes`` multiply the car's grip limit a_lat_max, its drag k and its
    full-brake deceleration a_brk (``changed_car``): brakes 0.5 is a car that brakes half as hard.
    ``noise_m`` is the sensor noise sigma in metres: every ray reading r (distance / 50 m) becomes
    clip(r + (sigma / 50) z, 0, 1) with a fresh z from the bell curve for every ray, car and step,
    drawn from the stream ``noise_rng(noise_seed, noise_m, noise_repeat)``, S12's naming: seed 122
    (the default, S12's) and repeat 2 at 4 m drive S12's "noise 4 #2". 0 means exact sensors.

    Since api v1.52 (limitation LV.10, ADR-155) ``top_speed`` and ``engine`` multiply the top speed
    v_max (30 m/s, a ceiling) and the full-throttle acceleration a_acc (8 m/s^2, the push). No study
    tested these. The speed input stays v / v_max of the car being driven: at top_speed 2 a car
    doing 30 m/s reads 0.5.
    """

    grip: float = Field(default=1.0, ge=0.1, le=3.0)
    drag: float = Field(default=1.0, ge=0.1, le=3.0)
    brakes: float = Field(default=1.0, ge=0.1, le=3.0)
    top_speed: float = Field(default=1.0, ge=0.1, le=3.0)
    engine: float = Field(default=1.0, ge=0.1, le=3.0)
    noise_m: float = Field(default=0.0, ge=0.0, le=20.0)
    noise_seed: int = Field(default=122, ge=0)
    noise_repeat: int = Field(default=0, ge=0)


class PopulationRef(CommandModel):
    """A GA generation to race (api v1.22, task 7.6, ADR-057): generation ``unit`` of GA run
    ``run``, every network from evaluation start ``start`` (0-based, in the run's fitness layout:
    every lateral offset with every start fraction, offsets in the outer loop), and, when
    ``ghost_unit`` is set, that earlier generation's champion as one extra car (the ghost).

    ``track`` (api v1.44, limitation L7.7, ADR-127) races the generation on another road: a name
    from the server's track list, of any split (held-out roads too, for watching only). Every car
    starts at the start's share of that road's length, with its sideways offset and turn, against
    that road's time limit. Null (the default) races on the start's own training road."""

    run: str
    unit: int = Field(ge=1)
    start: int = Field(default=0, ge=0)
    ghost_unit: int | None = Field(default=None, ge=1)
    track: str | None = None


class LoadScenario(CommandModel):
    """Load a track and a driver; the session starts paused at step 0.

    ``policy`` is ``"keyboard"`` (driven by ``key_state``), ``"constant"`` (every car holds steer 0,
    throttle 0.3), ``"neuron"`` (one shared neuron steers; change it with ``set_param``),
    ``"random_networks"`` (every car is driven by its own random [7, 16, 16, 2] network) or
    ``"expert"`` (the scripted expert of ``env/experts.py``, which reads the track; api v1.12).
    ``"racing_expert"`` and ``"racing_expert_full"`` (api v1.39, limitation L5.3, ADR-112) are the
    experts that drive a racing line, at the first expert's grip and at full grip and braking;
    everything said below about ``"expert"`` holds for them too.
    ``seed`` None starts every car at the track's start; an integer gives a seeded random start
    (position, sideways offset and heading). For ``"random_networks"`` the same ``seed`` also picks
    the networks (seed 0 when None), so a seed always gives the same 20 drivers.

    ``"checkpoint"`` (api v1.14, task 5.9, ADR-042) replays a saved network's Driving Exam drive
    on ``track``: ``checkpoint`` names it, and the cars are placed at the exam's starts on that
    track in the exam's order (car k = exam start k, 10 cars), all driven by that one network as
    one batch, exactly as the exam drove them. ``n_cars`` and ``seed`` are then ignored.

    ``steering`` (api v1.43, limitation L6.6, ADR-125) is for the keyboard driver: ``"plain"`` (the
    default) gives the car the key direction -1, 0 or +1 as it is; ``"smooth"`` moves the wheel
    toward it by 0.1 a step (3 a second), so a short tap is a small correction and a released
    key lets the wheel return to centre at the same speed. Other drivers ignore it.

    ``start_shift`` (api v1.18, task 6.5, ADR-048) moves every one of those 10 starts sideways
    and turns it (see :class:`StartShift`); the starts are those of
    ``experiment/exam.py: shifted_starts``, the function Study S5b drives. It is allowed for the
    ``"checkpoint"`` driver and for ``"expert"``, which then also drives the 10 shifted exam
    starts (``n_cars`` and ``seed`` ignored), so the teacher can be watched from the same start.

    ``"population"`` (api v1.22, task 7.6, ADR-057) races a whole GA generation: ``population``
    names it (see :class:`PopulationRef`). Car i is row i of the generation, every car starts at
    the chosen evaluation start of the run's fitness track (that track replaces ``track``), and
    the ghost, if asked for, is the last car. Each car's drive is exactly the drive the GA scored
    for that network at that start. ``n_cars`` and ``seed`` are then ignored. Since api v1.44
    (limitation L7.7) ``population.track`` moves the race to another road the server lists; each
    car then drives exactly as its network would alone from that start on that road.

    ``conditions`` (api v1.50, limitation L12.8, ADR-144) changes the car and the sensors for this
    drive (see :class:`Conditions`); null drives under the normal ones. A changed car works with
    every driver but ``"population"`` (a raced generation shows the GA's own scores); sensor noise
    only with the drivers that read the sensors (``"neuron"``, ``"random_networks"``,
    ``"checkpoint"``). The expert drivers plan with the changed car, as S12's scripted expert did.
    Recording keyboard demonstrations and saving a drive are refused under changed conditions.
    """

    type: Literal["load_scenario"] = "load_scenario"
    track: str
    policy: Literal[
        "keyboard",
        "constant",
        "neuron",
        "random_networks",
        "expert",
        "racing_expert",
        "racing_expert_full",
        "checkpoint",
        "population",
    ] = "keyboard"
    n_cars: int = Field(default=1, ge=1, le=100)
    seed: int | None = Field(default=None, ge=0)
    steering: Literal["plain", "smooth"] = "plain"
    checkpoint: CheckpointRef | None = None
    start_shift: StartShift | None = None
    population: PopulationRef | None = None
    conditions: Conditions | None = None


class Play(CommandModel):
    """Start or resume the simulation clock."""

    type: Literal["play"] = "play"


class Pause(CommandModel):
    """Stop the simulation clock."""

    type: Literal["pause"] = "pause"


class Step(CommandModel):
    """Advance exactly one physics step (works while paused) and answer with a frame."""

    type: Literal["step"] = "step"


class Reset(CommandModel):
    """Return to step 0 of the loaded scenario (same seed, so the same start) and send a frame."""

    type: Literal["reset"] = "reset"


class SetSpeed(CommandModel):
    """Set the speed factor: physics steps per real second = 30 * speed (0.1 to 8)."""

    type: Literal["set_speed"] = "set_speed"
    speed: float = Field(ge=0.1, le=8.0)


class SelectCar(CommandModel):
    """Choose which car's rays and observation appear in ``frame.selected``."""

    type: Literal["select_car"] = "select_car"
    index: int = Field(ge=0)


class KeyState(CommandModel):
    """The manual-driving input held right now: steer and throttle, each in [-1, 1]."""

    type: Literal["key_state"] = "key_state"
    steer: float = Field(ge=-1.0, le=1.0)
    throttle: float = Field(ge=-1.0, le=1.0)


class SetParam(CommandModel):
    """Change one parameter of the neuron driver while it drives; answered with a frame.

    ``name`` is ``w_left``, ``w_right``, ``bias`` or ``throttle`` (then ``value`` is a number;
    weights and bias within +-30, throttle within +-1) or ``activation`` (then ``value`` is
    ``"tanh"``, ``"sigmoid"``, ``"relu"`` or ``"linear"``). Only valid for the neuron policy.
    """

    type: Literal["set_param"] = "set_param"
    name: Literal["w_left", "w_right", "bias", "throttle", "activation"]
    value: float | str


class WhatIf(CommandModel):
    """Ask what the selected car's network would output for a changed observation (paused only).

    ``overrides`` maps an input index (0 to 6) to the value to try for it; every other input keeps
    the car's exact current value (so an empty map asks about the car exactly as it is). Answered
    with an ``explanation`` message; nothing in the simulation changes. Only valid for the
    random-networks driver and while the session is paused (api v1.7, ADR-026).
    """

    type: Literal["what_if"] = "what_if"
    overrides: dict[int, float] = Field(default_factory=dict)


class InspectStep(CommandModel):
    """Look at the selected car at an earlier step of the drive (paused only; api v1.8, ADR-027).

    ``step`` must be one of the steps the session still remembers (the last ``trail_seconds`` of
    the drive). Answered with a ``moment`` message; the simulation itself stays where it is.
    """

    type: Literal["inspect_step"] = "inspect_step"
    step: int = Field(ge=0)


class RecordStart(CommandModel):
    """Start recording a keyboard demonstration (api v1.20, task 6.1b, ADR-051).

    Allowed only with the keyboard driver, one car, a training track and the session at step 0.
    Answered with ``recording``; otherwise with ``error`` and nothing is recorded.
    """

    type: Literal["record_start"] = "record_start"


class RecordStop(CommandModel):
    """End the recording: ``save`` true writes it as a dataset ``<time>-keyboard-<tag>`` in the
    server's datasets folder (answered with ``dataset_saved`` and ``recording``); false forgets it.
    ``tag`` is letters, digits, ``_`` and ``-``."""

    type: Literal["record_stop"] = "record_stop"
    save: bool
    tag: str = Field(default="default", pattern=r"^[A-Za-z0-9_-]{1,40}$")


class SaveDrive(CommandModel):
    """Save what has been driven so far as a dataset ``<time>-live-<tag>`` in the server's datasets
    folder (api v1.41, limitation L1.8, ADR-115); answered with ``dataset_saved``.

    For every driver except the keyboard (which has ``record_start``), on a training track, at
    any step after the first, playing or paused; the drive goes on untouched. Cars that share
    their driver are all saved, one episode each; for ``"random_networks"`` and
    ``"population"``, where every car has its own network, only the selected car. Refused with
    ``error`` otherwise, and then nothing is written. ``tag`` is letters, digits, ``_`` and ``-``.
    """

    type: Literal["save_drive"] = "save_drive"
    tag: str = Field(default="default", pattern=r"^[A-Za-z0-9_-]{1,40}$")


Command = Annotated[
    LoadScenario
    | Play
    | Pause
    | Step
    | Reset
    | SetSpeed
    | SelectCar
    | KeyState
    | SetParam
    | WhatIf
    | InspectStep
    | RecordStart
    | RecordStop
    | SaveDrive,
    Field(discriminator="type"),
]
COMMAND_ADAPTER: TypeAdapter[Command] = TypeAdapter(Command)


# ── server → client ────────────────────────────────────────────────────────────────────────────


class PopulationInfo(WireModel):
    """The raced GA generation (api v1.22, task 7.6, ADR-057), sent with the scenario.

    ``unit`` is the generation g and ``last_unit`` the latest saved one; ``start`` the evaluation
    start raced (0-based) of ``n_starts``, at ``start_s0_m`` metres along the track and
    ``start_lateral_m`` metres left of the centre line. Per row i (car i) of the ``size``
    networks: ``fitness`` F_i (the generation's fitness, the mean over all its starts),
    ``ranks`` its place in the GA's ranking (0 = best; equal F keeps the lower row first),
    ``finished`` and ``crashed`` (how many of its starts it finished or crashed on). ``elite``
    lists the rows that are elites (copies of the previous generation's best), ``champion`` the
    best row. ``ghost_unit`` is the ghost's generation, ``ghost_car`` its car index (``size``,
    the last car) and ``ghost_fitness`` its F; all three null without a ghost.

    Since api v1.38 (limitation L5.1d, ADR-110): ``start_roads`` names the road of every start
    (start k on road k mod K of a run trained on K roads; the raced one is the scenario's track),
    null for a run on one road.

    Since api v1.44 (limitation L7.7, ADR-127): ``trained_road`` is the road the raced start was
    driven on in training (its file name, ``train_loop_01``); the scenario's track differs from it
    when the race was moved to another road. ``fitness``, ``ranks``, ``finished`` and ``crashed``
    always stay the training ones, so the colours are the training ranks on every road.
    """

    run: str
    unit: int
    last_unit: int
    start: int
    n_starts: int
    start_s0_m: float
    start_lateral_m: float
    size: int
    fitness: list[float]
    ranks: list[int]
    finished: list[int]
    crashed: list[int]
    elite: list[int]
    champion: int
    ghost_unit: int | None = None
    ghost_car: int | None = None
    ghost_fitness: float | None = None
    start_roads: list[str] | None = None
    trained_road: str


class FeedbackInfo(WireModel):
    """How the live drive is scored step by step (api v1.33, task 10.8, ADR-086).

    The step reward is r = ``progress_scale`` * metres forward - ``crash_penalty`` in the step of
    a crash, and ``gamma`` discounts later rewards. ``from_run`` true: the replayed
    reinforcement-learning run's own settings; false: reward v1 with the learners' default gamma.
    ``critic_unit`` is the unit whose critic gives the values V(s) (the replayed checkpoint's; 1
    for checkpoint 0), null when this driver has no critic.
    """

    progress_scale: float
    crash_penalty: float
    gamma: float
    from_run: bool
    critic_unit: int | None = None


class ScenarioMessage(WireModel):
    """Sent after ``load_scenario``: what was loaded and the constants needed to draw it.

    ``dt`` is the physics step in seconds, ``ray_angles`` the sensor directions in radians
    relative to the heading (left positive), ``ray_range`` the sensor range in metres. Track
    geometry is not included: fetch ``GET /api/tracks/{track}``. ``trail_seconds`` is how much
    of this drive the session can remember for looking back (ADR-027): since api v1.40 (limitation
    L5.6, ADR-114) the drive's whole time limit, or the last part of it that fits in 100 MB
    (before: always 60). ``checkpoint`` is the
    replayed network for the ``"checkpoint"`` driver (api v1.14), else null. ``start_shift`` is
    the shift of the exam starts the cars began from (api v1.18), else null. ``population`` is the
    raced GA generation for the ``"population"`` driver (api v1.22), else null.
    ``network_kind`` (api v1.30, task 9B.4a) says what kind of network drives: ``"layered"`` for
    the random networks, a layered checkpoint and a raced generation (their ``network`` messages
    follow), ``"dag"`` for a NEAT checkpoint (a ``dag_network`` message follows instead, and frames
    carry ``dag_trace`` and ``dag_explain``, api v1.31), null for drivers without a network.
    ``steering`` (api v1.43) is the keyboard driver's steering mode, ``"plain"`` for every other
    driver. ``feedback`` (api v1.33) is the step reward and the discount this drive is shown with.
    ``geometry`` (api v1.38, limitation L5.1d, ADR-110) is the track's outline when the server's
    track list does not offer it (a raced GA generation on one of its training roads), else
    null: then fetch ``GET /api/tracks/{track}`` as before.
    ``conditions`` (api v1.50, limitation L12.8, ADR-144) are the changed car and sensors the drive
    runs under, else null; with sensor noise the frames' ``rays`` and ``observation`` are what the
    driver was shown, so a drawn ray ends where the driver believes the wall is.
    """

    type: Literal["scenario"] = "scenario"
    track: str
    policy: Literal[
        "keyboard",
        "constant",
        "neuron",
        "random_networks",
        "expert",
        "racing_expert",
        "racing_expert_full",
        "checkpoint",
        "population",
    ]
    n_cars: int
    seed: int | None
    steering: Literal["plain", "smooth"] = "plain"
    checkpoint: CheckpointRef | None = None
    start_shift: StartShift | None = None
    population: PopulationInfo | None = None
    network_kind: Literal["layered", "dag"] | None = None
    dt: float
    time_limit: float
    target_laps: int
    v_max: float
    wheelbase: float
    car_half_width: float
    ray_angles: list[float]
    ray_range: float
    trail_seconds: float
    feedback: FeedbackInfo
    geometry: TrackGeometry | None = None
    conditions: Conditions | None = None


class CarColumns(WireModel):
    """The state of every car as one array per quantity (entry i belongs to car i).

    ``status``: 0 running, 1 crashed, 2 finished, 3 stalled, 4 timeout. ``action`` holds the last
    [steer, throttle] applied to each car ([0, 0] before the first step).
    """

    x: list[float]
    y: list[float]
    psi: list[float]
    v: list[float]
    alive: list[bool]
    progress: list[float]
    status: list[int]
    action: list[list[float]]


class NeuronReadout(WireModel):
    """What the selected car's neuron saw and computed (neuron policy only).

    ``inputs`` are the two ray readings (0 to 1) it reads and ``input_rays`` which of the five rays
    they are. ``contributions`` are weight times input for each, ``z`` is their total plus the
    bias, and ``output`` is the activation of ``z``: the steering command. All computed by Python.
    """

    inputs: list[float]
    input_rays: list[int]
    weights: list[float]
    bias: float
    contributions: list[float]
    z: float
    output: float
    activation: Literal["tanh", "sigmoid", "relu", "linear"]
    throttle: float


class NetworkMessage(WireModel):
    """The weights of one car's network, sent when a scenario loads and when a car is selected.

    ``car`` is the car the network belongs to. ``layer_sizes`` are the sizes of every layer from
    the inputs to the outputs, e.g. [7, 16, 16, 2]; ``activations[l]`` is the activation name of
    weight layer ``l``. ``weights[l]`` is the matrix W_l as ``n_out`` rows of ``n_in`` numbers (row
    j holds the weights of neuron j of the next layer) and ``biases[l]`` is b_l. Numbers are
    rounded to 4 decimals. They do not change while driving, so they are sent once, not per frame.
    """

    type: Literal["network"] = "network"
    car: int
    layer_sizes: list[int]
    activations: list[Literal["tanh", "sigmoid", "relu", "linear"]]
    weights: list[list[list[float]]]
    biases: list[list[float]]


class NetworkTrace(WireModel):
    """Every value of one forward pass of the selected car's network, for the current state.

    ``activations[0]`` is the observation (the inputs), ``activations[l]`` is a_l, the outputs of
    weight layer ``l``, so the last entry is the action. ``weighted_sums[l - 1]`` is z_l, the
    sums before the activation. Rounded to 4 decimals; all computed by Python.
    """

    activations: list[list[float]]
    weighted_sums: list[list[float]]


class OutputReceipt(WireModel):
    """Why one output has its value: the contributions of the last hidden layer (task 2.9).

    ``output`` is 0 for steer and 1 for throttle. ``inputs`` are the last hidden layer's values
    a_i, ``contributions`` the products W[output, i] * a_i (one per hidden neuron), ``bias`` the
    output's bias, ``z`` the weighted sum (the contributions plus the bias) and ``value`` the
    activation of z: the output itself. Rounded to 4 decimals.
    """

    output: int
    inputs: list[float]
    contributions: list[float]
    bias: float
    z: float
    value: float


class Explanation(WireModel):
    """The explanation of the selected car's two outputs for one observation (task 2.9).

    ``receipts[m]`` explains output m (steer, then throttle). ``sensitivity[m][k]`` is how much
    output m moves per unit change of input k, computed exactly by backpropagation (task 3.6): +0.4
    means "if input k rose by 0.1, output m would rise by about 0.04".

    ``contributions[l][j][i]`` is what connection i -> j of weight layer ``l`` carries now: the
    weight W_l[j, i] times the value a_l[i] arriving at its start (``a_0`` is the observation).
    Row j plus the bias b_l[j] makes neuron j's weighted sum z_l[j], so every layer has a complete
    receipt, not only the outputs (api v1.26, step F1, ADR-068: the "Flow" lines and the routes
    back to the inputs). The last layer's rows equal the two receipts' ``contributions``. Rounded
    to 4 decimals.
    """

    receipts: list[OutputReceipt]
    sensitivity: list[list[float]]
    contributions: list[list[list[float]]]


class DagNetworkMessage(WireModel):
    """The selected car's network when it is a DAG (a NEAT checkpoint; api v1.31, task 9B.5).

    Sent where ``network`` is sent for a layered network (after ``scenario`` and every
    ``select_car``). Node ids follow the genome's convention: inputs 0 ... n_inputs - 1, outputs
    n_inputs ... n_inputs + n_outputs - 1, any other id a hidden node. ``node_ids`` lists every
    node, the inputs first, then the computing nodes in evaluation order (each after every node
    that feeds it); ``depths[k]`` is the depth of ``node_ids[k]`` (0 for an input, 1 + the largest
    depth among its sources). ``biases[k]`` and ``activations[k]`` belong to computing node
    ``node_ids[n_inputs + k]``. Wire e runs from ``sources[e]`` to ``targets[e]`` with weight
    ``weights[e]``; only wires that carry a signal are listed. Rounded to 4 decimals.
    """

    type: Literal["dag_network"] = "dag_network"
    car: int
    n_inputs: int
    n_outputs: int
    node_ids: list[int]
    depths: list[int]
    biases: list[float]
    activations: list[Literal["tanh", "sigmoid", "relu", "linear"]]
    sources: list[int]
    targets: list[int]
    weights: list[float]


class DagNetworkTrace(WireModel):
    """Every value of one forward pass of the selected car's DAG network (api v1.31).

    ``values[k]`` is a, the output of node ``node_ids[k]`` (for an input, the observation);
    ``weighted_sums[k]`` is z of computing node ``node_ids[n_inputs + k]``. Same node order as
    ``dag_network``. Rounded to 4 decimals; computed by Python (``core/nn/dag.py``).
    """

    node_ids: list[int]
    values: list[float]
    weighted_sums: list[float]


class DagOutputReceipt(WireModel):
    """Why one output of a DAG network has its value (api v1.31, ``explain/dag.py``).

    ``output`` is 0 for steer and 1 for throttle, ``node`` its node id. ``sources`` are the nodes
    its wires come from (an input, a hidden node), ``inputs`` their values a, ``contributions`` the
    products w * a; with ``bias`` they add up to ``z``, and ``value`` = f(z). Rounded to 4
    decimals.
    """

    output: int
    node: int
    sources: list[int]
    inputs: list[float]
    contributions: list[float]
    bias: float
    z: float
    value: float


class DagExplanation(WireModel):
    """The explanation of a DAG network's two outputs for one observation (api v1.31).

    ``receipts[m]`` explains output m. ``sensitivity[m][k]`` = d output m / d input k, exact, by a
    backward pass through the DAG (every path from the input to the output counts).
    ``contributions[e]`` = w_e * a of its source: what wire e of ``dag_network`` carries now.
    Rounded to 4 decimals.
    """

    receipts: list[DagOutputReceipt]
    sensitivity: list[list[float]]
    contributions: list[float]


class GhostPaths(WireModel):
    """Where the selected car would go in the next ``seconds`` if it held one action (ADR-026).

    Both paths start at the car's pose now and come from the car physics in Python: ``real`` holds
    the action the network chooses for its real observation, ``what_if`` the action it chooses for
    the tried one. Each is a list of [x, y] points in metres, one per physics step (the first is
    the car's position now); ``real_end`` and ``what_if_end`` are the final [x, y, heading] for
    drawing the car there. Holding one action for the whole time is a simplification: a driving
    network decides again at every step. Rounded to 3 decimals (positions) and 4 (headings).
    """

    seconds: float
    real_action: list[float]
    what_if_action: list[float]
    real: list[list[float]]
    what_if: list[list[float]]
    real_end: list[float]
    what_if_end: list[float]


class ExplanationMessage(WireModel):
    """Answer to ``what_if``: the selected car's network on a changed observation.

    ``car`` and ``step`` say which car and which moment the question was about. ``observation``
    is the observation that was tried, ``trace`` and ``explain`` the network's forward pass and
    explanation for it, ``base_outputs`` what the car outputs for its real observation now, and
    ``predicted_outputs`` what the real observation's sensitivity predicts for the tried one:
    base + sum over k of sensitivity[m][k] * (tried_k - real_k). The prediction is a straight-line
    guess; ``trace``'s last activations are the network's real answer. Rounded to 4 decimals.

    Since api v1.47 (limitation L9.6, ADR-132) a NEAT car's DAG network answers too: then
    ``trace`` and ``explain`` are null and ``dag_trace`` and ``dag_explain`` hold its forward pass
    and explanation for the tried observation, as a frame's ``selected`` does. ``outputs`` is the
    network's real answer for the tried observation, for both kinds.
    """

    type: Literal["explanation"] = "explanation"
    car: int
    step: int
    observation: list[float]
    trace: NetworkTrace | None = None
    explain: Explanation | None = None
    dag_trace: DagNetworkTrace | None = None
    dag_explain: DagExplanation | None = None
    outputs: list[float]
    base_outputs: list[float]
    predicted_outputs: list[float]
    ghost: GhostPaths


class TrailPoints(WireModel):
    """Points of the selected car's decision trail (ADR-027): where it was and what it decided.

    Entry i says: at step ``steps[i]`` the car was at (``x[i]``, ``y[i]``) and chose ``action[i]``
    ([steer, throttle]) from there. Only steps at which the car was still running are listed.
    ``replace`` true means "these are all the points the session remembers for this car" (after a
    load, a reset or a car change); false means "add these new points to the ones you have".
    Rounded to 3 decimals. ``reward[i]`` (api v1.33) is the step reward that action earned (the
    crash penalty falls on the last point of a car that crashed), and ``value[i]`` what the
    checkpoint's critic expected the car to collect from there on, V(s); ``value`` is null without
    a critic. Both are rounded to 4 decimals.
    """

    replace: bool
    steps: list[int]
    x: list[float]
    y: list[float]
    action: list[list[float]]
    reward: list[float]
    value: list[float] | None = None


class ReturnTrace(WireModel):
    """What the selected car really collected from each step of its trail on (api v1.33, ADR-086).

    Sent with every frame while paused, because each new step changes every earlier return.
    ``returns[i]`` is the discounted return G from step ``steps[i]`` on and ``advantage[i]`` is
    G - V(s), how much better the drive went than the critic expected (null without a critic).
    ``tail`` says what stands after the last step: ``"ended"`` nothing (the car crashed, finished
    or stalled), ``"bootstrapped"`` the critic's guess for where the car is now, ``"cut"`` nothing
    although the drive goes on (no critic). ``provisional_from`` is the first step whose return
    rests mostly on that guess (the last 1 / (1 - gamma) steps), null for an ended drive. Rounded
    to 4 decimals.
    """

    steps: list[int]
    returns: list[float]
    advantage: list[float] | None
    tail: Literal["ended", "bootstrapped", "cut"]
    provisional_from: int | None


class MomentMessage(WireModel):
    """Answer to ``inspect_step``: the selected car at an earlier step, recomputed by Python.

    ``x``, ``y``, ``psi`` and ``v`` are its pose and speed then, ``progress`` its cumulative
    progress in metres and ``status`` its status code (as in ``CarColumns``), ``rays`` the five
    ray lengths in metres, ``observation`` what its network read, ``action`` what it chose there
    (api v1.9, ADR-028: progress and status let the HUD show that moment too). ``trace`` and
    ``explain`` are its network's forward pass and explanation for that observation, exactly as a
    frame at that step showed them (null for drivers without a network); for a DAG network
    ``dag_trace`` and ``dag_explain`` instead (api v1.31). Rounded like a frame.
    """

    type: Literal["moment"] = "moment"
    car: int
    step: int
    time: float
    x: float
    y: float
    psi: float
    v: float
    progress: float
    status: int
    rays: list[float]
    observation: list[float]
    action: list[float]
    trace: NetworkTrace | None
    explain: Explanation | None
    dag_trace: DagNetworkTrace | None = None
    dag_explain: DagExplanation | None = None


class SelectedCar(WireModel):
    """Extra detail for the selected car: rays in metres, the observation, the neuron readout
    (neuron driver) or the network trace (random networks); the other is null. For a DAG network
    (a NEAT checkpoint, api v1.31) ``dag_trace`` and ``dag_explain`` are filled instead of
    ``trace`` and ``explain``. ``returns`` (api v1.33) is filled while paused, null while
    playing."""

    index: int
    rays: list[float]
    observation: list[float]
    neuron: NeuronReadout | None
    trace: NetworkTrace | None = None
    explain: Explanation | None = None
    trail: TrailPoints | None = None
    returns: ReturnTrace | None = None
    dag_trace: DagNetworkTrace | None = None
    dag_explain: DagExplanation | None = None


class ActivationCurves(WireModel):
    """Answer to ``GET /api/activations``: each activation function sampled on the same z values.

    ``curves`` maps a name (tanh, sigmoid, relu, linear) to the list of f(z) for every z in ``z``.
    """

    z: list[float]
    curves: dict[str, list[float]]


class FrameMessage(WireModel):
    """One snapshot of the world: while playing (at most 30 per second) and after commands."""

    type: Literal["frame"] = "frame"
    step: int
    time: float
    playing: bool
    speed: float
    cars: CarColumns
    selected: SelectedCar | None


class EpisodeEndMessage(WireModel):
    """Sent once when every car has stopped; the session then pauses.

    ``status`` has one name per car: crashed, finished, stalled or timeout. ``fitness`` (api v1.22,
    population driver only, else null) is each car's fitness on this start, f = p + c (1 - t / T)
    (the GA's ``start_fitness``: p the progress as a share of the target laps, c 1 for a finish,
    t its time, T the time limit), exactly the per-start fitness the GA scored.
    """

    type: Literal["episode_end"] = "episode_end"
    step: int
    time: float
    status: list[str]
    progress: list[float]
    laps: list[int]
    fitness: list[float] | None = None


class RecordingMessage(WireModel):
    """Where a keyboard recording stands (api v1.20): ``on``, the drives (episodes) with at least
    one frame so far and the frames recorded. Sent when recording starts or stops, after a reset
    and with every frame while recording."""

    type: Literal["recording"] = "recording"
    on: bool
    episodes: int
    frames: int


class DatasetSavedMessage(WireModel):
    """A recording (api v1.20) or a live drive (``save_drive``, api v1.41) was written as dataset
    v1; it is listed by ``GET datasets``."""

    type: Literal["dataset_saved"] = "dataset_saved"
    dataset_id: str
    frames: int
    episodes: int


class ErrorMessage(WireModel):
    """A bad message or a command that cannot run now. The connection stays open."""

    type: Literal["error"] = "error"
    message: str


# Every model the browser sends or receives. `npm run gen:types` turns each one into a TypeScript
# type, so a new message shape is added here and nowhere else.
class RunSummary(WireModel):
    """One entry of ``GET /api/runs`` (api v1.11, ADR-031, ADR-033): a run folder, its state.

    ``run_id`` is the folder name (``<YYYYMMDD-HHMMSS>-<method>-<tag>``), ``status`` one of
    running, completed, diverged, failed. ``checkpoints`` is how many checkpoints it holds and
    ``last_unit`` the latest one (null when there are none). ``sweep`` is the sweep id of a run
    made by ``nd sweep`` (null otherwise). Since api v1.46 (limitation L8.3, ADR-130) ``study`` is
    the study it belongs to (``meta.json``'s ``study``, set by ``--study`` or a study script),
    null when none.
    """

    run_id: str
    method: str
    tag: str
    status: Literal["running", "completed", "diverged", "failed"]
    started_at: str
    ended_at: str | None
    checkpoints: int
    last_unit: int | None
    sweep: str | None = None
    study: str | None = None


class RunListResponse(WireModel):
    """Answer to ``GET /api/runs``: every run folder, newest first."""

    runs: list[RunSummary]


class RunDetail(WireModel):
    """Answer to ``GET /api/runs/{id}``: the run's ``config.yaml`` and ``meta.json`` as stored."""

    run_id: str
    config: dict[str, Any]
    meta: dict[str, Any]


class RunMetrics(WireModel):
    """Answer to ``GET /api/runs/{id}/metrics``: ``metrics.jsonl`` as columns (entry i = one unit).

    ``loss`` is the loss after unit ``unit[i]`` (null if it diverged), ``loss_before`` the loss
    before that unit's step, so ``loss_before[0]`` is the untrained network's loss (unit 0).
    ``grad_norm[l][i]`` is the gradient size of weight layer ``l`` in that unit. Numbers keep 6
    significant digits.
    """

    run_id: str
    unit: list[int]
    loss: list[float | None]
    loss_before: list[float | None]
    grad_norm: list[list[float | None]]
    diverged: list[bool]


class CheckpointList(WireModel):
    """Answer to ``GET /api/runs/{id}/checkpoints``: the units that have a saved network."""

    run_id: str
    units: list[int]


class CheckpointNetwork(WireModel):
    """Answer to ``GET /api/runs/{id}/checkpoints/{unit}``: the network saved at that unit.

    Same layout as the live ``network`` message: ``weights[l]`` is W_l as ``n_out`` rows of
    ``n_in`` numbers, ``biases[l]`` is b_l, ``activations[l]`` the activation of weight layer l.
    Rounded to 4 decimals.
    """

    run_id: str
    unit: int
    layer_sizes: list[int]
    activations: list[Literal["tanh", "sigmoid", "relu", "linear"]]
    weights: list[list[list[float]]]
    biases: list[list[float]]


class ToyCheckpointResponse(WireModel):
    """Answer to ``GET /api/runs/{id}/checkpoints/{unit}/toy``: the toy lab's view of a checkpoint.

    ``loss`` is the loss on the run's dataset (``data_x`` rows, targets ``data_y``) for this
    checkpoint's ``network``. For a 1-input task ``prediction_curve[k]`` is the network's output
    at x = ``grid_x[k]``; for a 2-input task ``prediction_map[i][k]`` is its output at
    (``grid_x[k]``, ``grid_y[i]``); the other is null. ``weight_gradients`` and
    ``bias_gradients`` are dL/dW and dL/db at this checkpoint (6 significant digits);
    ``glow[l][j][i]`` = |dL/dW_l[j][i]| / ``max_gradient``, the largest |dL/dW| (3 decimals).
    Computed by ``experiment/toy_view.py``.
    """

    run_id: str
    unit: int
    network: CheckpointNetwork
    loss: float
    data_x: list[list[float]]
    data_y: list[float]
    grid_x: list[float]
    grid_y: list[float] | None
    prediction_curve: list[float] | None
    prediction_map: list[list[float]] | None
    weight_gradients: list[list[list[float]]]
    bias_gradients: list[list[float]]
    glow: list[list[list[float]]]
    max_gradient: float


class CompareRun(WireModel):
    """One run's curve in ``GET /api/runs/compare`` (api v1.11, ADR-033).

    ``unit[i]`` is the epoch of ``values[i]`` (from 0 for ``loss``: the loss before training;
    from 1 for ``val_loss``). A value is null where the run diverged. ``final`` is the last
    finite value (null if there is none); ``seed`` comes from the run's config.
    """

    run_id: str
    group_id: str
    seed: int | None
    status: str
    diverged: bool
    unit: list[int]
    values: list[float | None]
    final: float | None


class CompareGroup(WireModel):
    """One group (a sweep, or a single run) in ``GET /api/runs/compare``.

    ``unit``, ``median``, ``q1``, ``q3``, ``n_present``, ``n_finite``: per epoch, across the group's
    runs (``experiment/stats.curve_bands``; a diverged run counts as +infinity from its divergence
    on, sent as **null** because JSON has no infinity). ``final_*``: the median and quartiles of
    the runs' final values (a diverged run counts as +infinity, null), ``n_diverged`` how many
    diverged.
    """

    group_id: str
    run_ids: list[str]
    unit: list[int]
    median: list[float | None]
    q1: list[float | None]
    q3: list[float | None]
    n_present: list[int]
    n_finite: list[int]
    final_median: float | None
    final_q1: float | None
    final_q3: float | None
    n_diverged: int


# ── launching and following training runs (api v1.13, task 5.8, ADR-041) ──────────────────────


class ConfigInfo(WireModel):
    """One training config of ``GET /api/configs``: a YAML file in ``configs/`` that ``nd train``
    accepts.

    ``length_field`` names what the run's length counts (``epochs`` for toy and imitation
    configs, ``units`` for random search, for DAgger, whose units are rounds, and for the GA and
    ES and NEAT, whose units are generations) and ``length`` is the file's value (null when a
    random-search, GA, ES or NEAT budget has no unit limit). ``task`` is the toy task (null for the
    others). ``imitation`` was added in api v1.17 (task 6.3), ``dagger`` in api v1.19 (task 6.6),
    ``ga`` in api v1.21 (task 7.5), ``es`` in api v1.29 (task 9A.2), ``neat`` in api v1.30
    (task 9B.4a), ``reinforce``, ``actor_critic`` and ``ppo`` in api v1.32 (task 10.7b; their
    units are policy updates).
    """

    name: str
    method: Literal[
        "toy",
        "random_search",
        "imitation",
        "dagger",
        "ga",
        "es",
        "neat",
        "reinforce",
        "actor_critic",
        "ppo",
    ]
    task: str | None
    seed: int
    tag: str
    length_field: Literal["epochs", "units"]
    length: int | None


class ConfigListResponse(WireModel):
    """Answer to ``GET /api/configs``: the training configs, by file name."""

    configs: list[ConfigInfo]


class LaunchRequest(WireModel):
    """Body of ``POST /api/runs``: a config from ``configs/`` and the overrides of ``nd train``.

    Each override left out (null) keeps the file's value. ``epochs`` is for toy configs and
    ``units`` for random search, exactly as on the command line. ``seeds`` (api v1.42, limitation
    L5.8, ADR-118), such as ``0-4`` or ``0,2,7``, starts ``nd sweep`` instead: one run per seed,
    one after another, in one process; ``seed`` must then be left out.
    """

    model_config = ConfigDict(json_schema_serialization_defaults_required=True, extra="forbid")

    config: str
    seed: int | None = None
    seeds: str | None = None
    tag: str | None = None
    epochs: int | None = None
    units: int | None = None


class LaunchResponse(WireModel):
    """Answer to ``POST /api/runs``: the id of the run folder the new training process made (for
    a sweep, its first run's)."""

    run_id: str


class StopResponse(WireModel):
    """Answer to ``POST /api/runs/{id}/stop``: the stop request was written into the run folder;
    the run ends after its current unit."""

    run_id: str
    stop_requested: bool = True


class WatchRun(CommandModel):
    """``/ws/runs``, browser → server: follow one run (null: none). The server answers with the
    run's history (``metrics`` with ``replace``, ``checkpoint``, one ``exam_done`` per card) and
    then sends that run's new events as they appear."""

    type: Literal["watch"] = "watch"
    run_id: str | None


class RunStatusMessage(WireModel):
    """``/ws/runs``: a run appeared or changed (sent to every connection).

    ``status`` and ``stop_reason`` come from the run's ``meta.json``; ``units_done`` is the number
    of metrics lines, ``budget_units`` the unit limit (null without one). ``stop_requested``: a
    stop request is waiting for the current unit to end. ``launched``: this server started the
    training process, or one of the last 20 launches a server before it made for the same runs
    folder (api v1.42, limitation L5.8, ADR-118); ``exit_code`` is that process's exit code once
    it has ended (null while it runs, and for runs this server did not start itself).
    ``alive`` (api v1.42): for a run whose status is "running", whether the process that trains it
    still exists, wherever it was started; null when unknown (runs from before v1.42, or from
    another system) and for runs that have ended. Status "running" with ``alive`` false means the
    process was killed; ``nd resume`` can continue the run. ``sweep``: the id of the sweep the run
    belongs to (null: none); stopping one of its runs ends the sweep.
    """

    type: Literal["run_status"] = "run_status"
    run_id: str
    method: str
    tag: str
    status: Literal["running", "completed", "diverged", "failed"]
    stop_reason: str | None
    units_done: int
    budget_units: int | None
    stop_requested: bool
    launched: bool
    exit_code: int | None
    alive: bool | None
    sweep: str | None


class RunMetricsMessage(WireModel):
    """``/ws/runs``: new lines of the watched run's ``metrics.jsonl``, as stored (one object per
    unit: ``unit``, the budget totals, ``wall_clock_s`` and the learner's own metrics).

    ``replace`` true: these are all the lines so far, and the browser starts the run's history
    again from them (after ``watch``, and when a resumed run was cut back); its exam rows then
    follow again as ``exam_done`` messages. Otherwise the lines are to be added.
    """

    type: Literal["metrics"] = "metrics"
    run_id: str
    replace: bool
    records: list[dict[str, Any]]


class CheckpointMessage(WireModel):
    """``/ws/runs``: the watched run's checkpoint units, all of them, whenever the list changes."""

    type: Literal["checkpoint"] = "checkpoint"
    run_id: str
    units: list[int]


class ExamHeadline(WireModel):
    """The headline of one part (training or held-out) of an exam card: completion rate, crash
    rate and median progress (share of the target laps), as in the card's summaries."""

    completion_rate: float
    crash_rate: float
    progress_frac_median: float


class ExamDoneMessage(WireModel):
    """``/ws/runs``: an exam card of the watched run was saved (``exams/unit_<n>.json``)."""

    type: Literal["exam_done"] = "exam_done"
    run_id: str
    unit: int
    training: ExamHeadline
    heldout: ExamHeadline


# ── replay and the run timeline (api v1.14, task 5.9, ADR-042) ─────────────────────────────────


class CheckpointDiff(WireModel):
    """Answer to ``GET /api/runs/{id}/checkpoints/{unit}/diff?from={from_unit}``: what changed.

    ``weight_delta[l][j][i]`` = W_l[j, i] at ``unit`` minus the same weight at ``from_unit``
    (``bias_delta`` likewise); ``max_abs_delta`` = M, the largest |delta| over every weight and
    bias; ``weight_change`` = delta / M, so between -1 and 1: the sign says up or down, the size
    how strongly to draw it (all 0 when nothing changed). Rounded to 4 decimals (deltas to 6
    significant digits).
    """

    run_id: str
    unit: int
    from_unit: int
    layer_sizes: list[int]
    weight_delta: list[list[list[float]]]
    bias_delta: list[list[float]]
    max_abs_delta: float
    weight_change: list[list[list[float]]]
    bias_change: list[list[float]]


class DagCheckpointDiff(WireModel):
    """Answer to ``GET /api/runs/{id}/checkpoints/{unit}/dag_diff?from={from_unit}`` (api v1.31,
    task 9B.5): what changed between two NEAT (DAG) checkpoints, matched by identity.

    A node is matched by its id and a wire by its (source, target) pair (in a NEAT run, the same
    gene). Per wire of checkpoint ``unit``, in ``dag_network`` order: ``wire_new`` (the earlier
    checkpoint had no such wire), ``weight_delta`` = w(unit) - w(from_unit) (0 for a new wire),
    ``weight_change`` = delta / M. Per computing node (``dag_network``'s order): ``bias_new``,
    ``bias_delta``, ``bias_change``. ``new_nodes``: node ids the earlier checkpoint did not have;
    ``removed_wires``: [source, target] pairs it had and this one does not (switched off).
    M = ``max_abs_delta``, the largest |delta| over every matching weight and bias. Deltas to 6
    significant digits, changes to 4 decimals.
    """

    run_id: str
    unit: int
    from_unit: int
    new_nodes: list[int]
    wire_new: list[bool]
    weight_delta: list[float]
    weight_change: list[float]
    bias_new: list[bool]
    bias_delta: list[float]
    bias_change: list[float]
    removed_wires: list[list[int]]
    max_abs_delta: float


class ExamCardResponse(WireModel):
    """Answer to ``GET /api/runs/{id}/exams/{unit}``: the exam card as stored (exam v1, §6.14).
    Since api v1.48 (limitation L10.1b, ADR-134) also of ``GET /api/runs/{id}/noisy_exams/{unit}``:
    an RL checkpoint's noisy card, an exam-v1 card whose ``policy.kind`` is ``noisy_checkpoint``
    and whose ``policy.std`` is the sigma it drove with."""

    run_id: str
    unit: int
    card: dict[str, Any]


class CompareResponse(WireModel):
    """Answer to ``GET /api/runs/compare?ids=a,b,...&metric=loss|val_loss`` (api v1.11, ADR-033).

    Groups in the order their first run was asked for. ``skipped`` lists the runs that have no
    values for ``metric`` (for example ``val_loss`` of a run without a validation set).
    """

    metric: Literal["loss", "val_loss"]
    groups: list[CompareGroup]
    runs: list[CompareRun]
    skipped: list[str]


# ── comparing methods on the Driving Exam (api v1.27, task 8.1, ADR-069) ───────────────────────

ExamMetric = Literal[
    "training_completion",
    "training_progress",
    "heldout_completion",
    "heldout_progress",
    "heldout_crash",
]
BudgetCurrency = Literal["env_steps", "demo_frames", "teacher_queries", "wall_clock", "unit"]
# "validation": limitation L5.2, ADR-109, api v1.37
CheckpointSelection = Literal["last", "training", "validation"]
# limitation L8.2, ADR-129, api v1.45: which checkpoints a rule may pick from
CheckpointSchedule = Literal["all", "equal"]
# limitation L8.3, ADR-130, api v1.46: groups are sweeps, or a study's arms
CompareGrouping = Literal["sweep", "arm"]
# limitation L11.5, ADR-139, api v1.49: a hybrid's budgets count both stages, or the second alone
CompareStages = Literal["both", "second"]


class MethodCompareRequest(WireModel):
    """Body of ``POST /api/compare``: the runs to compare, the exam number the curves show, the
    budget currency on their x-axis and which checkpoint of each run goes in the table (``last``,
    the one chosen on the ``training`` track, or since api v1.37 the one chosen on the
    ``validation`` roads, which needs ``nd validate`` to have driven every checkpoint; a run that
    lacks them answers 400 naming the command). Since api v1.45 (limitation L8.2, ADR-129)
    ``schedule`` says which checkpoints the rule picks from: ``all`` examined ones, or the
    ``equal`` schedule's 10 per run (``experiment/compare.py``), the same number for every
    method. Since api v1.46 (limitation L8.3, ADR-130) ``group_by`` ``arm`` groups the runs of
    a study by arm (``<study>/<method>/<tag without -s<seed>>``; other runs keep their sweep),
    and ``reference`` names the group every difference is measured from (default: the first
    learning group; an unknown one answers 400). Since api v1.49 (limitation L11.5, ADR-139)
    ``stages`` ``both`` (the default) adds a hybrid's first-stage cost to every budget of its
    second run (environment steps, demonstration frames, teacher queries, and the selection steps
    its rule read), ``second`` shows the run's own part alone, as before."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True, extra="forbid")

    run_ids: list[str]
    metric: ExamMetric = "heldout_progress"
    budget: BudgetCurrency = "env_steps"
    selection: CheckpointSelection = "last"
    schedule: CheckpointSchedule = "all"
    group_by: CompareGrouping = "sweep"
    reference: str | None = None
    stages: CompareStages = "both"


class ExamStat(WireModel):
    """Median, Q1 and Q3 of one exam number across a group's seeds."""

    median: float
    q1: float
    q3: float


class ExamInterval(WireModel):
    """A 95 % bootstrap interval [low, high] (limitation L8.3)."""

    low: float
    high: float


class ExamIntervals(WireModel):
    """The 95 % bootstrap interval of each exam number's median across a group's seeds."""

    training_completion: ExamInterval
    training_progress: ExamInterval
    heldout_completion: ExamInterval
    heldout_progress: ExamInterval
    heldout_crash: ExamInterval


class GroupDifference(WireModel):
    """median(group) - median(reference) of the asked exam number, with its unpaired 95 %
    bootstrap interval; ``clear`` when the interval excludes 0 (limitation L8.3)."""

    group_id: str
    estimate: float
    low: float
    high: float
    clear: bool


class ExamTable(WireModel):
    """A group's exam numbers at the selected checkpoint of each seed (shares from 0 to 1)."""

    training_completion: ExamStat
    training_progress: ExamStat
    heldout_completion: ExamStat
    heldout_progress: ExamStat
    heldout_crash: ExamStat


class BudgetRow(WireModel):
    """Median, Q1 and Q3 across a group's seeds of every budget currency (task 8.2, ADR-070):
    environment steps, demonstration frames, teacher queries, training time (s) and units."""

    env_steps: ExamStat
    demo_frames: ExamStat
    teacher_queries: ExamStat
    wall_clock: ExamStat
    unit: ExamStat


class FirstStageRow(WireModel):
    """What a group's first stage had spent when it handed its networks over (api v1.49,
    limitation L11.5): median, Q1 and Q3 across the seeds (0 for a seed without one) of its
    environment steps, demonstration frames, teacher queries and the selection steps its rule
    read; ``runs`` = how many seeds have a first stage (a fine-tuned run's ``pretrained``, or a
    student whose dataset a trained network recorded)."""

    env_steps: ExamStat
    demo_frames: ExamStat
    teacher_queries: ExamStat
    selection_steps: ExamStat
    runs: int


class BudgetTable(WireModel):
    """A group's budget table (api v1.28, task 8.2, ADR-070): ``run`` = each run's whole run (its
    last metrics line), ``checkpoint`` = at the checkpoint it reports; ``selection_steps`` = the
    car-steps of the training-track exam drives the ``training`` rule read (every examined
    checkpoint), null under the ``last`` rule and for a baseline; ``unspent`` = the currencies no
    seed spent at all in its whole run. Since api v1.49 (limitation L11.5) ``first_stage`` is
    the first stage's own line (null when no seed has one); under ``stages`` ``both`` it is
    already included in ``run``, ``checkpoint`` and ``selection_steps``."""

    run: BudgetRow
    checkpoint: BudgetRow
    selection_steps: ExamStat | None
    unspent: list[BudgetCurrency]
    first_stage: FirstStageRow | None


class MethodCompareGroup(WireModel):
    """One group (a sweep, or a single run) in ``POST /api/compare``.

    ``units[i]``: the checkpoint run ``run_ids[i]`` contributes to ``table``; ``seed_values[i]``:
    that checkpoint's value of the asked exam number (the exam strip's dots). ``final_budget[i]``:
    its budget, in the asked currency, at its last examined checkpoint. ``curve_*``: the step-hold
    curve (``experiment/compare.py``), empty for a baseline and for a group whose seeds were never
    all examined at one budget; ``flat`` when it is the single point 0 (a currency the method does
    not spend).
    """

    group_id: str
    method: str
    baseline: bool
    run_ids: list[str]
    seeds: list[int | None]
    units: list[int]
    seed_values: list[float]
    table: ExamTable
    final_budget: list[float]
    curve_x: list[float]
    curve_median: list[float]
    curve_q1: list[float]
    curve_q3: list[float]
    flat: bool
    budget: BudgetTable
    # api v1.45 (limitation L8.2): how many checkpoints each run's rule picked from
    chances: list[int]
    # api v1.46 (limitation L8.3): the study all its runs share (else null), and each median's
    # 95 % bootstrap interval across the seeds
    study: str | None
    ci: ExamIntervals
    # api v1.48 (limitation L10.1b, ADR-134): for each run, its unit in ``units`` when that
    # checkpoint has a noisy card (an RL policy's exam driven with its noise), else null; and the
    # noisy cards' table across those runs (null when none has one). No rule reads it.
    noisy_units: list[int | None]
    noisy_table: ExamTable | None


class NativeGroup(WireModel):
    """One group's own training metric per unit (``stats.curve_bands``; null = +infinity, where a
    run diverged), like a ``CompareGroup``."""

    group_id: str
    run_ids: list[str]
    unit: list[int]
    median: list[float | None]
    q1: list[float | None]
    q3: list[float | None]
    n_present: list[int]
    n_finite: list[int]
    n_diverged: int


class NativePanel(WireModel):
    """The groups that share a method, a native metric and (for fitness) a fitness formula.

    ``objective`` "return" (higher is better: an RL method's mean return per update) was added in
    api v1.32 (task 10.7b, ADR-085)."""

    method: str
    metric: str
    objective: Literal["loss", "fitness", "return"]
    formula: str | None
    groups: list[NativeGroup]


class MethodCompareResponse(WireModel):
    """Answer to ``POST /api/compare`` (api v1.27, task 8.1, ADR-069): groups in the order their
    first run was asked for, the native panels, and ``skipped``, the runs without exam cards."""

    metric: ExamMetric
    budget: BudgetCurrency
    selection: CheckpointSelection
    schedule: CheckpointSchedule  # api v1.45
    group_by: CompareGrouping  # api v1.46
    stages: CompareStages  # api v1.49
    reference: str | None  # the group the differences are measured from (null: no learner)
    differences: list[GroupDifference]  # every other group, in group order
    exam_version: int
    groups: list[MethodCompareGroup]
    panels: list[NativePanel]
    skipped: list[str]


# ── demonstration datasets (api v1.15, task 6.2, ADR-045) ──────────────────────────────────────


class DatasetSummary(WireModel):
    """One entry of ``GET /api/datasets``: a dataset folder's headline from its ``meta.json``.

    ``finished`` is how many of the ``episodes`` ended by completing their laps; ``straight_share``
    is q, the share of frames with |steer| < 0.1.
    """

    dataset_id: str
    teacher: str
    tag: str
    track: str  # the first road (the only one of a dataset v1)
    tracks: list[str]  # every road (api v1.36, limitation L5.1b)
    created_at: str
    demo_frames: int
    episodes: int
    finished: int
    straight_share: float


class DatasetListResponse(WireModel):
    """Answer to ``GET /api/datasets``: every readable dataset folder, newest first."""

    datasets: list[DatasetSummary]


class DatasetHistogram(WireModel):
    """One quantity's histogram (``experiment/dataset_view.py``).

    ``edges`` are the B + 1 bin edges from ``lo`` to ``hi`` (6 decimals); ``counts[b]`` is the
    number of frames in [edges[b], edges[b + 1]) (the last bin includes ``hi``), so the counts add
    up to the dataset's frames. ``min`` and ``max`` are the smallest and largest value (null for
    an empty dataset) and ``covered`` = (max − min) / (hi − lo), the share of the range reached.
    ``dense`` (api v1.16, ADR-046) is the dense coverage d ≤ ``covered``: the summed length of the
    bins holding at least ``dense_threshold`` = τ·F frames (τ = 1 %), each clipped to [min, max],
    divided by (hi − lo).
    """

    name: str
    lo: float
    hi: float
    edges: list[float]
    counts: list[int]
    min: float | None
    max: float | None
    covered: float
    dense: float
    dense_threshold: float


class DatasetMap(WireModel):
    """Every ``stride``-th frame of a dataset driven on the map's road, for the track map: its
    position (metres, 2 decimals), its steer and throttle label (4 decimals) and its episode
    number."""

    stride: int
    x: list[float]
    y: list[float]
    steer: list[float]
    throttle: list[float]
    episode: list[int]


class DatasetDetail(WireModel):
    """Answer to ``GET /api/datasets/{id}``: the metadata as stored, the 2 label histograms
    (steer, throttle), the 7 observation histograms (observation v1 order) and the map.

    Since api v1.36 (limitation L5.1b, ADR-108): ``tracks``, the dataset's roads; ``map_track``,
    the road the map shows (``?track=<road>``, the first road without it), whose frames alone
    are on the map; ``map_geometry``, that road to draw it on (null when its file is not under
    ``tracks/``)."""

    dataset_id: str
    meta: dict[str, Any]
    labels: list[DatasetHistogram]
    observations: list[DatasetHistogram]
    map: DatasetMap
    tracks: list[str]
    map_track: str
    map_geometry: TrackGeometry | None


class EvolutionView(WireModel):
    """Answer to ``GET /api/runs/{id}/evolution`` (api v1.23, task 7.7, ADR-058): a GA run's
    evolution charts, computed by ``experiment/evolution_view.py``. Entry g of every list is
    generation ``unit[g]``; numbers keep 6 significant digits.

    ``population`` is N and ``elite`` E (from the run's config). ``best``, ``q3``, ``median``,
    ``mean``, ``q1`` and ``worst`` summarise the generation's N fitness values (quartiles by
    linear interpolation); ``best_so_far`` is the GA's own best fitness up to that generation;
    ``zero`` the networks at exactly 0; ``diversity`` D, the mean pairwise genome distance, as
    the GA stored it; ``finished_share`` the share of the N x S drives that finished and
    ``finishers`` the networks that finished all S starts (null where a line lacks them);
    ``champion`` the row of the generation's best network. ``edges`` are the B + 1 band edges
    (width ``band_width``, shared by every generation); ``counts[g][k]`` the networks of
    generation ``unit[g]`` with edges[k] <= F < edges[k + 1], adding up to N per generation.

    Since api v1.24 (task 7.7 follow-up, ADR-059): ``start`` is the start (0 to S - 1) the
    statistics, ``best_so_far``, ``zero`` and ``counts`` describe, f on that start instead of F
    (null: every start); ``n_starts`` is S when every generation saved its per-start results
    (null for runs trained before); ``start_finish_share[g][k]`` the share of generation
    ``unit[g]`` that finished start k and ``start_mean[g][k]`` its mean f there (null without
    per-start results). ``diversity``, ``finished_share`` and ``finishers`` stay for every start.

    Since api v1.47 (limitation L9.6, ADR-132) also for ES and NEAT runs, from the population line
    each stores. ES: N is the nudged networks θ + σε of a generation, ``elite`` 0, ``champion``
    the best nudge's row and ``best_so_far`` the best centre's fitness so far (the centre itself is
    not among the N). NEAT: ``elite`` the most genomes any generation passed on unchanged. Neither
    has per-start results, so ``n_starts`` is null.
    """

    run_id: str
    population: int
    elite: int
    unit: list[int]
    best_so_far: list[float]
    best: list[float]
    q3: list[float]
    median: list[float]
    mean: list[float]
    q1: list[float]
    worst: list[float]
    zero: list[int]
    diversity: list[float | None]
    finished_share: list[float | None]
    finishers: list[int | None]
    champion: list[int]
    band_width: float
    edges: list[float]
    counts: list[list[int]]
    start: int | None = None
    n_starts: int | None = None
    start_finish_share: list[list[float]] | None = None
    start_mean: list[list[float]] | None = None


class GenerationStarts(WireModel):
    """Answer to ``GET /api/runs/{id}/generations/{g}/starts`` (api v1.24, task 7.7 follow-up,
    ADR-059): how every network of one GA generation drove from every evaluation start.

    ``order`` lists the rows (networks) best first by F, the GA's own ranking (ties to the lower
    row); row i of every (N, S) list is network i: ``start_fitness`` f_ik, ``status`` how the drive
    ended (crashed, finished, stalled or timeout), ``progress`` the share of the target distance
    covered, ``finish_time`` seconds to the finish (null where it did not finish). ``fitness`` is
    F (N,); ``finish_share`` and ``start_mean`` (S,) each start's finished share and mean f;
    ``start_fraction`` and ``start_lateral_m`` (S,) where start k is, as a share of the lap from
    the start line and metres to the left of the centre line. Numbers keep 6 significant digits.
    ``start_roads`` (api v1.38, limitation L5.1d) is the road of each start for a run trained on
    several roads (start k on road k mod K), null for a run on one road.
    """

    run_id: str
    unit: int
    population: int
    n_starts: int
    elite: list[int]
    champion: int
    start_fraction: list[float]
    start_lateral_m: list[float]
    start_roads: list[str] | None = None
    fitness: list[float]
    order: list[int]
    start_fitness: list[list[float]]
    status: list[list[str]]
    progress: list[list[float]]
    finish_time: list[list[float | None]]
    finish_share: list[float]
    start_mean: list[float]


class AncestryStepView(WireModel):
    """One network on a line of descent (api v1.25, task 7.8, ADR-060): generation ``unit``,
    ``row``, its fitness F and ``rank`` (0 = best), ``origin`` ("random", "elite", "child",
    "unknown" or, since api v1.34 (task 11.2), "pretrained": generation 1 of a run that starts
    from a trained network), ``parents`` (rows of the previous generation), ``crossed`` (children
    only), ``main_parent`` (the next step's row; null at the end), the genes taken from the main
    and the other parent, the number of mutated genes (a pretrained row: the genes nudged away
    from the pretrained network), and ``distance`` from the main parent's genome."""

    unit: int
    row: int
    fitness: float
    rank: int
    origin: Literal["random", "pretrained", "elite", "child", "unknown"]
    parents: list[int]
    crossed: bool | None
    main_parent: int | None
    from_main: int | None
    from_other: int | None
    mutated: int | None
    distance: float | None


class Ancestry(WireModel):
    """Answer to ``GET /api/runs/{id}/generations/{g}/ancestry?row=r`` (api v1.25, task 7.8,
    ADR-060): the line of descent of row ``row`` of generation ``unit`` (default its champion),
    through each network's main parent (the parent that gave more genes, a on a tie) back to
    generation 1. ``steps`` run from generation ``unit`` backwards. Numbers keep 6 significant
    digits."""

    run_id: str
    unit: int
    row: int
    n_genes: int
    steps: list[AncestryStepView]


class MutationView(WireModel):
    """Answer to ``GET /api/runs/{id}/generations/{g}/rows/{r}/mutation`` (api v1.25, task 7.8,
    ADR-060): what made network ``row`` of generation ``unit`` differ from its parents.

    ``weight_delta[l][j][i]`` = the mutation nudge of W_l[j, i] (child minus the value it
    inherited from the parent that gene came from; 0 when not mutated), ``bias_delta`` likewise;
    ``max_abs_delta`` = D, the largest |nudge|; ``weight_change`` = nudge / D (between -1 and 1;
    the same shape as a checkpoint diff, so the diagram draws it the same way).
    ``weight_mutated`` / ``bias_mutated`` mark the mutated genes, ``weight_from_other`` /
    ``bias_from_other`` the genes taken from the other parent. ``parents_fitness`` and
    ``parents_rank`` follow ``parents``; ``fitness`` and ``rank`` are the network's own.
    """

    run_id: str
    unit: int
    row: int
    origin: Literal["elite", "child"]
    parents: list[int]
    parents_fitness: list[float]
    parents_rank: list[int]
    crossed: bool | None
    main_parent: int
    other_parent: int | None
    fitness: float
    rank: int
    n_genes: int
    n_mutated: int
    n_from_other: int
    layer_sizes: list[int]
    weight_delta: list[list[list[float]]]
    bias_delta: list[list[float]]
    max_abs_delta: float
    weight_change: list[list[list[float]]]
    bias_change: list[list[float]]
    weight_mutated: list[list[list[bool]]]
    bias_mutated: list[list[bool]]
    weight_from_other: list[list[list[bool]]]
    bias_from_other: list[list[bool]]


WIRE_MODELS: tuple[type[WireModel], ...] = (
    HealthResponse,
    HelloMessage,
    TrackInfo,
    TrackListResponse,
    TrackGeometry,
    LoadScenario,
    Play,
    Pause,
    Step,
    Reset,
    SetSpeed,
    SelectCar,
    KeyState,
    SetParam,
    RecordStart,
    RecordStop,
    SaveDrive,
    ScenarioMessage,
    CarColumns,
    NeuronReadout,
    NetworkMessage,
    NetworkTrace,
    OutputReceipt,
    Explanation,
    DagNetworkMessage,
    DagNetworkTrace,
    DagOutputReceipt,
    DagExplanation,
    GhostPaths,
    ExplanationMessage,
    WhatIf,
    InspectStep,
    TrailPoints,
    MomentMessage,
    SelectedCar,
    ActivationCurves,
    FrameMessage,
    EpisodeEndMessage,
    RecordingMessage,
    DatasetSavedMessage,
    ErrorMessage,
    RunSummary,
    RunListResponse,
    RunDetail,
    RunMetrics,
    CompareRun,
    CompareGroup,
    CompareResponse,
    MethodCompareRequest,
    MethodCompareResponse,
    CheckpointList,
    CheckpointNetwork,
    ToyCheckpointResponse,
    ConfigInfo,
    ConfigListResponse,
    LaunchRequest,
    LaunchResponse,
    StopResponse,
    WatchRun,
    RunStatusMessage,
    RunMetricsMessage,
    CheckpointMessage,
    ExamHeadline,
    ExamDoneMessage,
    CheckpointRef,
    CheckpointDiff,
    DagCheckpointDiff,
    ExamCardResponse,
    DatasetSummary,
    DatasetListResponse,
    DatasetHistogram,
    DatasetMap,
    DatasetDetail,
    EvolutionView,
    GenerationStarts,
    AncestryStepView,
    Ancestry,
    MutationView,
)
