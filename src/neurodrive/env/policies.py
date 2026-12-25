"""Policies: functions from what a car sees to what it does (ARCHITECTURE §6.10).

A *policy* maps the observations of N cars, shape (N, 7), to their actions, shape (N, 2):
column 0 is ``steer`` and column 1 is ``throttle``, both in [-1, 1] (positive steer turns right,
positive throttle accelerates). The world clips anything outside that range.

Here live the simple hand-made policies of Phase 1 and the network-driven ones (a neuron, an MLP
shared by all cars, a population with one network per car, and since task 9B.4a the same two for
feed-forward networks of any shape, ``DagPolicy`` and ``DagPopulationPolicy``, which drive NEAT's
networks); this is the one place in ``env`` allowed to adapt ``core`` networks into policies.
``network_policy`` picks the right one for a checkpoint of either kind.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from neurodrive.core.activations import ACTIVATIONS
from neurodrive.core.neuron import Neuron
from neurodrive.core.nn.dag import DagNetwork, DagPopulation, DagTrace, dag_forward
from neurodrive.core.nn.forward import ForwardTrace, forward
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.population import Population
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.env.car import ACTION_SIZE
from neurodrive.env.sensors import OBSERVATION_SIZE

Array = NDArray[np.float64]


@runtime_checkable
class Policy(Protocol):
    """Anything with an ``act`` method from (N, 7) observations to (N, 2) actions."""

    def act(self, observations: Array) -> Array:
        """Return the actions (steer, throttle) for every car, shape (N, 2)."""
        ...


def _check_observations(observations: Array) -> Array:
    obs = np.asarray(observations, dtype=np.float64)
    if obs.ndim != 2 or obs.shape[1] != OBSERVATION_SIZE:
        raise ValueError(f"observations must have shape (N, {OBSERVATION_SIZE}), got {obs.shape}")
    return obs


def _clip_action(steer: float, throttle: float) -> tuple[float, float]:
    if not (np.isfinite(steer) and np.isfinite(throttle)):
        raise ValueError("steer and throttle must be finite numbers")
    return float(np.clip(steer, -1.0, 1.0)), float(np.clip(throttle, -1.0, 1.0))


class ConstantPolicy:
    """Gives every car the same fixed action, whatever it sees."""

    def __init__(self, steer: float = 0.0, throttle: float = 0.0) -> None:
        self.steer, self.throttle = _clip_action(steer, throttle)

    def act(self, observations: Array) -> Array:
        obs = _check_observations(observations)
        return np.tile([self.steer, self.throttle], (len(obs), 1))


STEERING_MODES = ("plain", "smooth")
SMOOTH_STEER_RATE = 0.1  # per step: 3 a second at 30 steps a second (limitation L6.6, ADR-125)


class KeyboardPolicy:
    """A human driver: holds the current key-driven steer and throttle and gives it to every car.

    A caller (the live session, when keyboard commands arrive from the browser) sets the values
    with :meth:`set_input`. It starts with no keys pressed: steer 0 and throttle 0.

    Two steering modes (limitation L6.6, ADR-125). ``"plain"``: the steering the car gets is the
    key direction itself, -1, 0 or +1, as before. ``"smooth"``: the key direction d is only where
    the wheel is heading; at every step the wheel w moves toward d by at most ``rate`` and never
    past it, w <- w + clip(d - w, -rate, +rate), and the car gets w. Worked example with
    rate 0.1, w = 0: three steps of d = +1 give w = 0.1, 0.2, 0.3; then d = 0 gives 0.2, 0.1, 0.0
    and it stays at 0. A swing from +1 to -1 takes 20 steps. The throttle is never smoothed.
    """

    def __init__(self, steering: str = "plain", rate: float = SMOOTH_STEER_RATE) -> None:
        if steering not in STEERING_MODES:
            raise ValueError(f"steering must be one of {STEERING_MODES}, got {steering!r}")
        if not 0.0 < rate <= 1.0:
            raise ValueError(f"rate must be in (0, 1], got {rate}")
        self.steering, self.rate = steering, float(rate)
        self.steer = 0.0  # the key direction last set
        self.throttle = 0.0
        self.wheel = 0.0  # the smooth wheel's angle; unused in plain mode

    def set_input(self, steer: float, throttle: float) -> None:
        """Set the current steer and throttle, each clipped to [-1, 1]."""
        self.steer, self.throttle = _clip_action(steer, throttle)

    def reset(self) -> None:
        """A new drive: the wheel is straight again (the keys held stay as they are)."""
        self.wheel = 0.0

    def act(self, observations: Array) -> Array:
        obs = _check_observations(observations)
        if self.steering == "smooth":
            step = float(np.clip(self.steer - self.wheel, -self.rate, self.rate))
            self.wheel = float(np.clip(self.wheel + step, -1.0, 1.0))
            steer = self.wheel
        else:
            steer = self.steer
        return np.tile([steer, self.throttle], (len(obs), 1))


PARAM_LIMIT = 30.0  # weights and bias are limited to +-30 (a sanity bound, far above useful values)
NEURON_INPUTS = (0, 4)  # observation entries the neuron reads: far-left and far-right rays
PARAM_NAMES = ("w_left", "w_right", "bias", "throttle", "activation")


@dataclass(frozen=True)
class NeuronReadout:
    """What one car's neuron saw and computed in one step (for display).

    ``inputs`` are the readings x_left and x_right in [0, 1]; ``contributions`` are weight times
    input for each; ``z`` is their total plus the bias; ``output`` is the activation of ``z``.
    """

    inputs: tuple[float, float]
    input_rays: tuple[int, int]
    weights: tuple[float, float]
    bias: float
    contributions: tuple[float, float]
    z: float
    output: float
    activation: str
    throttle: float


class NeuronPolicy:
    """The Phase 1 driver: one neuron steers, the throttle is fixed.

    For every car, with d_left and d_right the far-left (+60 degrees) and far-right (-60 degrees)
    ray readings from the observation (entries 0 and 4):

        z     = w_left * d_left + w_right * d_right + bias      (the weighted sum)
        steer = f(z)                                              (f is the activation)
        throttle = a fixed number

    Positive steer turns right. All cars share the one neuron. It starts with every weight and
    the bias at 0, so the car drives straight until the weights are changed. A wall close on the
    left (small d_left) calls for a right turn, so a useful w_left is negative and w_right positive.
    """

    def __init__(
        self,
        weights: tuple[float, float] = (0.0, 0.0),
        bias: float = 0.0,
        activation: str = "tanh",
        throttle: float = 0.15,
    ) -> None:
        self.neuron = Neuron(weights, bias, activation)
        self.throttle = _clip_action(0.0, throttle)[1]

    def act(self, observations: Array) -> Array:
        obs = _check_observations(observations)
        steer = self.neuron.forward(obs[:, NEURON_INPUTS])
        return np.column_stack([steer, np.full(len(obs), self.throttle)])

    def set_param(self, name: str, value: float | str) -> None:
        """Change one parameter: ``w_left``, ``w_right``, ``bias``, ``throttle`` or ``activation``.

        Numbers must be finite; weights and bias are limited to +-30 and the throttle to [-1, 1].
        ``activation`` takes the name of one of the four activation functions. Raises
        ``ValueError`` for anything else and then changes nothing.
        """
        if name == "activation":
            if not isinstance(value, str) or value not in ACTIVATIONS:
                raise ValueError(f"activation must be one of {', '.join(sorted(ACTIVATIONS))}")
            self.neuron = Neuron(self.neuron.weights, self.neuron.bias, value)
            return
        if name not in PARAM_NAMES:
            raise ValueError(f"unknown parameter {name!r}; valid: {', '.join(PARAM_NAMES)}")
        if isinstance(value, str | bool) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        number = float(value)
        if name == "throttle":
            if not -1.0 <= number <= 1.0:
                raise ValueError("throttle must be between -1 and 1")
            self.throttle = number
            return
        if abs(number) > PARAM_LIMIT:
            raise ValueError(f"{name} must be between -{PARAM_LIMIT:g} and {PARAM_LIMIT:g}")
        weights = self.neuron.weights.copy()
        bias = self.neuron.bias
        if name == "w_left":
            weights[0] = number
        elif name == "w_right":
            weights[1] = number
        else:
            bias = number
        self.neuron = Neuron(weights, bias, self.neuron.activation)

    def readout(self, observation: Array) -> NeuronReadout:
        """The neuron's inputs, contributions, weighted sum and output for one car's observation.

        ``observation`` is that car's 7 numbers.
        """
        obs = np.asarray(observation, dtype=np.float64)
        if obs.shape != (OBSERVATION_SIZE,):
            raise ValueError(f"observation must have shape ({OBSERVATION_SIZE},), got {obs.shape}")
        x = obs[list(NEURON_INPUTS)]
        z, a = self.neuron.forward_with_sum(x)
        w = self.neuron.weights
        return NeuronReadout(
            inputs=(float(x[0]), float(x[1])),
            input_rays=NEURON_INPUTS,
            weights=(float(w[0]), float(w[1])),
            bias=self.neuron.bias,
            contributions=(float(w[0] * x[0]), float(w[1] * x[1])),
            z=float(z),
            output=float(a),
            activation=self.neuron.activation,
            throttle=self.throttle,
        )


def _check_spec(spec: NetworkSpec) -> None:
    """A driving network reads the 7-number observation and writes the 2-number action."""
    if spec.n_inputs != OBSERVATION_SIZE or spec.n_outputs != ACTION_SIZE:
        raise ValueError(
            f"a driving network needs {OBSERVATION_SIZE} inputs and {ACTION_SIZE} outputs, "
            f"got layer sizes {spec.layer_sizes}"
        )


def _check_car(car: int, n_cars: int | None) -> None:
    """Raise ``IndexError`` unless ``0 <= car < n_cars`` (``n_cars`` None: only ``car >= 0``)."""
    if car < 0 or (n_cars is not None and car >= n_cars):
        raise IndexError(f"car {car} out of range for {n_cars} cars")


def _car_trace(trace: ForwardTrace, index: int) -> ForwardTrace:
    """One car's slice (row ``index``) of a trace that holds every car."""
    _check_car(index, trace.activations[0].shape[0])
    return ForwardTrace(
        [a[index].copy() for a in trace.activations],
        [z[index].copy() for z in trace.weighted_sums],
    )


class MLPPolicy:
    """One multilayer network that drives every car (all cars share the same brain).

    For observations ``o`` of shape (N, 7), the actions are the network's output, shape (N, 2):
    column 0 is steer and column 1 is throttle. The network is the one passed in (not copied), so
    changing its weights changes the driving. ``last_trace`` is the full :class:`ForwardTrace` of
    the latest :meth:`act` call (every car, shape (N, width) per entry), and :meth:`trace_for`
    cuts out one car's trace for the Network view. Both are ``None`` until the first call.
    """

    def __init__(self, network: Network) -> None:
        _check_spec(network.spec)
        self.network = network
        self.last_trace: ForwardTrace | None = None

    def act(self, observations: Array) -> Array:
        obs = _check_observations(observations)
        self.last_trace = forward(self.network, obs)
        return self.last_trace.output

    def trace_for(self, car: int) -> ForwardTrace:
        """The latest forward trace of car ``car`` (shape (width,) per entry)."""
        if self.last_trace is None:
            raise RuntimeError("no trace yet: call act() first")
        return _car_trace(self.last_trace, car)

    def network_of(self, car: int) -> Network:
        """The network that drives car ``car`` (the one shared network)."""
        _check_car(car, None)
        return self.network

    def trace_of(self, observations: Array, car: int) -> ForwardTrace:
        """Forward trace of car ``car`` on its row of ``observations`` (shape (N, 7)), computed
        now and without touching ``last_trace``: for displaying the *current* state, whereas
        ``trace_for`` belongs to the last :meth:`act` call (the step before)."""
        obs = _check_observations(observations)
        _check_car(car, len(obs))
        return forward(self.network, obs[car])


class PopulationPolicy:
    """A different network for every car: car i is driven by member i of the population.

    ``observations`` must have exactly one row per member, so the number of cars equals the
    population size. Row i goes through network i only. Traces work as in :class:`MLPPolicy`.
    """

    def __init__(self, population: Population) -> None:
        _check_spec(population.spec)
        self.population = population
        self.last_trace: ForwardTrace | None = None

    def act(self, observations: Array) -> Array:
        obs = _check_observations(observations)
        if len(obs) != self.population.size:
            raise ValueError(
                f"the population has {self.population.size} networks but got {len(obs)} cars"
            )
        self.last_trace = self.population.forward(obs)
        return self.last_trace.output

    def trace_for(self, car: int) -> ForwardTrace:
        """The latest forward trace of car ``car`` (shape (width,) per entry)."""
        if self.last_trace is None:
            raise RuntimeError("no trace yet: call act() first")
        return _car_trace(self.last_trace, car)

    def network_of(self, car: int) -> Network:
        """Member ``car`` of the population, as a stand-alone network (a copy)."""
        return self.population.network(car)

    def trace_of(self, observations: Array, car: int) -> ForwardTrace:
        """Forward trace of car ``car``'s own network on its row of ``observations`` (N, 7).

        Computed now and without touching ``last_trace`` (see :meth:`MLPPolicy.trace_of`).
        """
        obs = _check_observations(observations)
        _check_car(car, len(obs))
        return forward(self.population.network(car), obs[car])


# ------------------------------------------------------------- DAG networks (task 9B.4a)


def _check_dag(n_inputs: int, n_outputs: int) -> None:
    """A driving DAG network reads the 7-number observation and writes the 2-number action."""
    if n_inputs != OBSERVATION_SIZE or n_outputs != ACTION_SIZE:
        raise ValueError(
            f"a driving network needs {OBSERVATION_SIZE} inputs and {ACTION_SIZE} outputs, "
            f"got {n_inputs} inputs and {n_outputs} outputs"
        )


def _dag_car_trace(trace: DagTrace, index: int) -> DagTrace:
    """One car's slice (row ``index``) of a DAG trace that holds every car."""
    _check_car(index, trace.values.shape[0])
    return DagTrace(
        trace.node_ids,
        trace.n_inputs,
        trace.n_outputs,
        trace.values[index].copy(),
        trace.weighted_sums[index].copy(),
    )


class DagPolicy:
    """One feed-forward network of any shape (``core.nn.dag.DagNetwork``, e.g. a NEAT checkpoint)
    that drives every car, like :class:`MLPPolicy` for a layered network.

    The actions are the network's output for each car's observation (``dag_forward``): column 0
    steer, column 1 throttle. A network gives the same numbers for a car whether it drives alone
    or among others (ADR-077), so a checkpoint drives in the exam exactly as it did in training.
    ``last_trace`` is the :class:`DagTrace` of the latest :meth:`act` call (every car).
    """

    def __init__(self, network: DagNetwork) -> None:
        if not isinstance(network, DagNetwork):
            raise TypeError("a DagPolicy needs a DagNetwork")
        _check_dag(network.n_inputs, network.n_outputs)
        self.network = network
        self.last_trace: DagTrace | None = None

    def act(self, observations: Array) -> Array:
        obs = _check_observations(observations)
        self.last_trace = dag_forward(self.network, obs)
        return self.last_trace.output

    def trace_for(self, car: int) -> DagTrace:
        """The latest trace of car ``car`` (1-D arrays)."""
        if self.last_trace is None:
            raise RuntimeError("no trace yet: call act() first")
        return _dag_car_trace(self.last_trace, car)

    def network_of(self, car: int) -> DagNetwork:
        """The network that drives car ``car`` (the one shared network)."""
        _check_car(car, None)
        return self.network

    def trace_of(self, observations: Array, car: int) -> DagTrace:
        """The trace of car ``car`` on its row of ``observations`` (N, 7), computed now."""
        obs = _check_observations(observations)
        _check_car(car, len(obs))
        return dag_forward(self.network, obs[car])


class DagPopulationPolicy:
    """A different DAG network for every car: car i is driven by network i of ``population``
    (``core.nn.dag.DagPopulation``), like :class:`PopulationPolicy` for layered networks. A NEAT
    generation drives this way: one pass per step for every car, whatever each network's shape."""

    def __init__(self, population: DagPopulation) -> None:
        if not isinstance(population, DagPopulation):
            raise TypeError("a DagPopulationPolicy needs a DagPopulation")
        _check_dag(population.n_inputs, population.n_outputs)
        self.population = population

    def act(self, observations: Array) -> Array:
        obs = _check_observations(observations)
        if len(obs) != self.population.size:
            raise ValueError(
                f"the population has {self.population.size} networks but got {len(obs)} cars"
            )
        return self.population.predict(obs)

    def network_of(self, car: int) -> DagNetwork:
        """Network ``car`` of the population."""
        _check_car(car, self.population.size)
        return self.population.networks[car]

    def trace_of(self, observations: Array, car: int) -> DagTrace:
        """The trace of car ``car``'s own network on its row of ``observations`` (N, 7)."""
        obs = _check_observations(observations)
        _check_car(car, len(obs))
        return dag_forward(self.network_of(car), obs[car])


def network_policy(network: Network | DagNetwork) -> "MLPPolicy | DagPolicy":
    """The policy that drives every car with ``network``: :class:`MLPPolicy` for a layered
    network, :class:`DagPolicy` for a DAG network (a NEAT checkpoint). Raises ``ValueError`` for
    a network that does not drive (not 7 inputs and 2 outputs), ``TypeError`` for anything else.
    """
    if isinstance(network, DagNetwork):
        return DagPolicy(network)
    if isinstance(network, Network):
        return MLPPolicy(network)
    raise TypeError(f"no driving policy for a {type(network).__name__}")
