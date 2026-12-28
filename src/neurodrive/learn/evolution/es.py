"""Evolution Strategies (task 9A.1, ADR-073): a gradient estimated from fitness alone.

The GA (Phase 7) keeps a population of separate networks and breeds the fittest. ES keeps a
single network, the *centre* θ (a vector of P parameters, the genome of ``genome.py``), and asks
one question every generation: in which direction should θ move so that fitness goes up? Driving
gives no formula for that (there is no chain rule through a crash), so ES answers it by
experiment: nudge θ in many random directions, drive every nudged network, and average the
directions, each weighted by the fitness it led to. Then it takes a step that way.

Symbols: F(x) the fitness of a network with parameters x (fitness v2 on the training-track
starts, as for random search and the GA); σ (sigma) the noise scale, the size of a nudge; ε a
vector of P independent standard-normal numbers; N the nudged networks per generation (the
population); m = N / 2 the antithetic pairs; η the learning rate.

**The smoothed fitness and its gradient.** ES climbs J(θ) = the mean of F(θ + σε) over all ε,
the fitness of the fuzzy cloud of networks around θ (the *search distribution*). Its gradient
needs only fitness values, never ∂F/∂x:

    ∇J(θ) = (1 / σ) · mean of [F(θ + σε) · ε]

**The estimate.** With N nudged networks x_i = θ + σ ε_i and a weight u_i for each:

    ĝ = (1 / (N σ)) · Σ_i u_i ε_i

where u_i = F(x_i) (*raw*, whose mean over many draws is exactly ∇J) or the *centered rank*
(*fitness shaping*): the network at place r from the worst (r = 0) of N gets
u = r / (N − 1) − 0.5, so the worst gets −0.5 and the best +0.5; tied networks share the mean of
their places. Only the order of the drives then counts, so one lucky drive cannot dominate a step
and the step does not depend on the scale of the fitness.

**Antithetic (mirrored) sampling.** The nudges come in pairs, ε_{2k} = +e_k and
ε_{2k+1} = −e_k: pair k adds (u_{2k} − u_{2k+1}) e_k, so whatever both mirrors share (the
centre's own fitness, a constant added to every score) cancels, and equally fit mirrors add
nothing.

**The step.** Gradient *ascent* with an optimizer of ``core/optim`` (Adam by default): optimizers
minimise, so they are given −ĝ. Adam's first steps move every parameter by about η towards the
sign of ĝ, whatever ĝ's length, which suits an estimate whose overall size is not trustworthy.

A quadratic shows that the estimate is right: for F(x) = −|x|², J(θ) = −|θ|² − σ²P, so the
smoothed fitness has the true gradient −2θ, and the raw estimate's mean must equal it.

Worked example (P = 2, F(x) = −(x₁² + x₂²), θ = (1, 2), σ = 0.5, pairs e₁ = (1, 1),
e₂ = (1, −1); the true gradient is (−2, −4)). The four nudged networks (1.5, 2.5), (0.5, 1.5),
(1.5, 1.5), (0.5, 2.5) score −8.5, −2.5, −4.5, −6.5. Raw: ĝ = ½ · [(−8.5 + 2.5)(1, 1) +
(−4.5 + 6.5)(1, −1)] = (−2, −4). Centered ranks u = (−0.5, 0.5, 1/6, −1/6) give ĝ = (−1/3, −2/3),
the same direction at a sixth of the length. Adam with η = 0.1 then moves θ to (0.9, 1.9).

**One generation** (``ESLearner.train_unit``): draw the nudges ("noise" generator), drive the
centre and the N nudged networks in one batched world (``random_search.evaluate``; the centre
is row 0, its car-steps count in the budget), note the centre's fitness, weight the N nudges,
estimate ĝ, step θ. The checkpoint after unit g is the centre unit g scored (θ before its
update), so its training fitness is known: a one-generation lag (ADR-073, D2A).
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.core.nn.init import init_network
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.optim import make_optimizer
from neurodrive.core.optim.base import Optimizer
from neurodrive.core.rng import Rng, child_rng
from neurodrive.env.car import ACTION_SIZE
from neurodrive.env.disturb import DisturbRanges, draw_conditions
from neurodrive.env.sensors import OBSERVATION_SIZE
from neurodrive.env.world import Status
from neurodrive.learn.base import LearnerState, UnitResult, generator_state, set_generator_state
from neurodrive.learn.evolution.genome import networks_of
from neurodrive.learn.evolution.random_search import (
    Disturbance,
    Evaluation,
    RandomSearchSettings,
    Roads,
    evaluate,
    road_of_start,
    training_roads,
)

Array = NDArray[np.float64]

SHAPINGS = ("centered_ranks", "raw")

# The running averages an optimizer keeps between steps (core/optim), saved with the state.
_OPTIMIZER_BUFFERS = ("velocities", "square_averages", "first_moments", "second_moments")


def _positive(value: Any, name: str) -> None:
    """Check: a finite number above 0 (booleans are refused)."""
    if isinstance(value, bool) or not isinstance(value, int | float | np.number):
        raise ValueError(f"the {name} must be a number above 0, got {value!r}")
    if not np.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"the {name} must be a finite number above 0, got {value!r}")


@dataclass(frozen=True)
class ESSettings:
    """What an ES generation is, how it is scored and how θ moves.

    ``population`` is N, the nudged networks per generation (even with ``antithetic``);
    ``sigma`` the noise scale σ; ``shaping`` the weights u (``centered_ranks`` or ``raw``);
    ``optimizer`` a name from ``core.optim.OPTIMIZERS`` with ``learning_rate`` η and its other
    ``optimizer_settings``; ``start_fractions``, ``lateral_offsets``, ``target_laps`` and
    ``fitness_formula`` give the evaluation exactly as for random search and the GA. The defaults
    are ``configs/es.yaml``'s: N 50 and σ 0.05 as in task 9A.1, η 0.05 chosen by task 9A.2's
    pilot (ADR-074).

    Since limitation L9.4 (ADR-131), both off by default: ``rewind_after`` k (None: never) sends
    θ and the optimizer's memory back to the best centre's after k generations without a better
    centre (and k more after each rewind); ``examine_final`` adds a closing unit after the last
    one that scores the stepped θ alone, takes no step, and so makes it the last checkpoint.

    Since limitation L12.2 (ADR-147), off by default: ``disturb`` the ranges of the practice
    conditions. Each generation then draws one condition per start from the run's generator
    "disturb", the same for the centre and every nudge (``random_search.Disturbance``).
    """

    spec: NetworkSpec = field(default_factory=NetworkSpec)
    init_scheme: str = "xavier"
    population: int = 50
    sigma: float = 0.05
    antithetic: bool = True
    shaping: str = "centered_ranks"
    optimizer: str = "adam"
    learning_rate: float = 0.05
    optimizer_settings: dict[str, float] = field(default_factory=dict)
    start_fractions: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
    lateral_offsets: tuple[float, ...] = (0.0, 1.5)
    target_laps: int = 2
    fitness_formula: str = "time_bonus"
    rewind_after: int | None = None
    examine_final: bool = False
    disturb: DisturbRanges | None = None  # practice under change (limitation L12.2, ADR-147)

    def __post_init__(self) -> None:
        n = self.population
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 2:
            raise ValueError(f"the population must be a whole number of at least 2, got {n!r}")
        if not isinstance(self.antithetic, bool):
            raise ValueError(f"antithetic must be true or false, got {self.antithetic!r}")
        if self.antithetic and n % 2:
            raise ValueError(f"antithetic pairs need an even population, got {n}")
        _positive(self.sigma, "noise scale sigma")
        k = self.rewind_after
        if k is not None and (isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 1):
            raise ValueError(f"rewind_after must be a whole number >= 1 or None, got {k!r}")
        if not isinstance(self.examine_final, bool):
            raise ValueError(f"examine_final must be true or false, got {self.examine_final!r}")
        if self.shaping not in SHAPINGS:
            raise ValueError(
                f"unknown fitness shaping {self.shaping!r}; valid: {', '.join(SHAPINGS)}"
            )
        object.__setattr__(self, "optimizer_settings", dict(self.optimizer_settings))
        make_optimizer(self.optimizer, self.learning_rate, self.optimizer_settings)  # validates
        if (self.spec.n_inputs, self.spec.n_outputs) != (OBSERVATION_SIZE, ACTION_SIZE):
            raise ValueError(
                f"a driving network needs {OBSERVATION_SIZE} inputs and {ACTION_SIZE} outputs, "
                f"got {list(self.spec.layer_sizes)}"
            )
        self.evaluation()  # random search's settings check the starts and the target laps

    @property
    def starts_per_network(self) -> int:
        """S, the number of evaluation starts each network drives."""
        return len(self.start_fractions) * len(self.lateral_offsets)

    def evaluation(self) -> RandomSearchSettings:
        """The evaluation as random search's settings, for N + 1 networks: centre and nudges."""
        return RandomSearchSettings(
            spec=self.spec,
            init_scheme=self.init_scheme,
            candidates=self.population + 1,
            start_fractions=self.start_fractions,
            lateral_offsets=self.lateral_offsets,
            target_laps=self.target_laps,
            fitness_formula=self.fitness_formula,
        )


def draw_noise(rng: Rng, n: int, p: int, antithetic: bool = True) -> Array:
    """The signed nudge directions ε_i of one generation, a matrix (n, p).

    With ``antithetic``: m = n / 2 rows e_k are drawn (one ``standard_normal((m, p))`` call) and
    interleaved with their mirrors, so row 2k is +e_k and row 2k + 1 is −e_k. Without: n fresh
    rows. Raises ``ValueError`` for an odd n with antithetic pairs.
    """
    if antithetic:
        if n % 2:
            raise ValueError(f"antithetic pairs need an even number of nudges, got {n}")
        half = rng.standard_normal((n // 2, p))
        out = np.empty((n, p))
        out[0::2], out[1::2] = half, -half
        return out
    return rng.standard_normal((n, p))


def centered_ranks(fitness: ArrayLike) -> Array:
    """u_i = r_i / (N − 1) − 0.5, r_i the place of network i counting from the worst (0).

    Tied networks share the mean of the places they fill: with m_lt networks below F_i and m_le at
    or below it, they fill places m_lt … m_le − 1, mean (m_lt + m_le − 1) / 2. The values lie in
    [−0.5, 0.5] and sum to 0; a single network gets 0. Example: F = (−8.5, −2.5, −4.5, −6.5)
    gives places (0, 3, 2, 1) and u = (−0.5, 0.5, 0.1667, −0.1667).
    """
    f = np.asarray(fitness, dtype=np.float64)
    if f.ndim != 1 or f.size == 0:
        raise ValueError(f"fitness must be a non-empty 1-D array, got shape {f.shape}")
    if not np.isfinite(f).all():
        raise ValueError("fitness must be finite (no NaN or infinity)")
    if f.size == 1:
        return np.zeros(1)
    s = np.sort(f)
    m_lt = np.searchsorted(s, f, side="left")
    m_le = np.searchsorted(s, f, side="right")
    place = (m_lt + m_le - 1) / 2.0
    return place / (f.size - 1) - 0.5


def utilities(fitness: ArrayLike, shaping: str = "centered_ranks") -> Array:
    """The weights u_i of the gradient estimate: centered ranks, or the raw fitness itself."""
    if shaping == "centered_ranks":
        return centered_ranks(fitness)
    if shaping == "raw":
        f = np.asarray(fitness, dtype=np.float64)
        if f.ndim != 1 or not np.isfinite(f).all():
            raise ValueError("fitness must be a finite 1-D array")
        return f.copy()
    raise ValueError(f"unknown fitness shaping {shaping!r}; valid: {', '.join(SHAPINGS)}")


def es_gradient(weights: ArrayLike, noise: ArrayLike, sigma: float) -> Array:
    """ĝ = (1 / (N σ)) · Σ_i u_i ε_i: the nudges, weighted by u, averaged, divided by σ.

    ``weights`` (N,) are the u_i, ``noise`` (N, P) the signed ε_i. Example: u = (−0.5, 0.5, 1/6,
    −1/6), ε = (1, 1), (−1, −1), (1, −1), (−1, 1), σ = 0.5 give (−1/3, −2/3).
    """
    u = np.asarray(weights, dtype=np.float64)
    e = np.asarray(noise, dtype=np.float64)
    if e.ndim != 2 or u.shape != (e.shape[0],):
        raise ValueError(f"need N weights and an (N, P) noise matrix, got {u.shape} and {e.shape}")
    _positive(sigma, "noise scale sigma")
    return (u @ e) / (e.shape[0] * float(sigma))


def ascent_step(theta: ArrayLike, gradient: ArrayLike, optimizer: Optimizer) -> Array:
    """θ moved *up* the estimated gradient: the optimizer's step with gradient −ĝ (optimizers
    minimise). The optimizer keeps its memory (Adam's moments) between calls."""
    t = np.asarray(theta, dtype=np.float64)
    g = np.asarray(gradient, dtype=np.float64)
    if t.ndim != 1 or g.shape != t.shape:
        raise ValueError(
            f"theta and the gradient must be equal 1-D vectors, got {t.shape}, {g.shape}"
        )
    return optimizer.step([t], [-g])[0]


class ESLearner:
    """Evolution Strategies as a learner (learner v1, resumable; task 9A.1, ADR-073).

    One unit is one generation (see the module docstring). θ₀ is a Xavier network from the
    "init" child generator, the nudges come from the "noise" child generator. Before unit 1 the
    checkpoint is θ₀; after unit g it is the centre unit g scored.
    """

    name = "es"
    feedback_kind = "episode_score"

    def __init__(self, settings: ESSettings, track: Roads, rng: Rng) -> None:
        self.tracks = training_roads(track)  # one road or several (limitation L5.1a)
        road_of_start(settings.evaluation().starts_per_network, len(self.tracks))
        self.settings, self.track = settings, self.tracks[0]
        self.noise_rng = child_rng(rng, "noise")
        # practice under change only (L12.2): its own named child, so no other numbers change
        self.disturb_rng = child_rng(rng, "disturb") if settings.disturb is not None else None
        self.theta = init_network(
            settings.spec, child_rng(rng, "init"), settings.init_scheme
        ).flatten()
        self.centre = self.theta.copy()  # the checkpoint: the centre last scored (θ₀ before unit 1)
        self.optimizer = make_optimizer(
            settings.optimizer, settings.learning_rate, settings.optimizer_settings
        )
        self.centre_fitness: float | None = None
        self.best_fitness: float | None = None  # the best centre of every generation so far
        self.best_unit = 0
        self.units = 0
        # the rewind (limitation L9.4): the best centre and the optimizer's memory before its step
        self.best_theta: Array | None = None
        self.best_memory: dict[str, Any] | None = None
        self.last_rewind = 0
        self.rewinds = 0
        self.closed = False  # the closing unit has been scored (a resume must not score it twice)

    def _memory(self) -> dict[str, Any]:
        """A copy of the optimizer's memory: its buffers and its step count."""
        out: dict[str, Any] = {"t": getattr(self.optimizer, "t", None)}
        for name in _OPTIMIZER_BUFFERS:
            values = getattr(self.optimizer, name, None)
            if values is not None:
                out[name] = [np.array(v, dtype=np.float64) for v in values]
        return out

    def _set_memory(self, memory: dict[str, Any]) -> None:
        for name, values in memory.items():
            if name == "t":
                if values is not None:
                    self.optimizer.t = values
            else:
                setattr(self.optimizer, name, [np.array(v, dtype=np.float64) for v in values])

    def _disturbance(self) -> Disturbance | None:
        """This generation's practice conditions (limitation L12.2), or None when off."""
        ranges = self.settings.disturb
        if self.disturb_rng is None or ranges is None:
            return None
        conditions = draw_conditions(self.disturb_rng, self.settings.starts_per_network, ranges)
        return Disturbance(conditions, self.disturb_rng)

    def _evaluate(self, genomes: Array) -> Evaluation:
        """Score the rows of ``genomes`` on the evaluation starts, under this generation's practice
        conditions when they are on (L12.2); off, exactly the call made before."""
        st = self.settings
        disturbance = self._disturbance()
        if disturbance is None:
            return evaluate(networks_of(st.spec, genomes), self.tracks, st.evaluation())
        return evaluate(
            networks_of(st.spec, genomes), self.tracks, st.evaluation(), None, disturbance
        )

    def train_unit(self) -> UnitResult:
        """Score the centre and its N nudges, step θ up the estimated gradient, report."""
        st = self.settings
        self.units += 1
        theta = self.theta
        noise = draw_noise(self.noise_rng, st.population, theta.size, st.antithetic)
        genomes = np.vstack([theta[None, :], theta + st.sigma * noise])
        ev = self._evaluate(genomes)
        f_centre, f = float(ev.fitness[0]), ev.fitness[1:]
        self.centre, self.centre_fitness = theta.copy(), f_centre
        improved = self.best_fitness is None or f_centre > self.best_fitness
        if improved:
            self.best_fitness, self.best_unit = f_centre, self.units
            if st.rewind_after is not None:
                self.best_theta, self.best_memory = theta.copy(), self._memory()
        grad = es_gradient(utilities(f, st.shaping), noise, st.sigma)
        new = ascent_step(theta, grad, self.optimizer)
        diverged = not np.isfinite(new).all()
        if not diverged:
            self.theta = new
        rewound = False
        if (
            st.rewind_after is not None
            and not diverged
            and self.best_theta is not None
            and self.units - max(self.best_unit, self.last_rewind) >= st.rewind_after
        ):
            self.theta = self.best_theta.copy()
            self._set_memory(self.best_memory or {})
            self.last_rewind, self.rewinds, rewound = self.units, self.rewinds + 1, True
        finished = (ev.status[1:] == Status.FINISHED).sum(axis=1)
        crashed = (ev.status[1:] == Status.CRASHED).sum(axis=1)
        drives = st.population * st.starts_per_network
        best_member = int(np.argmax(f))  # the first of equal bests
        metrics: dict[str, Any] = {
            "best_fitness": self.best_fitness,
            "centre_fitness": f_centre,
            "centre_finished": int((ev.status[0] == Status.FINISHED).sum()),
            "improved": improved,
            "best_unit": self.best_unit,
            "member_best_fitness": float(f[best_member]),
            "mean_fitness": float(f.mean()),
            "median_fitness": float(np.median(f)),
            "worst_fitness": float(f.min()),
            "fitness_std": float(f.std()),
            "zero_fitness": int((f == 0.0).sum()),
            "finished_share": float(finished.sum() / drives),
            "crashed_share": float(crashed.sum() / drives),
            "grad_norm": float(np.linalg.norm(grad)),
            "step_norm": None if diverged else float(np.linalg.norm(new - theta)),
            "theta_norm": float(np.linalg.norm(self.theta)),
        }
        if st.rewind_after is not None:
            metrics.update(rewound=rewound, rewinds=self.rewinds)
        line: dict[str, Any] = {
            "fitness": f.tolist(),
            "finished": finished.tolist(),
            "crashed": crashed.tolist(),
            "best": best_member,
            "centre_fitness": f_centre,
        }
        return UnitResult(
            metrics=metrics,
            env_steps=ev.env_steps,
            diverged=diverged,
            new_best=improved,
            extra={"population": line},
        )

    def close_unit(self) -> UnitResult | None:
        """The closing unit (limitation L9.4): with ``examine_final``, score θ, the network the
        last step made, alone on the evaluation starts and take no step, so it becomes the last
        checkpoint. None when the option is off (the runner then adds nothing)."""
        st = self.settings
        if not st.examine_final or self.closed:
            return None
        self.closed = True
        self.units += 1
        theta = self.theta
        ev = self._evaluate(theta[None, :])
        f_centre = float(ev.fitness[0])
        self.centre, self.centre_fitness = theta.copy(), f_centre
        improved = self.best_fitness is None or f_centre > self.best_fitness
        if improved:
            self.best_fitness, self.best_unit = f_centre, self.units
        metrics: dict[str, Any] = {
            "best_fitness": self.best_fitness,
            "centre_fitness": f_centre,
            "centre_finished": int((ev.status[0] == Status.FINISHED).sum()),
            "improved": improved,
            "best_unit": self.best_unit,
            "closing": True,
            "theta_norm": float(np.linalg.norm(theta)),
        }
        return UnitResult(metrics=metrics, env_steps=ev.env_steps, new_best=improved)

    def current_networks(self) -> list[Network]:
        """The centre last scored (θ₀ before the first unit)."""
        return [Network.unflatten(self.settings.spec, self.centre)]

    def state(self) -> LearnerState:
        """θ, the scored centre, the optimizer's memory, the counters and the noise generator."""
        arrays = {"theta": self.theta, "centre": self.centre}
        buffers = {}
        for name in _OPTIMIZER_BUFFERS:
            values = getattr(self.optimizer, name, None)
            if values is not None:
                buffers[name] = len(values)
                arrays.update({f"opt_{name}_{i}": v for i, v in enumerate(values)})
        return LearnerState(
            arrays=arrays,
            info={
                "units": self.units,
                "centre_fitness": self.centre_fitness,
                "best_fitness": self.best_fitness,
                "best_unit": self.best_unit,
                "optimizer_buffers": buffers,
                "optimizer_t": getattr(self.optimizer, "t", None),
                "noise_rng": generator_state(self.noise_rng),
                **(
                    {"disturb_rng": generator_state(self.disturb_rng)}
                    if self.disturb_rng is not None
                    else {}
                ),
                **self._rewind_info(arrays),
                **({"closed": self.closed} if self.settings.examine_final else {}),
            },
        )

    def _rewind_info(self, arrays: dict[str, Array]) -> dict[str, Any]:
        """The rewind's part of the state, only when it is on (old state files stay as they are)."""
        if self.settings.rewind_after is None:
            return {}
        memory = self.best_memory or {}
        if self.best_theta is not None:
            arrays["best_theta"] = self.best_theta
        counts = {}
        for name in _OPTIMIZER_BUFFERS:
            if name in memory:
                counts[name] = len(memory[name])
                arrays.update({f"best_{name}_{i}": v for i, v in enumerate(memory[name])})
        return {
            "rewind": {
                "last_rewind": self.last_rewind,
                "rewinds": self.rewinds,
                "best_t": memory.get("t"),
                "best_buffers": counts,
            }
        }

    def restore(self, state: LearnerState) -> None:
        """Become exactly the learner that produced ``state``."""
        arrays, info = state.arrays, state.info
        self.theta = np.array(arrays["theta"], dtype=np.float64)
        self.centre = np.array(arrays["centre"], dtype=np.float64)
        for name, count in info["optimizer_buffers"].items():
            values = [np.array(arrays[f"opt_{name}_{i}"], dtype=np.float64) for i in range(count)]
            setattr(self.optimizer, name, values)
        if info["optimizer_t"] is not None:
            self.optimizer.t = info["optimizer_t"]
        self.units, self.centre_fitness = info["units"], info["centre_fitness"]
        self.best_fitness, self.best_unit = info["best_fitness"], info["best_unit"]
        set_generator_state(self.noise_rng, info["noise_rng"])
        if self.disturb_rng is not None:  # practice under change only (L12.2)
            set_generator_state(self.disturb_rng, info["disturb_rng"])
        self.closed = bool(info.get("closed", False))
        rewind = info.get("rewind")
        if rewind is not None:
            self.last_rewind, self.rewinds = rewind["last_rewind"], rewind["rewinds"]
            self.best_theta = (
                np.array(arrays["best_theta"], dtype=np.float64) if "best_theta" in arrays else None
            )
            memory: dict[str, Any] = {"t": rewind["best_t"]}
            for name, count in rewind["best_buffers"].items():
                memory[name] = [
                    np.array(arrays[f"best_{name}_{i}"], dtype=np.float64) for i in range(count)
                ]
            self.best_memory = memory if self.best_theta is not None else None
