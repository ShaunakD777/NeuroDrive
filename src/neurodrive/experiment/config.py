"""Config files: the written recipe of an experiment, validated before anything runs (ADR-032).

A config file is YAML. Its ``method`` field says which kind of run it describes: ``toy`` (task
4.6b), ``random_search`` (task 5.7, ``configs/random_search.yaml``), ``imitation`` (task 6.3,
``configs/imitation.yaml``), ``dagger`` (task 6.6, ``configs/dagger.yaml``), ``ga`` (task 7.5,
``configs/ga.yaml``), ``es`` (task 9A.2, ``configs/es.yaml``), ``neat`` (task 9B.4a,
``configs/neat.yaml``), or one of the reinforcement learners ``reinforce``, ``actor_critic`` and
``ppo`` (task 10.7b, ``configs/<method>.yaml``). A toy config
(config v1, docs/ARCHITECTURE.md §6.15) looks like::

    method: toy
    task: sine              # line, sine, xor or two_spirals
    seed: 0
    tag: default            # labels the run folder
    network:
      layer_sizes: [1, 16, 1]
      hidden_activation: tanh
      output_activation: linear
      init_scheme: xavier
    training:
      epochs: 3000
      loss: mse
      batch_size: null      # null: the whole training set (full batch)
      val_fraction: 0.0     # share of examples held back for validation
      val_split: random     # or balanced: the same share of each class (xor, two_spirals)
    optimizer:
      name: sgd             # sgd, momentum, rmsprop or adam
      learning_rate: 0.05   # plus only that optimizer's own settings

Validation refuses unknown fields, wrong types, unknown names and impossible numbers, and lists
every problem with its field path (``ConfigError``). The *resolved* config, every default written
out, is what a run folder stores, so ``nd train --config runs/<id>/config.yaml`` re-creates the run.
Run folders written before this format (Phase 3: the learner's flat ``ToyConfig`` dictionary) are
still read: they are converted on load.

A random-search config has the sections ``network`` (a driving network: 7 inputs, 2 outputs),
``search`` (candidates per unit), ``fitness`` (a training track and the evaluation starts; a
held-out track is refused, EXPERIMENT_PROTOCOL rule 7), ``budget`` (units, env_steps,
wall_clock_s: at least one) and ``exams``.

An imitation config (behavioural cloning, ADR-047) has the sections ``network`` (a driving
network), ``data`` (the demonstration dataset: an id or a ``<teacher>-<tag>`` selector, its
optional ``sha256`` checksum, and the share of episodes held back for validation), ``training``
(epochs, loss, batch size), ``optimizer`` (as for toys), ``checkpoint_every`` (also checkpoint and
examine every k-th epoch) and ``exams``. Validation does not look for the dataset: the runner
finds it, and the run folder's config then names the exact dataset and its checksum.

A DAgger config (task 6.6, ADR-049) has imitation's ``network``, ``data``, ``optimizer``,
``checkpoint_every`` and ``exams``, a ``training`` section with ``epochs_per_round`` instead of
``epochs``, and a ``dagger`` section: ``rounds`` (the run's units; ``--units`` overrides it), the
collection ``track`` (a training track), ``random_starts`` per round and ``target_laps``.

A GA config (task 7.5, ADR-056, ``configs/ga.yaml``) has random search's ``network``,
``fitness``, ``budget`` (``--units`` overrides ``budget.units``: one unit is one generation) and
``exams``, plus ``population`` (``size`` N >= 2, ``elite`` E < N), ``selection`` (``method``
tournament or rank, ``tournament_size`` k, ``rank_pressure`` s in [1, 2]) and ``variation``
(``crossover_rate`` c and ``mutation_rate`` p in [0, 1], ``mutation_strength`` sigma >= 0, and
since limitation L7.4 ``mutation_relative`` r >= 0, default 0: each nudged gene's standard
deviation is sqrt(sigma^2 + (r g)^2), ADR-126).

A GA or PPO config may have a ``pretrained`` section (task 11.2, ADR-089): start from a network
another run trained instead of random weights. ``run`` is a run id or ``<method>-<tag>`` (the
newest completed such run), ``unit`` its checkpoint (null: the training-track rule's choice) and
``sha256`` the checkpoint file's checksum. Validation does not look for the run: the runner finds
it, and the run folder's config then names all three exactly. Without it (null) nothing changes.

An ES config (task 9A.2, ADR-074, ``configs/es.yaml``) has random search's ``network``,
``fitness``, ``budget`` (``--units`` overrides ``budget.units``: one unit is one generation) and
``exams``, plus ``es`` (``population`` N >= 2, even with ``antithetic`` pairs; ``sigma`` the noise
scale > 0; ``antithetic``; ``shaping`` centered_ranks or raw) and ``optimizer`` (as for toys and
imitation; default Adam at the learner's learning rate).

A NEAT config (task 9B.4a, ADR-080, ``configs/neat.yaml``) has random search's ``fitness``,
``budget`` (``--units`` overrides ``budget.units``: one unit is one generation) and ``exams``, plus
``network`` (only ``output_activation``: every NEAT network starts as the minimal 7 x 2 one and
grows), ``population`` (``size`` N >= 2), ``speciation`` (the compatibility distance's c1, c2, c3
and ``normalise_from``; the threshold, its target number of species, step and floor),
``reproduction`` (elites, survivors, crossover rate, stagnation) and ``mutation`` (9B.3's rates,
sigma and ``weight_limit``, which is also the range of the first generation's weights).

An RL config (task 10.7b, ADR-085: ``reinforce``, ``actor_critic`` or ``ppo``) has a driving
``network`` (the policy's mean), ``environment`` (the training ``track``, ``cars`` N per rollout,
``target_laps``, and the random starts' ``start_lateral`` m and ``start_heading`` rad; a held-out
track is refused), ``reward`` (reward v1's ``progress_scale`` k and ``crash_penalty`` C, and since
task 10.9, ADR-087, ``centre_penalty`` b, default 0; so a reward-shaping study is a config
change; since limitation L10.2, ADR-136, ``crash_growth``: null, or the share p_g of the budget by
which the crash fine grows from 0 to C; it needs a budget of units or environment steps; since
limitation L10.4, ADR-137, ``finish_bonus`` beta, default 0: a bonus beta * k * n * L * (1 - t / T)
in the step a car finishes; since limitation L11.3, ADR-142, ``finish_only``, default false: only
that bonus is paid, with C and b 0),
``policy`` (``initial_std``, ``learn_std``, ``min_std``, ``max_std``, and since
limitation L10.1a, ADR-133, ``shrink``: null, or ``start``, ``end`` and ``final_std`` of a ceiling
on sigma that shrinks over the budget; it needs a budget of units or environment steps; since
limitation L10.6, ADR-135, ``squash``: false, or true for noise added before the output tanh, so
actions stay in range; it needs a tanh output layer),
``returns`` (``gamma``; REINFORCE also ``weighting``), the actor's ``optimizer``
(default Adam at the learner's rate), ``budget`` (``--units`` overrides ``budget.units``: one unit
is one policy update) and ``exams``. The actor-critic and PPO add ``critic`` (its network,
``steps`` K and its own ``optimizer``), PPO adds ``ppo`` (``gae_lambda``, ``clip_epsilon``,
``epochs``, ``minibatches``, ``entropy_coef``, ``normalize_advantages``, and since limitation
L11.1, ADR-140, ``keep_frames``: null, or ``dataset``, ``sha256``, ``coef`` lambda and
``batch_size`` B of a teacher's frames kept in the actor's loss; the runner pins the dataset as
imitation's; and since limitation L11.2, ADR-141, ``critic_warmup`` k: the first k updates train
only the critic). Every default is the learner's own, which the 10.5-10.7 checks ran.

The learners keep their own plain settings (``learn/`` does not use Pydantic); this module
converts between the file and them. Every list of valid names comes from the module that owns it.
"""

import math
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

from neurodrive.core.activations import ACTIVATIONS
from neurodrive.core.nn.init import SCHEMES
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.optim import OPTIMIZERS
from neurodrive.core.rng import make_rng
from neurodrive.env.car import ACTION_SIZE
from neurodrive.env.disturb import DisturbRanges
from neurodrive.env.experts import EXPERTS
from neurodrive.env.feedback import REWARD_V1, RewardParams
from neurodrive.env.sensors import OBSERVATION_NAMES, OBSERVATION_SIZE
from neurodrive.env.track import Track
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, EXAM_V1, TRAINING_TRACK
from neurodrive.learn.evolution.es import SHAPINGS, ESSettings
from neurodrive.learn.evolution.ga import SELECTIONS, STARTS, BreedingSettings, GASettings
from neurodrive.learn.evolution.neat.learner import NeatSettings
from neurodrive.learn.evolution.neat.reproduction import ReproductionSettings
from neurodrive.learn.evolution.neat.speciation import SpeciationSettings
from neurodrive.learn.evolution.neat.variation import MutationSettings
from neurodrive.learn.evolution.random_search import FITNESS_FORMULAS, RandomSearchSettings
from neurodrive.learn.rl.actor_critic import ActorCriticSettings
from neurodrive.learn.rl.ppo import KeepFrames, PPOSettings
from neurodrive.learn.rl.reinforce import (
    WEIGHTINGS,
    CrashGrowth,
    NoiseShrink,
    ReinforceSettings,
)
from neurodrive.learn.rl.rollout import TRACK_START_HEADING, TRACK_START_LATERAL
from neurodrive.learn.supervised.dagger import DaggerSettings
from neurodrive.learn.supervised.demos import RANDOM_START_HEADING, RANDOM_START_LATERAL
from neurodrive.learn.supervised.imitation import ImitationSettings
from neurodrive.learn.supervised.toy_tasks import TOY_TASKS, make_toy_dataset
from neurodrive.learn.supervised.train_toy import (
    CLASSIFICATION_TASKS,
    LOSSES,
    VAL_SPLITS,
    ToyConfig,
)

CONFIG_VERSION = 1


class ConfigError(ValueError):
    """A config that cannot be used. ``problems`` lists each one as "field.path: message"."""

    def __init__(self, problems: list[str], source: str = "config") -> None:
        self.problems = problems
        super().__init__(f"invalid {source}:\n" + "\n".join(f"  - {p}" for p in problems))


class _Section(BaseModel):
    """Base for every part of a config: unknown fields are errors, numbers must be finite."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def _one_of(value: str, valid, what: str) -> str:
    if value not in valid:
        raise ValueError(f"unknown {what} {value!r}; valid: {', '.join(sorted(valid))}")
    return value


class NetworkSection(_Section):
    """The network's shape: input count, hidden layer sizes, output count, and activations."""

    layer_sizes: list[Annotated[StrictInt, Field(ge=1)]] = Field(min_length=2)
    hidden_activation: str = "tanh"
    output_activation: str = "linear"
    init_scheme: str = "xavier"

    @field_validator("hidden_activation", "output_activation")
    @classmethod
    def _activation(cls, v: str) -> str:
        return _one_of(v, ACTIVATIONS, "activation")

    @field_validator("init_scheme")
    @classmethod
    def _scheme(cls, v: str) -> str:
        return _one_of(v, SCHEMES, "init scheme")


class TrainingSection(_Section):
    """How long and on what: epochs, loss, batch size (null = full batch), validation share and
    how it is chosen (``val_split``: ``random``, or ``balanced`` by class, ADR-104)."""

    epochs: Annotated[StrictInt, Field(ge=1)]
    loss: str = "mse"
    batch_size: Annotated[StrictInt, Field(ge=1)] | None = None
    val_fraction: float = Field(0.0, ge=0.0, lt=1.0)
    val_split: str = "random"

    @field_validator("val_split")
    @classmethod
    def _val_split(cls, v: str) -> str:
        return _one_of(v, VAL_SPLITS, "val_split")

    @field_validator("loss")
    @classmethod
    def _loss(cls, v: str) -> str:
        return _one_of(v, LOSSES, "loss")


LearningRate = Annotated[float, Field(gt=0.0)]
Decay = Annotated[float, Field(ge=0.0, lt=1.0)]
Epsilon = Annotated[float, Field(gt=0.0)]


HalfLife = Annotated[float, Field(gt=0.0)]
WeightDecay = Annotated[float, Field(ge=0.0)]

DECAY_DEFAULTS: dict[str, Any] = {"lr_half_life": None, "weight_decay": 0.0}
"""The two settings every optimizer section has (ADR-103) and their defaults, which mean "off".
At their defaults they are left out of the learner's settings and of a run folder's resolved
config, so a run that does not use them is exactly what it was before they existed."""


class _OptimizerSection(_Section):
    """What every optimizer section has: ``lr_half_life`` h (the rate halves every h steps; null
    = constant) and ``weight_decay`` λ (decoupled, every parameter; 0 = none). ADR-103."""

    lr_half_life: HalfLife | None = None
    weight_decay: WeightDecay = 0.0


class SGDSection(_OptimizerSection):
    name: Literal["sgd"]
    learning_rate: LearningRate


class MomentumSection(_OptimizerSection):
    name: Literal["momentum"]
    learning_rate: LearningRate
    beta: Decay = 0.9


class RMSPropSection(_OptimizerSection):
    name: Literal["rmsprop"]
    learning_rate: LearningRate
    rho: Decay = 0.9
    eps: Epsilon = 1e-8


class AdamSection(_OptimizerSection):
    name: Literal["adam"]
    learning_rate: LearningRate
    beta1: Decay = 0.9
    beta2: Decay = 0.999
    eps: Epsilon = 1e-8


OPTIMIZER_SECTIONS: dict[str, type[_Section]] = {
    "sgd": SGDSection,
    "momentum": MomentumSection,
    "rmsprop": RMSPropSection,
    "adam": AdamSection,
}

OptimizerSection = Annotated[
    SGDSection | MomentumSection | RMSPropSection | AdamSection, Field(discriminator="name")
]


@cache
def _task_io(task: str) -> tuple[int, int]:
    """(inputs, outputs) of a toy task, read from a generated dataset."""
    data = make_toy_dataset(task, make_rng(0))
    return data.n_inputs, data.n_outputs


class ToyRunConfig(_Section):
    """A complete toy run: the task, the seed, and the network, training and optimizer sections."""

    method: Literal["toy"]
    task: str
    seed: Annotated[StrictInt, Field(ge=0)] = 0
    tag: str = Field("default", pattern=r"^[A-Za-z0-9_-]+$")
    network: NetworkSection
    training: TrainingSection
    optimizer: OptimizerSection

    @field_validator("task")
    @classmethod
    def _task(cls, v: str) -> str:
        return _one_of(v, TOY_TASKS, "toy task")

    @model_validator(mode="after")
    def _network_fits_task(self) -> "ToyRunConfig":
        n_in, n_out = _task_io(self.task)
        sizes = self.network.layer_sizes
        if (sizes[0], sizes[-1]) != (n_in, n_out):
            raise ValueError(
                f"network.layer_sizes {sizes} do not fit the {self.task} data: it needs "
                f"{n_in} input(s) first and {n_out} output(s) last"
            )
        return self

    @model_validator(mode="after")
    def _balanced_split_fits_task(self) -> "ToyRunConfig":
        if self.training.val_split != "balanced":
            return self
        if self.task not in CLASSIFICATION_TASKS:
            raise ValueError(
                f"training.val_split 'balanced' needs class labels; {self.task} is not one of "
                f"{', '.join(CLASSIFICATION_TASKS)}"
            )
        if self.training.val_fraction == 0.0:
            raise ValueError("training.val_split 'balanced' needs training.val_fraction > 0")
        return self


class DrivingNetworkSection(NetworkSection):
    """A network that drives: 7 observation inputs first, 2 outputs (steer, throttle) last.

    ``blind_inputs`` (limitation L2.1, ADR-111): observation names, such as ``heading_error``,
    the network must not see. Their weights into the first layer start at 0 and stay 0, so the
    trained network is an ordinary network file whose output cannot depend on them. Empty (the
    default) means every input is seen, and is not written into a run's stored config.
    """

    layer_sizes: list[Annotated[StrictInt, Field(ge=1)]] = Field(
        default_factory=lambda: list(NetworkSpec().layer_sizes), min_length=2
    )
    output_activation: str = "tanh"
    blind_inputs: list[str] = Field(default_factory=list)

    @field_validator("layer_sizes")
    @classmethod
    def _drives(cls, v: list[int]) -> list[int]:
        if (v[0], v[-1]) != (OBSERVATION_SIZE, ACTION_SIZE):
            raise ValueError(
                f"a driving network needs {OBSERVATION_SIZE} inputs first and {ACTION_SIZE} "
                f"outputs last, got {v}"
            )
        return v

    @field_validator("blind_inputs")
    @classmethod
    def _blind(cls, v: list[str]) -> list[str]:
        for name in v:
            _one_of(name, OBSERVATION_NAMES, "observation input")
        if len(set(v)) != len(v):
            raise ValueError(f"an input is named twice in {v}")
        if len(v) >= OBSERVATION_SIZE:
            raise ValueError("a network blind to every input could not see anything")
        return v

    @property
    def blind_indices(self) -> tuple[int, ...]:
        """The blind inputs as observation indices, counted from 0 (heading_error is 6)."""
        return tuple(sorted(OBSERVATION_NAMES.index(n) for n in self.blind_inputs))


_DISTURB = DisturbRanges()  # the practice ranges' defaults live in env/disturb.py (L12.2)


def _range(default: tuple[float, float]) -> Any:
    """A [lo, hi] pair, the default ``default``."""
    return Field(default_factory=lambda: list(default), min_length=2, max_length=2)


class DisturbSection(_Section):
    """Practice under change (limitation L12.2, ADR-147): each practice drive gets its own sensor
    error sigma (``noise_m``, metres) and grip, drag and brakes factors, each drawn uniformly from
    its [lo, hi] range. Defaults: noise 0-2 m, grip 0.7-1.0, drag 0.75-1.5, brakes 0.5-1.0.
    Stored in a run's config only when given; exams, validation and test drives stay normal."""

    noise_m: list[Annotated[float, Field(ge=0.0)]] = _range(_DISTURB.noise_m)
    grip: list[Annotated[float, Field(gt=0.0)]] = _range(_DISTURB.grip)
    drag: list[Annotated[float, Field(gt=0.0)]] = _range(_DISTURB.drag)
    brakes: list[Annotated[float, Field(gt=0.0)]] = _range(_DISTURB.brakes)

    @model_validator(mode="after")
    def _ordered(self) -> "DisturbSection":
        self.ranges()  # DisturbRanges checks lo <= hi
        return self

    def ranges(self) -> DisturbRanges:
        """The learners' ``DisturbRanges``."""
        lo_hi = {k: (float(getattr(self, k)[0]), float(getattr(self, k)[1])) for k in _PARTS}
        return DisturbRanges(**lo_hi)


_PARTS = ("noise_m", "grip", "drag", "brakes")


def _no_disturb(fitness: "FitnessSection", method: str) -> None:
    """Refuse ``fitness.disturb`` for a method whose learner does not draw practice conditions
    (random search, NEAT: limitation L12.2, ADR-147)."""
    if fitness.disturb is not None:
        raise ValueError(
            f"fitness.disturb is not supported by {method}; the GA and ES practise under change"
        )


def _fixed_starts(fitness: "FitnessSection", method: str) -> None:
    """Refuse ``fitness.starts: fresh`` for a method whose learner keeps fixed starts (random
    search, ES, NEAT: limitation L7.1, ADR-123)."""
    if fitness.starts != "fixed":
        raise ValueError(
            f"fitness.starts {fitness.starts!r} is not supported by {method}; only the GA draws "
            "fresh starts"
        )


def _no_blind_inputs(network: DrivingNetworkSection, method: str) -> None:
    """Refuse ``network.blind_inputs`` for a method whose learner does not keep the weights at 0
    (random search, ES: ADR-111)."""
    if network.blind_inputs:
        raise ValueError(
            f"network.blind_inputs is not supported by {method}; imitation, DAgger, the GA, "
            "REINFORCE, the actor-critic and PPO support it"
        )


class SearchSection(_Section):
    """Random search: how many fresh networks one unit draws and scores."""

    candidates_per_unit: Annotated[StrictInt, Field(ge=1)] = 20


@cache
def _track_split(name: str) -> str:
    """The split (train / validation / heldout) of the track file ``name`` under ``tracks/``
    (``train_loop_01``, ``training/train_gentle_01``); ValueError if there is none."""
    path = DEFAULT_TRACKS_DIR / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"no track {name!r} in tracks/")
    return Track.from_json(path).split


ROAD_NAME = r"^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*$"  # a track file under tracks/, without .json


def _training_road(name: str, who: str) -> str:
    """``name`` if its split is ``train``; ValueError otherwise (EXPERIMENT_PROTOCOL rule 7)."""
    split = _track_split(name)
    if split != "train":
        kind = "a validation road" if split == "validation" else "a held-out track"
        raise ValueError(
            f"{name!r} is {kind}; {who} may only use training tracks (EXPERIMENT_PROTOCOL rule 7)"
        )
    return name


def _one_road_or_several(
    section: "FitnessSection | EnvironmentSection | DaggerSection", most: int, what: str
) -> None:
    """``track`` (one road) or ``tracks`` (one or more, at most ``most``), never both (L5.1a,
    ADR-106). With ``tracks`` given, ``track`` becomes None."""
    if section.tracks is None:
        if section.track is None:
            raise ValueError("give a training track: track, or a list tracks")
        return
    if section.track is not None and "track" in section.model_fields_set:
        raise ValueError("give either track (one road) or tracks (a list), not both")
    section.track = None
    if len(set(section.tracks)) != len(section.tracks):
        raise ValueError("tracks names a road twice")
    if len(section.tracks) > most:
        raise ValueError(
            f"{len(section.tracks)} roads but only {most} {what}: every road needs at least one"
        )


class FitnessSection(_Section):
    """Where fitness is measured: a training track and the starts (the exam's layout by default),
    and its formula (task 7.9: time_bonus, the default, finish_bonus or progress; limitation L7.2,
    ADR-124: true_speed, which pays for the speed really driven).

    ``tracks`` (limitation L5.1a, ADR-106) lists several training roads instead of the one
    ``track``: start k is then driven on road k mod K, so a network still drives each start once.

    ``starts`` (limitation L7.1, ADR-123): ``fixed`` (the default: the starts above, the same
    every generation) or ``fresh`` (the GA only: as many new random starts every generation,
    the same for every network of it). Stored in a run's config only when fresh.

    ``disturb`` (limitation L12.2, ADR-147; the GA and ES): every start of every generation gets
    its own practice car and sensor errors (:class:`DisturbSection`), the same for every network.
    """

    track: str | None = TRAINING_TRACK
    tracks: list[Annotated[str, Field(pattern=ROAD_NAME)]] | None = Field(None, min_length=1)
    start_fractions: list[Annotated[float, Field(ge=0.0, lt=1.0)]] = Field(
        default_factory=lambda: list(EXAM_V1.start_fractions), min_length=1
    )
    lateral_offsets: list[Annotated[float, Field(gt=-2.5, lt=2.5)]] = Field(
        default_factory=lambda: list(EXAM_V1.lateral_offsets), min_length=1
    )
    target_laps: Annotated[StrictInt, Field(ge=1)] = 2
    # time_bonus | finish_bonus | progress (task 7.9, ADR-062) | true_speed (L7.2, ADR-124)
    formula: str = "time_bonus"
    starts: str = "fixed"  # fixed | fresh (limitation L7.1, ADR-123; the GA only)
    disturb: DisturbSection | None = None  # practice under change (L12.2, ADR-147; GA and ES)

    @field_validator("formula")
    @classmethod
    def _formula(cls, v: str) -> str:
        return _one_of(v, FITNESS_FORMULAS, "fitness formula")

    @field_validator("starts")
    @classmethod
    def _starts(cls, v: str) -> str:
        return _one_of(v, STARTS, "fitness starts")

    @field_validator("track")
    @classmethod
    def _training_track(cls, v: str | None) -> str | None:
        return None if v is None else _training_road(v, "fitness")

    @field_validator("tracks")
    @classmethod
    def _training_tracks(cls, v: list[str] | None) -> list[str] | None:
        return None if v is None else [_training_road(name, "fitness") for name in v]

    @model_validator(mode="after")
    def _roads(self) -> "FitnessSection":
        starts = len(self.start_fractions) * len(self.lateral_offsets)
        _one_road_or_several(self, starts, "evaluation starts")
        return self

    @property
    def roads(self) -> list[str]:
        """The training roads, in order: ``tracks``, or the one ``track``."""
        return list(self.tracks) if self.tracks is not None else [str(self.track)]


class BudgetSection(_Section):
    """When the run stops: any limit reached ends it after that unit. At least one is needed."""

    units: Annotated[StrictInt, Field(ge=1)] | None = None
    env_steps: Annotated[StrictInt, Field(ge=1)] | None = None
    wall_clock_s: Annotated[float, Field(gt=0.0)] | None = None

    @model_validator(mode="after")
    def _some_limit(self) -> "BudgetSection":
        if self.units is None and self.env_steps is None and self.wall_clock_s is None:
            raise ValueError("give at least one of units, env_steps, wall_clock_s")
        return self


class RandomSearchRunConfig(_Section):
    """A complete random-search run (task 5.7)."""

    method: Literal["random_search"]
    seed: Annotated[StrictInt, Field(ge=0)] = 0
    tag: str = Field("default", pattern=r"^[A-Za-z0-9_-]+$")
    network: DrivingNetworkSection = Field(default_factory=DrivingNetworkSection)
    search: SearchSection = Field(default_factory=SearchSection)
    fitness: FitnessSection = Field(default_factory=FitnessSection)
    budget: BudgetSection
    exams: bool = True

    @model_validator(mode="after")
    def _sees_everything(self) -> "RandomSearchRunConfig":
        _no_blind_inputs(self.network, "random search")
        _fixed_starts(self.fitness, "random search")
        _no_disturb(self.fitness, "random search")
        return self


_BREEDING = BreedingSettings()  # the GA's defaults live in learn/evolution/ga.py


class PopulationSection(_Section):
    """The GA's generation: N networks, of which the best E pass unchanged to the next."""

    size: Annotated[StrictInt, Field(ge=2)] = GASettings().population
    elite: Annotated[StrictInt, Field(ge=0)] = _BREEDING.elite

    @model_validator(mode="after")
    def _children_left(self) -> "PopulationSection":
        if self.elite >= self.size:
            raise ValueError(
                f"elite ({self.elite}) must be smaller than size ({self.size}), "
                "or no child is ever made"
            )
        return self


class SelectionSection(_Section):
    """How the GA picks parents: tournaments of k, or linear ranking with pressure s."""

    method: str = _BREEDING.selection
    tournament_size: Annotated[StrictInt, Field(ge=1)] = _BREEDING.tournament_size
    rank_pressure: Annotated[float, Field(ge=1.0, le=2.0)] = _BREEDING.rank_pressure

    @field_validator("method")
    @classmethod
    def _method(cls, v: str) -> str:
        return _one_of(v, SELECTIONS, "selection")


class VariationSection(_Section):
    """How the GA makes children: crossover rate c, mutation rate p, strength sigma and the
    relative strength r (limitation L7.4, ADR-126; 0, the default, is the old rule)."""

    crossover_rate: Annotated[float, Field(ge=0.0, le=1.0)] = _BREEDING.crossover_rate
    mutation_rate: Annotated[float, Field(ge=0.0, le=1.0)] = _BREEDING.mutation_rate
    mutation_strength: Annotated[float, Field(ge=0.0)] = _BREEDING.mutation_strength
    mutation_relative: Annotated[float, Field(ge=0.0)] = _BREEDING.mutation_relative


class PretrainedSection(_Section):
    """The trained network a GA or PPO run starts from (task 11.2, ADR-089)."""

    run: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+$")]
    unit: Annotated[StrictInt, Field(ge=0)] | None = None
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None


class GARunConfig(_Section):
    """A complete genetic-algorithm run (task 7.5, ADR-056): one unit is one generation."""

    method: Literal["ga"]
    seed: Annotated[StrictInt, Field(ge=0)] = 0
    tag: str = Field("default", pattern=r"^[A-Za-z0-9_-]+$")
    network: DrivingNetworkSection = Field(default_factory=DrivingNetworkSection)
    pretrained: PretrainedSection | None = None
    population: PopulationSection = Field(default_factory=PopulationSection)
    selection: SelectionSection = Field(default_factory=SelectionSection)
    variation: VariationSection = Field(default_factory=VariationSection)
    fitness: FitnessSection = Field(default_factory=FitnessSection)
    budget: BudgetSection
    exams: bool = True
    # also checkpoint every k-th generation (limitation L12.2, ADR-147; stored only when given)
    checkpoint_every: Annotated[StrictInt, Field(ge=1)] | None = None


_ES = ESSettings()  # ES's defaults live in learn/evolution/es.py


class ESSection(_Section):
    """ES's generation: N nudged networks of noise scale sigma, mirrored in pairs or not, and how
    their fitness becomes the weights of the gradient estimate (task 9A.2, ADR-074)."""

    population: Annotated[StrictInt, Field(ge=2)] = _ES.population
    sigma: Annotated[float, Field(gt=0.0)] = _ES.sigma
    antithetic: bool = _ES.antithetic
    shaping: str = _ES.shaping
    rewind_after: Annotated[StrictInt, Field(ge=1)] | None = None  # limitation L9.4, ADR-131
    examine_final: bool = False

    @field_validator("shaping")
    @classmethod
    def _shaping(cls, v: str) -> str:
        return _one_of(v, SHAPINGS, "fitness shaping")

    @model_validator(mode="after")
    def _pairs(self) -> "ESSection":
        if self.antithetic and self.population % 2:
            raise ValueError(
                f"population ({self.population}) must be even with antithetic pairs "
                "(each nudge +e comes with its mirror -e)"
            )
        return self


def _es_optimizer() -> AdamSection:
    """The default ES step: Adam at the learner's learning rate."""
    return AdamSection(name="adam", learning_rate=_ES.learning_rate)


class ESRunConfig(_Section):
    """A complete Evolution Strategies run (task 9A.2, ADR-074): one unit is one generation."""

    method: Literal["es"]
    seed: Annotated[StrictInt, Field(ge=0)] = 0
    tag: str = Field("default", pattern=r"^[A-Za-z0-9_-]+$")
    network: DrivingNetworkSection = Field(default_factory=DrivingNetworkSection)
    es: ESSection = Field(default_factory=ESSection)
    optimizer: OptimizerSection = Field(default_factory=_es_optimizer)
    fitness: FitnessSection = Field(default_factory=FitnessSection)
    budget: BudgetSection
    exams: bool = True
    # also checkpoint every k-th generation (limitation L12.2, ADR-147; stored only when given)
    checkpoint_every: Annotated[StrictInt, Field(ge=1)] | None = None

    @model_validator(mode="after")
    def _sees_everything(self) -> "ESRunConfig":
        _no_blind_inputs(self.network, "ES")
        _fixed_starts(self.fitness, "ES")
        return self


_NEAT = NeatSettings()  # NEAT's defaults live in learn/evolution/neat/
_SPECIATION = _NEAT.speciation
_REPRODUCTION = _NEAT.reproduction
_MUTATION = _REPRODUCTION.mutation
Rate = Annotated[float, Field(ge=0.0, le=1.0)]


class NeatNetworkSection(_Section):
    """NEAT's starting network: every input wired to every output, no hidden node; only the
    output nodes' activation is a choice (new hidden nodes are tanh, 9B.3)."""

    output_activation: str = _NEAT.output_activation

    @field_validator("output_activation")
    @classmethod
    def _activation(cls, v: str) -> str:
        return _one_of(v, ACTIVATIONS, "activation")


class NeatPopulationSection(_Section):
    """NEAT's generation: N genomes (ADR-080: 50, the GA's)."""

    size: Annotated[StrictInt, Field(ge=2)] = _NEAT.population


class SpeciationSection(_Section):
    """The compatibility distance delta = c1 E / N_g + c2 D / N_g + c3 W (N_g = 1 below
    ``normalise_from`` genes) and the threshold that steers towards a target number of species."""

    excess_coefficient: Annotated[float, Field(ge=0.0)] = _SPECIATION.excess_coefficient
    disjoint_coefficient: Annotated[float, Field(ge=0.0)] = _SPECIATION.disjoint_coefficient
    weight_coefficient: Annotated[float, Field(ge=0.0)] = _SPECIATION.weight_coefficient
    normalise_from: Annotated[StrictInt, Field(ge=0)] = _SPECIATION.normalise_from
    threshold: Annotated[float, Field(gt=0.0)] = _SPECIATION.threshold
    target_species: Annotated[StrictInt, Field(ge=1)] | None = _SPECIATION.target_species
    threshold_step: Annotated[float, Field(gt=0.0)] = _SPECIATION.threshold_step
    threshold_min: Annotated[float, Field(gt=0.0)] = _SPECIATION.threshold_min


class ReproductionSection(_Section):
    """How each species makes its children (9B.4): elites, survivors, crossover, stagnation."""

    elite: Annotated[StrictInt, Field(ge=0)] = _REPRODUCTION.elite
    elite_min_size: Annotated[StrictInt, Field(ge=1)] = _REPRODUCTION.elite_min_size
    survival_rate: Annotated[float, Field(gt=0.0, le=1.0)] = _REPRODUCTION.survival_rate
    min_parents: Annotated[StrictInt, Field(ge=1)] = _REPRODUCTION.min_parents
    crossover_rate: Rate = _REPRODUCTION.crossover_rate
    disable_rate: Rate = _REPRODUCTION.disable_rate
    stagnation_limit: Annotated[StrictInt, Field(ge=1)] = _REPRODUCTION.stagnation_limit
    protected_species: Annotated[StrictInt, Field(ge=1)] = _REPRODUCTION.protected_species


class MutationSection(_Section):
    """NEAT's mutations (9B.3): per-gene perturb or replace, add node, add connection."""

    perturb_rate: Rate = _MUTATION.perturb_rate
    replace_rate: Rate = _MUTATION.replace_rate
    strength: Annotated[float, Field(ge=0.0)] = _MUTATION.strength
    weight_limit: Annotated[float, Field(ge=0.0)] | None = _MUTATION.weight_limit
    add_node_rate: Rate = _MUTATION.add_node_rate
    add_connection_rate: Rate = _MUTATION.add_connection_rate

    @model_validator(mode="after")
    def _rates(self) -> "MutationSection":
        if self.perturb_rate + self.replace_rate > 1.0 + 1e-12:
            raise ValueError(
                f"perturb_rate + replace_rate must be at most 1, got "
                f"{self.perturb_rate} + {self.replace_rate}"
            )
        return self


class NeatRunConfig(_Section):
    """A complete NEAT run (task 9B.4a, ADR-080): one unit is one generation."""

    method: Literal["neat"]
    seed: Annotated[StrictInt, Field(ge=0)] = 0
    tag: str = Field("default", pattern=r"^[A-Za-z0-9_-]+$")
    network: NeatNetworkSection = Field(default_factory=NeatNetworkSection)
    population: NeatPopulationSection = Field(default_factory=NeatPopulationSection)
    speciation: SpeciationSection = Field(default_factory=SpeciationSection)
    reproduction: ReproductionSection = Field(default_factory=ReproductionSection)
    mutation: MutationSection = Field(default_factory=MutationSection)
    fitness: FitnessSection = Field(default_factory=FitnessSection)
    budget: BudgetSection
    exams: bool = True

    @model_validator(mode="after")
    def _starts_fixed(self) -> "NeatRunConfig":
        _fixed_starts(self.fitness, "NEAT")
        _no_disturb(self.fitness, "NEAT")
        return self


Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+$")]


class DataSection(_Section):
    """Imitation: which demonstration dataset, and the share of its episodes held back.

    ``dataset`` is a dataset id or a ``<teacher>-<tag>`` selector (the newest such dataset);
    ``sha256`` (optional) is the checksum the dataset must have, filled in by the runner.
    """

    dataset: Name
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    val_fraction: float = Field(0.2, ge=0.0, lt=1.0)


class ImitationTrainingSection(_Section):
    """Imitation: how many epochs, the loss and the minibatch size."""

    epochs: Annotated[StrictInt, Field(ge=1)]
    loss: str = "mse"
    batch_size: Annotated[StrictInt, Field(ge=1)] = 256

    @field_validator("loss")
    @classmethod
    def _loss(cls, v: str) -> str:
        return _one_of(v, LOSSES, "loss")


class ImitationRunConfig(_Section):
    """A complete behavioural-cloning run (task 6.3)."""

    method: Literal["imitation"]
    seed: Annotated[StrictInt, Field(ge=0)] = 0
    tag: str = Field("default", pattern=r"^[A-Za-z0-9_-]+$")
    network: DrivingNetworkSection = Field(default_factory=DrivingNetworkSection)
    data: DataSection
    training: ImitationTrainingSection
    optimizer: OptimizerSection
    checkpoint_every: Annotated[StrictInt, Field(ge=1)] | None = None
    exams: bool = True


class DaggerTrainingSection(_Section):
    """DAgger: the epochs of every round, the loss and the minibatch size."""

    epochs_per_round: Annotated[StrictInt, Field(ge=1)] = 30
    loss: str = "mse"
    batch_size: Annotated[StrictInt, Field(ge=1)] = 256

    @field_validator("loss")
    @classmethod
    def _loss(cls, v: str) -> str:
        return _one_of(v, LOSSES, "loss")


class DaggerSection(_Section):
    """DAgger: how many rounds (the run's units), where the network drives when collecting
    (a training track, R fresh random starts per round, moved sideways by up to
    ±``start_lateral_m`` and turned by up to ±``start_heading_rad``) and each drive's goal in
    laps. The start ranges came with the task 6.6 follow-up (ADR-050).

    ``tracks`` (limitation L5.1b, ADR-108) lists several training roads instead of the one
    ``track``: collection car c then drives road c mod K, so at most R roads.

    ``expert`` (limitation L5.3, ADR-112) says which scripted expert labels the collected
    states: the first one on the ``centre`` line (the default), or a ``racing`` expert. It should
    be the one that recorded ``data.dataset``, or the two would teach different lines."""

    rounds: Annotated[StrictInt, Field(ge=1)]
    track: str | None = TRAINING_TRACK
    tracks: list[Annotated[str, Field(pattern=ROAD_NAME)]] | None = Field(None, min_length=1)
    random_starts: Annotated[StrictInt, Field(ge=1)] = 10
    target_laps: Annotated[StrictInt, Field(ge=1)] = 2
    start_lateral_m: float = Field(RANDOM_START_LATERAL, ge=0.0, le=4.5)
    start_heading_rad: float = Field(RANDOM_START_HEADING, ge=0.0, le=math.pi / 4)
    expert: Literal["centre", "racing", "racing_full"] = "centre"

    @field_validator("track")
    @classmethod
    def _training_track(cls, v: str | None) -> str | None:
        if v is not None and _track_split(v) != "train":
            raise ValueError(
                f"{v!r} is a held-out track; DAgger may only drive training tracks "
                "(EXPERIMENT_PROTOCOL rule 7)"
            )
        return v

    @field_validator("tracks")
    @classmethod
    def _training_tracks(cls, v: list[str] | None) -> list[str] | None:
        return None if v is None else [_training_road(name, "DAgger") for name in v]

    @model_validator(mode="after")
    def _roads(self) -> "DaggerSection":
        _one_road_or_several(self, self.random_starts, "random starts")
        return self

    @property
    def roads(self) -> list[str]:
        """The collection roads, in order: ``tracks``, or the one ``track``."""
        return list(self.tracks) if self.tracks is not None else [str(self.track)]


class DaggerRunConfig(_Section):
    """A complete DAgger run (task 6.6, ADR-049)."""

    method: Literal["dagger"]
    seed: Annotated[StrictInt, Field(ge=0)] = 0
    tag: str = Field("default", pattern=r"^[A-Za-z0-9_-]+$")
    network: DrivingNetworkSection = Field(default_factory=DrivingNetworkSection)
    data: DataSection
    training: DaggerTrainingSection = Field(default_factory=DaggerTrainingSection)
    dagger: DaggerSection
    optimizer: OptimizerSection
    checkpoint_every: Annotated[StrictInt, Field(ge=1)] | None = None
    exams: bool = True


# --- reinforcement learning (task 10.7b, ADR-085) ---

_RL = ReinforceSettings()  # the RL learners' defaults live in learn/rl/
_AC = ActorCriticSettings()
_PPO = PPOSettings()
RL_CARS = 20  # cars per rollout, as in the 10.5-10.7 checks (ADR-085, D4A)


class EnvironmentSection(_Section):
    """Where an RL policy drives: N cars on a training track, each episode ``target_laps`` laps,
    from random starts moved sideways by up to ``start_lateral`` m and turned by up to
    ``start_heading`` rad (DAgger's recipe, ADR-044), at rest.

    ``tracks`` (limitation L5.1a, ADR-106) lists several training roads instead of the one
    ``track``: car i then drives road i mod K.

    ``disturb`` (limitation L12.2, ADR-147): every car of every episode gets its own practice car
    and sensor errors (:class:`DisturbSection`). Stored in a run's config only when given."""

    track: str | None = TRAINING_TRACK
    tracks: list[Annotated[str, Field(pattern=ROAD_NAME)]] | None = Field(None, min_length=1)
    cars: Annotated[StrictInt, Field(ge=1)] = RL_CARS
    target_laps: Annotated[StrictInt, Field(ge=1)] = 2
    start_lateral: Annotated[float, Field(ge=0.0, lt=2.5)] = TRACK_START_LATERAL
    start_heading: Annotated[float, Field(ge=0.0, le=math.pi)] = TRACK_START_HEADING
    disturb: DisturbSection | None = None  # practice under change (L12.2, ADR-147)

    @field_validator("track")
    @classmethod
    def _training_track(cls, v: str | None) -> str | None:
        return None if v is None else _training_road(v, "reinforcement learning")

    @field_validator("tracks")
    @classmethod
    def _training_tracks(cls, v: list[str] | None) -> list[str] | None:
        return None if v is None else [_training_road(n, "reinforcement learning") for n in v]

    @model_validator(mode="after")
    def _roads(self) -> "EnvironmentSection":
        _one_road_or_several(self, self.cars, "cars")
        return self

    @property
    def roads(self) -> list[str]:
        """The training roads, in order: ``tracks``, or the one ``track``."""
        return list(self.tracks) if self.tracks is not None else [str(self.track)]


class RewardSection(_Section):
    """The step reward r = k * ds - C * crashed - b * |e| (reward v1: k = 0.1 per metre, C = 5 and
    b = 0, ADR-083; the centring penalty b per metre off-centre per step, ADR-087). ``crash_growth``
    p_g (limitation L10.2, ADR-136): the crash fine grows as C * min(1, p / p_g) with the budget
    share p; null, the default, keeps it at C from the start. ``finish_bonus`` beta (limitation
    L10.4, ADR-137): beta * k * n * L * (1 - t / T) in the step a car finishes; 0, the default, is
    reward v1. ``finish_only`` (limitation L11.3, ADR-142): only that bonus is paid, every other
    step 0; it needs ``finish_bonus`` above 0, ``crash_penalty`` and ``centre_penalty`` 0 and no
    ``crash_growth``; false, the default, is reward v1."""

    progress_scale: Annotated[float, Field(gt=0.0)] = REWARD_V1.progress_scale
    crash_penalty: Annotated[float, Field(ge=0.0)] = REWARD_V1.crash_penalty
    centre_penalty: Annotated[float, Field(ge=0.0)] = REWARD_V1.centre_penalty
    crash_growth: Annotated[float, Field(gt=0.0, le=1.0)] | None = None
    finish_bonus: Annotated[float, Field(ge=0.0)] = REWARD_V1.finish_bonus
    finish_only: bool = False

    @model_validator(mode="after")
    def _finish_only(self) -> "RewardSection":
        if self.finish_only:
            if not self.finish_bonus > 0.0:
                raise ValueError("reward.finish_only needs reward.finish_bonus above 0")
            if self.crash_penalty != 0.0 or self.centre_penalty != 0.0:
                raise ValueError(
                    "reward.finish_only needs reward.crash_penalty and reward.centre_penalty 0"
                )
            if self.crash_growth is not None:
                raise ValueError("reward.finish_only pays no crash fine to grow (crash_growth)")
        return self


_SHRINK = NoiseShrink(budget_units=1)  # the shrink's defaults (the budget comes from the run)


class ShrinkSection(_Section):
    """A ceiling on sigma that shrinks over the budget (limitation L10.1a, ADR-133): sigma_max
    until the budget share ``start``, then falling geometrically to ``final_std`` at ``end``."""

    start: Annotated[float, Field(ge=0.0, lt=1.0)] = _SHRINK.start
    end: Annotated[float, Field(gt=0.0, le=1.0)] = _SHRINK.end
    final_std: Annotated[float, Field(gt=0.0)] = _SHRINK.final_std

    @model_validator(mode="after")
    def _ordered(self) -> "ShrinkSection":
        if not self.start < self.end:
            raise ValueError(f"need start < end, got {self.start}, {self.end}")
        return self


class PolicySection(_Section):
    """The Gaussian policy's spread: sigma at the start, whether log sigma is learned, the
    range [min_std, max_std] it is kept in, whether that range shrinks toward the end of
    the budget (``shrink``, default null: never), and whether the noise goes in before the
    output tanh so no action leaves [-1, 1] (``squash``, default false; L10.6, ADR-135)."""

    initial_std: Annotated[float, Field(gt=0.0)] = _RL.initial_std
    learn_std: bool = _RL.learn_std
    min_std: Annotated[float, Field(gt=0.0)] = _RL.min_std
    max_std: Annotated[float, Field(gt=0.0)] = _RL.max_std
    shrink: ShrinkSection | None = None
    squash: bool = False

    @model_validator(mode="after")
    def _ordered(self) -> "PolicySection":
        if not self.min_std <= self.initial_std <= self.max_std:
            raise ValueError(
                "need min_std <= initial_std <= max_std, got "
                f"{self.min_std}, {self.initial_std}, {self.max_std}"
            )
        if self.shrink is not None and self.shrink.final_std > self.max_std:
            raise ValueError(
                f"shrink.final_std {self.shrink.final_std} is above max_std {self.max_std}"
            )
        return self


def _shrink_budget(config: Any) -> Any:
    """A shrinking sigma needs a budget it can measure: units or environment steps."""
    budget = config.budget
    if budget.units is not None or budget.env_steps is not None:
        return config
    for name, value in (
        ("policy.shrink", config.policy.shrink),
        ("reward.crash_growth", config.reward.crash_growth),
    ):
        if value is not None:
            raise ValueError(
                f"{name} needs budget.units or budget.env_steps (a clock is not repeatable)"
            )
    return config


def _squash_output(config: Any) -> Any:
    """Squashed noise goes in before the network's output tanh, so it needs one (ADR-135)."""
    if config.policy.squash and config.network.output_activation != "tanh":
        raise ValueError(
            "policy.squash needs network.output_activation tanh, got "
            f"{config.network.output_activation!r}"
        )
    return config


class ReturnsSection(_Section):
    """The discount gamma of the returns the actor-critic and PPO learn from."""

    gamma: Annotated[float, Field(ge=0.0, le=1.0)] = _RL.gamma


class ReinforceReturnsSection(ReturnsSection):
    """REINFORCE's returns: gamma, and whether each step is weighted by the return after it
    (reward_to_go) or by its episode's whole return (episode)."""

    weighting: str = _RL.weighting

    @field_validator("weighting")
    @classmethod
    def _weighting(cls, v: str) -> str:
        return _one_of(v, WEIGHTINGS, "weighting")


def _critic_optimizer() -> AdamSection:
    """The critic's default step: Adam at the actor-critic's critic learning rate."""
    return AdamSection(name="adam", learning_rate=_AC.critic_learning_rate)


class CriticSection(NetworkSection):
    """The critic: a value network (7 inputs, 1 output, linear by default), its K full-batch
    steps per rollout and its own optimizer."""

    layer_sizes: list[Annotated[StrictInt, Field(ge=1)]] = Field(
        default_factory=lambda: list(_AC.critic_spec.layer_sizes), min_length=2
    )
    hidden_activation: str = _AC.critic_spec.hidden_activation
    output_activation: str = _AC.critic_spec.output_activation
    init_scheme: str = _AC.critic_init
    steps: Annotated[StrictInt, Field(ge=1)] = _AC.critic_steps
    optimizer: OptimizerSection = Field(default_factory=_critic_optimizer)

    @field_validator("layer_sizes")
    @classmethod
    def _values(cls, v: list[int]) -> list[int]:
        if (v[0], v[-1]) != (OBSERVATION_SIZE, 1):
            raise ValueError(
                f"a critic needs {OBSERVATION_SIZE} inputs first and 1 output last, got {v}"
            )
        return v


class KeepFramesSection(_Section):
    """The teacher's frames PPO keeps in its actor's loss (limitation L11.1, ADR-140): the
    ``dataset`` (an id or a ``<teacher>-<tag>`` selector, pinned with its ``sha256`` by the runner,
    as imitation's), the weight ``coef`` lambda of its imitation loss and the frames drawn per
    minibatch step, ``batch_size`` B."""

    dataset: Name
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    coef: Annotated[float, Field(ge=0.0)]
    batch_size: Annotated[StrictInt, Field(ge=1)] = 256


class PPOSection(_Section):
    """PPO's own settings: GAE's lambda, the clip epsilon, K epochs of M minibatches, the
    entropy coefficient c_H, whether the advantages are normalised per rollout, the teacher's
    frames kept in the loss (``keep_frames``, default null; L11.1, ADR-140) and the updates in
    which only the critic learns (``critic_warmup`` k, default 0; L11.2, ADR-141)."""

    gae_lambda: Annotated[float, Field(ge=0.0, le=1.0)] = _PPO.gae_lambda
    clip_epsilon: Annotated[float, Field(gt=0.0)] = _PPO.clip_epsilon
    epochs: Annotated[StrictInt, Field(ge=1)] = _PPO.epochs
    minibatches: Annotated[StrictInt, Field(ge=1)] = _PPO.minibatches
    entropy_coef: Annotated[float, Field(ge=0.0)] = _PPO.entropy_coef
    normalize_advantages: bool = _PPO.normalize_advantages
    keep_frames: KeepFramesSection | None = None
    critic_warmup: Annotated[StrictInt, Field(ge=0)] = _PPO.critic_warmup


def _actor_optimizer(learning_rate: float):
    """A default factory: the actor's Adam at ``learning_rate``."""
    return lambda: AdamSection(name="adam", learning_rate=learning_rate)


class ReinforceRunConfig(_Section):
    """A complete REINFORCE run (task 10.7b, ADR-085): one unit is one policy update."""

    method: Literal["reinforce"]
    seed: Annotated[StrictInt, Field(ge=0)] = 0
    tag: str = Field("default", pattern=r"^[A-Za-z0-9_-]+$")
    network: DrivingNetworkSection = Field(default_factory=DrivingNetworkSection)
    environment: EnvironmentSection = Field(default_factory=EnvironmentSection)
    reward: RewardSection = Field(default_factory=RewardSection)
    policy: PolicySection = Field(default_factory=PolicySection)
    returns: ReinforceReturnsSection = Field(default_factory=ReinforceReturnsSection)
    optimizer: OptimizerSection = Field(default_factory=_actor_optimizer(_RL.learning_rate))
    budget: BudgetSection
    exams: bool = True

    @model_validator(mode="after")
    def _shrink(self) -> "ReinforceRunConfig":
        return _squash_output(_shrink_budget(self))


class ActorCriticRunConfig(_Section):
    """A complete actor-critic run (task 10.7b, ADR-085): one unit is one policy update."""

    method: Literal["actor_critic"]
    seed: Annotated[StrictInt, Field(ge=0)] = 0
    tag: str = Field("default", pattern=r"^[A-Za-z0-9_-]+$")
    network: DrivingNetworkSection = Field(default_factory=DrivingNetworkSection)
    environment: EnvironmentSection = Field(default_factory=EnvironmentSection)
    reward: RewardSection = Field(default_factory=RewardSection)
    policy: PolicySection = Field(default_factory=PolicySection)
    returns: ReturnsSection = Field(default_factory=ReturnsSection)
    optimizer: OptimizerSection = Field(default_factory=_actor_optimizer(_AC.learning_rate))
    critic: CriticSection = Field(default_factory=CriticSection)
    budget: BudgetSection
    exams: bool = True

    @model_validator(mode="after")
    def _shrink(self) -> "ActorCriticRunConfig":
        return _squash_output(_shrink_budget(self))


class PPORunConfig(_Section):
    """A complete PPO run (task 10.7b, ADR-085): one unit is one policy update."""

    method: Literal["ppo"]
    seed: Annotated[StrictInt, Field(ge=0)] = 0
    tag: str = Field("default", pattern=r"^[A-Za-z0-9_-]+$")
    network: DrivingNetworkSection = Field(default_factory=DrivingNetworkSection)
    environment: EnvironmentSection = Field(default_factory=EnvironmentSection)
    reward: RewardSection = Field(default_factory=RewardSection)
    policy: PolicySection = Field(default_factory=PolicySection)
    returns: ReturnsSection = Field(default_factory=ReturnsSection)
    pretrained: PretrainedSection | None = None
    optimizer: OptimizerSection = Field(default_factory=_actor_optimizer(_PPO.learning_rate))
    critic: CriticSection = Field(default_factory=CriticSection)
    ppo: PPOSection = Field(default_factory=PPOSection)
    budget: BudgetSection
    exams: bool = True

    @model_validator(mode="after")
    def _shrink(self) -> "PPORunConfig":
        return _squash_output(_shrink_budget(self))


RLRunConfig = ReinforceRunConfig | ActorCriticRunConfig | PPORunConfig
RL_METHODS = ("reinforce", "actor_critic", "ppo")

RunConfig = (
    ToyRunConfig
    | RandomSearchRunConfig
    | ImitationRunConfig
    | DaggerRunConfig
    | GARunConfig
    | ESRunConfig
    | NeatRunConfig
    | ReinforceRunConfig
    | ActorCriticRunConfig
    | PPORunConfig
)
METHODS = ("toy", "random_search", "imitation", "dagger", "ga", "es", "neat", *RL_METHODS)
_MODELS: dict[str, type[_Section]] = {
    "random_search": RandomSearchRunConfig,
    "imitation": ImitationRunConfig,
    "dagger": DaggerRunConfig,
    "ga": GARunConfig,
    "es": ESRunConfig,
    "neat": NeatRunConfig,
    "reinforce": ReinforceRunConfig,
    "actor_critic": ActorCriticRunConfig,
    "ppo": PPORunConfig,
}
# methods whose --units sets budget.units (RL: one unit is one policy update)
_BY_UNITS = ("random_search", "ga", "es", "neat", *RL_METHODS)


# --- reading ---


def _format_errors(exc: ValidationError) -> list[str]:
    """One "field.path: message" line per problem, in plain words."""
    problems = []
    for err in exc.errors():
        loc = [str(p) for p in err["loc"]]
        for i in range(len(loc) - 1):  # optimizer, critic.optimizer
            if loc[i] == "optimizer" and loc[i + 1] in OPTIMIZER_SECTIONS:
                loc.pop(i + 1)  # Pydantic adds the chosen optimizer's name; the file has none
                break
        valid = ", ".join(OPTIMIZERS)
        if err["type"] == "extra_forbidden":
            message = "unknown field (not allowed here)"
        elif err["type"] == "union_tag_invalid":  # optimizer.name is not a known optimizer
            loc.append("name")
            message = f"unknown optimizer {err['ctx']['tag']!r}; valid: {valid}"
        elif err["type"] == "union_tag_not_found":  # optimizer.name is missing
            loc.append("name")
            message = f"Field required (one of {valid})"
        else:
            message = err["msg"].removeprefix("Value error, ")
        problems.append(f"{'.'.join(loc) or 'config'}: {message}")
    return problems


def _is_flat_toy_config(data: dict) -> bool:
    """A Phase 3 run-folder config: the learner's flat dictionary, without ``method``."""
    return "method" not in data and "layer_sizes" in data


def parse_config(
    data: Any,
    *,
    seed: int | None = None,
    tag: str | None = None,
    epochs: int | None = None,
    units: int | None = None,
    pretrained: str | None = None,
    source: str = "config",
) -> RunConfig:
    """Validate ``data`` (a parsed YAML mapping) and return the config.

    ``seed``, ``tag``, ``epochs`` (toy and imitation: training.epochs) and ``units`` (random
    search, GA, ES and NEAT: budget.units; DAgger: dagger.rounds) override the file's values when
    given. ``pretrained`` (GA and PPO) replaces the whole ``pretrained`` section by that run at its
    training-track checkpoint.
    A Phase 3 flat config is converted first. Raises ``ConfigError`` listing every problem.
    """
    if not isinstance(data, dict):
        raise ConfigError(["the file must contain a mapping (field: value lines)"], source)
    if _is_flat_toy_config(data):
        try:
            data = resolved_from_toy_config(ToyConfig.from_dict(data))
        except (TypeError, ValueError) as exc:
            raise ConfigError([f"old flat toy config: {exc}"], source) from None
    data = {**data}
    if seed is not None:
        data["seed"] = seed
    if tag is not None:
        data["tag"] = tag
    if pretrained is not None:
        data["pretrained"] = {"run": pretrained}
    method = data.get("method")
    if epochs is not None:
        if method in (*_BY_UNITS, "dagger"):
            raise ConfigError(["--epochs is for toy and imitation configs; use --units"], source)
        training = data.get("training")
        data["training"] = (
            {**training, "epochs": epochs} if isinstance(training, dict) else training
        )
    if units is not None and method == "dagger":  # a DAgger run's units are its rounds
        section = data.get("dagger")
        data["dagger"] = (
            {**section, "rounds": units} if isinstance(section, dict) else {"rounds": units}
        )
    elif units is not None:
        if method not in _BY_UNITS:
            raise ConfigError(
                [
                    "--units is for random_search, ga, es, neat, reinforce, actor_critic, ppo "
                    "and dagger configs; use --epochs"
                ],
                source,
            )
        budget = data.get("budget")
        data["budget"] = (
            {**budget, "units": units} if isinstance(budget, dict) else {"units": units}
        )
    # Any other method is read as a toy config, so a missing or unknown method gets the same
    # message as before random search existed.
    model = _MODELS.get(method, ToyRunConfig) if isinstance(method, str) else ToyRunConfig
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(_format_errors(exc), source) from None


def load_config(
    path: str | Path,
    *,
    seed: int | None = None,
    tag: str | None = None,
    epochs: int | None = None,
    units: int | None = None,
    pretrained: str | None = None,
) -> RunConfig:
    """Read and validate the YAML config file at ``path`` (overrides as in :func:`parse_config`)."""
    path = Path(path)
    source = path.name
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError([f"cannot read the file: {exc.strerror or exc}"], source) from None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f"line {mark.line + 1}" if mark is not None else "the file"
        problem = getattr(exc, "problem", None) or exc
        raise ConfigError([f"not valid YAML at {where}: {problem}"], source) from None
    if data is None:
        raise ConfigError(["the file is empty"], source)
    return parse_config(
        data,
        seed=seed,
        tag=tag,
        epochs=epochs,
        units=units,
        pretrained=pretrained,
        source=source,
    )


# --- converting ---


def resolved(config: RunConfig) -> dict[str, Any]:
    """The config as plain data with every default written out (what a run folder stores).

    The exceptions: an optimizer section's ``lr_half_life`` and ``weight_decay`` are written
    only when they are switched on (``DECAY_DEFAULTS``, ADR-103), a toy config's
    ``training.val_split`` only when it is ``balanced`` (ADR-104), and ``fitness.tracks``,
    ``environment.tracks`` or ``dagger.tracks`` only when a list of roads is given (ADR-106,
    ADR-108), ``network.blind_inputs`` only when it names an input (ADR-111), ``policy.shrink``
    only when it is set (ADR-133), ``policy.squash`` only when true (ADR-135),
    ``reward.crash_growth`` only when it is set (ADR-136), ``reward.finish_bonus`` only when above
    0 (ADR-137), ``reward.finish_only`` only when true (ADR-142), ``ppo.keep_frames`` only when
    it is set (ADR-140), ``ppo.critic_warmup`` only when above 0 (ADR-141),
    ``dagger.expert`` only when a racing expert labels (ADR-112), ``fitness.starts`` only when
    fresh (ADR-123), ``variation.mutation_relative`` only when above 0 (ADR-126), and
    ``fitness.disturb``, ``environment.disturb`` and a GA's or ES's ``checkpoint_every`` only when
    given (ADR-147), so a run without them stores the same config as before they existed.
    """
    data = _drop_decay_defaults(config.model_dump(mode="json"))
    network = data.get("network")
    if isinstance(network, dict) and network.get("blind_inputs", 0) == []:
        del network["blind_inputs"]
    for name in ("fitness", "environment", "dagger"):  # one road: stored as before (ADR-106)
        section = data.get(name)
        if isinstance(section, dict) and section.get("tracks", 0) is None:
            del section["tracks"]
    fitness = data.get("fitness")
    if isinstance(fitness, dict) and fitness.get("starts") == "fixed":  # as before L7.1
        del fitness["starts"]
    for name in ("fitness", "environment"):  # practice under change off: as before L12.2
        section = data.get(name)
        if isinstance(section, dict) and section.get("disturb", 0) is None:
            del section["disturb"]
    if data.get("method") in ("ga", "es") and data.get("checkpoint_every", 0) is None:
        del data["checkpoint_every"]  # as before L12.2
    variation = data.get("variation")
    if isinstance(variation, dict) and variation.get("mutation_relative") == 0.0:  # before L7.4
        del variation["mutation_relative"]
    dagger = data.get("dagger")
    if isinstance(dagger, dict) and dagger.get("expert") == "centre":
        del dagger["expert"]
    policy = data.get("policy")
    if isinstance(policy, dict) and policy.get("shrink", 0) is None:  # as before L10.1a
        del policy["shrink"]
    if isinstance(policy, dict) and policy.get("squash") is False:  # as before L10.6
        del policy["squash"]
    ppo = data.get("ppo")
    if isinstance(ppo, dict) and ppo.get("keep_frames", 0) is None:  # as before L11.1
        del ppo["keep_frames"]
    if isinstance(ppo, dict) and ppo.get("critic_warmup") == 0:  # as before L11.2
        del ppo["critic_warmup"]
    reward = data.get("reward")
    if isinstance(reward, dict) and reward.get("crash_growth", 0) is None:  # as before L10.2
        del reward["crash_growth"]
    if isinstance(reward, dict) and reward.get("finish_bonus") == 0.0:  # as before L10.4
        del reward["finish_bonus"]
    if isinstance(reward, dict) and reward.get("finish_only") is False:  # as before L11.3
        del reward["finish_only"]
    training = data.get("training") if data.get("method") == "toy" else None
    if isinstance(training, dict) and training.get("val_split") == "random":
        del training["val_split"]
    return data


def _drop_decay_defaults(data: Any) -> Any:
    """``data`` with every optimizer section's decay settings removed where they are off."""
    if isinstance(data, dict):
        out = {k: _drop_decay_defaults(v) for k, v in data.items()}
        if out.get("name") in OPTIMIZER_SECTIONS and "learning_rate" in out:
            for key, default in DECAY_DEFAULTS.items():
                if key in out and out[key] == default:
                    del out[key]
        return out
    if isinstance(data, list):
        return [_drop_decay_defaults(v) for v in data]
    return data


def optimizer_settings(opt: _OptimizerSection) -> dict[str, Any]:
    """An optimizer section's settings besides its name and rate, for ``make_optimizer``: its own
    (such as Adam's betas), plus ``lr_half_life`` and ``weight_decay`` only when they are on."""
    return {
        k: v
        for k, v in opt.model_dump().items()
        if k not in ("name", "learning_rate")
        and not (k in DECAY_DEFAULTS and v == DECAY_DEFAULTS[k])
    }


def to_toy_config(config: ToyRunConfig) -> ToyConfig:
    """The learner's flat ``ToyConfig`` for this config."""
    opt = config.optimizer
    settings = optimizer_settings(opt)
    return ToyConfig(
        task=config.task,
        layer_sizes=tuple(config.network.layer_sizes),
        hidden_activation=config.network.hidden_activation,
        output_activation=config.network.output_activation,
        learning_rate=opt.learning_rate,
        epochs=config.training.epochs,
        seed=config.seed,
        loss=config.training.loss,
        init_scheme=config.network.init_scheme,
        tag=config.tag,
        optimizer=opt.name,
        optimizer_settings=settings,
        batch_size=config.training.batch_size,
        val_fraction=config.training.val_fraction,
        val_split=config.training.val_split,
    )


def to_random_search_settings(config: RandomSearchRunConfig) -> RandomSearchSettings:
    """The learner's ``RandomSearchSettings`` for this config."""
    net = config.network
    return RandomSearchSettings(
        spec=NetworkSpec(
            layer_sizes=tuple(net.layer_sizes),
            hidden_activation=net.hidden_activation,
            output_activation=net.output_activation,
        ),
        init_scheme=net.init_scheme,
        candidates=config.search.candidates_per_unit,
        start_fractions=tuple(config.fitness.start_fractions),
        lateral_offsets=tuple(config.fitness.lateral_offsets),
        target_laps=config.fitness.target_laps,
        fitness_formula=config.fitness.formula,
    )


def to_ga_settings(config: GARunConfig) -> GASettings:
    """The learner's ``GASettings`` (with its ``BreedingSettings``) for this config."""
    net, sel, var = config.network, config.selection, config.variation
    return GASettings(
        spec=NetworkSpec(
            layer_sizes=tuple(net.layer_sizes),
            hidden_activation=net.hidden_activation,
            output_activation=net.output_activation,
        ),
        population=config.population.size,
        init_scheme=net.init_scheme,
        start_fractions=tuple(config.fitness.start_fractions),
        lateral_offsets=tuple(config.fitness.lateral_offsets),
        target_laps=config.fitness.target_laps,
        fitness_formula=config.fitness.formula,
        blind_inputs=net.blind_indices,
        starts=config.fitness.starts,
        disturb=_ranges(config.fitness.disturb),
        breeding=BreedingSettings(
            elite=config.population.elite,
            selection=sel.method,
            tournament_size=sel.tournament_size,
            rank_pressure=sel.rank_pressure,
            crossover_rate=var.crossover_rate,
            mutation_rate=var.mutation_rate,
            mutation_strength=var.mutation_strength,
            mutation_relative=var.mutation_relative,
        ),
    )


def to_es_settings(config: ESRunConfig) -> ESSettings:
    """The learner's ``ESSettings`` for this config (the optimizer's own settings, such as Adam's
    beta1, beta2 and eps, pass through as ``optimizer_settings``)."""
    net, es, opt = config.network, config.es, config.optimizer
    settings = optimizer_settings(opt)
    return ESSettings(
        spec=NetworkSpec(
            layer_sizes=tuple(net.layer_sizes),
            hidden_activation=net.hidden_activation,
            output_activation=net.output_activation,
        ),
        init_scheme=net.init_scheme,
        population=es.population,
        sigma=es.sigma,
        antithetic=es.antithetic,
        shaping=es.shaping,
        rewind_after=es.rewind_after,
        examine_final=es.examine_final,
        disturb=_ranges(config.fitness.disturb),
        optimizer=opt.name,
        learning_rate=opt.learning_rate,
        optimizer_settings=settings,
        start_fractions=tuple(config.fitness.start_fractions),
        lateral_offsets=tuple(config.fitness.lateral_offsets),
        target_laps=config.fitness.target_laps,
        fitness_formula=config.fitness.formula,
    )


def _optimizer_parts(opt) -> tuple[str, float, dict[str, float]]:
    """An optimizer section as (name, learning rate, its own settings such as Adam's betas)."""
    settings = optimizer_settings(opt)
    return opt.name, opt.learning_rate, settings


def _actor_settings(config: RLRunConfig) -> dict[str, Any]:
    """The settings every RL learner shares: the mean network, sigma, gamma and the actor's
    optimizer."""
    net, policy = config.network, config.policy
    name, rate, settings = _optimizer_parts(config.optimizer)
    shrink = None
    if policy.shrink is not None:
        shrink = NoiseShrink(
            start=policy.shrink.start,
            end=policy.shrink.end,
            final_std=policy.shrink.final_std,
            budget_env_steps=config.budget.env_steps,
            budget_units=config.budget.units,
        )
    growth = None
    if config.reward.crash_growth is not None:
        growth = CrashGrowth(
            share=config.reward.crash_growth,
            budget_env_steps=config.budget.env_steps,
            budget_units=config.budget.units,
        )
    return {
        "spec": NetworkSpec(
            layer_sizes=tuple(net.layer_sizes),
            hidden_activation=net.hidden_activation,
            output_activation=net.output_activation,
        ),
        "init_scheme": net.init_scheme,
        "gamma": config.returns.gamma,
        "initial_std": policy.initial_std,
        "learn_std": policy.learn_std,
        "min_std": policy.min_std,
        "max_std": policy.max_std,
        "optimizer": name,
        "learning_rate": rate,
        "optimizer_settings": settings,
        "blind_inputs": net.blind_indices,
        "shrink": shrink,
        "squash": policy.squash,
        "crash_growth": growth,
        "disturb": _ranges(config.environment.disturb),
    }


def _ranges(section: DisturbSection | None) -> DisturbRanges | None:
    """A ``disturb`` section's ranges, or None when the option is off (L12.2)."""
    return None if section is None else section.ranges()


def _critic_settings(config: ActorCriticRunConfig | PPORunConfig) -> dict[str, Any]:
    """The critic's settings of an actor-critic or PPO config."""
    critic = config.critic
    name, rate, settings = _optimizer_parts(critic.optimizer)
    return {
        "critic_spec": NetworkSpec(
            layer_sizes=tuple(critic.layer_sizes),
            hidden_activation=critic.hidden_activation,
            output_activation=critic.output_activation,
        ),
        "critic_init": critic.init_scheme,
        "critic_optimizer": name,
        "critic_learning_rate": rate,
        "critic_optimizer_settings": settings,
        "critic_steps": critic.steps,
    }


def to_reinforce_settings(config: ReinforceRunConfig) -> ReinforceSettings:
    """The learner's ``ReinforceSettings`` for this config (task 10.7b)."""
    return ReinforceSettings(**_actor_settings(config), weighting=config.returns.weighting)


def to_actor_critic_settings(config: ActorCriticRunConfig) -> ActorCriticSettings:
    """The learner's ``ActorCriticSettings`` for this config (task 10.7b)."""
    return ActorCriticSettings(**_actor_settings(config), **_critic_settings(config))


def to_ppo_settings(config: PPORunConfig) -> PPOSettings:
    """The learner's ``PPOSettings`` for this config (task 10.7b)."""
    ppo = config.ppo
    keep = ppo.keep_frames
    return PPOSettings(
        **_actor_settings(config),
        **_critic_settings(config),
        gae_lambda=ppo.gae_lambda,
        clip_epsilon=ppo.clip_epsilon,
        epochs=ppo.epochs,
        minibatches=ppo.minibatches,
        entropy_coef=ppo.entropy_coef,
        normalize_advantages=ppo.normalize_advantages,
        keep_frames=None if keep is None else KeepFrames(keep.coef, keep.batch_size),
        critic_warmup=ppo.critic_warmup,
    )


def to_reward_params(config: RLRunConfig) -> RewardParams:
    """The step reward's k, C, b, beta and finish-only switch of an RL config."""
    reward = config.reward
    return RewardParams(
        progress_scale=reward.progress_scale,
        crash_penalty=reward.crash_penalty,
        centre_penalty=reward.centre_penalty,
        finish_bonus=reward.finish_bonus,
        finish_only=reward.finish_only,
    )


def to_neat_settings(config: NeatRunConfig) -> NeatSettings:
    """The learner's ``NeatSettings`` (with 9B.4's speciation and reproduction settings and 9B.3's
    mutation settings) for this config."""
    fit = config.fitness
    return NeatSettings(
        population=config.population.size,
        start_fractions=tuple(fit.start_fractions),
        lateral_offsets=tuple(fit.lateral_offsets),
        target_laps=fit.target_laps,
        fitness_formula=fit.formula,
        output_activation=config.network.output_activation,
        speciation=SpeciationSettings(**config.speciation.model_dump()),
        reproduction=ReproductionSettings(
            **config.reproduction.model_dump(),
            mutation=MutationSettings(**config.mutation.model_dump()),
        ),
    )


def to_imitation_settings(config: ImitationRunConfig) -> ImitationSettings:
    """The learner's ``ImitationSettings`` for this config."""
    net, opt = config.network, config.optimizer
    settings = optimizer_settings(opt)
    return ImitationSettings(
        spec=NetworkSpec(
            layer_sizes=tuple(net.layer_sizes),
            hidden_activation=net.hidden_activation,
            output_activation=net.output_activation,
        ),
        init_scheme=net.init_scheme,
        batch_size=config.training.batch_size,
        loss=config.training.loss,
        optimizer=opt.name,
        learning_rate=opt.learning_rate,
        optimizer_settings=settings,
        val_fraction=config.data.val_fraction,
        blind_inputs=net.blind_indices,
    )


# dagger.expert -> the expert's name in env/experts.py: EXPERTS
_LABELLERS = {"centre": "expert", "racing": "racing_expert", "racing_full": "racing_expert_full"}


def to_dagger_settings(config: DaggerRunConfig) -> DaggerSettings:
    """The learner's ``DaggerSettings`` for this config (the chosen expert labels with its own
    settings)."""
    net, opt = config.network, config.optimizer
    settings = optimizer_settings(opt)
    return DaggerSettings(
        imitation=ImitationSettings(
            spec=NetworkSpec(
                layer_sizes=tuple(net.layer_sizes),
                hidden_activation=net.hidden_activation,
                output_activation=net.output_activation,
            ),
            init_scheme=net.init_scheme,
            batch_size=config.training.batch_size,
            loss=config.training.loss,
            optimizer=opt.name,
            learning_rate=opt.learning_rate,
            optimizer_settings=settings,
            val_fraction=config.data.val_fraction,
            blind_inputs=net.blind_indices,
        ),
        epochs_per_round=config.training.epochs_per_round,
        random_starts=config.dagger.random_starts,
        target_laps=config.dagger.target_laps,
        start_lateral_m=config.dagger.start_lateral_m,
        start_heading_rad=config.dagger.start_heading_rad,
        expert=EXPERTS[_LABELLERS[config.dagger.expert]],
    )


def resolved_from_toy_config(toy: ToyConfig) -> dict[str, Any]:
    """The config-file form (resolved) of a learner ``ToyConfig``."""
    config = ToyRunConfig.model_validate(
        {
            "method": "toy",
            "task": toy.task,
            "seed": toy.seed,
            "tag": toy.tag,
            "network": {
                "layer_sizes": list(toy.layer_sizes),
                "hidden_activation": toy.hidden_activation,
                "output_activation": toy.output_activation,
                "init_scheme": toy.init_scheme,
            },
            "training": {
                "epochs": toy.epochs,
                "loss": toy.loss,
                "batch_size": toy.batch_size,
                "val_fraction": toy.val_fraction,
                "val_split": toy.val_split,
            },
            "optimizer": {
                "name": toy.optimizer,
                "learning_rate": toy.learning_rate,
                **toy.optimizer_settings,
            },
        }
    )
    return resolved(config)


def toy_config_from_run(data: dict[str, Any]) -> ToyConfig:
    """The ``ToyConfig`` of a run folder's ``config.yaml``, in either the new or the flat form."""
    if _is_flat_toy_config(data):
        return ToyConfig.from_dict(data)
    return to_toy_config(parse_config(data, source="run config"))
