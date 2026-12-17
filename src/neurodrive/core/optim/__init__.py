"""Optimizers: the rules that turn gradients into changes of the parameters.

Like the rest of ``core``, this package imports only NumPy and the standard library (and the
network types of ``core.nn``).

``make_optimizer`` builds an optimizer from its name, so configs can choose one by writing
``sgd``, ``momentum``, ``rmsprop`` or ``adam``. ``OPTIMIZER_SETTINGS`` lists, for each name, the
settings besides the learning rate that it accepts; every optimizer also accepts the two
``DECAY_SETTINGS``, ``lr_half_life`` and ``weight_decay`` (``decay.py``, ADR-103).
"""

from collections.abc import Mapping

from neurodrive.core.optim.adam import Adam
from neurodrive.core.optim.base import Optimizer
from neurodrive.core.optim.decay import DECAY_SETTINGS, DecayedOptimizer, with_decay
from neurodrive.core.optim.momentum import Momentum
from neurodrive.core.optim.rmsprop import RMSProp
from neurodrive.core.optim.sgd import SGD

OPTIMIZERS: dict[str, type] = {"sgd": SGD, "momentum": Momentum, "rmsprop": RMSProp, "adam": Adam}

OPTIMIZER_SETTINGS: dict[str, tuple[str, ...]] = {
    "sgd": (),
    "momentum": ("beta",),
    "rmsprop": ("rho", "eps"),
    "adam": ("beta1", "beta2", "eps"),
}


def make_optimizer(
    name: str, learning_rate: float, settings: Mapping[str, float | None] | None = None
) -> Optimizer:
    """A new optimizer called ``name`` with learning rate η = ``learning_rate``.

    ``settings`` holds that optimizer's other settings (for example ``{"beta1": 0.8}`` for Adam);
    missing ones take their defaults. Any optimizer also takes ``lr_half_life`` (the rate halves
    every h steps; None = constant) and ``weight_decay`` λ (decoupled; 0 = none): with either set
    the optimizer comes wrapped in ``DecayedOptimizer``, without them it is the plain optimizer.
    An unknown name, a setting the optimizer does not have, or an out-of-range value raises
    ``ValueError``.
    """
    if name not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {name!r}; valid names: {', '.join(OPTIMIZERS)}")
    settings = dict(settings or {})
    unknown = sorted(set(settings) - set(OPTIMIZER_SETTINGS[name]) - set(DECAY_SETTINGS))
    if unknown:
        allowed = ", ".join(OPTIMIZER_SETTINGS[name] + DECAY_SETTINGS)
        raise ValueError(f"{name} has no setting(s) {', '.join(unknown)}; allowed: {allowed}")
    half_life = settings.pop("lr_half_life", None)
    weight_decay = settings.pop("weight_decay", 0.0)
    return with_decay(OPTIMIZERS[name](learning_rate, **settings), half_life, weight_decay)


__all__ = [
    "DECAY_SETTINGS",
    "OPTIMIZERS",
    "OPTIMIZER_SETTINGS",
    "Adam",
    "DecayedOptimizer",
    "Momentum",
    "Optimizer",
    "RMSProp",
    "SGD",
    "make_optimizer",
    "with_decay",
]
