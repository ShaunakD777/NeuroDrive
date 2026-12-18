"""Learning-rate decay and weight decay, for every optimizer (limitation L4.2, ADR-103).

Two settings any optimizer accepts besides its own:

* ``lr_half_life`` h (steps; None = a constant rate). With η₀ the configured learning rate and
  t = 1, 2, 3, ... the step number, step t uses the rate

      η_t = η₀ · 2^(−(t − 1) / h),

  so the rate halves every h steps. Example: η₀ = 0.01, h = 1,000: step 1 uses 0.01, step 1,001
  uses 0.005, step 2,001 uses 0.0025. It needs no knowledge of how long the run will be.

* ``weight_decay`` λ ≥ 0 (decoupled). After the optimizer's own update θ' = θ − (its step), every
  parameter becomes θ' − η_t · λ · θ, using the parameter *before* the step and the same rate η_t.
  For plain SGD this equals adding the penalty (λ / 2)·‖θ‖² to the loss; for Adam it is "AdamW"
  (Loshchilov and Hutter, 2019): the pull towards zero is not rescaled by Adam's per-weight step
  size. Example (SGD): θ = 2, gradient 0, η = 0.1, λ = 0.5 → θ = 2 − 0.1 × 0.5 × 2 = 1.9; with no
  gradient a parameter shrinks by the factor (1 − ηλ) = 0.95 each step. Weights and biases alike.

``with_decay`` returns the optimizer unchanged when both settings are at their defaults, so every
run without them computes exactly what it did before. Otherwise it wraps the optimizer in
:class:`DecayedOptimizer`, which sets the inner optimizer's rate before each step and pulls the
result towards zero after it.
"""

from typing import Any

import numpy as np

from neurodrive.core.optim.base import Array, Optimizer

DECAY_SETTINGS: tuple[str, ...] = ("lr_half_life", "weight_decay")
"""The settings every optimizer accepts, on top of its own (``OPTIMIZER_SETTINGS``)."""

# Memory the learners save and restore by name; the wrapper passes them through to its optimizer.
_INNER_ATTRIBUTES = ("velocities", "square_averages", "first_moments", "second_moments")


def check_half_life(half_life: float | None) -> float | None:
    """Return h as a float (or None), requiring it to be finite and strictly positive."""
    if half_life is None:
        return None
    h = float(half_life)
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError(f"lr_half_life must be positive and finite (or None), got {half_life}")
    return h


def check_weight_decay(weight_decay: float) -> float:
    """Return λ as a float, requiring it to be finite and at least 0."""
    lam = float(weight_decay)
    if not np.isfinite(lam) or lam < 0.0:
        raise ValueError(f"weight_decay must be finite and at least 0, got {weight_decay}")
    return lam


def decayed_rate(base_rate: float, half_life: float | None, t: int) -> float:
    """η_t = η₀ · 2^(−(t − 1) / h) for step t ≥ 1; η₀ itself when h is None."""
    if half_life is None:
        return base_rate
    return base_rate * 2.0 ** (-(t - 1) / half_life)


class DecayedOptimizer:
    """An optimizer with a decaying learning rate and/or decoupled weight decay (see the module).

    ``t`` counts the steps taken (0 before the first). When the inner optimizer has its own step
    count (Adam), the two are the same number: setting ``t`` sets both, so a learner that saves
    and restores ``t`` resumes the schedule and Adam's bias correction together. The inner
    optimizer's memory (``velocities``, ``square_averages``, ``first_moments``,
    ``second_moments``) is read and written through this object, as if it were the optimizer.
    """

    def __init__(
        self, inner: Any, half_life: float | None = None, weight_decay: float = 0.0
    ) -> None:
        object.__setattr__(self, "inner", inner)
        self.base_learning_rate = float(inner.learning_rate)
        self.half_life = check_half_life(half_life)
        self.weight_decay = check_weight_decay(weight_decay)
        self._t = int(getattr(inner, "t", 0))

    @property
    def t(self) -> int:
        """Steps taken so far."""
        return self._t

    @t.setter
    def t(self, value: int) -> None:
        self._t = int(value)
        if hasattr(self.inner, "t"):
            self.inner.t = int(value)

    @property
    def learning_rate(self) -> float:
        """The rate the next step will use, η_(t+1)."""
        return decayed_rate(self.base_learning_rate, self.half_life, self._t + 1)

    def __getattr__(self, name: str) -> Any:
        # Only reached when normal lookup fails: the inner optimizer's memory.
        if name in _INNER_ATTRIBUTES:
            return getattr(self.inner, name)
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _INNER_ATTRIBUTES:
            setattr(self.inner, name, value)
        else:
            object.__setattr__(self, name, value)

    def reset(self) -> None:
        """Forget the inner optimizer's memory and restart the schedule at step 1."""
        if hasattr(self.inner, "reset"):
            self.inner.reset()
        self._t = 0

    def step(self, params: list[Array], grads: list[Array]) -> list[Array]:
        """One step: rate η_t, the inner optimizer's update, then θ' − η_t · λ · θ."""
        rate = decayed_rate(self.base_learning_rate, self.half_life, self._t + 1)
        self.inner.learning_rate = rate
        new = self.inner.step(params, grads)
        self._t += 1
        if hasattr(self.inner, "t"):
            self.inner.t = self._t
        if self.weight_decay > 0.0:
            shrink = rate * self.weight_decay
            new = [n - shrink * np.asarray(p, np.float64) for n, p in zip(new, params, strict=True)]
        return new


def with_decay(
    optimizer: Optimizer, half_life: float | None = None, weight_decay: float = 0.0
) -> Optimizer:
    """``optimizer`` itself when h is None and λ = 0, else wrapped in :class:`DecayedOptimizer`."""
    if check_half_life(half_life) is None and check_weight_decay(weight_decay) == 0.0:
        return optimizer
    return DecayedOptimizer(optimizer, half_life, weight_decay)
