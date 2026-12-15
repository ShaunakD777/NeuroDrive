"""Choosing a trained network from a run folder to be a teacher (task 11.1, ADR-088).

A run holds many checkpoints. Which one teaches is decided by the protocol's training-track rule,
the one Compare methods and the studies use (``compare.select_checkpoint``): the highest share of
training-track exam starts finished, then the most progress there, then the earliest. It reads no
held-out number, so the student inherits no peeking. A caller may name a unit instead.

The teacher's price goes with it, read from the run's own metrics lines at that unit: environment
steps, demonstration frames and teacher queries, plus the selection steps S the rule had to read
(0 when the caller named the unit). Example: a GA run whose best training-track checkpoint is
generation 11, after 2,818,273 car-steps, gives ``unit`` 11 and ``cost.env_steps`` 2,818,273.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from neurodrive.core.nn.dag import DagNetwork
from neurodrive.core.nn.network import Network
from neurodrive.env.policies import network_policy
from neurodrive.experiment.compare import (
    budget_at,
    run_series,
    select_checkpoint,
    selection_steps,
)
from neurodrive.experiment.store import RunStore

_COST = ("env_steps", "demo_frames", "teacher_queries")


@dataclass(frozen=True)
class Teacher:
    """A network that will teach, and ``source``: where it came from and what it cost (the
    dataset's ``teacher.params``, JSON-friendly)."""

    network: Network | DagNetwork
    source: dict[str, Any]


def network_teacher(run: str | Path, unit: int | None = None) -> Teacher:
    """The teacher in run folder ``run``: checkpoint ``unit``, or by default the training-track
    rule's choice. ``ValueError`` when there is nothing to choose from, the unit was not saved or
    the network does not drive; ``FileNotFoundError`` when ``run`` is not a run folder."""
    store = RunStore.open(run)
    meta, name = store.read_meta(), store.path.name
    saved = store.checkpoint_units()
    if unit is None:
        series = run_series(store)
        if series is None or not saved:
            raise ValueError(
                f"run {name} has no examined checkpoints to choose a teacher from; name one with "
                "--unit, or examine some with nd exam"
            )
        chosen, chosen_by = select_checkpoint(series, "training").unit, "training"
        read = selection_steps(series, "training")
    else:
        chosen, chosen_by, read = unit, "unit", 0
    if chosen not in saved:
        raise ValueError(f"run {name} has no checkpoint for unit {chosen}; saved units: {saved}")
    network = store.load_checkpoint(chosen)
    network_policy(network)  # refuses a network that is not 7 inputs -> 2 outputs
    spent = budget_at({int(r["unit"]): r for r in store.read_metrics()}, chosen)
    return Teacher(
        network=network,
        source={
            "run": name,
            "unit": chosen,
            "method": meta["method"],
            "seed": store.read_config().get("seed"),
            "chosen_by": chosen_by,
            "cost": {key: int(spent[key]) for key in _COST},
            "selection_steps": read,
        },
    )
