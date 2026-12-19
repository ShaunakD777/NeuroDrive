"""Choosing a trained network from a run folder: a teacher (task 11.1, ADR-088), or the network a
GA or PPO run starts from (task 11.2, ADR-089; :func:`find_run`, :func:`checkpoint_sha256`).

A run holds many checkpoints. Which one teaches is decided by the protocol's training-track rule,
the one Compare methods and the studies use (``compare.select_checkpoint``): the highest share of
training-track exam starts finished, then the most progress there, then the earliest. It reads no
held-out number, so the student inherits no peeking. A caller may name a unit instead. A run
trained on several roads is ranked on its own training roads, which ``nd validate`` drives first
(limitation L5.2, ADR-109); the training rule stays the default, never the validation rule.

The teacher's price goes with it, read from the run's own metrics lines at that unit: environment
steps, demonstration frames and teacher queries, plus the selection steps S the rule had to read
(0 when the caller named the unit). Example: a GA run whose best training-track checkpoint is
generation 11, after 2,818,273 car-steps, gives ``unit`` 11 and ``cost.env_steps`` 2,818,273.
"""

import hashlib
import re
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
from neurodrive.experiment.db import run_folders
from neurodrive.experiment.store import RunStore

_COST = ("env_steps", "demo_frames", "teacher_queries")


@dataclass(frozen=True)
class Teacher:
    """A network that will teach, and ``source``: where it came from and what it cost (the
    dataset's ``teacher.params``, JSON-friendly)."""

    network: Network | DagNetwork
    source: dict[str, Any]


def find_run(runs_dir: str | Path, name: str) -> Path:
    """The run folder ``name`` refers to in ``runs_dir``, as datasets are found (ADR-047).

    1. A run folder called exactly ``name`` is the one (a run id).
    2. Otherwise ``name`` is ``<method>-<tag>``: the newest **completed** run of that method and
       tag (latest time first, then the highest ``-2``, ``-3`` suffix).
    3. Nothing matches: ``FileNotFoundError``.
    """
    folder = Path(runs_dir)
    if name and (folder / name / "meta.json").is_file():
        return folder / name
    pattern = re.compile(rf"^(\d{{8}}-\d{{6}})-{re.escape(name)}(?:-(\d+))?$")
    found: list[tuple[str, int, Path]] = []
    for path in run_folders(folder):
        match = pattern.match(path.name)
        if match is None:
            continue
        meta = RunStore.open(path).read_meta()
        if meta["status"] == "completed" and f"{meta['method']}-{meta['tag']}" == name:
            found.append((match.group(1), int(match.group(2) or 1), path))
    if not found:
        raise FileNotFoundError(
            f"no run {name!r} in {folder.name}/ (a run id, or <method>-<tag> for the newest "
            "completed run of that method and tag)"
        )
    return max(found)[2]


def checkpoint_sha256(run: str | Path, unit: int) -> str:
    """The SHA-256 checksum of checkpoint ``unit``'s file, as 64 hexadecimal digits: whether the
    network is still the one a run started from."""
    path = Path(run) / "checkpoints" / f"unit_{unit}.npz"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_cost(store: RunStore, unit: int) -> dict[str, int]:
    """What training had cost by the end of ``unit``, from the run's own metrics lines:
    environment steps, demonstration frames and teacher queries."""
    spent = budget_at({int(r["unit"]): r for r in store.read_metrics()}, unit)
    return {key: int(spent[key]) for key in _COST}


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
    return Teacher(
        network=network,
        source={
            "run": name,
            "unit": chosen,
            "method": meta["method"],
            "seed": store.read_config().get("seed"),
            "chosen_by": chosen_by,
            "cost": training_cost(store, chosen),
            "selection_steps": read,
        },
    )
