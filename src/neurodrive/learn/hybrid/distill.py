"""Distillation (task 11.1, ADR-088): a trained network teaches a fresh one.

The **teacher** is a network some method already trained, for example the genetic algorithm's
champion. It drives a training track, every observation o_i it met and the action y_i it took
become a demonstration dataset (:func:`record_network`), and the **student**, a fresh random
network, learns to output y_i for o_i by the unchanged behavioural cloning of
``learn/supervised/imitation.py``. One kind of feedback has become another: evolution only ever
got one score per drive, its champion answers every single moment.

**Why such a teacher can be copied exactly.** The scripted expert reads the track, so two moments
with the same 7 sensor numbers can carry different labels, for example throttle 1.0 and 0.6. A
network gives one answer per input; the best one is the mean, 0.8, and the throttle loss cannot go
below ((1.0 - 0.8)^2 + (0.6 - 0.8)^2) / 2 = 0.04. A teacher that is itself a function of those 7
numbers always gives the same label for the same input, so the lowest possible loss is 0.
(Possible, not promised: the student's shape must be able to express it and training must find it.)

**What it costs** (:func:`total_experience`). The student reads F demonstration frames, and that is
all its own budget says (the ledger, ARCHITECTURE §6.12). But the teacher had to be trained first:
the dataset keeps what that took, E car-steps its own network(s) drove and D frames it was shown,
and the whole method's experience is E + D + F. Example: E = 72,890, D = 0, F = 49,804 give
122,694. Teacher queries are not added (each labels a step E already counts, Study S7).
"""

from collections.abc import Sequence
from typing import Any

from neurodrive.core.nn.dag import DagNetwork
from neurodrive.core.nn.network import Network
from neurodrive.env.policies import network_policy
from neurodrive.env.track import Track
from neurodrive.learn.supervised.demos import (
    LIVE_TEACHER,
    RANDOM_START_HEADING,
    RANDOM_START_LATERAL,
    RELABELLED_TEACHER,
    DemoDataset,
    record_driver,
)

TEACHER_KIND = "network"


def record_network(
    track: Track | Sequence[Track],
    network: Network | DagNetwork,
    source: dict[str, Any],
    *,
    start_fractions: tuple[float, ...],
    lateral_offsets: tuple[float, ...],
    random_starts: int,
    seed: int,
    target_laps: int = 2,
    random_lateral_m: float = RANDOM_START_LATERAL,
    random_heading_rad: float = RANDOM_START_HEADING,
    random_overspeed_mps: float | None = None,
    random_cut_s: float | None = None,
) -> DemoDataset:
    """Let ``network`` drive and keep what it saw and did, as a dataset with teacher ``network``.

    1. Refuse a network that does not drive (not 7 inputs and 2 outputs).
    2. Drive it from the same kind of starts as the expert (``demos.record_driver``: held-out
       tracks refused, the exam-like starts, then seeded random starts), every car until it stops;
       on several training roads start k drives road k mod K (limitation L5.1b, ADR-108).
       The random starts may begin too fast and be cut short, as the expert's (L6.1a, ADR-120).
    3. Keep one row per car per step while it drove, labelled with the network's own action.

    ``source`` says where the network came from (``experiment/teachers.py`` fills it from a run
    folder; its ``cost`` is read by :func:`total_experience`) and is stored as the teacher's
    ``params``. The drives need not succeed: a poor teacher is recorded as it drives.
    """
    policy = network_policy(network)
    return record_driver(
        track,
        lambda world: policy,
        {"kind": TEACHER_KIND, "params": source},
        start_fractions=start_fractions,
        lateral_offsets=lateral_offsets,
        random_starts=random_starts,
        seed=seed,
        target_laps=target_laps,
        random_lateral_m=random_lateral_m,
        random_heading_rad=random_heading_rad,
        random_overspeed_mps=random_overspeed_mps,
        random_cut_s=random_cut_s,
    )


def paying_teacher(meta: dict[str, Any]) -> dict[str, Any] | None:
    """The ``params`` of a dataset's teacher whose training cost counts, from the dataset's
    ``meta.json`` (``meta``); None for a teacher nobody trained (the scripted expert, a person).

    A trained network (teacher ``network``) counts, and so does a drive saved from the live view
    whose driver carries a cost (teacher ``live``, limitation L1.8). In a relabelled dataset
    (limitation L6.7) the driver counts: its states are what the student learns from. The params
    hold ``cost`` (``env_steps``, ``demo_frames``, ``teacher_queries``) and, for a network chosen
    by a rule, ``selection_steps``. Compare methods (limitation L11.5, ADR-139) reads them too.
    """
    teacher = meta["teacher"]
    if teacher["kind"] == RELABELLED_TEACHER:
        teacher = teacher["driver"]
    saved_live = teacher["kind"] == LIVE_TEACHER and "cost" in teacher["params"]
    if teacher["kind"] != TEACHER_KIND and not saved_live:
        return None
    return teacher["params"]


def total_experience(dataset: DemoDataset) -> int:
    """E + D + F: the car-steps and frames the teacher's training took plus the dataset's frames.

    For a teacher nobody trained (the scripted expert, a person) it is F alone; which teachers
    count is :func:`paying_teacher`'s rule.
    """
    params = paying_teacher(dataset.meta)
    if params is None:
        return dataset.n_frames
    cost = params["cost"]
    return int(cost["env_steps"] + cost["demo_frames"]) + dataset.n_frames
