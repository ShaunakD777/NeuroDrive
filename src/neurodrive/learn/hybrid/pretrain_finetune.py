"""Pretrain, then fine-tune (task 11.2, ADR-089): a network one method trained is where another
method starts, instead of random weights.

The first stage is ordinary training (for example behavioural cloning); its run folder is the
**pretrained** run. The second stage is the unchanged GA or PPO, whose feedback is a score or a
reward instead of a teacher's answers. Symbols: theta (P,) is the pretrained network flattened
(the genome, task 7.1), N the population, p and sigma the GA's own mutation rate and strength.

**GA** (:func:`pretrained_founders`): one genome has to become a generation of N. Row 0 is theta
exactly, rows 1 .. N - 1 are copies whose genes each move with probability p by sigma * z (z a
standard normal), the GA's own mutation, so no new setting exists. Example: theta = (0.4, -0.2),
N = 3; if row 1 has only gene 0 picked with a nudge of +0.05 and row 2 only gene 1 with -0.03,
generation 1 is (0.4, -0.2), (0.45, -0.2), (0.4, -0.23). Because row 0 is scored like every other
and elites are copied unchanged, the best *training* fitness can never fall below theta's: with an
elite the GA cannot forget what it is measured on. (It can lose what it is not measured on.)

**PPO** takes theta as its policy's mean network (``ReinforceLearner``'s ``start``); its critic is
fresh, because cloning never trained one. The policy acts with a = mu + s * eps: mu = 0.2 and
eps = 1.5 give 0.95 at s = 0.5. Nothing keeps the old network, so PPO can forget.

**What it costs** (:func:`hybrid_experience`): everything both stages experienced, the car-steps
E their networks drove plus the demonstration frames D they were shown. 39,338 frames of cloning
and 10,000,000 car-steps of fine-tuning are 10,039,338. The second run's own budget holds only its
own part (ADR-088's rule for a teacher).
"""

from typing import Any

import numpy as np

from neurodrive.core.nn.network import Network
from neurodrive.core.rng import Rng, child_rng
from neurodrive.learn.evolution.ga import Founders, GASettings
from neurodrive.learn.evolution.variation import gaussian_mutation


def pretrained_founders(network: Network, settings: GASettings, rng: Rng) -> Founders:
    """Generation 1 of a GA that starts from ``network``: it, and N - 1 mutated copies.

    1. Refuse a network whose spec is not the settings'.
    2. Copy its genome N - 1 times and mutate the copies with the settings' mutation rate and
       strength (``rng``'s child "pretrained": no other operator shares its numbers).
    3. Put the exact genome on top, as row 0, and record every row's origin: ``pretrained`` with
       the genes that were nudged (none for row 0).
    """
    if network.spec != settings.spec:
        raise ValueError(f"the pretrained network is {network.spec}, the GA needs {settings.spec}")
    theta = network.flatten()
    breeding = settings.breeding
    copies = gaussian_mutation(
        np.tile(theta, (settings.population - 1, 1)),
        child_rng(rng, "pretrained"),
        rate=breeding.mutation_rate,
        strength=breeding.mutation_strength,
        relative=breeding.mutation_relative,
    )
    rows: list[dict[str, Any]] = [{"origin": "pretrained", "mutated": []}]
    for mask in copies.mutated:
        rows.append({"origin": "pretrained", "mutated": np.flatnonzero(mask).tolist()})
    return Founders(genomes=np.vstack([theta, copies.genomes]), lineage=rows)


def hybrid_experience(pretraining: dict[str, int], env_steps: int, demo_frames: int = 0) -> int:
    """E + D of both stages: ``pretraining`` is the first run's cost at the chosen checkpoint
    (``env_steps`` and ``demo_frames``, as ``experiment/teachers.py`` reads it), the other two
    are the second run's own. Teacher queries label steps E already counts, so they are not added.
    """
    first = pretraining["env_steps"] + pretraining["demo_frames"]
    return int(first + env_steps + demo_frames)
