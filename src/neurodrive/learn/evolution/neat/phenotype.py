"""From genotype to phenotype: the network a NEAT genome builds.

The genome (genotype) is what evolution edits: node and connection genes, switched-off wires and
innovation numbers included. The phenotype is what drives the car and is judged: a
``core.nn.dag.DagNetwork``, which knows only nodes, biases, activations and the wires that carry
a signal. The translation keeps the maths of every node unchanged:

    z_j = sum over the *enabled* connection genes k -> j of w_kj * a_k, plus b_j;  a_j = f_j(z_j).

Steps: (1) the genome's topological ``order`` becomes the evaluation order, with each node gene's
bias and activation; (2) only the enabled connection genes are kept, in innovation order (the
order in which each node adds up its inputs); (3) the ``DagNetwork`` is built.

The network lives in ``core/nn`` (ADR-077) so that a driving policy (``env/policies.py``), the
explanations and the server can use it without importing ``learn/``.
"""

from neurodrive.core.nn.dag import DagNetwork
from neurodrive.learn.evolution.neat.genome import Genome


def genome_to_network(genome: Genome) -> DagNetwork:
    """The phenotype of ``genome``: its computing nodes in ``genome.order``, its enabled wires in
    innovation order. Disabled wires are left out, so they carry no signal. The 7 x 2 starting
    genome gives the same numbers as a [7, 2] layered network with W[j, i] = the weight of the
    wire from input i to output 7 + j and b_j = output 7 + j's bias."""
    genes = {g.id: g for g in genome.nodes}
    enabled = [c for c in genome.connections if c.enabled]
    return DagNetwork(
        genome.n_inputs,
        genome.n_outputs,
        genome.order,
        [genes[n].bias for n in genome.order],
        [genes[n].activation for n in genome.order],
        [c.source for c in enabled],
        [c.target for c in enabled],
        [c.weight for c in enabled],
    )
