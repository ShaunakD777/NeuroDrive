"""NEAT (NeuroEvolution of Augmenting Topologies): evolving a network's structure and weights.

The GA (tasks 7.1-7.5) evolves the 434 weights of a network whose shape never changes. NEAT
starts from the smallest network that can act at all (every input wired straight to every
output, no hidden neurons) and lets evolution add neurons and wires, so networks grow only as
far as driving needs (*complexification*). Its genome is two lists of genes, node genes and
connection genes, and every connection gene carries an *innovation number*: the historical
marker that says which piece of structure it is, so two genomes can be lined up gene by gene
however differently they grew.

Modules (Phase 9B):

* ``innovation.py`` (task 9B.1): ``InnovationTracker``, which hands out innovation numbers and
  hidden-node ids, the same ones for the same structure for the whole run.
* ``genome.py`` (task 9B.1): node and connection genes, the ``Genome`` and its rules (a
  feed-forward network without cycles), the starting genome, and the alignment of two genomes
  by innovation number (matching, disjoint and excess genes).
* ``phenotype.py`` (task 9B.2): ``genome_to_network``, the genome's network (its phenotype) as
  a ``core.nn.dag.DagNetwork``, whose forward pass (``dag_forward``, ``DagPopulation``) records
  every node in a ``DagTrace``.
* ``variation.py`` (task 9B.3): weight mutation (perturb or replace every weight and bias), the
  structural mutations add node (split a wire) and add connection (a new wire that closes no
  cycle), ``mutate`` (all three in that order), and crossover by innovation number (the child
  has the fitter parent's structure; matching genes by a coin).
* ``speciation.py`` (task 9B.4): the compatibility distance between two genomes, grouping a
  generation into species around representatives, the threshold that steers towards a target
  number of species, and explicit fitness sharing.
* ``reproduction.py`` (task 9B.4): seats per species (proportional to its mean fitness, largest
  remainder), stagnation, elites, parents inside a species, and ``next_generation``: the next
  generation's genomes from this generation's genomes and fitness.

* ``learner.py`` (task 9B.4a): ``NeatLearner``, the generation loop on the track under the
  learner contract (the GA's evaluation with DAG networks, the champion as the checkpoint, saved as
  a DAG network file), resumable exactly; ``configs/neat.yaml`` trains it.
"""
