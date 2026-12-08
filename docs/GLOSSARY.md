# NeuroDrive — Glossary (plain language)

Add a term the first time a task uses it. Keep definitions short and concrete.

| Term | Meaning |
|---|---|
| Neuron | Multiplies each input by a weight, adds them up, adds a bias, then passes the total through an activation function. |
| Weight | How strongly (and in which direction) one input pushes a neuron. |
| Bias | A constant added to the weighted sum; shifts when the neuron "switches on". |
| Activation function | The squashing or bending function applied to the weighted sum (tanh, sigmoid, ReLU). It makes networks nonlinear. |
| tanh | Activation with outputs from −1 to +1; zero in the middle. Good for steering. |
| Sigmoid | Activation with outputs from 0 to 1. Never negative. |
| ReLU | Activation that outputs 0 for negative inputs and the input itself otherwise. |
| Layer | A group of neurons that all read the same inputs. |
| Forward propagation | Computing the output by passing values layer by layer from inputs to outputs. |
| Weighted sum (z) / activation (a) | z is a neuron's weights times its inputs plus its bias, before squashing; a is the output after the activation function. |
| Look back (scrubbing) | Moving through the remembered steps of a drive (the trail slider, or a click on a trail point) to see what the car saw and what its network computed at that moment. The simulation does not move; Python recomputes that step's trace from the stored observation. |
| Forward trace | The record of every z and a in one forward pass, kept for display, explanation and backprop. |
| Shared selection | The one place the web app remembers what the user picked (car, neuron, weight, output). Every view reads and changes it, so a click in one view updates all the others. |
| Network diagram | A drawing of a network: a column of circles per layer, a line per weight. Line colour = weight sign, thickness = size of the weight, circle fill = the neuron's current activation. |
| Random brain | A network with randomly initialised weights and no training. Drives poorly, and differently from every other random brain. |
| Population (of networks) | N networks of the same shape whose weights are stacked into one array per layer, so all N run in one batched calculation, car i using network i. |
| Parameters | All weights and biases of a network. |
| Weight matrix | One layer's weights as a table: one row per neuron, one column per input. Layer sizes 16 → 16 give a 16 × 16 matrix. |
| Bias vector | One layer's biases as a list, one number per neuron. |
| Network spec | The shape of a network (layer sizes, activation names, version) with none of its numbers. |
| Flatten / unflatten | Laying all of a network's parameters out as one list (weights row by row, then biases, layer by layer), and the exact reverse. |
| Initialisation | How the parameters are set before learning starts. |
| Symmetry (of neurons) | Neurons in a layer that start with identical weights compute identical things, and learning treats them alike, so they stay identical. Random initialisation breaks it. |
| Xavier (Glorot) initialisation | Weights drawn evenly from [-a, a] with a = sqrt(6 / (n_in + n_out)), so the variance is 2 / (n_in + n_out) and the signal keeps a steady size from layer to layer. |
| Saturation | A tanh or sigmoid neuron whose weighted sum is so large that the output sits at its limit (-1 or +1) and barely reacts to its input. |
| Observation | The numbers the car's network receives each step (rays, speed, heading error). |
| Contract (observation / action) | The fixed agreement on what the 7 input numbers and 2 output numbers mean, in what order and range. Every method uses it, so differences in driving come from the learning, not the inputs. Changing it needs a new version. |
| Action | The numbers the network outputs (steer, throttle). |
| Policy | Any rule that turns observations into actions. A network is one kind of policy. |
| Episode | One drive from start until crash, time limit, stall or finish. |
| Loss | A number measuring how wrong predictions are; supervised learning makes it smaller. |
| MSE | Mean squared error: the average of (prediction − target)². |
| Residual | One prediction's miss with its sign: prediction − target. |
| Huber loss | Squares small misses (½ r²) but counts misses bigger than a threshold δ only in proportion to their size, so one wild miss cannot dominate. Its derivative is the miss capped at ±δ. |
| Outlier | A data point far from the rest, for example a badly wrong target label. |
| Derivative / gradient | How much an output changes when an input or parameter changes a tiny bit. |
| Activation derivative (f′(z)) | How much a neuron's output moves per unit change of its weighted sum z. Backprop multiplies by it at every neuron; tanh's is at most 1, sigmoid's at most 0.25, ReLU's is 0 or 1. |
| Chain rule | To find how A affects C through B, multiply (how A affects B) × (how B affects C). |
| Upstream gradient (g = ∂L/∂a) | The push arriving at a neuron's output from further along the chain: how the loss changes per unit of that output. For the last layer it comes from the loss's derivative. |
| Error signal (δ, delta) | ∂L/∂z, how the loss changes per unit of a neuron's weighted sum: the upstream gradient times the activation's slope, δ = g · f′(z). Every weight, bias and input gradient of that neuron is δ times one more factor. |
| Backpropagation | Applying the chain rule backwards through the network to get every parameter's gradient. |
| Element-wise product (⊙) | Multiplying two arrays of the same shape entry by entry (not a matrix product). Backprop uses it for Δ = G ⊙ f′(Z). |
| Fan-out | A neuron feeding several neurons in the next layer. In backprop it receives the sum of their pushes: G = Δ W. |
| Gradient check | Comparing backprop's gradients with ones estimated by nudging each parameter; catches bugs. |
| Relative error (gradient check) | ‖b − n‖ / (‖b‖ + ‖n‖): the size of the gap between backprop's gradient b and the finite-difference estimate n, compared with their sizes. 0 = identical, about 1 = unrelated; backprop passes below 1e-6. |
| Rounding error | The tiny error from storing numbers with about 16 significant digits. Subtracting two nearly equal losses magnifies it, so a finite-difference step h cannot be made arbitrarily small. |
| Gradient descent | Repeatedly moving parameters a small step opposite to the gradient to reduce the loss. |
| Learning rate | The size of each gradient-descent step. |
| Epoch | One pass through the whole training dataset. |
| Learning curve | The loss (or another score) plotted against training time, here epochs. Usually drawn on a log scale because the loss falls by factors of ten. |
| Log scale | An axis where each factor of ten takes the same distance (0.001 → 0.01 → 0.1), so both large early changes and small late ones stay visible. |
| Decision boundary | Where a classifier's output crosses halfway between the two labels (0.5 for labels 0 and 1): the line separating the inputs it calls one class from those it calls the other. The toy lab's XOR map shows it as the grey band. |
| Vanishing gradient | The learning signal shrinking as backprop passes it down through the layers, because it is multiplied by every layer's activation slope; the first layers then barely learn. Sigmoid (slope at most 0.25) shrinks it about 4-fold per layer. |
| Dead ReLU | A ReLU neuron whose weighted sum is negative for every input, so it outputs 0 and passes back no gradient; if its inputs never change it can never recover. A whole dead layer disconnects the network. |
| Plateau (loss) | A long flat stretch of the learning curve where every gradient is tiny, e.g. a network predicting the average for every input; learning may escape after many steps or never. |
| He initialisation | Starting weights scaled for ReLU layers (variance 2 / n_in), the usual alternative to Xavier for ReLU networks; not used in NeuroDrive so far. |
| Gradient glow | The toy lab's picture of where learning happens: each connection is drawn as bright as its loss gradient |dL/dw| relative to the largest one in that checkpoint. |
| Full-batch gradient descent | Gradient descent where every step uses the whole dataset at once (one step per epoch); minibatches (task 4.1) use a small part per step. |
| Divergence (training) | Learning breaking down: the steps overshoot so badly that the loss and the weights grow without bound, until they become infinite or NaN ("not a number"). Usually a too-large learning rate. |
| Learner / runner | A learner owns a learning method (its networks and update rule) and does one unit of learning on request; the runner owns the loop around it: how long to train, what to record, when to save and when to stop. |
| Run folder | The folder on disk that records one training run: its config, metadata, a metrics line per unit, checkpoints and extras. The master record of the run. |
| Minibatch | A small random subset of the data used for one update. |
| Momentum / RMSProp / Adam | Gradient-descent variants that smooth or rescale steps to learn faster and more stably. |
| Overfitting | Doing well on training data but badly on new data. |
| Imitation learning (behavioural cloning) | Supervised learning where the targets are an expert's actions. |
| Distribution shift | The learner ends up in situations the expert never showed it, so errors compound. |
| DAgger | Dataset Aggregation (Ross, Gordon and Bagnell, 2011): let the learner drive, ask the expert what it *should* have done in every state it reached, add that to the data, retrain, and repeat (see DAgger round, teacher query, data aggregation). Built in task 6.6. |
| Fitness | One score for a whole drive, used by evolutionary methods. Random search (task 5.7) and the genetic algorithm (task 7.2) use fitness v2: per start, progress (up to 1) plus a time bonus for finishing, f = p + c × (1 − t / T), averaged over the exam's 10 training-track starts. Evolution sees nothing else, so whatever the fitness rewards, evolution finds, loopholes included. |
| Random search | The simplest gradient-free learner: draw fresh random networks, score each, keep the best one so far. It uses no direction at all, only selection, so it is the null model for every smarter search. |
| Gradient-free learning | Learning that uses only a score per candidate, never the gradient of a loss through the network: random search, evolution, evolution strategies. |
| Candidate | One network a search method scores in a unit; random search draws 20 per unit by default. |
| Null model | The simplest explanation a result must beat; here random search, which shows how far luck alone gets at a given budget. |
| Genome | All of a network's parameters laid out as one list of numbers. |
| Selection / crossover / mutation | Pick the better drivers / mix two parents' genomes / add small random changes. |
| Elitism | Copy the best few drivers unchanged into the next generation. |
| Evolution Strategies (ES) | Estimate which direction improves fitness by trying many random nudges, then step that way. |
| NEAT | Neuroevolution that evolves the network's structure as well as its weights. |
| Node gene / connection gene (NEAT) | The two kinds of gene in a NEAT genome: a node gene describes one neuron that computes (its bias and activation), a connection gene one wire (from which node, to which node, its weight, whether it is switched on, and its innovation number). |
| Innovation number | A historical marker on a NEAT connection gene: the first time any genome in the run gets a wire from node s to node t, the wire gets the next free number, and every later wire from s to t gets the same number. Equal numbers mean the same piece of structure. |
| Innovation tracker | The one object per run that hands out innovation numbers and new hidden-node ids, so the same structural change always gets the same numbers. |
| Complexification | NEAT's way of growing networks: start with the smallest network that can act (every input wired straight to every output) and add neurons and wires only when evolution keeps them. |
| Node split (add node) | Replacing a wire s → t by a new hidden node h and two wires s → h and h → t; the old wire is switched off. |
| Matching / disjoint / excess genes | Two NEAT genomes lined up by innovation number: a number both have is matching; a number only one has is excess if it is larger than every number of the other genome, otherwise disjoint. |
| DAG (directed acyclic graph) | A network of one-way wires with no loop: following wires forward you can never come back to where you started. A feed-forward network is a DAG. |
| Topological order | An order of a DAG's nodes in which every node comes after every node that feeds it; the order in which a forward pass can compute them. Kahn's algorithm finds one by repeatedly taking a node whose inputs are all done. |
| Depth (of a node in a DAG) | When a node can be computed: inputs have depth 0, every other node 1 + the largest depth among the nodes feeding it. All nodes of one depth depend only on shallower ones, so a forward pass can compute them together, like a layer (task 9B.2). |
| Skip connection | A wire that jumps over nodes, for example from an input straight to an output while other paths go through hidden nodes. Layered networks have none; NEAT networks often do. |
| Phenotype (NEAT) | The network a NEAT genome builds: its nodes and the wires that carry a signal. Unlike the GA's, the step from genome to network is a translation, not a relabelling: disabled wires and innovation numbers stay behind in the genome (`genome_to_network`, task 9B.2). |
| Gather / scatter-add | Two array steps that batch a graph: *gather* reads the values at a list of positions (every wire's source), *scatter-add* adds a list of numbers into chosen positions (every wire's product into its target). Together they compute all of one depth's weighted sums in a few calls. |
| Weight mutation (NEAT): perturb or replace | NEAT's mutation of numbers: each weight and bias is either *perturbed* (nudged by σ z, a small normal amount; 80 % of genes by default) or *replaced* by a fresh value from the starting range (10 %), or left alone. A replacement lets a weight jump somewhere new, which small nudges could take many generations to reach. |
| Structural mutation | A mutation that changes a network's shape rather than its numbers: NEAT's add node (split a wire with a new hidden neuron) and add connection (a new wire). Rare by default (3 % and 5 % of children), because every new structure must then be tuned by weight mutations. |
| Add-connection mutation | Adding one new wire to a NEAT genome, chosen uniformly among every pair that is not yet wired, is not a self-loop and would not close a cycle (the target must not already reach the source). Its weight is a fresh random value; its innovation number comes from the tracker. |
| Crossover by innovation number | NEAT's crossover: the parents are lined up by innovation number; a matching gene takes its weight from either parent by a coin flip, and disjoint and excess genes come from the fitter parent, so the child has exactly the fitter parent's shape. It avoids the GA's problem of mixing genes that describe different neurons. |
| Disable rule (NEAT crossover) | A gene that is switched off in either parent stays off in the child with probability 0.75 and is switched back on otherwise, so structure that was abandoned can come back. |
| Species (NEAT) | A group of genomes with similar structure. A genome competes for children mainly with the other members of its species, so a new structure is not wiped out by polished networks of an older shape before its weights are tuned. |
| Compatibility distance | NEAT's measure of how different two genomes are: δ = c1 · E / N + c2 · D / N + c3 · W̄, the excess genes E, the disjoint genes D and the mean weight difference W̄ of the matching genes (N = the larger genome's gene count, or 1 below 20 genes). The paper's two example genomes are 5.24 apart. |
| Representative (species) | The one genome a species is compared against: a new genome joins the species whose representative is closest, if closer than the threshold. Each generation a species re-anchors on the current genome closest to its old representative. |
| Compatibility threshold | The distance δ_t below which a genome belongs to a species. NeuroDrive moves it by 0.3 per generation towards a target number of species (10): up when there are too many, down when too few. |
| Explicit fitness sharing | Dividing each genome's fitness by the size of its species. A species' share of the next generation then follows its *mean* fitness, so a big species cannot take over just by being big, and a lone new structure with a decent score still gets several children. |
| Largest-remainder rounding | Turning fractional shares into whole numbers that add up exactly: everyone gets the whole part of their quota, and the seats still missing go to the largest fractional parts (quotas 4.0, 3.33, 2.67 of 10 → 4, 3, 3). |
| Stagnation (species) | A species whose best member has not beaten its best ever for 15 generations stops getting children, unless it is one of the 2 species with the best members. It frees the population's effort for species that are still improving. |
| Champion (NEAT) | The best genome of a generation. It is always copied unchanged into the next generation (its species gets at least one seat), so with a deterministic evaluation the best fitness never falls. |
| Complexification | NEAT's way of growing networks: every run starts from the smallest network that can act (here 7 inputs wired straight to 2 outputs, 16 numbers) and mutations add neurons and wires only when they pay off, so a network is only as large as the task needed. The opposite of choosing a large fixed shape up front, as the GA's 434-number network does. |
| Genotype and phenotype (on disk) | What evolution edits (the genome: genes, innovation numbers, switched-off wires) and what drives (the network those genes build). A NEAT checkpoint stores only the phenotype, so anything can drive it without knowing about genes; the genes of a checkpoint are kept in the run's `extra/population.jsonl` (`champion_genome`). |
| DAG file (network file v2) | The `.npz` file of a network without layers: a small header and five lists (the computing nodes in evaluation order, their biases, and each wire's source, target and weight). Layered files stay as they were; a reader tells the two kinds apart by their entries. |
| Elite drift (NEAT) | The largest change in fitness of the genomes copied unchanged into the next generation (the champion and each large species' best), between the generation that bred them and the one that scored them again. The evaluation is deterministic, so it must be 0; anything else would mean a bug or a non-repeatable drive. |
| Layered drawing of a DAG | Drawing a network without layers by putting each node in the column of its depth (inputs left, all outputs in the last column), so every wire still runs left to right; a skip connection then crosses one or more columns (task 9B.5, `dagLayout.ts`). |
| Barycentre heuristic | A way to order the nodes of one column so fewer wires cross: give each node the average height of the nodes that feed it and sort by that. A neuron fed by the top rays ends up near the top. One pass, left to right, no randomness (task 9B.5). |
| Backpropagation through a DAG | The chain rule on a network of any shape: walk the nodes in reverse evaluation order, and pass each node's "how much does the output move per unit of my value" back along its incoming wires (times the weight and the slope of the activation), adding up where paths meet. An input reached along two paths (a skip wire and a route through a hidden neuron) gets the sum of both (task 9B.5, `explain/dag.py`). |
| Grown since (Change for NEAT) | Comparing two NEAT checkpoints gene by gene: a node by its id and a wire by its (source, target) pair, which in one run always means the same innovation. A neuron or wire the earlier checkpoint did not have is new (drawn dashed); a matching weight has a change; a wire the earlier one had and this one does not was switched off (task 9B.5). |
| Reward | A small score given after each step in reinforcement learning. |
| Return | The (discounted) sum of future rewards from a moment onward. |
| Discount factor (γ) | How much future rewards count compared with immediate ones. |
| Policy gradient | Make actions that led to higher return more likely. |
| Value function / critic | A network that predicts the expected return from a state. |
| Advantage | How much better an action turned out than the critic expected. |
| PPO | A policy-gradient method that limits how much the policy changes per update, for stability. |
| Seed | The starting number for a random generator; the same seed gives the same "random" numbers. |
| Driving Exam | The fixed test (tracks, starts, limits, metrics) that every network takes, however it was trained. |
| Held-out track | A track never used during training or tuning; it tests generalisation. |
| Privileged information | Information a teacher uses that the student cannot see. The scripted expert knows its exact place on the centreline and the bends ahead; the network sees only 5 rays, its speed and its heading error. |
| Pure pursuit | A steering rule: pick a point a little way ahead on the path (the look-ahead point) and steer along the circle that leaves the car in its current direction and passes through that point; its curvature is 2 sin α ÷ d. |
| Look-ahead point | The point on the centreline the expert aims at, 8 m + 0.5 s × speed ahead: further when fast, so it steers smoothly; closer when slow, so it follows tight bends. |
| Speed profile | The target speed at every metre of a track: as fast as grip allows in each bend (with a margin), lowered before each bend so the car can brake in time. |
| Exam card | The result of one Driving Exam: every episode's metrics, each track's summary, the training track's summary and the pooled held-out summary, with the exam version and what was examined (`exams/unit_<n>.json`). |
| Pooled | Put together into one group before summarising: the held-out summary pools the 40 held-out episodes instead of averaging four track summaries. |
| Metric | A precise rule that turns a whole drive (or run) into one number, so different drivers can be compared fairly. The Driving Exam's metrics are defined in `experiment/metrics.py`. |
| Linear interpolation | Estimating a value between two known points by assuming a straight line between them. Lap times use it: if progress was 90 m at one frame and 105 m at the next, 100 m was reached two thirds of the way between them. |
| Completion rate | The fraction of episodes that reached the target laps (2 of 4 completed gives 0.5). The crash rate is the same for episodes that left the road. |
| Smoothness | The mean absolute change in steering from one step to the next; 0 means the steering never moved, larger means jerkier driving. |
| Hairpin | A bend that turns the car round by about 150–180° at a small radius (on `hairpins_01`, 13 m, where grip allows only about 11 m/s). |
| Sweeper | A long bend of nearly constant radius (on `sweeper_01`, 70 m held for about 240 m): the driver must hold one small steering angle for a long time. |
| Mirrored track | A track reflected left to right: the same bends in the same order, each turning the other way. Not the same as driving a track in reverse, where the bends also come in the opposite order. |
| Grip speed | The fastest a car can take a bend of radius r without sliding wide: the square root of (grip limit × r), here √(9 × r) m/s, capped at the 30 m/s top speed. |
| Ideal lap time | The lap time of a perfect driver on the centreline: every bend at its grip speed, full throttle and full braking in between. A track is called drivable here if two ideal laps take at most 0.75 of the time limit. |
| Transfer | Using a controller or model in a setting other than the one it was built or trained for (here: a neuron tuned on one loop, driven on Monza). |
| Spatial grid | A speed-up that sorts objects into square cells, so a query only looks at objects in nearby cells instead of all of them. The answer is unchanged; only the work is less. |
| Per-track time limit | The episode time limit set from the track's length: 2 laps at an average of 16 m/s, rounded up to a whole second (ADR-022). |
| Median / IQR | The middle value / the range covering the middle half of results. |
| Checkpoint | A saved snapshot of a network at a moment during training. |
| Resume | Continue a stopped training run from its saved state. Done exactly, the resumed run gives the same numbers as one that never stopped: the weights, counters and random generators must all be restored. |
| Generator state | The few numbers that fully describe where a random generator is in its sequence. Saving and restoring them makes the next "random" draws the same as they would have been. |
| Atomic write | Writing a file so that a crash leaves either the old version or the new one, never half of one: write a temporary file, then rename it over the old one. |
| Budget | The allowance a training run may spend: units, environment steps or wall-clock seconds. Methods are compared at equal budgets. |
| Relational table | A grid with named columns in which each row states one fact, for example "run R, unit 3, fitness −28.4". A database is a set of such tables that refer to each other through shared columns (here `run_id`). |
| Primary key | The columns that pick out exactly one row of a table, e.g. (run, unit, name) for a metric value. The database refuses a second row with the same key. |
| SQL query | A question written in SQL, the language of relational databases, answered across whole tables at once, e.g. "the median held-out progress over all runs of a sweep". |
| Mirror (database) | A copy of data kept for fast searching, rebuilt from the master copy (the run folders) whenever they disagree. The folders are always written first and always win. |
| WAL (write-ahead log) | A SQLite mode in which changes are first appended to a separate log file, so readers keep seeing a consistent database while one writer adds to it. |
| Process | A running program with its own memory. Training runs in its own process (`nd train`), started by the server but separate from it: a long or crashing run cannot slow or stop the server, and several runs can use several CPU cores. |
| Process group | Processes the operating system treats as one for signals such as Ctrl+C. A launched training process gets its own group, so stopping the server does not stop the training. |
| Exit code | The number a process leaves behind when it ends: 0 for success, anything else for a failure or a kill. |
| Polling | Looking again at regular intervals instead of being told about changes; the run watcher looks at the run folders every 0.5 s. |
| Tailing (a file) | Following a file that keeps growing by remembering how much was already read (the offset) and reading only what came after it, complete lines only, like `tail -f`. |
| Offset | A position in a file counted in bytes from its start; here, how much of `metrics.jsonl` has been read already. |
| Broadcast | Sending the same message to every connected browser; run status news goes to all, a run's metrics only to the browsers watching that run. |
| Stop request | The empty file `stop_requested` in a run folder: the runner sees it after the current unit and ends the run cleanly, with a checkpoint and an exam of the last unit (stop reason "stopped"). |
| Replay (re-simulation) | Watching a drive again by computing it again from what fully decides it: the network, the track, the start positions and the fixed time step. Nothing is filmed; the same inputs give the same drive to the last digit. |
| Weight diff | The change of every weight between two checkpoints, Δw = new − old. Drawn as change ÷ (largest change), so the most-changed weight is drawn at full strength and unchanged ones not at all. |
| Record (new best) | A value better than every one before it. In random search each unit's best is a fresh independent draw, so unit k is a record with probability 1 ÷ k. |
| Harmonic number | H_n = 1 + 1/2 + … + 1/n, about ln n + 0.58. The expected number of records among n independent draws: H_50 = 4.50, H_100 = 5.19. |
| Study | A planned experiment that answers one question from the protocol (S1, S2a, …): its hypotheses written first, its runs tagged with its id (`"study": "S4"` in meta.json, since task 5.10), its report in `docs/studies/`. |
| Derived table | A table whose rows are computed from other tables and hold nothing new; the `studies` table summarises the runs that carry each study id, so it can always be recomputed. |
| Budget (comparison at equal budget) | How much a learner has spent, here counted in environment steps. Methods are compared at the same budget, not after the same number of their own units, because a unit costs different amounts in different methods. |
| Budget-to-beat (B*) | The smallest budget at which a learner's median exam score (across seeds) is above a baseline's; "not within the budget" if it never is. |
| Selection overfitting | Picking, among many candidates, the one that scores best on a fixed test, and so partly picking the one that happens to suit that test: its score there rises while its score elsewhere does not. |
| Wall-clock time | Time as a clock on the wall measures it, in seconds. It depends on the machine and on what else runs on it, so studies count budget in environment steps and report wall-clock time only as a second currency. |
| Throughput | Work done per second, here environment steps per second. Several runs side by side are each slower, but together can do more per second than one run alone. |
| Package | A folder of Python files that can be imported by name (`import neurodrive`). |
| Virtual environment (venv) | A private copy of Python and libraries for one project (`.venv/`), so projects cannot break each other. |
| Dependency | A library our code needs; listed in `pyproject.toml`. |
| Lock file | `uv.lock`: the exact version of every installed library, so every machine installs the same thing. |
| Test runner | A tool (pytest) that finds functions named `test_…`, runs them and reports pass or fail. |
| Smoke test | A minimal test that only checks the project starts and imports; it proves wiring, not correctness. |
| Entry point | A line in `pyproject.toml` that turns a Python function into a terminal command (`nd`). |
| Pseudo-random generator | A machine that produces random-looking numbers by a fixed recipe set by its seed; same seed, same numbers. |
| Stream | The sequence of numbers one generator produces. |
| Child stream | A generator derived from a parent's seed plus a name ("init", "mutation"); independent of the parent's usage and of other children. |
| Seed sequence | NumPy's way of expanding one seed number into a well-mixed starting state for a generator. |
| Client / server | The client (the browser) asks for things; the server (our Python program) answers and holds the real data. |
| REST | Request and response: the client asks once, the server answers once, the conversation ends. |
| WebSocket | A connection that stays open so either side can send messages at any time; used for live driving. |
| Endpoint | One address on the server (such as `/api/health`) that does one job. |
| Health check | An endpoint whose only job is to say "I am running" (and which version). |
| Selection store | One shared object in the web app that remembers what the user picked (car, neuron, checkpoint, ...), so every view can react to a click in another. |
| Proxy (dev) | The web dev server passing requests for `/api` and `/ws` on to the Python server, so the browser sees only one address. |
| CORS | A browser rule that blocks a page from one address (port 5173) calling a server at another (port 8000) unless the server allows it. |
| Generated types | TypeScript type definitions produced automatically from the Python message models, so both sides agree on every message shape. |
| JSON Schema | A standard, machine-readable description of what a JSON message must look like (field names and types). |
| Smoke test (end-to-end) | A test that opens the real app in a real browser and checks the main things work together. |
| Documentation drift | Docs slowly stop matching the code because the code changed and the docs did not; fixed by re-running and re-reading them. |
| Launcher (.exe) | The small program a tool installs so you can type its name (such as `pre-commit`) in a terminal; it starts the real Python code. |
| Application Control | A Windows security policy that can stop unapproved programs (here, an unsigned launcher) from running. |
| Client-side routing | Changing which page is shown by changing the address (here the part after `#`) without reloading the document, so app state survives and back/forward work. |
| Hash (URL fragment) | The part of a web address after `#`, such as `#/network`; changing it never reloads the page. |
| Focus + context | A layout with one large main view and a small linked view beside it, so both stay visible. |
| Local storage | A small per-browser store a web page can save settings in; it can be unavailable, so the app must work without it. |
| Pre-commit hook | A check git runs just before recording a commit; if it fails, the commit is refused. |
| Secret scanning | Searching text for things shaped like passwords, tokens or keys before they are published. |
| Continuous integration (CI) | A fresh machine (here GitHub Actions) that re-runs the tests and checks on every push. |
| Pinning (versions) | Naming an exact tool version so a check behaves the same today and later. |
| Checksum | A fingerprint of a file; comparing it with the published one proves a download was not altered. |
| Linter / formatter | Tools (ruff) that flag likely mistakes and rewrite code into one consistent style. |
| Weighted sum (z) | A neuron's total before squashing: each input times its weight, all added up, plus the bias. |
| Linear activation | The "do nothing" activation: the output equals the weighted sum, with no limit on its range. |
| Output range | The set of values an activation can produce (tanh −1..1, sigmoid 0..1, ReLU 0..∞); weights cannot change it. |
| Centreline | The line down the middle of the road; the track is this line plus a width. |
| Arc length (s) | Distance travelled along the road from its starting point, like a kilometre marker. |
| Tangent | The unit-length direction the road points at a given place. |
| Normal | A unit-length direction at right angles to the tangent; the left normal points to the left of the direction of travel. |
| Offset curve | A curve made by pushing every point of another curve sideways by a fixed distance; the road edges are offsets of the centreline. |
| Lateral offset (e) | How far a point is to the side of the centreline: positive on the left, negative on the right. |
| Projection (onto the track) | Finding the nearest centreline point to a position, which gives its arc length s and lateral offset e. |
| Catmull-Rom spline | A smooth curve that passes exactly through a list of corner points. |
| Kinematic bicycle model | A simple car model: front wheel angle sets how fast the heading turns, with no tyre forces. |
| Time step (dt) | The fixed slice of time (1/30 s) the simulation advances by each update. |
| Semi-implicit Euler | An update order where speed changes first and the new speed is then used for heading and position, which is more stable than using old values everywhere. |
| Curvature (kappa) | How sharply a path bends: 1 divided by the turn radius, in 1/metres. |
| Grip limit | The cap on sideways acceleration (v squared times curvature); beyond it the car cannot turn tighter and runs wide. |
| Drag | A slowing effect proportional to speed; with no throttle, speed shrinks by a fixed fraction each step. |
| Raycast | Firing an imaginary line (a ray) from a point in a direction and finding the first thing it hits. |
| Ray reading | The distance a ray travelled before hitting a wall, divided by the 50 m range, so it lies between 0 (wall touching) and 1 (nothing in range). |
| Normalisation | Rescaling a number to a standard range (here 0 to 1) so every network input is on a similar scale. |
| Cross product (2-D) | For vectors p and q, p_x*q_y - p_y*q_x; its sign says which side of p the vector q lies on. |
| Property-based test (Hypothesis) | A test that checks a rule on many automatically generated inputs, including awkward ones, instead of a few hand-picked cases. |
| Reference implementation | A slow, obviously correct version of an algorithm, used only in tests to check the fast version. |
| World | The object that holds a track and N cars and advances them step by step, tracking progress and when each car's episode ends. |
| Episode | One attempt: from placing the cars at the start until each car crashes, finishes, stalls or times out. |
| Progress (P) | Total distance driven along the road since the start: forward adds, backward subtracts. |
| Wrap-around (of arc length) | Treating the loop as circular, so going from 725 m to 3 m on a 731 m loop counts as +9 m, not -722 m. |
| Windowed search | Looking for the nearest road point only among segments near where the car was a moment ago, which is faster and cannot jump to a far-away stretch of road. |
| Crash | The car's side reaching a road edge: sideways offset beyond half the road width minus the car's half-width. |
| Stall | Making less than 2 m of progress in the last 3 seconds (checked after the first 2 seconds). |
| Time limit / timeout | The maximum episode length; a car still running when it is reached is stopped with reason "timeout". |
| Observation | The 7 numbers a car sees each step: five ray readings, speed over top speed, and heading error over pi. |
| Heading error | The angle between where the car points and where the road points, wrapped to between minus and plus pi; positive means pointing left of the road. |
| Policy | A function from what a car sees (observation) to what it does (steer and throttle); a neural network is one kind of policy. |
| Action | The two numbers a policy outputs each step: steer and throttle, each between -1 and 1. |
| Episode recording | A saved episode: the start, every action, and the resulting states, enough to replay it exactly. |
| Replay | Re-running a recording's actions from its start; with no hidden randomness it reproduces the original trajectory exactly. |
| WebSocket | A connection that stays open so the server and browser can send each other messages at any moment, which live driving needs. |
| Live session | One browser connection's own simulation: a loaded track and driver, a clock, a speed and a selected car. |
| Frame (live) | One snapshot of every car sent to the browser: positions, speeds, actions and, for the selected car, rays and observation. |
| Speed factor | How much faster or slower than real time the simulation runs; it changes steps per second, never the size of a step. |
| Column arrays | Sending one list per quantity (all x, all y, ...) instead of one object per car; compact and fast to loop over. |
| API version | A number (now v1.2) recording the shape of the messages between server and browser; new messages bump the minor number. |
| Canvas | A drawing surface in the web page that code paints pixels onto; the track, cars and rays are drawn on one. |
| Camera (drawing) | The choice of which world point sits at the centre of the canvas and how many pixels one metre takes up (zoom). |
| HUD (heads-up display) | The numbers drawn over the picture: speed, steering and throttle, progress, ray distances and status. |
| Store (web) | One shared object in the web app that views read from and write to; the live store holds the latest frame from the server. |
| Neuron policy | A driver whose steering is one neuron: it reads the far-left and far-right rays, weights them, adds a bias, and passes the sum through an activation. |
| Contribution | One input's share of the weighted sum: its weight times its value. |
| Sensitivity | How much an output moves per unit change of one input, with the other inputs held still (the slope, or partial derivative). +0.4 means: if the input rose by 0.1, the output would rise by about 0.04. |
| Jacobian | The whole sensitivity table: one row per output, one column per input, entry [m, k] = ∂output_m / ∂input_k. Backprop finds row m by starting from an upstream gradient that is 1 for output m and 0 elsewhere. |
| Random brain | An untrained network whose weights were drawn at random (Xavier, biases 0). Its "driving rules" are accidents of the draw; Study S2a shows most of them stall or crash. |
| Straight-line breakdown | Explaining how much each input caused an output's change between two moments: input k's share is its sensitivity times its change, s_k x (change in input k), and the shares add up to the predicted change. Treats the network as a flat slope around that moment, so it is trustworthy only when the prediction comes close to the real change. The what-if prediction, read backwards. |
| Wiring signs | Whether the signs of steer's sensitivity to the side rays point the wall-avoiding way: negative for the left rays, positive for the right rays (0 to 4 of the four right). Random brains get them right like coin flips. |
| Grazing ray (chatter) | A ray nearly touching the tip of a wall: a tiny turn switches its reading between the far wall and the near one (e.g. 47 m and 16 m), so a network that listens to that ray makes its output jump from step to step. |
| Decision trail | The line drawn behind the selected car showing where it has been in the last 60 s; coloured by the selected output (blue = steer right or accelerate, orange = steer left or brake, thicker = stronger), so you can see the sequence of decisions, not just one. |
| Ghost car | A see-through copy of the selected car drawn where it would be in 2 s if it held the what-if action, next to a dashed path for holding its real action. Computed by the Python car physics. |
| What-if | Asking what a network would output if some of its inputs were different, without changing the simulation. Compared with the sensitivity's prediction, it shows how far the straight-line guess holds. |
| Central difference | Measuring a slope by nudging an input up by a small step h and down by h, then dividing the change in the output by 2h. Its error shrinks like h squared. |
| Activation curve | A graph of an activation function: the weighted sum z along the bottom and the neuron's output up the side; a dot marks where the neuron is right now. |
| Selection linking | Clicking something in one view (a car, a neuron) highlights the related thing in another view. |
| Baseline | A simple reference controller every later method is compared against. Since task 5.6 three are stored as runs with exam cards: a random network (the floor), the hand-wired neuron (a cheap hand-tuned solution) and the scripted expert (the ceiling). |
| Control | In an experiment, a condition that differs from the one tested only in the thing being studied, so a difference can be blamed on it. A baseline is the control for "did learning help?". |
| Floor and ceiling | The score with no skill at all (an untrained random network) and the best score reachable (an expert that reads the track). A learned method is placed between them. |
| Positive feedback | An effect that makes its own cause bigger: with flipped weights the car steers towards the nearer wall, which makes that wall nearer still. |
| Negative control | A run deliberately set up to fail (zero weights, flipped signs) to show that the success was caused by the thing being tested. |
| Driving Exam (preview) | The fixed set of starts and limits every controller is judged on: 10 starts, 2 laps, 90 s. Built properly in Phase 5. |
| Interquartile range (IQR) | The spread of the middle half of the results (25th to 75th percentile); reported with the median instead of a single best run. |
| Validation set | Examples set aside that the network never learns from; its loss shows whether the network learned the pattern or only memorised the training examples. |
| Train/validation split | Randomly dividing a dataset into the training part (used for learning) and the validation part (used only for checking). |
| Batch size | The number of examples B in one minibatch; one epoch of N examples has ceil(N / B) learning steps. |
| Shuffling | Putting the training examples in a new random order each epoch, so every minibatch is a fair sample and the order never becomes a pattern to learn. |
| Optimizer | The rule that turns gradients into new parameter values. Backprop says which way is downhill; the optimizer decides how far to step. |
| SGD (stochastic gradient descent) | The simplest optimizer: every parameter moves by the learning rate times its gradient, against the gradient. "Stochastic" because the gradient comes from a random minibatch. |
| Momentum | An optimizer that keeps a running "velocity" of past gradients: consistent directions add up and speed the parameters along, zig-zags partly cancel. |
| Velocity | In momentum, the remembered, decaying sum of past gradients for one parameter; the step is the learning rate times the velocity. |
| Momentum coefficient (β) | The fraction of the old velocity kept at each step, between 0 and 1 (usually 0.9). β = 0 is plain SGD. |
| Optimizer state | The memory an optimizer carries between steps (momentum's velocities; later RMSProp's and Adam's averages). SGD has none. |
| RMSProp | An optimizer that divides each parameter's gradient by the typical size of its recent gradients (a running root mean square), so every parameter moves at a similar pace. |
| Exponential moving average | A running average that keeps a fraction ρ of the old value and mixes in (1 − ρ) of the new one at each step, so recent values count most and old ones fade away. |
| Adaptive learning rate | A step size that differs per parameter and adjusts itself during training, as in RMSProp and Adam. |
| Epsilon (ε) in optimizers | A tiny number (such as 1e-8) added to a denominator so it can never be zero; it only matters when gradients are themselves tiny. |
| Adam | Adaptive Moment Estimation: an optimizer that combines momentum's running average of the gradient with RMSProp's running average of the squared gradient, plus bias correction. The default optimizer in much of deep learning. |
| First moment (m) | In Adam, the running average of the gradient: its smoothed direction. |
| Second moment (v) | In Adam, the running average of the squared gradient: its typical size. |
| Bias correction | Dividing Adam's moments by 1 − βᵗ (t = step number) to undo the fact that they start at 0 and are too small for the first steps. Fades away as t grows. |
| Validation loss | The loss measured on the validation set after each epoch. Falling training loss with rising validation loss is the signature of overfitting. |
| Stochastic gradient | The gradient of the loss on one minibatch: an estimate of the full-data gradient, noisy because the batch is a random sample. |
| Config file | The complete recipe of an experiment written as data (YAML): task, network, training settings, optimizer and seed. Same config + same code = same run. |
| Config validation | Checking a config before anything runs: unknown fields, wrong types, unknown names and impossible numbers are refused with a message naming the field. |
| Resolved config | A config with every default written out, as stored in a run folder, so re-running it never depends on defaults that might change later. |
| Percentile | The value below which a given share of the sorted results lie (the 25th percentile has a quarter below it); computed here by linear interpolation. |
| Quartiles (Q1, Q3) | The 25th and 75th percentiles; the IQR is Q3 − Q1. |
| Bootstrap confidence interval | How sure a median is: re-draw the results many times with replacement, take each draw's median, and report the middle 95 % of those medians. |
| Sweep | One config trained several times, once per seed (later also once per setting), so results can be summarised across runs. |
| Curve band | The shaded area between Q1 and Q3 of several runs' learning curves at every epoch, drawn around the median curve. |
| Zoom around the cursor | Changing the scale and then shifting the camera centre so that the world point under the mouse stays under it, as map apps do. |
| Pan | Moving the view by dragging: the camera centre moves against the drag, by the drag distance divided by the scale (pixels to metres). |
| Edge of stability | The learning rate above which training blows up instead of settling: every step overshoots along the steepest direction by more than it corrects. |
| Curvature (λ) | How fast the slope itself changes along a direction (the second derivative). Gradient descent is stable there while η·λ < 2; with momentum while η·λ < 2(1 + β). |
| Selection bias (tuning) | A setting picked as best on some seeds looks better on those seeds than it really is; so settings are tuned on one set of seeds and reported on fresh ones. |
| Early stopping | Ending training (or keeping the checkpoint) where the validation loss is lowest, before the network starts fitting the noise in its training data. |
| Overfitting ratio | Final validation loss divided by the lowest validation loss of a run; 1 means no overfitting. |
| Automatic differentiation (autograd) | A library records every operation of the forward pass and applies the chain rule itself to get the gradients (PyTorch does this). NeuroDrive writes the same chain rule out by hand in `core/nn/backward.py`. |
| Machine epsilon | The gap between 1 and the next number a computer can store: about 2.2e-16 for float64. Two correct programs that do the same sum in a different order can differ by a few of these in the last digits (rounding error). |
| Reference implementation | An independent, trusted implementation used only to check our own results; here PyTorch, kept in `reference/` and never imported by `src/`. |
| Demonstration | A recording of a teacher driving (the scripted expert, later you with the keyboard), kept as pairs of what the car saw and what the teacher did. The training data of behavioural cloning. |
| Label (teacher label) | The correct answer attached to one input in supervised learning. In a demonstration it is the teacher's (steer, throttle) for that exact observation. |
| Demonstration frame | One row of a demonstration dataset: one car at one step while it was still driving (observation + label). Counted as the demonstration budget an imitation learner used. |
| Histogram | A count of how many values fall into each of a set of equal-width bins across a range. Tall bars are what happens often, empty bins what never happens. The dataset inspector draws one per label and per observation over its whole range. |
| Coverage (covered range, reach) | How much of an input's possible range a dataset actually reaches: c = (max − min) / (hi − lo). The expert's heading error covers 3.4 % of its range, so a network trained on it has never seen a car pointing away from the road and has to guess there. |
| Dense coverage | How much of an input's range a dataset fills with *enough* examples, not just some: the bins holding at least 1 % of the frames, clipped to the values' min and max, as a share of the range (d ≤ c). The expert's left ray reaches 83 % of its range but is dense over only 30 %: a few outlying frames stretch the reach, but training (which averages the error over all frames) hardly feels them. |
| Class imbalance (label imbalance) | When most examples in a dataset look alike, so the rare ones (here: hard steering in bends) are a small share. The expert's loop dataset is 88 % nearly-straight frames; a learner can get a low average loss while still being bad at the rare cases. |
| Behavioural cloning | Imitation learning in its plainest form: train a network by ordinary supervised learning to output, for each recorded observation, the action the teacher took there. Like learning to drive from dash-cam footage of an instructor: you copy frame by frame and never drive yourself while learning. |
| Data leakage | When the validation set is not truly unseen, because near-copies of its examples are in the training set. Demonstration frames 1/30 s apart are almost identical, so a random-frame split leaks; holding back whole episodes does not. |
| Validation by episode | Holding back whole drives (episodes), not single frames, for validation, so the validation loss asks "can it copy the teacher on a drive it has never seen?". NeuroDrive's imitation learner holds back 20 % of the episodes, chosen by a seeded shuffle. |
| Checksum (SHA-256) | A 64-digit fingerprint computed from every byte of a file; change one bit and it changes completely. A run stores its dataset's checksum, so it can tell whether the frames it learned from are still the same. |
| Proxy (proxy objective) | A number we can optimise that stands in for what we actually want. The imitation loss is a proxy for good driving; Study S5a found that, after the first few epochs, it moves the opposite way. |
| Pairwise agreement | Of every two checkpoints whose scores differ, the share in which the one with the lower loss is also the better one. 1 means the loss ranks them perfectly, 0.5 a coin flip, below 0.5 the wrong way round. In Study S5a the median was 0.36. |
| Checkpoint selection | Choosing which saved network of a run to keep. It must never look at the held-out tracks (that would be testing on the exam questions); S5a compares the last epoch, the lowest validation loss and the training-track exam. |
| Compounding errors | A small mistake moves the learner to a slightly unfamiliar state, where its next action is a worse guess, which moves it further off, and so on until it fails. The reason a clone that copies well frame by frame can still crash (see distribution shift). |
| Perturbed (shifted) start | A start the teacher never used: the exam's starts moved sideways and turned. Study S5b drives S5a's clones from 300 of them on the training loop. |
| Recoverable start | A perturbed start from which the scripted expert still finishes, so failing there is the learner's fault, not the start's. |
| Novelty (of a state) | How far a state is from everything in the dataset: the distance, in the network's 7 inputs, to the nearest demonstration frame. A state is *novel* when that distance is larger than the threshold τ, the distance that 99 % of the expert's own frames keep to the nearest frame of another expert drive. |
| On-policy error | The learner's error against the teacher's label on the states the learner itself drives into (the expert can label any state). The validation loss measures the same error on the teacher's states; the gap between the two is the cost of distribution shift. |
| DAgger round | One pass of DAgger's loop (task 6.6): the current network drives from fresh starts, the expert labels every state it reached, those labelled frames are added to the data, and the network trains on all of it for a few more epochs. Round 1 is plain behavioural cloning on the demonstrations. |
| Teacher query | One request to the teacher for its label of one state: "what would you do here?". DAgger asks one per frame its network drives. A budget currency of its own (protocol rule 4), because a teacher's attention costs something, a human's most of all. |
| Data aggregation | Adding new examples to everything collected before, instead of replacing the old data. DAgger keeps the expert's demonstrations and every round's labelled frames, so the network learns to recover from its own mistakes without forgetting the expert's line. |
| β (expert mixing, DAgger) | The chance that the expert, not the network, drives a step while data is collected in a DAgger round. NeuroDrive uses β = 1 in round 1 (the demonstrations) and β = 0 afterwards: the network always drives on its own. |
| Keyboard demonstration | A demonstration dataset recorded from a person driving one car with the arrow keys in the live session (task 6.1b). Each step in which the car is running is a frame: what the car saw and the key input it was given. Its labels are coarse (steer and throttle each −1, 0 or +1) and depend on the driver's reaction time. |
| Episode (recorded drive) | One drive from step 0 to its end in a dataset: the car's outcome, or `stopped` when you reset or saved before it ended. A keyboard recording can hold many. |
| Dataset merge | Joining several demonstration datasets of one teacher into one new dataset (`nd demo-merge`): the same rows in the same order, episodes renumbered, every episode remembering which dataset it came from. Needed because one keyboard recording session has only one start. |
| Matched teacher comparison | Comparing two teachers fairly: the second teacher (the scripted expert) drives from exactly the first teacher's (the human's) starting poses and is kept to the same number of frames per drive, so a difference in the clones cannot come from easier starts or more data. |
| Paired difference | For each seed, the score of one arm minus the score of the other arm for that same seed; the study reports the median of these differences and a bootstrap interval. If the interval contains 0 the data show no clear difference. |
| Profiling | Measuring how long each part of a program takes before trying to make it faster, so the effort goes where the time really is (task 7.0: the ray sensors took 85 % of a generation, the neural network under 3 %). A *profiler* such as Python's `cProfile` records the time of every function call; it slows the program down itself, so its shares matter more than its totals. |
| Hot loop | The few lines a program repeats most often, where almost all of its time goes. A generation repeats sensors → network → physics 1,800 times (60 s at 30 steps per second), so anything inside that loop is multiplied by 1,800. |
| Worst case (timing) | The most expensive input a measurement can meet. For a generation it is every car driving the whole time limit, because a generation lasts as long as its longest-surviving car; early random networks crash within seconds and are far cheaper (task 7.0: 0.8 s against 6.7 s). A target must hold for the worst case. |
| Amdahl's law | Speeding up one part of a program helps only as much as that part's share of the total time: with share p made s times faster, the whole becomes 1 ÷ ((1 − p) + p ÷ s) times faster. Example: p = 0.75, s = 10 gives 1 ÷ 0.325 = 3.1 times; even infinitely fast (s → ∞), at most 1 ÷ 0.25 = 4 times. |
| Performance and efficiency cores | Many recent laptop processors mix fast *performance* cores with slower, power-saving *efficiency* cores, and the operating system moves a program between them. On the development machine the same generation took about 5 s on a performance core and about 10 s on an efficiency core, so timings must be repeated, and the best run reported beside the median. |
| Broad phase and narrow phase | The two passes of collision and ray code: a cheap broad phase throws away everything that cannot possibly matter, and an exact narrow phase does the real arithmetic on what is left. NeuroDrive's wall grid is the broad phase for the rays (task 1.12; per direction since task 7.0b); the ray–segment formula is the narrow phase. |
| Conservative culling | Throwing things away only when it is certain they cannot matter: a culling step may keep too much, never too little. Then the exact step afterwards gives exactly the same answer as without culling, only sooner (task 7.0b: every reading bit-for-bit the full search's). |
| Separating axis test | Two convex shapes do not overlap if there is one direction along which their shadows (projections) do not overlap. For a convex polygon and a line segment it is enough to try the polygon's edge directions and the segment's own direction. Used to decide which walls a ray of one direction can reach from one grid cell. |
| Minkowski sum | All points "a point of shape A plus a point of shape B". The square of a grid cell plus the wedge of one ray direction is every point such a ray can reach from anywhere in the cell. |
| Gene | One position in a genome. In NeuroDrive's fixed-topology genome every gene is exactly one weight or one bias of the network, always the same one: gene 37 of the default network is W0[5,2], the weight from the straight-ahead ray into hidden neuron 5. |
| Gene map (gene address) | The rule that says which weight or bias each gene is, and back (task 7.1): with s_l the first gene of layer l, the weight W_l[j, m] is gene s_l + j × n_in + m and the bias b_l[j] is gene s_l + n_out × n_in + j. |
| Genotype and phenotype | The genotype is what evolution changes (the genome, a list of numbers); the phenotype is what it builds and what is judged (the network that drives the car). Here the step from one to the other is exact and reversible. |
| Permutation symmetry | Swapping two hidden neurons (their incoming weights, their biases and their outgoing weights) leaves a network's outputs unchanged but moves many genes: 6 of 9 in a 2-2-1 network, 48 of 434 in the default one. So two parents can drive identically with very different genomes, and mixing them gene by gene can give a child that drives like neither (in the task 7.1 example both parents output 0.9093 and the child 0.6420). |
| Batched evaluation | Scoring a whole generation in one world: 50 networks × 10 starts = 500 cars drive at once, car j steered by network j ÷ 10, with one sensor computation, one population forward pass and one physics step per time step for all of them (task 7.2). |
| Ranking (stable) | The networks of a generation sorted by fitness, best first; equal fitness keeps the lower index first, so the ranking is the same every time. A network's *rank* is its place in it (0 = best). Tournament and rank selection use only the ranking, not how much better one network is. |
| Selection pressure | How strongly selection favours the best: the expected number of copies of the best network among N parents. 1 means no preference (nothing improves); much more than that fills the next generation with copies of a few networks and loses diversity (task 7.3). |
| Tournament selection | Pick a parent by drawing k networks at random (with replacement) and keeping the fittest of them; repeat for every parent. The network at place r wins with probability ((N − r) / N)^k − ((N − r − 1) / N)^k; the best gets about k copies. Equal fitness: the first drawn wins, which is fair among them (task 7.3). |
| Rank selection (linear ranking) | Give the network at place r an expected e(r) = s − 2 (s − 1) r / (N − 1) copies: s for the best, 2 − s for the worst, equal steps between, whatever the fitness gaps. s (between 1 and 2) is the selection pressure; tied networks share the mean e of their places (task 7.3). |
| Stochastic universal sampling (SUS) | Drawing n picks with one spin of a wheel that has n equally spaced pointers; each network has a slice as wide as its probability, so it gets exactly ⌊n p⌋ or ⌈n p⌉ copies, never more or fewer, and n p on average. Plain roulette (n separate spins) gives the same average but much more luck (task 7.3). |
| Variation operator | A step of a GA that makes new genomes from the selected parents: mutation and crossover. Selection only decides who gets children; variation is where anything new comes from (task 7.4). |
| Gaussian mutation | Each gene of a child, independently, is changed with probability p (the mutation rate) by a random amount from a bell curve (normal distribution) with standard deviation σ (the mutation strength); the other genes are copied exactly. |
| Mutation rate | p, the probability that one gene is mutated: about P × p genes change per child (21.7 of 434 at p = 0.05). It sets *how many* genes change. |
| Mutation strength | σ, the standard deviation of a mutated gene's change: the typical size of a change is σ × √(2/π) (0.08 at σ = 0.1). It sets *how far* each changed gene moves. A trained driver can be fragile: in task 7.4, 20 mutants of an imitation network at p = 0.05, σ = 0.1 kept a median fitness of only 0.35 of the parent's 1.29, while p = 0.01 kept 1.29. |
| Uniform crossover | Build a child from two parents by taking every gene from one or the other with a fair coin, gene by gene; every child gene is a parent's gene at the same position. With networks it suffers from permutation symmetry: crossing a driver with a renumbered copy of itself (identical driving) gave children that never finished (task 7.4). |
| Crossover rate | c, the probability that a child is made by crossover; otherwise it is a copy of its first parent (then mutated). c = 0 turns crossover off. |
| Generation (GA) | One round of a genetic algorithm: the N networks scored together, and the step that makes the next N from them (keep the elite, choose parents, cross, mutate). In NeuroDrive one generation is one unit of a GA run (task 7.5). |
| Generation loop | Score → choose parents → make children → replace the old generation, repeated. Every network of the next generation is new except the elite, so what the population "remembers" is only what selection kept and the children inherited (task 7.5). |
| Elite | The best E networks of a generation, copied unchanged (no crossover, no mutation) into rows 0 … E−1 of the next one. Because NeuroDrive's fitness is fixed and deterministic, a kept elite scores exactly the same again, so with E ≥ 1 the best fitness of a generation can never fall (task 7.5). |
| Elite drift | The largest change in an elite's fitness when it is scored again in the next generation. It must be exactly 0; the GA records it every generation as a running check that the evaluation is deterministic (task 7.5, ADR-056). |
| Diversity (population) | How different a generation's networks are, measured as the mean Euclidean distance between their genomes over all pairs: (0, 0), (3, 4) and (0, 4) are 5, 3 and 4 apart, so their diversity is 4. Selection and elitism lower it (the population converges); mutation raises it. A population with almost no diversity can only search close to where it already is (task 7.5). |
| Population mode | Racing a whole GA generation in the Environment view: every network of generation g gets one car, all start from the same evaluation start, and each repeats exactly the drive the GA scored for it there. Clicking any car shows its network (task 7.6). |
| Fitness rank vs race position | A network's fitness rank is its place when the GA sorts the generation by fitness F, the mean over all its starts; selection only ever sees this. Its race position is who is ahead on the one start being watched. The two can disagree: a network ranked 3rd may lead this start and crash on another (task 7.6). |
| Fitness distribution | How a generation's fitness values are spread: the number of networks in each band of fitness (0 to 0.05, 0.05 to 0.10, ...). Fitness (0, 0, 0.12, 0.31, 1.27) puts 2 networks in the first band and 1 each in three others. It shows what one average hides: here the mean is 0.34 but the median 0.12, because one good network pulls the mean up (task 7.7). |
| Heat map | A grid of cells whose shade shows a number. The evolution heat map has a column per generation and a row per fitness band; the stronger a cell's colour, the more of that generation's networks are in that band, so two lumps of networks (crashers and finishers) show as two separate rows of strong cells (task 7.7). |
| Finish share (of a start) | The share of a generation's networks that reach the finish from one evaluation start: 2 of 3 networks finishing start 1 is 67 %. A start with a low finish share is a hard test for the population, whatever the average fitness says (task 7.7 follow-up). |
| Specialist (GA) | A network that masters some evaluation starts and fails others, e.g. f = (1.3, 0.2) on two starts: the best on the first start, yet only F = 0.75 overall. The mean F ranks it below a network that is merely good on both, so selection cannot tell a specialist from a generalist of the same F (task 7.7 follow-up). |
| Convergence (population) | The networks of a GA becoming near-copies of each other as selection keeps copying the best and mutation only nudges: the spread of fitness narrows and the diversity falls (in task 7.5's run from 7.6 to 0.6 in six generations). The population has settled on one region of weight space and can only search close to it (task 7.7). |
| Lineage (GA) | The family history of a GA population: for every network of every generation, whether it is a random genome, an exact copy of an elite, or a child of two parents, and then which genes came from which parent and which genes were mutated. Stored per generation in `extra/lineage.jsonl` (task 7.8). |
| Main parent | The parent a GA child took more genes from: parent a when it gave at least half (always when the child was not crossed). A crossed child of rows 3 and 15 that took 230 of 434 genes from row 3 has row 3 as its main parent (task 7.8). |
| Line of descent | A network's chain of ancestors through its main parents (an elite through the row it copies), back to a random network of generation 1. The champion's line shows how the best driver came about: long stretches as an unchanged elite and a few children that beat it (task 7.8). |
| Mutation diff | What mutation alone changed in a GA child: for each mutated gene, the child's value minus the value it inherited from the parent that gene came from. Child (0.6, 0.4) of parents (0.2, 0.4) and (0.5, −0.5), gene 0 from the second parent and mutated: the nudge is 0.6 − 0.5 = +0.1, not 0.6 − 0.2 (task 7.8). |
| Ghost (population mode) | A see-through car driven by an earlier generation's champion, racing with the generation being watched. A car that pulls ahead of it beats that champion on this start. With elitism the previous generation's champion is also the elite in row 0, so that ghost drives exactly on top of car 1 (task 7.6). Not the what-if ghost of the Network view, which shows a held action. |
| Ordinal colour ramp | Colours for ordered groups (here the five fifths of a ranking): one hue from strong to pale, with steps far enough apart to tell neighbours apart and the palest still visible against the background. NeuroDrive's rank bands use the dataviz palette's blue ramp, checked by its validator for both themes (task 7.6). |
| Ablation | Take one part of a method away and see what changes. Study S6 removes the time bonus from the GA's fitness (f = p + c) and then the finishing reward too (f = p): if the cars get slower but finish as often, the bonus was what bought the speed (task 7.9). |
| Fitness formula | Which per-start score the GA and random search use, set by `fitness.formula`: `time_bonus` f = p + c(1 − t/T) (the default), `finish_bonus` f = p + c, `progress` f = p. Two networks that both finish, at 69 s and 90 s of a 92 s limit, score 1.25 and 1.02 with the time bonus but 2.0 and 2.0 without it (task 7.9, ADR-062). |
| Racing line | The path a fast driver takes through a bend: in from the outside, touching the inside at the apex, drifting back out. The arc is wider than the road's own, so the same grip allows more speed. |
| Apex | The tightest point of a bend; in NeuroDrive the centreline sample of largest curvature in a stretch where the radius is under 50 m. The training loop has 7 such bends (task 7.9). |
| Inside offset (e_in) | How far toward the inside of a bend a car is at the apex: e_in = sign(κ)·e, with e the sideways offset from the centreline (positive = left) and sign(κ) = +1 for a left bend. A car 1.2 m left at a left apex has e_in = +1.2 (it cuts); 0.8 m left at a right apex, e_in = −0.8 (it is on the outside). The scripted expert cuts by about 0.6 m, because it aims at a point on the centreline ahead and so drives the chord (task 7.9). |
| Fitness exploit | A network that scores well by a route the designer did not intend, for example by finishing only from the starts it was scored on, or by driving so slowly it finishes just inside the limit. Study S6 searches every arm for them (task 7.9). |
| Refactoring | Changing how code is organised (split into files, moved, renamed) without changing what it does. Proved by tests that pass unchanged before and after, and for a user interface also by screenshots (task S0). |
| Design token | A named value that the styles use instead of a literal, for example `--accent` for the colour of whatever is selected (violet since task S1). Defined once (`web/src/styles/tokens.css`), with a second value for dark mode, so a theme change edits one file. |
| Golden-image comparison | Taking a screenshot of every screen before a change (the "golden" images) and again after it, and comparing them pixel by pixel. Two runs of unchanged code can differ by a level or two in a few dozen edge pixels (anti-aliasing); a real change shows as thousands of pixels (task S0). |
| Stale read | Using a value that belonged to an earlier state: for one render after the user picks another run, the stored history is still the previous run's. A guard checks whose data it is before using it (`historyFor`, task S0). |
| Semantic colour role | A colour named for what it *means* rather than how it looks, and used for that meaning only. Since task S1: violet `--accent` = "selected / you are looking at this", blue `--pos` ↔ orange `--neg` = positive ↔ negative, green / amber / red = how a drive ended. Before, one blue meant selected, positive and pressed at once, so a selected neuron and a positive weight looked alike. |
| Breadcrumb | A line of parts that says where you are in a hierarchy, each clickable. NeuroDrive's (task S1, top bar) shows the shared selection: Run › Generation › Start (or a driver and track) › Car › Neuron › Moment; each part opens the view where it is chosen. |
| Theme setting | Light, dark, or follow the system ("auto"): remembered per browser in the layout store. The app writes the resolved choice to `<html data-theme>`, and every colour token has a value for each theme (task S1). |
| World space / screen space | Two ways of giving a position. World space is the simulation's: metres, x right, y up. Screen space is the canvas's: pixels, x right, y down. `worldToScreen` turns one into the other; since task E1 the track is drawn directly in world space under a canvas transform, and labels in screen space so they keep their size at any zoom. |
| Canvas transform | The conversion a 2D canvas applies to every point drawn: X = a·x + c·y + e, Y = b·x + d·y + f. NeuroDrive's world transform is a = s, d = −s (the flip), e = w/2 − cx·s, f = h/2 + cy·s for a camera at (cx, cy) showing s pixels per metre on a w × h canvas (task E1). |
| Local coordinates | A position measured in an object's own frame instead of the world's. A car is drawn once with u metres forward and v metres to its left, its centre at (0, 0); the canvas then moves that drawing to the car and turns it by the heading ψ, so a point (u, v) lands at X = x + u·cos ψ − v·sin ψ, Y = y + u·sin ψ + v·cos ψ (task E2, `cars.ts` `carTransform`). |
| Level of detail | Drawing a simpler picture of something when it is too small on screen to show its detail. The cars are full race cars from 4.2 pixels per metre and darts below it, enlarged so they are never shorter than 10 px (task E2). |
| Easing | Moving gradually from one state to another instead of jumping, fast at first and slow at the end. The Environment camera glides to a new target over 450 ms: the centre moves a fraction p = 1 − (1 − t/T)³ of the way, the zoom geometrically, s = s₀·(s₁/s₀)^p (task E3, `geometry.ts` `easeCamera`, `easeOut`). Skipped when the system asks for reduced motion. |
| Camera look-ahead | A following camera aimed a little in front of the car instead of at it, d = min(0.28·v + 2, 0.22·min(w, h)/s) metres along its heading, so the road it is about to drive is on screen (task E3, `geometry.ts` `lookAhead`). Not the expert's look-ahead point. |
| Selector (derived state) | A pure function from the stores' facts to a conclusion many screens need, written and tested once, so the screens cannot disagree. Like a spreadsheet's formula cell over typed-in cells. NeuroDrive's world selector (`buildWorld`, task S2) decides which moment of the selected car is on screen and whether a what-if answer still applies. |
| Cubic Bézier curve | A smooth curve drawn from four points: it starts at P₀ heading towards P₁ and ends at P₃ arriving from P₂; its point at t from 0 to 1 is (1 − t)³P₀ + 3(1 − t)²t·P₁ + 3(1 − t)t²·P₂ + t³P₃. The Network diagram's connections are such S-curves, with P₁ at the start's height and P₂ at the end's, so every line leaves and arrives horizontally (step N1, `networkLayout.ts` `edgePath`). |
| Strongest contributors | The few connections into a neuron whose contributions (weight × value) are largest in size right now, so they decide most of its weighted sum. With Steer or Throttle selected, the Network diagram keeps the four largest \|w·a\| from Python's receipt lit (step N1, `strongestInto`). |
| Flow (Network view) | What a connection carries at this moment: its weight times the value arriving at its start, c = w × a. A weight is what the network learned and stays fixed while it drives; the flow changes every step, and a large weight from a sensor that reads 0 carries nothing. "Lines show: Flow" draws every line by its flow, compared with the largest in its layer (step F1). |
| Route (to the inputs) | The explanation followed backwards: the biggest pushes into an output, then the biggest pushes into each of those neurons, and so on back to the sensors. The lit route shows which sensors a decision mostly came from right now (step F1, fan 4-2-2). |
| Container query | A style rule that depends on the width of the box an element sits in, not of the whole window. The Network view puts its inspector rail beside the diagram when the view itself is at least 860 px wide and under it otherwise, so the same rule works in the Page, Split and All layouts and with the drawer open or closed (step N2, `network.css`). |
| Media query | A style rule that depends on the whole window (its width, or whether the user prefers dark colours or less motion). NeuroDrive uses them only where the window itself matters: the top bar wraps into two rows and the drawer moves under the view below 860 px of window (step R1). Everything inside a view uses container queries instead. |
| Breakpoint | A width at which a layout changes its arrangement, for example 560 px, below which the Network view shows its compact summary. NeuroDrive chooses each breakpoint from a measured reason (the smallest width at which the diagram's labels are still readable, the width three 280 px columns need), not from a list of device sizes (step R1, `nav/narrow.ts`). |
| viewBox (SVG) | The coordinate space an SVG drawing says it has ("640 × 240 units"); the browser multiplies every length to fit the space the page gives it, text included. Until step X1 the Experiment charts were drawn this way, so a 13-unit tick label was 22 px tall in a wide panel and 8 px in a narrow one. |
| Drawing at real size | A chart that measures its panel's width in pixels (with a `ResizeObserver`) and places its axes at those pixels, so text and lines keep their size and only the space between data points changes; hovering reads the pointer's pixel without any conversion (step X1, `Plot.tsx` `useBox`). |
| Objective badge | The small label at a chart's top right saying which kind of number it shows: LOSS ↓ (lowered by gradient descent), FITNESS ↑ (raised by selection), DIVERSITY (describes a population, not an objective), DRIVING EXAM ↑ (the common yardstick). Loss and fitness are different objectives, so they are never read as one scale (step X1, `Plot.tsx` `Objective`). |
| Linked selection | One choice shared by several views of the same data: in the Timeline the chosen generation belongs to the page, every chart draws it as one accent column and a click on any chart (or the bar's slider) changes it for all of them, like a video editor's playhead across the picture, sound and subtitle tracks. |
| Sticky position | A CSS placement that keeps an element in the page's flow until scrolling would carry it out of its scrolling box, then holds it at that box's edge. The Timeline's generation bar is sticky, so the chosen generation and its buttons stay in reach while the charts scroll past. |
| Diverging colour scale | A colour scale for a signed quantity with a meaningful zero: zero is a neutral grey and the two signs grow into two different hues, so "a little negative" and "a little positive" look different, unlike on a one-hue ramp, where they are neighbouring shades. The Datasets map colours steer and throttle this way (orange = left or brake, blue = right or throttle, step X4). |
| Casing | A thin dark outline drawn under or around a mark so it stays visible whatever lies behind it. The Datasets map's frame dots and the Environment's rays and trail are cased, because they sit on asphalt, kerbs and grass of very different brightness (steps E2, X4). |
| Budget currency | One of the units in which a method's spending is counted: environment steps, demonstration frames, teacher queries, training time or its own units. Methods spend different currencies (imitation almost no environment steps, the GA no demonstrations), so a comparison names the currency on its axis and shows the others too. |
| Step-hold curve | A learning curve drawn from sparse checkpoints: the value at budget x is the score of the latest checkpoint examined by then, held flat until the next one ("what you would have if training stopped at x"). Compare methods summarises seeds this way, up to the smallest final budget so every seed counts at every point. |
| Exam strip | A chart with one row per method: a dot per seed, a thick tick at the median and a bar for the middle half (Q1 to Q3) of one exam number. It is the only chart that puts different methods on one axis, because the Driving Exam is the one measure they share. |
| Confounder | Something other than the variable being studied that also differs between the compared groups and could explain the result, for example which checkpoint of each run is read, or how much budget each method spent. |
| Budget ledger | The rule for what each budget currency counts, so that nothing is counted twice or left out: environment steps are steps the learner's own network drove, demonstration frames are steps the teacher drove and labelled, teacher queries are the teacher's labels on states the learner reached, and training time leaves the exams out (ARCHITECTURE §6.12). |
| Selection cost (selection steps) | Experience spent choosing *which* checkpoint to report rather than training it. Choosing on the training track means driving every examined checkpoint there, and those drives are counted as selection steps beside the training budget. For imitation, which trains without driving at all, it is the only driving it does: about 1.3 M car-steps in Study S5a. |
| Experience (X) | In Study S7, every car-step a learner's training read, whoever drove it: X = environment steps (the learner drove) + demonstration frames (the teacher drove). Teacher queries are not added, because each one labels a step the learner already drove. It puts imitation, DAgger and evolution on one axis in one unit, the car-step. |
| Experience to lap (X_lap) | The experience a run had spent by its first examined checkpoint that finishes all 10 training-loop starts of the Driving Exam. A run that never does gets infinity ("never"). It answers "how much did it have to see before it could drive this track?" |
| Pre-registration | Writing the hypotheses, the measure, the checkpoint rule and the pass/fail rule of each hypothesis down before any run of the study exists, so the results cannot shape the question. A finding made after looking at the data (post hoc) only becomes evidence when a pre-registered study on fresh seeds repeats it. |
| Unpaired comparison | A comparison of two groups whose members do not match one to one, such as two methods' seeds (seed 12 of the GA has nothing to do with seed 12 of imitation): the difference of the two medians, with a bootstrap interval that resamples each group on its own. Compare *paired difference*, where each seed is compared with itself. |
| Confirmatory and exploratory (post hoc) findings | A confirmatory finding tests a hypothesis written before the runs, by its own rule; its verdict stands whichever way it falls. An exploratory (post hoc) finding is a pattern noticed after looking at the results. It can explain and suggest, but it only becomes evidence when a new pre-registered study on fresh seeds repeats it. Study S7 keeps the two in separate files (`S7_results.json`, `S7_followup.json`). |
| Spearman rank correlation (ρ) | How well two lists agree in *order*: replace each value by its rank (tied values share the mean of their ranks), then take the ordinary correlation of the ranks. +1 means the same order, −1 the reverse, 0 no relation. With x = 1, 2, 3, 4 and y = 10, 30, 20, 40 it is 0.8. |
| Bimodal | A set of results that falls into two separate groups with a gap between them, such as S7's imitation seeds at the rule's checkpoint (five near 0.1–0.26, five near 0.68–1.0). The median of such a set lands in the gap, and moving one seed across the gap moves it a lot. |
| Centre (ES) | The one network Evolution Strategies keeps and improves, written θ. Every generation is a cloud of nudged copies around it; only the centre moves. |
| Nudge / perturbation (ES) | A random change θ + σε of the centre: ε is a list of P standard-normal numbers, one per weight, and σ scales them. |
| Noise scale (σ) | How large ES's nudges are. Too small, and fitness barely differs between nudges (the estimate is mostly noise); too large, and the estimate describes a wide neighbourhood, not the centre's own slope. |
| Search distribution | The cloud of networks ES draws its nudges from: a bell curve (normal distribution) around the centre θ with spread σ in every weight. |
| Smoothed fitness | The average fitness of the search distribution, J(θ) = mean of F(θ + σε). ES climbs this, not F itself; it changes smoothly even when F jumps (a car either finishes or not). |
| Gradient estimate (ES) | ĝ = Σ u_i ε_i / (N σ): the nudge directions weighted by how well each nudged network did, averaged and divided by σ. It estimates the gradient of the smoothed fitness from fitness values alone, without backpropagation. |
| Antithetic (mirrored) sampling | Trying every nudge in both directions, +ε and −ε. Whatever the two mirrors share (the centre's own fitness, a constant added to every score) cancels, so the gradient estimate is far less noisy for the same number of drives. |
| Fitness shaping | Replacing the raw fitness values by numbers that depend only on their order before using them as weights, so one outlier cannot dominate and the step does not depend on how fitness is scaled. |
| Centered ranks | The fitness shaping used by ES here: the network at place r from the worst of N gets r / (N − 1) − 0.5, from −0.5 (worst) to +0.5 (best); tied networks share the mean of their places. |
| Hyperparameter | A setting a learner does not learn by itself but is given: for ES the noise scale σ, the learning rate η and the population N; for the GA the mutation rate and strength. Choosing them is *tuning*. |
| Pilot (pilot run) | A small, cheap experiment run before a study only to avoid a badly mis-set default (task 9A.2 tried five ES settings on two seeds). It is not evidence for a claim; it uses its own seeds, so the study can test the chosen setting on seeds that played no part in choosing it. |
| One factor at a time | A way to tune: start from one setting and change one hyperparameter at a time, up or down, while the others stay put (5 arms instead of a 3 × 3 grid of 9). Cheap, but it cannot see interactions, such as a large σ that only works with a large η. |
| Common random numbers | Giving two arms of a study the same random draws, so that their difference, seed by seed, is caused by the setting that differs and not by luck. S8a's two ES arms with the same seed start from the same centre θ₀ and draw the same nudges in the same order; only η differs, so they are compared paired by seed. |
| Equal budget | Giving every method the same amount of one currency, here 40 M environment steps (S6, S7, S8a), and stopping it there. Each method spends it its own way: the GA on 50 networks per generation, ES on 50 nudges plus the centre. |
| Log-scale comparison | Comparing numbers that span several powers of ten by their logarithms: a difference of −0.301 in log10 means "half as many", wherever on the scale it happens. S8a compares the steps to the first lap this way, so one slow seed cannot dominate. |
| Drop (ES) | How much of its best the ES centre has lost by the end of a run: the best centre's fitness minus the median of the last 10 centres' (Study S8a). The GA has no drop: its elite keeps the best network. |
