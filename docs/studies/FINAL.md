# NeuroDrive — Final report

Task 12.5 (ADR-096), Phase 12. This report answers the project's central question from the 17 studies
S1 to S12. Nothing new was trained or driven for it. The two large tables are rendered by
`scripts/final_report.py` from the studies' results files and checked against them by a test. Every
other number is quoted from the study report that the nearby link points to, and the script checks
that the study says it. A claim is never stronger here than in its own study.

> **How do different learning algorithms turn the same inputs and driving environment into better
> decisions, and what can their successes and failures teach us about AI?**

## The answer in short

Every car in NeuroDrive sees the same seven numbers: five distances to the road's edge, its speed and
its heading relative to the road. It answers with the same two: steer and throttle. Nine learning
methods filled the same kind of network with weights. They differed only in the **feedback** they
learned from:

- a **teacher's label** for every moment ("here the expert would steer a little left"): imitation and
  DAgger;
- a **score for a whole drive** ("reached 63 % of the lap, then crashed"): random search, the genetic
  algorithm (GA), evolution strategies (ES) and NEAT;
- a **reward after every step** ("a little for progress, a large penalty for crashing"): REINFORCE,
  the actor-critic and PPO.

> **Note (2026-12-20):** points 2, 3 and 5 describe learners trained on one road and taught by one
> expert. Later studies with ten training roads, faster experts and a better stopping rule change
> parts of them: see the follow-up of 2026-12-20 below the table of studies.

What the studies found:

1. **The feedback decided which rule a network learned. The network's size and build hardly
   mattered.** On the training loop nearly every trained network looked the same: 79 of 90 finished
   all ten starts ([S11](S11.md)). Off the loop they were very different drivers, and the difference
   followed the kind of feedback. Networks of every size and shape ended about equally poor on unseen
   tracks when they were trained on the same score ([S8b](S8b.md)).
2. **A teacher's labels gave the cheapest and most general drivers, and the sturdiest against noise
   and another car, but only within what the teacher had shown.** Imitation needed 39,338 frames of
   the expert's driving for a network that laps. The GA needed a median 6.65 M car-steps of its own
   ([S7](S7.md)). Imitation drove new roads best ([S11](S11.md)). It coped best with noisy sensors and
   with other drag, and for drag the reason is visible: it learned to watch its speed ([S12](S12.md)).
   It failed exactly where the teacher's examples ended: hairpins sharper than any bend in the data,
   and starts pointing the wrong way.
3. **Whole-drive scores and step rewards found exactly what they paid for on the one training loop.**
   That was the inside of the loop, a throttle that happens to suit this car, and laps that do not
   transfer ([S6](S6.md), [S9](S9.md), [S12](S12.md)). On new roads with familiar bends, seven of the
   nine methods drove clearly worse than one hand-wired neuron, a comparison made after the results
   were known ([S11](S11.md)).
4. **The training score could not tell a good driver from a lucky one.** The imitation loss kept
   falling while the driving got worse ([S5a](S5a.md)). A perfect score on the training loop said almost
   nothing about new roads ([S11](S11.md)). Only tests the learner never trained on could tell.
5. **When to stop mattered as much as which method.** The same run could look like the best or the worst
   method, depending on which checkpoint was read ([S5c](S5c.md)). Stopping at the first lap beat training
   on, for imitation and for the GA ([S7](S7.md)).
6. **Combining methods passed on a starting point, not a guarantee.** A copied network let PPO reach a
   fast lap with about a quarter of the driving. But every second stage spent the generality its own
   feedback did not ask about ([S10](S10.md)).
7. **Before any learning, the design sets the limits.** A sigmoid steering neuron cannot say "left"
   ([S1](S1.md)). Deep sigmoid networks barely hear their own learning signal ([S2b](S2b.md)). A
   learning rate three times too large makes plain gradient descent blow up ([S3](S3.md)). No learning
   algorithm repairs these.

The three linked views turned every failure into a reason that could be read off the network:
- a steering neuron that hardly listens to the right-hand rays;
- two sensitivities that cancel;
- a throttle that never eases off.

Gradients explain any network's decision, even one trained without gradients. So the same tools read
the evolved, the imitated and the reinforced networks alike.

## How the evidence was gathered

**Held fixed in every study:**
- the observation (7 inputs), the action (2 outputs) and the physics, version 1 throughout (S12
  changed the sensors and the car only in its test drives);
- the network [7, 16, 16, 2] with tanh for every driving method, except NEAT, which grows its own.
  S1 to S3 studied single neurons, random networks of several shapes and small networks on toy tasks,
  and S8b compared network sizes;
- one training track, `train_loop_01`.

**Measured the same way for every method: the Driving Exam.**
- Ten fixed starts on each of five tracks: the training loop, and four held-out tracks no method ever
  trained on or was chosen on.
- Loss, fitness and reward are each shown only within their own method, because they are not
  comparable.

**Study rules** ([EXPERIMENT_PROTOCOL](../EXPERIMENT_PROTOCOL.md)):
- the hypotheses are written before the runs;
- at least five seeds, ten for headline studies, reported as the median and the interquartile range;
- the baselines are always shown;
- a checkpoint is chosen on the training track only;
- at least one failure is inspected in the linked views.

**Made again:** every study's analysis, and a sample run from every arm, were made again from their
configs and seeds and gave the same numbers, bit for bit ([REPRODUCIBILITY](REPRODUCIBILITY.md)).

> **Follow-up (2026-12-29):** limitations phase 12 did the same for the studies made since then, with the
> same outcome, and trained one run of every method again from its first to its last unit. It also made
> five studies again under Linux ([REPLICATION](REPLICATION.md)). The last digits differ there, and every
> verdict is the same.

**Terms used below:**
- **Experience X**: the car-steps a learner drove, plus the frames of driving it was shown.
- **Average progress** (S11's Q, S12's R): the share of two laps completed, averaged over many drives;
  1 means every drive finished.
- **Clear**: the study's bootstrap 95 % interval for a difference excludes 0. Without that, a difference
  is "not shown", which is not the same as "shown equal".

| Study | Question | One-line answer |
|---|---|---|
| [S1](S1.md), [S1b](S1b.md) | How far does one hand-wired neuron go? | Opposite-sign weights on two rays lap the loop, only in a narrow throttle window. A sigmoid output can never steer left. |
| [S2a](S2a.md) | What do random networks do? | 1 in 2,000 finishes. Their rules are coin flips, and the views can read them. |
| [S2b](S2b.md) | How does the activation affect backprop? | Sigmoid's signal fades with depth. tanh and ReLU keep it, and ReLU can switch neurons off for good. |
| [S3](S3.md) | Learning rate and optimizer? | The rate decides stability first. Adam is the most forgiving. A big network overfits without early stopping. |
| [S4](S4.md) | Does random search beat the baselines? | Beats random networks at once. Beats the neuron only for a while: more search made unseen tracks worse. |
| [S5a](S5a.md) | Does low imitation loss mean good driving? | No. The loss fell for 300 epochs while held-out driving collapsed after about 15. |
| [S5b](S5b.md) | Where does cloning fail? | Off the teacher's starts, in states the data never showed. |
| [S5c](S5c.md) | A person or a script as the teacher, and does DAgger help? | The person's coarse labels taught worse. DAgger repairs a poor dataset more than it improves a good one. |
| [S6](S6.md) | What shapes evolution? | The GA masters the loop but no better than random search on unseen tracks. It finds the inside line, not a racing line. |
| [S7](S7.md) | Imitation against evolution | A teacher makes the first lap about a hundred times cheaper. Generality is not shown either way. |
| [S8a](S8a.md) | ES against the GA | The GA laps first. ES's networks generalise better at their first lap. |
| [S8b](S8b.md) | Fixed against evolving topology | NEAT laps sooner because it starts small. Growth buys nothing on this task. |
| [S9](S9.md) | RL, reward design, a racing line? | Reward design moves the car. No racing line. Some runs learn to stand still. |
| [S10](S10.md) | Do hybrids beat their parts? | Imitation → PPO is faster to a 30 s lap. No hybrid generalises better. |
| [S11](S11.md) | Which methods drive new roads? | Imitation is best. Sharper bends than in training stop everyone. |
| [S12](S12.md) | Which methods survive a changed world? | Imitation with noise and another car, rewards from odd starts. Sturdier means more general. |

> **Follow-up (2026-12-17):** [Study S1c](S1c.md) refined the S1 and S1b answer above (limitations phase 1). The narrow throttle window comes from the missing brake: a second, hand-wired neuron for the throttle finishes every exam track. A stretched sigmoid steers left and drives exactly like tanh with half the weights; the plain sigmoid still cannot. With the ±30° rays as one more input, a fixed throttle finishes Monza. The window also depends on physics v1's drag and grip, on sensors without noise and on a standing start.

> **Follow-up (2026-12-18):** [Study S2d](S2d.md) refined the S2b answer above (limitations phase 3). Deep sigmoid networks are not stuck for good: with ten times the epochs every depth solves sine and XOR, but 20 to 120 times more slowly than tanh, and a larger learning rate cannot fix it, because the signal is lost in a ratio between layers. The design lesson, tanh for the driving networks, stays. S2b's table also held on 30 fresh seeds and at every width from 4 to 64; He starting weights did not make small ReLU networks better.

> **Follow-up (2026-12-18):** [Study S3b](S3b.md) refined the S3 answer above (limitations phase 4). S3's ranking of the optimisers stands: RMSProp, given rates ten times smaller, still did not move up, and on a second, harder task (two spirals) plain gradient descent stayed last and Adam fastest. "Too large a rate spoils every run" is refined: a learning rate that halves at fixed intervals lets runs that only hovered around the minimum settle far lower, but steps so large that they pin hidden units at the start stay broken. Weight decay held S3's overfitting network's weights smaller and its validation loss lower, without finding a better fit than the best epoch of the plain run. After a classifier is right everywhere, a lower loss mostly means a more confident network, so loss rankings there compare confidence, not correctness.

> **Follow-up (2026-12-20):** limitations phase 5 changed two answers above, because it removed the one training road and added other teachers.
>
> - **Several training roads change the order of the methods** ([S13](S13.md), the S11 and S12 answers above). Trained again on ten roads, eight of the nine methods drive unseen roads further, seven of them clearly, and most of all on tight roads. Plain imitation alone gets clearly worse: it falls behind PPO and NEAT, and DAgger has the highest median. "Imitation is best" holds for learners trained on one road. S12's robustness tests were not repeated with the new networks.
> - **The teacher matters as much as the teaching** ([S5d](S5d.md)). Two faster experts that take a racing line teach imitation and DAgger clearly worse than the centreline expert does. The teacher results of this report are about that one expert.
> - **The stopping rule picked too early** ([S11b](S11b.md)). Choosing on separate validation roads almost never ties, and its picks drive unseen roads further, for imitation most of all. The training rule's numbers in this report stay.
> - **The heading input was not an unfair hint** ([S2e](S2e.md)). Without it, no tested method's score on unseen roads changes clearly, and imitation stays ahead of the GA and PPO on one training road.
> - **Equal smoothness can hide a jittery driver** ([S11d](S11d.md)). A quarter of the pairs of networks that tie on smoothness differ at least twofold in how often they turn the wheel back.
>
> What stands is the main finding, that the feedback decides what is learned. It is sharper now: a label in the states the learner itself reaches is worth more than one in the teacher's own states.

> **Follow-up (2026-12-25):** limitations phase 6 explained or narrowed four of the imitation findings below. What a copy lacked was in its lesson, not in copying itself.
>
> - **"It knows only the teacher's states" is a fault of the lesson** ([S5e](S5e.md)). With short rescue drives and too-fast starts in the data, a plain clone on ten roads drives unseen tight roads about as well as DAgger. More laps on tight roads, or a larger network, did not help clearly.
> - **"DAgger's extra labels bought nothing" holds on one road only** ([S5f](S5f.md), part 2). On ten roads, at equal gradient steps and at least as many labels, DAgger beats cloning in every seed.
> - **"The loss misled" has a cause** ([S5g](S5g.md)). In most collapsing clones the throttle is to blame: they arrive faster than the expert ever drove there. A small weight decay or a falling learning rate delays the collapse.
> - **"A poor teacher teaches poorly" was about the labels** ([S5i](S5i.md)). With the expert's answers in the person's own states, the clone laps in every seed. A second person, with or without smooth steering, taught no better than the first.
> - **Stopping two epochs after the first lap holds on fresh seeds** ([S5f](S5f.md), part 1), against the first lap and against training on. Choosing on validation roads is better still.
> - **A clone turned left at rest brakes and never leaves** ([S5h](S5h.md)). The weakness belongs to the network, not the road, and clones of ten roads do not have it.
>
> What stands: the feedback decides what is learned. For a copy, the feedback is the lesson itself: which states it contains, and whose answers.

> **Follow-up (2026-12-25):** limitations phase 7 narrowed three of the evolution findings below. What held the GA back on unseen roads was mostly its setup.
>
> - **Ten training roads matter far more than fresh starts** ([S6b](S6b.md), part 1). On ten roads the GA drives unseen roads clearly further and hardly gets worse late in a run; ten new starts every generation add little.
> - **The inside line is not worth exploiting** ([S6b](S6b.md), part 2). It saves about 1 % of the distance, and a score that removes it changes neither the line, nor the true speed, nor the driving on unseen roads.
> - **S6's comparisons hold with ten seeds** ([S6c](S6c.md)), and a higher mutation rate now is clearly better too.
> - **Stricter parents make the population alike sooner, and that does no harm here** ([S6d](S6d.md)). Every selection tested drives unseen roads equally well.
> - **Much larger mutation nudges make the GA drive unseen roads far better** ([S6e](S6e.md)): eight times the default nudge, tuned on other seeds, finishes nearly every test road. Nudges in proportion to each weight's size are not clearly better. The GA verdicts of this report used the default nudge and were not repeated with the tuned one; random search was not trained again with ten roads either.
>
> What stands: the feedback decides what is learned. For evolution, where the score is measured and how far a child may move from its parent matter more than how the score is computed or how strictly parents are chosen.

> **Follow-up (2026-12-26):** limitations phase 8 answered S7's open question (the S7 row above: "Generality is not shown either way").
>
> - **A teacher makes driving more general when it labels the learner's own states** ([S7b](S7b.md)). S7 again, on ten training roads, picked on validation roads with the same ten chances for every method and with twenty seeds: DAgger drives unseen roads and real circuits clearly further than the GA, random search and plain imitation, from a small fraction of their experience. Plain imitation is clearly *less* general than the GA: perfect on gentle roads, the weakest on tight ones. The GA and random search still do not differ, and S7's two groups of seeds are gone.
> - **The number of chances to be picked hardly matters** ([S7b](S7b.md), with the equal schedule of ADR-129). Giving every method the same ten checkpoints to be chosen from left the picks' scores on unseen roads practically unchanged and cut the cost of choosing.
>
> What stands: the feedback decides what is learned, and a label in the states the learner itself reaches is the feedback that generalises.

> **Follow-up (2026-12-26):** limitations phase 9 tested the evolution findings (the S8a and S8b rows above) on ten training roads.
>
> - **ES generalises better than the GA, and the gap grows on ten roads** ([S8c](S8c.md)). Its median run finishes every test road; most of the GA's loss is on the tight roads. Networks that keep their score when their weights are nudged drive unseen roads better, and ES finds such flat networks more often than the GA ([S8d](S8d.md)); within one method on one road the link is not shown.
> - **Growth still buys nothing, because the ten roads are still easy enough for a network with no hidden neuron** ([S8c](S8c.md)). NEAT grows in every seed, but its no-growth twin does as well.
> - **Untuned settings were not what held NEAT back; ES's pilot settings were not the best** ([S8e](S8e.md), [S8f](S8f.md)). No species setting beat NEAT's default. For ES a larger nudge and step won the tuning, mainly by getting stalled starts moving, but its gain on fresh seeds was not clear.
>
> What stands: how a method searches shapes how general its networks are, and on roads a minimal network can drive, a growing one has nothing to add.

> **Follow-up (2026-12-27):** limitations phase 10 tested the reinforcement-learning findings (the S9 row above and "PPO's cost is the least certain" below).
>
> - **PPO finds its first lap with far less experience than the GA** ([S9d](S9d.md)). With twenty seeds instead of ten, PPO needs about a seventh of the GA's environment steps; S9 could not settle this. S9's findings on centring and on the shorter horizon hold on twenty seeds too, and a stronger centring penalty makes learning to finish rarer.
> - **The exam's driver can be made the practised driver, and standing still can be removed** ([S9b](S9b.md)). Shrinking the noise by the end of training makes the noise-free exam driver finish as often as the practice driver. A crash fine that starts at zero ends the standing-still trap, but some seeds then get stuck crashing instead.
> - **Paying for time makes PPO faster, not a racing driver** ([S9b](S9b.md)). A bonus for finishing sooner shortens the lap in every finishing seed; one seed drove a racing line, and it was the slowest, because on this loop the inside line costs nothing.
> - **PPO's textbook settings were not its handicap** ([S9c](S9c.md)). No single change beat them on the validation roads, which PPO already finishes.
>
> What stands: for reinforcement learning the reward and the noise decide what is learned, and fixing one trap can open another.

> **Follow-up (2026-12-28):** limitations phase 11 tested the hybrid findings (the S10 row above and "No hybrid generalised better than its better part" below) in [S10b](S10b.md).
>
> - **Forgetting has a cure: broader practice.** PPO continuing an imitation network on the ten training roads, instead of one loop, got more general as it got faster: in all ten seeds its fast pick finished every start of every test road, and it laps the loop as fast as the one-road hybrid. Keeping the expert's frames in PPO's loss did not stop the forgetting at a weight that left the lap fast.
> - **Why PPO loses an evolved driver is still not known.** Neither its practice noise, nor a knife-edge in the evolved weights, nor an untrained critic explains it. Letting the critic learn alone for five updates first helps GA → PPO a little and is its tuned second stage.
> - **Evolving first lets PPO refine a driver under a reward paid only for finishing sooner, but the hybrid did not beat evolution alone**, and PPO alone learned to finish in one seed of ten.
> - **The expert is not harder to copy because of its sharp pedal or what it sees.** Most of what its clones miss could be learned from the sensors; a network teacher is easy to copy because it has the student's own shape.
> - Compare methods now counts both stages of a hybrid, as S10 did, and a fine-tuned run keeps the network it started from.
>
> What stands: a second stage keeps only what its feedback asks about, and asking about more roads is enough to keep what was imitated.

> **Follow-up (2026-12-28):** limitations phase 12 drew a fresh set of test roads, because about twenty studies had read `tracks/test/` ([S11c](S11c.md)).
>
> - **The order of the methods held on roads nobody had seen.** The best-known setup of each method, driven on fresh roads of the same recipe, kept almost exactly its order on `tracks/test/`, and no setup's score moved clearly. Reading the old test roads had not worn them into a different ranking.
> - **The tuned GA belongs among the leaders** on unseen roads, within the same experience budget: level with DAgger and the best imitation lesson, and clearly ahead of the default GA (the open question whether the GA's verdicts hold with its tuned setting, for this comparison).
> - **No learned setup has learned hairpins.** On a fresh band of bends sharper than any training road, every setup fell, the best to about two thirds of the two laps, while the experts and the braking neuron wired by hand finished every road. The hairpins removed the ceiling but, with ten seeds, separated none of the best setups clearly.

> **Follow-up (2026-12-28):** limitations phase 12 drove S12's networks again with the changes combined and at other sizes, and drove S13's ten-road networks under all of them ([S12b](S12b.md), part 1).
>
> - **Two changes at once are never kinder than the worse one alone**, and less grip with less drag is the pair that crashes the drivers that ignore their speed. Imitation and DAgger stay unbothered by it.
> - **S12's verdicts do not depend on its sizes**; only its order of the methods with noisy sensors does, which the largest errors had set.
> - **Ten training roads taught most methods to watch their speed**, PPO most of all, but not the GA or ES. Whether the roads or the longer training did it is the next study's question.
>
> **Follow-up (2026-12-28):** the same study then trained the GA, ES and PPO with practice under change, a slightly different car and noisy sensors in every practice drive ([S12b](S12b.md), part 2).
>
> - **Practice did not teach any of them to watch its speed**, so what the ten roads taught PPO came from the roads or the longer training, not from changed cars.
> - **Only ES became clearly sturdier, and it was no better on new roads or circuits.** Sturdiness made on purpose did not carry to new roads here, so H5 stays a link, not a cause.
> - **The price in lap time stayed small** for the GA and PPO; for ES too few drives finished to judge it.

> **Follow-up (2026-12-29):** limitations phase 12 trained seven of the methods of the scorecard again on the training loop with fresh seeds, to test the verdicts that had passed or failed by a hair ([S11e](S11e.md)).
>
> - **The narrow verdicts held with twice the seeds.** DAgger stays above the hand-wired neuron on tight roads, the GA's fastest network still gives up general driving, and imitation's lead with less grip over random search and ES, a near-miss before, became clear.
> - **Seeds were most of the story between methods on new roads.** On the fresh seeds alone, no verdict turned round and every verdict about a changed car held, but several gaps between methods on the generated roads, imitation's lead over the GA, ES and random search among them, were no longer clear. Read those comparisons as true for the seeds that were run.

## The scorecard: one set of networks, every test

S11 picked one network from every run of nine methods: seeds 20–29, at most 10 M experience, chosen on
the training loop by the protocol's rule. S11 drove those networks on 40 new roads. S12 drove the same
networks on the training loop with something changed. These are the only numbers in this report that
compare all nine methods side by side, because they belong to the same networks. Numbers from
different studies come from different seeds and budgets, so the report never ranks them against each
other.

<!-- final_report:scorecard -->
| Method | Feedback | Finish the loop | Experience X | Familiar bends | Sharper bends | Noisy sensors | Less grip | Other drag | Weaker brakes | Odd starts | Eases off B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| imitation | teacher label | 10/10 | 39,338 | 1.00 | 0.46 | 0.96 | 0.86 | 1.00 | 0.97 | 0.75 | 0.20 |
| DAgger | teacher label | 10/10 | 39,338 | 0.94 | 0.42 | 0.77 | 0.93 | 1.00 | 1.00 | 0.62 | 0.30 |
| random search | episode score | 9/10 | 4.22 M | 0.60 | 0.28 | 0.81 | 0.62 | 0.53 | 1.00 | 0.76 | 0.01 |
| GA | episode score | 10/10 | 4.26 M | 0.63 | 0.29 | 0.80 | 0.48 | 0.55 | 1.00 | 0.75 | 0.02 |
| ES | episode score | 6/10 | 7.37 M | 0.74 | 0.32 | 0.83 | 0.60 | 0.81 | 1.00 | 0.97 | 0.04 |
| NEAT | episode score | 10/10 | 0.74 M | 0.68 | 0.36 | 0.85 | 0.53 | 0.64 | 1.00 | 0.80 | 0.03 |
| REINFORCE | step reward | 7/10 | 1.90 M | 0.36 | 0.17 | 0.76 | 0.27 | 0.64 | 1.00 | 0.95 | 0.03 |
| actor-critic | step reward | 7/10 | 3.92 M | 0.33 | 0.16 | 0.80 | 0.49 | 0.69 | 0.22 | 0.74 | 0.04 |
| PPO | step reward | 10/10 | 0.45 M | 0.56 | 0.18 | 0.92 | 0.47 | 0.79 | 0.63 | 0.97 | 0.07 |
| hand-wired neuron | fixed driver | yes | – | 0.94 | 0.29 | 0.31 | 0.46 | 0.48 | 1.00 | 1.00 | 0.00 |
| scripted expert (not told) | fixed driver | yes | – | 1.00 | 1.00 | 1.00 | 0.47 | 1.00 | 1.00 | 1.00 | – |
| random network | fixed driver | no | – | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | −0.03 |
<!-- /final_report:scorecard -->

![The scorecard as a heat table](figures/FINAL_scorecard.png)

**How to read it:**
- Every cell is a median over the seeds.
- *Finish the loop* counts the seeds whose network finishes all ten training starts. The road columns
  use all ten seeds. The S12 columns use only those networks, because a change to a road a network
  cannot drive anyway measures nothing.
- *Experience X* is what the chosen network had used, not the cost of the method's first lap; that is
  the next table. For imitation and DAgger it is the expert's frames.
- *Familiar bends* and *sharper bends* are the 20 gentle and the 20 tight generated roads, the second
  with bends of 11 to 18 m against the training loop's 22.5 m.
- The five S12 columns average every size of one kind of change.
- *Eases off B* is how much the throttle drops when the network is told it is 3 m/s faster than it is;
  near 0 means it ignores its speed.
- The expert row in S12 is the expert that is *not told* about the changed car, because the networks
  are not told either.
- Which differences are clear is in [S11](S11.md) and [S12](S12.md). This table adds no tests.

**What stands out:**
- **The rows sort by feedback, not by method.** The two teacher methods lead on new roads and with
  other drag. With less grip they are ahead too, but S12 could not show imitation's lead over random
  search and ES. All seven score and reward methods sit below the neuron on familiar bends.
- **Robustness is not one thing.** The neuron, with no learning at all, is far behind every trained
  method with noisy sensors and perfect from odd starts. Imitation is close to the other way round. A single robustness score
  would hide both ([S12](S12.md)).
- **B goes with the drag column.** Only the teacher methods ease off when they are too fast: 0.20 and
  0.30 against 0.01 to 0.07 for the rest. A network that ignores its speed has learned a throttle for
  this car, and another car undoes it. ES copes with drag fairly well without easing off, so B is not
  the whole story ([S12](S12.md)).

## What a first working driver costs

The experience each method needed until a checkpoint first finished all ten training starts ("first
lap"), or in S10 until it did so with a lap of 30 s or less ("30 s lap"). Rows are grouped by study,
and a study's rows were run with the same seeds and budget. A median that counts seeds that never got
there as infinitely late is "never" when more than half never did. Imitation never reaches a 30 s lap
because its teacher, the scripted expert, laps in 32.0 s ([S10](S10.md)).

<!-- final_report:cost -->
| Study | Seeds | Budget | Working driver | Method | Experience (median) | Seeds that got there |
|---|---|---|---|---|---|---|
| [S7](S7.md) | 10–19 | 40 M car-steps; imitation 300 epochs, DAgger 10 rounds | first lap | imitation | 39,338 | 10/10 |
|  |  |  |  | DAgger | 39,338 | 10/10 |
|  |  |  |  | random search | 2.33 M | 10/10 |
|  |  |  |  | GA | 6.65 M | 9/10 |
| [S8a](S8a.md) | 20–29 | 40 M car-steps | first lap | GA | 4.26 M | 10/10 |
|  |  |  |  | ES | 7.49 M | 10/10 |
| [S8b](S8b.md) | 20–29 | 40 M car-steps; its GA arm is S8a's runs | first lap | NEAT | 0.74 M | 10/10 |
|  |  |  |  | GA, small network [7, 2] | 1.18 M | 10/10 |
| [S9](S9.md) | 10–19 | 10 M car-steps | first lap | PPO | 1.01 M | 7/10 |
| [S10](S10.md) | 20–29 | 10 M experience over both stages | 30 s lap | PPO | 0.80 M | 10/10 |
|  |  |  |  | imitation → PPO | 0.19 M | 10/10 |
|  |  |  |  | GA → PPO | 5.45 M | 10/10 |
|  |  |  |  | imitation → GA | 7.34 M | 9/10 |
|  |  |  |  | imitation | never | 0/10 |
|  |  |  |  | GA | never | 0/10 |
|  |  |  |  | GA → student | never | 0/10 |
<!-- /final_report:cost -->

- **Within S7, a teacher is about a hundred times cheaper.** 39,338 frames against 6.65 M car-steps is a
  ratio of 0.0059 (1/169). It stays far below a tenth even when the exam drives that were needed to
  find the first lap are counted ([S7](S7.md)).
- **Within S8a and S8b, starting small is fastest.** NEAT laps 5.8× sooner than the GA, and the GA on
  the minimal network laps sooner too. The first laps come before NEAT has grown anything
  ([S8b](S8b.md)). ES needs 1.76 times the GA's steps ([S8a](S8a.md)).
- **PPO's cost is the least certain.** Three of ten seeds never lapped within 10 M steps in S9, while all
  ten reached a 30 s lap in S10 with other seeds. S9 could not settle PPO against the GA ([S9](S9.md)).
- **The GA's 6.65 M and 4.26 M are both right.** They come from different seeds and are not averaged.

## Learning from a teacher's labels: imitation and DAgger

**How the feedback becomes a decision:**
1. The expert drives, and every frame is stored with the seven inputs and the expert's two answers.
2. The network guesses the answers for a batch of frames.
3. The loss is the mean squared error between the guesses and the labels.
4. Backpropagation gives every weight its share of the error, and the optimizer (Adam) nudges each
   weight to reduce it.

DAgger then lets the network drive, asks the expert what it would have done in the states the network
reached, adds those frames and trains again. Every weight is told, in every state, how to answer
better. No other feedback is that specific.

**What it did well:**
- It reached the first lap with the least experience in every study that measured it ([S7](S7.md),
  [S9](S9.md)).
- It drove new roads best: 1.00 on familiar bends, 0.46 on sharper ones, clearly above every method
  that learned from scores or rewards ([S11](S11.md)).
- It coped best with noisy sensors and with other drag. It learned "slow down, you are too fast", a
  rule that still works in another car. With less grip its lead was not clear ([S12](S12.md)).

**How it failed:**
- **The loss misled.** In S5a the validation loss fell for 300 epochs while the held-out driving peaked
  within the first 15 and fell to about 0.10, below the hand-wired neuron's 0.234. The loss ranked
  pairs of checkpoints the wrong way round 64 % of the time ([S5a](S5a.md)). It was measured on the
  teacher's own states, so it could not see the learner's.
- **It knows only the teacher's states.** Clones that lapped the exam's starts finished only 0.70 of
  starts the expert recovers from, on their own training track. The teacher always pointed along the
  road, so its students never learned to use the heading input ([S5b](S5b.md)).
- **It cannot steer harder than the teacher ever did.** In S7's inspected failure (imitation seed 11,
  epoch 2, `hairpins_01`, start 7), the network turned left as it should, but half as hard as needed,
  and held the throttle open into the outside wall. The Network view showed no saturated neuron. Two
  ray sensitivities, +0.73 and −0.56, mostly cancelled. The dataset's largest steering was 0.29, so the
  answer the hairpin needed was never in the data ([S7](S7.md)). In S11 imitation still finished more
  than half its drives on bends down to about 15 m, and almost none at 12 m ([S11](S11.md)).
- **It never saw a car pointing the wrong way.** In the expert's frames the car is never turned by more
  than 7°. Turned 30° to the left at the start, imitation finished 29 % of its drives ([S12](S12.md)).
- **A poor teacher teaches poorly.** One person's keyboard driving was coarse: three steering values,
  mostly at full lock. The clone of it never lapped the training loop ([S5c](S5c.md)). DAgger repaired
  much of that. On the expert's good data, DAgger's extra labels bought nothing measurable on unseen
  tracks ([S5c](S5c.md), [S7](S7.md), [S11](S11.md)).

**What it teaches:** a label in every state asks the narrowest question: "what would you do *here*?"
Fewer wrong habits survive it. But the copy is only as wide as the lessons. An input the data never
varies is an input the network learns to ignore. And nothing in the loss warns where the lessons end.

## Learning from a score for the whole drive: random search, GA, ES, NEAT

**How the feedback becomes a decision:** each network drives the ten training starts, and the drives
become one number: progress, plus a bonus for finishing fast. The methods use that number in different
ways:
- **random search** keeps the best of fresh random networks;
- **the GA** keeps the best, then breeds the next generation by crossover and mutation;
- **ES** tries many small nudges of one network and moves it towards the nudges that scored better;
- **NEAT** also adds neurons and connections over time.

None of them needs a gradient or a teacher. A weight is never told *which* moment of the drive was
good, only whether the whole drive ranked well.

**What it did well:**
- With no teacher at all, each of them learned to finish every training start, in nearly every seed,
  within 40 M car-steps ([S6](S6.md), [S8a](S8a.md), [S8b](S8b.md)).
- NEAT started from the minimal network and laps 5.8× sooner than the GA ([S8b](S8b.md)).
- ES's averaging of many nudges gave drivers that generalised better at their first lap: held-out
  progress 0.254 against 0.147 for the GA ([S8a](S8a.md)). ES also coped well from odd starts
  ([S12](S12.md)).

**How it failed:**
- **It optimised the score, not the driving.**
  - The time bonus rewarded speed that only the training loop can absorb. More random search made the
    held-out result worse: selection overfitting ([S4](S4.md)).
  - The GA learned to hug the inside of the anticlockwise loop, where centreline progress is cheapest,
    instead of a racing line ([S6](S6.md)).
  - Its advantage over random search was 2.1 s per lap on the scored track, which is fitness, not
    driving skill ([S6](S6.md)).
- **Different reasons gave the same score.** S11's inspected failure, random search seed 23, finishes
  every training start. On a gentle new road it drifted into the right edge on a straight. The Network
  view showed why: its steering hardly listens to the right-hand rays, with a sensitivity of 0.02 for a
  wall 1.2 m away. On the training loop its odd reactions happened to add up to ten finished drives
  ([S11](S11.md)).
- **A fixed throttle passes the test.** The GA's networks take only 0.02 off the throttle when told they
  are too fast. On the one car they trained with, that never mattered ([S12](S12.md)).
- **Sometimes nothing is found.** S7's GA seed 19 drove 40 M steps without a single car of any
  generation finishing a training start ([S7](S7.md)).
- **Growth did not help.** NEAT's extra neurons bought neither a faster lap nor more generality. Every
  arm ends at held-out progress of about 0.11, whatever its size ([S8b](S8b.md)).

**What it teaches:** one number per drive asks "did you finish this loop?", and that question has many
right answers, most of which are not "drive". Once two networks both finish, the score cannot tell them
apart, even if one of them ignores half its sensors.

## Learning from a reward at every step: REINFORCE, actor-critic, PPO

**How the feedback becomes a decision:**
1. The network gives the *mean* of a steering and a throttle choice, and noise is added, so practice
   drives try slightly different actions.
2. After every step the car receives a reward: progress along the road, minus a penalty for crashing.
3. Each action is credited with the discounted rewards that followed it, its *return*.
4. The policy gradient raises the probability of actions that did better than expected and lowers
   the rest.

The three methods differ in how they say "better than expected":
- **REINFORCE** uses the return itself;
- **the actor-critic** subtracts a second network's guess of the return (the critic), which calms the
  noise;
- **PPO** also limits how far one update may move the policy.

This is the credit-assignment problem in its plainest form: a crash at second 10 has to be blamed on a
throttle at second 8.

**What it did well:**
- PPO learned the fastest training laps in S10, 28.0 s, faster than imitation and the GA
  ([S10](S10.md)).
- PPO and REINFORCE, with ES, coped best from odd starts. S12 had predicted that practising with noise
  was the reason. That did not survive: ES does as well without such practice, and the actor-critic,
  which practises as PPO does, is clearly worse ([S12](S12.md)).
- The reward is a lever. A small centring penalty moved the car about 1.8 m closer to the middle
  ([S9](S9.md)).

**How it failed:**
- **The reward said something nobody meant.**
  - To a beginner that crashes every time, "−5 for crashing" also says "do not start". Eleven of 70
    S9 runs never learned to finish, most of them with all 20 cars standing still ([S9](S9.md)).
  - To a good driver, "progress along the centreline" says "stay on the inside". None of the 59
    finishing runs drove a racing line ([S9](S9.md)).
- **Learning was unreliable.** Three of ten default PPO seeds never lapped within 10 M steps in S9
  ([S9](S9.md)).
- **The exam's driver is not the practice driver.** S9's inspected failure: PPO's mean network crashed
  from start 7 after 319 steps, where the noisy policy finished both laps. The mean network never braked
  in that drive, and the critic expected 6.9 more reward on the last step before the crash. Nothing in
  training ever tested the mean network alone ([S9](S9.md)).
- **Skill used up the reserve.** PPO's fastest networks failed with weaker brakes. S12's inspected
  network brakes late and steers like a switch; the Network view shows its steering sum deep in the flat
  part of tanh ([S12](S12.md)).
- On new roads the reward methods were the weakest group: 0.33 to 0.56 on familiar bends ([S11](S11.md)).

**What it teaches:** a reward is an instruction written in numbers, and the learner follows the
numbers. The more freedom a method has to find its own way, the more its behaviour depends on saying
exactly what you want.

## Combining them

[S10](S10.md) continued one method's network with another method's feedback, at 10 M experience over
both stages:
- **Imitation → PPO was the useful combination.** It reached a 30 s lap with about a quarter of PPO's
  experience.
- **Imitation → GA lapped faster than both its parts.**
- **GA → PPO and GA → student beat neither part.** PPO lost the evolved skill in every seed before it
  got fast; it kept the imitated skill in nine of ten.
- **No hybrid generalised better than its better part.** Continuing an imitation network on the one
  training loop made it worse on unseen tracks in 20 of 20 runs: from a median of 0.72 to near the 0.13
  that the GA and PPO reach alone.

A second stage keeps only what its own feedback pays for. What a network forgets is decided by what
the next stage never asks about.

## Lessons that held across every method

1. **A learner answers the question its feedback asks, and nothing more.**
   - Labels asked "what would the expert do here?", and the networks learned the expert's habit of
     watching their speed.
   - Scores asked "did you finish this loop?", and rewards asked "how much centreline progress did you
     make?" The networks learned the loop, its inside line, and a throttle for one car.
   - Nobody learned what the training never showed: bends far sharper than the loop's, or another car.
2. **A score that saturates stops seeing.** Once a network finishes every training start, the training
   numbers stop telling networks apart. A loss on the teacher's own states never saw the learner's.
   Every real difference in this project showed up only on drives the learner never trained on
   ([S3](S3.md), [S5a](S5a.md), [S11](S11.md)).
3. **When to stop is a decision about the learner, not something it learns.**
   - Generality came in a window, after the network learned the track and before it learned the training
     data by heart. One wide clone scores 0.119 or 0.753 depending on the checkpoint read ([S5c](S5c.md)).
   - Stopping at the first lap gained +0.40 for imitation and +0.09 for the GA, on fresh seeds
     ([S7](S7.md)).
   - Polishing the training lap lost generality in the GA and in NEAT ([S7](S7.md), [S8b](S8b.md)). For
     ES the held-out score moved both ways after the first lap ([S8a](S8a.md)).
4. **Sturdy and general went together.** Within a method, the networks that coped best with S12's
   changes were also the ones that drove new roads best: rank correlation +0.48 ([S12](S12.md)). It is a
   correlation over 79 networks, not a proven cause.
5. **The design limits what learning can reach.**
   - A sigmoid output's range excludes "left" ([S1](S1.md)).
   - A stack of sigmoids weakens the learning signal 1,000 times by the first of five layers
     ([S2b](S2b.md)).
   - At its best learning rate Adam ended with a loss about 580 times below SGD's, and too large a rate
     spoiled every optimizer's run ([S3](S3.md)).
   - Size changed how fast a solution was found, not how good it was ([S8b](S8b.md)).
6. **Every decision can be explained, however it was learned.** The Network view's receipts (each
   input's and neuron's contribution to an output) and sensitivities (how much the output moves when one
   input moves) read every network the same way. Most failures above had no broken neuron at all, but
   an input that is ignored, two pulls that cancel, or a decision with no margin. One had a steering
   sum stuck deep in the flat part of tanh, so no ray could move it. Every inspected failure could be
   explained afterwards. The training numbers predicted none of them.
7. **Seeds and budgets decide what "better" means.** S4's first five seeds made random search look far
   better than ten seeds did, with a median peak of 0.813 against 0.354 ([S4](S4.md)). Methods that need
   different currencies (frames, car-steps, teacher queries) can only be compared when every currency is
   reported ([S7](S7.md)).

## What this project cannot claim

- **One training track.** Every learned network practised on `train_loop_01` alone. The generality
  results describe learners trained on one loop. Training on several roads could change the order of
  the methods, and no study tested it. *(2026-12-20: [Study S13](S13.md) tested it, and the order
  changed.)*
- **Ten seeds at most**, and fewer networks for ES, REINFORCE and the actor-critic in S12. About 30
  comparisons carry S11's verdicts and about 20 carry S12's, so a narrow verdict could be luck.
- **No tuning for generality.** Every method ran with one setting, chosen for the training loop or taken
  from a small pilot. A tuned GA or PPO might do better off the loop.
- **One expert, one person.** The teacher results are about this scripted expert and one person's
  keyboard driving.
  *2026-12-25 (limitations Phase 6, the second human teacher):* [S5i](S5i.md) part 2 adds a second person, with smooth steering and
  with plain keys. Neither recording taught a clone to lap the loop, and both taught worse than the
  first person; the expert's answers in the friend's own states rescued every seed again.
- **No changes in training.** No learner ever practised with noise or another car, so S12 measures
  what transfers by accident.
- **The generated roads are no longer unseen.** Their results are now known, so a study that designs
  anything on them needs a new road seed.
- **Correlations are not causes.** The explanations above are readings of the views and the numbers.
  Where a study stated a mechanism, it inspected one to three failures, chosen by a rule fixed in
  advance.

## What to study next

1. **Train on several roads**, some with sharp bends, and predict first whether scores and rewards then
   find the general rule. This tests the strongest explanation in this report.
2. **Train under change** (a little sensor noise, a slightly different car each drive), and test
   whether score and reward methods then learn to watch their speed.
3. **Choose checkpoints on drives the training never scored**, such as shifted starts or a validation
   track, so the stopping rule stops seeing only the training loop.
4. **Keep the teacher's frames in a second stage's loss**, so fine-tuning cannot spend the generality it
   was handed.
5. **Make an RL checkpoint's exam drive what it practised**, or shrink the noise towards zero at the end
   of training.

## Rebuilding this report

- `uv run python scripts/final_report.py --check` compares both tables and every quoted number with the
  results files and the study reports. It exits 1 on any difference.
- `uv run --with matplotlib python scripts/final_report.py --write-tables --figures` rebuilds
  [`FINAL_numbers.json`](FINAL_numbers.json), the two tables and the figure. Each number in the numbers
  file carries the results file and key path it was read from.
- Each study's own command, in its report and in `CLAUDE.md` §6, rebuilds its results file from its
  runs.
