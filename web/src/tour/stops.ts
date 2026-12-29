import type { ViewId } from "../nav/views";
import type { ExperimentTab, LayoutMode } from "../state/layout";
import type { OutputName, TrailColour } from "../state/selection";
import type { RunWish } from "./pickRun";

// The guided tour's stops (task 12.4, ADR-095): from one neuron to PPO, in the order of the
// learning stages (docs/PROJECT_CONCEPT.md §5). Each stop is data: what to say, and how to set the
// app up, using only commands a user could give by hand. Every number quoted comes from a study
// report in docs/studies/; a stop's text never depends on which run the picker finds.

/** The track every driving stop uses: the training loop, the one every study trained on. */
export const TOUR_TRACK = "train_loop_01";

/**
 * Study S1's hand-wired neuron (configs/baselines/hand_neuron.yaml): it laps the training loop from
 * every exam start. Sent with `set_param` after the neuron driver loads.
 */
export const S1_NEURON = { w_left: -12, w_right: 12, bias: 0, activation: "tanh", throttle: 0.24 } as const;

/** What drives the cars at a stop. */
export type TourDrive =
  /** Leave whatever is loaded. */
  | { kind: "keep" }
  /** The neuron driver with Study S1's settings, one car. */
  | { kind: "neuron" }
  /** Untrained networks, one per car, drawn from `seed`. */
  | { kind: "random_networks"; cars: number; seed: number }
  /** The scripted expert from the Driving Exam's 10 starts. */
  | { kind: "expert" }
  /** The stop's run, its newest checkpoint, from the exam's 10 starts. */
  | { kind: "replay" }
  /** The stop's run (a GA run), its newest generation, all its networks from the first start. */
  | { kind: "race" };

export interface TourSetup {
  view: ViewId;
  layout: LayoutMode;
  /** The second view in Split. */
  partner?: ViewId;
  /** The Experiment tool to open. */
  experimentTab?: ExperimentTab;
  drive: TourDrive;
  /** The run this stop shows (replayed, raced, or opened in the Experiment tool). */
  run?: RunWish;
  /** Select this output neuron once the network has arrived. */
  output?: OutputName;
  /**
   * Pause the drive once it has passed this many steps (1/30 s each): for a stop about the look-back
   * strip, which shows only while paused or at the end (limitation LV.6).
   */
  pauseAfter?: number;
  /** What colours the trail on the track; the stop also switches the trail on (limitation LV.2). */
  trailColour?: TrailColour;
}

export interface TourStop {
  id: string;
  chapter: string;
  title: string;
  /** The explanation, one string per paragraph. */
  text: readonly string[];
  /** What to look at on screen. */
  watch: string;
  /** One thing to try. */
  tryIt: string;
  setup: TourSetup;
  /** The `data-testid` of the control to ring, or null. */
  spot: string | null;
  /**
   * The control to ring instead when `spot` is not on screen: a narrow view shows a smaller
   * version of some controls (the compact network, ADR-066).
   */
  spotElse?: string;
}

/** What a stop's driver is, for the line that says what it replaces. */
function driverName(drive: TourDrive): string | null {
  switch (drive.kind) {
    case "keep":
      return null;
    case "neuron":
      return "Study S1's neuron";
    case "random_networks":
      return `${drive.cars} random networks`;
    case "expert":
      return "the scripted expert";
    case "replay":
      return "this stop's run";
    case "race":
      return "this stop's run, a whole generation";
  }
}

/**
 * What setting a stop up replaces, in the order it happens (limitation L12.12, D12 A): read from
 * the stop's own setup, so it cannot go stale when a stop changes. Every stop moves the views.
 */
export function replaces(setup: TourSetup): string[] {
  const items: string[] = [];
  const driver = driverName(setup.drive);
  if (driver !== null) items.push(`the loaded driver with its track (now ${driver} on ${TOUR_TRACK})`);
  if (setup.drive.kind === "neuron") items.push("the neuron's settings");
  if (setup.run) items.push("the selected run");
  if (setup.output) items.push("the selected neuron");
  if (setup.trailColour) items.push("the trail colour (and switches the trail on)");
  items.push("the screen's views and layout");
  return items;
}

/** A list as a sentence: "a", "a and b", "a, b and c". */
export function joinAnd(items: readonly string[]): string {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

const TRAIN_IMITATION =
  "uv run python -m neurodrive demo-record --teacher expert, then uv run python -m neurodrive train --config configs/imitation.yaml";

export const STOPS: readonly TourStop[] = [
  {
    id: "start",
    chapter: "Start",
    title: "Three views, one question",
    text: [
      "NeuroDrive asks one question: how do different learning algorithms turn the same inputs and the same road into better decisions?",
      "Every car reads the same 7 numbers (5 distance rays, its speed and its angle to the road) and answers with the same 2 (steer and throttle). The methods differ only in the feedback they learn from: a teacher's answer for every moment, one score for a whole drive, or a small reward after every step.",
    ],
    watch:
      "The three tabs at the top are the three views. Environment shows what the car does, Network why it did that, Experiment how it came to do that. A car, neuron or run picked in one view is picked in all of them.",
    tryIt:
      "Each Next sets the screen up for you and rings what to look at, so it replaces the driver loaded now. Close the tour whenever you like: it reopens at the same stop.",
    setup: { view: "environment", layout: "page", drive: { kind: "keep" } },
    spot: "viewtabs",
  },
  {
    id: "neuron",
    chapter: "One neuron",
    title: "A single neuron steers",
    text: [
      "This car is driven by one neuron. It reads the far-left and far-right rays, multiplies each by a weight, adds a bias and passes the sum through an activation function; the answer is the steering. The throttle is fixed.",
      "These are Study S1's settings: weights −12 (left) and +12 (right), bias 0, tanh, throttle 0.24. A wall close on the left makes the left reading small, so the sum turns positive, and a positive steer turns right, away from the wall.",
    ],
    watch:
      "In the Network view the two contributions (weight times reading), their sum and the steering dial change at every step.",
    tryIt:
      "Switch the activation to sigmoid. Its output lies between 0 and 1, never below 0, so the car can only ever turn right: in Study S1 none of 108 sigmoid settings finished a lap.",
    setup: { view: "environment", layout: "split", partner: "network", drive: { kind: "neuron" } },
    spot: "select-activation",
  },
  {
    id: "random",
    chapter: "Networks",
    title: "Random weights, ten different drivers",
    text: [
      "Now every car has a whole network: 7 inputs, two hidden layers of 16 neurons and 2 outputs, 434 weights and biases in all. Each layer computes weighted sums and activations, as the neuron did, and passes its answers to the next one (forward propagation).",
      "Nobody has trained these networks: their weights are random. Some crawl, some turn in circles, some follow the road for a while by luck.",
    ],
    watch:
      "The Network view draws the selected car's network: every line is a weight, every circle a neuron lit by its value at this step.",
    tryIt: "Click another car on the track. The Network view switches to its network: the same shape, other weights, other driving.",
    setup: {
      view: "environment",
      layout: "split",
      partner: "network",
      drive: { kind: "random_networks", cars: 10, seed: 0 },
    },
    spot: "network-diagram",
    spotElse: "network-compact",
  },
  {
    id: "why",
    chapter: "Networks",
    title: "Why did it steer?",
    text: [
      "Every network here can be differentiated, so even an untrained one can explain a decision. With the steer output selected, the inspector takes the decision apart: the sum that produced it, which hidden neurons pushed it which way, and how sensitive it is to each sensor (the derivative of the output with respect to that input).",
    ],
    watch: "The inspector beside the network: its rows name what pushed the steering most, and in which direction.",
    tryIt:
      "Pause the drive and change one sensor's reading in the what-if panel: the server works out the decision again as if that ray had read differently.",
    setup: {
      view: "environment",
      layout: "split",
      partner: "network",
      drive: { kind: "random_networks", cars: 10, seed: 0 },
      output: "steer",
    },
    spot: "output-inspector",
  },
  {
    id: "backprop",
    chapter: "Learning from error",
    title: "Backpropagation on a toy task",
    text: [
      "Before the car, a small network learns XOR: answer 1 when exactly one of two inputs is 1. The loss measures how wrong its answers are. Backpropagation applies the chain rule backwards through the layers to find how the loss changes with every weight (the gradient), and gradient descent moves each weight a little way downhill.",
      "This needs a teacher: every example comes with its right answer.",
    ],
    watch:
      "The loss chart falls as training goes on. The network glows where the gradient was largest at the chosen checkpoint.",
    tryIt:
      "Drag the checkpoint slider back to the start and forward again: the prediction map turns from a guess into XOR's answers at the four corners.",
    setup: {
      view: "experiment",
      layout: "page",
      experimentTab: "toylab",
      drive: { kind: "keep" },
      run: {
        method: "toy_xor",
        prefer: ["default"],
        train: "uv run python -m neurodrive train --config configs/toy_xor.yaml",
      },
    },
    spot: "loss-chart",
  },
  {
    id: "expert",
    chapter: "Learning from a teacher",
    title: "The expert and the Driving Exam",
    text: [
      "The scripted expert is not a network. It is a hand-written driver that reads the road itself (where the centre line is and how sharp the next bends are, not the rays) and brakes before the bends. It is the teacher for imitation. Here it drives from the Driving Exam's 10 starts.",
      "The Driving Exam is the one yardstick every method shares: the same tracks, starts and time limits, and the same scores, however a network was trained. Loss, fitness and reward cannot be compared with each other; the exam can.",
    ],
    watch: "Ten cars, one from each exam start, all lapping the training loop.",
    tryIt: "Press Pause, click Scenario under the track and open the Driver menu: every driver in the project loads from here, including your own driving with the keyboard.",
    setup: { view: "environment", layout: "page", drive: { kind: "expert" } },
    // the Driver menu is away while the cars drive (limitation LV.7): Pause is the way to it
    spot: "btn-play",
  },
  {
    id: "imitation",
    chapter: "Learning from a teacher",
    title: "Imitation, and where it breaks",
    text: [
      "Behavioural cloning trains a network by backpropagation to give the expert's steer and throttle in every recorded moment. In Study S7 it lapped the training loop from its first checkpoints, on 39,338 car-steps of the teacher's driving: about a hundred times less experience than evolution needed.",
      "But a copy only knows the situations it was shown. The expert always pointed along the road, so its students never learned to use the heading input. In Study S5b, clones that lapped the exam's own starts finished only a median 0.70 of the shifted starts (moved sideways and turned) that the expert recovers from.",
    ],
    watch:
      "The Timeline shows the run's chart, epoch by epoch, and beside it the Driving Exam card of the checkpoint being replayed in the Environment view.",
    tryIt:
      "Set \"Start shift sideways\" to 2 m: the replay starts every car 2 m off the teacher's line. Then press \"Watch the expert from these starts\" to see how the teacher recovers.",
    setup: {
      view: "experiment",
      layout: "split",
      partner: "environment",
      experimentTab: "timeline",
      drive: { kind: "replay" },
      run: { method: "imitation", prefer: ["s7-imitation-s11"], train: TRAIN_IMITATION },
    },
    spot: "timeline-shift",
  },
  {
    id: "dagger",
    chapter: "Learning from a teacher",
    title: "DAgger asks the teacher again",
    text: [
      "DAgger fills cloning's blind spot. After a first round of cloning, the network drives by itself; the expert labels every state it reached, mistakes included, and the network trains again on everything collected so far. Round by round, the data fills with the student's own mistakes and how to correct them.",
      "Study S11 drove every method on 40 roads none had seen: imitation and DAgger were the two best learning methods.",
    ],
    watch: "Each checkpoint is one round. The exam card shows how that round drives the tracks it never trained on.",
    tryIt:
      "Move the slider back to round 1 and forward again: the training loop is lapped all along, while the unseen tracks change from round to round.",
    setup: {
      view: "experiment",
      layout: "split",
      partner: "environment",
      experimentTab: "timeline",
      drive: { kind: "replay" },
      run: {
        method: "dagger",
        prefer: ["s7-dagger-s17"],
        train:
          "uv run python -m neurodrive demo-record --teacher expert, then uv run python -m neurodrive train --config configs/dagger.yaml",
      },
    },
    spot: "timeline-slider",
  },
  {
    id: "ga",
    chapter: "Evolution",
    title: "A generation races",
    text: [
      "A genetic algorithm needs no teacher and no gradient, only one score for each whole drive (its fitness). In every generation 50 networks drive the exam's 10 training starts; the best 2 pass on unchanged, and the other 48 are children of good parents, their weights mixed (crossover) and nudged at random (mutation).",
      "In Study S7 the GA needed a median 6.65 M car-steps of its own driving to find its first lap.",
    ],
    watch:
      "Every car on the track is one network of the run's last generation, coloured by its fitness rank, the elites ringed. The Timeline's charts give the best, median and worst fitness of every generation.",
    tryIt:
      "Pick an early generation on any chart and press \"Race generation\": early generations crash and wander, late ones lap together.",
    setup: {
      view: "experiment",
      layout: "split",
      partner: "environment",
      experimentTab: "timeline",
      drive: { kind: "race" },
      run: { method: "ga", prefer: ["s7-ga-s10"], train: "uv run python -m neurodrive train --config configs/ga.yaml" },
    },
    spot: "timeline-race",
  },
  {
    id: "neat",
    chapter: "Evolution",
    title: "Evolution Strategies and NEAT",
    text: [
      "Two more ways to evolve. Evolution Strategies make 50 randomly nudged copies of one centre network (in mirrored pairs), score them all and move the centre towards the better ones: an estimate of the gradient made from fitness alone. NEAT evolves the shape as well: every network starts with its inputs wired straight to its outputs, and mutations add neurons and wires.",
      "This is a NEAT champion. In Study S8b NEAT found its first lap about 5.8 times sooner than the GA, mostly because it started small; the neurons it grew later did not make it drive better.",
    ],
    watch:
      "The Network view draws the grown network by depth: inputs on the left, outputs on the right, hidden neurons between them, and wires that skip columns.",
    tryIt:
      "Set \"Lines show\" to Change and move the Timeline's slider: the neurons and wires grown since the previous checkpoint are dashed.",
    setup: {
      view: "network",
      layout: "split",
      partner: "experiment",
      experimentTab: "timeline",
      drive: { kind: "replay" },
      run: { method: "neat", prefer: ["s8b-neat-s28"], train: "uv run python -m neurodrive train --config configs/neat.yaml" },
    },
    spot: "dag-diagram",
    spotElse: "dag-compact",
  },
  {
    id: "ppo",
    chapter: "Reinforcement learning",
    title: "Reward, step by step",
    text: [
      "Reinforcement learning gets a small reward after every step: progress along the road, and a penalty for crashing. Its policy is noisy on purpose: it tries actions around its network's answer and learns from the return, the discounted sum of the rewards that followed.",
      "REINFORCE makes actions that led to high returns more likely. The actor-critic adds a second network, the critic, which predicts the return (the value); return minus value, the advantage, says whether an action did better than expected. PPO also limits how far one update may move the policy, so learning stays steady.",
      "In Study S9 PPO found a shortcut of its own: keep to the inside of the loop, where progress is cheapest.",
    ],
    watch:
      "The tour paused the drive after a few seconds, so the look-back strip shows under the track: steering and throttle, the reward of every step, and the critic's value beside the real return. The gap between those two is the advantage, filled by its sign. The trail on the track is coloured by the value.",
    tryIt:
      "Drag along the strip to read what one step earned, what the critic expected and what the car got. Press Play to drive on: the strip steps aside until you pause again.",
    setup: {
      view: "environment",
      layout: "split",
      partner: "experiment",
      experimentTab: "timeline",
      drive: { kind: "replay" },
      run: { method: "ppo", prefer: ["s9-default-s16"], train: "uv run python -m neurodrive train --config configs/ppo.yaml" },
      trailColour: "value",
      pauseAfter: 90,
    },
    spot: "trail-panel",
  },
  {
    id: "compare",
    chapter: "Comparing",
    title: "Same exam, different feedback",
    text: [
      "Compare methods puts any runs side by side on the Driving Exam, measured against environment steps, teacher queries or training time.",
      "What the studies found: a teacher makes learning to drive about a hundred times cheaper (S7), and the teacher-taught methods drove new roads best (S11). Evolution and reinforcement learning find what their score rewards on the track they were scored on (S7, S9). No learning method reliably drives roads with tight bends (S11).",
    ],
    watch: "The table gives each ticked method's median and spread over its seeds; the baselines are ticked for you.",
    tryIt:
      "Type s7 in the search box and tick Study S7's groups to put imitation, DAgger, the GA and random search side by side. That is the end of the tour; the studies themselves are in docs/studies/.",
    setup: { view: "experiment", layout: "page", experimentTab: "methods", drive: { kind: "keep" } },
    spot: "method-run-search",
  },
];
