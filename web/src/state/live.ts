import { create } from "zustand";

import type {
  ActivationCurves,
  CheckpointRef,
  Conditions,
  DagNetworkMessage,
  PopulationInfo,
  PopulationRef,
  EpisodeEndMessage,
  DatasetSavedMessage,
  ErrorMessage,
  ExplanationMessage,
  FrameMessage,
  InspectStep,
  KeyState,
  LoadScenario,
  MomentMessage,
  NetworkMessage,
  NeuronReadout,
  Pause,
  Play,
  RecordingMessage,
  RecordStart,
  RecordStop,
  SaveDrive,
  Reset,
  ScenarioMessage,
  SelectCar,
  SetParam,
  SetSpeed,
  StartShift,
  Step,
  TrackGeometry,
  TrackInfo,
  TrailPoints,
  WhatIf,
} from "../api/generated";
import type { ConnectionStatus } from "../api/ws";
import { conditionsFor } from "./conditions";

// The live store: everything the browser knows about the running simulation. The Python server
// owns the simulation; this only remembers what it last said (docs/ARCHITECTURE.md §7) and sends
// commands back. Nothing here computes driving.

/** Every command the browser can send over /ws/live. */
export type Command =
  | LoadScenario
  | Play
  | Pause
  | Step
  | Reset
  | SetSpeed
  | SelectCar
  | KeyState
  | SetParam
  | WhatIf
  | InspectStep
  | RecordStart
  | RecordStop
  | SaveDrive;

/** The messages the server sends that the store keeps (hello only confirms the connection). */
export type ServerMessage =
  | ScenarioMessage
  | NetworkMessage
  | DagNetworkMessage
  | ExplanationMessage
  | MomentMessage
  | FrameMessage
  | EpisodeEndMessage
  | RecordingMessage
  | DatasetSavedMessage
  | ErrorMessage;

export interface DriveInput {
  steer: number;
  throttle: number;
}

/**
 * The selected car's decision trail as the server sent it (ADR-027): at `steps[i]` the car was at
 * (`x[i]`, `y[i]`) and chose `action[i]`, which earned `reward[i]`; `value[i]` is what the
 * checkpoint's critic expected from there on (null without a critic, task 10.8). Only kept and
 * drawn here, never computed.
 */
export interface Trail {
  car: number;
  steps: number[];
  x: number[];
  y: number[];
  action: number[][];
  reward: number[];
  value: number[] | null;
}

/**
 * Whether a what-if answer is about the car and the step on screen now: the one place that compares
 * them (limitation LV.1). The store drops an answer that is not; the views ask `activeWhatIf`
 * (`views/network/inspect.ts`), which also wants an input to be changed.
 */
export function answersNow(answer: ExplanationMessage, frame: FrameMessage): boolean {
  return answer.car === frame.selected?.index && answer.step === frame.step;
}

/**
 * Apply one frame's trail points: start again when the server says `replace`, otherwise add the
 * new points; then drop the steps older than `keepFrom` (the server no longer remembers them).
 */
export function updateTrail(trail: Trail | null, car: number, points: TrailPoints, keepFrom: number): Trail {
  const base: Trail =
    points.replace || trail === null || trail.car !== car
      ? { car, steps: [], x: [], y: [], action: [], reward: [], value: points.value === null ? null : [] }
      : trail;
  let steps = [...base.steps, ...points.steps];
  let x = [...base.x, ...points.x];
  let y = [...base.y, ...points.y];
  let action = [...base.action, ...points.action];
  let reward = [...base.reward, ...points.reward];
  let value = base.value === null || points.value === null ? null : [...base.value, ...points.value];
  const drop = steps.findIndex((s) => s >= keepFrom);
  if (drop !== 0) {
    const from = drop === -1 ? steps.length : drop;
    steps = steps.slice(from);
    x = x.slice(from);
    y = y.slice(from);
    action = action.slice(from);
    reward = reward.slice(from);
    value = value === null ? null : value.slice(from);
  }
  return { car, steps, x, y, action, reward, value };
}

/**
 * The scripted experts (env/experts.py), which read the track and have no network: on the centre
 * line, on a racing line at the same grip, and on a racing line at full grip and braking (ADR-112).
 */
export type ExpertPolicy = "expert" | "racing_expert" | "racing_expert_full";

/** Whether a driver is one of the scripted experts. */
export function isExpert(policy: string): policy is ExpertPolicy {
  return policy === "expert" || policy === "racing_expert" || policy === "racing_expert_full";
}

/** What a `load_scenario` message asks for. */
/**
 * The road a race was moved to (limitation L7.7, api v1.44), or null when it races on the road
 * the raced start was trained on: the scenario's track unless that is `info.trained_road`.
 * Example: a loop-trained generation raced on Monza gives "monza_cw"; on the loop, null.
 */
export function movedRoad(track: string, info: PopulationInfo): string | null {
  return track === info.trained_road ? null : track;
}

export interface ScenarioRequest {
  track: string;
  policy:
    | "keyboard"
    | "constant"
    | "neuron"
    | "random_networks"
    | ExpertPolicy
    | "checkpoint"
    | "population";
  n_cars: number;
  /**
   * null: every car starts at the track's start line; a number: a seeded random start. With
   * "random_networks" the seed also picks the networks (seed 0 when null).
   */
  seed: number | null;
  /**
   * The keyboard driver's steering (limitation L6.6, ADR-125, api v1.43): "smooth" moves the wheel
   * toward the held key by 0.1 a step; "plain" gives the key direction as it is. Other drivers
   * ignore it, and the store always sends "plain" for them.
   */
  steering: "plain" | "smooth";
  /**
   * The "checkpoint" driver only (task 5.9, ADR-042): the saved network to replay. The server then
   * places 10 cars at the Driving Exam's starts and ignores `n_cars` and `seed`.
   */
  checkpoint: CheckpointRef | null;
  /**
   * The "checkpoint" and expert drivers only (task 6.5, ADR-048): every exam start moved
   * sideways (metres, left positive) and turned (radians, left positive). null: no shift.
   */
  start_shift: StartShift | null;
  /**
   * The "population" driver only (task 7.6, ADR-057): the GA generation to race, the start and the
   * ghost's generation. The server races it on the run's own fitness track (it replaces `track`)
   * with one car per network, and ignores `n_cars` and `seed`.
   */
  population: PopulationRef | null;
  /**
   * Changed conditions (limitation L12.8, ADR-144, api v1.50): the car's grip, drag and brakes
   * times a factor, and sensor noise sigma in metres with its seed and repeat, as Study S12 drove
   * them. null: normal conditions. They carry over between drivers, as far as each can take them.
   */
  conditions: Conditions | null;
}

/** The neuron driver's settings, as the server last reported them. */
export interface NeuronSettings {
  w_left: number;
  w_right: number;
  bias: number;
  throttle: number;
  activation: "tanh" | "sigmoid" | "relu" | "linear";
}

export interface LiveState {
  status: ConnectionStatus;
  /** True once the socket has been connected at least once (so a later "connected" is a reconnect). */
  everConnected: boolean;
  /**
   * The neuron settings last seen. The server keeps them for a whole session (through Reset and
   * scenario changes); a reconnect starts a new session, so the browser sends these back.
   */
  neuronSettings: NeuronSettings | null;
  /** Set on a reconnect: restore `neuronSettings` when the first neuron readout arrives. */
  restoreNeuron: boolean;
  tracks: TrackInfo[];
  /** The scenario the user last asked for; loaded again after a reconnect. */
  wanted: ScenarioRequest | null;
  scenario: ScenarioMessage | null;
  geometry: TrackGeometry | null;
  /** The activation functions sampled by the server, for drawing curves (null until fetched). */
  activations: ActivationCurves | null;
  frame: FrameMessage | null;
  /**
   * The weights of the selected car's network (random-networks driver only). The server sends
   * them once per load and per car selection, not in every frame; `network.car` says whose they are.
   */
  network: NetworkMessage | null;
  /**
   * The selected car's network when it is a DAG (a NEAT checkpoint, api v1.31, task 9B.5): sent
   * instead of `network`, once per load and per car selection; `dagNetwork.car` says whose it is.
   */
  dagNetwork: DagNetworkMessage | null;
  /**
   * The server's answer to the last `what_if`, while it still applies: it is dropped as soon as a
   * frame shows another step or another car, or a new scenario loads.
   */
  whatIfResult: ExplanationMessage | null;
  /** The selected car's decision trail (null until a frame brings one). */
  trail: Trail | null;
  /**
   * The server's answer to the last `inspect_step`: the selected car at an earlier step. Dropped
   * as soon as a frame shows another step or another car, or a new scenario loads.
   */
  moment: MomentMessage | null;
  episodeEnd: EpisodeEndMessage | null;
  /** The keyboard recording in progress (api v1.20, task 6.1b): null when none is open. */
  recording: RecordingMessage | null;
  /** The dataset the last recording or drive was saved as, until the next recording or scenario. */
  savedDataset: DatasetSavedMessage | null;
  /** The last error the server reported, or null. */
  error: string | null;
  /** The steer and throttle last sent as `key_state`. */
  keys: DriveInput;
}

export interface LiveActions {
  setStatus: (status: ConnectionStatus) => void;
  setTracks: (tracks: TrackInfo[]) => void;
  setGeometry: (geometry: TrackGeometry) => void;
  setActivations: (activations: ActivationCurves) => void;
  /**
   * Ask the server to load a scenario. `changes` are applied on top of the scenario already
   * loaded (or the one last asked for), so changing one setting keeps the others. Remembered so
   * a reconnect loads the same scenario again.
   */
  loadScenario: (changes: Partial<ScenarioRequest>) => void;
  /** File one server message into the store. */
  receive: (message: unknown) => void;
  /** Send held-key input to the server if it differs from what was last sent. */
  setKeys: (input: DriveInput) => void;
  /** Send any command to the server. Returns false if the socket is not open. */
  send: (command: Command) => boolean;
}

type Sender = (text: string) => boolean;
let sender: Sender | null = null;

/** The app gives the store the function that writes to the socket (null when there is none). */
export function attachSender(fn: Sender | null): void {
  sender = fn;
}

const NO_KEYS: DriveInput = { steer: 0, throttle: 0 };

/** The track loaded when the user has not chosen one (if the server has it). */
export const DEFAULT_TRACK = "train_loop_01";

export const initialLive: LiveState = {
  status: "connecting",
  everConnected: false,
  neuronSettings: null,
  restoreNeuron: false,
  tracks: [],
  wanted: null,
  scenario: null,
  geometry: null,
  activations: null,
  frame: null,
  network: null,
  dagNetwork: null,
  whatIfResult: null,
  trail: null,
  moment: null,
  episodeEnd: null,
  recording: null,
  savedDataset: null,
  error: null,
  keys: NO_KEYS,
};

const PARAM_ORDER = ["w_left", "w_right", "bias", "throttle", "activation"] as const;

/** The settings part of a neuron readout. */
export function settingsOf(readout: NeuronReadout): NeuronSettings {
  return {
    w_left: readout.weights[0],
    w_right: readout.weights[1],
    bias: readout.bias,
    throttle: readout.throttle,
    activation: readout.activation,
  };
}

function isServerMessage(value: unknown): value is ServerMessage {
  if (typeof value !== "object" || value === null) return false;
  const type = (value as { type?: unknown }).type;
  return (
    type === "scenario" ||
    type === "network" ||
    type === "dag_network" ||
    type === "explanation" ||
    type === "moment" ||
    type === "frame" ||
    type === "episode_end" ||
    type === "recording" ||
    type === "dataset_saved" ||
    type === "error"
  );
}

export const useLive = create<LiveState & LiveActions>()((set, get) => ({
  ...initialLive,

  setStatus: (status) => {
    // A lost connection ends the server's session, and any recording with it.
    if (status !== "connected") return set({ status, recording: null });
    // A second "connected" means the server was lost and found again: a fresh session.
    const reconnect = get().everConnected;
    set({ status, everConnected: true, restoreNeuron: reconnect && get().neuronSettings !== null });
  },
  setTracks: (tracks) => set({ tracks }),
  setGeometry: (geometry) => set({ geometry }),
  setActivations: (activations) => set({ activations }),

  loadScenario: (changes) => {
    const { scenario, wanted, tracks } = get();
    // Build on what was last asked for (it may not have been answered yet), else on what is loaded.
    const base: Partial<ScenarioRequest> =
      wanted ??
      (scenario === null
        ? {}
        : {
            track: scenario.track,
            policy: scenario.policy,
            n_cars: scenario.n_cars,
            seed: scenario.seed,
            steering: scenario.steering,
            checkpoint: scenario.checkpoint,
            start_shift: scenario.start_shift,
            conditions: scenario.conditions,
            population: scenario.population
              ? {
                  run: scenario.population.run,
                  unit: scenario.population.unit,
                  start: scenario.population.start,
                  ghost_unit: scenario.population.ghost_unit,
                  // the road the race was moved to, if any (limitation L7.7)
                  track: movedRoad(scenario.track, scenario.population),
                }
              : null,
          });
    const fallback = tracks.find((t) => t.name === DEFAULT_TRACK)?.name ?? tracks[0]?.name;
    const track = changes.track ?? base.track ?? fallback;
    if (track === undefined) return; // nothing to load yet
    const policy = changes.policy ?? base.policy ?? "keyboard";
    const checkpoint = changes.checkpoint ?? base.checkpoint;
    const request: ScenarioRequest = {
      track,
      policy,
      n_cars: changes.n_cars ?? base.n_cars ?? 1,
      seed: changes.seed !== undefined ? changes.seed : (base.seed ?? null),
      // Only the keyboard has a steering mode.
      steering: policy === "keyboard" ? (changes.steering ?? base.steering ?? "plain") : "plain",
      // Only a replay names a checkpoint; another track keeps replaying the same one.
      checkpoint: policy === "checkpoint" ? (checkpoint ?? null) : null,
      // A shift applies only to drivers that start from the exam's starts; it carries over
      // between them, so the expert can be watched from the starts a checkpoint was given.
      start_shift:
        policy === "checkpoint" || isExpert(policy)
          ? changes.start_shift !== undefined
            ? changes.start_shift
            : (base.start_shift ?? null)
          : null,
      // Only a race names a generation; changing it keeps the run, start and ghost unless given.
      population:
        policy === "population" ? (changes.population ?? base.population ?? null) : null,
      // Changed conditions carry over, as far as the driver can take them (limitation L12.8).
      conditions: conditionsFor(policy, changes.conditions !== undefined ? changes.conditions : base.conditions),
    };
    set({ wanted: request });
    get().send({ type: "load_scenario", ...request });
  },

  receive: (message) => {
    if (!isServerMessage(message)) return;
    switch (message.type) {
      case "scenario":
        // A new scenario: forget the old frame and ending. The server starts a new keyboard
        // driver with no keys held, so the keys we last sent no longer apply either. A track the
        // server's list does not offer (a GA run's training road, api v1.38, limitation L5.1d)
        // comes with its outline, so it is not fetched.
        set({
          ...(message.geometry !== null ? { geometry: message.geometry } : {}),
          scenario: message,
          frame: null,
          network: null,
          dagNetwork: null,
          whatIfResult: null,
          trail: null,
          moment: null,
          episodeEnd: null,
          recording: null,
          savedDataset: null,
          error: null,
          keys: NO_KEYS,
        });
        break;
      case "network":
        set({ network: message });
        break;
      case "dag_network":
        set({ dagNetwork: message });
        break;
      case "explanation":
        set({ whatIfResult: message });
        break;
      case "moment":
        set({ moment: message });
        break;
      case "frame": {
        const previous = get().frame;
        // A frame at step 0 means a fresh start (after load or reset): any old ending is stale.
        set(message.step === 0 ? { frame: message, episodeEnd: null } : { frame: message });
        // A what-if answer belongs to one car at one moment.
        const result = get().whatIfResult;
        if (result !== null && !answersNow(result, message)) set({ whatIfResult: null });
        // A look at the past ends when the simulation moves on or another car is chosen.
        const moved =
          previous === null || previous.step !== message.step || previous.selected?.index !== message.selected?.index;
        if (moved && get().moment !== null) set({ moment: null });
        const points = message.selected?.trail;
        if (message.selected && points) {
          const window = Math.round((get().scenario?.trail_seconds ?? 60) / (get().scenario?.dt ?? 1 / 30));
          set({ trail: updateTrail(get().trail, message.selected.index, points, message.step - window) });
        }
        const readout = message.selected?.neuron;
        if (readout) {
          const seen = settingsOf(readout);
          const saved = get().neuronSettings;
          if (get().restoreNeuron && saved !== null) {
            set({ restoreNeuron: false });
            for (const name of PARAM_ORDER) {
              if (saved[name] !== seen[name]) get().send({ type: "set_param", name, value: saved[name] });
            }
          } else {
            set({ neuronSettings: seen });
          }
        }
        break;
      }
      case "episode_end":
        set({ episodeEnd: message });
        break;
      case "recording":
        // Recording on: the counts; off: forget it. A new recording clears the "saved" note.
        set(message.on ? { recording: message, savedDataset: null } : { recording: null });
        break;
      case "dataset_saved":
        set({ savedDataset: message });
        break;
      case "error":
        set({ error: message.message });
        break;
    }
  },

  setKeys: (input) => {
    const last = get().keys;
    if (last.steer === input.steer && last.throttle === input.throttle) return;
    if (get().send({ type: "key_state", steer: input.steer, throttle: input.throttle })) {
      set({ keys: input });
    }
  },

  send: (command) => (sender === null ? false : sender(JSON.stringify(command))),
}));
