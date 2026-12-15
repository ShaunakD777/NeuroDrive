import { create } from "zustand";

import type { SelectedCar } from "../api/generated";
import { useLive } from "./live";

// The selection store: the single place the UI remembers what the user has picked. Every view
// reads from it and writes to it, which is how clicking in one view changes the others
// (docs/ARCHITECTURE.md §8.1-8.2). The server owns which car's details it sends; `selectCar`
// asks it to change, and the store follows whatever car the server's frames say is selected.

export type Mode = "live" | "replay";
export type OutputName = "steer" | "throttle";
/** What colours the trail on the track (task 10.8): the selected output's decision, the step
 * reward, or what the critic expected from each point on. */
export type TrailColour = "decision" | "reward" | "value";

/** One neuron: which layer (0 = the inputs), and which position within that layer. */
export interface NeuronRef {
  layer: number;
  index: number;
}

/** One connection (weight): the weight layer it belongs to, the source neuron and the target neuron. */
export interface ConnectionRef {
  layer: number;
  from: number;
  to: number;
}

export interface SelectionState {
  mode: Mode;
  runId: string | null;
  /** Which checkpoint of the run. */
  unit: number | null;
  carId: number | null;
  /**
   * The car last asked for with `select_car` that no frame has confirmed yet, or null. While it is
   * set, frames still showing the old car (sent before the server got the request) do not move
   * `carId` back, so quick clicks on ‹ › each count from the car just asked for.
   */
  pendingCar: number | null;
  neuron: NeuronRef | null;
  connection: ConnectionRef | null;
  /** Time index within the shown drive. */
  step: number;
  output: OutputName | null;
  /** What-if overrides: observation index -> value typed or dragged by the user. */
  whatIf: Record<number, number>;
  /**
   * The neuron a row of the output inspector is pointing at right now (redesign step N2), or
   * null. Transient, like a hover: the diagram emphasises it while the pointer is on the row.
   */
  peek: NeuronRef | null;
  /** The look-back strip's choice of trail colour; kept when another scenario loads. */
  trailColour: TrailColour;
}

export interface SelectionActions {
  /** Change some fields and leave the rest as they are. */
  select: (changes: Partial<SelectionState>) => void;
  /** Go back to nothing selected. */
  reset: () => void;
  /**
   * Select car `index` everywhere: remember it and ask the server for that car's details
   * (`select_car`). Does nothing if it is already the selected car. The neuron and connection
   * selections are kept, so the same neuron can be compared across cars.
   */
  selectCar: (index: number) => void;
  /**
   * Select a neuron of a network with `layers` layers (inputs to outputs), or clear it if it is
   * already selected. Selecting a neuron clears the connection; an output neuron also sets
   * `output` (steer for the first output, throttle for the second).
   */
  toggleNeuron: (ref: NeuronRef, layers: number) => void;
  /** Select a connection, or clear it if it is already selected. Clears the neuron. */
  toggleConnection: (ref: ConnectionRef) => void;
  /** Set what-if input `k` to `value` (the other overrides stay). */
  setWhatIf: (k: number, value: number) => void;
  /** Remove every what-if override. */
  clearWhatIf: () => void;
  /** Point at a neuron from outside the diagram (an inspector row), or stop pointing (null). */
  setPeek: (ref: NeuronRef | null) => void;
}

export const initialSelection: SelectionState = {
  mode: "live",
  runId: null,
  unit: null,
  carId: null,
  pendingCar: null,
  neuron: null,
  connection: null,
  step: 0,
  output: null,
  whatIf: {},
  peek: null,
  trailColour: "decision",
};

const OUTPUT_NAMES: OutputName[] = ["steer", "throttle"];

export const useSelection = create<SelectionState & SelectionActions>()((set, get) => ({
  ...initialSelection,
  select: (changes) => set(changes),
  reset: () => set({ ...initialSelection, whatIf: {} }),

  selectCar: (index) => {
    if (get().carId === index) return;
    set({ carId: index, pendingCar: index });
    useLive.getState().send({ type: "select_car", index });
  },

  toggleNeuron: (ref, layers) => {
    const current = get().neuron;
    if (current !== null && current.layer === ref.layer && current.index === ref.index) {
      set({ neuron: null, output: null });
      return;
    }
    const isOutput = ref.layer === layers - 1;
    set({
      neuron: ref,
      connection: null,
      output: isOutput ? (OUTPUT_NAMES[ref.index] ?? null) : null,
    });
  },

  toggleConnection: (ref) => {
    const c = get().connection;
    if (c !== null && c.layer === ref.layer && c.from === ref.from && c.to === ref.to) {
      set({ connection: null });
      return;
    }
    set({ connection: ref, neuron: null, output: null });
  },

  setWhatIf: (k, value) => set({ whatIf: { ...get().whatIf, [k]: value } }),
  clearWhatIf: () => set({ whatIf: {} }),
  setPeek: (ref) => {
    const current = get().peek;
    if (current === ref) return;
    if (current !== null && ref !== null && current.layer === ref.layer && current.index === ref.index) return;
    set({ peek: ref });
  },
}));

/** Number of rays: inputs 0 to 4 of the observation are the rays, far-left to far-right. */
const RAY_COUNT = 5;

/**
 * Which rays the Environment view should emphasise for the current selection:
 * - neuron driver: the two rays the neuron reads, while the neuron is selected;
 * - network: ray k when input neuron k (k < 5) is selected, or a weight leaving it.
 * Speed and heading error (inputs 5 and 6) have no ray. Anything else highlights nothing.
 */
export function raysFor(
  selection: Pick<SelectionState, "neuron" | "connection">,
  selected: (Pick<SelectedCar, "neuron" | "trace"> & { dag_trace?: SelectedCar["dag_trace"] }) | null | undefined,
): number[] {
  if (selected === null || selected === undefined) return [];
  if (selected.neuron !== null && selected.neuron !== undefined) {
    return selection.neuron === null ? [] : [...selected.neuron.input_rays];
  }
  // a NEAT (DAG) network (task 9B.5) has inputs in column 0 too, so a selected input lights its ray
  const network = selected.trace ?? selected.dag_trace ?? null;
  if (network === null) return [];
  const { neuron, connection } = selection;
  if (neuron !== null && neuron.layer === 0 && neuron.index < RAY_COUNT) return [neuron.index];
  if (connection !== null && connection.layer === 0 && connection.from < RAY_COUNT) {
    return [connection.from];
  }
  return [];
}

// Follow the server: its frames say which car is selected (it starts at car 0 after every
// scenario load), and a new scenario may have a different network, so neuron and connection
// selections from the old one no longer apply. What-if overrides describe one car at one moment,
// so they are dropped when the step or the car changes.
useLive.subscribe((live, previous) => {
  const selection = useSelection.getState();
  if (live.scenario !== previous.scenario && live.scenario !== null) {
    // the server starts every scenario at car 0, so an unanswered request no longer applies
    useSelection.setState({ neuron: null, connection: null, output: null, whatIf: {}, pendingCar: null, peek: null });
  }
  const moved =
    live.frame !== null &&
    previous.frame !== null &&
    (live.frame.step !== previous.frame.step ||
      live.frame.selected?.index !== previous.frame.selected?.index);
  if (moved && Object.keys(selection.whatIf).length > 0) useSelection.setState({ whatIf: {} });
  const index = live.frame?.selected?.index;
  const pending = useSelection.getState().pendingCar;
  if (index === undefined) return;
  if (pending !== null) {
    // wait for the frame that answers the latest request; earlier frames still show the old car
    if (index === pending) useSelection.setState({ pendingCar: null, carId: index });
    return;
  }
  if (index !== selection.carId) {
    useSelection.setState({ carId: index });
  }
});
