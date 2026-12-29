import { create } from "zustand";

import type { RunSummary, ScenarioMessage } from "../api/generated";
import { fetchRuns } from "../api/rest";
import { hashFor, parseHash } from "../nav/route";
import { useLayout } from "../state/layout";
import { type LiveState, type ScenarioRequest, useLive } from "../state/live";
import { useSelection } from "../state/selection";
import { defaultGhost } from "../views/environment/population";
import { type PickHow, pickRun } from "./pickRun";
import { S1_NEURON, STOPS, TOUR_TRACK, type TourStop } from "./stops";

// The guided tour's state (task 12.4, ADR-095): whether the card is open, which stop it shows, the
// run picked for that stop, and whether the highlight ring is on. Arriving at a stop sets the app
// up (D4: Next does it by itself) through the stores every view already reads, and sends only
// commands a user could send by hand. Only the stop number is remembered in this browser.

export const TOUR_STORAGE_KEY = "neurodrive.tour.v1";

/** The run a stop shows, once picked. */
export interface TourPick {
  stop: string;
  run: RunSummary | null;
  how: PickHow;
}

export interface TourState {
  open: boolean;
  /** The stop shown, 0-based. */
  index: number;
  /** Folded to one line. */
  folded: boolean;
  /** Whether the highlight ring shows (a click outside the card hides it). */
  spot: boolean;
  /** The run picked for the current stop (null for stops without a run, or while picking). */
  pick: TourPick | null;
  /** True while a stop is being set up. */
  busy: boolean;
  error: string | null;
}

export interface TourActions {
  /** Open the card at the remembered stop and set that stop up. */
  start: () => void;
  close: () => void;
  /** Go to stop `index` (clamped) and set it up. */
  go: (index: number) => void;
  next: () => void;
  back: () => void;
  /** Set the current stop up again, after wandering off. */
  setUpAgain: () => void;
  setFolded: (folded: boolean) => void;
  setSpot: (spot: boolean) => void;
}

/** A saved stop number, or 0 when it is missing or not a stop. */
export function sanitizeIndex(raw: unknown, count: number = STOPS.length): number {
  return typeof raw === "number" && Number.isInteger(raw) && raw >= 0 && raw < count ? raw : 0;
}

/** The stop Back or Next lands on: never before the first or past the last. */
export function clampStop(index: number, count: number = STOPS.length): number {
  return Math.min(Math.max(0, Math.round(index)), count - 1);
}

function loadIndex(): number {
  try {
    const text = globalThis.localStorage?.getItem(TOUR_STORAGE_KEY);
    return text ? sanitizeIndex((JSON.parse(text) as { index?: unknown }).index) : 0;
  } catch {
    return 0;
  }
}

function saveIndex(index: number): void {
  try {
    globalThis.localStorage?.setItem(TOUR_STORAGE_KEY, JSON.stringify({ index }));
  } catch {
    // Storage unavailable: the tour still works, it just starts at stop 1 next time.
  }
}

/**
 * The scenario a stop's driver asks for, or null when the stop keeps what is loaded or needs a run
 * it does not have. Every field is given, so nothing carries over from the loaded scenario.
 */
export function scenarioFor(stop: TourStop, run: RunSummary | null): ScenarioRequest | null {
  const base = {
    track: TOUR_TRACK,
    n_cars: 1,
    seed: null,
    steering: "plain" as const,
    checkpoint: null,
    start_shift: null,
    population: null,
    conditions: null,
  };
  const drive = stop.setup.drive;
  switch (drive.kind) {
    case "keep":
      return null;
    case "neuron":
      return { ...base, policy: "neuron" };
    case "random_networks":
      return { ...base, policy: "random_networks", n_cars: drive.cars, seed: drive.seed };
    case "expert":
      return { ...base, policy: "expert", n_cars: 10 };
    case "replay":
      if (run === null || run.last_unit === null) return null;
      return { ...base, policy: "checkpoint", n_cars: 10, checkpoint: { run: run.run_id, unit: run.last_unit, noisy: false } };
    case "race":
      if (run === null || run.last_unit === null) return null;
      return {
        ...base,
        policy: "population",
        population: { run: run.run_id, unit: run.last_unit, start: 0, ghost_unit: defaultGhost(run.last_unit), track: null },
      };
  }
}

/** Whether the loaded scenario is the one `request` asks for (the server reports what it loaded). */
export function isLoaded(scenario: ScenarioMessage | null, request: ScenarioRequest): boolean {
  // A drive under changed conditions (limitation L12.8) is never the stop's own.
  if (scenario === null || scenario.policy !== request.policy || scenario.conditions !== null) return false;
  switch (request.policy) {
    case "checkpoint":
      return (
        scenario.track === request.track &&
        scenario.checkpoint?.run === request.checkpoint?.run &&
        scenario.checkpoint?.unit === request.checkpoint?.unit &&
        scenario.checkpoint?.noisy === request.checkpoint?.noisy &&
        scenario.start_shift === null
      );
    case "population":
      return (
        scenario.population?.run === request.population?.run &&
        scenario.population?.unit === request.population?.unit &&
        scenario.population?.start === request.population?.start
      );
    case "random_networks":
      return scenario.track === request.track && scenario.n_cars === request.n_cars && scenario.seed === request.seed;
    default:
      return scenario.track === request.track;
  }
}

/** Resolve once `ready(live)` holds, or after `ms` milliseconds (false then). */
function waitForLive(ready: (live: LiveState) => boolean, ms = 10000): Promise<boolean> {
  return new Promise((resolve) => {
    if (ready(useLive.getState())) return resolve(true);
    const stop = useLive.subscribe((live) => {
      if (!ready(live)) return;
      clearTimeout(timer);
      stop();
      resolve(true);
    });
    const timer = setTimeout(() => {
      stop();
      resolve(false);
    }, ms);
  });
}

/** Bumped by every new setup, so an older one still waiting stops when the user moves on. */
let generation = 0;

/**
 * Set stop `stop` up: layout and view first (instant), then pick its run, load its driver and
 * start it, and once the server has answered, select its output and trail colour; a stop about the
 * look-back strip then waits for a few steps and pauses, because the strip shows only then (LV.6).
 */
async function setUp(stop: TourStop): Promise<void> {
  const mine = ++generation;
  const current = () => mine === generation;
  const { setup } = stop;
  const tour = useTour;
  tour.setState({ busy: true, error: null, spot: true, pick: null });

  const layout = useLayout.getState();
  layout.setMode(setup.layout);
  if (setup.partner) layout.setSplitPartner(setup.partner);
  if (setup.experimentTab) layout.setExperimentTab(setup.experimentTab);
  if (parseHash(window.location.hash) !== setup.view) window.location.hash = hashFor(setup.view);

  try {
    let run: RunSummary | null = null;
    if (setup.run) {
      const list = await fetchRuns();
      if (!current()) return;
      const pick = pickRun(list.runs, setup.run);
      run = pick.run;
      tour.setState({ pick: { stop: stop.id, run: pick.run, how: pick.how } });
      if (run !== null) useSelection.getState().select({ runId: run.run_id });
    }

    const request = scenarioFor(stop, run);
    if (request !== null) {
      const live = useLive.getState();
      if (!isLoaded(live.scenario, request)) live.loadScenario(request);
      else if (request.policy === "neuron") live.send({ type: "reset" }); // a car that crashed starts again
      // the neuron keeps its settings through loads, so S1's are sent every time (also to undo a
      // "try this" such as sigmoid when the stop is set up again)
      if (request.policy === "neuron") {
        for (const [name, value] of Object.entries(S1_NEURON)) {
          live.send({ type: "set_param", name: name as keyof typeof S1_NEURON, value });
        }
      }
      // after the load: the server answers in order
      live.send({ type: "play" });
      const loaded = await waitForLive((s) => isLoaded(s.scenario, request));
      if (!current()) return;
      if (!loaded) throw new Error("The server did not load this stop's driver. Is it running?");
    }

    if (setup.output) {
      const arrived = await waitForLive((s) => s.network !== null);
      if (!current()) return;
      const network = useLive.getState().network;
      if (arrived && network !== null) {
        const last = network.layer_sizes.length - 1;
        useSelection.getState().select({
          neuron: { layer: last, index: setup.output === "steer" ? 0 : 1 },
          connection: null,
          output: setup.output,
        });
      }
    }
    if (setup.trailColour) {
      // a trail switched off earlier, even on another day, would hide the colours (limitation LV.2)
      layout.setShowTrail(true);
      useSelection.getState().select({ trailColour: setup.trailColour });
    }
    if (request !== null && setup.pauseAfter !== undefined) {
      const steps = setup.pauseAfter;
      await waitForLive((s) => s.episodeEnd !== null || (s.frame !== null && s.frame.step >= steps));
      if (!current()) return;
      useLive.getState().send({ type: "pause" });
      await waitForLive((s) => s.frame !== null && !s.frame.playing);
    }
  } catch (e) {
    if (current()) tour.setState({ error: (e as Error).message });
  } finally {
    if (current()) tour.setState({ busy: false });
  }
}

export const useTour = create<TourState & TourActions>()((set, get) => ({
  open: false,
  index: loadIndex(),
  folded: false,
  spot: true,
  pick: null,
  busy: false,
  error: null,

  start: () => {
    set({ open: true, folded: false });
    void setUp(STOPS[get().index]);
  },
  close: () => {
    generation += 1; // a setup still waiting stops here
    set({ open: false, busy: false });
  },
  go: (index) => {
    const i = clampStop(index);
    set({ index: i, open: true });
    saveIndex(i);
    void setUp(STOPS[i]);
  },
  next: () => get().go(get().index + 1),
  back: () => get().go(get().index - 1),
  setUpAgain: () => void setUp(STOPS[get().index]),
  setFolded: (folded) => set({ folded }),
  setSpot: (spot) => set({ spot }),
}));
