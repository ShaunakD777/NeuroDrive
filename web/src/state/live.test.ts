import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { ExplanationMessage, FrameMessage, NetworkMessage, ScenarioMessage, TrackGeometry } from "../api/generated";
import { attachSender, initialLive, movedRoad, useLive } from "./live";

function frame(step: number, playing = false): FrameMessage {
  return {
    type: "frame",
    step,
    time: step / 30,
    playing,
    speed: 1,
    cars: {
      x: [0],
      y: [0],
      psi: [0],
      v: [0],
      alive: [true],
      progress: [0],
      status: [0],
      action: [[0, 0]],
    },
    selected: {
      index: 0,
      rays: [1, 2, 3, 4, 5],
      observation: [0, 0, 0, 0, 0, 0, 0],
      neuron: null,
      trace: null,
      explain: null,
      dag_trace: null,
      dag_explain: null,
      trail: null,
      returns: null,
    },
  };
}

const scenario: ScenarioMessage = {
  type: "scenario",
  steering: "plain",
  track: "train_loop_01",
  policy: "keyboard",
  n_cars: 1,
  seed: null,
  checkpoint: null,
  start_shift: null,
  conditions: null,
  population: null,
  network_kind: null,
  dt: 1 / 30,
  time_limit: 90,
  target_laps: 2,
  v_max: 30,
  wheelbase: 2.5,
  car_half_width: 1,
  ray_angles: [1.05, 0.52, 0, -0.52, -1.05],
  ray_range: 50,
  trail_seconds: 60,
  feedback: { progress_scale: 0.1, crash_penalty: 5, gamma: 0.99, from_run: false, critic_unit: null },
  geometry: null,
};

const network: NetworkMessage = {
  type: "network",
  car: 3,
  layer_sizes: [2, 2, 1],
  activations: ["tanh", "tanh"],
  weights: [
    [
      [0.5, -1],
      [1, 0],
    ],
    [[2, 1]],
  ],
  biases: [[0, 0.5], [0.1]],
};

let sent: unknown[];

beforeEach(() => {
  useLive.setState({ ...initialLive });
  sent = [];
  attachSender((text) => {
    sent.push(JSON.parse(text));
    return true;
  });
});

afterEach(() => attachSender(null));

describe("live store: incoming messages", () => {
  it("keeps the scenario and the latest frame", () => {
    useLive.getState().receive(scenario);
    useLive.getState().receive(frame(0));
    useLive.getState().receive(frame(1));
    const state = useLive.getState();
    expect(state.scenario?.track).toBe("train_loop_01");
    expect(state.frame?.step).toBe(1);
  });

  it("keeps the network message, and forgets it when a new scenario is loaded", () => {
    useLive.getState().receive(scenario);
    useLive.getState().receive(network);
    expect(useLive.getState().network?.car).toBe(3);
    expect(useLive.getState().network?.weights[1]).toEqual([[2, 1]]);
    useLive.getState().receive(frame(1));
    expect(useLive.getState().network?.car).toBe(3); // frames do not touch the weights
    useLive.getState().receive(scenario);
    expect(useLive.getState().network).toBeNull();
  });

  it("takes a track's outline from the scenario when the server sends it (api v1.38, L5.1d)", () => {
    // a raced GA generation on a training road the server's track list does not offer
    const road: TrackGeometry = {
      name: "train_gentle_02",
      split: "train",
      width: 12,
      length: 870.409,
      start_s0: 0,
      centerline: [
        [0, 0],
        [10, 0],
      ],
      left: [
        [0, 6],
        [10, 6],
      ],
      right: [
        [0, -6],
        [10, -6],
      ],
    };
    useLive.getState().receive({ ...scenario, track: road.name, geometry: road });
    expect(useLive.getState().geometry).toEqual(road);
    // a scenario without an outline keeps the one the store holds (it is fetched by name)
    useLive.getState().receive(scenario);
    expect(useLive.getState().geometry).toEqual(road);
  });

  it("ignores hello, unknown and malformed messages", () => {
    useLive.getState().receive({ type: "hello", version: "0", api: "v1.2" });
    useLive.getState().receive({ type: "nonsense" });
    useLive.getState().receive("text");
    useLive.getState().receive(null);
    expect(useLive.getState().frame).toBeNull();
    expect(useLive.getState().scenario).toBeNull();
  });

  it("remembers the episode ending until a fresh start (frame at step 0) clears it", () => {
    useLive.getState().receive(frame(60));
    useLive.getState().receive({
      type: "episode_end",
      step: 60,
      time: 2,
      status: ["crashed"],
      progress: [10],
      laps: [0],
    });
    expect(useLive.getState().episodeEnd?.status).toEqual(["crashed"]);
    useLive.getState().receive(frame(61));
    expect(useLive.getState().episodeEnd).not.toBeNull();
    useLive.getState().receive(frame(0));
    expect(useLive.getState().episodeEnd).toBeNull();
  });

  it("stores server errors, and a new scenario clears them along with the old frame", () => {
    useLive.getState().receive({ type: "error", message: "unknown track 'x'" });
    expect(useLive.getState().error).toBe("unknown track 'x'");
    useLive.getState().receive(frame(5));
    useLive.getState().receive(scenario);
    expect(useLive.getState().error).toBeNull();
    expect(useLive.getState().frame).toBeNull();
  });
});

describe("live store: commands", () => {
  it("loadScenario with only a track sends the defaults: one keyboard car, fixed start", () => {
    useLive.getState().loadScenario({ track: "train_loop_01" });
    expect(useLive.getState().wanted).toEqual({
      track: "train_loop_01",
      policy: "keyboard",
      n_cars: 1,
      seed: null,
      steering: "plain",
      checkpoint: null,
      start_shift: null,
      population: null,
      conditions: null,
    });
    expect(sent).toEqual([
      {
        type: "load_scenario",
        track: "train_loop_01",
        policy: "keyboard",
        n_cars: 1,
        seed: null,
        steering: "plain",
        checkpoint: null,
        start_shift: null,
        population: null,
        conditions: null,
      },
    ]);
  });

  it("smooth steering is asked for by the keyboard driver only, and survives other changes", () => {
    useLive.getState().loadScenario({ track: "train_loop_01", steering: "smooth" });
    expect(useLive.getState().wanted?.steering).toBe("smooth");
    useLive.getState().loadScenario({ seed: 3 }); // another setting keeps it
    expect(useLive.getState().wanted?.steering).toBe("smooth");
    useLive.getState().loadScenario({ policy: "expert" }); // another driver: plain
    expect(useLive.getState().wanted?.steering).toBe("plain");
    useLive.getState().loadScenario({ steering: "smooth" });
    expect(useLive.getState().wanted?.steering).toBe("plain"); // not for the expert
    useLive.getState().loadScenario({ policy: "keyboard", steering: "plain" });
    expect(useLive.getState().wanted?.steering).toBe("plain");
    expect(sent.at(-1)).toMatchObject({ type: "load_scenario", policy: "keyboard", steering: "plain" });
  });

  it("changing one setting keeps the others", () => {
    const { loadScenario } = useLive.getState();
    loadScenario({ track: "train_loop_01" });
    loadScenario({ n_cars: 5 });
    loadScenario({ seed: 7 });
    loadScenario({ policy: "constant" });
    expect(sent.at(-1)).toEqual({
      type: "load_scenario",
      track: "train_loop_01",
      policy: "constant",
      n_cars: 5,
      seed: 7,
      steering: "plain",
      checkpoint: null,
      start_shift: null,
      population: null,
      conditions: null,
    });
    loadScenario({ seed: null }); // null means "fixed start", it is not "unchanged"
    expect(sent.at(-1)).toMatchObject({ n_cars: 5, seed: null });
  });

  it("builds on the loaded scenario when nothing was asked for yet, and on the first track", () => {
    useLive.getState().receive(scenario);
    useLive.getState().loadScenario({ n_cars: 3 });
    expect(sent.at(-1)).toMatchObject({ track: "train_loop_01", n_cars: 3, seed: null });

    useLive.setState({ ...initialLive, tracks: [{ name: "first_track", split: "train", group: "usual", title: "first_track" }] });
    useLive.getState().loadScenario({});
    expect(sent.at(-1)).toMatchObject({ track: "first_track", policy: "keyboard", n_cars: 1 });
  });

  it("keeps a start shift between the checkpoint and expert drivers and drops it for others", () => {
    // Task 6.5, ADR-048: the shift moves the exam starts, so only those two drivers use it.
    const { loadScenario } = useLive.getState();
    const shift = { lateral_m: -3, heading_rad: 0.2618 };
    const checkpoint = { run: "r", unit: 2, noisy: false };
    loadScenario({ track: "train_loop_01", policy: "checkpoint", checkpoint, start_shift: shift });
    expect(sent.at(-1)).toMatchObject({ policy: "checkpoint", checkpoint, start_shift: shift });
    loadScenario({ policy: "expert" });
    expect(sent.at(-1)).toMatchObject({ policy: "expert", checkpoint: null, start_shift: shift });
    loadScenario({ policy: "racing_expert_full" }); // api v1.39, ADR-112
    expect(sent.at(-1)).toMatchObject({ policy: "racing_expert_full", start_shift: shift });
    loadScenario({ policy: "constant" });
    expect(sent.at(-1)).toMatchObject({ policy: "constant", start_shift: null });
    loadScenario({ policy: "checkpoint", checkpoint, start_shift: null });
    expect(sent.at(-1)).toMatchObject({ policy: "checkpoint", start_shift: null });
  });

  it("carries changed conditions between drivers, as far as each can take them (limitation L12.8)", () => {
    const { loadScenario } = useLive.getState();
    const weak = { grip: 1, drag: 1, brakes: 0.5, top_speed: 1, engine: 1, noise_m: 4, noise_seed: 122, noise_repeat: 2 };
    const checkpoint = { run: "r", unit: 55, noisy: false };
    loadScenario({ track: "train_loop_01", policy: "checkpoint", checkpoint, conditions: weak });
    expect(sent.at(-1)).toMatchObject({ policy: "checkpoint", conditions: weak });
    loadScenario({ policy: "expert" }); // the expert does not read the sensors: the brakes stay
    expect(sent.at(-1)).toMatchObject({ policy: "expert", conditions: { ...weak, noise_m: 0 } });
    loadScenario({ policy: "neuron" }); // built on the last request, which had no noise left
    expect(sent.at(-1)).toMatchObject({ policy: "neuron", conditions: { ...weak, noise_m: 0 } });
    loadScenario({ policy: "population", population: { run: "r", unit: 5, start: 0, ghost_unit: null, track: null } });
    expect(sent.at(-1)).toMatchObject({ policy: "population", conditions: null });
    loadScenario({ policy: "neuron", conditions: { ...weak, brakes: 1, noise_m: 0 } }); // normal: null
    expect(sent.at(-1)).toMatchObject({ policy: "neuron", conditions: null });
  });

  it("names a GA generation only for the population driver (task 7.6)", () => {
    const { loadScenario } = useLive.getState();
    const population = { run: "r", unit: 5, start: 2, ghost_unit: 4, track: null };
    loadScenario({ track: "train_loop_01", policy: "population", population });
    expect(sent.at(-1)).toMatchObject({ policy: "population", population, checkpoint: null, start_shift: null });
    loadScenario({}); // a reload with no change keeps the same race
    expect(sent.at(-1)).toMatchObject({ policy: "population", population });
    loadScenario({ population: { ...population, unit: 6, ghost_unit: 5 } });
    expect(sent.at(-1)).toMatchObject({ population: { run: "r", unit: 6, start: 2, ghost_unit: 5 } });
    loadScenario({ policy: "expert" });
    expect(sent.at(-1)).toMatchObject({ policy: "expert", population: null });
  });

  it("keeps the road a race was moved to, and only that (limitation L7.7)", () => {
    // A loop-trained generation raced on Monza: the scenario's track is Monza, the info names the loop.
    const info = {
      run: "r", unit: 5, last_unit: 9, start: 2, n_starts: 10, start_s0_m: 1160.1, start_lateral_m: 1.5,
      size: 2, fitness: [1, 0.5], ranks: [0, 1], finished: [1, 0], crashed: [0, 1], elite: [0], champion: 0,
      ghost_unit: 4, ghost_car: 2, ghost_fitness: 0.9, start_roads: null, trained_road: "train_loop_01",
    };
    expect(movedRoad("monza_cw", info)).toBe("monza_cw");
    expect(movedRoad("train_loop_01", info)).toBeNull();
    const { receive, loadScenario } = useLive.getState();
    receive({ ...scenario, track: "monza_cw", policy: "population", n_cars: 3, population: info });
    loadScenario({}); // a reload with no change stays on Monza
    expect(sent.at(-1)).toMatchObject({ policy: "population", population: { run: "r", unit: 5, start: 2, ghost_unit: 4, track: "monza_cw" } });
    useLive.setState({ wanted: null });
    receive({ ...scenario, track: "train_loop_01", policy: "population", n_cars: 3, population: info });
    loadScenario({}); // on its own road no road is named, so another start goes to that start's own road
    expect(sent.at(-1)).toMatchObject({ population: { track: null } });
  });

  it("can ask for the neuron driver and keeps it when other settings change", () => {
    const { loadScenario } = useLive.getState();
    loadScenario({ track: "train_loop_01", policy: "neuron" });
    expect(sent.at(-1)).toMatchObject({ policy: "neuron" });
    loadScenario({ n_cars: 4 });
    expect(sent.at(-1)).toMatchObject({ policy: "neuron", n_cars: 4 });
  });

  it("sends set_param commands unchanged", () => {
    expect(useLive.getState().send({ type: "set_param", name: "w_left", value: -4 })).toBe(true);
    expect(useLive.getState().send({ type: "set_param", name: "activation", value: "sigmoid" })).toBe(true);
    expect(sent).toEqual([
      { type: "set_param", name: "w_left", value: -4 },
      { type: "set_param", name: "activation", value: "sigmoid" },
    ]);
  });

  it("keeps the activation curves the server sent", () => {
    useLive.getState().setActivations({ z: [-1, 0, 1], curves: { tanh: [-0.76, 0, 0.76] } });
    expect(useLive.getState().activations?.curves.tanh[2]).toBe(0.76);
  });

  it("prefers the default track when nothing was asked for, even if it is not listed first", () => {
    useLive.setState({
      ...initialLive,
      tracks: [
        { name: "monza_ccw", split: "heldout", group: "usual", title: "monza_ccw" },
        { name: "monza_cw", split: "train", group: "usual", title: "monza_cw" },
        { name: "train_loop_01", split: "train", group: "usual", title: "train_loop_01" },
      ],
    });
    useLive.getState().loadScenario({});
    expect(sent.at(-1)).toMatchObject({ track: "train_loop_01" });
    useLive.getState().loadScenario({ track: "monza_cw" });
    expect(sent.at(-1)).toMatchObject({ track: "monza_cw" });
  });

  it("does nothing when no track is known yet", () => {
    useLive.getState().loadScenario({ n_cars: 2 });
    expect(sent).toEqual([]);
    expect(useLive.getState().wanted).toBeNull();
  });

  it("sends key_state only when the input changes", () => {
    const { setKeys } = useLive.getState();
    setKeys({ steer: 0, throttle: 0 }); // nothing held and nothing sent before: no message
    setKeys({ steer: 0, throttle: 1 });
    setKeys({ steer: 0, throttle: 1 }); // unchanged: no message
    setKeys({ steer: -1, throttle: 1 });
    setKeys({ steer: 0, throttle: 0 });
    expect(sent).toEqual([
      { type: "key_state", steer: 0, throttle: 1 },
      { type: "key_state", steer: -1, throttle: 1 },
      { type: "key_state", steer: 0, throttle: 0 },
    ]);
  });

  it("does not remember keys it could not send, so the next change is retried", () => {
    attachSender(null);
    useLive.getState().setKeys({ steer: 1, throttle: 0 });
    expect(useLive.getState().keys).toEqual({ steer: 0, throttle: 0 });
    attachSender((text) => {
      sent.push(JSON.parse(text));
      return true;
    });
    useLive.getState().setKeys({ steer: 1, throttle: 0 });
    expect(sent).toEqual([{ type: "key_state", steer: 1, throttle: 0 }]);
  });

  it("forgets the sent keys when a new scenario arrives (the server's keyboard resets)", () => {
    useLive.getState().setKeys({ steer: 1, throttle: 1 });
    useLive.getState().receive(scenario);
    expect(useLive.getState().keys).toEqual({ steer: 0, throttle: 0 });
  });

  it("send reports failure when there is no socket", () => {
    attachSender(null);
    expect(useLive.getState().send({ type: "play" })).toBe(false);
  });
});

describe("live store: neuron settings survive a reconnect", () => {
  function neuronFrame(weights: [number, number], bias = 0, activation = "tanh" as const) {
    const f = frame(0);
    f.selected!.neuron = {
      inputs: [0.2, 0.5],
      input_rays: [0, 4],
      weights,
      bias,
      contributions: [weights[0] * 0.2, weights[1] * 0.5],
      z: 0,
      output: 0,
      activation,
      throttle: 0.24,
    };
    return f;
  }

  it("remembers the settings from every frame that carries a neuron readout", () => {
    useLive.getState().receive(neuronFrame([-12, 12], 0.1));
    expect(useLive.getState().neuronSettings).toEqual({
      w_left: -12,
      w_right: 12,
      bias: 0.1,
      throttle: 0.24,
      activation: "tanh",
    });
  });

  it("after a reconnect, sends back every setting the new session lost", () => {
    const { setStatus, receive } = useLive.getState();
    setStatus("connected");
    receive(neuronFrame([-12, 12], 0.1));
    setStatus("disconnected");
    setStatus("connected"); // the server came back: a brand-new session with a zero neuron
    expect(useLive.getState().restoreNeuron).toBe(true);
    receive(neuronFrame([0, 0], 0));
    expect(sent).toEqual([
      { type: "set_param", name: "w_left", value: -12 },
      { type: "set_param", name: "w_right", value: 12 },
      { type: "set_param", name: "bias", value: 0.1 },
    ]);
    expect(useLive.getState().restoreNeuron).toBe(false);
    receive(neuronFrame([0, 0], 0)); // only once
    expect(sent).toHaveLength(3);
  });

  it("does nothing on the first connection, or when nothing was ever seen", () => {
    useLive.getState().setStatus("connected");
    expect(useLive.getState().restoreNeuron).toBe(false);
    useLive.getState().setStatus("disconnected");
    useLive.getState().setStatus("connected");
    expect(useLive.getState().restoreNeuron).toBe(false); // no settings were ever seen
  });
});

describe("live store: replaying a checkpoint (task 5.9)", () => {
  const ref = { run: "20261102-151223-random_search-default", unit: 20, noisy: false };

  it("sends the checkpoint with the checkpoint driver, and keeps it when the track changes", () => {
    const { loadScenario } = useLive.getState();
    loadScenario({ track: "train_loop_01", policy: "checkpoint", checkpoint: ref });
    expect(sent.at(-1)).toMatchObject({ policy: "checkpoint", checkpoint: ref, track: "train_loop_01" });
    loadScenario({ track: "hairpins_01" });
    expect(sent.at(-1)).toMatchObject({ policy: "checkpoint", checkpoint: ref, track: "hairpins_01" });
  });

  it("drops the checkpoint when another driver is chosen", () => {
    const { loadScenario } = useLive.getState();
    loadScenario({ track: "train_loop_01", policy: "checkpoint", checkpoint: ref });
    loadScenario({ policy: "random_networks" });
    expect(sent.at(-1)).toMatchObject({ policy: "random_networks", checkpoint: null });
  });
});

describe("live store: a what-if answer belongs to one car at one step (limitation LV.1)", () => {
  const answer = { type: "explanation", car: 0, step: 12 } as unknown as ExplanationMessage;
  const kept = (next: FrameMessage) => {
    useLive.setState({ ...initialLive });
    useLive.getState().receive(frame(12));
    useLive.getState().receive(answer);
    useLive.getState().receive(next);
    return useLive.getState().whatIfResult;
  };

  it("stays while frames repeat that step, and goes at the next step or for another car", () => {
    expect(kept(frame(12))).toBe(answer);
    expect(kept(frame(13))).toBeNull();
    expect(kept({ ...frame(12), selected: { ...frame(12).selected!, index: 1 } })).toBeNull();
  });
});

describe("live store: keyboard recording (task 6.1b)", () => {
  beforeEach(() => useLive.setState({ ...initialLive }));

  it("keeps the recording counts while it is on and forgets them when it is off", () => {
    const { receive } = useLive.getState();
    receive({ type: "recording", on: true, episodes: 1, frames: 8 });
    expect(useLive.getState().recording).toMatchObject({ episodes: 1, frames: 8 });
    receive({ type: "dataset_saved", dataset_id: "20261111-120000-keyboard-me", frames: 8, episodes: 1 });
    receive({ type: "recording", on: false, episodes: 0, frames: 0 });
    expect(useLive.getState().recording).toBeNull();
    expect(useLive.getState().savedDataset?.frames).toBe(8); // the note stays until the next recording
    receive({ type: "recording", on: true, episodes: 0, frames: 0 });
    expect(useLive.getState().savedDataset).toBeNull();
  });

  it("a new scenario forgets the saved drive's note (limitation L1.8)", () => {
    const { receive } = useLive.getState();
    receive({ type: "dataset_saved", dataset_id: "20261219-120000-live-neuron", frames: 8, episodes: 2 });
    expect(useLive.getState().savedDataset?.episodes).toBe(2);
    receive(scenario);
    expect(useLive.getState().savedDataset).toBeNull();
  });

  it("a lost connection ends the recording (the server's session is gone)", () => {
    useLive.getState().receive({ type: "recording", on: true, episodes: 1, frames: 3 });
    useLive.getState().setStatus("disconnected");
    expect(useLive.getState().recording).toBeNull();
  });
});
