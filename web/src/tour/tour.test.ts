import { describe, expect, it } from "vitest";

import type { RunSummary, ScenarioMessage } from "../api/generated";
import { STOPS } from "./stops";
import { clampStop, isLoaded, sanitizeIndex, scenarioFor, useTour } from "./tour";

const stop = (id: string) => STOPS.find((s) => s.id === id)!;

const RUN: RunSummary = {
  run_id: "20261207-155509-ga-s7-ga-s10",
  method: "ga",
  tag: "s7-ga-s10",
  status: "completed",
  checkpoints: 31,
  last_unit: 52,
  started_at: "",
  ended_at: null,
  sweep: null,
  study: null,
};

/** The fields of a scenario message the tour compares; the rest does not matter here. */
function scenario(changes: Partial<ScenarioMessage>): ScenarioMessage {
  return {
    track: "train_loop_01",
    policy: "neuron",
    n_cars: 1,
    seed: null,
    checkpoint: null,
    start_shift: null,
    population: null,
    conditions: null,
    ...changes,
  } as ScenarioMessage;
}

describe("sanitizeIndex", () => {
  it("keeps a saved stop and falls back to the first for anything else", () => {
    expect(sanitizeIndex(3, 12)).toBe(3);
    expect(sanitizeIndex(11, 12)).toBe(11);
    for (const bad of [12, -1, 2.5, "3", null, undefined, Number.NaN]) expect(sanitizeIndex(bad, 12)).toBe(0);
  });
});

describe("scenarioFor (what a stop loads)", () => {
  it("keeps what is loaded where the stop says so", () => {
    expect(scenarioFor(stop("start"), null)).toBeNull();
    expect(scenarioFor(stop("compare"), null)).toBeNull();
  });

  it("asks for every field, so nothing carries over from the scenario loaded before", () => {
    expect(scenarioFor(stop("neuron"), null)).toEqual({
      track: "train_loop_01",
      policy: "neuron",
      n_cars: 1,
      seed: null,
      steering: "plain",
      checkpoint: null,
      start_shift: null,
      population: null,
      conditions: null,
    });
    expect(scenarioFor(stop("random"), null)).toMatchObject({ policy: "random_networks", n_cars: 10, seed: 0 });
    expect(scenarioFor(stop("expert"), null)).toMatchObject({ policy: "expert", start_shift: null });
  });

  it("replays a run's newest checkpoint and races its newest generation, ghosted by the one before", () => {
    expect(scenarioFor(stop("imitation"), { ...RUN, method: "imitation", last_unit: 300 })).toMatchObject({
      policy: "checkpoint",
      checkpoint: { run: RUN.run_id, unit: 300, noisy: false },
      start_shift: null,
    });
    expect(scenarioFor(stop("ga"), RUN)).toMatchObject({
      policy: "population",
      population: { run: RUN.run_id, unit: 52, start: 0, ghost_unit: 51 },
    });
  });

  it("loads nothing for a run stop without a run", () => {
    expect(scenarioFor(stop("ppo"), null)).toBeNull();
    expect(scenarioFor(stop("ga"), { ...RUN, last_unit: null })).toBeNull();
  });
});

describe("isLoaded (has the server loaded what the stop asked for?)", () => {
  it("compares the driver, the track and, for random networks, the cars and seed", () => {
    const random = scenarioFor(stop("random"), null)!;
    expect(isLoaded(null, random)).toBe(false);
    expect(isLoaded(scenario({ policy: "random_networks", n_cars: 10, seed: 0 }), random)).toBe(true);
    expect(isLoaded(scenario({ policy: "random_networks", n_cars: 10, seed: 1 }), random)).toBe(false);
    expect(isLoaded(scenario({ policy: "random_networks", n_cars: 10, seed: 0, track: "hairpins_01" }), random)).toBe(false);
    expect(isLoaded(scenario({ policy: "expert", n_cars: 10 }), random)).toBe(false);
  });

  it("compares a replay's run, checkpoint and starts, and a race's run, generation and start", () => {
    const replay = scenarioFor(stop("dagger"), { ...RUN, method: "dagger", last_unit: 10 })!;
    const same = { policy: "checkpoint" as const, checkpoint: { run: RUN.run_id, unit: 10, noisy: false } };
    expect(isLoaded(scenario(same), replay)).toBe(true);
    expect(isLoaded(scenario({ ...same, checkpoint: { run: RUN.run_id, unit: 9, noisy: false } }), replay)).toBe(false);
    // the same checkpoint driven with its noise is another drive (limitation L10.1b)
    expect(isLoaded(scenario({ ...same, checkpoint: { run: RUN.run_id, unit: 10, noisy: true } }), replay)).toBe(false);
    expect(isLoaded(scenario({ ...same, start_shift: { lateral_m: 2, heading_rad: 0 } }), replay)).toBe(false);

    const race = scenarioFor(stop("ga"), RUN)!;
    const raced = { run: RUN.run_id, unit: 52, start: 0, ghost_unit: 51 } as ScenarioMessage["population"];
    expect(isLoaded(scenario({ policy: "population", population: raced }), race)).toBe(true);
    expect(isLoaded(scenario({ policy: "population", population: { ...raced!, start: 3 } }), race)).toBe(false);
  });
});

describe("the tour store", () => {
  it("stops Back at the first stop and Next at the last", () => {
    expect(clampStop(-1, 12)).toBe(0);
    expect(clampStop(0, 12)).toBe(0);
    expect(clampStop(5, 12)).toBe(5);
    expect(clampStop(12, 12)).toBe(11);
  });

  it("starts closed, at stop 1 when nothing is saved (Node has no local storage)", () => {
    expect(useTour.getState().open).toBe(false);
    expect(useTour.getState().index).toBe(0);
  });
});
