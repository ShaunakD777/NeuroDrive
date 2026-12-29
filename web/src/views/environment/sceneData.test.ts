import { describe, expect, it } from "vitest";

import type { FrameMessage, MomentMessage, ScenarioMessage } from "../../api/generated";
import { initialLive, type Trail } from "../../state/live";
import { initialSelection } from "../../state/selection";
import { cameraSubject, outputIndex, raySource, sceneData, trailUntil } from "./sceneData";

// Task 13.1: what the Environment view shows, worked out once for every renderer.

const NOW = { viewStep: null, shownStep: null };
const PAGE = { compact: false, showRays: true, showTrail: true };
const explain = (steer: number[], throttle: number[]) => ({ sensitivity: [steer, throttle] });

/** Two cars; car 1 is selected, at (10, 5) m, heading 0.5 rad, 12 m/s. */
const frame = {
  step: 100,
  playing: false,
  cars: { x: [0, 10], y: [0, 5], psi: [0, 0.5], v: [3, 12] },
  selected: { index: 1, rays: [1, 2, 3, 4, 5], neuron: null, trace: null, explain: explain([1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1]) },
} as unknown as FrameMessage;

/** The same car at step 40, at (4, 2) m, with other rays and another explanation. */
const moment = {
  car: 1, step: 40, x: 4, y: 2, psi: 0.1, v: 9, rays: [9, 8, 7, 6, 5], explain: explain([-1, -2, -3, -4, -5, 0, 0], [0, 0, 0, 0, 0, 0, 0]),
} as unknown as MomentMessage;

/** Steps 0 to 99 at (s, 2s) m; steer s/100, throttle 0.5. */
const steps = [...Array(100).keys()];
const trail: Trail = {
  car: 1,
  steps,
  x: steps,
  y: steps.map((s) => 2 * s),
  action: steps.map((s) => [s / 100, 0.5]),
  reward: steps.map(() => 0.1),
  value: null,
};

const live = { ...initialLive, frame, trail };

describe("sceneData", () => {
  it("shows the present: the selected car, every remembered step, no earlier moment", () => {
    const data = sceneData(live, initialSelection, NOW, PAGE);
    expect(data.selected).toBe(1);
    expect(data.moment).toBeNull();
    expect(data.trail?.steps).toEqual(steps);
    expect(data.trail?.points[30]).toEqual([30, 60]); // metres, not pixels
    expect(data.trail?.values).toBeNull(); // no output chosen: a plain trail
    expect(data.raySensitivity).toBeNull();
  });

  it("colours rays and trail by the selected output", () => {
    const data = sceneData(live, { ...initialSelection, output: "steer" }, NOW, PAGE);
    expect(data.raySensitivity).toEqual([1, 2, 3, 4, 5]); // the five rays, not speed and heading
    expect(data.trail?.values?.[30]).toBe(0.3);
  });

  it("looking back replaces the present explanation and gives the earlier pose and rays", () => {
    const back = { viewStep: 40, shownStep: 40 };
    const data = sceneData({ ...live, moment }, { ...initialSelection, output: "steer" }, back, PAGE);
    expect(data.moment).toEqual({ step: 40, x: 4, y: 2, psi: 0.1, rays: [9, 8, 7, 6, 5] });
    expect(data.raySensitivity).toEqual([-1, -2, -3, -4, -5]);
  });

  it("keeps steps, points and values of a cut trail together", () => {
    // dt = 1 s, so 60 s are 60 steps: the last ones are 40 to 99
    const scenario = { dt: 1 } as ScenarioMessage;
    const cut = sceneData({ ...live, scenario }, { ...initialSelection, output: "steer" }, NOW, PAGE).trail;
    expect(cut?.steps).toEqual(steps.slice(40));
    expect(cut?.points[0]).toEqual([40, 80]);
    expect(cut?.points).toHaveLength(60);
    expect(cut?.values?.[0]).toBe(0.4);
  });

  it("the camera bar's switches count on the page, not in the drawer", () => {
    const off = { showRays: false, showTrail: false };
    const page = sceneData(live, initialSelection, NOW, { compact: false, ...off });
    expect([page.showRays, page.trail]).toEqual([false, null]);
    const drawer = sceneData(live, initialSelection, NOW, { compact: true, ...off });
    expect(drawer.showRays).toBe(true);
    expect(drawer.trail).not.toBeNull();
  });

  it("leaves out another car's trail, and is empty before the first frame", () => {
    expect(sceneData({ ...live, trail: { ...trail, car: 0 } }, initialSelection, NOW, PAGE).trail).toBeNull();
    const empty = sceneData(initialLive, initialSelection, NOW, PAGE);
    expect(empty).toMatchObject({ frame: null, geometry: null, selected: 0, trail: null, moment: null, ghost: null });
    expect(cameraSubject(empty)).toBeNull();
  });
});

describe("trailUntil", () => {
  it("ends at the step being drawn: halfway from 100 to 104 the points of 103 and 104 wait", () => {
    const drawn = { steps: [100, 101, 102, 103, 104], points: [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]], values: [0, 1, 2, 3, 4] };
    expect(trailUntil(drawn, 102)).toEqual({ steps: [100, 101, 102], points: [[0, 0], [1, 0], [2, 0]], values: [0, 1, 2] });
    expect(trailUntil(drawn, 102.9)?.steps).toHaveLength(3);
    expect(trailUntil(drawn, 104)).toBe(drawn);
    expect(trailUntil({ ...drawn, values: null }, 99)).toEqual({ steps: [], points: [], values: null });
    expect(trailUntil(null, 3)).toBeNull();
  });
});

describe("cameraSubject", () => {
  it("is the selected car, or its earlier place standing still", () => {
    expect(cameraSubject({ frame, selected: 1, moment: null })).toEqual({ x: 10, y: 5, psi: 0.5, v: 12 });
    expect(cameraSubject({ frame, selected: 1, moment })).toEqual({ x: 4, y: 2, psi: 0.1, v: 0 });
    expect(cameraSubject({ frame, selected: 2, moment: null })).toBeNull(); // no such car
  });
});

describe("raySource", () => {
  it("is the selected car's present rays, or the ones it had at the earlier step, from there", () => {
    expect(raySource({ frame, moment: null })).toEqual({ x: 10, y: 5, psi: 0.5, distances: [1, 2, 3, 4, 5] });
    expect(raySource({ frame, moment })).toEqual({ x: 4, y: 2, psi: 0.1, distances: [9, 8, 7, 6, 5] });
    expect(raySource({ frame: null, moment: null })).toBeNull();
  });
});

it("outputIndex names the action's columns", () => {
  expect([outputIndex("steer"), outputIndex("throttle"), outputIndex(null)]).toEqual([0, 1, null]);
});
