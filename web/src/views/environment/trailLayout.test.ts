import { describe, expect, it } from "vitest";

import { activeColour, agoText, gapPaths, nearestTrailStep, polyline, rewardTop, trackWindow, trailStyle, trailValues } from "./trailLayout";

const trail = {
  car: 0,
  steps: [10, 11, 12],
  x: [0, 1, 2],
  y: [0, 0, 0],
  action: [
    [-0.8, 0.2],
    [0, 0.4],
    [0.5, -1],
  ],
  reward: [0.025, 0.05, -4.96],
  value: [4, -1, -2],
};

describe("the part of the trail drawn on the track (limitation L5.6)", () => {
  const steps = [...Array(10).keys()];
  it("is the last steps while driving, and those around the step looked at otherwise", () => {
    expect(trackWindow(steps, null, 4)).toEqual([6, 10]);
    expect(trackWindow(steps, 5, 4)).toEqual([3, 7]); // steps 3 to 6
    expect(trackWindow(steps, 0, 4)).toEqual([0, 4]);
    expect(trackWindow(steps, 9, 4)).toEqual([6, 10]);
  });

  it("is everything for a short drive, and counts from the oldest step still kept", () => {
    expect(trackWindow(steps, 2, 60)).toEqual([0, 10]);
    expect(trackWindow([], 2, 4)).toEqual([0, 0]);
    expect(trackWindow(steps.map((s) => s + 100), 105, 4)).toEqual([3, 7]);
  });
});

describe("trail colours", () => {
  it("take the selected output's value at each point, or nothing when no output is selected", () => {
    expect(trailValues(trail, 0)).toEqual([-0.8, 0, 0.5]);
    expect(trailValues(trail, 1)).toEqual([0.2, 0.4, -1]);
    expect(trailValues(trail, null)).toBeNull();
    expect(trailValues(null, 0)).toBeNull();
  });

  it("take the step reward as a share of the largest; a crash is full strength, not the scale", () => {
    expect(rewardTop(trail.reward)).toBe(0.05);
    expect(trailValues(trail, null, "reward")).toEqual([0.5, 1, -1]);
    expect(trailValues(trail, 0, "reward")).toEqual([0.5, 1, -1]); // whatever output is selected
    expect(rewardTop([0, 0])).toBe(0.001); // a car that has not moved
  });

  it("take the critic's value as a share of the largest size, or the decision without a critic", () => {
    expect(trailValues(trail, null, "value")).toEqual([1, -0.25, -0.5]);
    const none = { ...trail, value: null };
    expect(activeColour(none, "value")).toBe("decision");
    expect(activeColour(trail, "value")).toBe("value");
    expect(activeColour(none, "reward")).toBe("reward");
    expect(trailValues(none, 1, "value")).toEqual([0.2, 0.4, -1]);
  });

  it("sign picks the colour and size the strength (like the rays)", () => {
    expect(trailStyle(0.5).positive).toBe(true);
    expect(trailStyle(-0.5).positive).toBe(false);
    expect(trailStyle(0).width).toBe(1.5);
    expect(trailStyle(-1).width).toBe(5.5);
    expect(trailStyle(3).width).toBe(5.5); // capped at full strength
    expect(trailStyle(1).alpha).toBe(1);
    expect(trailStyle(0.5).width).toBeGreaterThan(trailStyle(0.2).width);
  });
});

describe("the return row", () => {
  it("draws part of a line, so the uncertain end can be dashed", () => {
    expect(polyline([0, 10, 20], [5, 6, 7])).toBe("M0.0 5.0L10.0 6.0L20.0 7.0");
    expect(polyline([0, 10, 20], [5, 6, 7], 1)).toBe("M10.0 6.0L20.0 7.0");
    expect(polyline([], [])).toBe("");
  });

  it("splits the gap into where the first line is higher on screen and where it is lower", () => {
    const { above, below } = gapPaths([0, 10], [2, 8], [5, 5]);
    expect(above).toBe("M0.0 2.0L10.0 5.0L10.0 5.0L0.0 5.0Z"); // only step 0 has height
    expect(below).toBe("M0.0 5.0L10.0 8.0L10.0 5.0L0.0 5.0Z"); // only step 1
    expect(gapPaths([], [], [])).toEqual({ above: "", below: "" });
  });
});

describe("clicking the trail", () => {
  const screen: [number, number][] = [
    [100, 100],
    [120, 100],
    [140, 100],
  ];
  it("finds the nearest point within the radius", () => {
    expect(nearestTrailStep(screen, trail.steps, 118, 103, 12)).toBe(11);
    expect(nearestTrailStep(screen, trail.steps, 141, 99, 12)).toBe(12);
  });
  it("finds nothing farther away", () => {
    expect(nearestTrailStep(screen, trail.steps, 120, 130, 12)).toBeNull();
    expect(nearestTrailStep([], [], 0, 0, 12)).toBeNull();
  });
});

it("says how long ago a step was", () => {
  expect(agoText(60, 1 / 30)).toBe("2.0 s ago");
});
