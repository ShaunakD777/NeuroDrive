import { describe, expect, it } from "vitest";

import { type ClickableTrail, pickAny, pickCar, pickStep } from "./pick";

// What a click in the 3D picture means: a car (task 13.5) or a point of the trail (task 13.6).

describe("pickCar", () => {
  it("takes the nearest car the line hits, whatever the order of the hits", () => {
    const hits = [{ car: 3, distance: 12 }, { car: 5, distance: 9 }, { car: 3, distance: 11 }];
    expect(pickCar(hits, [], 0, 0)).toBe(5);
    expect(pickCar([...hits].reverse(), [], 0, 0)).toBe(5);
  });

  it("prefers a hit to a nearer middle: a click on a near car's wing is that car", () => {
    expect(pickCar([{ car: 0, distance: 7 }], [[300, 400], [102, 100]], 100, 100)).toBe(0);
  });

  it("takes the later of two cars at the same place, as from above", () => {
    const hits = [{ car: 50, distance: 9 }, { car: 2, distance: 9 }];
    expect(pickCar(hits, [], 0, 0)).toBe(50);
    expect(pickCar([...hits].reverse(), [], 0, 0)).toBe(50);
    expect(pickCar([], [[10, 10], [10, 10]], 10, 12)).toBe(1);
  });

  it("without a hit takes the nearest middle within 24 pixels", () => {
    const middles: ([number, number] | null)[] = [[130, 100], [110, 100], null];
    expect(pickCar([], middles, 100, 100)).toBe(1);
    expect(pickCar([], [[124, 100]], 100, 100)).toBe(0);
    expect(pickCar([], [[124.1, 100]], 100, 100)).toBeNull();
    expect(pickCar([], [null], 0, 0)).toBeNull(); // behind the camera
  });
});

/** Steps 7 to 9, 1 m apart; on screen 58 pixels apart, as 5 to 6 m in front of the Chase camera. */
const trail: ClickableTrail = {
  steps: [7, 8, 9],
  points: [[0, 0], [1, 0], [2, 0]],
  screen: [[400, 747], [400, 689], [400, 650]],
  halfWidth: 0.625,
};

describe("pickStep", () => {
  it("takes the nearer end of the piece of tape clicked, 29 pixels from both points", () => {
    expect(pickStep(trail, [0.45, 0.3], 430, 720)).toEqual({ step: 7, pixels: 0 });
    expect(pickStep(trail, [0.55, 0.3], 430, 718)).toEqual({ step: 8, pixels: 0 });
    expect(pickStep(trail, [0.5, 0.7], 470, 718)).toBeNull(); // beside the tape
  });

  it("beside the tape takes the nearest point within 12 pixels, also with sky behind it", () => {
    expect(pickStep(trail, null, 400, 662)).toEqual({ step: 9, pixels: 12 });
    expect(pickStep(trail, null, 400, 663)).toBeNull();
    expect(pickStep({ ...trail, screen: [null, null, null] }, null, 400, 650)).toBeNull();
  });

  it("has no tape across a missing step or behind the camera", () => {
    expect(pickStep({ ...trail, steps: [7, 9, 10] }, [0.3, 0], 0, 0)).toBeNull();
    expect(pickStep({ ...trail, screen: [null, null, [400, 650]] }, [0.3, 0], 0, 0)).toBeNull();
  });
});

describe("pickAny", () => {
  const middles: [number, number][] = [[400, 640], [600, 640]]; // car 0 is selected
  it("a car the line hits wins, even over the tape behind it", () => {
    expect(pickAny([{ car: 0, distance: 9 }], middles, 0, trail, [1, 0], 400, 689)).toEqual({ car: 0 });
  });

  it("without a hit another car near by wins, the selected one only when it is nearer than the trail", () => {
    expect(pickAny([], [[0, 0], [400, 660]], 0, trail, [2, 0], 400, 650)).toEqual({ car: 1 });
    expect(pickAny([], middles, 0, trail, null, 400, 648)).toEqual({ step: 9 }); // 2 pixels against 8
    expect(pickAny([], middles, 0, trail, null, 400, 642)).toEqual({ car: 0 }); // 8 against 2
    expect(pickAny([], middles, 0, trail, [2, 0], 400, 642)).toEqual({ step: 9 }); // on the tape itself
  });

  it("means the car alone while driving (no trail to click), and nothing far from everything", () => {
    expect(pickAny([], middles, 0, null, [2, 0], 400, 648)).toEqual({ car: 0 });
    expect(pickAny([], middles, 0, trail, [50, 50], 100, 700)).toBeNull();
  });
});
