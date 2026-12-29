import { describe, expect, it } from "vitest";

import { pickCar } from "./pick";

// Task 13.5: which car a click in the 3D picture means.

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
