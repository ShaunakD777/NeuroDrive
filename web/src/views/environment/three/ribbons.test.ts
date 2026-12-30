import { describe, expect, it } from "vitest";

import { toMap } from "./coords";
import { dashes, strips } from "./ribbons";

// Task 13.6: a path as flat strips on the road.

/** The corners of every quad on the map, and that they lie on the ground. */
function corners(positions: number[]): [number, number][][] {
  const quads: [number, number][][] = [];
  for (let i = 0; i < positions.length; i += 12) {
    quads.push([0, 3, 6, 9].map((k) => {
      expect(positions[i + k + 1]).toBe(0);
      return toMap(positions[i + k], positions[i + k + 2]);
    }));
  }
  return quads;
}
const near = (a: number[], b: number[]) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 9));

describe("strips", () => {
  it("lays (10, 5) → (11, 5) 0.58 m wide as four corners, 0.29 m to each side", () => {
    const { positions, pieces } = strips([[10, 5], [11, 5]], () => 0.58);
    const [quad] = corners(positions);
    [[10, 5.29], [10, 4.71], [11, 4.71], [11, 5.29]].forEach((corner, k) => near(quad[k], corner));
    expect(pieces).toEqual([0]);
  });

  it("joins the pieces of a bend without gap or overlap: a right angle's corner lies on the diagonal", () => {
    const [first, second] = corners(strips([[0, 0], [2, 0], [2, 2]], () => 1).positions);
    near(first[3], [1.5, 0.5]); // inside of the bend
    near(first[2], [2.5, -0.5]); // outside of it
    near(second[0], first[3]);
    near(second[1], first[2]);
  });

  it("gives every piece its own width and leaves out a null one, with straight ends beside it", () => {
    const { positions, pieces } = strips([[0, 0], [1, 0], [2, 0], [2, 1]], (k) => [1, null, 2][k]);
    const quads = corners(positions);
    expect(pieces).toEqual([0, 2]);
    near(quads[0][3], [1, 0.5]);
    near(quads[1][0], [1, 0]); // 1 m to the left of (2, 0) for a piece going up
  });

  it("keeps the direction while the car stands, and draws nothing that never moved", () => {
    const quads = corners(strips([[0, 0], [1, 0], [1, 0.001], [1, 0.001]], () => 1).positions);
    near(quads[2][0], [1, 0.501]); // still across the road the car came along
    expect(strips([[3, 3], [3, 3]], () => 1).pieces).toEqual([]);
    expect(strips([[3, 3]], () => 1).pieces).toEqual([]);
  });

  it("does not shoot out at a hairpin turn on the spot", () => {
    const quads = corners(strips([[0, 0], [5, 0], [0, 0.1]], () => 1).positions);
    for (const [x, y] of quads.flat()) expect(Math.hypot(x, y)).toBeLessThan(5.6);
  });
});

describe("dashes", () => {
  it("cuts a straight 5 m into 0–1, 2–3 and 4–5 m", () => {
    const cut = dashes([[0, 0], [5, 0]], 1, 1);
    expect(cut).toEqual([[[0, 0], [1, 0]], [[2, 0], [3, 0]], [[4, 0], [5, 0]]]);
  });

  it("counts along the path through its points, and keeps a corner inside a dash", () => {
    const cut = dashes([[0, 0], [0.6, 0], [0.6, 2]], 1, 1);
    expect(cut).toHaveLength(2);
    near(cut[0].flat(), [0, 0, 0.6, 0, 0.6, 0.4]);
    near(cut[1].flat(), [0.6, 1.4, 0.6, 2]);
  });

  it("has nothing to cut without a path", () => {
    expect(dashes([], 1, 1)).toEqual([]);
    expect(dashes([[1, 1]], 1, 1)).toEqual([]);
  });
});
