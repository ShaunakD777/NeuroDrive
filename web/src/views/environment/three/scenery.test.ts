import { describe, expect, it } from "vitest";

import type { TrackGeometry } from "../../../api/generated";
import { distanceToCentreline, trackArt } from "../trackArt";
import { boards, TREE_CLEAR, trees } from "./scenery";

// Task 13.7: decoration beside the track. The road used here comes back past itself, 40 m away, so a tree
// 20 m outside one straight would stand on the other.

const WIDTH = 12;

/** Two straights of 300 m, 40 m apart, joined by half circles, driven anticlockwise; points every metre. */
function hairpins(): TrackGeometry {
  const r = 20;
  const length = 600 + 2 * Math.PI * r;
  const n = Math.round(length);
  const at = (s: number): [number, number, number] => {
    if (s < 300) return [s, 0, 0];
    if (s < 300 + Math.PI * r) return [300 + r * Math.sin((s - 300) / r), r - r * Math.cos((s - 300) / r), (s - 300) / r];
    if (s < 600 + Math.PI * r) return [600 + Math.PI * r - s, 2 * r, Math.PI];
    const a = (s - 600 - Math.PI * r) / r;
    return [-r * Math.sin(a), r + r * Math.cos(a), Math.PI + a];
  };
  const poses = Array.from({ length: n }, (_, i) => at((i * length) / n));
  const edge = (side: number) => poses.map(([x, y, h]) => [x - (side * WIDTH * Math.sin(h)) / 2, y + (side * WIDTH * Math.cos(h)) / 2]);
  return { name: "hairpins", split: "train", width: WIDTH, length, start_s0: 0, centerline: poses.map(([x, y]) => [x, y]), left: edge(1), right: edge(-1) };
}

const track = hairpins();

describe("trees", () => {
  const all = trees(track);

  it("stand at least 10 m clear of every piece of road, also of the straight that comes back", () => {
    expect(all.length).toBeGreaterThan(50);
    for (const { x, y } of all) expect(distanceToCentreline(track, [x, y])).toBeGreaterThan(WIDTH / 2 + TREE_CLEAR);
  });

  it("are the same every time", () => {
    expect(trees(hairpins())).toEqual(all);
  });
});

describe("the distance boards", () => {
  it("are the top-down view's, outside the road, each facing the cars that come along", () => {
    const all = boards(track);
    expect(all.map(({ x, y, metres }) => ({ x, y, metres }))).toEqual(trackArt(track).boards);
    expect(all.map(({ metres }) => metres)).toEqual([100, 200, 300, 400, 500, 600]);
    for (const { x, y } of all) expect(distanceToCentreline(track, [x, y])).toBeGreaterThan(WIDTH / 2 + 3);
    expect(all[0].heading).toBeCloseTo(0, 6); // on the first straight, driven along +x
    expect(Math.abs(all[3].heading)).toBeCloseTo(Math.PI, 6); // on the way back
  });
});
