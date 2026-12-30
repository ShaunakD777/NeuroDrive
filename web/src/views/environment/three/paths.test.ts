import { type Mesh } from "three";
import { describe, expect, it } from "vitest";

import type { GhostPaths } from "../../../api/generated";
import type { Theme } from "../scene";
import type { SceneData } from "../sceneData";
import { pathLayer } from "./paths";

// Task 13.6: the trail and the what-if paths, read back from the 3D world's own numbers.

const theme = { pos: "#6aa2ff", neg: "#ff9a4a", select: "#b9a6ff" } as Theme;
const scene = (part: Partial<SceneData>) => ({ trail: null, ghost: null, ...part }) as SceneData;
const points = [[10, 5], [11, 5], [12, 5], [13, 5]];

describe("the trail", () => {
  it("runs from point to point in the top-down view's colours, widths in metres", () => {
    const layer = pathLayer();
    layer.place(scene({ trail: { steps: [4, 5, 6, 7], points, values: [0.5, -1, 0, 0.9] } }), theme);
    const { trail } = layer.read();
    expect(trail.map(({ colour }) => colour)).toEqual(["#6aa2ff", "#ff9a4a", "#6aa2ff"]);
    trail.forEach(({ from, to }, k) => expect([from, to]).toEqual([points[k], points[k + 1]]));
    [3.5 / 10, 5.5 / 10, 1.5 / 10].forEach((width, k) => expect(trail[k].width).toBeCloseTo(width, 5));
    [0.675, 1, 0.35].forEach((alpha, k) => expect(trail[k].alpha).toBeCloseTo(alpha, 5));
  });

  it("has a gap where a step is missing, and goes when it is switched off", () => {
    const layer = pathLayer();
    layer.place(scene({ trail: { steps: [4, 5, 7, 8], points, values: null } }), theme);
    expect(layer.read().trail.map(({ from }) => from[0])).toEqual([10, 12]);
    expect(layer.read().trail[0].colour).toBe("#b9a6ff");
    layer.place(scene({}), theme);
    expect(layer.read().trail).toEqual([]);
    expect(layer.group.children.some((mesh) => mesh.visible)).toBe(false);
  });

  it("grows past the room first made for it, and shrinks again", () => {
    const layer = pathLayer();
    const long = (n: number) => ({ steps: [...Array(n).keys()], points: Array.from({ length: n }, (_, k) => [k, 2]), values: null });
    for (const n of [10, 1800, 3]) {
      layer.place(scene({ trail: long(n) }), theme);
      const { trail } = layer.read();
      expect(trail).toHaveLength(n - 1);
      expect(trail[n - 2].to).toEqual([n - 1, 2]);
      for (const mesh of layer.group.children.slice(0, 2) as Mesh[]) expect(mesh.geometry.drawRange.count).toBe(6 * (n - 1));
    }
  });
});

describe("the what-if paths", () => {
  const ghost = {
    seconds: 1,
    real: [[0, 0], [5, 0]],
    what_if: [[0, 0], [3, 0], [3, 3]],
    real_end: [5, 0, 0],
    what_if_end: [3, 3, 1.57],
  } as unknown as GhostPaths;

  it("draws the real one in 1 m dashes up to its dot and the what-if one whole", () => {
    const layer = pathLayer();
    layer.place(scene({ ghost }), theme);
    const { real, whatIf } = layer.read();
    expect(real.map(({ from, to }) => [from[0], to[0]])).toEqual([[0, 1], [2, 3], [4, 5]]);
    expect(real[0].colour).toBe("#ffffff");
    expect(real[0].alpha).toBeCloseTo(0.85, 5);
    expect(whatIf.map(({ from, to }) => [from, to])).toEqual([[[0, 0], [3, 0]], [[3, 0], [3, 3]]]);
    expect(whatIf[0].colour).toBe("#b9a6ff");
    expect(whatIf[0].width).toBeCloseTo(0.3, 5);
    expect(layer.end()).toEqual([5, 0]);
    layer.place(scene({}), theme);
    expect([layer.read().real, layer.read().whatIf, layer.end()]).toEqual([[], [], null]);
  });

  it("is painted over the trail and the rays and under the cars, without hiding by depth", () => {
    const layer = pathLayer();
    const orders = (layer.group.children as Mesh[]).map(({ renderOrder }) => renderOrder);
    expect(orders.slice(0, 2).every((o) => o > 2 && o < 2.5)).toBe(true);
    expect(orders.slice(2).every((o) => o > 6 && o < 10)).toBe(true);
    expect((layer.group.children as Mesh[]).some(({ material }) => !Array.isArray(material) && material.depthWrite)).toBe(false);
  });
});
