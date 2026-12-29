import { PerspectiveCamera, Raycaster, Vector2 } from "three";
import { describe, expect, it } from "vitest";

import type { FrameMessage, PopulationInfo, ScenarioMessage } from "../../../api/generated";
import type { Theme } from "../scene";
import type { SceneData } from "../sceneData";
import { markOf } from "./carLabels";
import { type CarLayer, carLayer } from "./carLayer";
import { FIELD_OF_VIEW, toWorld3D } from "./coords";

// Task 13.5: the cars in the 3D world, read back from it, with Three.js's own camera and line test.

const theme = {
  rank: ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf"],
  livery: Array(10).fill("#3987e5"),
  solo: "#f4f5f7",
  plain: "#c9ccd2",
  ghostBody: "rgba(240, 242, 246, 0.5)",
  elite: "#f2c230",
  select: "#b9a6ff",
} as Theme;

/** Cars at [x, y] on the map, all heading along +x; the last one is the ghost in a race. */
function scene(places: [number, number][], options: Partial<SceneData> & { status?: number[]; population?: Partial<PopulationInfo> } = {}): SceneData {
  const { status = places.map(() => 0), population = null, ...rest } = options;
  return {
    selected: 0,
    moment: null,
    ghost: null,
    compact: false,
    frame: { cars: { x: places.map(([x]) => x), y: places.map(([, y]) => y), psi: places.map(() => 0), status } } as unknown as FrameMessage,
    scenario: { wheelbase: 2.5, car_half_width: 1, population } as unknown as ScenarioMessage,
    ...rest,
  } as SceneData;
}

/** Five networks in ranks 2, 0, 4, 1, 3 with car 1 the elite, and the ghost (car 5) on the elite's place. */
const race = { size: 5, ranks: [2, 0, 4, 1, 3], elite: [1], ghost_car: 5, ghost_unit: 1 };
const grid: [number, number][] = [[0, 0], [20, 4], [30, -4], [40, 4], [50, 0], [20, 4]];

/** The cars hit through pixel (px, py) of a 1600 × 800 picture, seen from map point (−20, 0), 2 m up, along +x. */
function hitsAt(layer: CarLayer, px: number, py: number) {
  const camera = new PerspectiveCamera(FIELD_OF_VIEW, 2, 0.5, 4000);
  camera.position.set(...toWorld3D(-20, 0, 2));
  camera.lookAt(...toWorld3D(0, 0, 2));
  camera.updateMatrixWorld();
  const line = new Raycaster();
  line.setFromCamera(new Vector2(px / 800 - 1, 1 - py / 400), camera);
  return layer.hits(line);
}

describe("the cars of a race", () => {
  it("have their rank's colour, fade when stopped, and the ghost is see-through whatever its status", () => {
    const layer = carLayer();
    layer.place(scene(grid, { population: race, selected: 4, status: [0, 1, 0, 2, 1, 1] }), theme);
    expect(layer.looks()).toEqual([
      "#6da7ec:1",
      "#cde2fb:0.42", // crashed
      "#256abf:1",
      "#9ec5f4:0.42", // finished
      "#3987e5:1", // stopped too, but selected
      "#f0f2f6:0.375", // 0.5 × 0.75
    ]);
    expect(layer.ringed()).toEqual([1]);
  });

  it("are painted worst first, then the ghost, then the selected car", () => {
    const layer = carLayer();
    layer.place(scene(grid, { population: race, selected: 3 }), theme);
    const cars = layer.group.children.filter((c) => c.renderOrder >= 10 && c.visible);
    const painted = cars.map((car, i) => ({ i, order: car.renderOrder })).sort((a, b) => a.order - b.order);
    expect(painted.map(({ i }) => i)).toEqual([2, 4, 0, 1, 5, 3]);
  });

  it("lose the ghost and the rings when the next drive is no race", () => {
    const layer = carLayer();
    layer.place(scene(grid, { population: race }), theme);
    layer.place(scene([[0, 0]]), theme);
    expect(layer.looks()).toEqual(["#f4f5f7:1"]);
    expect(layer.ringed()).toEqual([]);
    expect(layer.poses()).toEqual([[0, 0, 0]]);
  });
});

describe("the look-back car", () => {
  it("stands at the earlier place while every car stays where it is now", () => {
    const layer = carLayer();
    const moment = { step: 40, x: 4, y: 2, psi: 0.1, rays: [] };
    layer.place(scene([[10, 5], [20, 6]], { moment }), theme);
    expect(layer.past()).toEqual([4, 2, 0.1]);
    expect(layer.poses().map(([x, y]) => [x, y])).toEqual([[10, 5], [20, 6]]);
    layer.place(scene([[10, 5], [20, 6]]), theme);
    expect(layer.past()).toBeNull();
  });

  it("is not a car to click: the line goes through it to the car behind", () => {
    const layer = carLayer();
    const moment = { step: 40, x: -10, y: 0, psi: 0, rays: [] };
    layer.place(scene([[0, 0]], { moment }), theme);
    expect(new Set(hitsAt(layer, 800, 460).map(({ car }) => car))).toEqual(new Set([0]));
  });
});

describe("the what-if car", () => {
  it("stands where the what-if path ends, cannot be clicked, and goes with the answer", () => {
    const layer = carLayer();
    const ghost = { what_if_end: [-10, 0, 0.3] } as unknown as SceneData["ghost"];
    layer.place(scene([[0, 0]], { ghost }), theme);
    expect(layer.whatIf()).toEqual([-10, 0, 0.3]);
    expect(layer.past()).toBeNull();
    expect(new Set(hitsAt(layer, 800, 460).map(({ car }) => car))).toEqual(new Set([0]));
    layer.place(scene([[0, 0]]), theme);
    expect(layer.whatIf()).toBeNull();
  });
});

describe("a click's line", () => {
  it("hits a car 20 m away 34 pixels beside its middle but not 38", () => {
    // The rear wheels, 1.38 m behind the middle, are 0.99 m to each side and up to 0.72 m high: 18.26 m from
    // the camera (the wheel is 0.36 m thick there), 693 × 0.99 / 18.26 = 37.6 pixels.
    const layer = carLayer();
    layer.place(scene([[0, 0]]), theme);
    const y = 400 + (693 * (2 - 0.36)) / 18.26;
    expect(hitsAt(layer, 834, y).length).toBeGreaterThan(0);
    expect(hitsAt(layer, 840, y)).toEqual([]);
    expect(hitsAt(layer, 834, y)[0].distance).toBeGreaterThan(18);
  });

  it("hits both of two cars at one place, at the same distance", () => {
    const layer = carLayer();
    layer.place(scene([[0, 0], [0, 0]]), theme);
    const hits = hitsAt(layer, 800, 460);
    const nearest = [0, 1].map((car) => Math.min(...hits.filter((h) => h.car === car).map((h) => h.distance)));
    expect(nearest[0]).toBeCloseTo(nearest[1], 9);
  });
});

describe("markOf", () => {
  const near = 693 / 100; // pixels per metre 100 m away
  const far = 693 / 300;

  it("gives a stopped car a badge near by and a dot far away, the selected one always a badge", () => {
    const data = scene(grid, { population: race, status: [1, 1, 0, 2, 3, 1] });
    expect(markOf(data, 1, near).badge).toBe("full");
    expect(markOf(data, 1, far).badge).toBe("dot");
    expect(markOf(data, 0, far).badge).toBe("full");
    expect(markOf(data, 2, near).badge).toBeNull();
    expect(markOf(data, 5, near)).toEqual({ number: false, name: false, ghost: true, badge: null });
  });

  it("names the selected car only while the camera is at an earlier step", () => {
    const moment = { step: 1, x: 0, y: 0, psi: 0, rays: [] };
    expect(markOf(scene(grid), 0, near)).toEqual({ number: false, name: false, ghost: false, badge: null });
    expect(markOf(scene(grid, { moment }), 0, near).name).toBe(true);
    expect(markOf(scene(grid, { moment }), 1, near)).toEqual({ number: true, name: false, ghost: false, badge: null });
  });
});
