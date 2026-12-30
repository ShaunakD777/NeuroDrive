import { type Mesh, PerspectiveCamera, Raycaster, Vector2, Vector3 } from "three";
import { describe, expect, it } from "vitest";

import type { FrameMessage, PopulationInfo, ScenarioMessage } from "../../../api/generated";
import type { Theme } from "../scene";
import type { SceneData } from "../sceneData";
import { markOf } from "./carLabels";
import { type CarLayer, carLayer } from "./carLayer";
import { chaseView, FIELD_OF_VIEW, toWorld3D } from "./coords";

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

/** The cars drawn, without the look-back and what-if ones. */
const shownCars = (layer: CarLayer) => layer.group.children.filter((c) => c.renderOrder >= 10 && c.visible);

/** Cars at [x, y] on the map, all heading along +x; the last one is the ghost in a race. */
function scene(places: [number, number][], options: Partial<SceneData> & { status?: number[]; action?: number[][]; population?: Partial<PopulationInfo> } = {}): SceneData {
  const { status = places.map(() => 0), action = places.map(() => [0, 0]), population = null, ...rest } = options;
  return {
    selected: 0,
    moment: null,
    ghost: null,
    compact: false,
    frame: { cars: { x: places.map(([x]) => x), y: places.map(([, y]) => y), psi: places.map(() => 0), status, action } } as unknown as FrameMessage,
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

describe("a car's wheels, lamps and headlights", () => {
  it("turn as far as they are told, and the lamps are brighter while braking than while driving", () => {
    const layer = carLayer();
    const places: [number, number][] = [[0, 0], [20, 0], [40, 0]];
    layer.place(scene(places, { action: [[0.4, 1], [-1, -0.5], [0, -1]], status: [0, 0, 1] }), theme, undefined, { turn: [-0.2, 0.5, 0], metres: [0, 0, 0], then: null, inside: false });
    expect(layer.gear()).toEqual(["-0.200", "0.500b", "0.000"]); // the last one has crashed, so no lamps
    const lamps = layer.group.children.filter((c) => c.renderOrder >= 10 && c.visible).map((car) =>
      car.children.flatMap((part) => {
        const { material } = part as unknown as { material: { color: { r: number }; type: string } };
        return part.visible && material.type === "MeshBasicMaterial" ? [material.color.r] : [];
      }),
    );
    expect(lamps.map((lit) => lit.length)).toEqual([2, 2, 0]); // lamps and the light round them; none after a crash
    expect(lamps[1][0]).toBeGreaterThan(2 * lamps[0][0]);
  });

  it("shine at night only, and only on running cars that are no ghost", () => {
    const layer = carLayer();
    const night = { ...theme, night: true } as Theme;
    layer.place(scene(grid, { population: race, status: [0, 1, 0, 0, 0, 0] }), night);
    expect(layer.gear().map((g) => g.endsWith("l"))).toEqual([true, false, true, true, true, false]);
    layer.place(scene(grid, { population: race }), theme);
    expect(layer.gear().some((g) => g.endsWith("l"))).toBe(false);
  });
});

describe("the tyres", () => {
  it("roll forward by the distance over the radius, front and rear each by its own", () => {
    const layer = carLayer();
    layer.place(scene([[0, 0]]), theme, undefined, { turn: [0.3], metres: [0.51], then: null, inside: false });
    expect(layer.rolled()[0]).toBeCloseTo(0.51, 9);
    const wheels = shownCars(layer)[0].children.filter((part) => part.rotation.z !== 0);
    expect(wheels.map((wheel) => wheel.rotation.z).sort()).toEqual([-0.51 / 0.36, -0.51 / 0.34, -0.51 / 0.34].map((v) => expect.closeTo(v, 9)));
    // The highest point of a front wheel moves ahead, in the direction the wheel is turned to.
    const front = wheels.find((wheel) => wheel.rotation.y !== 0)!;
    const top = new Vector3(0, 0.34, 0).applyEuler(front.rotation);
    expect(top.x).toBeCloseTo(0.34 * Math.sin(1.5) * Math.cos(0.3), 9);
    expect(top.z).toBeCloseTo(-0.34 * Math.sin(1.5) * Math.sin(0.3), 9);
  });

  it("are smeared only while driving fast", () => {
    const shape = (v: number, playing: boolean) => {
      const layer = carLayer();
      const data = scene([[0, 0]]);
      layer.place({ ...data, frame: { ...data.frame!, playing, speed: 1, cars: { ...data.frame!.cars, v: [v] } } }, theme);
      return shownCars(layer)[0].children.map((part) => (part as Mesh).geometry?.getAttribute("position").count).join();
    };
    expect(shape(20, true)).not.toBe(shape(5, true));
    expect(shape(20, false)).toBe(shape(5, true)); // paused: sharp
  });
});

describe("the steering wheel and hands", () => {
  const turn = { turn: [0.056, -0.5], metres: [0, 0], then: { turn: 0.1, metres: 2 }, inside: true };

  it("are only in the Driver camera, in the selected car, turned 3 times as far as its front wheels", () => {
    const layer = carLayer();
    const both: [number, number][] = [[0, 0], [20, 0]];
    layer.place(scene(both, { selected: 1 }), theme, undefined, turn);
    expect(layer.steering()).toBeCloseTo(-1.5, 9);
    layer.place(scene(both), theme, undefined, turn);
    expect(layer.steering()).toBeCloseTo(0.168, 9);
    layer.place(scene(both, { moment: { step: 1, x: 5, y: 0, psi: 0, rays: [] } }), theme, undefined, turn);
    expect(layer.steering()).toBeCloseTo(0.3, 9); // at the earlier step
    layer.place(scene(both), theme, undefined, { ...turn, inside: false });
    expect(layer.steering()).toBeNull();
  });
});

describe("a car between the Chase camera and the selected one", () => {
  const places: [number, number][] = [[0, 0], [-5, 0], [10, 0]];
  const { eye } = chaseView({ x: 0, y: 0, psi: 0 });

  it("is see-through, keeps the look the rules give it, and lets a click through", () => {
    const layer = carLayer();
    layer.place(scene(places), theme, eye);
    expect(layer.gear()).toEqual(["0.000", "0.000w", "0.000"]);
    expect(layer.looks()).toEqual(Array(3).fill("#3987e5:1"));
    // From 20 m behind through the row of cars: the one in the way is no target.
    expect(new Set(hitsAt(layer, 800, 460).map(({ car }) => car)).has(1)).toBe(false);
    layer.place(scene(places), theme, chaseView({ x: 0, y: 0, psi: Math.PI / 2 }).eye);
    expect(layer.gear()[1]).toBe("0.000");
  });

  it("may be the selected car itself while its past is looked at", () => {
    const layer = carLayer();
    const moment = { step: 1, x: 5, y: 0, psi: 0, rays: [] };
    layer.place(scene([[0, 0]], { moment }), theme, chaseView({ x: 5, y: 0, psi: 0 }).eye);
    expect(layer.gear()).toEqual(["0.000w"]);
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
