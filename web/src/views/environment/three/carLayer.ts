// The cars in the 3D world (task 13.2; in a file of their own since task 13.5, ADR-156): every car in the
// top-down view's colour and fading, a race's see-through ghost with its dashed outline, a ring on the
// road round every elite, the violet car that marks where the selected car was at an earlier step, and the
// one that shows where the what-if action would take it (task 13.6).
// Loaded together with `chaseRenderer.ts`, its only user.

import {
  BoxGeometry,
  BufferAttribute,
  type BufferGeometry,
  CylinderGeometry,
  EdgesGeometry,
  Group,
  LineBasicMaterial,
  LineDashedMaterial,
  LineSegments,
  type Material,
  Mesh,
  MeshLambertMaterial,
  type Raycaster,
} from "three";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

import { bodyColor, bodyOf, carAlpha, drawOrder, SPRITE_LENGTH, SPRITE_WIDTH } from "../cars";
import { carSize } from "../drawCars";
import type { Theme } from "../scene";
import type { SceneData } from "../sceneData";
import { splitAlpha, toMap, toWorld3D } from "./coords";
import type { Hit } from "./pick";

const RING_RADIUS = 2.9; // metres, as in the top-down view
const RING_ORDER = 2.5; // painted after the ground's layers (0 to 2) and before the rays (3 to 6)
const FIRST_CAR = 10; // painted after the rays, so a see-through car lets them show
const PAST_ALPHA = 0.5; // the look-back car, as in the top-down view
const WHAT_IF_ALPHA = 0.55; // the what-if car, as in the top-down view

type CarMesh = Mesh<BufferGeometry, MeshLambertMaterial>;

export interface CarLayer {
  group: Group;
  place(data: SceneData, theme: Theme): void;
  /** Every car that `line` hits, with the distance from its start. */
  hits(line: Raycaster): Hit[];
  /** Each car as [x, y, ψ] on the map (metres, radians), read back from the 3D world. */
  poses(): [number, number, number][];
  /** Each car's colour and opacity, "#rrggbb:0.42". */
  looks(): string[];
  /** The cars with an elite's ring round them. */
  ringed(): number[];
  /** The look-back car as [x, y, ψ], or null while the present is shown. */
  past(): [number, number, number] | null;
  /** The what-if car as [x, y, ψ], or null without a what-if answer. */
  whatIf(): [number, number, number] | null;
  dispose(): void;
}

/**
 * The simple car (13.7 makes a better one): boxes and four wheels for a 4.5 × 2.0 m car centred on its
 * position and pointing along +X. Its corners are white or near black; the material's colour
 * multiplies them, so the body takes the car's colour and the tyres stay dark.
 */
function carGeometry(): BufferGeometry {
  // [length, height, width, centre forward, centre up, centre right, tone]
  const boxes = [
    [2.7, 0.42, 1.3, -0.5, 0.5, 0, 1], // body
    [1.35, 0.22, 0.6, 1.5, 0.4, 0, 1], // nose
    [0.3, 0.06, 1.9, 2.1, 0.28, 0, 1], // front wing
    [0.36, 0.08, 1.7, -2.07, 0.98, 0, 1], // rear wing
    [0.12, 0.34, 0.1, -2.0, 0.8, 0.5, 0.1], // its two posts
    [0.12, 0.34, 0.1, -2.0, 0.8, -0.5, 0.1],
    [0.9, 0.24, 0.6, -0.35, 0.82, 0, 0.1], // cockpit
  ];
  const parts = boxes.map(([l, h, w, x, y, z, tone]) => tinted(new BoxGeometry(l, h, w).translate(x, y, z), tone));
  for (const x of [1.32, -1.38]) {
    for (const z of [-0.8, 0.8]) {
      parts.push(tinted(new CylinderGeometry(0.36, 0.36, 0.38, 16).rotateX(Math.PI / 2).translate(x, 0.36, z), 0.1));
    }
  }
  const car = mergeGeometries(parts);
  for (const part of parts) part.dispose();
  return car;
}

/** Give every corner of `geometry` the grey `tone` (1 white, 0 black). */
function tinted(geometry: BufferGeometry, tone: number): BufferGeometry {
  const count = geometry.getAttribute("position").count;
  return geometry.setAttribute("color", new BufferAttribute(new Float32Array(3 * count).fill(tone), 3));
}

const poseOf = ({ position, rotation }: Mesh): [number, number, number] => [...toMap(position.x, position.z), rotation.y];

export function carLayer(): CarLayer {
  const group = new Group();
  const oneCar = carGeometry();
  const edges = new EdgesGeometry(oneCar, 30); // where two faces meet at more than 30°
  const cars: CarMesh[] = [];

  // The ghost's dashed outline, carried by whichever car is the ghost.
  const dashes = new LineSegments(edges, new LineDashedMaterial({ color: "#f3f4f1", dashSize: 0.35, gapSize: 0.3, transparent: true, opacity: 0.75 }));
  dashes.computeLineDistances();

  /** A see-through car with a white outline that is no car of the drive, and cannot be clicked. */
  const marker = (alpha: number, outline: LineBasicMaterial): CarMesh => {
    const car = new Mesh(oneCar, new MeshLambertMaterial({ vertexColors: true, transparent: true, opacity: alpha }));
    const lines = new LineSegments(edges, outline);
    lines.computeLineDistances();
    car.add(lines);
    car.visible = false;
    group.add(car);
    return car;
  };
  const white = { color: "#ffffff", transparent: true };
  const past = marker(PAST_ALPHA, new LineBasicMaterial({ ...white, opacity: PAST_ALPHA }));
  const whatIf = marker(WHAT_IF_ALPHA, new LineDashedMaterial({ ...white, opacity: WHAT_IF_ALPHA, dashSize: 0.35, gapSize: 0.3 }));

  const circle = new LineGeometry();
  circle.setPositions(
    Array.from({ length: 49 }, (_, k) => (k * Math.PI) / 24).flatMap((a) => [RING_RADIUS * Math.cos(a), 0, RING_RADIUS * Math.sin(a)]),
  );
  // Widths in pixels: a dark edge under the elite colour, so it reads on every ground.
  const casing = new LineMaterial({ color: "#080a0e", opacity: 0.5, linewidth: 3.5, transparent: true, depthWrite: false });
  const gold = new LineMaterial({ linewidth: 1.75, transparent: true, depthWrite: false });
  const rings: { car: number; ring: Group }[] = [];

  const addRing = () => {
    const ring = new Group();
    for (const [k, material] of [casing, gold].entries()) {
      const line = new Line2(circle, material);
      line.renderOrder = RING_ORDER + k / 10;
      ring.add(line);
    }
    group.add(ring);
    rings.push({ car: 0, ring });
  };

  return {
    group,
    place({ frame, scenario, selected, moment, ghost }, theme) {
      const count = frame === null || scenario === null ? 0 : frame.cars.x.length;
      while (cars.length < count) {
        const car = new Mesh(oneCar, new MeshLambertMaterial({ vertexColors: true }));
        cars.push(car);
        group.add(car);
      }
      for (const car of cars.splice(count)) {
        group.remove(car);
        car.material.dispose();
      }
      dashes.removeFromParent();
      const info = scenario?.population ?? null;
      const elite = info?.elite.filter((i) => i < count) ?? [];
      while (rings.length < elite.length) addRing();
      rings.forEach(({ ring }, k) => (ring.visible = k < elite.length));
      past.visible = whatIf.visible = false;
      if (frame === null || scenario === null) return;

      const { x, y, psi, status } = frame.cars;
      const { length, width } = carSize(scenario);
      const put = (car: CarMesh, px: number, py: number, heading: number) => {
        car.position.set(...toWorld3D(px, py));
        car.rotation.y = heading;
        car.scale.set(length / SPRITE_LENGTH, 1, width / SPRITE_WIDTH);
      };
      cars.forEach((car, i) => {
        put(car, x[i], y[i], psi[i]);
        const body = bodyOf(info, count, i, selected);
        const { colour, alpha } = splitAlpha(bodyColor(theme, body));
        car.material.color.set(colour);
        car.material.opacity = alpha * carAlpha(body, status[i], i === selected);
        const seeThrough = car.material.opacity < 1;
        if (car.material.transparent !== seeThrough) {
          car.material.transparent = seeThrough;
          car.material.needsUpdate = true;
        }
        if (body.kind === "ghost") car.add(dashes);
      });
      // Cars at exactly the same place (a race's start) show the one painted last: the same order as from
      // above, the best rank over the worse ones, then the ghost, then the selected car.
      const order = drawOrder(info, count, selected);
      if (info !== null && info.ghost_car !== null && info.ghost_car < count && info.ghost_car !== selected) order.push(info.ghost_car);
      if (selected < count) order.push(selected);
      order.forEach((i, k) => (cars[i].renderOrder = FIRST_CAR + k));
      dashes.renderOrder = past.renderOrder = FIRST_CAR + count;
      whatIf.renderOrder = FIRST_CAR + count + 1;

      gold.color.set(theme.elite);
      elite.forEach((i, k) => {
        rings[k].car = i;
        rings[k].ring.position.set(...toWorld3D(x[i], y[i]));
      });

      if (moment !== null) {
        put(past, moment.x, moment.y, moment.psi);
        past.material.color.set(theme.select);
        past.visible = true;
      }
      if (ghost !== null) {
        const [gx, gy, heading] = ghost.what_if_end;
        put(whatIf, gx, gy, heading);
        whatIf.material.color.set(theme.select);
        whatIf.visible = true;
      }
    },
    hits(line) {
      group.updateMatrixWorld();
      return line.intersectObjects(cars, false).map(({ object, distance }) => ({ car: cars.indexOf(object as CarMesh), distance }));
    },
    poses: () => cars.map(poseOf),
    looks: () => cars.map(({ material }) => `#${material.color.getHexString()}:${+material.opacity.toFixed(3)}`),
    ringed: () => rings.filter(({ ring }) => ring.visible).map(({ car }) => car),
    past: () => (past.visible ? poseOf(past) : null),
    whatIf: () => (whatIf.visible ? poseOf(whatIf) : null),
    dispose() {
      for (const { material } of [...cars, past, whatIf, dashes, past.children[0] as LineSegments, whatIf.children[0] as LineSegments]) (material as Material).dispose();
      for (const shared of [oneCar, edges, circle, casing, gold]) shared.dispose();
    },
  };
}
