// The cars in the 3D world (task 13.2; in a file of their own since task 13.5, ADR-156): every car in the
// top-down view's colour and fading, with its front wheels turned as far as it really turns, its tail lamps and its
// headlights at night (task 13.7, `carModel.ts`), the steering wheel and hands of the Driver camera, a race's see-through ghost with its dashed outline, a ring on the
// road round every elite, the violet car that marks where the selected car was at an earlier step, and the
// one that shows where the what-if action would take it (task 13.6).
// Loaded together with `chaseRenderer.ts`, its only user.

import {
  type BufferGeometry,
  CustomBlending,
  EdgesGeometry,
  Group,
  LineBasicMaterial,
  LineDashedMaterial,
  LineSegments,
  type Material,
  MaxEquation,
  Mesh,
  MeshBasicMaterial,
  MeshLambertMaterial,
  MeshPhongMaterial,
  type Raycaster,
} from "three";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";

import { bodyColor, bodyOf, carAlpha, drawOrder, isBraking, SPRITE_LENGTH, SPRITE_WIDTH } from "../cars";
import { carSize } from "../drawCars";
import type { Theme } from "../scene";
import type { SceneData } from "../sceneData";
import { beamGeometry, FRONT_WHEEL, frontWheelGeometry, glowGeometry, lampGeometry, paintGeometry, REAR_AXLE, rearWheelsGeometry, SUIT, trimGeometry } from "./carModel";
import { solidity, splitAlpha, toMap, toWorld3D, type Vec3 } from "./coords";
import { drivingHands } from "./drivingHands";
import type { Hit } from "./pick";
import { tyrePictures } from "./tyrePicture";

const RING_RADIUS = 2.9; // metres, as in the top-down view
const RING_ORDER = 2.5; // painted after the ground's layers (0 to 2) and before the rays (3 to 6)
const BEAM_ORDER = 2.06; // on the road, under the trail
const FIRST_CAR = 10; // painted after the rays, so a see-through car lets them show
const PAST_ALPHA = 0.5; // the look-back car, as in the top-down view
const WHAT_IF_ALPHA = 0.55; // the what-if car, as in the top-down view

const LIGHT = "#f3f4f1"; // helmets and the ghost's outline, as in the top-down view
const BRAKE = "#ff4338"; // the tail lamps while braking, and the light round them
const BRAKE_GLOW = "#c9281f";
const TAIL = "#a8231d"; // the same while not braking: a faint glow
const TAIL_GLOW = "#4a0f0c";
const BEAM = "#6d6a5e";

/** One car: the painted body, which carries the parts that keep their own colour or move by themselves. */
interface CarParts {
  body: Mesh<BufferGeometry, MeshPhongMaterial>;
  trim: Mesh<BufferGeometry, MeshLambertMaterial>;
  rears: Mesh<BufferGeometry, MeshPhongMaterial>;
  wheels: Mesh<BufferGeometry, MeshPhongMaterial>[];
  lamps: Mesh;
  glow: Mesh;
  braking: boolean;
  beam: Mesh;
  /** The opacity the top-down view's rules give it, before making room for the camera. */
  alpha: number;
}

/** From this speed (metres a second on screen) a tyre is drawn smeared: a sharp one would seem to stand or roll back. */
const SMEARED = 7;

/** How far wheels are turned (radians, left positive) and have rolled (metres), and who sees the steering wheel. */
export interface Wheels {
  /** Every car's front wheels now (`motion.ts: drivenWheelAngle`). */
  turn: number[];
  /** How far every car has driven. */
  metres: number[];
  /** Both for the selected car at the earlier step being looked at, or null. */
  then: { turn: number; metres: number } | null;
  /** Whether the camera is in the car, with the steering wheel and the driver's hands before it. */
  inside: boolean;
}

export interface CarLayer {
  group: Group;
  /** Put every car in its place; `eye` is the camera, which other cars must not block. Without `rolling` all wheels are straight. */
  place(data: SceneData, theme: Theme, eye?: Vec3, rolling?: Wheels): void;
  /** Every car that `line` hits, with the distance from its start. */
  hits(line: Raycaster): Hit[];
  /** Each car as [x, y, ψ] on the map (metres, radians), read back from the 3D world. */
  poses(): [number, number, number][];
  /** Each car's colour and opacity, "#rrggbb:0.42", before making room for the camera (see `gear`). */
  looks(): string[];
  /** Each car's front wheels (radians), then "b" braking, "l" headlights, "w" see-through because it is in the way: "-0.200bl". */
  gear(): string[];
  /** How far each car's tyres have rolled since the drive began, metres. */
  rolled(): number[];
  /** How far the steering wheel before the camera is turned (radians, left positive), or null when none is shown. */
  steering(): number | null;
  /** The cars with an elite's ring round them. */
  ringed(): number[];
  /** The look-back car as [x, y, ψ], or null while the present is shown. */
  past(): [number, number, number] | null;
  /** The what-if car as [x, y, ψ], or null without a what-if answer. */
  whatIf(): [number, number, number] | null;
  dispose(): void;
}

/** Whether a car was made more see-through than its own state asks for. */
const inTheWay = ({ body, alpha }: CarParts) => body.material.opacity < alpha - 1e-6;

const poseOf = ({ position, rotation }: Mesh): [number, number, number] => [...toMap(position.x, position.z), rotation.y];

export function carLayer(): CarLayer {
  const group = new Group();
  const paint = paintGeometry();
  const edges = new EdgesGeometry(paint, 40); // where two faces meet at more than 40°
  const [trim, chosenTrim] = [trimGeometry(LIGHT), trimGeometry("#b9a6ff", SUIT)];
  const [frontWheel, rearWheels, fastFront, fastRears] = [frontWheelGeometry(), rearWheelsGeometry(), frontWheelGeometry(true), rearWheelsGeometry(true)];
  const [lamp, tailGlow, brakeGlow, beam] = [lampGeometry(), glowGeometry(TAIL_GLOW), glowGeometry(BRAKE_GLOW), beamGeometry(BEAM)];
  const [tailLamp, brakeLamp] = [TAIL, BRAKE].map((color) => new MeshBasicMaterial({ color, fog: false }));
  const slick = tyrePictures();
  const hands = drivingHands();
  // The brighter of beam and road is shown, so the beams of 50 cars at one place are as bright as one.
  const beamMaterial = new MeshBasicMaterial({ vertexColors: true, blending: CustomBlending, blendEquation: MaxEquation, transparent: true, depthWrite: false, fog: false });
  const cars: CarParts[] = [];

  const buildCar = (): CarParts => {
    // No haze: a car's colour says who it is, also far away.
    const body = new Mesh(paint, new MeshPhongMaterial({ vertexColors: true, specular: "#3a3a3a", shininess: 50, fog: false }));
    const dark = new MeshLambertMaterial({ vertexColors: true, fog: false });
    // The faint sheen of soft, warm rubber.
    const rubber = new MeshPhongMaterial({ vertexColors: true, map: slick?.slow ?? null, specular: "#34373b", shininess: 14, fog: false });
    const wheels = [-1, 1].map((side) => {
      const wheel = new Mesh(frontWheel, rubber);
      wheel.position.set(FRONT_WHEEL.forward, FRONT_WHEEL.up, side * FRONT_WHEEL.side);
      return wheel;
    });
    const parts = {
      body,
      trim: new Mesh(trim, dark),
      rears: new Mesh(rearWheels, rubber),
      wheels,
      lamps: new Mesh(lamp, tailLamp),
      glow: new Mesh(tailGlow, beamMaterial),
      braking: false,
      beam: new Mesh(beam, beamMaterial),
      alpha: 1,
    };
    parts.lamps.visible = parts.glow.visible = parts.beam.visible = false;
    parts.rears.position.set(REAR_AXLE.forward, REAR_AXLE.up, 0);
    parts.beam.renderOrder = BEAM_ORDER;
    body.add(parts.trim, parts.rears, ...wheels, parts.lamps, parts.glow, parts.beam);
    for (const mesh of [body, parts.trim, parts.rears, ...wheels]) mesh.receiveShadow = true;
    group.add(body);
    return parts;
  };
  const solid = ({ body, trim: rest, rears, wheels }: CarParts) => [body, rest, rears, ...wheels];
  /** Paint a whole car with one opacity and as number `order`. */
  const show = (car: CarParts, opacity: number, order?: number) => {
    const seeThrough = opacity < 1;
    for (const mesh of solid(car)) {
      mesh.castShadow = !seeThrough;
      if (order !== undefined) mesh.renderOrder = order;
    }
    if (order !== undefined) car.lamps.renderOrder = car.glow.renderOrder = order;
    for (const material of [car.body.material, car.trim.material, car.rears.material]) {
      material.opacity = opacity;
      if (material.transparent === seeThrough) continue;
      material.transparent = seeThrough;
      material.needsUpdate = true;
    }
  };
  /** Turn the front wheels by `turn` and roll all four `metres` far: one turn is 2π times the radius, forward is clockwise from the right. */
  const roll = ({ wheels, rears }: CarParts, turn: number, metres: number, fast = false) => {
    for (const wheel of wheels) {
      wheel.rotation.set(0, turn, -metres / FRONT_WHEEL.up);
      wheel.geometry = fast ? fastFront : frontWheel;
    }
    rears.rotation.z = -metres / REAR_AXLE.up;
    rears.geometry = fast ? fastRears : rearWheels;
    rears.material.map = (fast ? slick?.fast : slick?.slow) ?? null; // the front wheels share the material
  };
  const disposeCar = ({ body, trim: rest, rears }: CarParts) => {
    group.remove(body);
    body.material.dispose();
    rest.material.dispose();
    rears.material.dispose();
  };

  // The ghost's dashed outline, carried by whichever car is the ghost.
  const dashes = new LineSegments(edges, new LineDashedMaterial({ color: LIGHT, dashSize: 0.35, gapSize: 0.3, transparent: true, opacity: 0.75 }));
  dashes.computeLineDistances();

  /** A see-through car with a white outline that is no car of the drive, and cannot be clicked. */
  const marker = (alpha: number, outline: LineBasicMaterial): { car: CarParts; lines: LineSegments } => {
    const car = buildCar();
    const lines = new LineSegments(edges, outline);
    lines.computeLineDistances();
    car.body.add(lines);
    show(car, alpha);
    car.body.visible = false;
    return { car, lines };
  };
  const white = { color: "#ffffff", transparent: true };
  const pastMarker = marker(PAST_ALPHA, new LineBasicMaterial({ ...white, opacity: PAST_ALPHA }));
  const whatIfMarker = marker(WHAT_IF_ALPHA, new LineDashedMaterial({ ...white, opacity: WHAT_IF_ALPHA, dashSize: 0.35, gapSize: 0.3 }));
  const [past, whatIf] = [pastMarker.car.body, whatIfMarker.car.body];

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
    place({ frame, scenario, selected, moment, ghost }, theme, eye, rolling) {
      const count = frame === null || scenario === null ? 0 : frame.cars.x.length;
      while (cars.length < count) cars.push(buildCar());
      for (const car of cars.splice(count)) disposeCar(car);
      dashes.removeFromParent();
      hands.group.removeFromParent();
      const info = scenario?.population ?? null;
      const elite = info?.elite.filter((i) => i < count) ?? [];
      while (rings.length < elite.length) addRing();
      rings.forEach(({ ring }, k) => (ring.visible = k < elite.length));
      past.visible = whatIf.visible = false;
      if (frame === null || scenario === null) return;

      const { x, y, psi, v, status, action } = frame.cars;
      const { length, width } = carSize(scenario);
      const put = (car: Mesh, px: number, py: number, heading: number) => {
        car.position.set(...toWorld3D(px, py));
        car.rotation.y = heading;
        car.scale.set(length / SPRITE_LENGTH, 1, width / SPRITE_WIDTH);
      };
      // Cars at exactly the same place (a race's start) show the one painted last: the same order as from
      // above, the best rank over the worse ones, then the ghost, then the selected car.
      const order = drawOrder(info, count, selected);
      if (info !== null && info.ghost_car !== null && info.ghost_car < count && info.ghost_car !== selected) order.push(info.ghost_car);
      if (selected < count) order.push(selected);
      const subject = moment ?? { x: x[selected], y: y[selected] }; // whom the camera looks at
      order.forEach((i, k) => {
        const car = cars[i];
        put(car.body, x[i], y[i], psi[i]);
        const body = bodyOf(info, count, i, selected);
        const { colour, alpha } = splitAlpha(bodyColor(theme, body));
        car.body.material.color.set(colour);
        car.alpha = alpha * carAlpha(body, status[i], i === selected);
        const room = eye === undefined || (i === selected && moment === null) ? 1 : solidity(eye, subject, x[i], y[i]);
        show(car, car.alpha * room, FIRST_CAR + k);
        // A car in the way must not hide what is behind it, which may be painted later.
        for (const mesh of solid(car)) mesh.material.depthWrite = room === 1;
        car.trim.geometry = i === selected ? chosenTrim : trim;
        roll(car, rolling?.turn[i] ?? 0, rolling?.metres[i] ?? 0, frame.playing && status[i] === 0 && v[i] * frame.speed > SMEARED);
        const racing = body.kind !== "ghost";
        // Tail lamps: a faint glow while it drives, bright while it brakes.
        car.lamps.visible = car.glow.visible = racing && room === 1 && status[i] === 0;
        car.braking = car.lamps.visible && isBraking(status[i], action?.[i]);
        car.lamps.material = car.braking ? brakeLamp : tailLamp;
        car.glow.geometry = car.braking ? brakeGlow : tailGlow;
        car.beam.visible = racing && theme.night && status[i] === 0;
        if (body.kind === "ghost") car.body.add(dashes);
      });
      dashes.renderOrder = FIRST_CAR + count;
      show(pastMarker.car, PAST_ALPHA, FIRST_CAR + count);
      show(whatIfMarker.car, WHAT_IF_ALPHA, FIRST_CAR + count + 1);
      pastMarker.lines.renderOrder = FIRST_CAR + count;
      whatIfMarker.lines.renderOrder = FIRST_CAR + count + 1;

      gold.color.set(theme.elite);
      elite.forEach((i, k) => {
        rings[k].car = i;
        rings[k].ring.position.set(...toWorld3D(x[i], y[i]));
      });

      if (moment !== null) {
        put(past, moment.x, moment.y, moment.psi);
        past.material.color.set(theme.select);
        past.visible = true;
        roll(pastMarker.car, rolling?.then?.turn ?? 0, rolling?.then?.metres ?? 0);
      }
      if (rolling?.inside && selected < count) {
        // In the car the camera is in: at an earlier step the one that stands there.
        const [car, angle] = moment !== null ? [past, rolling.then?.turn ?? 0] : [cars[selected].body, rolling.turn[selected] ?? 0];
        car.add(hands.group);
        hands.turn(angle);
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
      // A car made see-through because it is in the way is no target: the click means what is behind it.
      return cars.flatMap((car, i) =>
        inTheWay(car) ? [] : line.intersectObjects(solid(car), false).map(({ distance }) => ({ car: i, distance })),
      );
    },
    poses: () => cars.map(({ body }) => poseOf(body)),
    looks: () => cars.map(({ body, alpha }) => `#${body.material.color.getHexString()}:${+alpha.toFixed(3)}`),
    gear: () =>
      cars.map(
        (car) => `${car.wheels[0].rotation.y.toFixed(3)}${car.braking ? "b" : ""}${car.beam.visible ? "l" : ""}${inTheWay(car) ? "w" : ""}`,
      ),
    rolled: () => cars.map(({ rears }) => -rears.rotation.z * REAR_AXLE.up),
    steering: () => (hands.group.parent === null ? null : hands.angle()),
    ringed: () => rings.filter(({ ring }) => ring.visible).map(({ car }) => car),
    past: () => (past.visible ? poseOf(past) : null),
    whatIf: () => (whatIf.visible ? poseOf(whatIf) : null),
    dispose() {
      for (const car of [...cars, pastMarker.car, whatIfMarker.car]) disposeCar(car);
      for (const { material } of [dashes, pastMarker.lines, whatIfMarker.lines]) (material as Material).dispose();
      for (const shared of [paint, edges, trim, chosenTrim, frontWheel, rearWheels, fastFront, fastRears, lamp, tailGlow, brakeGlow, beam, tailLamp, brakeLamp, beamMaterial, hands, circle, casing, gold]) shared.dispose();
      slick?.slow.dispose();
      slick?.fast.dispose();
    },
  };
}
