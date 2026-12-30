// Smooth motion for the 3D cameras (task 13.3, ADR-156). The server sends at most 30 pictures of the
// cars a second and a screen shows 60 or more, so the cars are drawn on the way from one picture to the
// next, and the camera swings behind the selected car instead of being fixed to it. This changes only
// what is drawn: nothing here is shown as a number or sent anywhere, and while the simulation is
// paused every car stands exactly where the server says.
//
// Pure: numbers in, numbers out, with the time (milliseconds) given by the caller. No Three.js.

import type { FrameMessage } from "../../../api/generated";
import { LARGEST_WHEEL_ANGLE, wheelAngle } from "./coords";

/** The gap between the car's heading and the camera's halves every 0.15 driven seconds. */
export const SWING_HALF_LIFE = 0.15;
/** Below this gap (radians) the camera is exactly behind the car, and drawing can stop. */
const SETTLED = 0.0005;

/** Where every car is drawn: map metres and heading ψ in radians, one entry per car. */
export interface Poses {
  x: number[];
  y: number[];
  psi: number[];
}

/** The turn from heading `from` to `to` the short way round, in [−π, π]. Example: 3.1 → −3.1 is +0.083. */
export function shortTurn(from: number, to: number): number {
  const turn = to - from;
  return turn - 2 * Math.PI * Math.round(turn / (2 * Math.PI));
}

/** The share u (0 to 1) of the way from heading `from` to `to`, the short way. At u = 1 exactly `to`. */
export function blendAngle(from: number, to: number, u: number): number {
  return u >= 1 ? to : from + u * shortTurn(from, to);
}

/** The share u of the way from every number of `a` to its partner in `b`. At u = 1 exactly `b`. */
export function blendNumbers(a: number[], b: number[], u: number): number[] {
  return u >= 1 ? b : a.map((v, i) => v + u * (b[i] - v));
}

/** The share u of the way from pose to pose, every car in a straight line. At u = 1 exactly `to`. */
export function blendPoses(from: Poses, to: Poses, u: number): Poses {
  if (u >= 1) return to;
  return {
    x: blendNumbers(from.x, to.x, u),
    y: blendNumbers(from.y, to.y, u),
    psi: from.psi.map((psi, i) => blendAngle(psi, to.psi[i], u)),
  };
}

/**
 * The camera's heading after `seconds` more: its gap to the car's heading ψ is multiplied by
 * 0.5^(seconds / 0.15). Example: a gap of 0.4 rad is 0.2 after 0.15 s and 0.1 after 0.30 s, however many
 * pictures were drawn meanwhile.
 */
export function swing(camera: number, psi: number, seconds: number): number {
  const gap = shortTurn(psi, camera) * 0.5 ** (seconds / SWING_HALF_LIFE);
  return Math.abs(gap) < SETTLED ? psi : psi + gap;
}

/** One car's place on the map at one step. */
type Pose = Record<"x" | "y" | "psi", number>;

/**
 * How far the front wheels really were turned (radians, left positive) while the server moved a car from pose
 * `a` to pose `b` in `seconds`. Over d metres it turned by Δψ, so its bend was κ = Δψ / d, and a car with
 * `wheelbase` Lw drives that bend with its wheels at atan(Lw · κ). At speed the tyres' grip allows less bend than
 * the steering asks for, so this is less than the asked angle. Example: 0.6667 m and 0.015 rad in one step at
 * 20 m/s → κ = 0.0225, atan(2.5 · 0.0225) = 0.056 rad (3°), although full steer asks for 0.5 rad (29°).
 * Below 1 m/s a pose's rounding would show, and grip never limits there: the asked angle for `steer`.
 */
export function drivenWheelAngle(a: Pose, b: Pose, seconds: number, wheelbase: number, steer: number): number {
  const d = Math.hypot(b.x - a.x, b.y - a.y);
  if (d < seconds * 1) return wheelAngle(steer);
  const angle = Math.atan((wheelbase * shortTurn(a.psi, b.psi)) / d);
  return Math.max(-LARGEST_WHEEL_ANGLE, Math.min(LARGEST_WHEEL_ANGLE, angle));
}

/** What is drawn at one instant. */
export interface Shown {
  poses: Poses;
  /** How long the selected car's rays are drawn, metres (task 13.4); null without a selected car. */
  rays: number[] | null;
  /** How far every car's front wheels are turned, radians, left positive (task 13.7). */
  wheels: number[];
  /** How far every car has driven since the first frame, metres: its tyres have rolled that far. */
  metres: number[];
  /** The step whose place the cars are drawn at; between two steps while blending (task 13.6). */
  step: number;
  /** The heading the camera stands behind, radians. */
  heading: number;
  /** Whether the picture still changes by itself, so the next screen refresh must draw again. */
  moving: boolean;
}

export interface Motion {
  /** Note a frame the moment it arrives; `dt` is the seconds of one step, `wheelbase` the cars' in metres. The same frame again does nothing. */
  receive(frame: FrameMessage, dt: number, time: number, wheelbase: number): void;
  /** How far car `car`'s front wheels were turned and its tyres had rolled at an earlier step, or null when no frame told. */
  wheelsAt(step: number, car: number): { turn: number; metres: number } | null;
  /**
   * The cars and the camera's heading at `time`, for a camera behind car `selected`; null before the first
   * frame or without that car. With `rigid` the camera has the car's own heading (the Driver camera, reduced motion).
   */
  at(time: number, selected: number, rigid: boolean): Shown | null;
}

/** Everything drawn at one step: a frame of the server's, or a place between two of them. */
interface Place extends Pick<Shown, "poses" | "wheels" | "metres" | "rays" | "step"> {
  /** The car the rays belong to; null without one. */
  car: number | null;
}

/** The place at `step`, between place `a` and the later place `b`. Another car's rays are never blended: `b`'s at once. */
function blendPlaces(a: Place, b: Place, step: number): Place {
  const u = (step - a.step) / (b.step - a.step);
  return {
    step,
    poses: blendPoses(a.poses, b.poses, u),
    wheels: blendNumbers(a.wheels, b.wheels, u),
    metres: blendNumbers(a.metres, b.metres, u),
    car: b.car,
    rays: a.rays === null || b.rays === null || a.car !== b.car ? b.rays : blendNumbers(a.rays, b.rays, u),
  };
}

/** So many frames' wheel angles are kept for looking back: more than two minutes of driving. */
const REMEMBERED = 4000;

/** Follows one drive. Start a new one for a new scenario, so nothing is blended across the two. */
export function createMotion(): Motion {
  let frame: FrameMessage | null = null;
  // The blend in progress. `way` starts with what was drawn when `frame` arrived, then come the server's
  // frames the cars have not reached yet, and `frame` last. The cars are drawn along it, so when several
  // frames arrive in a bunch (a busy computer), they follow the road's bend instead of cutting the corner.
  let way: Place[] = [];
  let wheels: number[] = []; // at `frame`
  let metres: number[] = []; // driven until `frame`
  let past: { step: number; wheels: number[]; metres: number[] }[] = []; // of this drive, oldest first
  let arrived = 0;
  let duration = 0; // milliseconds; 0 = show the frame itself at once
  let camera: { car: number; heading: number; time: number } | null = null;

  const share = (time: number) => (duration === 0 ? 1 : Math.min(1, Math.max(0, (time - arrived) / duration)));
  /** What is drawn at `time`: between the two places of `way` around the step due then, and at the end exactly the last. */
  const placeAt = (time: number): Place => {
    const [start, end] = [way[0], way[way.length - 1]];
    const step = start.step + share(time) * (end.step - start.step);
    if (step >= end.step) return end;
    const next = way.findIndex((place) => place.step > step);
    return blendPlaces(way[next - 1], way[next], step);
  };

  /** Every car's wheel angle at `next`, from the way it moved since the frame before; a stopped car's stays. */
  const turned = ({ step, cars }: FrameMessage, previous: FrameMessage | null, dt: number, wheelbase: number) => {
    const steps = previous === null ? 0 : step - previous.step;
    const known = previous !== null && steps >= 0 && previous.cars.x.length === cars.x.length;
    if (known && steps === 0) return wheels;
    const pose = ({ x, y, psi }: Poses, i: number) => ({ x: x[i], y: y[i], psi: psi[i] });
    return cars.x.map((_, i) => {
      const steer = cars.action?.[i]?.[0] ?? 0;
      if (!known) return wheelAngle(steer);
      if (previous.cars.status?.[i] > 0) return wheels[i];
      return drivenWheelAngle(pose(previous.cars, i), pose(cars, i), steps * dt, wheelbase, steer);
    });
  };

  return {
    receive(next, dt, time, wheelbase) {
      if (next === frame) return;
      const previous = frame;
      const steps = previous === null ? 0 : next.step - previous.step;
      if (steps < 0) camera = null; // a reset: straight behind the car again
      const blends =
        previous !== null && next.playing && steps > 0 && next.cars.x.length === previous.cars.x.length;
      // Starting from what is drawn now, not from the previous frame, keeps an early frame from making
      // the cars jump. The blend takes as long as the new steps took to drive: 1 step at speed 1 is 33 ms.
      const drawn = blends ? placeAt(time) : null;
      wheels = turned(next, previous, dt, wheelbase);
      const goesOn = previous !== null && steps >= 0 && next.cars.x.length === previous.cars.x.length;
      metres = next.cars.x.map((x, i) =>
        goesOn ? metres[i] + Math.hypot(x - previous.cars.x[i], next.cars.y[i] - previous.cars.y[i]) : 0,
      );
      if (!goesOn) past = [];
      if (past.at(-1)?.step !== next.step) past.push({ step: next.step, wheels, metres });
      if (past.length > REMEMBERED) past.shift();
      const place: Place = { step: next.step, poses: next.cars, wheels, metres, car: next.selected?.index ?? null, rays: next.selected?.rays ?? null };
      way = drawn === null ? [place] : [drawn, ...way.filter(({ step }) => step > drawn.step), place];
      duration = blends ? (1000 * steps * dt) / next.speed : 0;
      arrived = time;
      frame = next;
    },
    wheelsAt(step, car) {
      // A frame that covers several steps tells their one average bend, so the first frame not before `step`.
      let [low, high] = [0, past.length];
      while (low < high) {
        const middle = (low + high) >> 1;
        if (past[middle].step < step) low = middle + 1;
        else high = middle;
      }
      const then = past[low];
      return then === undefined ? null : { turn: then.wheels[car], metres: then.metres[car] };
    },
    at(time, selected, rigid) {
      if (frame === null || selected >= frame.cars.x.length) return null;
      const { step, poses, wheels, metres, car, rays } = placeAt(time);
      const psi = poses.psi[selected];
      if (rigid || camera === null || camera.car !== selected) {
        camera = { car: selected, heading: psi, time };
      } else {
        // In driven seconds, so a bend looks the same at every speed; in real ones while paused.
        const seconds = (Math.max(0, time - camera.time) / 1000) * (frame.playing ? frame.speed : 1);
        camera = { car: selected, heading: swing(camera.heading, psi, seconds), time };
      }
      return { poses, rays: car === selected ? rays : null, wheels, metres, step, heading: camera.heading, moving: share(time) < 1 || camera.heading !== psi };
    },
  };
}
