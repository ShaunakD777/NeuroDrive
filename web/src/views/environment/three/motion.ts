// Smooth motion for the 3D cameras (task 13.3, ADR-156). The server sends at most 30 pictures of the
// cars a second and a screen shows 60 or more, so the cars are drawn on the way from one picture to the
// next, and the camera swings behind the selected car instead of being fixed to it. This changes only
// what is drawn: nothing here is shown as a number or sent anywhere, and while the simulation is
// paused every car stands exactly where the server says.
//
// Pure: numbers in, numbers out, with the time (milliseconds) given by the caller. No Three.js.

import type { FrameMessage } from "../../../api/generated";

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

/** What is drawn at one instant. */
export interface Shown {
  poses: Poses;
  /** How long the selected car's rays are drawn, metres (task 13.4); null without a selected car. */
  rays: number[] | null;
  /** The step whose place the cars are drawn at; between two steps while blending (task 13.6). */
  step: number;
  /** The heading the camera stands behind, radians. */
  heading: number;
  /** Whether the picture still changes by itself, so the next screen refresh must draw again. */
  moving: boolean;
}

export interface Motion {
  /** Note a frame the moment it arrives; `dt` is the seconds of one step. The same frame again does nothing. */
  receive(frame: FrameMessage, dt: number, time: number): void;
  /**
   * The cars and the camera's heading at `time`, for a camera behind car `selected`; null before the first
   * frame or without that car. With `rigid` the camera has the car's own heading (the Driver camera, reduced motion).
   */
  at(time: number, selected: number, rigid: boolean): Shown | null;
}

/** Follows one drive. Start a new one for a new scenario, so nothing is blended across the two. */
export function createMotion(): Motion {
  let frame: FrameMessage | null = null;
  // The blend in progress: from where the cars were drawn when `frame` arrived, to where it puts them.
  let from: Poses | null = null;
  let fromRays: number[] | null = null; // null also when the frame before showed another car's rays
  let fromStep = 0; // the step that was drawn when `frame` arrived
  let arrived = 0;
  let duration = 0; // milliseconds; 0 = show the frame itself at once
  let camera: { car: number; heading: number; time: number } | null = null;

  const share = (time: number) => (duration === 0 ? 1 : Math.min(1, Math.max(0, (time - arrived) / duration)));
  const posesAt = (time: number, to: FrameMessage) =>
    from === null ? to.cars : blendPoses(from, to.cars, share(time));
  const raysAt = (time: number, to: FrameMessage) => {
    const rays = to.selected?.rays ?? null;
    return rays === null || fromRays === null ? rays : blendNumbers(fromRays, rays, share(time));
  };

  const stepAt = (time: number, to: FrameMessage) =>
    from === null ? to.step : fromStep + share(time) * (to.step - fromStep);

  return {
    receive(next, dt, time) {
      if (next === frame) return;
      const previous = frame;
      const steps = previous === null ? 0 : next.step - previous.step;
      if (steps < 0) camera = null; // a reset: straight behind the car again
      const blends =
        previous !== null && next.playing && steps > 0 && next.cars.x.length === previous.cars.x.length;
      // Starting from what is drawn now, not from the previous frame, keeps an early frame from making
      // the cars jump. The blend takes as long as the new steps took to drive: 1 step at speed 1 is 33 ms.
      const sameCar = blends && next.selected?.index === previous.selected?.index;
      fromRays = sameCar ? raysAt(time, previous) : null;
      const drawn = blends ? { step: stepAt(time, previous), poses: posesAt(time, previous) } : null;
      fromStep = drawn?.step ?? next.step;
      from = drawn?.poses ?? null;
      duration = blends ? (1000 * steps * dt) / next.speed : 0;
      arrived = time;
      frame = next;
    },
    at(time, selected, rigid) {
      if (frame === null || selected >= frame.cars.x.length) return null;
      const poses = posesAt(time, frame);
      const psi = poses.psi[selected];
      if (rigid || camera === null || camera.car !== selected) {
        camera = { car: selected, heading: psi, time };
      } else {
        // In driven seconds, so a bend looks the same at every speed; in real ones while paused.
        const seconds = (Math.max(0, time - camera.time) / 1000) * (frame.playing ? frame.speed : 1);
        camera = { car: selected, heading: swing(camera.heading, psi, seconds), time };
      }
      const rays = frame.selected?.index === selected ? raysAt(time, frame) : null;
      return { poses, rays, step: stepAt(time, frame), heading: camera.heading, moving: share(time) < 1 || camera.heading !== psi };
    },
  };
}
