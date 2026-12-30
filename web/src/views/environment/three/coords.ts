// From the simulation's flat map to the 3D world, and where the Chase camera (task 13.2, ADR-156) and
// the Driver camera (task 13.4) stand. Pure functions with plain numbers and no Three.js, so they can be unit-tested.
//
// The map: metres, x to the right, y up the page, heading ψ in radians, 0 along +x and
// counter-clockwise positive. The 3D world: metres, X to the right, Y UP from the ground, Z towards
// the viewer. The map becomes the ground, so a map point (x, y) at height h is (x, h, −y).

import type { Subject } from "../sceneData";

/** A point of the 3D world, metres: [X, Y, Z]. */
export type Vec3 = [number, number, number];

/** The 3D place of map point (x, y) at `height` metres above the ground: (x, h, −y). */
export function toWorld3D(x: number, y: number, height = 0): Vec3 {
  return [x, height, -y];
}

/** The map point under a 3D point: (X, −Z), the inverse of `toWorld3D`. */
export function toMap(X: number, Z: number): [number, number] {
  return [X, -Z];
}

/** Where a camera stands and the point it looks at, both in the 3D world. */
export interface CameraPose {
  eye: Vec3;
  target: Vec3;
}

/** The Chase camera: metres behind the car, metres up, and the point it looks at ahead of the car. */
export const CHASE = { behind: 7, up: 2.5, ahead: 6, targetHeight: 1 };
/** The angle between the picture's top and bottom edge, degrees (Three.js takes degrees). */
export const FIELD_OF_VIEW = 60;

/**
 * The Chase camera for a car at (x, y) with heading ψ. With the forward direction (cos ψ, sin ψ) the
 * eye is 7 m behind the car and 2.5 m up, and it looks at the point 6 m ahead of the car and 1 m up.
 * Example: x = 10, y = 5, ψ = π/2 → forward (0, 1), eye above map point (10, −2), so (10, 2.5, 2);
 * target above (10, 11), so (10, 1, −11).
 */
export function chaseView({ x, y, psi }: Pick<Subject, "x" | "y" | "psi">): CameraPose {
  const c = Math.cos(psi);
  const s = Math.sin(psi);
  return {
    eye: toWorld3D(x - CHASE.behind * c, y - CHASE.behind * s, CHASE.up),
    target: toWorld3D(x + CHASE.ahead * c, y + CHASE.ahead * s, CHASE.targetHeight),
  };
}

/**
 * The Driver camera, like the one on a real race car: metres behind the car's centre (where the rays start) and
 * above the ground, over the driver's helmet, and how far it looks down, radians (16°).
 */
export const ONBOARD = { behind: 0.8, up: 1.45, down: (16 * Math.PI) / 180 };
/** The rays are drawn this many metres up, so they visibly end on the 0.5 m barrier. */
export const RAY_HEIGHT = 0.3;

/**
 * The Driver camera for a car at (x, y) with heading ψ: 0.8 m behind the car's centre and 1.45 m up, looking along
 * (cos ψ, sin ψ) and 16° down. Example: x = 10, y = 5, ψ = π/2 → eye above map point (10, 4.2), so
 * (10, 1.45, −4.2); the target 10 m ahead is 10 · tan 16° = 2.87 m lower: (10, −1.42, −14.2).
 */
export function driverView({ x, y, psi }: Pick<Subject, "x" | "y" | "psi">): CameraPose {
  const [c, s] = [Math.cos(psi), Math.sin(psi)];
  const [ex, ey] = [x - ONBOARD.behind * c, y - ONBOARD.behind * s];
  return {
    eye: toWorld3D(ex, ey, ONBOARD.up),
    target: toWorld3D(ex + 10 * c, ey + 10 * s, ONBOARD.up - 10 * Math.tan(ONBOARD.down)),
  };
}

/**
 * The part of a straight line that is at least 1 m in front of the camera, as shares [t0, t1] of the
 * way from its start (at depth `from` metres) to its end (depth `to`); null when none of it is.
 * Points beside or behind the camera have no place in its picture. Example: from 0 m to 4 m in front,
 * the first quarter is too near: [0.25, 1].
 */
export function inFront(from: number, to: number): [number, number] | null {
  if (from < 1 && to < 1) return null;
  const t = (1 - from) / (to - from); // where the line passes 1 m
  return [from < 1 ? t : 0, to < 1 ? t : 1];
}

/**
 * A CSS colour split into the colour itself and its opacity: Three.js keeps the opacity in the
 * material and ignores (with a warning) one written into the colour. Example:
 * "rgba(255, 255, 255, 0.3)" → "rgb(255, 255, 255)" and 0.3; "#383c43" → itself and 1. The built app
 * writes the first one as "#ffffff4d", whose last two digits are the opacity: 4d₁₆ / 255 = 77/255 ≈ 0.30.
 */
export function splitAlpha(css: string): { colour: string; alpha: number } {
  const hex = /^#([0-9a-f]{3}|[0-9a-f]{6})([0-9a-f]|[0-9a-f]{2})$/i.exec(css.trim());
  if (hex !== null && hex[1].length === 3 * hex[2].length) {
    return { colour: `#${hex[1]}`, alpha: parseInt(hex[2], 16) / (hex[2].length === 1 ? 15 : 255) };
  }
  const parts = /^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)[\s,/]+([\d.]+)\s*\)$/.exec(css.trim());
  if (parts === null) return { colour: css.trim(), alpha: 1 };
  return { colour: `rgb(${parts[1]}, ${parts[2]}, ${parts[3]})`, alpha: Number(parts[4]) };
}

/**
 * The direction from the ground to the sun (or the moon), in the 3D world: from the upper left of the map, as in
 * the top-down view. A point h metres up at map point (x, y) throws its shadow at (x + 0.6·h, y − 0.4·h).
 * Example: a wing 1 m up at (10, 5) → (10.6, 4.6).
 */
export const SUN: Vec3 = [-0.6, 1, -0.4];

/** The car's largest wheel angle, radians (δ_max of the car model). Only for the picture of the wheels. */
export const LARGEST_WHEEL_ANGLE = 0.5;

/**
 * How far the steering asks the front wheels to turn, radians, counter-clockwise positive like a heading:
 * −steer · 0.5, because steer is positive to the right. Example: steer 0.4 → −0.2 rad, 11° to the right. At speed
 * the car turns less than that (`motion.ts: drivenWheelAngle`), and that is what the picture shows.
 */
export function wheelAngle(steer: number): number {
  return -Math.max(-1, Math.min(1, steer)) * LARGEST_WHEEL_ANGLE;
}

/** The steering wheel turns 3 times as far as the front wheels: 0.5 rad there is 1.5 rad (86°) in the driver's hands. */
export const STEERING_RATIO = 3;

/** How solid a car that stands in the camera's way is still drawn. */
export const IN_THE_WAY = 0.06;

/**
 * How solid a car at map point (x, y) may be drawn (0.06 to 1) so that it does not hide the car `subject` from
 * a camera at `eye` (3D world). With b its distance behind the subject towards the camera and a its distance
 * beside that line, it is in the way for b > 4 and a < 1.8 m, and not at all for b < 2 or a > 2.8 m; in between it
 * fades evenly. Example: camera 7 m behind, a car 5 m behind and in line → 0.06; one 3 m to the side → 1.
 */
export function solidity(eye: Vec3, subject: { x: number; y: number }, x: number, y: number): number {
  const [ex, ey] = toMap(eye[0], eye[2]);
  const [dx, dy] = [ex - subject.x, ey - subject.y];
  const reach = Math.hypot(dx, dy);
  if (reach < 1) return 1; // the Driver camera, which is in the car
  const [cx, cy] = [x - subject.x, y - subject.y];
  const behind = (cx * dx + cy * dy) / reach;
  const beside = Math.abs(cx * dy - cy * dx) / reach;
  if (behind > reach + 3) return 1; // behind the camera
  const share = (v: number) => Math.min(1, Math.max(0, v));
  return 1 - (1 - IN_THE_WAY) * share((behind - 2) / 2) * share(2.8 - beside);
}
