// From the simulation's flat map to the 3D world, and where the Chase camera stands (task 13.2,
// ADR-156). Pure functions with plain numbers and no Three.js, so they can be unit-tested.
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
