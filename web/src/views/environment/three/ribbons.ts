// Paths as flat strips lying on the road (task 13.6, ADR-156). A line has no width, so a path in the 3D
// world is a ribbon: every step from one point to the next becomes a quad as wide as the line should be
// in metres, and near pieces look wider than far ones, as paint on the road does. Pure, no Three.js.

import { toWorld3D } from "./coords";

/**
 * Metres on the road per pixel of the top-down view's line widths. At its usual zoom a pixel is 1/6 m, but seen
 * from 7 m behind the car lines that wide hide too much of the road, so they are drawn at 1/10 m (task 13.7).
 */
export const METRES_PER_PIXEL = 1 / 10;
/** The same for the lengths of dashes, which keep their size on the road: 1/6 m. */
export const DASH_METRES_PER_PIXEL = 1 / 6;
/** A step shorter than this (metres) has no direction of its own: positions come rounded to 1 mm. */
const STANDING = 0.02;
/** Two pieces that turn by more than about 120° are not mitred: the corner would reach far out. */
const SHARPEST = 0.5;

/** Quads: `positions` has 4 corners (X, Y, Z each) per piece, `pieces` says which step each quad is. */
export interface Strips {
  positions: number[];
  pieces: number[];
}

/** The unit normal to the left of every step; a standing step takes the one before it (or the first after). */
function leftNormals(points: number[][]): ([number, number] | null)[] {
  const normals: ([number, number] | null)[] = [];
  for (let k = 0; k + 1 < points.length; k++) {
    const dx = points[k + 1][0] - points[k][0];
    const dy = points[k + 1][1] - points[k][1];
    const length = Math.hypot(dx, dy);
    normals.push(length < STANDING ? (normals[k - 1] ?? null) : [-dy / length, dx / length]);
  }
  const first = normals.find((n) => n !== null) ?? null;
  return normals.map((n) => n ?? first);
}

/**
 * The path through map points `points` as quads: the step from point k to k + 1 is `widthOf(k)` metres
 * wide, or left out for null. Corners in order: left and right of point k, right and left of k + 1.
 * Where two steps meet both use the same sideways direction, halfway between their normals and longer by
 * 1 / cos(half the turn), so a bend has neither gaps nor overlaps. Example: (10, 5) → (11, 5), 0.58 m
 * wide: (10, 5.29), (10, 4.71), (11, 4.71), (11, 5.29).
 */
export function strips(points: number[][], widthOf: (k: number) => number | null): Strips {
  const normals = leftNormals(points);
  const widths = normals.map((n, k) => (n === null ? null : widthOf(k)));
  /** The sideways direction at the joint of steps k − 1 and k, or null when they do not meet smoothly. */
  const joint = (k: number): [number, number] | null => {
    const [a, b] = [normals[k - 1] ?? null, normals[k] ?? null];
    if (a === null || b === null || widths[k - 1] === null || widths[k] === null) return null;
    const mx = (a[0] + b[0]) / 2;
    const my = (a[1] + b[1]) / 2;
    const square = mx * mx + my * my; // cos² of half the turn
    return square < SHARPEST * SHARPEST ? null : [mx / square, my / square];
  };
  const result: Strips = { positions: [], pieces: [] };
  let start = joint(0);
  normals.forEach((normal, k) => {
    const end = joint(k + 1);
    const width = widths[k];
    if (normal !== null && width !== null) {
      const half = width / 2;
      const corner = ([x, y]: number[], [nx, ny]: [number, number], side: 1 | -1) =>
        toWorld3D(x + side * half * nx, y + side * half * ny);
      const [p, q] = [points[k], points[k + 1]];
      const [n0, n1] = [start ?? normal, end ?? normal];
      result.positions.push(...corner(p, n0, 1), ...corner(p, n0, -1), ...corner(q, n1, -1), ...corner(q, n1, 1));
      result.pieces.push(k);
    }
    start = end;
  });
  return result;
}

/**
 * The path cut into dashes `on` metres long with gaps of `off` metres, measured along it. Example: a
 * straight 5 m with 1 m on and 1 m off → 0 to 1, 2 to 3 and 4 to 5 m.
 */
export function dashes(points: number[][], on: number, off: number): number[][][] {
  const cut: number[][][] = [];
  let drawing = true;
  let left = on; // metres until the pen is lifted or put down
  let dash: number[][] = points.slice(0, 1);
  for (let k = 0; k + 1 < points.length; k++) {
    const [ax, ay] = points[k];
    const [bx, by] = points[k + 1];
    const length = Math.hypot(bx - ax, by - ay);
    let done = 0;
    while (length - done >= left) {
      done += left;
      const at = [ax + ((bx - ax) * done) / length, ay + ((by - ay) * done) / length];
      if (drawing) cut.push([...dash, at]);
      dash = [at];
      drawing = !drawing;
      left = drawing ? on : off;
    }
    left -= length - done;
    if (drawing) dash.push([bx, by]);
  }
  if (drawing && dash.length > 1) cut.push(dash);
  return cut;
}
