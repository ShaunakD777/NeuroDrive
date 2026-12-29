// What a click in the 3D picture means: a car (task 13.5, ADR-156) or a point of the trail (task 13.6).
// Pure, no Three.js: `chaseRenderer.ts` says what the line through the clicked pixel hits, where it meets
// the ground, and where every car's middle and every trail point is on screen.

import { trailJoined } from "../pathLooks";

/** A car hit by the line from the camera through the clicked pixel, `distance` metres from the camera. */
export interface Hit {
  car: number;
  distance: number;
}

/** A click that hits no car takes the nearest one within this many pixels, as in the top-down view. */
export const PICK_RADIUS = 24;
/** Two hits closer together than this (metres) are at the same place. */
const SAME = 1e-6;

/**
 * The car clicked at pixel (px, py), or null. First the nearest car the line hits: near the camera a car
 * is hundreds of pixels long, so its middle says little. Without a hit, the car whose middle is nearest
 * on screen within 24 pixels: 100 m away a car is 2 m · 693 px / 100 m = 14 pixels wide, too small to hit
 * reliably. `middles` is null for a car that is not in front of the camera. At equal distances the later
 * car wins, as in `nearestCar`: a race's ghost, the last car, often drives exactly on an elite's copy.
 * Example: hits at 12 m (car 3) and 9 m (car 5) → car 5; no hit, middles 30 and 10 pixels away → the second.
 */
export function pickCar(hits: Hit[], middles: ([number, number] | null)[], px: number, py: number): number | null {
  let best: Hit | null = null;
  for (const hit of hits) {
    const nearer = best === null || hit.distance < best.distance - SAME;
    if (nearer || (Math.abs(hit.distance - best!.distance) <= SAME && hit.car > best!.car)) best = hit;
  }
  if (best !== null) return best.car;
  let car: number | null = null;
  let least = PICK_RADIUS;
  middles.forEach((middle, i) => {
    if (middle === null) return;
    const pixels = Math.hypot(middle[0] - px, middle[1] - py);
    if (pixels <= least) {
      least = pixels;
      car = i;
    }
  });
  return car;
}

/** The trail while paused, as a click needs it. */
export interface ClickableTrail {
  steps: number[];
  /** Where each point is on the map, metres. */
  points: number[][];
  /** Where each point is on screen, or null when it is not in front of the camera. */
  screen: ([number, number] | null)[];
  /** Half the width of the tape, metres. */
  halfWidth: number;
}

/** A click beside the tape takes the nearest trail point within this many pixels, as in the top-down view. */
const TRAIL_RADIUS = 12;

/** Distance in metres from p to the straight piece from a to b, and whether b is the nearer end. */
function toPiece([px, py]: number[], [ax, ay]: number[], [bx, by]: number[]): { metres: number; second: boolean } {
  const [dx, dy] = [bx - ax, by - ay];
  const square = dx * dx + dy * dy;
  const u = square === 0 ? 0 : Math.min(1, Math.max(0, ((px - ax) * dx + (py - ay) * dy) / square));
  return { metres: Math.hypot(px - ax - u * dx, py - ay - u * dy), second: u > 0.5 };
}

/**
 * The remembered step that a click at pixel (px, py) means, with its distance in pixels (0 on the tape), or
 * null. `ground` is the map point under the pixel, null above the horizon. Near the camera two points 1 m
 * apart can be 58 pixels apart, so first the tape itself counts: the nearer end of the piece clicked. Far
 * away the tape is thinner than a pixel, so then the nearest point within 12 pixels.
 */
export function pickStep(trail: ClickableTrail, ground: number[] | null, px: number, py: number): { step: number; pixels: number } | null {
  const { steps, points, screen, halfWidth } = trail;
  let found: number | null = null;
  if (ground !== null) {
    let least = halfWidth;
    for (let k = 0; k + 1 < points.length; k++) {
      if (!trailJoined(steps, k) || (screen[k] === null && screen[k + 1] === null)) continue;
      const { metres, second } = toPiece(ground, points[k], points[k + 1]);
      if (metres > least) continue;
      least = metres;
      found = second ? k + 1 : k;
    }
  }
  if (found !== null) return { step: steps[found], pixels: 0 };
  let least = TRAIL_RADIUS;
  screen.forEach((at, k) => {
    const pixels = at === null ? Infinity : Math.hypot(at[0] - px, at[1] - py);
    if (pixels > least) return;
    least = pixels;
    found = k;
  });
  return found === null ? null : { step: steps[found], pixels: least };
}

/** What a click means: a car, or an earlier step of the selected car. */
export type Clicked = { car: number } | { step: number };

/**
 * What a click at pixel (px, py) means, or null. A car the line hits is that car: it stands in front of the
 * road. Otherwise as from above: another car near the click, then the trail, and the selected car only
 * when its middle is nearer than the trail's point.
 */
export function pickAny(
  hits: Hit[],
  middles: ([number, number] | null)[],
  selected: number,
  trail: ClickableTrail | null,
  ground: number[] | null,
  px: number,
  py: number,
): Clicked | null {
  const car = pickCar(hits, middles, px, py);
  if (car !== null && (hits.length > 0 || car !== selected)) return { car };
  const point = trail === null ? null : pickStep(trail, ground, px, py);
  if (point === null) return car === null ? null : { car };
  const middle = car === null ? null : middles[car];
  if (middle !== null && Math.hypot(middle[0] - px, middle[1] - py) < point.pixels) return { car: car! };
  return { step: point.step };
}
