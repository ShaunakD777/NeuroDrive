// Which car a click in the 3D picture means (task 13.5, ADR-156). Pure, no Three.js: `carLayer.ts`
// says what the line through the clicked pixel hits and where every car's middle is on screen.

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
