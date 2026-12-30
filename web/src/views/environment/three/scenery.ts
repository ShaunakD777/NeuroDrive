// Where the trees and the distance boards stand beside a track (task 13.7, ADR-156). Decoration only: no
// car or ray can touch any of it, because it all stands outside the barriers. Pure functions without
// Three.js; the trees come from a generator with a fixed seed, so a track always looks the same.

import type { TrackGeometry } from "../../../api/generated";
import { trackArt } from "../trackArt";

export interface Tree {
  x: number;
  y: number;
  /** Its size: 1 is 6 m high. */
  scale: number;
  /** 0 to 1: how light its green is. */
  shade: number;
}

/** Trees keep this many metres from the edge of every piece of road. */
export const TREE_CLEAR = 10;
const TREE_EVERY = 7; // metres of road per try, on each side
const TREE_REACH = 45; // metres: how much further out than the least a tree may stand

/** Numbers from 0 to 1 that look random and are the same every time: state ← (1664525·state + 1013904223) mod 2³². */
export function sequence(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state * 1664525 + 1013904223) % 4294967296;
    return state / 4294967296;
  };
}

/**
 * Trees along both sides. Every 7 m of road one is tried on each side, at a random distance outside the
 * edge (nearer is likelier), and left out when any piece of road is less than 10 m (`TREE_CLEAR`) from it:
 * a circuit comes back past itself, so being far from one piece is not enough.
 */
export function trees(track: TrackGeometry): Tree[] {
  const { centerline, left, right, width, length } = track;
  const n = centerline.length;
  const random = sequence(4127);
  const spacing = length / n;
  const skip = Math.max(1, Math.floor(3 / spacing)); // look at the road every 3 m or so …
  const least = width / 2 + TREE_CLEAR + (skip * spacing) / 2; // … and allow for the piece in between
  const found: Tree[] = [];
  for (let metres = 0; metres < length; metres += TREE_EVERY) {
    const i = Math.floor((metres / length) * n);
    for (const edge of [left, right]) {
      const [out, along, scale, shade] = [random(), random(), random(), random()];
      const [cx, cy] = centerline[i];
      const [dx, dy] = [edge[i][0] - cx, edge[i][1] - cy];
      const reach = Math.hypot(dx, dy) || 1;
      const d = least + 1 + TREE_REACH * out * out;
      const beside = (along - 0.5) * TREE_EVERY;
      const x = cx + (dx * d - dy * beside) / reach;
      const y = cy + (dy * d + dx * beside) / reach;
      let clear = true;
      for (let k = 0; k < n && clear; k += skip) clear = Math.hypot(centerline[k][0] - x, centerline[k][1] - y) >= least;
      if (clear) found.push({ x, y, scale: 0.7 + 0.7 * scale, shade });
    }
  }
  return found;
}

export interface StandingBoard {
  x: number;
  y: number;
  metres: number;
  /** The way the road runs there, radians: the board faces the cars that come along it. */
  heading: number;
}

/** The distance boards of the top-down view, with the direction each has to face. */
export function boards(track: TrackGeometry): StandingBoard[] {
  const { boards: all, start, heading } = trackArt(track);
  const n = heading.length;
  return all.map((board) => ({ ...board, heading: heading[(start.index + Math.round((board.metres / track.length) * n)) % n] }));
}
