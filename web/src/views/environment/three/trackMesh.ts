// The road, its barriers and its painted lines as triangles (task 13.2, ADR-156), worked out from the
// same geometry the top-down view draws (`GET tracks/{name}`). Pure functions: they return plain
// lists of numbers and know no Three.js.
//
// The server sends the left and right road edges point by point: left[i] and right[i] face each
// other across the road, about 1 m after left[i − 1] and right[i − 1], and the last pair joins the
// first. The surface shown is exactly the one between those edges, where the rays stop and a drive
// ends; the barriers stand outside it, their inner face on the edge.

import type { TrackGeometry } from "../../../api/generated";
import { trackArt } from "../trackArt";
import { toWorld3D } from "./coords";

/** Triangles: `positions` holds X, Y, Z of every corner; every three `indices` name one triangle. */
export interface Mesh3D {
  positions: number[];
  indices: number[];
}

export const BARRIER_HEIGHT = 0.5; // metres: low enough to see over
export const BARRIER_THICKNESS = 0.3; // metres, outwards from the road edge
export const BARRIER_BLOCK = 4; // metres of road per light or dark block, so speed can be seen
const DASH = { on: 3, every: 8, width: 0.16 }; // metres: the dashes of the centre line
const START_COLUMNS = 12; // checks across the road, as in the top-down view
const EDGE_LINE = 0.18; // metres: the white line, inside the edge because the barrier stands outside it
const VERGE = 5.5; // metres of mown grass outside each edge, as in the top-down view
const RUBBER = [2.8, 1.8, 0.95]; // metres: half widths of the dark strokes down the middle, as in the top-down view

/** Add the quad a → b → c → d (corners in order around it) to a mesh, as two triangles. */
function addQuad(mesh: Mesh3D, a: number[], b: number[], c: number[], d: number[]): void {
  const first = mesh.positions.length / 3;
  for (const [x, y, h] of [a, b, c, d]) mesh.positions.push(...toWorld3D(x, y, h ?? 0));
  mesh.indices.push(first, first + 1, first + 2, first, first + 2, first + 3);
}

const empty = (): Mesh3D => ({ positions: [], indices: [] });

/** Every point of one road edge moved `metres` straight away from the road (negative: onto it). */
function beside(track: Pick<TrackGeometry, "left" | "right">, side: "left" | "right", metres: number): number[][] {
  const across = side === "left" ? track.right : track.left;
  return track[side].map(([x, y], i) => {
    const dx = x - across[i][0];
    const dy = y - across[i][1];
    const k = metres / (Math.hypot(dx, dy) || 1);
    return [x + dx * k, y + dy * k];
  });
}

/**
 * The road surface: corner 2i is left[i] and corner 2i + 1 is right[i]; between pair i and the next
 * pair j lie the triangles (left i, right i, left j) and (right i, right j, left j). Seen from
 * above, both run counter-clockwise, which is how Three.js knows their upper side. A road of n pairs
 * has 2n corners and 2n triangles.
 */
export function roadMesh(track: Pick<TrackGeometry, "left" | "right">): Mesh3D {
  const { left, right } = track;
  const n = left.length;
  const mesh = empty();
  for (let i = 0; i < n; i++) {
    mesh.positions.push(...toWorld3D(left[i][0], left[i][1]), ...toWorld3D(right[i][0], right[i][1]));
    const j = (i + 1) % n;
    mesh.indices.push(2 * i, 2 * i + 1, 2 * j, 2 * i + 1, 2 * j + 1, 2 * j);
  }
  return mesh;
}

/**
 * The barriers along both edges, as four meshes: the light and the dark blocks, which take turns every
 * 4 m, and in bends the kerbs' two colours instead, in exactly the places and blocks of the top-down view's
 * kerbs (task 13.7), which lie outside the edge like the barrier. With E the edge point and R the one
 * across the road, u = (E − R) / |E − R| points away from the road. The barrier's inner face stands on E,
 * 0.5 m high; its top runs to E + 0.3·u.
 */
export function barrierMeshes(track: TrackGeometry): [light: Mesh3D, dark: Mesh3D, kerbA: Mesh3D, kerbB: Mesh3D] {
  const { s, kerbs } = trackArt(track);
  const kerbTone = new Map(kerbs.map(({ points, tone }) => [points[0] as number[], tone])); // by its edge point
  const n = s.length;
  const meshes: [Mesh3D, Mesh3D, Mesh3D, Mesh3D] = [empty(), empty(), empty(), empty()];
  for (const side of ["left", "right"] as const) {
    const edge = track[side];
    const outer = beside(track, side, BARRIER_THICKNESS);
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const tone = kerbTone.get(edge[i]);
      const mesh = meshes[tone === undefined ? Math.floor(s[i] / BARRIER_BLOCK) % 2 : 2 + tone];
      const up = ([x, y]: number[]) => [x, y, BARRIER_HEIGHT];
      addQuad(mesh, edge[i], edge[j], up(edge[j]), up(edge[i])); // the inner face, on the road edge
      addQuad(mesh, up(edge[i]), up(edge[j]), up(outer[j]), up(outer[i])); // the top
      addQuad(mesh, outer[i], outer[j], up(outer[j]), up(outer[i])); // the outer face
    }
  }
  return meshes;
}

/** A closed flat strip along one edge, from `from` to `to` metres outside it (negative: inside, on the road). */
function strip(track: TrackGeometry, side: "left" | "right", from: number, to: number, mesh = empty()): Mesh3D {
  const [a, b] = [beside(track, side, from), beside(track, side, to)];
  for (let i = 0; i < a.length; i++) {
    const j = (i + 1) % a.length;
    addQuad(mesh, a[i], a[j], b[j], b[i]);
  }
  return mesh;
}

/** The mown grass outside both edges, 5.5 m wide. */
export const vergeMesh = (track: TrackGeometry): Mesh3D => strip(track, "right", 0, VERGE, strip(track, "left", 0, VERGE));

/** The white lines, just inside both edges. */
export const edgeLineMesh = (track: TrackGeometry): Mesh3D =>
  strip(track, "right", -EDGE_LINE, 0, strip(track, "left", -EDGE_LINE, 0));

/** The rubbered-in line down the middle: three strokes on top of each other, wide to narrow. */
export const rubberMeshes = (track: TrackGeometry): Mesh3D[] =>
  RUBBER.map((half) => strip(track, "left", half - track.width / 2, -half - track.width / 2));

/** The sand outside tight bends. Its outline (`trackArt.ts`) goes along the road and comes back further out. */
export function sandMesh(track: TrackGeometry): Mesh3D {
  const mesh = empty();
  for (const outline of trackArt(track).sand) {
    const last = outline.length - 1;
    for (let k = 0; k + 1 < outline.length / 2; k++) addQuad(mesh, outline[k], outline[k + 1], outline[last - k - 1], outline[last - k]);
  }
  return mesh;
}

/** The direction arrows: two chevrons each, of two strokes 0.24 m wide, as in the top-down view. */
export function arrowMesh(track: TrackGeometry): Mesh3D {
  const mesh = empty();
  for (const { x, y, heading } of trackArt(track).arrows) {
    const [c, s] = [Math.cos(heading), Math.sin(heading)];
    const at = (forward: number, left: number) => [x + c * forward - s * left, y + s * forward + c * left];
    for (const ahead of [0, 1.3]) {
      for (const side of [1, -1]) {
        const [back, tip] = [ahead - 0.9, ahead + 0.1];
        addQuad(mesh, at(back - 0.16, 1.1 * side), at(back + 0.16, 1.1 * side), at(tip + 0.16, 0), at(tip - 0.16, 0));
      }
    }
  }
  return mesh;
}

/** The dashes of the centre line (3 m of every 8 m), 0.16 m wide, flat on the road. */
export function dashMesh(track: TrackGeometry): Mesh3D {
  const { s } = trackArt(track);
  const { left, right, centerline } = track;
  const mesh = empty();
  const shifted = (i: number, side: 1 | -1) => {
    const dx = left[i][0] - right[i][0];
    const dy = left[i][1] - right[i][1];
    const k = (side * DASH.width) / 2 / (Math.hypot(dx, dy) || 1);
    return [centerline[i][0] + dx * k, centerline[i][1] + dy * k];
  };
  for (let i = 0; i < s.length; i++) {
    if (s[i] % DASH.every >= DASH.on) continue;
    const j = (i + 1) % s.length;
    addQuad(mesh, shifted(i, 1), shifted(i, -1), shifted(j, -1), shifted(j, 1));
  }
  return mesh;
}

/** The start line as in the top-down view: two rows of 12 checks across the road, the light and the dark ones. */
export function startLineMeshes(track: TrackGeometry): [light: Mesh3D, dark: Mesh3D] {
  const { left, right, tangent } = trackArt(track).start;
  const meshes: [Mesh3D, Mesh3D] = [empty(), empty()];
  const across = [(left[0] - right[0]) / START_COLUMNS, (left[1] - right[1]) / START_COLUMNS];
  const cell = Math.hypot(across[0], across[1]);
  const at = (column: number, row: number) => [0, 1].map((k) => right[k] + across[k] * column + tangent[k] * cell * row);
  for (let row = 0; row < 2; row++) {
    for (let column = 0; column < START_COLUMNS; column++) {
      addQuad(meshes[(row + column) % 2], at(column, row - 1), at(column, row), at(column + 1, row), at(column + 1, row - 1));
    }
  }
  return meshes;
}
