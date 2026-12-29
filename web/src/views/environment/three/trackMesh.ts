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
const START_LINE = 1; // metres along the road

/** Add the quad a → b → c → d (corners in order around it) to a mesh, as two triangles. */
function addQuad(mesh: Mesh3D, a: number[], b: number[], c: number[], d: number[]): void {
  const first = mesh.positions.length / 3;
  for (const [x, y, h] of [a, b, c, d]) mesh.positions.push(...toWorld3D(x, y, h ?? 0));
  mesh.indices.push(first, first + 1, first + 2, first, first + 2, first + 3);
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
  const mesh: Mesh3D = { positions: [], indices: [] };
  for (let i = 0; i < n; i++) {
    mesh.positions.push(...toWorld3D(left[i][0], left[i][1]), ...toWorld3D(right[i][0], right[i][1]));
    const j = (i + 1) % n;
    mesh.indices.push(2 * i, 2 * i + 1, 2 * j, 2 * i + 1, 2 * j + 1, 2 * j);
  }
  return mesh;
}

/**
 * The barriers along both edges, as two meshes: the light and the dark blocks, which take turns
 * every 4 m. With E the edge point and R the one across the road, u = (E − R) / |E − R| points away
 * from the road. The barrier's inner face stands on E, 0.5 m high; its top runs to E + 0.3·u.
 */
export function barrierMeshes(track: TrackGeometry): [Mesh3D, Mesh3D] {
  const { s } = trackArt(track);
  const n = s.length;
  const meshes: [Mesh3D, Mesh3D] = [
    { positions: [], indices: [] },
    { positions: [], indices: [] },
  ];
  for (const [edge, across] of [
    [track.left, track.right],
    [track.right, track.left],
  ]) {
    const outer = edge.map(([x, y], i) => {
      const dx = x - across[i][0];
      const dy = y - across[i][1];
      const k = BARRIER_THICKNESS / (Math.hypot(dx, dy) || 1);
      return [x + dx * k, y + dy * k];
    });
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const mesh = meshes[Math.floor(s[i] / BARRIER_BLOCK) % 2];
      const up = ([x, y]: number[]) => [x, y, BARRIER_HEIGHT];
      addQuad(mesh, edge[i], edge[j], up(edge[j]), up(edge[i])); // the inner face, on the road edge
      addQuad(mesh, up(edge[i]), up(edge[j]), up(outer[j]), up(outer[i])); // the top
      addQuad(mesh, outer[i], outer[j], up(outer[j]), up(outer[i])); // the outer face
    }
  }
  return meshes;
}

/** The dashes of the centre line (3 m of every 8 m), 0.16 m wide, flat on the road. */
export function dashMesh(track: TrackGeometry): Mesh3D {
  const { s } = trackArt(track);
  const { left, right, centerline } = track;
  const mesh: Mesh3D = { positions: [], indices: [] };
  const beside = (i: number, side: 1 | -1) => {
    const dx = left[i][0] - right[i][0];
    const dy = left[i][1] - right[i][1];
    const k = (side * DASH.width) / 2 / (Math.hypot(dx, dy) || 1);
    return [centerline[i][0] + dx * k, centerline[i][1] + dy * k];
  };
  for (let i = 0; i < s.length; i++) {
    if (s[i] % DASH.every >= DASH.on) continue;
    const j = (i + 1) % s.length;
    addQuad(mesh, beside(i, 1), beside(i, -1), beside(j, -1), beside(j, 1));
  }
  return mesh;
}

/** The start line: a band across the whole road, 1 m long, centred on the start. */
export function startLineMesh(track: TrackGeometry): Mesh3D {
  const { left, right, tangent } = trackArt(track).start;
  const mesh: Mesh3D = { positions: [], indices: [] };
  const along = ([x, y]: number[], d: number) => [x + tangent[0] * d, y + tangent[1] * d];
  const half = START_LINE / 2;
  addQuad(mesh, along(left, -half), along(right, -half), along(right, half), along(left, half));
  return mesh;
}
