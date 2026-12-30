import { describe, expect, it } from "vitest";
import type { TrackGeometry } from "../../../api/generated";
import { distanceToCentreline, trackArt } from "../trackArt";
import { toMap } from "./coords";
import {
  arrowMesh,
  BARRIER_HEIGHT,
  BARRIER_THICKNESS,
  barrierMeshes,
  dashMesh,
  edgeLineMesh,
  type Mesh3D,
  roadMesh,
  rubberMeshes,
  sandMesh,
  startLineMeshes,
  vergeMesh,
} from "./trackMesh";

const WIDTH = 12;

/** An oval of about 1 m steps, 12 m wide, driven anticlockwise (or clockwise). */
function oval(anticlockwise = true): TrackGeometry {
  const n = 480;
  const [a, b] = [100, 50];
  const centerline: number[][] = [];
  const left: number[][] = [];
  const right: number[][] = [];
  let length = 0;
  for (let i = 0; i < n; i++) {
    const t = ((anticlockwise ? 1 : -1) * 2 * Math.PI * i) / n;
    const d = anticlockwise ? 1 : -1;
    const [x, y] = [a * Math.cos(t), b * Math.sin(t)];
    const [tx, ty] = [-a * Math.sin(t) * d, b * Math.cos(t) * d];
    const k = WIDTH / 2 / Math.hypot(tx, ty);
    centerline.push([x, y]);
    left.push([x - ty * k, y + tx * k]);
    right.push([x + ty * k, y - tx * k]);
    if (i > 0) length += Math.hypot(x - centerline[i - 1][0], y - centerline[i - 1][1]);
  }
  return { name: "oval", split: "train", width: WIDTH, length, start_s0: 0, centerline, left, right };
}

type P = [number, number, number];
const corner = (mesh: Mesh3D, i: number) => mesh.positions.slice(3 * i, 3 * i + 3) as P;
const corners = (mesh: Mesh3D) => Array.from({ length: mesh.positions.length / 3 }, (_, i) => corner(mesh, i));
const triangles = (mesh: Mesh3D) =>
  Array.from({ length: mesh.indices.length / 3 }, (_, t) => mesh.indices.slice(3 * t, 3 * t + 3).map((i) => corner(mesh, i)));
/** Twice a triangle's area seen from above, positive when its upper side looks up. */
const upward = ([a, b, c]: P[]) => (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]);
/** The area between two closed loops, by the shoelace formula. */
const area = (loop: number[][]) =>
  Math.abs(loop.reduce((sum, [x, y], i) => sum + x * loop[(i + 1) % loop.length][1] - loop[(i + 1) % loop.length][0] * y, 0)) / 2;

describe.each([true, false])("the road (anticlockwise: %s)", (anticlockwise) => {
  const track = oval(anticlockwise);
  const mesh = roadMesh(track);

  it("has every edge point the server sent, exactly, on the ground", () => {
    expect(mesh.positions).toHaveLength(2 * 3 * track.left.length);
    track.left.forEach((p, i) => {
      const [l, r] = [corner(mesh, 2 * i), corner(mesh, 2 * i + 1)];
      expect(toMap(l[0], l[2])).toEqual(p);
      expect(toMap(r[0], r[2])).toEqual(track.right[i]);
      expect(Math.abs(l[1]) + Math.abs(r[1])).toBe(0);
    });
  });

  it("covers exactly the area between the edges, once, closed, every triangle facing up", () => {
    const parts = triangles(mesh).map(upward);
    expect(parts).toHaveLength(2 * track.left.length);
    expect(Math.min(...parts)).toBeGreaterThan(0);
    const total = parts.reduce((a, b) => a + b, 0) / 2;
    expect(total).toBeCloseTo(Math.abs(area(track.left) - area(track.right)), 6);
  });

  it("has barriers with their inner foot on the edges and nothing over the road", () => {
    const meshes = barrierMeshes(track);
    const all = meshes.flatMap(corners);
    const feet = new Set(all.filter((p) => p[1] === 0).map((p) => toMap(p[0], p[2]).join(":")));
    for (const p of [...track.left, ...track.right]) expect(feet.has(toMap(p[0], -p[1]).join(":"))).toBe(true);
    for (const [X, h, Z] of all) {
      const d = distanceToCentreline(track, toMap(X, Z));
      expect(d).toBeGreaterThan(WIDTH / 2 - 0.02); // the centre line is a polygon, so 6 m within 2 cm
      expect(d).toBeLessThan(WIDTH / 2 + BARRIER_THICKNESS + 0.02);
      expect([0, BARRIER_HEIGHT]).toContain(h);
    }
    // Both edges, every step, three faces of two triangles.
    const faces = meshes.map(({ indices }) => indices.length / 3);
    expect(faces.reduce((a, b) => a + b)).toBe(2 * 3 * 2 * track.left.length);
    expect(faces[0] / (faces[0] + faces[1])).toBeCloseTo(0.5, 1);
  });

  it("paints the barrier in the kerbs' colours exactly where the top-down view has kerbs", () => {
    const { kerbs } = trackArt(track);
    expect(kerbs.length).toBeGreaterThan(20);
    for (const tone of [0, 1]) {
      // Six triangles a piece; the first corner of each piece is the edge point its kerb block starts from.
      const mesh = barrierMeshes(track)[2 + tone];
      const starts = Array.from({ length: mesh.positions.length / 36 }, (_, q) => corner(mesh, 12 * q)).map((p) => toMap(p[0], p[2]));
      expect(starts).toEqual(kerbs.filter((kerb) => kerb.tone === tone).map((kerb) => kerb.points[0]));
    }
  });

  it("keeps grass and sand off the road, and lines, rubber and arrows on it", () => {
    const distances = (mesh: Mesh3D) => corners(mesh).map(([X, , Z]) => distanceToCentreline(track, toMap(X, Z)));
    expect(sandMesh(track).positions.length).toBeGreaterThan(0);
    for (const mesh of [vergeMesh(track), sandMesh(track)]) expect(Math.min(...distances(mesh))).toBeGreaterThan(WIDTH / 2 - 0.02);
    expect(Math.max(...distances(vergeMesh(track)))).toBeLessThan(WIDTH / 2 + 5.52);
    const line = distances(edgeLineMesh(track));
    expect(Math.min(...line)).toBeGreaterThan(WIDTH / 2 - 0.2);
    expect(Math.max(...line)).toBeLessThan(WIDTH / 2 + 0.01);
    expect(rubberMeshes(track).map((mesh) => Math.max(...distances(mesh)))).toEqual([2.8, 1.8, 0.95].map((half) => expect.closeTo(half, 1)));
    expect(trackArt(track).arrows.length).toBeGreaterThan(0);
    expect(Math.max(...distances(arrowMesh(track)))).toBeLessThan(1.5);
  });

  it("paints dashes along the centre and a start line across the road, facing up", () => {
    for (const [X, , Z] of corners(dashMesh(track))) expect(distanceToCentreline(track, toMap(X, Z))).toBeLessThan(0.09);
    for (const t of triangles(dashMesh(track))) expect(upward(t)).toBeGreaterThan(0);
    // Two rows of 12 checks of 1 m, half of them light: 12 m² each.
    for (const mesh of startLineMeshes(track)) {
      expect(triangles(mesh)).toHaveLength(24);
      expect(triangles(mesh).reduce((sum, t) => sum + Math.abs(upward(t)) / 2, 0)).toBeCloseTo(WIDTH, 6);
    }
  });
});
