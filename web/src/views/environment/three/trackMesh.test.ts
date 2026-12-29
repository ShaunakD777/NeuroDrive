import { describe, expect, it } from "vitest";
import type { TrackGeometry } from "../../../api/generated";
import { distanceToCentreline } from "../trackArt";
import { toMap } from "./coords";
import {
  BARRIER_HEIGHT,
  BARRIER_THICKNESS,
  barrierMeshes,
  dashMesh,
  type Mesh3D,
  roadMesh,
  startLineMesh,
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
    const [light, dark] = barrierMeshes(track);
    const all = [...corners(light), ...corners(dark)];
    const feet = new Set(all.filter((p) => p[1] === 0).map((p) => toMap(p[0], p[2]).join(":")));
    for (const p of [...track.left, ...track.right]) expect(feet.has(toMap(p[0], -p[1]).join(":"))).toBe(true);
    for (const [X, h, Z] of all) {
      const d = distanceToCentreline(track, toMap(X, Z));
      expect(d).toBeGreaterThan(WIDTH / 2 - 0.02); // the centre line is a polygon, so 6 m within 2 cm
      expect(d).toBeLessThan(WIDTH / 2 + BARRIER_THICKNESS + 0.02);
      expect([0, BARRIER_HEIGHT]).toContain(h);
    }
    // Both edges, every step, three faces of two triangles.
    expect((light.indices.length + dark.indices.length) / 3).toBe(2 * 3 * 2 * track.left.length);
    expect(light.indices.length / (light.indices.length + dark.indices.length)).toBeCloseTo(0.5, 1);
  });

  it("paints dashes along the centre and a start line across the road, facing up", () => {
    for (const [X, , Z] of corners(dashMesh(track))) expect(distanceToCentreline(track, toMap(X, Z))).toBeLessThan(0.09);
    const start = corners(startLineMesh(track)).map((p) => toMap(p[0], p[2]));
    expect(Math.hypot(start[0][0] - start[1][0], start[0][1] - start[1][1])).toBeCloseTo(WIDTH, 6);
    for (const mesh of [dashMesh(track), startLineMesh(track)]) {
      for (const t of triangles(mesh)) expect(upward(t)).toBeGreaterThan(0);
    }
  });
});
