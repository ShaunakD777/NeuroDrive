import { Box3, type BufferGeometry, Mesh, MeshBasicMaterial, Raycaster, Vector3 } from "three";
import { describe, expect, it } from "vitest";

import { beamGeometry, COCKPIT, FRONT_WHEEL, frontWheelGeometry, glowGeometry, lampGeometry, mirrorFace, mirrorHousing, paintGeometry, REAR_AXLE, rearWheelsGeometry, trimGeometry } from "./carModel";
import { ONBOARD } from "./coords";
import { drivingHands } from "./drivingHands";

// Task 13.7: the car's shapes fit the car the simulation drives, 4.5 m long and 2 m wide.

const extent = (geometry: BufferGeometry) => new Box3().setFromBufferAttribute(geometry.getAttribute("position") as never);

describe("the race car", () => {
  const wheels = [-1, 1].map((side) => extent(frontWheelGeometry()).translate(new Vector3(FRONT_WHEEL.forward, FRONT_WHEEL.up, side * FRONT_WHEEL.side)));
  const rears = extent(rearWheelsGeometry()).translate(new Vector3(REAR_AXLE.forward, REAR_AXLE.up, 0));
  const parts = [paintGeometry(), trimGeometry("#ffffff"), lampGeometry(), glowGeometry("#ffffff")].map(extent).concat(rears, wheels);
  const whole = parts.reduce((all, part) => all.union(part), new Box3());

  it("fills the 4.5 × 2.0 m box around its position and does not leave it", () => {
    expect(whole.max.x).toBeLessThanOrEqual(2.25);
    expect(whole.min.x).toBeGreaterThanOrEqual(-2.25);
    expect(whole.max.x - whole.min.x).toBeGreaterThan(4.3);
    expect(whole.max.z).toBeLessThanOrEqual(1);
    expect(whole.min.z).toBeGreaterThanOrEqual(-1);
    expect(whole.max.z - whole.min.z).toBeGreaterThan(1.9);
  });

  it("stands on the road with all four wheels and stays under the Driver camera", () => {
    for (const part of [rears, ...wheels]) expect(part.min.y).toBeCloseTo(0, 5);
    expect(whole.max.y).toBeLessThan(ONBOARD.up - 0.4);
  });
});

describe("the steering wheel in the driver's hands", () => {
  const hands = drivingHands();
  const wheel = hands.group.children[0];
  const at = (x: number, y: number, z: number) => {
    hands.group.updateMatrixWorld(true);
    return new Vector3(x, y, z).applyMatrix4(wheel.matrixWorld);
  };

  it("sits inside the cockpit, under its rim, however far it is turned", () => {
    for (const angle of [-0.5, -0.2, 0, 0.2, 0.5]) {
      hands.turn(angle);
      hands.group.updateMatrixWorld(true);
      const box = new Box3().setFromObject(wheel, true);
      expect(box.max.x).toBeLessThan(COCKPIT.x + COCKPIT.length);
      expect(Math.max(-box.min.z, box.max.z)).toBeLessThan(COCKPIT.width);
      expect(box.min.y).toBeGreaterThan(0.24); // the floor
    }
    hands.turn(0);
    expect(at(0, 0.066, 0).y).toBeLessThan(0.735);
  });

  it("is seen by the Driver camera past the helmet, and turning left lifts its right side", () => {
    hands.turn(0);
    const eye = new Vector3(-ONBOARD.behind, ONBOARD.up, 0);
    const car = [paintGeometry(), trimGeometry("#ffffff")].map((geometry) => new Mesh(geometry, new MeshBasicMaterial()));
    const half = Math.PI / 6;
    for (const [y, z] of [[0.05, 0], [-0.05, 0], [0, -0.16], [0, 0.16]]) {
      const way = at(-0.03, y, z).sub(eye);
      const down = Math.atan2(-way.y, way.x) - ONBOARD.down;
      expect(Math.abs(down)).toBeLessThan(half);
      const distance = way.length();
      expect(new Raycaster(eye, way.normalize(), 0, distance - 0.01).intersectObjects(car)).toEqual([]);
    }
    const level = at(0, 0, 0.135).y;
    hands.turn(0.3);
    expect(at(0, 0, 0.135).y).toBeGreaterThan(level + 0.05);
    expect(at(0, 0, -0.135).y).toBeLessThan(level - 0.05);
  });

  it("is in an open cockpit: nothing of the painted body stands inside its rim, except the headrest", () => {
    const place = paintGeometry().getAttribute("position");
    for (let i = 0; i < place.count; i++) {
      const [x, y, z] = [place.getX(i), place.getY(i), place.getZ(i)];
      const inside = Math.hypot((x - COCKPIT.x) / COCKPIT.length, z / COCKPIT.width) < 0.96;
      expect(inside && y > 0.3 && x > -0.37, `${x} ${y} ${z}`).toBe(false);
    }
  });

  it("has arms that end at the hands however far it is turned", () => {
    for (const angle of [-0.5, 0, 0.056, 0.5]) {
      hands.turn(angle);
      hands.group.updateMatrixWorld(true);
      [-1, 1].forEach((side, k) => {
        const end = new Vector3(0, 1, 0).applyMatrix4(hands.group.children[1 + k].matrixWorld);
        const wrist = new Vector3(-0.05, -0.05, side * 0.178).applyMatrix4(wheel.matrixWorld);
        expect(end.distanceTo(wrist)).toBeLessThan(1e-6);
      });
    }
  });
});

describe("the mirrors", () => {
  it("have a face that faces back and fits inside the housing's outline", () => {
    for (const side of [-1, 1]) {
      const [face, housing] = [mirrorFace(side), mirrorHousing(side)];
      const [inner, outer] = [extent(face), extent(housing)];
      expect(inner.min.y).toBeGreaterThan(outer.min.y);
      expect(inner.max.y).toBeLessThan(outer.max.y);
      expect(inner.max.z - inner.min.z).toBeLessThan(outer.max.z - outer.min.z);
      expect(inner.max.z - inner.min.z).toBeGreaterThan(0.9 * (outer.max.z - outer.min.z)); // and nearly fills it
      const normal = face.getAttribute("normal");
      expect(normal.getX(0)).toBeCloseTo(-Math.cos(0.15), 5);
      expect(normal.getZ(0)).toBeCloseTo(-side * Math.sin(0.15), 5); // a little towards the driver
      // Seen from behind, the face hides the housing's end: the line meets it first.
      const middle = inner.getCenter(new Vector3());
      const line = new Raycaster(middle.clone().add(new Vector3(-1, 0, 0)), new Vector3(1, 0, 0));
      const [faceAt, housingAt] = [face, housing].map((g) => line.intersectObject(new Mesh(g, new MeshBasicMaterial()))[0].distance);
      expect(faceAt).toBeLessThan(housingAt);
    }
  });
});

describe("the headlights' beam", () => {
  it("lies flat ahead of the car and is black at its far end and sides", () => {
    const beam = beamGeometry("#ffffff");
    const place = beam.getAttribute("position");
    const colour = beam.getAttribute("color");
    const { min, max } = extent(beam);
    expect([min.y, max.y]).toEqual([0, 0]);
    expect(min.x).toBeGreaterThan(2);
    for (let i = 0; i < place.count; i++) {
      if (place.getX(i) > max.x - 0.01) expect(colour.getX(i)).toBeCloseTo(0, 6);
    }
    expect(Math.max(...(colour.array as Float32Array))).toBeCloseTo(1, 6);
  });
});
