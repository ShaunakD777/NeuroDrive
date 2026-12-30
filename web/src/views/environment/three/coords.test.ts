import { PerspectiveCamera, Vector3 } from "three";
import { describe, expect, it } from "vitest";

import { rayEnd } from "../geometry";
import {
  chaseView,
  driverView,
  FIELD_OF_VIEW,
  IN_THE_WAY,
  inFront,
  ONBOARD,
  RAY_HEIGHT,
  solidity,
  splitAlpha,
  toMap,
  toWorld3D,
  type Vec3,
  wheelAngle,
} from "./coords";

const near = (got: number[], want: number[]) => want.forEach((v, k) => expect(got[k]).toBeCloseTo(v, 10));

/** Where Three.js's own camera draws a 3D point on a w × h picture, in pixels from the top left. */
function project(eye: Vec3, target: Vec3, w: number, h: number, point: Vec3): [number, number] {
  const camera = new PerspectiveCamera(FIELD_OF_VIEW, w / h, 0.5, 4000);
  camera.position.set(...eye);
  camera.lookAt(...target);
  camera.updateMatrixWorld();
  const p = new Vector3(...point).project(camera);
  return [((p.x + 1) / 2) * w, ((1 - p.y) / 2) * h];
}

describe("the map in the 3D world", () => {
  it("puts (x, y) at height h at (x, h, −y), and back", () => {
    near(toWorld3D(10, 5), [10, 0, -5]);
    near(toWorld3D(10, 5, 2.5), [10, 2.5, -5]);
    near(toMap(10, -5), [10, 5]);
  });

  it("turns a car's nose the way its heading points: a turn by ψ about the upright axis", () => {
    for (const psi of [0, 0.4, Math.PI / 2, 3, -2]) {
      const nose = new Vector3(1, 0, 0).applyAxisAngle(new Vector3(0, 1, 0), psi); // the car points along +X
      near(nose.toArray(), toWorld3D(Math.cos(psi), Math.sin(psi)));
    }
  });
});

describe("the Chase camera", () => {
  it("stands 7 m behind the car and 2.5 m up (the Brief's example)", () => {
    const { eye, target } = chaseView({ x: 10, y: 5, psi: Math.PI / 2 });
    near(eye, [10, 2.5, 2]);
    near(target, [10, 1, -11]);
  });

  it("shows the car in the middle, a point to its left on the left, and nearer things lower", () => {
    const { eye, target } = chaseView({ x: 10, y: 5, psi: Math.PI / 2 }); // driving up the map
    const at = (x: number, y: number) => project(eye, target, 1000, 600, toWorld3D(x, y));
    expect(at(10, 5)[0]).toBeCloseTo(500, 6);
    expect(at(7, 5)[0]).toBeLessThan(500); // west is left when driving north
    expect(at(13, 5)[0]).toBeGreaterThan(500);
    expect(at(10, 5)[1]).toBeGreaterThan(at(10, 40)[1]);
  });

  it("shows a 12 m road 960 px wide at 10 m and 192 px at 50 m on a 924 px high picture", () => {
    const eye = toWorld3D(0, 0, 2);
    const target = toWorld3D(100, 0, 2); // level, so the distance is measured along the view
    for (const [distance, width] of [
      [10, 960],
      [50, 192],
    ]) {
      const [l] = project(eye, target, 1600, 924, toWorld3D(distance, 6, 2));
      const [r] = project(eye, target, 1600, 924, toWorld3D(distance, -6, 2));
      expect(r - l).toBeGreaterThan(0.999 * width);
      expect(r - l).toBeLessThan(1.001 * width);
    }
  });
});

describe("the Driver camera", () => {
  it("stands over the helmet, 0.8 m behind the car's centre and 1.45 m up, and looks 16° down", () => {
    const { eye, target } = driverView({ x: 10, y: 5, psi: Math.PI / 2 });
    near(eye, [10, 1.45, -4.2]);
    near(target, [10, 1.45 - 10 * Math.tan((16 * Math.PI) / 180), -14.2]);
    near(driverView({ x: 10, y: 5, psi: 0 }).eye, [9.2, 1.45, -5]);
  });

  it("shows a ray's end where the Brief's hand calculation puts it", () => {
    const psi = Math.PI / 2;
    const { eye, target } = driverView({ x: 10, y: 5, psi });
    // The end of a ray `d` metres long at `degrees` to the left, on a 1600 × 800 picture.
    const end = (degrees: number, d: number) => {
      const [x, y] = rayEnd(10, 5, psi, (degrees * Math.PI) / 180, d);
      return project(eye, target, 1600, 800, toWorld3D(x, y, RAY_HEIGHT));
    };
    near(rayEnd(10, 5, psi, Math.PI / 6, 20), [0, 5 + 10 * Math.sqrt(3)]); // (0, 22.32)
    expect(ONBOARD.up - RAY_HEIGHT).toBeCloseTo(1.15, 10);
    // 20 m at 30° to the left: 17.32 + 0.8 = 18.12 m ahead, 10 m to the side, 1.15 m lower. Seen 16° down it is
    // 18.12 · 0.9613 + 1.15 · 0.2756 = 17.74 m deep and 18.12 · 0.2756 − 1.15 · 0.9613 = 3.89 m above the middle;
    // times 692.8 pixels at 1 m: 390.7 px to the left and 151.9 px up.
    expect(end(30, 20)[0]).toBeCloseTo(800 - 390.7, 0);
    expect(end(30, 20)[1]).toBeCloseTo(400 - 151.9, 0);
    expect(end(0, 7)[0]).toBeCloseTo(800, 3);
    expect(end(60, 20)[0]).toBeLessThan(0); // outside the picture
    expect(end(-60, 20)[0]).toBeGreaterThan(1600);
  });
});

describe("inFront", () => {
  it("keeps the part of a line at least 1 m in front of the camera", () => {
    expect(inFront(0, 4)).toEqual([0.25, 1]);
    expect(inFront(4, 0)).toEqual([0, 0.75]);
    expect(inFront(4, -2)).toEqual([0, 0.5]);
    expect(inFront(3, 9)).toEqual([0, 1]);
    expect(inFront(5, 5)).toEqual([0, 1]);
    expect(inFront(0.5, -3)).toBeNull();
  });
});

describe("splitAlpha", () => {
  it("splits the opacity off a CSS colour", () => {
    expect(splitAlpha("rgba(255, 255, 255, 0.3)")).toEqual({ colour: "rgb(255, 255, 255)", alpha: 0.3 });
    expect(splitAlpha(" #383c43 ")).toEqual({ colour: "#383c43", alpha: 1 });
    expect(splitAlpha("#fff")).toEqual({ colour: "#fff", alpha: 1 });
  });

  it("reads the short forms the built app uses", () => {
    expect(splitAlpha("#ffffff4d")).toEqual({ colour: "#ffffff", alpha: 77 / 255 });
    expect(splitAlpha("#fff8")).toEqual({ colour: "#fff", alpha: 8 / 15 });
  });
});

describe("the front wheels", () => {
  it("turn 0.2 rad to the right for steer 0.4, and never more than 0.5 rad", () => {
    expect(wheelAngle(0.4)).toBeCloseTo(-0.2, 12); // counter-clockwise is positive, so right is negative
    expect(wheelAngle(-1)).toBeCloseTo(0.5, 12);
    expect(wheelAngle(3)).toBeCloseTo(-0.5, 12);
  });
});

describe("a car in the camera's way", () => {
  // The Chase camera of a car at (10, 5) heading up the map stands above (10, −2).
  const subject = { x: 10, y: 5 };
  const { eye } = chaseView({ ...subject, psi: Math.PI / 2 });

  it("is nearly clear 5 m behind in line, and solid beside, ahead, at the same place and behind the camera", () => {
    expect(solidity(eye, subject, 10, 0)).toBeCloseTo(IN_THE_WAY, 10);
    expect(solidity(eye, subject, 13, 0)).toBe(1);
    expect(solidity(eye, subject, 10, 12)).toBe(1);
    expect(solidity(eye, subject, 10, 5)).toBe(1);
    expect(solidity(eye, subject, 10, -5.1)).toBe(1);
  });

  it("fades evenly on the way in: half gone 3 m behind", () => {
    expect(solidity(eye, subject, 10, 2)).toBeCloseTo((1 + IN_THE_WAY) / 2, 10);
    expect(solidity(eye, subject, 12.3, 0)).toBeCloseTo((1 + IN_THE_WAY) / 2, 10);
  });

  it("is never faded for the Driver camera, which is in the car", () => {
    expect(solidity(driverView({ ...subject, psi: 0 }).eye, subject, 7, 5)).toBe(1);
  });
});
