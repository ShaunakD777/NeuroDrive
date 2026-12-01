import { describe, expect, it } from "vitest";

import { DRIVING_KEYS, inputFromKeys } from "./keys";
import { describeStarts, describeStatus, formatRayAngle, formatSpeed, speedUnits } from "./status";

const held = (...codes: string[]) => new Set(codes);

describe("inputFromKeys", () => {
  it("is zero with nothing held", () => {
    expect(inputFromKeys(held())).toEqual({ steer: 0, throttle: 0 });
  });

  it("maps arrows and WASD: up accelerates, down brakes, right is +1 steer, left is -1", () => {
    expect(inputFromKeys(held("ArrowUp"))).toEqual({ steer: 0, throttle: 1 });
    expect(inputFromKeys(held("KeyW"))).toEqual({ steer: 0, throttle: 1 });
    expect(inputFromKeys(held("ArrowDown"))).toEqual({ steer: 0, throttle: -1 });
    expect(inputFromKeys(held("KeyS"))).toEqual({ steer: 0, throttle: -1 });
    expect(inputFromKeys(held("ArrowRight"))).toEqual({ steer: 1, throttle: 0 });
    expect(inputFromKeys(held("KeyD"))).toEqual({ steer: 1, throttle: 0 });
    expect(inputFromKeys(held("ArrowLeft"))).toEqual({ steer: -1, throttle: 0 });
    expect(inputFromKeys(held("KeyA"))).toEqual({ steer: -1, throttle: 0 });
  });

  it("combines steering and throttle", () => {
    expect(inputFromKeys(held("ArrowUp", "ArrowLeft"))).toEqual({ steer: -1, throttle: 1 });
  });

  it("lets opposite keys cancel, and two keys for one direction count once", () => {
    expect(inputFromKeys(held("ArrowLeft", "ArrowRight"))).toEqual({ steer: 0, throttle: 0 });
    expect(inputFromKeys(held("ArrowUp", "ArrowDown"))).toEqual({ steer: 0, throttle: 0 });
    expect(inputFromKeys(held("ArrowUp", "KeyW"))).toEqual({ steer: 0, throttle: 1 });
  });

  it("ignores keys that do not drive", () => {
    expect(inputFromKeys(held("Space", "KeyQ"))).toEqual({ steer: 0, throttle: 0 });
    expect(DRIVING_KEYS.has("Space")).toBe(false);
    expect(DRIVING_KEYS.has("ArrowUp")).toBe(true);
  });
});

describe("status words", () => {
  it("has no reason while running and a reason for every ending", () => {
    expect(describeStatus(0)).toMatchObject({ label: "Running", reason: null });
    expect(describeStatus(1).reason).toContain("left the road");
    expect(describeStatus(2).kind).toBe("good");
    expect(describeStatus(3).reason).toContain("stopped making progress");
    expect(describeStatus(4).label).toBe("Time limit");
    expect(describeStatus(9).label).toBe("Status 9");
  });

  it("formats speed in km/h, then mph (step R2)", () => {
    expect(formatSpeed(10)).toBe("36 km/h (22 mph)"); // 10 × 3.6 = 36; 10 × 2.2369 = 22.4
    expect(formatSpeed(17.5)).toBe("63 km/h (39 mph)"); // 63.0 and 39.1: the Brief's example
    expect(formatSpeed(0)).toBe("0 km/h (0 mph)");
  });

  it("converts with the exact mile: 26.8224 m/s is 60 mph and 96.56 km/h", () => {
    // 60 mph = 60 × 1,609.344 m ÷ 3,600 s = 26.8224 m/s exactly
    expect(speedUnits(26.8224)).toEqual({ kmh: 97, mph: 60 });
    expect(speedUnits(-5)).toEqual({ kmh: -18, mph: -11 }); // reversing keeps its sign
  });

  it("formats ray angles with a signed number of degrees", () => {
    expect(formatRayAngle(Math.PI / 3)).toBe("+60°");
    expect(formatRayAngle(0)).toBe("0°");
    expect(formatRayAngle(-Math.PI / 6)).toBe("−30°");
  });
});

describe("replay starts", () => {
  it("names the exam's starts and, with a shift, how they were moved (task 6.5)", () => {
    expect(describeStarts(null)).toBe("the exam's starts");
    expect(describeStarts({ lateral_m: -3, heading_rad: (-30 * Math.PI) / 180 })).toBe(
      "the exam's starts, moved −3 m and turned −30°",
    );
    expect(describeStarts({ lateral_m: 1.5, heading_rad: 0 })).toBe("the exam's starts, moved +1.5 m and turned 0°");
  });
});
