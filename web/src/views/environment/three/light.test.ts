import { Vector3 } from "three";
import { describe, expect, it } from "vitest";

import { drawnByProcessor, lightLayer, onShadowGrid, SHADOW_PIXELS, SHADOW_SIZE } from "./light";
import { SUN, toMap, toWorld3D, type Vec3 } from "./coords";

// Task 13.7: where shadows fall, and the square they are worked out for.

describe("a shadow", () => {
  it("of a wing 1 m up at (10, 5) falls at (10.6, 4.6)", () => {
    const top = new Vector3(...toWorld3D(10, 5, 1));
    const foot = top.addScaledVector(new Vector3(...SUN), -1 / SUN[1]);
    expect(foot.y).toBeCloseTo(0, 12);
    const [x, y] = toMap(foot.x, foot.z);
    expect(x).toBeCloseTo(10.6, 10);
    expect(y).toBeCloseTo(4.6, 10);
  });
});

describe("drawnByProcessor", () => {
  it("knows a program on the processor from a graphics card, and takes an unknown one for a card", () => {
    expect(drawnByProcessor("ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)")).toBe(true);
    expect(drawnByProcessor("ANGLE (Microsoft, Microsoft Basic Render Driver Direct3D11 vs_5_0 ps_5_0, D3D11)")).toBe(true);
    expect(drawnByProcessor("ANGLE (Intel, Intel(R) UHD Graphics (0x0000A7A8) Direct3D11 vs_5_0 ps_5_0, D3D11)")).toBe(false);
    expect(drawnByProcessor("")).toBe(false);
  });
});

describe("the shadows' square", () => {
  const pixel = SHADOW_SIZE / SHADOW_PIXELS;

  it("has pixels of 3.9 cm", () => {
    expect(pixel).toBeCloseTo(0.039, 3);
  });

  it("moves in whole pixels: a small step of the car moves it by nothing or by one pixel", () => {
    // Seen along the sun's direction, as the shadow picture sees it.
    const seen = (p: Vector3) => p.projectOnPlane(new Vector3(...SUN).normalize());
    const at = Array.from({ length: 200 }, (_, k) => seen(new Vector3(...onShadowGrid([31.7 + 0.004 * k, 0, -12.3]))));
    const steps = at.slice(1).map((p, k) => p.distanceTo(at[k]));
    expect(steps.filter((d) => d < 1e-9).length).toBeGreaterThan(100);
    for (const d of steps.filter((d) => d >= 1e-9)) expect(d).toBeGreaterThan(0.99 * pixel);
    at.forEach((p, k) => expect(p.distanceTo(seen(new Vector3(31.7 + 0.004 * k, 0, -12.3)))).toBeLessThan(pixel));
  });

  it("covers the car and the road ahead of it, with the sun in its fixed direction", () => {
    const light = lightLayer();
    const eye: Vec3 = [3, 2.5, -5];
    light.follow({ eye, target: [16, 1, -5] }); // the Chase camera of a car at (10, 5) heading along +x
    const sun = light.group.children[0] as unknown as { position: Vector3; target: { position: Vector3 } };
    const middle = sun.target.position;
    expect(middle.distanceTo(new Vector3(27, 0, -5))).toBeLessThan(0.1);
    const way = sun.position.clone().sub(middle).normalize();
    expect(way.distanceTo(new Vector3(...SUN).normalize())).toBeLessThan(1e-9);
  });
});
