import { describe, expect, it } from "vitest";

import { ghostLooks, trailCasing, trailJoined, trailLook } from "./pathLooks";

// Task 13.6: how the trail and the what-if paths look, for the top-down view and the 3D cameras.

const theme = { pos: "#6aa2ff", neg: "#ff9a4a", select: "#b9a6ff" };

describe("the trail", () => {
  it("is coloured by the value's sign and sized by its size", () => {
    const look = trailLook(theme, [0.5, -1, 0], 0);
    expect(look).toMatchObject({ colour: "#6aa2ff", width: 3.5 });
    expect(look.alpha).toBeCloseTo(0.675, 10);
    expect(trailLook(theme, [0.5, -1, 0], 1)).toEqual({ colour: "#ff9a4a", width: 5.5, alpha: 1 });
    expect(trailLook(theme, [0.5, -1, 0], 2)).toEqual({ colour: "#6aa2ff", width: 1.5, alpha: 0.35 });
  });

  it("is plain in the selection colour without values, on a narrower dark edge", () => {
    expect(trailLook(theme, null, 7)).toEqual({ colour: "#b9a6ff", width: 2.25, alpha: 1 });
    expect([trailCasing(null).width, trailCasing([0]).width]).toEqual([4.5, 7.5]);
  });

  it("breaks where a remembered step is missing", () => {
    expect([0, 1, 2].map((k) => trailJoined([4, 5, 7], k))).toEqual([true, false, false]);
  });
});

it("the what-if path has the selection colour and the real one is dashed", () => {
  const { real, whatIf } = ghostLooks(theme);
  expect(whatIf.line).toEqual({ colour: "#b9a6ff", width: 3, alpha: 1 });
  expect(real.dash).toEqual([6, 6]);
});
