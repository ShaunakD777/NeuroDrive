import { describe, expect, it } from "vitest";

import { placeHint } from "./hintPlace";

const PHONE = { w: 390, h: 844 };
/** A 30 px high control whose middle is at `c`, 40 px wide. */
const control = (c: number, top: number) => ({ left: c - 20, right: c + 20, top, bottom: top + 30 });

describe("placeHint", () => {
  it("centres the hint under its control when there is room", () => {
    expect(placeHint(control(200, 100), { w: 120, h: 26 }, PHONE)).toEqual({ left: 140, top: 137 });
  });

  it("moves a hint that would be cut at the left edge inside (the Brief's example)", () => {
    const { left } = placeHint(control(100, 100), { w: 268, h: 26 }, PHONE);
    expect(left).toBe(8); // not 100 − 134 = −34
    expect(left + 268).toBe(276);
  });

  it("moves a hint that would be cut at the right edge inside", () => {
    expect(placeHint(control(370, 100), { w: 120, h: 26 }, PHONE).left).toBe(262); // ends at 382
  });

  it("stands above a control at the window's bottom edge", () => {
    expect(placeHint(control(200, 800), { w: 120, h: 26 }, PHONE).top).toBe(767); // ends 7 px above it
  });

  it("stays under the control when neither side has room, and at the left border when too wide", () => {
    expect(placeHint(control(200, 20), { w: 400, h: 60 }, { w: 390, h: 100 })).toEqual({ left: 8, top: 57 });
  });
});
