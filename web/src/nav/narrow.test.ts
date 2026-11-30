import { describe, expect, it } from "vitest";

import {
  ALL_PANEL_MIN_PX,
  DIAGRAM_MIN_VIEW_PX,
  foldsScenario,
  isNarrowWindow,
  NARROW_WINDOW_PX,
  showsDiagram,
} from "./narrow";

describe("isNarrowWindow", () => {
  it("is narrow strictly below 860 px", () => {
    expect(isNarrowWindow(390)).toBe(true);
    expect(isNarrowWindow(859)).toBe(true);
    expect(isNarrowWindow(860)).toBe(false);
    expect(isNarrowWindow(1440)).toBe(false);
  });

  it("starts where three minimum-size columns and two separators stop fitting", () => {
    // 3 · 280 + 2 · 6 = 852 px fit in 860 px of window, not in less.
    expect(3 * ALL_PANEL_MIN_PX + 2 * 6).toBeLessThanOrEqual(NARROW_WINDOW_PX);
  });
});

describe("showsDiagram", () => {
  it("shows the diagram from 560 px of view width, the compact summary below", () => {
    expect(showsDiagram(559)).toBe(false);
    expect(showsDiagram(560)).toBe(true);
    expect(showsDiagram(1076)).toBe(true);
    expect(showsDiagram(412)).toBe(false); // an All view at 1280 px
  });

  it("shows the diagram before the view is measured", () => {
    expect(showsDiagram(0)).toBe(true);
  });

  it("puts the switch where the input labels drop under about 7.5 px", () => {
    // t = 12.5 · (v − 34) / 860 px: 7.6 at the threshold, 5.5 at 412 px.
    const label = (v: number) => (12.5 * (v - 34)) / 860;
    expect(label(DIAGRAM_MIN_VIEW_PX)).toBeCloseTo(7.65, 2);
    expect(label(412)).toBeCloseTo(5.49, 2);
  });
});

describe("foldsScenario", () => {
  it("folds the scenario fields below 600 px of view width", () => {
    expect(foldsScenario(366)).toBe(true);
    expect(foldsScenario(599)).toBe(true);
    expect(foldsScenario(600)).toBe(false);
    expect(foldsScenario(916)).toBe(false);
  });

  it("does not fold before the view is measured", () => {
    expect(foldsScenario(0)).toBe(false);
  });
});
