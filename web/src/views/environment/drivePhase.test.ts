import { describe, expect, it } from "vitest";

import { canLookBack, drivePhase } from "./drivePhase";

describe("the phase of a drive (LV.6)", () => {
  it.each([
    [null, false, "start", false], // nothing loaded yet
    [{ step: 0, playing: false }, false, "start", false],
    [{ step: 0, playing: true }, false, "driving", false], // Play pressed, no step driven yet
    [{ step: 57, playing: true }, false, "driving", false],
    [{ step: 57, playing: false }, false, "paused", true],
    [{ step: 1968, playing: false }, true, "ended", true],
  ] as const)("%o, ended %s → %s", (frame, ended, phase, lookBack) => {
    expect(drivePhase(frame, ended)).toBe(phase);
    expect(canLookBack(phase)).toBe(lookBack);
  });
});
