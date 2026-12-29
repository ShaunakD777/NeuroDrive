import { describe, expect, it } from "vitest";

import { rayLooks } from "./rayLooks";

const theme = {
  pos: "blue",
  neg: "orange",
  rayNone: "white",
  rayDanger: "red",
  rayNear: "yellow",
  rayClear: "green",
  hudText: "text",
  hudMuted: "muted",
};
const plain = { raySensitivity: null, highlight: [] };

describe("rayLooks", () => {
  it("colours a ray by the share of its range and dashes one that met nothing", () => {
    const looks = rayLooks(theme, plain, [8, 20, 25, 49.96, 50], 50);
    expect(looks.map((l) => l.colour)).toEqual(["red", "yellow", "green", "green", "white"]);
    expect(looks.map((l) => l.label)).toEqual(["8.0 m", "20.0 m", "25.0 m", "50.0 m", "≥50 m"]);
    expect(looks.map((l) => l.dashed)).toEqual([false, false, false, false, true]);
    expect(looks.map((l) => l.width)).toEqual([2, 2, 2, 2, 1.2]);
    expect(looks.map((l) => l.ink)).toEqual(["text", "text", "text", "text", "muted"]);
  });

  it("emphasises the rays a selected neuron reads and fades the others", () => {
    const looks = rayLooks(theme, { ...plain, highlight: [1] }, [8, 20, 50], 50);
    expect(looks.map((l) => l.alpha)).toEqual([0.28, 1, 0.28]);
    expect(looks.map((l) => l.width)).toEqual([2, 4.5, 1.2]);
  });

  it("shows the selected output's sensitivity instead: sign, size and slope", () => {
    const looks = rayLooks(theme, { raySensitivity: [0.5, -0.25, 0], highlight: [] }, [8, 20, 50], 50);
    expect(looks.map((l) => l.colour)).toEqual(["blue", "orange", "blue"]);
    expect(looks.map((l) => l.width)).toEqual([7, 4.25, 1.5]);
    expect(looks.map((l) => l.label)).toEqual(["s +0.50", "s −0.25", "s +0.00"]);
    expect(looks.map((l) => l.dashed)).toEqual([false, false, false]);
    expect(looks[2].ink).toBe("text");
  });
});
