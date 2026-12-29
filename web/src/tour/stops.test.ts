import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import { isViewId } from "../nav/views";
import { joinAnd, replaces, S1_NEURON, STOPS, TOUR_TRACK, type TourSetup } from "./stops";

const SRC = fileURLToPath(new URL("../", import.meta.url));

/** Every .tsx file of the app, read once, without tests. */
function sources(dir = SRC): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) out.push(...sources(path));
    else if (name.endsWith(".tsx") && !name.includes(".test.")) out.push(readFileSync(path, "utf8"));
  }
  return out;
}

describe("the tour's stops (task 12.4)", () => {
  it("go from one neuron to PPO and end at the comparison", () => {
    const ids = STOPS.map((s) => s.id);
    expect(ids.length).toBe(12);
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids.indexOf("neuron")).toBeLessThan(ids.indexOf("backprop"));
    expect(ids.indexOf("backprop")).toBeLessThan(ids.indexOf("imitation"));
    expect(ids.indexOf("ga")).toBeLessThan(ids.indexOf("ppo"));
    expect(ids[ids.length - 1]).toBe("compare");
  });

  it("each have text, a view, a layout and something to look at and to try", () => {
    for (const s of STOPS) {
      expect(s.title.length, s.id).toBeGreaterThan(0);
      expect(s.text.length, s.id).toBeGreaterThan(0);
      expect(s.watch.length, s.id).toBeGreaterThan(20);
      expect(s.tryIt.length, s.id).toBeGreaterThan(20);
      expect(isViewId(s.setup.view), s.id).toBe(true);
      if (s.setup.layout === "split") expect(s.setup.partner, s.id).toBeDefined();
      if (s.setup.partner) expect(s.setup.partner, s.id).not.toBe(s.setup.view);
      if (s.setup.experimentTab) {
        // the tool shows only if the Experiment view is on screen
        expect([s.setup.view, s.setup.partner], s.id).toContain("experiment");
      }
    }
  });

  it("name a run, with a command to train one, wherever they replay or race", () => {
    for (const s of STOPS) {
      const kind = s.setup.drive.kind;
      if (kind === "replay" || kind === "race") expect(s.setup.run, s.id).toBeDefined();
      if (s.setup.run) {
        expect(s.setup.run.prefer.length, s.id).toBeGreaterThan(0);
        expect(s.setup.run.train, s.id).toMatch(/^uv run python -m neurodrive /);
      }
    }
    expect(STOPS.find((s) => s.setup.drive.kind === "race")?.setup.run?.method).toBe("ga");
  });

  it("ring controls that exist: every target is a test id in the app's source", () => {
    const text = sources().join("\n");
    for (const s of STOPS) {
      for (const target of [s.spot, s.spotElse]) {
        if (target === null || target === undefined) continue;
        expect(text.includes(`"${target}"`), `${s.id}: ${target}`).toBe(true);
      }
    }
  });

  it("use Study S1's neuron, the one that laps", () => {
    const yaml = readFileSync(fileURLToPath(new URL("../../../configs/baselines/hand_neuron.yaml", import.meta.url)), "utf8");
    expect(yaml).toContain(`w_left: ${S1_NEURON.w_left.toFixed(1)}`);
    expect(yaml).toContain(`w_right: ${S1_NEURON.w_right.toFixed(1)}`);
    expect(yaml).toContain(`activation: ${S1_NEURON.activation}`);
    expect(yaml).toContain(`throttle: ${S1_NEURON.throttle}`);
  });

  it("each say what setting them up replaces, read from their own setup (limitation L12.12)", () => {
    for (const s of STOPS) {
      const line = joinAnd(replaces(s.setup));
      const loads = s.setup.drive.kind !== "keep";
      expect(line.includes("the loaded driver"), s.id).toBe(loads);
      if (loads) expect(line, s.id).toContain(TOUR_TRACK);
      expect(line.includes("the neuron's settings"), s.id).toBe(s.setup.drive.kind === "neuron");
      expect(line.includes("the selected run"), s.id).toBe(s.setup.run !== undefined);
      expect(line.includes("the selected neuron"), s.id).toBe(s.setup.output !== undefined);
      expect(line.includes("the trail colour"), s.id).toBe(s.setup.trailColour !== undefined);
      expect(line, s.id).toMatch(/the screen's views and layout$/);
    }
    // eleven of the twelve stops replace more than the layout; the last one only that
    expect(STOPS.filter((s) => replaces(s.setup).length > 1).map((s) => s.id)).not.toContain("compare");
    expect(replaces(STOPS[STOPS.length - 1].setup)).toEqual(["the screen's views and layout"]);
  });

  it("build that line from the setup, so a changed stop changes its line", () => {
    const neuron = STOPS.find((s) => s.id === "neuron")!.setup;
    expect(joinAnd(replaces(neuron))).toBe(
      `the loaded driver with its track (now Study S1's neuron on ${TOUR_TRACK}), the neuron's settings and the screen's views and layout`,
    );
    const changed: TourSetup = { ...neuron, drive: { kind: "random_networks", cars: 4, seed: 1 }, trailColour: "value" };
    expect(replaces(changed)).toEqual([
      `the loaded driver with its track (now 4 random networks on ${TOUR_TRACK})`,
      "the trail colour (and switches the trail on)",
      "the screen's views and layout",
    ]);
  });

  it("join a list as a sentence", () => {
    expect(joinAnd([])).toBe("");
    expect(joinAnd(["a"])).toBe("a");
    expect(joinAnd(["a", "b"])).toBe("a and b");
    expect(joinAnd(["a", "b", "c"])).toBe("a, b and c");
  });
});
