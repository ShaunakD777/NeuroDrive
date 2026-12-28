import { describe, expect, it } from "vitest";

import { NORMAL, conditionsFor, describeConditions, isNormal, readsSensors, sameConditions } from "./conditions";

// Changed conditions (limitation L12.8, ADR-144): what the browser asks for and how it says it.

const BRAKES = { ...NORMAL, brakes: 0.5 };
const NOISE = { ...NORMAL, noise_m: 4, noise_repeat: 2 };

describe("conditions", () => {
  it("knows which drivers read the sensors", () => {
    for (const p of ["neuron", "random_networks", "checkpoint"]) expect(readsSensors(p)).toBe(true);
    for (const p of ["keyboard", "constant", "expert", "racing_expert", "racing_expert_full", "population"])
      expect(readsSensors(p)).toBe(false);
  });

  it("treats every factor 1 and no noise as normal, whatever the noise seed", () => {
    expect(isNormal(NORMAL)).toBe(true);
    expect(isNormal({ ...NORMAL, noise_seed: 7, noise_repeat: 3 })).toBe(true);
    expect(isNormal(BRAKES)).toBe(false);
    expect(isNormal(NOISE)).toBe(false);
  });

  it("asks only for what a driver can take", () => {
    expect(conditionsFor("checkpoint", BRAKES)).toEqual(BRAKES);
    expect(conditionsFor("checkpoint", NOISE)).toEqual(NOISE);
    expect(conditionsFor("expert", NOISE)).toBeNull(); // noise only: nothing left for the expert
    expect(conditionsFor("keyboard", { ...NOISE, grip: 0.6 })).toEqual({ ...NOISE, grip: 0.6, noise_m: 0 });
    expect(conditionsFor("population", BRAKES)).toBeNull();
    expect(conditionsFor("checkpoint", NORMAL)).toBeNull();
    expect(conditionsFor("checkpoint", null)).toBeNull();
    expect(conditionsFor("checkpoint", undefined)).toBeNull();
  });

  it("compares requests, null and normal being the same, the seed counting only with noise", () => {
    expect(sameConditions(null, NORMAL)).toBe(true);
    expect(sameConditions(null, BRAKES)).toBe(false);
    expect(sameConditions(BRAKES, { ...BRAKES })).toBe(true);
    expect(sameConditions(BRAKES, { ...BRAKES, noise_seed: 5 })).toBe(true);
    expect(sameConditions(NOISE, { ...NOISE, noise_repeat: 3 })).toBe(false);
    expect(sameConditions(NOISE, { ...NOISE, noise_m: 2 })).toBe(false);
  });

  it("says only what is changed", () => {
    expect(describeConditions(null)).toBe("");
    expect(describeConditions(BRAKES)).toBe("brakes × 0.5");
    expect(describeConditions({ ...NOISE, grip: 0.8 })).toBe("grip × 0.8, sensor noise 4 m (seed 122, repeat 2)");
  });
});
