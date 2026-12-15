import { describe, expect, it } from "vitest";

import { stdBounds, stdSeries } from "./rlCharts";

describe("the policy's spread", () => {
  it("takes σ steer and σ throttle of every metrics line that has them", () => {
    const records = [
      { unit: 1, std: [0.5, 0.5], mean_return: 0.3 },
      { unit: 2, mean_return: 0.4 },
      { unit: 3, std: [0.3, null] },
      { unit: 4, std: [0.2, 0.45] },
    ];
    expect(stdSeries(records)).toEqual({ unit: [1, 4], steer: [0.5, 0.2], throttle: [0.5, 0.45] });
    expect(stdSeries([])).toEqual({ unit: [], steer: [], throttle: [] });
  });

  it("reads the floor and the ceiling from a config v1 and from a check script's config", () => {
    expect(stdBounds("ppo", { policy: { min_std: 0.05, max_std: 1 }, ppo: { epochs: 10 } })).toEqual({ min: 0.05, max: 1 });
    expect(stdBounds("ppo", { ppo: { min_std: 0.1, max_std: 0.8 } })).toEqual({ min: 0.1, max: 0.8 });
    expect(stdBounds("ppo", {})).toBeNull();
  });
});
