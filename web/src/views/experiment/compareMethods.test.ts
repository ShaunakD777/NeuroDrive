import { describe, expect, it } from "vitest";

import type { MethodCompareGroup, NativePanel, RunSummary } from "../../api/generated";
import { groupRuns } from "./charts";
import {
  budgetAt,
  budgetPosition,
  budgetTicks,
  curveNote,
  defaultBaselines,
  formatBudget,
  heldIndex,
  isBaseline,
  nativeTitle,
  stepBandPath,
  stepPath,
  takesExam,
} from "./compareMethods";

function run(run_id: string, method: string, sweep: string | null = null, tag = "t"): RunSummary {
  return {
    run_id,
    method,
    tag,
    status: "completed",
    started_at: "",
    ended_at: null,
    checkpoints: 1,
    last_unit: 0,
    sweep,
  };
}

function group(extra: Partial<MethodCompareGroup>): MethodCompareGroup {
  const stat = { median: 0, q1: 0, q3: 0 };
  return {
    group_id: "20261207-100000-ga-a",
    method: "ga",
    baseline: false,
    run_ids: ["r"],
    seeds: [0],
    units: [1],
    seed_values: [0],
    table: {
      training_completion: stat,
      training_progress: stat,
      heldout_completion: stat,
      heldout_progress: stat,
      heldout_crash: stat,
    },
    final_budget: [1],
    curve_x: [0, 1],
    curve_median: [0, 0],
    curve_q1: [0, 0],
    curve_q3: [0, 0],
    flat: false,
    ...extra,
  };
}

describe("which runs are listed", () => {
  it("lists every driving method and the baselines, not toy runs", () => {
    expect(["ga", "random_search", "imitation", "dagger", "hand_neuron"].every(takesExam)).toBe(true);
    expect(takesExam("toy_xor")).toBe(false);
    expect(isBaseline("scripted_expert") && isBaseline("random_network") && !isBaseline("ga")).toBe(true);
  });

  it("ticks the newest entry of each baseline method", () => {
    const groups = groupRuns([
      run("20261111-000003-random_network-baseline-s0", "random_network", "sw-new"),
      run("20261111-000003-random_network-baseline-s1", "random_network", "sw-new"),
      run("20261111-000002-hand_neuron-baseline", "hand_neuron"),
      run("20261102-000001-random_network-baseline-s0", "random_network", "sw-old"),
      run("20261102-000001-hand_neuron-baseline", "hand_neuron"),
      run("20261102-000000-ga-x", "ga"),
    ]);
    expect(defaultBaselines(groups)).toEqual([
      "20261111-000003-random_network-baseline-s0",
      "20261111-000003-random_network-baseline-s1",
      "20261111-000002-hand_neuron-baseline",
    ]);
  });
});

describe("the budget axis", () => {
  it("puts 0 at the left and is a log scale beyond", () => {
    expect(budgetPosition(0)).toBe(0);
    expect(budgetPosition(9)).toBeCloseTo(1, 12);
    expect(budgetPosition(999)).toBeCloseTo(3, 12);
    expect(budgetAt(budgetPosition(39338))).toBeCloseTo(39338, 6);
  });

  it("ticks 0 and powers of ten, thinned to a few", () => {
    expect(budgetTicks(250)).toEqual([0, 1, 10, 100]);
    const big = budgetTicks(4e7);
    expect(big[0]).toBe(0);
    expect(big.length).toBeLessThanOrEqual(7);
    expect(big[big.length - 1]).toBe(1e7);
  });

  it("formats budgets in few characters", () => {
    expect(formatBudget(0)).toBe("0");
    expect(formatBudget(39338)).toBe("39.3 k");
    expect(formatBudget(1.2e6)).toBe("1.2 M");
    expect(formatBudget(40e6)).toBe("40 M");
  });
});

describe("step paths", () => {
  it("holds each value until the next x", () => {
    // The Brief's worked example's median in pixels: x 0, 100, 150 with y 0, 0, 40.
    expect(stepPath([0, 100, 150], [0, 0, 40])).toBe("M0.0,0.0H100.0V0.0H150.0V40.0");
  });

  it("closes a step band along the upper line out and the lower line back", () => {
    expect(stepBandPath([0, 10, 20], [5, 6, 7], [1, 2, 3])).toBe("M0.0,1.0H10.0V2.0H20.0V3.0V7.0V6.0H10.0V5.0H0.0Z");
  });

  it("finds the last x at or before a value", () => {
    const xs = [0, 100, 150, 200, 250];
    expect([-1, 0, 99, 100, 149, 250, 1e9].map((x) => heldIndex(xs, x))).toEqual([-1, 0, 0, 1, 1, 4, 4]);
    expect(heldIndex([], 5)).toBe(-1);
  });
});

describe("notes and titles", () => {
  it("explains a flat group and a group without a curve", () => {
    expect(curveNote(group({ method: "imitation", flat: true, curve_x: [0] }), "env_steps")).toMatch(
      /imitation \(cloning\) spends no environment steps/,
    );
    expect(curveNote(group({ curve_x: [] }), "env_steps")).toMatch(/too few checkpoints/);
    expect(curveNote(group({}), "env_steps")).toBeNull();
    expect(curveNote(group({ baseline: true, curve_x: [] }), "env_steps")).toBeNull();
  });

  it("names a native panel's method, objective and formula", () => {
    const panel = (method: string, metric: string, formula: string | null): NativePanel => ({
      method,
      metric,
      objective: metric.includes("loss") ? "loss" : "fitness",
      formula,
      groups: [],
    });
    expect(nativeTitle(panel("imitation", "val_loss", null))).toBe("imitation (cloning): validation loss");
    expect(nativeTitle(panel("ga", "best_fitness", "finish_bonus"))).toBe(
      "genetic algorithm: best fitness so far (finish bonus formula)",
    );
  });
});
