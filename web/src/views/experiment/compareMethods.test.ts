import { describe, expect, it } from "vitest";

import type { BudgetTable, MethodCompareGroup, NativePanel, RunSummary } from "../../api/generated";
import { groupRuns } from "./charts";
import {
  noisyNote,
  budgetAt,
  budgetCell,
  budgetPosition,
  armKey,
  armName,
  armOfTag,
  budgetTicks,
  chancesNote,
  curveNote,
  defaultBaselines,
  formatBudget,
  formatDifference,
  formatDuration,
  formatInterval,
  formatSpent,
  heldIndex,
  isArmGroup,
  isBaseline,
  nativeTitle,
  SCHEDULES,
  SELECTIONS,
  STAGES,
  firstStageCells,
  firstStageLabel,
  selectionCell,
  selectionPhrase,
  selectionStepsNote,
  stepBandPath,
  stepPath,
  runsOfStudy,
  studiesOf,
  takesExam,
  unitName,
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
    study: null,
  };
}

function group(extra: Partial<MethodCompareGroup>): MethodCompareGroup {
  const stat = { median: 0, q1: 0, q3: 0 };
  return {
    group_id: "20261207-100000-ga-a",
    method: "ga",
    baseline: false,
    noisy_units: [null],
    noisy_table: null,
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
    budget: {
      run: { env_steps: stat, demo_frames: stat, teacher_queries: stat, wall_clock: stat, unit: stat },
      checkpoint: { env_steps: stat, demo_frames: stat, teacher_queries: stat, wall_clock: stat, unit: stat },
      selection_steps: null,
      unspent: [],
      first_stage: null,
    },
    curve_x: [0, 1],
    curve_median: [0, 0],
    curve_q1: [0, 0],
    curve_q3: [0, 0],
    flat: false,
    chances: [1],
    study: null,
    ci: {
      training_completion: { low: 0, high: 0 },
      training_progress: { low: 0, high: 0 },
      heldout_completion: { low: 0, high: 0 },
      heldout_progress: { low: 0, high: 0 },
      heldout_crash: { low: 0, high: 0 },
    },
    ...extra,
  };
}

describe("which runs are listed", () => {
  it("lists every driving method and the baselines, not toy runs", () => {
    expect(["ga", "random_search", "imitation", "dagger", "hand_neuron"].every(takesExam)).toBe(true);
    expect(takesExam("toy_xor")).toBe(false);
    expect(isBaseline("scripted_expert") && isBaseline("racing_expert_full") && isBaseline("random_network") && !isBaseline("ga")).toBe(true);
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
      objective: metric.includes("loss") ? "loss" : metric.includes("return") ? "return" : "fitness",
      formula,
      groups: [],
    });
    expect(nativeTitle(panel("imitation", "val_loss", null))).toBe("imitation (cloning): validation loss");
    expect(nativeTitle(panel("ga", "best_fitness", "finish_bonus"))).toBe(
      "genetic algorithm: best fitness so far (finish bonus formula)",
    );
    expect(nativeTitle(panel("es", "best_fitness", "time_bonus"))).toBe(
      "evolution strategies: best centre's fitness so far (time bonus formula)",
    );
    expect(nativeTitle(panel("neat", "best_fitness", "time_bonus"))).toBe(
      "NEAT: best fitness so far (time bonus formula)",
    );
    // the RL methods' learning curve (task 10.7b): no formula, the mean return of each update
    expect(nativeTitle(panel("ppo", "mean_return", null))).toBe("PPO: mean return per update");
    expect(nativeTitle(panel("actor_critic", "mean_return", null))).toBe("actor-critic: mean return per update");
  });

  it("counts the GA's, ES's and NEAT's units in generations", () => {
    expect([unitName("ga"), unitName("es"), unitName("neat"), unitName("dagger"), unitName("random_search")]).toEqual([
      "generation",
      "generation",
      "generation",
      "round",
      "unit",
    ]);
    expect([unitName("reinforce"), unitName("actor_critic"), unitName("ppo")]).toEqual(["update", "update", "update"]);
  });
});

describe("the budget table (task 8.2)", () => {
  const stat = (median: number, q1 = median, q3 = median) => ({ median, q1, q3 });
  const row = (env: number, clock: number) => ({
    env_steps: stat(env, env / 2, env * 2),
    demo_frames: stat(0),
    teacher_queries: stat(0),
    wall_clock: stat(clock),
    unit: stat(30),
  });
  const table: BudgetTable = {
    run: row(200, 50.1),
    checkpoint: { ...row(200, 50.1), env_steps: stat(100) },
    selection_steps: stat(950, 500, 1_280_000),
    unspent: ["demo_frames", "teacher_queries"],
    first_stage: null,
  };

  it("shows the whole run's median and IQR, and the checkpoint's median where it differs", () => {
    expect(budgetCell(table, "env_steps", 3)).toEqual({ main: "200", iqr: "[100, 400]", at: "at checkpoint 100" });
    expect(budgetCell(table, "unit", 3)).toEqual({ main: "30", iqr: "[30, 30]", at: null });
    expect(budgetCell(table, "env_steps", 1).iqr).toBeNull();
  });

  it("says none for a currency no seed spent", () => {
    expect(budgetCell(table, "demo_frames", 3)).toEqual({ main: "none", iqr: null, at: null });
  });

  it("formats durations and selection steps", () => {
    expect([0, 8.42, 50.1, 821.8, 4354.8, 16_500].map(formatDuration)).toEqual([
      "0 s",
      "8.4 s",
      "50 s",
      "13.7 min",
      "72.6 min",
      "4.58 h",
    ]);
    expect(formatSpent(164255.5, "env_steps")).toBe("164 k");
    expect(selectionCell(table, 3)).toEqual({ main: "950", iqr: "[500, 1.28 M]", at: null });
    expect(selectionCell({ ...table, selection_steps: null }, 3)).toBeNull();
  });
});

describe("a hybrid's first stage (limitation L11.5)", () => {
  const stat = (median: number, q1 = median, q3 = median) => ({ median, q1, q3 });
  const zero = { env_steps: stat(0), demo_frames: stat(0), teacher_queries: stat(0), wall_clock: stat(0), unit: stat(0) };
  // S10's imitation -> PPO: the first stage read 39,338 frames, its rule 898,875 selection steps
  const table: BudgetTable = {
    run: zero,
    checkpoint: zero,
    selection_steps: null,
    unspent: [],
    first_stage: {
      env_steps: stat(0),
      demo_frames: stat(39_338),
      teacher_queries: stat(0),
      selection_steps: stat(898_875, 800_000, 950_000),
      runs: 10,
    },
  };

  it("offers both stages first, the second alone on request", () => {
    expect(STAGES.map((s) => s.id)).toEqual(["both", "second"]);
  });

  it("gives the first stage's cells, none where it spent nothing, and no time", () => {
    const cells = firstStageCells(table, 10)!;
    expect(cells.demo_frames).toEqual({ main: "39.3 k", iqr: "[39.3 k, 39.3 k]", at: null });
    expect(cells.env_steps.main).toBe("none");
    expect(cells.selection_steps).toEqual({ main: "899 k", iqr: "[800 k, 950 k]", at: null });
    expect(cells.wall_clock).toBeUndefined();
    expect(firstStageCells({ ...table, first_stage: null }, 10)).toBeNull();
  });

  it("says whether the line is in the totals and how many seeds have one", () => {
    expect(firstStageLabel(table, 10, "both")).toBe("first stage, included above");
    expect(firstStageLabel(table, 10, "second")).toBe("first stage, not included");
    expect(firstStageLabel(table, 12, "both")).toBe("first stage, included above, 10 of 12 seeds");
  });
});

describe("checkpoint rules (limitation L5.2)", () => {
  it("offers the validation rule and names each rule in words", () => {
    expect(SELECTIONS.map((s) => s.id)).toEqual(["last", "training", "validation"]);
    expect(selectionPhrase("last")).toBe("each run's last examined checkpoint");
    expect(selectionPhrase("training")).toBe("the checkpoint chosen on the training track");
    expect(selectionPhrase("validation")).toBe("the checkpoint chosen on the validation roads");
    expect(selectionStepsNote("last")).toBe("");
    expect(selectionStepsNote("validation")).toContain("validation-road drives");
  });
});

describe("the equal schedule (limitation L8.2)", () => {
  it("offers every checkpoint or the same 10, and says how many chances a group had", () => {
    expect(SCHEDULES.map((s) => s.id)).toEqual(["all", "equal"]);
    expect(chancesNote([10, 10, 10])).toBe("10 chances");
    expect(chancesNote([3, 10])).toBe("3 to 10 chances");
    expect(chancesNote([1])).toBe("1 chance");
    expect(chancesNote([])).toBe("");
  });
});

describe("study arms and intervals (limitation L8.3)", () => {
  const study = (id: string, method: string, tag: string, name: string | null): RunSummary => ({
    ...run(id, method, null, tag),
    study: name,
  });
  const runs = [
    study("a", "ga", "s7b-ga-s50", "S7b"),
    study("b", "ga", "s7b-ga-s51", "S7b"),
    study("c", "imitation", "s7b-imitation-s50", "S7b"),
    study("d", "random_network", "baseline-s0", "S7b"),
    study("e", "ga", "x-s0", "S6"),
    study("f", "toy_xor", "t", "S6"),
    study("g", "ga", "y-s0", null),
  ];

  it("names a run's arm as the server does", () => {
    expect(armOfTag("s7b-ga-s50")).toBe("s7b-ga");
    expect(armOfTag("baseline-s3")).toBe("baseline");
    expect(armOfTag("default")).toBe("default");
    expect(armKey(runs[0])).toBe("S7b/ga/s7b-ga");
    expect(armKey(runs[6])).toBeNull();
    expect(isArmGroup("S7b/ga/s7b-ga")).toBe(true);
    expect(isArmGroup("20261226-101010-ga-s7b-ga")).toBe(false);
    expect(armName("S7b/ga/s7b-ga")).toBe("S7b · s7b-ga");
  });

  it("lists the studies with their runs and arms, and ticks a study's exam runs", () => {
    expect(studiesOf(runs)).toEqual([
      { study: "S6", runs: 1, arms: 1 },
      { study: "S7b", runs: 4, arms: 2 },
    ]);
    expect(runsOfStudy(runs, "S7b")).toEqual(["a", "b", "c", "d"]);
    expect(runsOfStudy(runs, "S6")).toEqual(["e"]); // the toy run takes no exam
  });

  it("writes intervals and differences with their signs", () => {
    expect(formatInterval(0.6123, 0.7444)).toBe("95 % [0.612, 0.744]");
    expect(formatDifference({ estimate: 0.1234, low: 0.05, high: 0.2011 })).toBe("+0.123 [+0.050, +0.201]");
    expect(formatDifference({ estimate: -0.1, low: -0.3, high: 0.02 })).toBe("−0.100 [−0.300, +0.020]");
  });
});

describe("the noisy driver's row (limitation L10.1b)", () => {
  it("counts the seeds with a noisy card, and only RL methods have the row", () => {
    expect(noisyNote(group({ method: "ppo", run_ids: ["a", "b", "c"], noisy_units: [4, null, 9] }))).toBe("2 of 3 seeds");
    expect(noisyNote(group({ method: "reinforce", noisy_units: [4, 7] }))).toBe("2 seeds");
    expect(noisyNote(group({ method: "actor_critic", noisy_units: [4] }))).toBe("1 seed");
    expect(noisyNote(group({ method: "ppo", noisy_units: [null] }))).toBe("0 of 1 seeds");
    expect(noisyNote(group({ method: "ga", noisy_units: [null] }))).toBeNull();
  });
});
