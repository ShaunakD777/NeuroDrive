import { describe, expect, it } from "vitest";

import type { RunMetrics, RunSummary } from "../../api/generated";
import {
  runsByTask,
  toyNodeRadius,
  BAR_MAX,
  MAX_GROUPS,
  bandPath,
  barRect,
  colorSlots,
  divergingMix,
  extent,
  formatNumber,
  formatPowerOfTen,
  groupRuns,
  groupsByMethod,
  glowStroke,
  hasLoss,
  listName,
  matchesQuery,
  progressShare,
  spreadLabels,
  taskOf,
  linePath,
  linearScale,
  logScale,
  logTicks,
  lossCurve,
  nearestIndex,
  optimizerLabel,
  shortName,
  thinBandPath,
  thinIndices,
  thinLinePath,
  sweepSeed,
  niceTicks,
  stepDirection,
  tickCount,
  toyRunSummary,
  yAxisMargin,
} from "./charts";

const metrics = (over: Partial<RunMetrics> = {}): RunMetrics => ({
  run_id: "20261025-000000-toy_sine-t",
  unit: [1, 2, 3],
  loss: [0.5, 0.2, 0.1],
  loss_before: [1.0, 0.5, 0.2],
  grad_norm: [[1, 1, 1]],
  diverged: [false, false, false],
  ...over,
});

describe("scales", () => {
  it("maps linearly, including reversed ranges (SVG y grows downwards)", () => {
    const y = linearScale(0, 10, 100, 0);
    expect(y(0)).toBe(100);
    expect(y(10)).toBe(0);
    expect(y(2.5)).toBe(75);
    expect(linearScale(3, 3, 0, 10)(3)).toBe(5);
  });

  it("gives every factor of ten the same distance on a log scale", () => {
    const y = logScale(0.001, 1, 300, 0);
    expect(y(1)).toBeCloseTo(0);
    expect(y(0.001)).toBeCloseTo(300);
    expect(y(0.1) - y(1)).toBeCloseTo(y(0.01) - y(0.1));
  });

  it("finds the extent, skipping nulls and non-finite values", () => {
    expect(extent([3, null, -1, NaN, 2])).toEqual([-1, 3]);
    expect(extent([null])).toEqual([0, 1]);
  });

  it("chooses round linear ticks", () => {
    expect(niceTicks(-3.5, 3.5)).toEqual([-2, 0, 2]);
    expect(niceTicks(-3.5, 3.5, 8)).toEqual([-3, -2, -1, 0, 1, 2, 3]);
    expect(niceTicks(0, 1)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    expect(niceTicks(2, 2)).toEqual([2]);
  });

  it("lists powers of ten that cover the data", () => {
    expect(logTicks(0.0002, 0.3)).toEqual([0.0001, 0.001, 0.01, 0.1, 1]);
    expect(logTicks(0.5, 0.5)).toEqual([0.1, 1]);
  });
});

describe("loss curve", () => {
  it("starts at unit 0 with the untrained loss, then each unit's loss", () => {
    expect(lossCurve(metrics())).toEqual({ unit: [0, 1, 2, 3], loss: [1.0, 0.5, 0.2, 0.1] });
  });

  it("leaves out diverged units", () => {
    const m = metrics({ loss: [0.5, 9.0, null], loss_before: [1.0, 0.5, 9.0], diverged: [false, false, true] });
    expect(lossCurve(m)).toEqual({ unit: [0, 1, 2], loss: [1.0, 0.5, 9.0] });
  });

  it("is empty for a run without metrics", () => {
    expect(lossCurve(metrics({ unit: [], loss: [], loss_before: [], diverged: [] }))).toEqual({
      unit: [],
      loss: [],
    });
  });
});

describe("paths and lookups", () => {
  it("draws a path through the points", () => {
    expect(linePath([0, 10, 20], [5, 6, 7.25])).toBe("M0.0 5.0 L10.0 6.0 L20.0 7.3");
  });

  it("finds the nearest checkpoint", () => {
    const units = [0, 1, 2, 5, 10, 20, 50];
    expect(nearestIndex(units, 0)).toBe(0);
    expect(nearestIndex(units, 7)).toBe(3);
    expect(nearestIndex(units, 8)).toBe(4);
    expect(nearestIndex(units, 999)).toBe(6);
  });
});

describe("colour strengths", () => {
  it("is neutral at the midpoint and full at the class labels", () => {
    expect(divergingMix(0.5, 0, 1)).toEqual({ pole: "mid", percent: 0 });
    expect(divergingMix(1, 0, 1)).toEqual({ pole: "pos", percent: 100 });
    expect(divergingMix(0, 0, 1)).toEqual({ pole: "neg", percent: 100 });
    expect(divergingMix(0.75, 0, 1)).toEqual({ pole: "pos", percent: 50 });
    expect(divergingMix(-3, 0, 1)).toEqual({ pole: "neg", percent: 100 }); // clamped
  });

  it("makes the most-pushed weight bold and an unpushed one faint", () => {
    expect(glowStroke(1)).toEqual({ opacity: 1, width: 4.25 });
    expect(glowStroke(0)).toEqual({ opacity: 0.08, width: 0.75 });
    expect(glowStroke(0.5).opacity).toBeCloseTo(0.54);
    expect(glowStroke(7)).toEqual(glowStroke(1));
  });

  it("knows which way a gradient-descent step moves a weight", () => {
    expect(stepDirection(-0.3)).toBe("pos"); // negative gradient: the weight grows
    expect(stepDirection(0.3)).toBe("neg");
    expect(stepDirection(0)).toBe("mid");
  });

  it("labels log ticks as plain numbers or powers of ten", () => {
    expect(formatPowerOfTen(0.0001)).toBe("1e-4");
    expect(formatPowerOfTen(1e-32)).toBe("1e-32");
    expect(formatPowerOfTen(0.001)).toBe("0.001");
    expect(formatPowerOfTen(10)).toBe("10");
  });

  it("formats numbers compactly", () => {
    expect(formatNumber(0.000218577)).toBe("2.19e-4");
    expect(formatNumber(0.263384)).toBe("0.263");
    expect(formatNumber(1.4575)).toBe("1.46");
    expect(formatNumber(0)).toBe("0");
  });
});

describe("toyRunSummary", () => {
  it("reads the config file format of task 4.6b", () => {
    const config = {
      method: "toy",
      task: "sine",
      seed: 0,
      tag: "default",
      network: {
        layer_sizes: [1, 16, 1],
        hidden_activation: "tanh",
        output_activation: "linear",
      },
      training: {
        epochs: 3000,
        loss: "mse",
        batch_size: null,
        val_fraction: 0,
      },
      optimizer: {
        name: "adam",
        learning_rate: 0.01,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
      },
    };
    expect(toyRunSummary(config)).toEqual({
      task: "sine",
      layerSizes: [1, 16, 1],
      hiddenActivation: "tanh",
      outputActivation: "linear",
      optimizer: "adam",
      learningRate: 0.01,
    });
  });

  it("reads the flat config of Phase 3 toy runs as plain SGD", () => {
    const config = {
      task: "xor",
      layer_sizes: [2, 4, 1],
      hidden_activation: "tanh",
      output_activation: "sigmoid",
      learning_rate: 1.0,
      epochs: 3000,
    };
    expect(toyRunSummary(config)).toMatchObject({
      task: "xor",
      layerSizes: [2, 4, 1],
      optimizer: "sgd",
      learningRate: 1,
    });
  });
});

function run(run_id: string, tag: string, sweep: string | null): RunSummary {
  return {
    run_id,
    method: "toy_sine",
    tag,
    status: "completed",
    started_at: "",
    ended_at: null,
    checkpoints: 1,
    last_unit: 1,
    sweep,
    study: null,
  };
}

describe("compare runs helpers", () => {
  it("colorSlots keeps a group's colour when others come and go", () => {
    const first = colorSlots(["a", "b", "c"], {})!;
    expect(first).toEqual({ a: 0, b: 1, c: 2 });
    const second = colorSlots(["a", "c", "d"], first)!; // b removed, d added
    expect(second).toEqual({ a: 0, c: 2, d: 1 }); // c keeps 2, d takes the free slot 1
  });

  it("colorSlots refuses more groups than colours instead of recycling", () => {
    const ids = Array.from({ length: MAX_GROUPS + 1 }, (_, i) => `g${i}`);
    expect(colorSlots(ids.slice(0, MAX_GROUPS), {})).not.toBeNull();
    expect(colorSlots(ids, {})).toBeNull();
  });

  it("bandPath goes along the upper line and back along the lower one", () => {
    expect(bandPath([0, 10, 20], [5, 6, 7], [1, 2, 3])).toBe(
      "M0.0,1.0L10.0,2.0L20.0,3.0L20.0,7.0L10.0,6.0L0.0,5.0Z",
    );
    expect(bandPath([], [], [])).toBe("");
  });

  it("groupRuns puts a sweep's seeds together, in seed order, at its newest run", () => {
    const sweep = "20261031-120000-toy_sine-adam";
    const runs = [
      run("20261031-120005-toy_sine-adam-s10", "adam-s10", sweep),
      run("20261031-120004-toy_sine-one", "one", null),
      run("20261031-120002-toy_sine-adam-s2", "adam-s2", sweep),
      run("20261031-120001-toy_sine-adam-s0", "adam-s0", sweep),
    ];
    const groups = groupRuns(runs);
    expect(groups.map((g) => g.groupId)).toEqual([
      sweep,
      "20261031-120004-toy_sine-one",
    ]);
    expect(groups[0].runs.map((r) => r.tag)).toEqual([
      "adam-s0",
      "adam-s2",
      "adam-s10",
    ]);
    expect(groups[1].sweep).toBeNull();
  });

  it("shortName drops the time stamp and sweepSeed reads the tag", () => {
    expect(shortName("20261031-120000-toy_sine-adam")).toBe("toy_sine-adam");
    expect(sweepSeed(run("x", "adam-s3", "s"))).toBe(3);
    expect(sweepSeed(run("x", "default", null))).toBeNull();
  });
});

describe("extent on long inputs", () => {
  it("handles 200 000 values (Math.min(...values) would overflow the call stack)", () => {
    const values = Array.from({ length: 200_000 }, (_, i) => (i === 123_456 ? 1e-7 : 1 + (i % 7)));
    expect(extent(values)).toEqual([1e-7, 7]);
  });
});

describe("chart kit (step X1)", () => {
  it("asks for about one tick per 80 px, so a wider chart shows more numbers, not bigger ones", () => {
    // The Brief's example: generations 1..30 in charts 400, 800 and 1600 px wide (128 px of margins).
    expect([272, 672, 1472].map(tickCount)).toEqual([3, 8, 18]);
    expect(niceTicks(1, 30, tickCount(272))).toEqual([10, 20, 30]);
    expect(niceTicks(1, 30, tickCount(672))).toEqual([5, 10, 15, 20, 25, 30]);
    expect(niceTicks(1, 30, tickCount(1472))).toHaveLength(15);
    expect(tickCount(40)).toBe(2); // never fewer than two
  });

  it("caps a bar at 24 px, centred in its span, reaching 3 px below the baseline", () => {
    expect(barRect(100, 140, 60, 160)).toEqual({ x: 108, y: 60, width: BAR_MAX, height: 103, rx: 3 });
    // a narrow span keeps 1 px free on each side
    expect(barRect(100, 110, 60, 160)).toMatchObject({ x: 101, width: 8 });
    // a span already spaced by its caller (gap 0) is filled up to the cap
    expect(barRect(10, 22, 0, 50, 0)).toMatchObject({ x: 10, width: 12, height: 53 });
  });

  it("widens the left margin for long tick labels, e.g. a diverged run's", () => {
    expect(yAxisMargin(["1e-5", "0.1"], 40)).toBe(57);
    expect(yAxisMargin(["1", "1.00e+260"], 56)).toBe(89);
    expect(yAxisMargin(["0", "1"], 56)).toBe(56); // short labels keep the chart's own margin
  });
});

describe("compare and training helpers (step X3)", () => {
  const of = (method: string, run_id: string, tag: string, sweep: string | null): RunSummary => ({
    ...run(run_id, tag, sweep),
    method,
  });

  it("spreadLabels is the Brief's worked example: apart by 14 px and back inside the plot", () => {
    // ends at 100, 105, 290, 295 on a plot from 14 to 300: top down 100, 114, 290, 304; bottom up
    // 304 -> 300, 290 -> 286
    expect(spreadLabels([100, 105, 290, 295], 14, 14, 300)).toEqual([100, 114, 286, 300]);
  });

  it("spreadLabels keeps the input order and lifts a label above the top edge", () => {
    expect(spreadLabels([200, 50, 52], 14, 14, 300)).toEqual([200, 50, 64]);
    expect(spreadLabels([0], 14, 14, 300)).toEqual([14]);
    expect(spreadLabels([], 14, 14, 300)).toEqual([]);
  });

  it("spreadLabels keeps the gaps when the labels cannot all fit", () => {
    expect(spreadLabels([10, 10, 10], 14, 0, 20)).toEqual([10, 24, 38]);
  });

  it("progressShare is d / b, capped at a full bar, and null without a budget", () => {
    expect(progressShare(3, 30)).toBeCloseTo(0.1, 12);
    expect(progressShare(35, 30)).toBe(1);
    expect(progressShare(3, null)).toBeNull();
    expect(progressShare(3, 0)).toBeNull();
  });

  it("taskOf joins imitation and DAgger; hasLoss names the methods with a loss", () => {
    expect(taskOf("dagger")).toBe(taskOf("imitation"));
    expect(taskOf("toy_sine")).not.toBe(taskOf("toy_xor"));
    expect(["toy_xor", "imitation", "dagger"].every(hasLoss)).toBe(true);
    expect(["ga", "random_search", "random_network", "scripted_expert"].some(hasLoss)).toBe(false);
  });

  it("groupsByMethod puts entries under their method in order of the newest entry", () => {
    const groups = groupRuns([
      of("toy_xor", "20261101-000004-toy_xor-a", "a", null),
      of("toy_sine", "20261101-000003-toy_sine-b-s1", "b-s1", "sw"),
      of("toy_xor", "20261101-000002-toy_xor-c", "c", null),
      of("toy_sine", "20261101-000001-toy_sine-b-s0", "b-s0", "sw"),
    ]);
    const methods = groupsByMethod(groups);
    expect(methods.map((m) => m.method)).toEqual(["toy_xor", "toy_sine"]);
    expect(methods[0].groups.map((g) => g.groupId)).toEqual([
      "20261101-000004-toy_xor-a",
      "20261101-000002-toy_xor-c",
    ]);
    expect(methods[1].groups[0].runs).toHaveLength(2);
  });

  it("listName drops the time stamp and the method the heading already names", () => {
    expect(listName("20261121-101112-imitation-s5c-efull", "imitation")).toBe("s5c-efull");
    expect(listName("20261031-130259-toy_sine-s3-sgd-diverged", "toy_sine")).toBe("s3-sgd-diverged");
    expect(listName("20261031-130259-toy_sine", "toy_sine")).toBe("toy_sine");
    expect(listName("sweep-without-stamp", "toy_xor")).toBe("sweep-without-stamp");
  });

  it("matchesQuery looks in the run id, tag and sweep id, in any case", () => {
    const [g] = groupRuns([of("imitation", "20261121-101112-imitation-s5c-efull-s3", "s5c-efull-s3", "sweep-77")]);
    expect(matchesQuery(g, "")).toBe(true);
    expect(matchesQuery(g, "  S5C ")).toBe(true);
    expect(matchesQuery(g, "sweep-77")).toBe(true);
    expect(matchesQuery(g, "dagger")).toBe(false);
  });
});

describe("runsByTask (step X4)", () => {
  it("groups toy runs in course order and keeps the server's order inside a group", () => {
    const r = (id: string, method: string) => ({ run_id: id, method });
    const groups = runsByTask([r("a", "toy_xor"), r("b", "toy_sine"), r("c", "toy_xor"), r("d", "toy_other")]);
    expect(groups.map((g) => g.task)).toEqual(["toy_sine", "toy_xor", "toy_other"]);
    expect(groups[1].runs.map((x) => x.run_id)).toEqual(["a", "c"]);
    expect(runsByTask([])).toEqual([]);
  });
});

describe("toyNodeRadius (step X4)", () => {
  it("is 0.4 of the row spacing between 2.5 and 7", () => {
    expect(toyNodeRadius(208 / 15)).toBeCloseTo(5.547, 3); // the Brief's 1-16-1 example
    expect(toyNodeRadius(208 / 7)).toBe(7); // XOR's 2-8-1: the ceiling
    expect(toyNodeRadius(4)).toBe(2.5); // 64 nodes in a column: the floor
  });
});

describe("long curves and legends (limitation L4.7)", () => {
  it("thinIndices keeps the first, lowest, highest and last point of every pixel column", () => {
    // The worked example: column 0 holds points 0-4, column 1 point 5.
    expect(thinIndices([0, 0.2, 0.4, 0.6, 0.8, 1.5], [3, 1, 4, 1, 5, 9])).toEqual([0, 1, 4, 5]);
    expect(thinIndices([], [])).toEqual([]);
    expect(thinIndices([0, 1, 2], [5, 6, 7])).toEqual([0, 1, 2]); // one point a column: all kept
  });

  it("5,000 epochs on a 500-pixel log axis keep at most 4 points a column, spikes included", () => {
    const n = 5000;
    const x = logScale(1, n + 1, 0, 500);
    const xs = Array.from({ length: n }, (_, u) => x(u + 1));
    const ys = Array.from({ length: n }, (_, u) => 100 + 10 * Math.sin(u / 7) + (u === 4321 ? 80 : 0));
    const keep = thinIndices(xs, ys);
    const columns = new Set(xs.map(Math.floor)).size;
    expect(keep.length).toBeLessThanOrEqual(4 * columns);
    expect(keep.length).toBeLessThan(n / 2);
    expect(keep).toContain(4321); // the spike
    expect(keep[0]).toBe(0);
    expect(keep[keep.length - 1]).toBe(n - 1);
    expect([...keep].sort((a, b) => a - b)).toEqual(keep);
    // In every column the kept points span the same y range as all of them.
    for (const column of [10, 250, 499]) {
      const all = ys.filter((_, i) => Math.floor(xs[i]) === column);
      const kept = keep.filter((i) => Math.floor(xs[i]) === column).map((i) => ys[i]);
      if (all.length === 0) continue;
      expect(Math.min(...kept)).toBe(Math.min(...all));
      expect(Math.max(...kept)).toBe(Math.max(...all));
    }
  });

  it("thinLinePath and thinBandPath draw the kept points", () => {
    const xs = [0, 0.2, 0.4, 0.6, 0.8, 1.5];
    expect(thinLinePath(xs, [3, 1, 4, 1, 5, 9])).toBe(linePath([0, 0.2, 0.8, 1.5], [3, 1, 5, 9]));
    // Both edges' extremes count: the lower edge's lowest (index 2), the upper edge's highest (3).
    const lower = [5, 5, 4, 5, 5, 5];
    const upper = [1, 1, 1, 2, 1, 1];
    expect(thinBandPath(xs, lower, upper)).toBe(
      bandPath([0, 0.4, 0.6, 0.8, 1.5], [5, 4, 5, 5, 5], [1, 1, 2, 1, 1]),
    );
  });

  it("optimizerLabel reads the config file form and the Phase 3 flat form", () => {
    expect(optimizerLabel({ optimizer: { name: "adam", learning_rate: 0.01, beta1: 0.9 } })).toBe("adam η 0.01");
    expect(
      optimizerLabel({ optimizer: { name: "sgd", learning_rate: 0.5, lr_half_life: 500, weight_decay: 0.001 } }),
    ).toBe("sgd η 0.5, half-life 500, λ 0.001");
    expect(optimizerLabel({ optimizer: { name: "rmsprop", learning_rate: 0.0001, weight_decay: 0 } })).toBe(
      "rmsprop η 0.0001",
    );
    expect(optimizerLabel({ task: "sine", learning_rate: 0.05 })).toBe("sgd η 0.05"); // Phase 3
    expect(optimizerLabel({ optimizer: "momentum", learning_rate: 0.1 })).toBe("momentum η 0.1");
    expect(optimizerLabel({ method: "ga" })).toBeNull();
  });
});
