import { describe, expect, it } from "vitest";

import type {
  Explanation,
  ExplanationMessage,
  FrameMessage,
  MomentMessage,
  OutputReceipt,
  SelectedCar,
} from "../../api/generated";
import {
  activeGhost,
  activeWhatIf,
  decisionShown,
  describeOutput,
  isNetworkOf,
  maxAbs,
  nudgeSentence,
  outputHeadline,
  plotPoint,
  rankedReceipt,
  receiptScale,
  raySensitivity,
  rayWidth,
  sliderRange,
  topAndRest,
} from "./inspect";

const receipt: OutputReceipt = {
  output: 0,
  inputs: [0.5, -0.9, 0.2, 0.1],
  contributions: [0.25, -1.8, 0.1, -0.1],
  bias: 0.1,
  z: -1.45,
  value: -0.8957,
};

const explain: Explanation = {
  receipts: [receipt],
  sensitivity: [
    [0.36, -0.36, 0.05, 0, -0.01, 0.2, 0.9],
    [0.01, 0.02, 0.03, 0.04, 0.05, -0.6, 0],
  ],
  contributions: [[receipt.contributions]], // every layer's w × a (api v1.26); only the shape matters here
};

describe("output words", () => {
  it("names the output, its value and its meaning", () => {
    expect(outputHeadline(0, -0.93)).toBe("Steer = −0.93 → hard left");
    expect(outputHeadline(1, 0.4)).toBe("Throttle = 0.40 → accelerating");
    expect(describeOutput(0, 0.01)).toBe("straight");
    expect(describeOutput(1, -0.9)).toBe("hard braking");
  });
});

describe("the receipt", () => {
  it("ranks hidden neurons by the size of their contribution", () => {
    const rows = rankedReceipt(receipt, 2);
    expect(rows.map((r) => r.index)).toEqual([1, 0, 2, 3]); // 0.1 and -0.1 tie: neuron order
    expect(rows[0]).toEqual({ index: 1, label: "Hidden 2, neuron 2", contribution: -1.8 });
  });

  it("shows the top rows and sums the rest", () => {
    const { shown, rest, restCount } = topAndRest(rankedReceipt(receipt, 2), 2);
    expect(shown.map((r) => r.index)).toEqual([1, 0]);
    expect(restCount).toBe(2);
    expect(rest).toBeCloseTo(0); // 0.1 + (-0.1)
    const total = shown.reduce((s, r) => s + r.contribution, 0) + rest + receipt.bias;
    expect(total).toBeCloseTo(receipt.z); // the rows still add up to z
  });
});

describe("sensitivity", () => {
  it("reads a slope as a sentence about a 0.1 nudge", () => {
    expect(nudgeSentence(0, 0, -0.36)).toBe(
      "If Ray +60° rose by 0.1, steer would change by about −0.036 (towards the left).",
    );
    expect(nudgeSentence(1, 5, 0.6)).toBe(
      "If Speed rose by 0.1, throttle would change by about 0.060 (towards accelerating).",
    );
    expect(nudgeSentence(0, 3, 0.001)).toContain("it would barely move");
  });

  it("takes the five ray sensitivities of the chosen output", () => {
    expect(raySensitivity(explain, 0)).toEqual([0.36, -0.36, 0.05, 0, -0.01]);
    expect(raySensitivity(explain, 1)).toEqual([0.01, 0.02, 0.03, 0.04, 0.05]);
    expect(raySensitivity(explain, null)).toBeNull();
    expect(raySensitivity(null, 0)).toBeNull();
  });

  it("scales ray widths by the strongest ray", () => {
    expect(rayWidth(0, 0.36)).toBeCloseTo(1.5);
    expect(rayWidth(-0.36, 0.36)).toBeCloseTo(7);
    expect(rayWidth(0.18, 0.36)).toBeCloseTo(4.25);
    expect(rayWidth(0.5, 0)).toBeCloseTo(7); // no division by zero
    expect(maxAbs([0.1, -0.4, 0.2])).toBe(0.4);
    expect(maxAbs([0, 0])).toBe(1e-6);
  });
});

describe("what-if inputs", () => {
  it("keeps each slider in its input's range", () => {
    expect(sliderRange(0)).toEqual({ min: 0, max: 1 });
    expect(sliderRange(5)).toEqual({ min: 0, max: 1 });
    expect(sliderRange(6)).toEqual({ min: -1, max: 1 });
  });
});

describe("isNetworkOf", () => {
  it("accepts only the selected car's weights, not the previous car's and not none", () => {
    expect(isNetworkOf({ car: 1 }, 1)).toBe(true);
    expect(isNetworkOf({ car: 0 }, 1)).toBe(false);
    expect(isNetworkOf(null, 1)).toBe(false);
  });
});

describe("activeWhatIf and activeGhost", () => {
  const ghost = {
    seconds: 1,
    real_action: [0.1, 0.2],
    what_if_action: [0.5, 0.2],
    real: [
      [0, 0],
      [1, 0],
    ],
    what_if: [
      [0, 0],
      [1, 0.2],
    ],
    real_end: [1, 0, 0],
    what_if_end: [1, 0.2, 0.1],
  };
  const result = { type: "explanation", car: 4, step: 12, ghost } as unknown as ExplanationMessage;
  const frame = (step: number, car: number) => ({ step, selected: { index: car } }) as unknown as FrameMessage;

  it("gives the answer about this car and step while an input is overridden, otherwise nothing", () => {
    expect(activeWhatIf({ whatIfResult: result, frame: frame(12, 4) }, { 0: 0.5 })).toBe(result);
    expect(activeWhatIf({ whatIfResult: result, frame: frame(13, 4) }, { 0: 0.5 })).toBeNull(); // moved on
    expect(activeWhatIf({ whatIfResult: result, frame: frame(12, 5) }, { 0: 0.5 })).toBeNull(); // another car
    expect(activeWhatIf({ whatIfResult: result, frame: frame(12, 4) }, {})).toBeNull(); // nothing asked
  });

  it("shows the ghost for the car and step the answer is about, while an input is overridden", () => {
    expect(activeGhost({ whatIfResult: result, frame: frame(12, 4) }, { 0: 0.5 })).toBe(ghost);
  });

  it("hides it with no override, another step, another car, or no answer", () => {
    expect(activeGhost({ whatIfResult: result, frame: frame(12, 4) }, {})).toBeNull();
    expect(activeGhost({ whatIfResult: result, frame: frame(13, 4) }, { 0: 0.5 })).toBeNull();
    expect(activeGhost({ whatIfResult: result, frame: frame(12, 5) }, { 0: 0.5 })).toBeNull();
    expect(activeGhost({ whatIfResult: null, frame: frame(12, 4) }, { 0: 0.5 })).toBeNull();
    expect(activeGhost({ whatIfResult: result, frame: null }, { 0: 0.5 })).toBeNull();
  });
});

describe("decisionShown (limitation LV.3)", () => {
  // Car 5 of the random networks at step 12: Ray 0° really reads 0.8355, tried at 0.20.
  const made = (steer: number, kind: "layered" | "dag" = "layered") => {
    const part = { steer };
    return kind === "layered"
      ? { trace: part, explain: part, dag_trace: null, dag_explain: null }
      : { trace: null, explain: null, dag_trace: part, dag_explain: part };
  };
  const car = made(0.4917) as unknown as SelectedCar;
  const tried = made(0.341) as unknown as ExplanationMessage;
  const past = made(0.1) as unknown as MomentMessage;

  it("shows the car's own decision while no what-if applies", () => {
    const d = decisionShown(car, null, null);
    expect(d.isWhatIf).toBe(false);
    expect(d.shown).toEqual({ trace: car.trace, explain: car.explain, dagTrace: null, dagExplain: null });
    expect(d.real).toBe(d.shown);
  });

  it("shows the what-if's circles and explanation, and keeps the car's own beside them", () => {
    const d = decisionShown(car, null, tried);
    expect(d.isWhatIf).toBe(true);
    expect(d.shown.trace).toBe(tried.trace);
    expect(d.shown.explain).toBe(tried.explain);
    expect(d.real.trace).toBe(car.trace);
    expect(d.real.explain).toBe(car.explain);
  });

  it("does the same for a DAG network", () => {
    const [own, answer] = [made(0.5, "dag") as unknown as SelectedCar, made(0.2, "dag") as unknown as ExplanationMessage];
    const d = decisionShown(own, null, answer);
    expect([d.shown.dagTrace, d.shown.dagExplain]).toEqual([answer.dag_trace, answer.dag_explain]);
    expect([d.real.dagTrace, d.real.dagExplain]).toEqual([own.dag_trace, own.dag_explain]);
  });

  it("looking back comes first: a what-if is about now", () => {
    const d = decisionShown(car, past, tried);
    expect(d.isWhatIf).toBe(false);
    expect(d.shown.trace).toBe(past.trace);
    expect(d.real.trace).toBe(past.trace);
  });

  it("has nothing to show before the first frame", () => {
    expect(decisionShown(null, null, null).shown.trace).toBeNull();
  });
});

describe("the inspector rail's bars and plot (redesign step N2)", () => {
  // The Brief's example: 8 hidden neurons and a bias of 0.10; z = 0.19.
  const c = [0.3, -0.45, 0.05, 0.2, -0.1, 0.02, 0.08, -0.01];
  const example: OutputReceipt = { output: 0, inputs: [], contributions: c, bias: 0.1, z: 0.19, value: 0.18775 };

  it("shows the six largest, groups the rest, and the rows add up to z", () => {
    const { shown, rest, restCount } = topAndRest(rankedReceipt(example, 2), 6);
    expect(shown.map((r) => r.index + 1)).toEqual([2, 1, 4, 5, 7, 3]);
    expect(restCount).toBe(2);
    expect(rest).toBeCloseTo(0.01, 12);
    const total = shown.reduce((sum, r) => sum + r.contribution, 0) + rest + example.bias;
    expect(total).toBeCloseTo(example.z, 12);
  });

  it("scales the bars by the largest of the contributions, the bias and the rest", () => {
    const s = receiptScale(c, 0.1, 0.01);
    expect(s).toBeCloseTo(0.45, 12);
    expect(-0.45 / s).toBeCloseTo(-1, 12); // neuron 2 fills the left half
    expect(0.3 / s).toBeCloseTo(0.667, 3);
    expect(0.1 / s).toBeCloseTo(0.222, 3);
    // a rest larger than every row sets the scale, so its bar is not cut off
    expect(receiptScale([0.1, -0.2], 0.05, -0.6)).toBeCloseTo(0.6, 12);
  });

  // tanh sampled like Python's GET activations: 201 points from -5 to 5.
  const zs = Array.from({ length: 201 }, (_, i) => -5 + i * 0.05);
  const tanh = zs.map((z) => Math.tanh(z));
  const box = { left: 8, top: 8, width: 134, height: 70 };

  it("puts z = 1, a = tanh(1) where the Brief computed it", () => {
    const p = plotPoint(1, 0.7616, tanh, box);
    expect(p.x).toBeCloseTo(88.4, 6);
    expect(p.y).toBeCloseTo(21.5, 1);
    expect(p.x0).toBeCloseTo(75, 6);
    expect(p.y0).toBeCloseTo(43, 6);
    expect(p.off).toBe(false);
  });

  it("draws larger values higher, and parks a z beyond the samples at the edge", () => {
    expect(plotPoint(2, 0.96, tanh, box).y).toBeLessThan(plotPoint(-2, -0.96, tanh, box).y);
    const far = plotPoint(7.5, 0.9999, tanh, box);
    expect(far.x).toBeCloseTo(box.left + box.width, 6);
    expect(far.off).toBe(true);
  });
});
