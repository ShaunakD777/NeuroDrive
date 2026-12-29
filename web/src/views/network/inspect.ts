// Pure helpers for the output inspector, the what-if panel and the ray colours. They only sort,
// label and format numbers the server computed (contributions, sensitivities, what-if answers);
// no network maths happens here (ADR-012).

import type {
  DagExplanation,
  DagNetworkTrace,
  ExplanationMessage,
  Explanation,
  FrameMessage,
  GhostPaths,
  MomentMessage,
  NetworkTrace,
  OutputReceipt,
  SelectedCar,
} from "../../api/generated";
import { answersNow } from "../../state/live";
import { type Box, curveBounds, describeSteer, offChart, plotX, plotY } from "./curve";
import { describeThrottle, INPUT_LABELS, num, OUTPUT_LABELS } from "./networkLayout";

/** Words for output `m`'s value: steer 0, throttle 1. */
export function describeOutput(m: number, value: number): string {
  return m === 0 ? describeSteer(value) : describeThrottle(value);
}

/** "Steer = −0.93 → hard left". */
export function outputHeadline(m: number, value: number): string {
  return `${OUTPUT_LABELS[m] ?? `Output ${m + 1}`} = ${num(value)} → ${describeOutput(m, value)}`;
}

export interface ReceiptRow {
  /** Index of the hidden neuron (0-based). */
  index: number;
  label: string;
  contribution: number;
}

/** The receipt's rows, largest |contribution| first; ties keep the neuron order. */
export function rankedReceipt(receipt: OutputReceipt, hiddenLayer: number): ReceiptRow[] {
  return receipt.contributions
    .map((c, index) => ({ index, label: `Hidden ${hiddenLayer}, neuron ${index + 1}`, contribution: c }))
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution) || a.index - b.index);
}

/** Split ranked rows into the `top` shown one by one and the sum of the rest. */
export function topAndRest(rows: ReceiptRow[], top: number): { shown: ReceiptRow[]; rest: number; restCount: number } {
  const shown = rows.slice(0, top);
  const others = rows.slice(top);
  return { shown, rest: others.reduce((s, r) => s + r.contribution, 0), restCount: others.length };
}

/** The largest |value| in a list (at least `floor`, so an all-zero list does not divide by 0). */
export function maxAbs(values: number[], floor = 1e-6): number {
  return values.reduce((m, v) => Math.max(m, Math.abs(v)), floor);
}

/**
 * The scale of the receipt's bars (redesign step N2): the largest size among every contribution,
 * the bias and the sum of the rows not shown one by one, so no bar is longer than its box. Each
 * bar is then its number divided by this scale (display only; every number is Python's).
 */
export function receiptScale(contributions: number[], bias: number, rest: number): number {
  return maxAbs([...contributions, bias, rest]);
}

/** Where a point lands on the activation plot, and where its axes cross. */
export interface PlotPoint {
  /** The point (z, a) in plot units. */
  x: number;
  y: number;
  /** Where z = 0 and a = 0 are drawn. */
  x0: number;
  y0: number;
  /** True when z lies outside the sampled range, so the dot is parked at the plot's edge. */
  off: boolean;
}

/**
 * Place Python's (z, a) on a plot of Python's sampled curve `values` (redesign step N2): the same
 * mapping as the Neuron view's chart (`curve.ts`): z from −5 to 5 across the box's width, and the
 * curve's value range plus 12 % above and below up its height. Nothing is evaluated here; the dot
 * sits on the curve because Python computed both.
 */
export function plotPoint(z: number, a: number, values: number[], box: Box): PlotPoint {
  const bounds = curveBounds(values);
  return {
    x: plotX(z, box),
    y: plotY(a, bounds, box),
    x0: plotX(0, box),
    y0: plotY(0, bounds, box),
    off: offChart(z),
  };
}

/**
 * The sentence that reads a sensitivity: "If Ray +60° rose by 0.1, steer would change by about
 * −0.036 (to the left)". `s` is output `m`'s sensitivity to input `k`.
 */
export function nudgeSentence(m: number, k: number, s: number): string {
  const output = (OUTPUT_LABELS[m] ?? `output ${m + 1}`).toLowerCase();
  const change = 0.1 * s;
  const direction =
    Math.abs(change) < 0.0005
      ? "it would barely move"
      : m === 0
        ? change < 0
          ? "towards the left"
          : "towards the right"
        : change < 0
          ? "towards braking"
          : "towards accelerating";
  return `If ${INPUT_LABELS[k] ?? `input ${k + 1}`} rose by 0.1, ${output} would change by about ${num(change, 3)} (${direction}).`;
}

/**
 * The sensitivities of output `m` to the five rays, for colouring them (null when unavailable).
 * A layered network's `Explanation` or a DAG network's `DagExplanation` (task 9B.5): both carry
 * Python's sensitivity table in the same shape.
 */
export function raySensitivity(explain: Pick<Explanation, "sensitivity"> | null | undefined, m: number | null): number[] | null {
  if (explain === null || explain === undefined || m === null) return null;
  const row = explain.sensitivity[m];
  return row === undefined ? null : row.slice(0, 5);
}

/** Line width for a ray coloured by sensitivity: 1.5 px for none, up to 7 px for the strongest. */
export function rayWidth(s: number, strongest: number): number {
  return 1.5 + 5.5 * Math.min(1, Math.abs(s) / Math.max(strongest, 1e-6));
}

/** The range a what-if slider may take: rays and speed 0..1, heading error −1..1. */
export function sliderRange(k: number): { min: number; max: number } {
  return k === 6 ? { min: -1, max: 1 } : { min: 0, max: 1 };
}

/**
 * The what-if answer to show, or null: only while some input is overridden and the server's answer
 * is about the car and the step on screen (an answer for another moment is never shown). Everything
 * that shows a what-if asks this one function (limitation LV.1).
 */
export function activeWhatIf(
  live: { whatIfResult: ExplanationMessage | null; frame: FrameMessage | null },
  overrides: Record<number, number>,
): ExplanationMessage | null {
  const { whatIfResult: result, frame } = live;
  if (result === null || frame === null || Object.keys(overrides).length === 0) return null;
  return answersNow(result, frame) ? result : null;
}

/** One pass through a network: the values and their explanation, layered or DAG (the other pair is null). */
export interface Decision {
  trace: NetworkTrace | null;
  explain: Explanation | null;
  dagTrace: DagNetworkTrace | null;
  dagExplain: DagExplanation | null;
}

type DecisionMessage = Pick<ExplanationMessage, "trace" | "explain" | "dag_trace" | "dag_explain">;

const decisionOf = (m: DecisionMessage): Decision => ({
  trace: m.trace,
  explain: m.explain,
  dagTrace: m.dag_trace,
  dagExplain: m.dag_explain,
});

const NO_DECISION: Decision = { trace: null, explain: null, dagTrace: null, dagExplain: null };

/**
 * Which decision the network picture shows, and which is the car's own (limitation LV.3, ADR-153).
 * `real` is the car's: at the step being looked back at, else now. `shown` is the what-if answer
 * while one applies (`activeWhatIf`), else the same as `real`. Looking back comes first: a what-if
 * is a question about now. The inspector rail always explains `real`.
 */
export function decisionShown(
  selected: SelectedCar | null,
  moment: MomentMessage | null,
  whatIf: ExplanationMessage | null,
): { shown: Decision; real: Decision; isWhatIf: boolean } {
  const own = moment ?? selected;
  const real = own === null ? NO_DECISION : decisionOf(own);
  if (moment !== null || whatIf === null) return { shown: real, real, isWhatIf: false };
  return { shown: decisionOf(whatIf), real, isWhatIf: true };
}

/**
 * Whether the stored weights are the network of car `car`. They arrive once, right after a car is
 * selected, so for a moment the store still holds the previous car's.
 */
export function isNetworkOf<T extends { car: number }>(network: T | null, car: number): network is T {
  return network !== null && network.car === car;
}

/** The what-if ghost to draw, or null while no what-if answer applies. */
export function activeGhost(
  live: { whatIfResult: ExplanationMessage | null; frame: FrameMessage | null },
  overrides: Record<number, number>,
): GhostPaths | null {
  return activeWhatIf(live, overrides)?.ghost ?? null;
}

/** Distance in metres between where the two held-action paths end (display only). */
export function ghostGap(ghost: GhostPaths): number {
  return Math.hypot(ghost.what_if_end[0] - ghost.real_end[0], ghost.what_if_end[1] - ghost.real_end[1]);
}
