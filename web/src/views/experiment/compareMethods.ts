// Pure helpers for "Compare methods" (task 8.1, ADR-069): which runs are listed, the names of the
// exam numbers and budget currencies, the budget axis and the step paths. Every statistic (the
// step-hold curves, medians, quartiles, the checkpoint selection) comes from the server
// (`POST /api/compare`, `experiment/compare.py`); this file only maps numbers to pixels and words.

import type { MethodCompareGroup, MethodCompareRequest, NativePanel } from "../../api/generated";
import type { RunGroup } from "./charts";
import { formatNumber } from "./charts";
import { methodLabel } from "./runSummary";

export type ExamMetric = MethodCompareRequest["metric"];
export type Budget = MethodCompareRequest["budget"];
export type Selection = MethodCompareRequest["selection"];

/** The exam numbers, in table order. Every one is a share from 0 to 1. */
export const EXAM_METRICS: { id: ExamMetric; label: string; head: string; lowerIsBetter?: boolean }[] = [
  { id: "training_completion", label: "training-track completion rate", head: "Training laps" },
  { id: "training_progress", label: "training-track median progress", head: "Training progress" },
  { id: "heldout_completion", label: "held-out completion rate", head: "Held-out laps" },
  { id: "heldout_progress", label: "held-out median progress", head: "Held-out progress" },
  { id: "heldout_crash", label: "held-out crash rate", head: "Held-out crashes", lowerIsBetter: true },
];

/** The budget currencies (what a method spends to learn), as the x-axis offers them. */
export const BUDGETS: { id: Budget; label: string; axis: string }[] = [
  { id: "env_steps", label: "environment steps", axis: "environment steps" },
  { id: "demo_frames", label: "demonstration frames", axis: "demonstration frames" },
  { id: "teacher_queries", label: "teacher queries", axis: "teacher queries" },
  { id: "wall_clock", label: "training time", axis: "training time (s, exams left out)" },
  { id: "unit", label: "units", axis: "units (epochs, rounds, generations, …)" },
];

export const SELECTIONS: { id: Selection; label: string; hint: string }[] = [
  { id: "last", label: "Last checkpoint", hint: "Each run's last examined checkpoint" },
  {
    id: "training",
    label: "Chosen on the training track",
    hint: "Each run's checkpoint with the highest training completion, then training progress, then the earliest; no held-out number is read",
  },
];

const BASELINES = ["random_network", "hand_neuron", "scripted_expert"];

/** Whether a method's runs take the Driving Exam (every driving method; toy runs do not). */
export function takesExam(method: string): boolean {
  return !method.startsWith("toy_");
}

/** Whether a method is a fixed baseline (no training, one exam card at unit 0). */
export function isBaseline(method: string): boolean {
  return BASELINES.includes(method);
}

/**
 * The baselines ticked when the tool opens (protocol §2.6: baselines are always shown): the
 * newest entry of each baseline method. `groups` are newest first, as `groupRuns` gives them.
 */
export function defaultBaselines(groups: readonly RunGroup[]): string[] {
  const ids: string[] = [];
  for (const method of BASELINES) {
    const newest = groups.find((g) => g.runs[0]?.method === method);
    if (newest) ids.push(...newest.runs.map((r) => r.run_id));
  }
  return ids;
}

/** A budget axis that holds 0: position t = log₁₀(1 + x), so 0 sits at the left edge. */
export function budgetPosition(x: number): number {
  return Math.log10(1 + Math.max(0, x));
}

/** The inverse of `budgetPosition`: x = 10^t − 1. */
export function budgetAt(t: number): number {
  return 10 ** t - 1;
}

/** Ticks for a budget axis up to `max`: 0 and the powers of ten up to it, at most `count` of them. */
export function budgetTicks(max: number, count = 7): number[] {
  const powers: number[] = [];
  for (let p = 0; 10 ** p <= Math.max(max, 1) * 1.000001; p++) powers.push(10 ** p);
  const step = Math.max(1, Math.ceil(powers.length / (count - 1)));
  const kept = powers.filter((_, i) => (powers.length - 1 - i) % step === 0);
  return [0, ...kept];
}

/** A budget in few characters: 0, 950, 39 k, 1.2 M, 40 M. */
export function formatBudget(v: number): string {
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e6) return `${trim(v / 1e6)} M`;
  if (a >= 1e4) return `${trim(v / 1e3)} k`;
  return formatNumber(v);
}

function trim(v: number): string {
  return Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1).replace(/\.0$/, "") : v.toFixed(2).replace(/\.?0+$/, "");
}

/** An exam share with three decimals (the studies' convention). */
export function formatShare(v: number): string {
  return v.toFixed(3);
}

/**
 * The SVG path of a step-hold line through points already in pixels: level from each point to
 * the next x, then up or down to the next value ("what the run had examined by then").
 */
export function stepPath(xs: readonly number[], ys: readonly number[]): string {
  if (xs.length === 0) return "";
  let d = `M${xs[0].toFixed(1)},${ys[0].toFixed(1)}`;
  for (let i = 1; i < xs.length; i++) d += `H${xs[i].toFixed(1)}V${ys[i].toFixed(1)}`;
  return d;
}

/** The outline of a step-hold band between `lower` and `upper` (pixels), closed. */
export function stepBandPath(xs: readonly number[], lower: readonly number[], upper: readonly number[]): string {
  if (xs.length === 0) return "";
  let d = `M${xs[0].toFixed(1)},${upper[0].toFixed(1)}`;
  for (let i = 1; i < xs.length; i++) d += `H${xs[i].toFixed(1)}V${upper[i].toFixed(1)}`;
  // Back along the lower step line: at (x_i, lower_i) go up or down to lower_{i−1}, then left.
  d += `V${lower[xs.length - 1].toFixed(1)}`;
  for (let i = xs.length - 1; i > 0; i--) d += `V${lower[i - 1].toFixed(1)}H${xs[i - 1].toFixed(1)}`;
  return `${d}Z`;
}

/** The index of the last x at or before `x` in increasing `xs` (−1 when `x` is before the first). */
export function heldIndex(xs: readonly number[], x: number): number {
  let lo = -1;
  let hi = xs.length - 1;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi + 1) / 2);
    if (xs[mid] <= x) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/**
 * Why a group has no proper curve on this budget axis, or null when it has one: a currency the
 * method does not spend (the server's `flat`), or seeds never all examined at one budget.
 */
export function curveNote(group: MethodCompareGroup, budget: Budget): string | null {
  if (group.baseline) return null;
  const name = methodLabel(group.method);
  const currency = BUDGETS.find((b) => b.id === budget)!.label;
  if (group.flat)
    return `${name} spends no ${currency}: its whole curve is one point at 0 (its final score). Try another currency.`;
  if (group.curve_x.length === 0)
    return `${name}: its runs were examined at too few checkpoints to share a budget, so it has a table row but no curve.`;
  return null;
}

/** The heading of a native panel: the method, its own metric and, for fitness, the formula. */
export function nativeTitle(panel: NativePanel): string {
  const metric =
    panel.metric === "val_loss"
      ? "validation loss"
      : panel.metric === "loss"
        ? "training loss"
        : panel.metric === "best_fitness"
          ? "best fitness so far"
          : panel.metric.replaceAll("_", " ");
  const formula = panel.formula ? ` (${panel.formula.replaceAll("_", " ")} formula)` : "";
  return `${methodLabel(panel.method)}: ${metric}${formula}`;
}

/** The unit a method counts its training in, for a native panel's x-axis. */
export function unitName(method: string): string {
  if (method === "imitation") return "epoch";
  if (method === "dagger") return "round";
  if (method === "ga") return "generation";
  return "unit";
}
