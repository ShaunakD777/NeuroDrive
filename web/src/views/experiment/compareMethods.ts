// Pure helpers for "Compare methods" (task 8.1, ADR-069): which runs are listed, the names of the
// exam numbers and budget currencies, the budget axis and the step paths. Every statistic (the
// step-hold curves, medians, quartiles, the checkpoint selection) comes from the server
// (`POST /api/compare`, `experiment/compare.py`); this file only maps numbers to pixels and words.

import type {
  BudgetTable,
  ExamStat,
  GroupDifference,
  MethodCompareGroup,
  MethodCompareRequest,
  MethodCompareResponse,
  NativePanel,
  RunSummary,
} from "../../api/generated";
import type { RunGroup } from "./charts";
import { formatNumber } from "./charts";
import { isRlMethod, methodLabel } from "./runSummary";

export type ExamMetric = MethodCompareRequest["metric"];
export type Budget = MethodCompareRequest["budget"];
export type Selection = MethodCompareRequest["selection"];
export type Schedule = MethodCompareRequest["schedule"];
export type Grouping = MethodCompareRequest["group_by"];
export type Stages = MethodCompareRequest["stages"];

/** Whose cost a hybrid's budgets count (limitation L11.5, ADR-139, api v1.49). */
export const STAGES: { id: Stages; label: string; hint: string }[] = [
  {
    id: "both",
    label: "Both stages",
    hint: "A hybrid's budgets include what its first stage spent before handing its network over: the run it was fine-tuned from, or the trained network that taught a student",
  },
  { id: "second", label: "Second stage only", hint: "Each run's own part, as its metrics lines record it" },
];

/** How the ticked runs are grouped (limitation L8.3, ADR-130, api v1.46). */
export const GROUPINGS: { id: Grouping; label: string; hint: string }[] = [
  { id: "sweep", label: "Sweeps", hint: "Each sweep (or single run) is a group" },
  {
    id: "arm",
    label: "Study arms",
    hint: "The runs of a study are grouped by arm, their tag without the seed, even across sweeps; other runs keep their sweep",
  },
];

/** At most this many runs go into one comparison (the server's limit). */
export const MAX_COMPARE_RUNS = 100;

/** A run's arm: its tag without a trailing `-s<seed>` (`s7b-ga-s50` → `s7b-ga`), as the server. */
export function armOfTag(tag: string): string {
  const match = /^(.+)-s(\d+)$/.exec(tag);
  return match ? match[1] : tag;
}

/** The group a run joins when grouped by study arm, or null for a run without a study. */
export function armKey(run: Pick<RunSummary, "study" | "method" | "tag">): string | null {
  return run.study ? `${run.study}/${run.method}/${armOfTag(run.tag)}` : null;
}

/** Whether a group id is a study arm's (`<study>/<method>/<arm>`). */
export function isArmGroup(groupId: string): boolean {
  return /^[^/]+\/[^/]+\/.+$/.test(groupId);
}

/** A study arm's name for the table: `S7b · s7b-ga`; any other id unchanged. */
export function armName(groupId: string): string {
  if (!isArmGroup(groupId)) return groupId;
  const [study, , ...arm] = groupId.split("/");
  return `${study} · ${arm.join("/")}`;
}

/** The studies of the runs that take the exam, by name, with how many runs and arms each has. */
export function studiesOf(runs: readonly RunSummary[]): { study: string; runs: number; arms: number }[] {
  const found = new Map<string, { runs: number; arms: Set<string> }>();
  for (const r of runs) {
    if (!r.study || !takesExam(r.method)) continue;
    const entry = found.get(r.study) ?? { runs: 0, arms: new Set<string>() };
    entry.runs += 1;
    if (!isBaseline(r.method)) entry.arms.add(armKey(r)!);
    found.set(r.study, entry);
  }
  return [...found.entries()]
    .sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }))
    .map(([study, e]) => ({ study, runs: e.runs, arms: e.arms.size }));
}

/** The ids of a study's runs that take the exam. */
export function runsOfStudy(runs: readonly RunSummary[], study: string): string[] {
  return runs.filter((r) => r.study === study && takesExam(r.method)).map((r) => r.run_id);
}

/** A 95 % interval as the table shows it: `95 % [0.612, 0.744]`. */
export function formatInterval(low: number, high: number): string {
  return `95 % [${formatShare(low)}, ${formatShare(high)}]`;
}

/** A difference with its sign and interval: `+0.123 [0.050, 0.201]`. */
export function formatDifference(d: Pick<GroupDifference, "estimate" | "low" | "high">): string {
  const sign = d.estimate > 0 ? "+" : d.estimate < 0 ? "−" : "±";
  return `${sign}${formatShare(Math.abs(d.estimate))} [${formatSigned(d.low)}, ${formatSigned(d.high)}]`;
}

function formatSigned(v: number): string {
  return `${v < 0 ? "−" : v > 0 ? "+" : ""}${formatShare(Math.abs(v))}`;
}

/** The difference of a group from the answer's reference (undefined for the reference itself). */
export function differenceOf(data: MethodCompareResponse, groupId: string): GroupDifference | undefined {
  return data.differences.find((d) => d.group_id === groupId);
}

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
  {
    // limitation L5.2, ADR-109 (api v1.37): needs `nd validate --run <id>` for every run
    id: "validation",
    label: "Chosen on validation roads",
    hint: "Each run's checkpoint with the highest average progress V on the 8 validation roads, then the earliest; the runs need nd validate first",
  },
];

/** The checkpoint a rule puts in the table, in words for captions. */
/** Which checkpoints a rule picks from (limitation L8.2, ADR-129, api v1.45). */
export const SCHEDULES: { id: Schedule; label: string; hint: string }[] = [
  { id: "all", label: "Every examined checkpoint", hint: "A method examined more often has more chances to be picked" },
  {
    id: "equal",
    label: "The same 10 for every method",
    hint: "Each run is read at 10 of its examined checkpoints, spread evenly on a log scale over its own run (unit 0 never counts)",
  },
];

/** "10 chances", or "3 to 10 chances" when a group's runs differ; null for a group of baselines. */
export function chancesNote(chances: number[]): string {
  if (chances.length === 0) return "";
  const lo = Math.min(...chances);
  const hi = Math.max(...chances);
  const n = lo === hi ? `${lo}` : `${lo} to ${hi}`;
  return `${n} chance${hi === 1 ? "" : "s"}`;
}

export function selectionPhrase(selection: Selection): string {
  if (selection === "training") return "the checkpoint chosen on the training track";
  if (selection === "validation") return "the checkpoint chosen on the validation roads";
  return "each run's last examined checkpoint";
}

/** What the selection steps of a rule are, for the budget table's caption ("" for `last`). */
export function selectionStepsNote(selection: Selection): string {
  if (selection === "training") return "; selection steps are the training-track exam drives read to choose the checkpoint";
  if (selection === "validation") return "; selection steps are the validation-road drives read to choose the checkpoint";
  return "";
}

// Made only by name: two_neurons, the braking driver of study S1c (ADR-100), and the racing experts (ADR-112).
const BASELINES = [
  "random_network",
  "hand_neuron",
  "scripted_expert",
  "two_neurons",
  "racing_expert",
  "racing_expert_full",
];

/**
 * The noisy driver's row of a group (limitation L10.1b, ADR-134): how many of its seeds have a
 * noisy card at the checkpoint the rule chose, e.g. "3 of 5 seeds". Null for a method without
 * a noisy driver (only REINFORCE, the actor-critic and PPO have one).
 */
export function noisyNote(group: Pick<MethodCompareGroup, "method" | "noisy_units">): string | null {
  if (!isRlMethod(group.method)) return null;
  const have = group.noisy_units.filter((u) => u !== null).length;
  const all = group.noisy_units.length;
  return have === all ? `${all} seed${all === 1 ? "" : "s"}` : `${have} of ${all} seeds`;
}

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
    return `${name}: its runs never stood at one shared budget (examined at too few checkpoints, or hybrids whose first stages cost different amounts), so it has a table row but no curve.`;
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
          ? panel.method === "es"
            ? "best centre's fitness so far"
            : "best fitness so far"
          : panel.metric === "mean_return"
            ? "mean return per update"
            : panel.metric.replaceAll("_", " ");
  const formula = panel.formula ? ` (${panel.formula.replaceAll("_", " ")} formula)` : "";
  return `${methodLabel(panel.method)}: ${metric}${formula}`;
}

/** The unit a method counts its training in, for a native panel's x-axis. */
export function unitName(method: string): string {
  if (method === "imitation") return "epoch";
  if (method === "dagger") return "round";
  if (method === "ga" || method === "es" || method === "neat") return "generation";
  if (isRlMethod(method)) return "update";
  return "unit";
}

// ── the budget table (task 8.2, ADR-070) ──────────────────────────────────────────────────────

/** The budget table's columns: every currency, in the order of the ledger (ARCHITECTURE §6.12). */
export const BUDGET_COLUMNS: { id: Budget; head: string; hint: string }[] = [
  { id: "env_steps", head: "Env. steps", hint: "Car-steps the method's own networks drove while training" },
  { id: "demo_frames", head: "Demo frames", hint: "Frames the teacher drove and labelled, counted once when the dataset is read" },
  { id: "teacher_queries", head: "Teacher queries", hint: "Labels the teacher gave on states the method's network reached" },
  { id: "wall_clock", head: "Training time", hint: "Seconds spent training; exams and the database left out" },
  { id: "unit", head: "Units", hint: "Epochs, rounds or generations" },
];

/** Seconds in few characters: 0 s, 8.4 s, 50 s, 4.3 min, 1.2 h. */
export function formatDuration(s: number): string {
  if (s === 0) return "0 s";
  if (s < 10) return `${s.toFixed(1)} s`;
  if (s < 120) return `${s.toFixed(0)} s`;
  if (s < 7200) return `${trim(s / 60)} min`;
  return `${trim(s / 3600)} h`;
}

/** One value of a currency: a duration for training time, a budget otherwise. */
export function formatSpent(v: number, currency: Budget): string {
  return currency === "wall_clock" ? formatDuration(v) : formatBudget(Math.round(v * 10) / 10);
}

/** What one cell of the budget table shows. */
export interface BudgetCell {
  main: string; // the median, or "none"
  iqr: string | null; // "[Q1, Q3]" with more than one seed
  at: string | null; // the median at the reported checkpoint, where it differs from the whole run's
}

function cellOf(stat: ExamStat, currency: Budget, seeds: number): Pick<BudgetCell, "main" | "iqr"> {
  return {
    main: formatSpent(stat.median, currency),
    iqr: seeds > 1 ? `[${formatSpent(stat.q1, currency)}, ${formatSpent(stat.q3, currency)}]` : null,
  };
}

/**
 * A currency's cell: the whole run's median [Q1, Q3] and, under it, the median at the reported
 * checkpoint when that differs; "none" when no seed spent the currency at all.
 */
export function budgetCell(table: BudgetTable, currency: Budget, seeds: number): BudgetCell {
  if (table.unspent.includes(currency)) return { main: "none", iqr: null, at: null };
  const run = table.run[currency];
  const at = table.checkpoint[currency].median;
  return {
    ...cellOf(run, currency, seeds),
    at: at === run.median ? null : `at checkpoint ${formatSpent(at, currency)}`,
  };
}

/** The first stage's currencies (limitation L11.5): the run records no time for it. */
export const FIRST_STAGE_CURRENCIES = ["env_steps", "demo_frames", "teacher_queries"] as const;

/**
 * The cells of a group's first-stage line in the budget table (limitation L11.5), by currency
 * plus `selection_steps`; null when no seed has a first stage. Training time and units are not
 * first-stage costs the run records, so they have no cell.
 */
export function firstStageCells(table: BudgetTable, seeds: number): Record<string, BudgetCell> | null {
  const first = table.first_stage;
  if (!first) return null;
  const cells: Record<string, BudgetCell> = {};
  for (const c of FIRST_STAGE_CURRENCIES) {
    const s = first[c];
    cells[c] = s.median === 0 && s.q3 === 0 ? { main: "none", iqr: null, at: null } : { ...cellOf(s, c, seeds), at: null };
  }
  const sel = first.selection_steps;
  cells.selection_steps = sel.median === 0 && sel.q3 === 0 ? { main: "0", iqr: null, at: null } : { ...cellOf(sel, "env_steps", seeds), at: null };
  return cells;
}

/** The first-stage line's label: whether it is in the totals above, and how many seeds have one. */
export function firstStageLabel(table: BudgetTable, seeds: number, stages: Stages): string {
  const runs = table.first_stage?.runs ?? 0;
  const some = runs < seeds ? `, ${runs} of ${seeds} seeds` : "";
  return `first stage, ${stages === "both" ? "included above" : "not included"}${some}`;
}

/** The selection-steps cell, or null when nothing was chosen (the last rule, a baseline). */
export function selectionCell(table: BudgetTable, seeds: number): BudgetCell | null {
  const sel = table.selection_steps;
  if (!sel) return null;
  if (sel.q3 === 0 && sel.median === 0) return { main: "0", iqr: null, at: null };
  return { ...cellOf(sel, "env_steps", seeds), at: null };
}
