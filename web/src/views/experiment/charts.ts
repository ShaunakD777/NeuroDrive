// Pure helpers for the toy lab's charts: scales, paths, ticks and colour strengths. No React and
// no maths about networks here: every number comes from the Python server (ADR-012); this only maps
// numbers to pixels and styles. See docs/ARCHITECTURE.md §8.

import type { RunMetrics, RunSummary } from "../../api/generated";

export type Scale = (value: number) => number;

/** Straight-line map from [d0, d1] to [r0, r1] (a zero-width domain maps to the middle). */
export function linearScale(d0: number, d1: number, r0: number, r1: number): Scale {
  if (d1 === d0) return () => (r0 + r1) / 2;
  const k = (r1 - r0) / (d1 - d0);
  return (v) => r0 + (v - d0) * k;
}

/** Map on a base-10 log scale: equal pixel steps for each factor of 10. Needs d0, d1 > 0. */
export function logScale(d0: number, d1: number, r0: number, r1: number): Scale {
  const inner = linearScale(Math.log10(d0), Math.log10(d1), r0, r1);
  return (v) => inner(Math.log10(Math.max(v, Number.MIN_VALUE)));
}

/** Smallest and largest finite value (null and NaN skipped); [0, 1] when there are none. */
export function extent(values: readonly (number | null)[]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (v === null || !Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return lo <= hi ? [lo, hi] : [0, 1];
}

/** The powers of ten from below `lo` to above `hi`, e.g. 0.0002..0.3 → 0.0001, 0.001, 0.01, 0.1, 1. */
export function logTicks(lo: number, hi: number): number[] {
  const first = Math.floor(Math.log10(lo));
  const last = Math.ceil(Math.log10(hi));
  const ticks: number[] = [];
  for (let p = first; p <= Math.max(last, first + 1); p++) ticks.push(10 ** p);
  return ticks;
}

/**
 * About `count` round tick values covering [lo, hi]: steps of 1, 2 or 5 times a power of ten,
 * e.g. -3.5..3.5 → -4, -2, 0, 2, 4 (only ticks inside [lo, hi] are returned).
 */
export function niceTicks(lo: number, hi: number, count = 5): number[] {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw) ?? 10 * power;
  const ticks: number[] = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) {
    ticks.push(Number(t.toPrecision(12)));
  }
  return ticks;
}

// ---- The chart kit (step X1): charts drawn at their real size ----

/** About one x-axis tick per this many pixels of plot. */
export const TICK_SPACING = 80;

/**
 * How many ticks to ask `niceTicks` for along an axis `plotWidth` px long: k = max(2, ⌊P / 80⌋),
 * so a wide chart shows more numbers instead of bigger ones. Example: P = 272 → 3, 672 → 8, 1472 → 18.
 */
export function tickCount(plotWidth: number): number {
  return Math.max(2, Math.floor(plotWidth / TICK_SPACING));
}

/** The width of one tick character: IBM Plex Mono is 0.6 em wide, at 10.5 px about 6.4 px. */
export const TICK_CHAR_PX = 6.4;

/**
 * The left margin a y-axis needs for its tick labels: 24 px for the turned axis title, 7 px gap,
 * then the longest label at TICK_CHAR_PX per character; never less than `min`. Example: "1e-5" →
 * 24 + 7 + 4 · 6.4 = 56.6 → 57; a diverged run's "1.00e+260" → 89.
 */
export function yAxisMargin(labels: readonly string[], min: number): number {
  const longest = labels.reduce((n, label) => Math.max(n, label.length), 0);
  return Math.max(min, Math.ceil(24 + 7 + longest * TICK_CHAR_PX));
}

/** The widest a bar is drawn, and the radius of its rounded top (DESIGN_SPEC.md §8.2). */
export const BAR_MAX = 24;
export const BAR_RADIUS = 3;

/**
 * A capped bar in the span x0..x1 (px) from `top` down to the baseline `base`: at most BAR_MAX px
 * wide with `gap` px kept free on each side, centred in the span. The rectangle reaches BAR_RADIUS
 * px below the baseline with rounded corners; the chart clips it at the baseline, so the top is
 * round and the base square. Example: span 100..140, top 60, base 160 → x 108, width 24, y 60,
 * height 103, rx 3.
 */
export function barRect(
  x0: number,
  x1: number,
  top: number,
  base: number,
  gap = 1,
): { x: number; y: number; width: number; height: number; rx: number } {
  const width = Math.max(1, Math.min(BAR_MAX, x1 - x0 - 2 * gap));
  return {
    x: x0 + (x1 - x0 - width) / 2,
    y: top,
    width,
    height: Math.max(0, base - top) + BAR_RADIUS,
    rx: BAR_RADIUS,
  };
}

/**
 * The loss curve to draw: unit 0 is the untrained network (its loss is unit 1's `loss_before`),
 * then every unit's loss after its step. Diverged units (null loss) are left out.
 */
export function lossCurve(m: RunMetrics): { unit: number[]; loss: number[] } {
  const unit: number[] = [];
  const loss: number[] = [];
  if (m.unit.length > 0 && m.loss_before[0] !== null) {
    unit.push(0);
    loss.push(m.loss_before[0]);
  }
  m.unit.forEach((u, i) => {
    const l = m.loss[i];
    if (l !== null) {
      unit.push(u);
      loss.push(l);
    }
  });
  return { unit, loss };
}

/** An SVG path through the points (x[i], y[i]): "M x0 y0 L x1 y1 ...". */
export function linePath(xs: readonly number[], ys: readonly number[]): string {
  return xs.map((x, i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)} ${ys[i].toFixed(1)}`).join(" ");
}

/**
 * Which points of a long curve to draw (limitation L4.7): a chart W pixels wide shows at most W
 * distinct x positions, so for every pixel column (x rounded down) only the first and the last
 * point, and for each curve in `yss` its lowest and highest, are kept: at most 2 + 2·(curves)
 * points per column, every spike still drawn, the indices ascending. `xs` are screen x positions
 * in ascending order. Example: xs 0, 0.2, 0.4, 0.6, 0.8, 1.5 with ys 3, 1, 4, 1, 5, 9 keeps 0
 * (first), 1 (lowest), 4 (highest and last) of column 0 and 5 of column 1: 0, 1, 4, 5.
 */
export function thinIndices(xs: readonly number[], ...yss: readonly (readonly number[])[]): number[] {
  const keep: number[] = [];
  let start = 0;
  while (start < xs.length) {
    const column = Math.floor(xs[start]);
    let end = start + 1;
    while (end < xs.length && Math.floor(xs[end]) === column) end++;
    const picks = new Set([start, end - 1]);
    for (const ys of yss) {
      let lo = start;
      let hi = start;
      for (let i = start + 1; i < end; i++) {
        if (ys[i] < ys[lo]) lo = i;
        if (ys[i] > ys[hi]) hi = i;
      }
      picks.add(lo);
      picks.add(hi);
    }
    for (const i of [...picks].sort((a, b) => a - b)) keep.push(i);
    start = end;
  }
  return keep;
}

/** `linePath` of the points `thinIndices` keeps: the same picture from far fewer points. */
export function thinLinePath(xs: readonly number[], ys: readonly number[]): string {
  const keep = thinIndices(xs, ys);
  return linePath(
    keep.map((i) => xs[i]),
    keep.map((i) => ys[i]),
  );
}

/** `bandPath` of the points `thinIndices` keeps of both edges. */
export function thinBandPath(xs: readonly number[], lower: readonly number[], upper: readonly number[]): string {
  const keep = thinIndices(xs, lower, upper);
  return bandPath(
    keep.map((i) => xs[i]),
    keep.map((i) => lower[i]),
    keep.map((i) => upper[i]),
  );
}

/**
 * A run's optimiser and rate as a legend shows them (limitation L4.7), read from its
 * `config.yaml` (`GET /api/runs/{id}`): "adam η 0.01", with ", half-life 500" and ", λ 0.001"
 * when learning-rate decay or weight decay is on (ADR-103). Phase 3 run folders hold the flat
 * form (`optimizer` a name, `learning_rate` beside it; no name means SGD). Null when the config
 * names no rate.
 */
export function optimizerLabel(config: Record<string, unknown>): string | null {
  const section = config.optimizer;
  const fields: Record<string, unknown> =
    section !== null && typeof section === "object"
      ? (section as Record<string, unknown>)
      : { ...config, name: typeof section === "string" ? section : "sgd" };
  const rate = fields.learning_rate;
  if (typeof rate !== "number") return null;
  const name = typeof fields.name === "string" ? fields.name : "sgd";
  // Three significant digits, written out as configs write them (0.0001, not 1.00e-4).
  const plain = (v: number) => String(Number(v.toPrecision(3)));
  let label = `${name} η ${plain(rate)}`;
  if (typeof fields.lr_half_life === "number") label += `, half-life ${plain(fields.lr_half_life)}`;
  if (typeof fields.weight_decay === "number" && fields.weight_decay > 0)
    label += `, λ ${plain(fields.weight_decay)}`;
  return label;
}

/** Index of the entry of ascending `sorted` closest to `value`. */
export function nearestIndex(sorted: readonly number[], value: number): number {
  let lo = 0;
  let hi = sorted.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] <= value) lo = mid;
    else hi = mid;
  }
  return Math.abs(sorted[hi] - value) < Math.abs(sorted[lo] - value) ? hi : lo;
}

export type Pole = "pos" | "neg" | "mid";

/**
 * Diverging colour for a value between `lo` and `hi` (the two class labels, e.g. 0 and 1): the
 * midpoint is neutral, values towards `hi` take the positive hue and towards `lo` the negative
 * hue. `percent` (0..100) is how much of the hue to mix into the neutral; values beyond the ends
 * are clamped.
 */
export function divergingMix(value: number, lo: number, hi: number): { pole: Pole; percent: number } {
  const mid = (lo + hi) / 2;
  const half = (hi - lo) / 2;
  if (half <= 0) return { pole: "mid", percent: 0 };
  const t = Math.max(-1, Math.min(1, (value - mid) / half));
  if (Math.abs(t) < 1e-9) return { pole: "mid", percent: 0 };
  return { pole: t > 0 ? "pos" : "neg", percent: Math.round(Math.abs(t) * 100) };
}

/**
 * How a connection is drawn from its glow g = |dL/dw| / max|dL/dW| (0..1, from the server):
 * faint and thin when learning barely pushes it, bold when it is the most-pushed weight.
 */
export function glowStroke(glow: number): { opacity: number; width: number } {
  const g = Math.max(0, Math.min(1, glow));
  return { opacity: 0.08 + 0.92 * g, width: 0.75 + 3.5 * g };
}

/**
 * Which way the next gradient-descent step moves a weight: the step is −η·dL/dw, so a negative
 * gradient makes the weight grow ("pos") and a positive one makes it shrink ("neg").
 */
export function stepDirection(gradient: number): Pole {
  if (gradient < 0) return "pos";
  if (gradient > 0) return "neg";
  return "mid";
}

/** A log-axis tick label: 10^p written plainly from 0.001 up, as "1e-4" below that. */
export function formatPowerOfTen(t: number): string {
  const p = Math.round(Math.log10(t));
  return p < -3 ? `1e${p}` : formatNumber(t);
}

/** A number in at most 3 significant digits, with an exponent for very small or large ones. */
export function formatNumber(v: number): string {
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a < 1e-3 || a >= 1e5) return v.toExponential(2);
  return Number(v.toPrecision(3)).toString();
}

/** What the toy lab's summary line shows about a run's config. */
export interface ToyRunSummary {
  task: string;
  layerSizes: number[];
  hiddenActivation: string;
  outputActivation: string;
  optimizer: string;
  learningRate: number;
}

/**
 * Read a run's stored config (`GET /api/runs/{id}`) for the summary line. Run folders hold either
 * the config file format of task 4.6b (`network`, `training` and `optimizer` sections, ADR-032)
 * or the flat dictionary of Phase 3 toy runs (always plain SGD). Only reads; computes nothing.
 */
export function toyRunSummary(config: Record<string, unknown>): ToyRunSummary {
  const network = config.network as Record<string, unknown> | undefined;
  const optimizer = config.optimizer as Record<string, unknown> | undefined;
  if (network && optimizer) {
    return {
      task: String(config.task),
      layerSizes: network.layer_sizes as number[],
      hiddenActivation: String(network.hidden_activation),
      outputActivation: String(network.output_activation),
      optimizer: String(optimizer.name),
      learningRate: Number(optimizer.learning_rate),
    };
  }
  return {
    task: String(config.task),
    layerSizes: config.layer_sizes as number[],
    hiddenActivation: String(config.hidden_activation),
    outputActivation: String(config.output_activation),
    optimizer: String(config.optimizer ?? "sgd"),
    learningRate: Number(config.learning_rate),
  };
}

// ---- Toy lab (step X4) ----

/** The toy tasks in the order the course meets them (task 3.6): one input first, then two. */
export const TOY_TASKS = ["toy_line", "toy_sine", "toy_noisy_sine", "toy_xor", "toy_two_spirals"];

/**
 * Toy runs grouped by task for the run picker: the known tasks in course order, then any other
 * toy method by name; inside a group the server's order (newest first) is kept, and empty groups
 * are left out. Example: runs [xor a, sine b, xor c] give [sine: b], [xor: a, c].
 */
export function runsByTask<R extends { method: string }>(runs: readonly R[]): { task: string; runs: R[] }[] {
  const order = (task: string) => {
    const i = TOY_TASKS.indexOf(task);
    return i >= 0 ? i : TOY_TASKS.length;
  };
  const groups = new Map<string, R[]>();
  for (const r of runs) {
    if (!groups.has(r.method)) groups.set(r.method, []);
    groups.get(r.method)!.push(r);
  }
  return [...groups.entries()]
    .sort(([a], [b]) => order(a) - order(b) || a.localeCompare(b))
    .map(([task, list]) => ({ task, runs: list }));
}

/**
 * A toy network's node radius from the row spacing g of its widest layer: r = min(7, max(2.5,
 * 0.4·g)), the Network view's rule (`nodeRadius`) with the toy lab's 7 px nodes as the ceiling.
 * Example: 1-16-1 in a 260 px frame with 26 px free above and below: g = 208 / 15 = 13.87,
 * r = 5.55 (neighbours 2.77 px apart instead of overlapping).
 */
export function toyNodeRadius(gap: number): number {
  return Math.min(7, Math.max(2.5, 0.4 * gap));
}

// ---- Compare runs (task 4.7b, ADR-033) ----

/** How many groups can be compared at once: one per categorical colour slot, never recycled. */
export const MAX_GROUPS = 8;

/**
 * Give each group a colour slot (0 to MAX_GROUPS - 1). A group keeps the slot it had before (the
 * colour follows the group, not its position), new groups take the smallest free slot. Returns
 * null when there are more groups than slots.
 */
export function colorSlots(
  groupIds: readonly string[],
  previous: Readonly<Record<string, number>>,
): Record<string, number> | null {
  if (groupIds.length > MAX_GROUPS) return null;
  const slots: Record<string, number> = {};
  const used = new Set<number>();
  for (const id of groupIds) {
    const slot = previous[id];
    if (slot !== undefined && !used.has(slot)) {
      slots[id] = slot;
      used.add(slot);
    }
  }
  for (const id of groupIds) {
    if (slots[id] !== undefined) continue;
    let slot = 0;
    while (used.has(slot)) slot += 1;
    slots[id] = slot;
    used.add(slot);
  }
  return slots;
}

/**
 * The outline of a band between a lower and an upper line through the same x positions (already
 * in pixels): along the upper line left to right, then back along the lower line, closed.
 */
export function bandPath(
  xs: readonly number[],
  lower: readonly number[],
  upper: readonly number[],
): string {
  if (xs.length === 0) return "";
  const top = xs.map((x, i) => `${x.toFixed(1)},${upper[i].toFixed(1)}`);
  const bottom = xs
    .map((x, i) => `${x.toFixed(1)},${lower[i].toFixed(1)}`)
    .reverse();
  return `M${top.join("L")}L${bottom.join("L")}Z`;
}

/** A run-list entry: a sweep with its runs, or a single run (sweep null). */
export interface RunGroup {
  groupId: string;
  sweep: string | null;
  runs: RunSummary[];
}

/**
 * Group the run list (newest first) by sweep: every sweep becomes one entry holding its runs in
 * seed order, at the place of its newest run; a run without a sweep is an entry of its own.
 */
export function groupRuns(runs: readonly RunSummary[]): RunGroup[] {
  const groups: RunGroup[] = [];
  const bySweep = new Map<string, RunGroup>();
  for (const run of runs) {
    const sweep = run.sweep ?? null;
    if (sweep === null) {
      groups.push({ groupId: run.run_id, sweep: null, runs: [run] });
      continue;
    }
    let group = bySweep.get(sweep);
    if (!group) {
      group = { groupId: sweep, sweep, runs: [] };
      bySweep.set(sweep, group);
      groups.push(group);
    }
    group.runs.push(run);
  }
  for (const g of groups)
    g.runs.sort((a, b) => (sweepSeed(a) ?? 0) - (sweepSeed(b) ?? 0));
  return groups;
}

/** The seed of a sweep run, read from its tag `<tag>-s<seed>` (null if the tag has no suffix). */
export function sweepSeed(run: RunSummary): number | null {
  const match = /-s(\d+)$/.exec(run.tag);
  return match ? Number(match[1]) : null;
}

/** A short name for a run or sweep id: without the leading `YYYYMMDD-HHMMSS-` time stamp. */
export function shortName(id: string): string {
  return id.replace(/^\d{8}-\d{6}-/, "");
}

// ---- Compare and Training (step X3) ----

/**
 * The task a run's loss belongs to: runs of one task may share a loss chart, runs of two may
 * not. Imitation and DAgger are one task (the cloning loss on demonstration data, Study S5c);
 * every toy task and every other method is its own.
 */
export function taskOf(method: string): string {
  return method === "dagger" ? "imitation" : method;
}

/** Whether a method's runs write a loss after each epoch (the only runs `GET runs/compare` draws). */
export function hasLoss(method: string): boolean {
  return method.startsWith("toy_") || method === "imitation" || method === "dagger";
}

/** The run-list entries of one method, under that method's heading. */
export interface MethodGroups {
  method: string;
  groups: RunGroup[];
}

/** The entries of `groupRuns` under their method, methods in order of their newest entry. */
export function groupsByMethod(groups: readonly RunGroup[]): MethodGroups[] {
  const out: MethodGroups[] = [];
  const byMethod = new Map<string, MethodGroups>();
  for (const g of groups) {
    const method = g.runs[0]?.method ?? "";
    let entry = byMethod.get(method);
    if (!entry) {
      entry = { method, groups: [] };
      byMethod.set(method, entry);
      out.push(entry);
    }
    entry.groups.push(g);
  }
  return out;
}

/** Whether a run-list entry matches a search: q is empty, or in a run's id, tag or sweep id (any case). */
export function matchesQuery(group: RunGroup, query: string): boolean {
  const q = query.trim().toLowerCase();
  if (q === "") return true;
  return group.runs.some((r) =>
    [r.run_id, r.tag, r.sweep ?? ""].some((text) => text.toLowerCase().includes(q)),
  );
}

/** How full a progress bar is: p = min(1, d / b) for d units done of a budget b; null without a budget. */
export function progressShare(done: number, budget: number | null): number | null {
  if (budget === null || budget <= 0) return null;
  return Math.min(1, Math.max(0, done / budget));
}

/**
 * Heights for end-of-line labels: at least `gap` px apart and inside [top, bottom]. Sorted top to
 * bottom; first pass y_i ← max(y_i, y_{i−1} + gap) pushes overlapping labels down, second pass
 * y_n ← min(y_n, bottom), y_i ← min(y_i, y_{i+1} − gap) pushes them back up from the bottom.
 * Labels that cannot all fit keep the first pass's order and gaps. Returns the heights in the
 * order of the input.
 */
export function spreadLabels(ys: readonly number[], gap: number, top: number, bottom: number): number[] {
  const order = ys.map((y, i) => ({ y: Math.max(top, y), i })).sort((a, b) => a.y - b.y);
  for (let k = 1; k < order.length; k++) order[k].y = Math.max(order[k].y, order[k - 1].y + gap);
  if ((order.length - 1) * gap <= bottom - top) {
    for (let k = order.length - 1; k >= 0; k--) {
      const limit = k === order.length - 1 ? bottom : order[k + 1].y - gap;
      order[k].y = Math.min(order[k].y, limit);
    }
  }
  const out = new Array<number>(ys.length);
  for (const o of order) out[o.i] = o.y;
  return out;
}

/**
 * A run-list entry's name under its method heading: the id without its time stamp and without
 * the method, which the heading already says ("…-imitation-s5c-efull" → "s5c-efull").
 */
export function listName(groupId: string, method: string): string {
  const name = shortName(groupId);
  return name.startsWith(`${method}-`) && name.length > method.length + 1 ? name.slice(method.length + 1) : name;
}
