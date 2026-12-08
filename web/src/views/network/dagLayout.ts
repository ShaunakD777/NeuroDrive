// Pure helpers for drawing a DAG network (a NEAT checkpoint, task 9B.5, ADR-081): where its nodes
// go, how its wires are named, styled and ranked. No React and no network maths here: Python sends
// every number (the depths, the weights, the values, what each wire carries); this only maps them
// to columns, pixels and words. The layered diagram's helpers (networkLayout.ts) are reused.

import type { DagCheckpointDiff, DagNetworkMessage } from "../../api/generated";
import { changeStroke } from "./diff";
import {
  DIAGRAM_FRAME,
  type DiagramFrame,
  edgePath,
  edgeOpacity,
  edgeWidth,
  flowStroke,
  INPUT_LABELS,
  layoutDiagram,
  nodeRadius,
  num,
  OUTPUT_LABELS,
  type Point,
  sharedGap,
  signOf,
  type Sign,
} from "./networkLayout";

export type DagNodeKind = "input" | "hidden" | "output";

/** One node of the drawing: its id, its slot in `node_ids` (and in the trace), where it sits. */
export interface DagNode {
  id: number;
  slot: number;
  kind: DagNodeKind;
  depth: number;
  /** Column 0 = the inputs, the last column = the outputs; a hidden node's column is its depth. */
  column: number;
  /** Position within its column, from the top. */
  row: number;
  x: number;
  y: number;
  r: number;
}

/** One wire: its position `index` in the message's lists, its ends, weight, key and curve. */
export interface DagWire {
  index: number;
  source: number;
  target: number;
  weight: number;
  key: string;
  d: string;
}

export interface DagLayout {
  nodes: DagNode[];
  byId: Map<number, DagNode>;
  /** The node ids of each column, top to bottom. */
  columns: number[][];
  wires: DagWire[];
  gap: number;
}

/**
 * The smallest spacing between two hidden neurons of one column. A DAG's depth columns hold few
 * neurons, so they need not squeeze to the inputs' 30 units; 48 leaves room for each neuron's id
 * above its circle. A full column still fits the usable height.
 */
export const DAG_HIDDEN_GAP_MIN = 48;

/** What a node id stands for, by the genome's convention: inputs, then outputs, then hidden. */
export function dagKind(id: number, nInputs: number, nOutputs: number): DagNodeKind {
  if (id < nInputs) return "input";
  if (id < nInputs + nOutputs) return "output";
  return "hidden";
}

/** The key of the wire from `source` to `target` (a network holds at most one per pair). */
export const wireKey = (source: number, target: number): string => `${source}-${target}`;

/**
 * The column of every node: inputs 0, a hidden node its depth, the outputs all in the last
 * column C = max(the largest output depth, 1 + the largest hidden depth), so they line up on the
 * right as in the layered diagram. Example: hidden node 13 at depth 1, outputs at depths 1 and 2
 * → columns 0, 1 and 2; with no hidden node C = 1 (the 7 → 2 picture).
 */
export function dagColumnOf(msg: DagNetworkMessage): { column: Map<number, number>; last: number } {
  let outputDepth = 1;
  let hiddenDepth = 0;
  msg.node_ids.forEach((id, k) => {
    const kind = dagKind(id, msg.n_inputs, msg.n_outputs);
    const d = msg.depths[k] ?? 0;
    if (kind === "output") outputDepth = Math.max(outputDepth, d);
    if (kind === "hidden") hiddenDepth = Math.max(hiddenDepth, d);
  });
  const last = Math.max(outputDepth, hiddenDepth + 1);
  const column = new Map<number, number>();
  msg.node_ids.forEach((id, k) => {
    const kind = dagKind(id, msg.n_inputs, msg.n_outputs);
    column.set(id, kind === "input" ? 0 : kind === "output" ? last : (msg.depths[k] ?? 1));
  });
  return { column, last };
}

/**
 * Where every node goes (D2A). Columns are spread and spaced exactly like the layered diagram's
 * layers (`layoutDiagram` with the column sizes). The inputs keep their order, the outputs too;
 * a hidden column is sorted by the barycentre of each node's sources: the mean height y of the
 * nodes feeding it (already placed, since every source sits in an earlier column), ties by id; a
 * node fed by nothing sorts at the column's middle. Example: node 13 fed by inputs 0 and 2 (mean
 * row 1) goes above node 17 fed by input 5.
 */
export function layoutDag(msg: DagNetworkMessage, frame: DiagramFrame = DIAGRAM_FRAME): DagLayout {
  const { column, last } = dagColumnOf(msg);
  const ids: number[][] = Array.from({ length: last + 1 }, () => []);
  for (const id of msg.node_ids) ids[column.get(id) ?? 0]?.push(id);
  // empty hidden columns cannot happen (a node of depth d has a source of depth d − 1), but keep one row's room
  const sizes = ids.map((c) => Math.max(1, c.length));
  const points = layoutDiagram(sizes, frame);
  const gap = sharedGap(sizes, frame);
  const middle = frame.top + (frame.height - frame.top - frame.bottom) / 2;
  const usable = frame.height - frame.top - frame.bottom;
  for (let c = 1; c < last; c++) {
    const n = sizes[c] ?? 1;
    const g = n > 1 ? Math.min(usable / (n - 1), Math.max(gap, DAG_HIDDEN_GAP_MIN)) : 0;
    points[c] = (points[c] ?? []).map((p, i) => ({ x: p.x, y: middle - (g * (n - 1)) / 2 + g * i }));
  }
  const sourcesOf = new Map<number, number[]>();
  msg.targets.forEach((t, e) => {
    const list = sourcesOf.get(t) ?? [];
    list.push(msg.sources[e] ?? 0);
    sourcesOf.set(t, list);
  });
  const y = new Map<number, number>();
  const columns: number[][] = [];
  ids.forEach((col, c) => {
    let ordered = [...col].sort((a, b) => a - b);
    if (c > 0 && c < last) {
      const bary = new Map<number, number>();
      for (const id of ordered) {
        const ys = (sourcesOf.get(id) ?? []).map((s) => y.get(s)).filter((v): v is number => v !== undefined);
        bary.set(id, ys.length > 0 ? ys.reduce((s, v) => s + v, 0) / ys.length : middle);
      }
      ordered = ordered.sort((a, b) => (bary.get(a) ?? 0) - (bary.get(b) ?? 0) || a - b);
    }
    ordered.forEach((id, row) => y.set(id, points[c]?.[row]?.y ?? middle));
    columns.push(ordered);
  });
  const slotOf = new Map(msg.node_ids.map((id, k) => [id, k]));
  const nodes: DagNode[] = [];
  const byId = new Map<number, DagNode>();
  columns.forEach((col, c) =>
    col.forEach((id, row) => {
      const p: Point = points[c]?.[row] ?? { x: 0, y: 0 };
      const slot = slotOf.get(id) ?? 0;
      const node: DagNode = {
        id,
        slot,
        kind: dagKind(id, msg.n_inputs, msg.n_outputs),
        depth: msg.depths[slot] ?? 0,
        column: c,
        row,
        x: p.x,
        y: p.y,
        r: nodeRadius(c, last + 1, gap),
      };
      nodes.push(node);
      byId.set(id, node);
    }),
  );
  const wires: DagWire[] = msg.sources.flatMap((source, index) => {
    const target = msg.targets[index] ?? 0;
    const a = byId.get(source);
    const b = byId.get(target);
    if (a === undefined || b === undefined) return [];
    return [{ index, source, target, weight: msg.weights[index] ?? 0, key: wireKey(source, target), d: edgePath(a, b, a.r, b.r) }];
  });
  return { nodes, byId, columns, wires, gap };
}

/** The node at a selection reference {layer: column, index: row} (the shared selection store's shape), or null. */
export function dagNodeAt(layout: DagLayout, ref: { layer: number; index: number } | null): DagNode | null {
  if (ref === null) return null;
  const id = layout.columns[ref.layer]?.[ref.index];
  return id === undefined ? null : (layout.byId.get(id) ?? null);
}

/** The label of a node: inputs and outputs by name, a hidden neuron by its NEAT id (the same in every checkpoint). */
export function dagNodeLabel(id: number, nInputs: number, nOutputs: number): string {
  const kind = dagKind(id, nInputs, nOutputs);
  if (kind === "input") return INPUT_LABELS[id] ?? `Input ${id + 1}`;
  if (kind === "output") return OUTPUT_LABELS[id - nInputs] ?? `Output ${id - nInputs + 1}`;
  return `Neuron ${id}`;
}

/** The title of a column: "Inputs (7)", "Depth 1 (2)", "Outputs (2)". */
export function dagColumnTitle(column: number, last: number, size: number): string {
  if (column === 0) return `Inputs (${size})`;
  if (column === last) return `Outputs (${size})`;
  return `Depth ${column} (${size})`;
}

/** P = wires + computing nodes (one weight per wire, one bias per hidden or output node). */
export function dagParameters(msg: DagNetworkMessage): number {
  return msg.weights.length + msg.biases.length;
}

/**
 * The strongest routes from the inputs to output node `output` (D7A, as ADR-068 D2A for layers):
 * keep the `fan[0]` largest |c| among the wires into the output, then for each node those wires
 * start from its `fan[1]` largest, and so on (a step past the end of `fan` keeps its last entry)
 * until only inputs are reached. `contributions[e]` is Python's w × a of wire e. Only ranking
 * happens here; ties keep the wire order. Example (worked example 1, wires 0→3, 1→3, 3→2, 0→2
 * carrying 1.0, −1.5, −0.92, 2.0), fan [1]: into node 2 the largest is 0→2 (2.0), which starts at
 * an input, so the route is just "0-2"; fan [2, 1]: 0→2 and 3→2, then into node 3 the largest is
 * 1→3 (−1.5): "0-2", "3-2", "1-3".
 */
export function dagRoutes(
  msg: DagNetworkMessage,
  contributions: readonly number[],
  output: number,
  fan: readonly number[] = [4, 2, 2],
): string[] {
  const into = new Map<number, number[]>();
  msg.targets.forEach((t, e) => {
    const list = into.get(t) ?? [];
    list.push(e);
    into.set(t, list);
  });
  const keys: string[] = [];
  const seen = new Set<number>();
  let targets = [output];
  for (let step = 0; targets.length > 0; step++) {
    const k = fan[Math.min(step, fan.length - 1)] ?? 1;
    const next = new Set<number>();
    for (const t of targets) {
      if (seen.has(t)) continue;
      seen.add(t);
      const ranked = [...(into.get(t) ?? [])].sort(
        (a, b) => Math.abs(contributions[b] ?? 0) - Math.abs(contributions[a] ?? 0) || a - b,
      );
      for (const e of ranked.slice(0, k)) {
        const s = msg.sources[e] ?? 0;
        const key = wireKey(s, t);
        if (!keys.includes(key)) keys.push(key);
        if (s >= msg.n_inputs) next.add(s);
      }
    }
    targets = [...next].filter((t) => !seen.has(t)).sort((a, b) => a - b);
  }
  return keys;
}

/**
 * Flow's scale for a DAG: the largest |c| among the wires ending in the same column (a column
 * plays the part of a layer, ADR-068 D3A), so the wires into hidden neurons are not hair-thin
 * next to those into the outputs. Returns one maximum per wire, indexed like the message's wires.
 */
export function flowScales(layout: DagLayout, contributions: readonly number[]): number[] {
  const byColumn = new Map<number, number>();
  for (const w of layout.wires) {
    const c = layout.byId.get(w.target)?.column ?? 0;
    byColumn.set(c, Math.max(byColumn.get(c) ?? 0, Math.abs(contributions[w.index] ?? 0)));
  }
  const scales: number[] = Array.from({ length: contributions.length }, () => 0);
  for (const w of layout.wires) scales[w.index] = byColumn.get(layout.byId.get(w.target)?.column ?? 0) ?? 0;
  return scales;
}

/** What the lines of the DAG diagram show: the weights, what they carry now, or what changed since the previous checkpoint. */
export type DagLineMode = "weights" | "flow" | "change";

/** A line's look: blue or orange by sign, "none" a faint trace; `dashed` marks a wire grown since the previous checkpoint. */
export interface DagStroke {
  tone: Sign | "none";
  width: number;
  opacity: number;
  dashed: boolean;
}

/** An unchanged weight in Change: drawn faint, so the network keeps its shape. */
export const DAG_FAINT: DagStroke = { tone: "none", width: 0.6, opacity: 0.12, dashed: false };

/**
 * The line of wire `w` in each mode. Weights: the layered `edgeWidth` / `edgeOpacity`. Flow:
 * `flowStroke(c, scale)`. Change: a wire the earlier checkpoint did not have is drawn dashed in
 * its weight's colour at full strength (it is new, so its whole weight is the change); a matching
 * wire by `changeStroke` of Python's delta / M (blue raised, orange lowered, unchanged faint).
 */
export function dagStroke(
  mode: DagLineMode,
  w: DagWire,
  flow: { contributions: readonly number[]; scales: readonly number[] } | null,
  change: DagCheckpointDiff | null,
): DagStroke {
  if (mode === "flow" && flow !== null) {
    const f = flowStroke(flow.contributions[w.index] ?? 0, flow.scales[w.index] ?? 0);
    return { tone: f.sign, width: f.width, opacity: f.opacity, dashed: false };
  }
  if (mode === "change" && change !== null) {
    if (change.wire_new[w.index]) return { tone: signOf(w.weight), width: Math.max(1.6, edgeWidth(w.weight)), opacity: 1, dashed: true };
    const s = changeStroke(change.weight_change[w.index] ?? 0);
    return s.sign === null ? DAG_FAINT : { tone: s.sign, width: s.width, opacity: s.opacity, dashed: false };
  }
  return { tone: signOf(w.weight), width: edgeWidth(w.weight), opacity: edgeOpacity(w.weight), dashed: false };
}

/** "3 new neurons and 5 new wires; 2 switched off" — the Change legend's count, from Python's diff. */
export function changeSummary(change: DagCheckpointDiff): string {
  const nodes = change.new_nodes.length;
  const wires = change.wire_new.filter(Boolean).length;
  const off = change.removed_wires.length;
  const parts = [
    nodes === 0 && wires === 0
      ? "no new neurons or wires"
      : `${nodes} new neuron${nodes === 1 ? "" : "s"} and ${wires} new wire${wires === 1 ? "" : "s"}`,
  ];
  if (off > 0) parts.push(`${off} wire${off === 1 ? "" : "s"} switched off`);
  return parts.join("; ");
}

/** The exact values of a node, for its card and the read-out line. */
export function dagNodeDescription(
  label: string,
  a: number,
  z: number | null,
  bias: number | null,
  activation: string | null,
): string {
  if (z === null || bias === null || activation === null) return `${label}: value ${num(a, 4)}`;
  return `${label}: z = ${num(z, 4)} (includes bias ${num(bias, 4)}), ${activation}(z) = ${num(a, 4)}`;
}
