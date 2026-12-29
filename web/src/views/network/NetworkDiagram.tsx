import { memo, useCallback, useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from "react";

import type { CheckpointDiff, Explanation, MutationView, NetworkMessage, NetworkTrace } from "../../api/generated";
import { useSelection } from "../../state/selection";
import { describeSteer } from "./curve";
import { changeRing, changeStroke, mutatedCounts, mutationRing, mutationStroke, type BiasRing } from "./diff";
import { RealMark } from "./RealMark";
import { WhatIfNote } from "./WhatIfNote";
import {
  columnTitle,
  DIAGRAM_FRAME as FRAME,
  describeThrottle,
  edgeDescription,
  edgeKey,
  edgeOpacity,
  edgePath,
  edgeWidth,
  flowStroke,
  layoutDiagram,
  lineOpacity,
  type LineMode,
  nodeDescription,
  nodeFill,
  nodeLabel,
  nodeRadius,
  num,
  type Point,
  sharedGap,
  signOf,
  strongestInto,
  strongestRoutes,
  whenShown,
} from "./networkLayout";

/**
 * How often Flow and the lit routes follow the frames: at most 15 times a second (66 ms), half the
 * frame rate, so the 400 lines are not redrawn 30 times a second (the plan's risk 5).
 */
export const FLOW_INTERVAL_MS = 66;

/**
 * `value`, but changed at most once every `ms` milliseconds: a change sooner than that waits for
 * the rest of the interval, and the newest value always arrives in the end (nothing is dropped
 * for good). Only the display slows down; every number is still Python's.
 */
function useThrottled<T>(value: T, ms: number): T {
  const [shown, setShown] = useState(value);
  const last = useRef(0);
  useEffect(() => {
    const wait = last.current + ms - performance.now();
    const show = () => {
      last.current = performance.now();
      setShown(() => value);
    };
    if (wait <= 0) {
      show();
      return;
    }
    const timer = setTimeout(show, wait);
    return () => clearTimeout(timer);
  }, [value, ms]);
  return shown;
}

/** What the diagram is pointing at: the hovered thing, else the selected one (or nothing). */
type Focus =
  | { kind: "node"; layer: number; index: number }
  | { kind: "edge"; layer: number; from: number; to: number }
  | null;

const sameEdge = (f: Focus, e: { layer: number; from: number; to: number }) =>
  f !== null && f.kind === "edge" && f.layer === e.layer && f.from === e.from && f.to === e.to;

/** True when two pointers name the same circle or the same line. */
function sameThing(a: Focus, b: Focus): boolean {
  if (a === null || b === null) return false;
  if (a.kind === "node" && b.kind === "node") return a.layer === b.layer && a.index === b.index;
  return a.kind === "edge" && sameEdge(b, a);
}

interface EdgeData {
  layer: number;
  from: number;
  to: number;
  weight: number;
}

/** Every connection of the network, weakest first so the strong ones are drawn on top. */
function collectEdges(network: NetworkMessage): EdgeData[] {
  const edges: EdgeData[] = [];
  network.weights.forEach((matrix, layer) => {
    matrix.forEach((row, to) => {
      row.forEach((weight, from) => edges.push({ layer, from, to, weight }));
    });
  });
  return edges.sort((a, b) => Math.abs(a.weight) - Math.abs(b.weight));
}

/** True when the thing in focus touches this connection (so the others can fade). */
function isRelated(focus: Focus, e: EdgeData): boolean {
  if (focus === null) return true;
  if (focus.kind === "edge") return sameEdge(focus, e);
  return (focus.layer === e.layer && focus.index === e.from) || (focus.layer === e.layer + 1 && focus.index === e.to);
}

/** A line's look: "pos" blue, "neg" orange, "other" grey dashed (second parent), "none" a faint trace. */
interface Stroke {
  tone: "pos" | "neg" | "other" | "none";
  width: number;
  opacity: number;
}

/** An unchanged weight in Change or Mutation: drawn faint, so the network keeps its shape. */
const FAINT: Stroke = { tone: "none", width: 0.6, opacity: 0.12 };

/** Python's flow (step F1): every layer's c = w × a, and the largest |c| of each layer. */
interface Flow {
  contributions: number[][][];
  layerMax: number[];
}

/**
 * The line for one weight in the chosen mode: production's own `edgeWidth` / `edgeOpacity` for a
 * weight, `flowStroke` for what it carries now, `changeStroke` for a checkpoint change,
 * `mutationStroke` for a GA child's mutation.
 */
function strokeFor(
  mode: LineMode,
  e: EdgeData,
  change: CheckpointDiff | null,
  mutation: MutationView | null,
  flow: Flow | null,
): { stroke: Stroke; c: number | null; carries: number | null; mutated: boolean; fromOther: boolean } {
  if (mode === "flow" && flow !== null) {
    const carries = flow.contributions[e.layer]?.[e.to]?.[e.from] ?? 0;
    const f = flowStroke(carries, flow.layerMax[e.layer] ?? 0);
    return { stroke: { tone: f.sign, width: f.width, opacity: f.opacity }, c: null, carries, mutated: false, fromOther: false };
  }
  if (mode === "mutation" && mutation !== null) {
    const c = mutation.weight_change[e.layer]?.[e.to]?.[e.from] ?? 0;
    const mutated = mutation.weight_mutated[e.layer]?.[e.to]?.[e.from] ?? false;
    const fromOther = mutation.weight_from_other[e.layer]?.[e.to]?.[e.from] ?? false;
    const m = mutationStroke(c, mutated, fromOther);
    return { stroke: m.kind === null ? FAINT : { tone: m.kind, width: m.width, opacity: m.opacity }, c, carries: null, mutated, fromOther };
  }
  if (mode === "change" && change !== null) {
    const c = change.weight_change[e.layer]?.[e.to]?.[e.from] ?? 0;
    const s = changeStroke(c);
    return { stroke: s.sign === null ? FAINT : { tone: s.sign, width: s.width, opacity: s.opacity }, c, carries: null, mutated: false, fromOther: false };
  }
  return {
    stroke: { tone: signOf(e.weight), width: edgeWidth(e.weight), opacity: edgeOpacity(e.weight) },
    c: null,
    carries: null,
    mutated: false,
    fromOther: false,
  };
}

interface EdgesProps {
  network: NetworkMessage;
  nodes: Point[][];
  gap: number;
  mode: LineMode;
  change: CheckpointDiff | null;
  mutation: MutationView | null;
  /** What every line carries now, only in Flow (so the other modes do not redraw every frame). */
  flow: Flow | null;
  /** What to emphasise: the hovered thing, else the selected one. */
  focus: Focus;
  /** The selected connection, drawn opaque and wider. */
  selected: Focus;
  /** The strongest routes from the inputs to the selected output (F1), as connection keys. */
  paths: Set<string> | null;
}

/** Every connection with its key and its curve, computed once per network and layout. */
function useShapes(network: NetworkMessage, nodes: Point[][], gap: number) {
  return useMemo(() => {
    const layers = network.layer_sizes.length;
    return collectEdges(network).flatMap((e) => {
      const a = nodes[e.layer]?.[e.from];
      const b = nodes[e.layer + 1]?.[e.to];
      if (!a || !b) return [];
      const d = edgePath(a, b, nodeRadius(e.layer, layers, gap), nodeRadius(e.layer + 1, layers, gap));
      return [{ ...e, key: edgeKey(e.layer, e.from, e.to), d }];
    });
  }, [network, nodes, gap]);
}

/**
 * The connections, as curves. In Weights, Change and Mutation they only change when the network,
 * the mode, the focus, the selection or the lit paths do; in Flow they follow every frame (F1), so
 * the curves' shapes are computed once per network and the lines skip the opacity transition.
 */
const Edges = memo(function Edges({ network, nodes, gap, mode, change, mutation, flow, focus, selected, paths }: EdgesProps) {
  const shapes = useShapes(network, nodes, gap);
  return (
    <g className={`net-edges${flow !== null ? " net-edges-live" : ""}`}>
      {shapes.map((e) => {
        const { stroke, c, carries, mutated, fromOther } = strokeFor(mode, e, change, mutation, flow);
        const related = isRelated(focus, e);
        const onPath = paths !== null && paths.has(e.key);
        const isSelected = sameEdge(selected, e);
        return (
          <path
            key={e.key}
            d={e.d}
            className={`net-edge net-edge-${stroke.tone}${related || onPath ? "" : " net-dim"}${isSelected ? " net-edge-selected" : ""}`}
            strokeWidth={stroke.width + (isSelected ? 2 : 0)}
            strokeOpacity={isSelected ? 1 : lineOpacity(stroke.opacity, focus !== null, related, onPath)}
            data-testid={`net-edge-${e.key}`}
            data-weight={e.weight}
            data-change={c ?? undefined}
            data-carries={carries ?? undefined}
            data-mutated={mode === "mutation" && mutation ? mutated : undefined}
            data-from-other={mode === "mutation" && mutation ? fromOther : undefined}
            data-selected={isSelected}
            data-path={onPath || undefined}
          />
        );
      })}
    </g>
  );
});

/**
 * A wider transparent "hit" curve over every weight, so a hair-thin weight can still be pointed at
 * and clicked. Its own layer, drawn once per network: it never follows the frames. Weakest first,
 * as the lines, so where two overlap the stronger one is pointed at.
 */
const EdgeHits = memo(function EdgeHits({
  network,
  nodes,
  gap,
  onHover,
}: {
  network: NetworkMessage;
  nodes: Point[][];
  gap: number;
  onHover: (f: Focus, event?: MouseEvent) => void;
}) {
  const toggleConnection = useSelection((s) => s.toggleConnection);
  const shapes = useShapes(network, nodes, gap);
  const layers = network.layer_sizes.length;
  return (
    <g className="net-edge-hits">
      {shapes.map((e) => {
        const ref = { layer: e.layer, from: e.from, to: e.to };
        return (
          <path
            key={e.key}
            d={e.d}
            className="net-edge-hit"
            data-testid={`net-hit-${e.key}`}
            aria-label={edgeDescription(e.layer, e.from, e.to, layers, e.weight)}
            onMouseEnter={(event) => onHover({ kind: "edge", ...ref }, event)}
            onMouseMove={(event) => onHover({ kind: "edge", ...ref }, event)}
            onMouseLeave={() => onHover(null)}
            onClick={() => toggleConnection(ref)}
          />
        );
      })}
    </g>
  );
});

/** A small curve for the legend, in the diagram's own classes. */
function Swatch({ tone, width = 2.5 }: { tone: Stroke["tone"]; width?: number }) {
  return (
    <svg width="30" height="12" aria-hidden="true">
      <path d="M1 10C13 10 17 2 29 2" className={`net-edge net-edge-${tone}`} strokeWidth={width} />
    </svg>
  );
}

/** A legend swatch for a bias ring (limitation L7.8): a small circle inside a coloured ring. */
function RingSwatch({ tone, width = 1.8 }: { tone: Stroke["tone"]; width?: number }) {
  return (
    <svg width="16" height="16" aria-hidden="true">
      <circle cx="8" cy="8" r="3.5" className="net-node-base" />
      <circle cx="8" cy="8" r={5.5 + width / 2} className={`net-bias-ring net-edge-${tone}`} strokeWidth={width} />
    </svg>
  );
}

/**
 * The ring of the bias of neuron `index` in `layer` (> 0) for the chosen mode (limitation L7.8,
 * ADR-128), drawn like a weight's line with the same change; null when there is none to draw.
 */
function biasRingFor(
  mode: LineMode,
  layer: number,
  index: number,
  r: number,
  change: CheckpointDiff | null,
  mutation: MutationView | null,
): { ring: BiasRing | null; c: number | null } {
  if (layer === 0) return { ring: null, c: null };
  if (mode === "mutation" && mutation !== null) {
    const c = mutation.bias_change[layer - 1]?.[index] ?? 0;
    const mutated = mutation.bias_mutated[layer - 1]?.[index] ?? false;
    const fromOther = mutation.bias_from_other[layer - 1]?.[index] ?? false;
    return { ring: mutationRing(c, mutated, fromOther, r), c };
  }
  if (mode === "change" && change !== null) {
    const c = change.bias_change[layer - 1]?.[index] ?? 0;
    return { ring: changeRing(c, r), c };
  }
  return { ring: null, c: null };
}

function Item({ swatch, children }: { swatch: ReactNode; children: ReactNode }) {
  return (
    <span className="net-legend-item">
      {swatch}
      <span>{children}</span>
    </span>
  );
}

/**
 * One legend that follows "Lines show" (N11). Its test id names the mode, as the three legends
 * before it did: `network-legend` (weights), `network-change-legend`, `network-mutation-legend`;
 * Flow's is `network-flow-legend` (F1).
 */
const Legend = memo(function Legend({
  mode,
  change,
  mutation,
  lit,
  when,
}: {
  mode: LineMode;
  change: CheckpointDiff | null;
  mutation: MutationView | null;
  /** The selected output's name while its strongest routes are lit, else null. */
  lit: string | null;
  /** Which moment the values belong to (`whenShown`): "now", "at step 12" or "in the what-if". */
  when: string;
}) {
  const circles = (
    <Item
      swatch={
        <svg width="46" height="14" aria-hidden="true">
          <circle cx="7" cy="7" r="6" className="net-node-base" />
          <circle cx="7" cy="7" r="6" className="net-fill-pos" fillOpacity="0.25" />
          <circle cx="7" cy="7" r="6" className="net-node-ring" />
          <circle cx="23" cy="7" r="6" className="net-fill-pos" />
          <circle cx="39" cy="7" r="6" className="net-fill-neg" />
        </svg>
      }
    >
      circle = the neuron&apos;s value {when}: stronger colour = larger |value|; blue positive, orange negative
    </Item>
  );
  if (mode === "mutation" && mutation !== null) {
    const counts = mutatedCounts(mutation);
    return (
      <div className="net-legend" data-testid="network-mutation-legend" data-weights={counts.weights} data-biases={counts.biases}>
        <Item swatch={<Swatch tone="pos" />}>mutation raised the weight</Item>
        <Item swatch={<Swatch tone="neg" />}>lowered it</Item>
        {mutation.other_parent !== null && mutation.n_from_other > 0 && (
          <Item swatch={<Swatch tone="other" width={1.2} />}>from the second parent, row {mutation.other_parent}</Item>
        )}
        {(counts.biases > 0 || mutation.bias_from_other.flat().some(Boolean)) && (
          <Item swatch={<RingSwatch tone="pos" />}>ring = the neuron&apos;s bias, coloured like the lines</Item>
        )}
        <span className="net-legend-item">
          {counts.weights} weight{counts.weights === 1 ? "" : "s"}
          {counts.biases > 0 ? ` and ${counts.biases} bias${counts.biases === 1 ? "" : "es"}` : ""} mutated; thicker =
          bigger nudge (largest: {mutation.max_abs_delta}); weights inherited unchanged from row {mutation.main_parent} are
          drawn faint
        </span>
        {circles}
      </div>
    );
  }
  if (mode === "change" && change !== null) {
    return (
      <div className="net-legend" data-testid="network-change-legend">
        <Item swatch={<Swatch tone="pos" />}>weight increased since unit {change.from_unit}</Item>
        <Item swatch={<Swatch tone="neg" />}>decreased</Item>
        {change.bias_change.flat().some((c) => c !== 0) && (
          <Item swatch={<RingSwatch tone="pos" />}>ring = the neuron&apos;s bias, coloured like the lines</Item>
        )}
        <span className="net-legend-item">
          thicker = bigger change (largest: {change.max_abs_delta}); unchanged weights are drawn faint
        </span>
        {circles}
      </div>
    );
  }
  const routes = lit !== null && (
    <Item swatch={<Swatch tone="pos" width={2} />}>bright = the strongest routes from the inputs to {lit} {when}</Item>
  );
  if (mode === "flow") {
    return (
      <div className="net-legend" data-testid="network-flow-legend">
        <Item swatch={<Swatch tone="pos" />}>carries a positive amount {when} (weight × value)</Item>
        <Item swatch={<Swatch tone="neg" />}>a negative amount</Item>
        <Item swatch={<Swatch tone="pos" width={0.8} />}>thicker = more, within its layer</Item>
        {routes}
        {circles}
      </div>
    );
  }
  return (
    <div className="net-legend" data-testid="network-legend">
      <Item swatch={<Swatch tone="pos" />}>positive weight</Item>
      <Item swatch={<Swatch tone="neg" />}>negative weight</Item>
      <Item swatch={<Swatch tone="pos" width={0.8} />}>thin = small |weight|, thick = large</Item>
      {routes}
      {circles}
    </div>
  );
});

/** A floating card's rows: a label and a number (or a word). */
type Rows = [string, string][];

/**
 * The network diagram: one column of circles per layer and one curve per weight. A curve's colour
 * and thickness follow "Lines show" (the weight, what it carries now, its change since the previous
 * checkpoint, or a GA child's mutation); a circle's fill is the neuron's current activation. Every
 * number is computed by Python (the weights arrive once, the trace and every layer's contributions
 * in every frame); this only draws them. Hovering shows the exact values in a floating card and in
 * the read-out line, and fades everything unrelated; with an output selected, the strongest routes
 * from the inputs to it stay lit (N13, F1).
 */
export function NetworkDiagram({
  network,
  trace,
  car,
  atStep = null,
  mode = "weights",
  change = null,
  mutation = null,
  explain = null,
  real = null,
}: {
  network: NetworkMessage;
  trace: NetworkTrace;
  car: number;
  /** The earlier step the trace belongs to (task 2.11), or null for the present. */
  atStep?: number | null;
  /** What the lines show (N11); `change` and `mutation` must be given for their modes. */
  mode?: LineMode;
  /** The change since the previous checkpoint (task 5.9). */
  change?: CheckpointDiff | null;
  /** This GA network's mutation since its parent (task 7.8). */
  mutation?: MutationView | null;
  /** The explanation of the shown step (task 2.10, F1), for Flow, the lit routes and the card. */
  explain?: Explanation | null;
  /**
   * Given only while `trace` and `explain` answer a what-if (limitation LV.3): the real car's own
   * values, for the marks on the bars and the floating card.
   */
  real?: NetworkTrace | null;
}) {
  const [hover, setHover] = useState<Focus>(null);
  const [tip, setTip] = useState<{ x: number; y: number } | null>(null);
  const selectedNeuron = useSelection((s) => s.neuron);
  const selectedConnection = useSelection((s) => s.connection);
  const output = useSelection((s) => s.output);
  const toggleNeuron = useSelection((s) => s.toggleNeuron);
  const peek = useSelection((s) => s.peek);
  const selected: Focus = useMemo(
    () =>
      selectedNeuron !== null
        ? { kind: "node", ...selectedNeuron }
        : selectedConnection !== null
          ? { kind: "edge", ...selectedConnection }
          : null,
    [selectedNeuron, selectedConnection],
  );
  // Hovering shows something for a moment, and so does pointing at an inspector row (`peek`,
  // redesign step N2); otherwise the selection stays emphasised.
  const peeked: Focus = useMemo(() => (peek === null ? null : { kind: "node", ...peek }), [peek]);
  const pointed = hover ?? peeked;
  const focus = pointed ?? selected;
  const sizes = network.layer_sizes;
  const layers = sizes.length;
  const nodes = useMemo(() => layoutDiagram(sizes), [sizes]);
  const gap = useMemo(() => sharedGap(sizes), [sizes]);
  const parameters = useMemo(
    () =>
      network.weights.reduce((n, m) => n + m.length * (m[0]?.length ?? 0), 0) +
      network.biases.reduce((n, b) => n + b.length, 0),
    [network],
  );

  // The strongest routes from the inputs to the selected output, ranked from Python's
  // contributions of every layer (F1; one layer back from the receipt if they are missing). Not
  // while pointing at something else (hovering it here or peeking at it from the inspector): then
  // that thing has the stage. (Hovering the selected output itself keeps them: right after the
  // click the pointer is still on it.)
  const m = output === null ? null : output === "steer" ? 0 : 1;
  const receipt = m === null ? null : (explain?.receipts[m] ?? null);
  const contributions = useThrottled(explain?.contributions ?? null, FLOW_INTERVAL_MS);
  const hoverElsewhere = pointed !== null && !sameThing(pointed, selected);
  const pathKeys =
    m === null || receipt === null || hoverElsewhere
      ? ""
      : (contributions !== null && contributions.length === layers - 1
          ? strongestRoutes(contributions, m)
          : strongestInto(receipt.contributions, m, layers - 2)
        ).join(",");
  const paths = useMemo(() => (pathKeys === "" ? null : new Set(pathKeys.split(","))), [pathKeys]);
  // Flow: each layer's lines against that layer's largest |c|. Only built in Flow, so the other
  // modes keep drawing the lines once per network, not once per frame.
  const flow = useMemo<Flow | null>(
    () =>
      mode !== "flow" || contributions === null
        ? null
        : {
            contributions,
            layerMax: contributions.map((matrix) =>
              matrix.reduce((mx, row) => row.reduce((r, c) => Math.max(r, Math.abs(c)), mx), 0),
            ),
          },
    [mode, contributions],
  );

  const onHover = useCallback((f: Focus, event?: MouseEvent) => {
    setHover(f);
    setTip(f !== null && event ? { x: event.clientX, y: event.clientY } : null);
  }, []);

  const describeNode = (layer: number, index: number): string => {
    const a = trace.activations[layer]?.[index] ?? 0;
    if (layer === 0) return nodeDescription(layer, index, layers, a, null, null, null);
    const z = trace.weighted_sums[layer - 1]?.[index] ?? 0;
    const bias = network.biases[layer - 1]?.[index] ?? 0;
    return nodeDescription(layer, index, layers, a, z, bias, network.activations[layer - 1] ?? null);
  };
  const describe = (f: NonNullable<Focus>): string =>
    f.kind === "node"
      ? describeNode(f.layer, f.index)
      : edgeDescription(f.layer, f.from, f.to, layers, network.weights[f.layer]?.[f.to]?.[f.from] ?? 0);
  // The read-out line follows the diagram's own hover and the selection, not a peek: when the
  // rail sits under the diagram, a longer sentence would push the row being pointed at away from
  // the pointer, ending the peek, and the two would take turns for ever.
  const readFocus = hover ?? selected;
  const hoverText =
    readFocus === null
      ? "Hover over a circle or a line to see its exact values; click to keep it selected."
      : `${sameThing(readFocus, selected) ? "Selected: " : ""}${describe(readFocus)}`;

  // The floating card (N5): the same numbers as rows, only ones Python sent.
  const card = (f: NonNullable<Focus>): { title: string; rows: Rows } => {
    if (f.kind === "node") {
      const a = trace.activations[f.layer]?.[f.index] ?? 0;
      const title = nodeLabel(f.layer, f.index, layers);
      // In a what-if the card also says what the real car has there.
      const own = real?.activations[f.layer]?.[f.index];
      const ownRows: Rows = own === undefined ? [] : [["the real car", num(own, 4)]];
      if (f.layer === 0) return { title, rows: [["value", num(a, 4)], ...ownRows] };
      const fn = network.activations[f.layer - 1] ?? "f";
      const rows: Rows = [
        ["bias b", num(network.biases[f.layer - 1]?.[f.index] ?? 0, 4)],
        ["z = Σ w·a + b", num(trace.weighted_sums[f.layer - 1]?.[f.index] ?? 0, 4)],
        [`${fn}(z)`, num(a, 4)],
        ...ownRows,
      ];
      if (mode === "mutation" && mutation !== null) {
        if (mutation.bias_mutated[f.layer - 1]?.[f.index]) rows.push(["bias nudged by", num(mutation.bias_delta[f.layer - 1]?.[f.index] ?? 0, 4)]);
        else if (mutation.bias_from_other[f.layer - 1]?.[f.index]) rows.push(["bias", `from row ${mutation.other_parent}`]);
      }
      if (mode === "change" && change !== null)
        rows.push([`bias change since unit ${change.from_unit}`, num(change.bias_delta[f.layer - 1]?.[f.index] ?? 0, 4)]);
      return { title, rows };
    }
    const rows: Rows = [
      ["weight w", num(network.weights[f.layer]?.[f.to]?.[f.from] ?? 0, 4)],
      ["source value a", num(trace.activations[f.layer]?.[f.from] ?? 0, 4)],
    ];
    // What it carries now, w × a: Python sends it for every connection (F1).
    const carries =
      explain?.contributions?.[f.layer]?.[f.to]?.[f.from] ??
      (f.layer === layers - 2 ? explain?.receipts[f.to]?.contributions[f.from] : undefined);
    if (carries !== undefined) rows.push(["carries w × a", num(carries, 4)]);
    if (mode === "change" && change !== null)
      rows.push([`change since unit ${change.from_unit}`, num(change.weight_delta[f.layer]?.[f.to]?.[f.from] ?? 0, 4)]);
    if (mode === "mutation" && mutation !== null) {
      const mutated = mutation.weight_mutated[f.layer]?.[f.to]?.[f.from] ?? false;
      const other = mutation.weight_from_other[f.layer]?.[f.to]?.[f.from] ?? false;
      rows.push([
        "origin",
        mutated ? `mutated by ${num(mutation.weight_delta[f.layer]?.[f.to]?.[f.from] ?? 0, 4)}` : other ? `row ${mutation.other_parent}` : `row ${mutation.main_parent}`,
      ]);
    }
    return { title: `${nodeLabel(f.layer, f.from, layers)} → ${nodeLabel(f.layer + 1, f.to, layers)}`, rows };
  };
  const shown = hover !== null && tip !== null ? card(hover) : null;

  // Column heads: "Hidden 1 (16)" over "tanh". Beyond 4 columns (97 units apart) that is too
  // wide, so the count moves down: "Hidden 1" over "16 · tanh".
  const narrow = layers > 4;
  const head = (layer: number, size: number): string =>
    narrow ? columnTitle(layer, layers, size).replace(/ \(\d+\)$/, "") : columnTitle(layer, layers, size);
  const subhead = (layer: number, size: number): string => {
    const fn = network.activations[layer - 1] ?? "";
    if (narrow) return `${size} · ${layer === 0 ? "senses" : fn}`;
    return layer === 0 ? "what the car senses" : `${fn}${layer === layers - 1 ? " · the action" : ""}`;
  };

  return (
    <div className="net-diagram">
      <WhatIfNote on={real !== null} car={car} marks>
        <p className="net-intro">
          The network of car {car + 1}: {sizes.join(" → ")} neurons, {parameters} numbers. Each line is one weight, each
          circle one neuron; a circle shows its value {atStep === null ? "right now" : `at step ${atStep}`}.
        </p>
      </WhatIfNote>
      <div className="net-stack">
      {/* The lines lie in a drawing of their own, under the neurons (task 12.3): they rarely change,
          and in one shared drawing the browser painted all 434 again for every new frame. */}
      <svg viewBox={`0 0 ${FRAME.width} ${FRAME.height}`} className="net-svg net-svg-lines" aria-hidden="true">
        <Edges
          network={network}
          nodes={nodes}
          gap={gap}
          mode={mode}
          change={change}
          mutation={mutation}
          flow={flow}
          focus={focus}
          selected={selected}
          paths={paths}
        />
      </svg>
      <svg
        viewBox={`0 0 ${FRAME.width} ${FRAME.height}`}
        className="net-svg"
        role="img"
        aria-label={`The network of car ${car + 1}`}
        data-testid="network-diagram"
        data-mode={mode}
        data-whatif={real !== null || undefined}
        onMouseLeave={() => onHover(null)}
      >
        {sizes.map((size, layer) => (
          <g key={`head-${layer}`}>
            <text x={nodes[layer]?.[0]?.x ?? 0} y={18} textAnchor="middle" className="net-colhead">
              {head(layer, size)}
            </text>
            <text x={nodes[layer]?.[0]?.x ?? 0} y={35} textAnchor="middle" className="net-colsub">
              {subhead(layer, size)}
            </text>
          </g>
        ))}
        {network.weights.map((matrix, layer, all) => {
          // "W2: 256 weights + 16 biases" fits between 4 columns; more columns or 4-digit counts get "W2: 4096 + 64".
          const short = layers > 4 || all.some((mm) => mm.length * (mm[0]?.length ?? 0) >= 1000);
          const w = matrix.length * (matrix[0]?.length ?? 0);
          const b = network.biases[layer]?.length ?? 0;
          return (
            <text
              key={`w-${layer}`}
              x={((nodes[layer]?.[0]?.x ?? 0) + (nodes[layer + 1]?.[0]?.x ?? 0)) / 2}
              y={FRAME.height - 12}
              textAnchor="middle"
              className="net-colsub"
              data-testid={`net-params-${layer}`}
            >
              {short ? `W${layer + 1}: ${w} + ${b}` : `W${layer + 1}: ${w} weights + ${b} biases`}
            </text>
          );
        })}

        <EdgeHits network={network} nodes={nodes} gap={gap} onHover={onHover} />

        {nodes.map((column, layer) =>
          column.map((p, index) => {
            const a = trace.activations[layer]?.[index] ?? 0;
            const fill = nodeFill(a);
            const r = nodeRadius(layer, layers, gap);
            const isSelected =
              selected !== null && selected.kind === "node" && selected.layer === layer && selected.index === index;
            const isFocus = focus !== null && focus.kind === "node" && focus.layer === layer && focus.index === index;
            const bias = biasRingFor(mode, layer, index, r, change, mutation);
            return (
              <g
                key={`${layer}-${index}`}
                className={`net-node${isSelected ? " net-node-selected" : ""}${isFocus ? " net-node-focus" : ""}`}
                data-testid={`net-node-${layer}-${index}`}
                data-activation={a}
                data-bias-ring={bias.ring?.kind}
                data-bias-change={bias.c ?? undefined}
                data-selected={isSelected}
                role="button"
                aria-pressed={isSelected}
                aria-label={nodeLabel(layer, index, layers)}
                onMouseEnter={(event) => onHover({ kind: "node", layer, index }, event)}
                onMouseMove={(event) => onHover({ kind: "node", layer, index }, event)}
                onMouseLeave={() => onHover(null)}
                onClick={() => toggleNeuron({ layer, index }, layers)}
              >
                {isSelected && <circle cx={p.x} cy={p.y} r={r + 6} className="net-node-halo" />}
                <circle cx={p.x} cy={p.y} r={r} className="net-node-base" />
                <circle
                  cx={p.x}
                  cy={p.y}
                  r={r}
                  className={fill.sign === "pos" ? "net-fill-pos" : "net-fill-neg"}
                  fillOpacity={fill.opacity}
                />
                <circle cx={p.x} cy={p.y} r={r} className="net-node-ring" />
                {bias.ring !== null && (
                  <circle
                    cx={p.x}
                    cy={p.y}
                    r={bias.ring.radius}
                    className={`net-bias-ring net-edge-${bias.ring.kind}`}
                    strokeWidth={bias.ring.width}
                    strokeOpacity={bias.ring.opacity}
                    data-testid={`net-bias-ring-${layer}-${index}`}
                  />
                )}
              </g>
            );
          }),
        )}

        {/* Inputs: name, value and a small bar, so a sensor reading can be read without hovering. */}
        {nodes[0]?.map((p, k) => {
          const v = trace.activations[0]?.[k] ?? 0;
          const signed = k === 6; // the heading error, in (−1, 1]; the rays and the speed are in [0, 1]
          const x0 = p.x - 58;
          const w = 40;
          const own = real?.activations[0]?.[k] ?? v;
          return (
            <g key={`in-${k}`} className="net-io">
              <text x={p.x - 110} y={p.y + 4.5} textAnchor="end" className="net-label">
                {nodeLabel(0, k, layers)}
              </text>
              <text x={p.x - 65} y={p.y + 4.5} textAnchor="end" className={own === v ? "net-value" : "net-value net-value-tried"} data-testid={`net-input-${k}`} data-value={v}>
                {num(v)}
              </text>
              <rect x={x0} y={p.y - 3} width={w} height={6} rx={1.5} className="net-bar-track" />
              {signed ? (
                <>
                  <rect
                    x={v >= 0 ? x0 + w / 2 : x0 + w / 2 - Math.min(1, -v) * (w / 2)}
                    y={p.y - 3}
                    width={Math.min(1, Math.abs(v)) * (w / 2)}
                    height={6}
                    rx={1.5}
                    className={v < 0 ? "net-fill-neg" : "net-fill-pos"}
                  />
                  <line x1={x0 + w / 2} x2={x0 + w / 2} y1={p.y - 5} y2={p.y + 5} className="net-bar-zero" />
                </>
              ) : (
                <rect x={x0} y={p.y - 3} width={Math.max(0, Math.min(1, v)) * w} height={6} rx={1.5} className="net-fill-pos" />
              )}
              <RealMark own={own} shown={v} x0={x0} width={w} y={p.y} signed={signed} testId={`net-real-in-${k}`} />
            </g>
          );
        })}

        {/* Outputs: name, value, a signed bar and the meaning in words. */}
        {nodes[layers - 1]?.map((p, k) => {
          const v = trace.activations[layers - 1]?.[k] ?? 0;
          const x0 = p.x + 24;
          const w = 118;
          const own = real?.activations[layers - 1]?.[k] ?? v;
          const words = k === 0 ? describeSteer(v) : k === 1 ? describeThrottle(v) : "";
          return (
            <g key={`out-${k}`} className="net-io">
              <text x={x0} y={p.y - 9} className="net-outname">
                {nodeLabel(layers - 1, k, layers)}
              </text>
              <text
                x={x0 + w}
                y={p.y - 9}
                textAnchor="end"
                className="net-outvalue"
                data-testid={`net-output-${k}`}
                data-value={v}
              >
                {num(v)}
              </text>
              <rect x={x0} y={p.y - 2} width={w} height={7} rx={1.5} className="net-bar-track" />
              <rect
                x={v >= 0 ? x0 + w / 2 : x0 + w / 2 - Math.min(1, -v) * (w / 2)}
                y={p.y - 2}
                width={Math.min(1, Math.abs(v)) * (w / 2)}
                height={7}
                rx={1.5}
                className={v < 0 ? "net-fill-neg" : "net-fill-pos"}
              />
              <line x1={x0 + w / 2} x2={x0 + w / 2} y1={p.y - 5} y2={p.y + 8} className="net-bar-zero" />
              <RealMark own={own} shown={v} x0={x0} width={w} y={p.y + 1.5} signed testId={`net-real-out-${k}`} />
              <text x={x0} y={p.y + 23} className="net-colsub" data-testid={`net-words-${k}`}>
                {words}
              </text>
            </g>
          );
        })}
      </svg>
      </div>

      {shown !== null && tip !== null && (
        <div
          className="net-tip"
          style={{ left: Math.min(tip.x + 14, window.innerWidth - 260), top: Math.min(tip.y + 16, window.innerHeight - 150) }}
          data-testid="net-tip"
        >
          <h5>{shown.title}</h5>
          {shown.rows.map(([label, value]) => (
            <div className="net-tip-row" key={label}>
              <span>{label}</span>
              <span className="net-tip-num">{value}</span>
            </div>
          ))}
        </div>
      )}

      <p className="net-readout" data-testid="network-readout">
        {hoverText}
      </p>
      <Legend mode={mode} change={change} mutation={mutation} lit={paths !== null && output !== null ? (output === "steer" ? "Steer" : "Throttle") : null} when={whenShown(atStep, real !== null)} />
    </div>
  );
}
