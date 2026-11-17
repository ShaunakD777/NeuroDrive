import { memo, useCallback, useMemo, useState, type MouseEvent, type ReactNode } from "react";

import type { CheckpointDiff, Explanation, MutationView, NetworkMessage, NetworkTrace } from "../../api/generated";
import { useSelection } from "../../state/selection";
import { describeSteer } from "./curve";
import { changeStroke, mutatedCounts, mutationStroke } from "./diff";
import {
  columnTitle,
  DIAGRAM_FRAME as FRAME,
  describeThrottle,
  edgeDescription,
  edgeKey,
  edgeOpacity,
  edgePath,
  edgeWidth,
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
} from "./networkLayout";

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

/**
 * The line for one weight in the chosen mode: production's own `edgeWidth` / `edgeOpacity` for a
 * weight, `changeStroke` for a checkpoint change, `mutationStroke` for a GA child's mutation.
 */
function strokeFor(
  mode: LineMode,
  e: EdgeData,
  change: CheckpointDiff | null,
  mutation: MutationView | null,
): { stroke: Stroke; c: number | null; mutated: boolean; fromOther: boolean } {
  if (mode === "mutation" && mutation !== null) {
    const c = mutation.weight_change[e.layer]?.[e.to]?.[e.from] ?? 0;
    const mutated = mutation.weight_mutated[e.layer]?.[e.to]?.[e.from] ?? false;
    const fromOther = mutation.weight_from_other[e.layer]?.[e.to]?.[e.from] ?? false;
    const m = mutationStroke(c, mutated, fromOther);
    return { stroke: m.kind === null ? FAINT : { tone: m.kind, width: m.width, opacity: m.opacity }, c, mutated, fromOther };
  }
  if (mode === "change" && change !== null) {
    const c = change.weight_change[e.layer]?.[e.to]?.[e.from] ?? 0;
    const s = changeStroke(c);
    return { stroke: s.sign === null ? FAINT : { tone: s.sign, width: s.width, opacity: s.opacity }, c, mutated: false, fromOther: false };
  }
  return {
    stroke: { tone: signOf(e.weight), width: edgeWidth(e.weight), opacity: edgeOpacity(e.weight) },
    c: null,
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
  /** What to emphasise: the hovered thing, else the selected one. */
  focus: Focus;
  /** The selected connection, drawn opaque and wider. */
  selected: Focus;
  /** The strongest contributors into the selected output (N13), as connection keys. */
  paths: Set<string> | null;
  onHover: (f: Focus, event?: MouseEvent) => void;
}

/**
 * The connections, as curves. They only change when the network, the mode, the focus, the
 * selection or the lit paths do, not on every frame. Each weight has a visible curve and a wider
 * transparent "hit" curve on top, so a hair-thin weight can still be pointed at and clicked.
 */
const Edges = memo(function Edges({ network, nodes, gap, mode, change, mutation, focus, selected, paths, onHover }: EdgesProps) {
  const toggleConnection = useSelection((s) => s.toggleConnection);
  const edges = useMemo(() => collectEdges(network), [network]);
  const layers = network.layer_sizes.length;
  return (
    <g className="net-edges">
      {edges.map((e) => {
        const a = nodes[e.layer]?.[e.from];
        const b = nodes[e.layer + 1]?.[e.to];
        if (!a || !b) return null;
        const key = edgeKey(e.layer, e.from, e.to);
        const { stroke, c, mutated, fromOther } = strokeFor(mode, e, change, mutation);
        const related = isRelated(focus, e);
        const onPath = paths !== null && paths.has(key);
        const isSelected = sameEdge(selected, e);
        const ref = { layer: e.layer, from: e.from, to: e.to };
        const d = edgePath(a, b, nodeRadius(e.layer, layers, gap), nodeRadius(e.layer + 1, layers, gap));
        return (
          <g key={key}>
            <path
              d={d}
              className={`net-edge net-edge-${stroke.tone}${related || onPath ? "" : " net-dim"}${isSelected ? " net-edge-selected" : ""}`}
              strokeWidth={stroke.width + (isSelected ? 2 : 0)}
              strokeOpacity={isSelected ? 1 : lineOpacity(stroke.opacity, focus !== null, related, onPath)}
              data-testid={`net-edge-${key}`}
              data-weight={e.weight}
              data-change={c ?? undefined}
              data-mutated={mode === "mutation" && mutation ? mutated : undefined}
              data-from-other={mode === "mutation" && mutation ? fromOther : undefined}
              data-selected={isSelected}
              data-path={onPath || undefined}
            />
            <path
              d={d}
              className="net-edge-hit"
              data-testid={`net-hit-${key}`}
              aria-label={edgeDescription(e.layer, e.from, e.to, layers, e.weight)}
              onMouseEnter={(event) => onHover({ kind: "edge", ...ref }, event)}
              onMouseMove={(event) => onHover({ kind: "edge", ...ref }, event)}
              onMouseLeave={() => onHover(null)}
              onClick={() => toggleConnection(ref)}
            />
          </g>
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
 * before it did: `network-legend` (weights), `network-change-legend`, `network-mutation-legend`.
 */
function Legend({
  mode,
  change,
  mutation,
  lit,
  atStep,
}: {
  mode: LineMode;
  change: CheckpointDiff | null;
  mutation: MutationView | null;
  /** The selected output's name while its strongest contributors are lit, else null. */
  lit: string | null;
  /** The earlier step being looked at, or null for the present: the words "now" follow it. */
  atStep: number | null;
}) {
  const when = atStep === null ? "now" : `at step ${atStep}`;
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
        {counts.biases > 0 && <Item swatch={<span className="net-legend-mutated" aria-hidden="true" />}>mutated bias</Item>}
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
        <span className="net-legend-item">
          thicker = bigger change (largest: {change.max_abs_delta}); unchanged weights are drawn faint
        </span>
        {circles}
      </div>
    );
  }
  return (
    <div className="net-legend" data-testid="network-legend">
      <Item swatch={<Swatch tone="pos" />}>positive weight</Item>
      <Item swatch={<Swatch tone="neg" />}>negative weight</Item>
      <Item swatch={<Swatch tone="pos" width={0.8} />}>thin = small |weight|, thick = large</Item>
      {lit !== null && <Item swatch={<Swatch tone="pos" width={2} />}>bright = the 4 strongest pulls on {lit} {when}</Item>}
      {circles}
    </div>
  );
}

/** A floating card's rows: a label and a number (or a word). */
type Rows = [string, string][];

/**
 * The network diagram: one column of circles per layer and one curve per weight. A curve's colour
 * and thickness follow "Lines show" (the weight, its change since the previous checkpoint, or a GA
 * child's mutation); a circle's fill is the neuron's current activation. Every number is computed
 * by Python (the weights arrive once, the trace and the receipts in every frame); this only draws
 * them. Hovering shows the exact values in a floating card and in the read-out line, and fades
 * everything unrelated; with an output selected, its four strongest contributors stay lit (N13).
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
  /** The receipts of the shown step (task 2.10), for the lit contributors and the card. */
  explain?: Explanation | null;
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

  // The strongest contributors into the selected output, one layer back, from Python's receipt
  // (N13). Not while pointing at something else (hovering it here or peeking at it from the
  // inspector): then that thing has the stage. (Hovering the
  // selected output itself keeps them: right after the click the pointer is still on it.)
  const m = output === null ? null : output === "steer" ? 0 : 1;
  const receipt = m === null ? null : (explain?.receipts[m] ?? null);
  const hoverElsewhere = pointed !== null && !sameThing(pointed, selected);
  const pathKeys =
    m !== null && receipt !== null && !hoverElsewhere ? strongestInto(receipt.contributions, m, layers - 2).join(",") : "";
  const paths = useMemo(() => (pathKeys === "" ? null : new Set(pathKeys.split(","))), [pathKeys]);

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
      if (f.layer === 0) return { title, rows: [["value", num(a, 4)]] };
      const fn = network.activations[f.layer - 1] ?? "f";
      const rows: Rows = [
        ["bias b", num(network.biases[f.layer - 1]?.[f.index] ?? 0, 4)],
        ["z = Σ w·a + b", num(trace.weighted_sums[f.layer - 1]?.[f.index] ?? 0, 4)],
        [`${fn}(z)`, num(a, 4)],
      ];
      if (mode === "mutation" && mutation?.bias_mutated[f.layer - 1]?.[f.index]) rows.push(["bias", "mutated"]);
      return { title, rows };
    }
    const rows: Rows = [
      ["weight w", num(network.weights[f.layer]?.[f.to]?.[f.from] ?? 0, 4)],
      ["source value a", num(trace.activations[f.layer]?.[f.from] ?? 0, 4)],
    ];
    // What it carries now, w × a: Python sends it for the connections into the outputs.
    const carries = f.layer === layers - 2 ? explain?.receipts[f.to]?.contributions[f.from] : undefined;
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
      <p className="net-intro">
        The network of car {car + 1}: {sizes.join(" → ")} neurons, {parameters} numbers. Each line is one weight, each
        circle one neuron; a circle shows its value {atStep === null ? "right now" : `at step ${atStep}`}.
      </p>
      <svg
        viewBox={`0 0 ${FRAME.width} ${FRAME.height}`}
        className="net-svg"
        role="img"
        aria-label={`The network of car ${car + 1}`}
        data-testid="network-diagram"
        data-mode={mode}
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

        <Edges
          network={network}
          nodes={nodes}
          gap={gap}
          mode={mode}
          change={change}
          mutation={mutation}
          focus={focus}
          selected={selected}
          paths={paths}
          onHover={onHover}
        />

        {nodes.map((column, layer) =>
          column.map((p, index) => {
            const a = trace.activations[layer]?.[index] ?? 0;
            const fill = nodeFill(a);
            const r = nodeRadius(layer, layers, gap);
            const isSelected =
              selected !== null && selected.kind === "node" && selected.layer === layer && selected.index === index;
            const isFocus = focus !== null && focus.kind === "node" && focus.layer === layer && focus.index === index;
            const biasMutated = mode === "mutation" && layer > 0 && (mutation?.bias_mutated[layer - 1]?.[index] ?? false);
            return (
              <g
                key={`${layer}-${index}`}
                className={`net-node${isSelected ? " net-node-selected" : ""}${isFocus ? " net-node-focus" : ""}`}
                data-testid={`net-node-${layer}-${index}`}
                data-activation={a}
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
                {biasMutated && <circle cx={p.x} cy={p.y} r={r + 3.5} className="net-node-mutated" />}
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
          return (
            <g key={`in-${k}`} className="net-io">
              <text x={p.x - 110} y={p.y + 4.5} textAnchor="end" className="net-label">
                {nodeLabel(0, k, layers)}
              </text>
              <text x={p.x - 65} y={p.y + 4.5} textAnchor="end" className="net-value" data-testid={`net-input-${k}`} data-value={v}>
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
            </g>
          );
        })}

        {/* Outputs: name, value, a signed bar and the meaning in words. */}
        {nodes[layers - 1]?.map((p, k) => {
          const v = trace.activations[layers - 1]?.[k] ?? 0;
          const x0 = p.x + 24;
          const w = 118;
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
              <text x={x0} y={p.y + 23} className="net-colsub" data-testid={`net-words-${k}`}>
                {words}
              </text>
            </g>
          );
        })}
      </svg>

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
      <Legend mode={mode} change={change} mutation={mutation} lit={paths !== null && output !== null ? (output === "steer" ? "Steer" : "Throttle") : null} atStep={atStep} />
    </div>
  );
}
