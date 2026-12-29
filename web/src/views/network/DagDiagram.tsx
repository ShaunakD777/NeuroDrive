import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from "react";

import type { DagCheckpointDiff, DagExplanation, DagNetworkMessage, DagNetworkTrace } from "../../api/generated";
import { useSelection } from "../../state/selection";
import { describeSteer } from "./curve";
import {
  changeSummary,
  dagColumnTitle,
  dagNodeAt,
  dagNodeDescription,
  dagNodeLabel,
  dagParameters,
  dagRoutes,
  dagStroke,
  type DagLayout,
  type DagLineMode,
  type DagNode,
  type DagStroke,
  type DagWire,
  flowScales,
} from "./dagLayout";
import { DIAGRAM_FRAME as FRAME, describeThrottle, lineOpacity, nodeFill, num, whenShown } from "./networkLayout";
import { RealMark } from "./RealMark";
import { WhatIfNote } from "./WhatIfNote";

/** Flow and the lit routes follow the frames at most 15 times a second, as in the layered diagram (ADR-068). */
const FLOW_INTERVAL_MS = 66;

/** `value`, changed at most once every `ms` milliseconds (the newest value always arrives). */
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

type Focus = { kind: "node"; id: number } | { kind: "wire"; key: string } | null;

const sameFocus = (a: Focus, b: Focus): boolean =>
  a !== null && b !== null && (a.kind === "node" ? b.kind === "node" && a.id === b.id : b.kind === "wire" && a.key === b.key);

/** True when the thing in focus touches this wire (so the others can fade). */
function related(focus: Focus, w: DagWire): boolean {
  if (focus === null) return true;
  if (focus.kind === "wire") return focus.key === w.key;
  return focus.id === w.source || focus.id === w.target;
}

function Swatch({ tone, width = 2.5, dashed = false }: { tone: DagStroke["tone"]; width?: number; dashed?: boolean }) {
  return (
    <svg width="30" height="12" aria-hidden="true">
      <path d="M1 10C13 10 17 2 29 2" className={`net-edge net-edge-${tone}${dashed ? " net-edge-new" : ""}`} strokeWidth={width} />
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

function Legend({
  mode,
  change,
  lit,
  when,
}: {
  mode: DagLineMode;
  change: DagCheckpointDiff | null;
  lit: string | null;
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
  const routes = lit !== null && (
    <Item swatch={<Swatch tone="pos" width={2} />}>bright = the strongest routes from the inputs to {lit} {when}</Item>
  );
  if (mode === "change" && change !== null) {
    return (
      <div className="net-legend" data-testid="dag-change-legend" data-new-nodes={change.new_nodes.length}>
        <Item swatch={<Swatch tone="pos" dashed />}>dashed = grown since unit {change.from_unit} (its colour: the sign of its weight)</Item>
        {change.new_nodes.length > 0 && <Item swatch={<span className="net-legend-mutated" aria-hidden="true" />}>new neuron</Item>}
        <Item swatch={<Swatch tone="pos" />}>weight increased</Item>
        <Item swatch={<Swatch tone="neg" />}>decreased</Item>
        <span className="net-legend-item" data-testid="dag-change-summary">
          {changeSummary(change)}; thicker = bigger change (largest: {change.max_abs_delta}); unchanged weights are drawn faint
        </span>
        {circles}
      </div>
    );
  }
  if (mode === "flow") {
    return (
      <div className="net-legend" data-testid="dag-flow-legend">
        <Item swatch={<Swatch tone="pos" />}>carries a positive amount {when} (weight × value)</Item>
        <Item swatch={<Swatch tone="neg" />}>a negative amount</Item>
        <Item swatch={<Swatch tone="pos" width={0.8} />}>thicker = more, among the wires into the same column</Item>
        {routes}
        {circles}
      </div>
    );
  }
  return (
    <div className="net-legend" data-testid="dag-legend">
      <Item swatch={<Swatch tone="pos" />}>positive weight</Item>
      <Item swatch={<Swatch tone="neg" />}>negative weight</Item>
      <Item swatch={<Swatch tone="pos" width={0.8} />}>thin = small |weight|, thick = large</Item>
      {routes}
      {circles}
    </div>
  );
}

type Rows = [string, string][];

/**
 * The diagram of a DAG network (a NEAT checkpoint, task 9B.5, ADR-081): one column per depth
 * (inputs left, outputs right), one curve per wire, including skip wires that cross a column. A
 * curve's colour and thickness follow "Lines show" (the weight, what it carries now, or what
 * changed since the previous checkpoint); a circle's fill is the node's value. Every number is
 * Python's (the network once, the values and each wire's w × a in every frame); the layout is
 * presentation only (`dagLayout.ts`). The selection store's neuron is {layer: column, index:
 * row}, so inputs and outputs are selected exactly as in the layered diagram.
 */
export function DagDiagram({
  msg,
  layout,
  trace,
  explain,
  car,
  atStep = null,
  mode = "weights",
  change = null,
  real = null,
}: {
  msg: DagNetworkMessage;
  layout: DagLayout;
  trace: DagNetworkTrace;
  explain: DagExplanation | null;
  car: number;
  atStep?: number | null;
  mode?: DagLineMode;
  change?: DagCheckpointDiff | null;
  /** The real car's own values, given only while `trace` and `explain` answer a what-if (limitation LV.3). */
  real?: DagNetworkTrace | null;
}) {
  const [hover, setHover] = useState<Focus>(null);
  const [tip, setTip] = useState<{ x: number; y: number } | null>(null);
  const [wire, setWire] = useState<string | null>(null);
  const neuron = useSelection((s) => s.neuron);
  const output = useSelection((s) => s.output);
  const toggleNeuron = useSelection((s) => s.toggleNeuron);
  const peek = useSelection((s) => s.peek);
  const columns = layout.columns.length;
  const selectedNode = dagNodeAt(layout, neuron);
  const selected: Focus = selectedNode !== null ? { kind: "node", id: selectedNode.id } : wire !== null ? { kind: "wire", key: wire } : null;
  const peekNode = dagNodeAt(layout, peek);
  const pointed: Focus = hover ?? (peekNode === null ? null : { kind: "node", id: peekNode.id });
  const focus = pointed ?? selected;

  const value = (slot: number) => trace.values[slot] ?? 0;
  const own = (slot: number) => real?.values[slot] ?? value(slot);
  const sum = (slot: number) => trace.weighted_sums[slot - msg.n_inputs] ?? 0;
  const label = (id: number) => dagNodeLabel(id, msg.n_inputs, msg.n_outputs);

  const contributions = useThrottled(explain?.contributions ?? null, FLOW_INTERVAL_MS);
  const m = output === null ? null : output === "steer" ? 0 : 1;
  const hoverElsewhere = pointed !== null && !sameFocus(pointed, selected);
  const pathKeys =
    m === null || contributions === null || hoverElsewhere ? "" : dagRoutes(msg, contributions, msg.n_inputs + m).join(",");
  const paths = useMemo(() => (pathKeys === "" ? null : new Set(pathKeys.split(","))), [pathKeys]);
  const flow = useMemo(
    () => (mode !== "flow" || contributions === null ? null : { contributions, scales: flowScales(layout, contributions) }),
    [mode, contributions, layout],
  );

  const onHover = useCallback((f: Focus, event?: MouseEvent) => {
    setHover(f);
    setTip(f !== null && event ? { x: event.clientX, y: event.clientY } : null);
  }, []);

  const wireByKey = useMemo(() => new Map(layout.wires.map((w) => [w.key, w])), [layout]);
  const describeNode = (n: DagNode): string =>
    n.kind === "input"
      ? dagNodeDescription(label(n.id), value(n.slot), null, null, null)
      : dagNodeDescription(
          label(n.id),
          value(n.slot),
          sum(n.slot),
          msg.biases[n.slot - msg.n_inputs] ?? 0,
          msg.activations[n.slot - msg.n_inputs] ?? null,
        );
  const describe = (f: NonNullable<Focus>): string => {
    if (f.kind === "node") {
      const n = layout.byId.get(f.id);
      return n === undefined ? "" : describeNode(n);
    }
    const w = wireByKey.get(f.key);
    return w === undefined ? "" : `${label(w.source)} → ${label(w.target)}: weight ${num(w.weight, 4)}`;
  };
  const readFocus = hover ?? selected;
  const readout =
    readFocus === null
      ? "Hover over a circle or a line to see its exact values; click to keep it selected."
      : `${sameFocus(readFocus, selected) ? "Selected: " : ""}${describe(readFocus)}`;

  const card = (f: NonNullable<Focus>): { title: string; rows: Rows } => {
    if (f.kind === "node") {
      const n = layout.byId.get(f.id);
      if (n === undefined) return { title: "", rows: [] };
      const ownRows: Rows = real === null ? [] : [["the real car", num(own(n.slot), 4)]];
      if (n.kind === "input") return { title: label(n.id), rows: [["value", num(value(n.slot), 4)], ...ownRows] };
      const k = n.slot - msg.n_inputs;
      const rows: Rows = [
        ["depth", String(n.depth)],
        ["bias b", num(msg.biases[k] ?? 0, 4)],
        ["z = Σ w·a + b", num(sum(n.slot), 4)],
        [`${msg.activations[k] ?? "f"}(z)`, num(value(n.slot), 4)],
        ...ownRows,
      ];
      if (change !== null && mode === "change") rows.push(["since unit " + change.from_unit, change.bias_new[k] ? "new neuron" : `bias ${num(change.bias_delta[k] ?? 0, 4)}`]);
      return { title: label(n.id), rows };
    }
    const w = wireByKey.get(f.key);
    if (w === undefined) return { title: "", rows: [] };
    const rows: Rows = [
      ["weight w", num(w.weight, 4)],
      ["source value a", num(value(layout.byId.get(w.source)?.slot ?? 0), 4)],
    ];
    const carries = explain?.contributions[w.index];
    if (carries !== undefined) rows.push(["carries w × a", num(carries, 4)]);
    if (change !== null && mode === "change")
      rows.push([`since unit ${change.from_unit}`, change.wire_new[w.index] ? "new wire" : `changed by ${num(change.weight_delta[w.index] ?? 0, 4)}`]);
    return { title: `${label(w.source)} → ${label(w.target)}`, rows };
  };
  const shown = hover !== null && tip !== null ? card(hover) : null;

  const hidden = msg.node_ids.length - msg.n_inputs - msg.n_outputs;
  const subhead = (c: number): string => {
    if (c === 0) return "what the car senses";
    const acts = new Set(layout.columns[c]?.map((id) => msg.activations[(layout.byId.get(id)?.slot ?? 0) - msg.n_inputs] ?? ""));
    return `${[...acts].join(", ")}${c === columns - 1 ? " · the action" : ""}`;
  };
  const newNodes = new Set(mode === "change" && change !== null ? change.new_nodes : []);

  return (
    <div className="net-diagram">
      <WhatIfNote on={real !== null} car={car} marks>
        <p className="net-intro" data-testid="dag-intro">
          The evolved network of car {car + 1}: {msg.n_inputs} inputs, {hidden} hidden neuron{hidden === 1 ? "" : "s"} and{" "}
          {msg.n_outputs} outputs joined by {msg.weights.length} wires, {dagParameters(msg)} numbers. NEAT grew it, so it has no
          layers: each neuron stands in the column of its depth, and a wire may skip columns. Hidden neurons keep their NEAT id
          in every checkpoint; a circle shows its value {atStep === null ? "right now" : `at step ${atStep}`}.
        </p>
      </WhatIfNote>
      <svg
        viewBox={`0 0 ${FRAME.width} ${FRAME.height}`}
        className="net-svg"
        role="img"
        aria-label={`The evolved network of car ${car + 1}`}
        data-testid="dag-diagram"
        data-mode={mode}
        data-columns={columns}
        data-whatif={real !== null || undefined}
        onMouseLeave={() => onHover(null)}
      >
        {layout.columns.map((ids, c) => {
          const x = layout.byId.get(ids[0] ?? -1)?.x ?? 0;
          return (
            <g key={`head-${c}`}>
              <text x={x} y={18} textAnchor="middle" className="net-colhead" data-testid={`dag-colhead-${c}`}>
                {dagColumnTitle(c, columns - 1, ids.length)}
              </text>
              <text x={x} y={35} textAnchor="middle" className="net-colsub">
                {subhead(c)}
              </text>
            </g>
          );
        })}
        <text x={FRAME.width / 2} y={FRAME.height - 12} textAnchor="middle" className="net-colsub" data-testid="dag-params">
          {msg.weights.length} weights + {msg.biases.length} biases = {dagParameters(msg)} numbers
        </text>

        <g className={`net-edges${flow !== null ? " net-edges-live" : ""}`}>
          {[...layout.wires]
            .sort((a, b) => Math.abs(a.weight) - Math.abs(b.weight) || a.index - b.index)
            .map((w) => {
              const s = dagStroke(mode, w, flow, change);
              const rel = related(focus, w);
              const onPath = paths !== null && paths.has(w.key);
              const isSelected = wire === w.key;
              return (
                <path
                  key={w.key}
                  d={w.d}
                  className={`net-edge net-edge-${s.tone}${s.dashed ? " net-edge-new" : ""}${rel || onPath ? "" : " net-dim"}${isSelected ? " net-edge-selected" : ""}`}
                  strokeWidth={s.width + (isSelected ? 2 : 0)}
                  strokeOpacity={isSelected ? 1 : lineOpacity(s.opacity, focus !== null, rel, onPath)}
                  data-testid={`dag-edge-${w.key}`}
                  data-weight={w.weight}
                  data-carries={flow !== null ? (flow.contributions[w.index] ?? 0) : undefined}
                  data-new={mode === "change" && change !== null ? s.dashed : undefined}
                  data-path={onPath || undefined}
                  data-selected={isSelected}
                />
              );
            })}
        </g>
        <g className="net-edge-hits">
          {layout.wires.map((w) => (
            <path
              key={w.key}
              d={w.d}
              className="net-edge-hit"
              data-testid={`dag-hit-${w.key}`}
              aria-label={`${label(w.source)} → ${label(w.target)}: weight ${num(w.weight, 4)}`}
              onMouseEnter={(event) => onHover({ kind: "wire", key: w.key }, event)}
              onMouseMove={(event) => onHover({ kind: "wire", key: w.key }, event)}
              onMouseLeave={() => onHover(null)}
              onClick={() => {
                setWire((k) => (k === w.key ? null : w.key));
                if (neuron !== null) toggleNeuron(neuron, columns); // a wire replaces the neuron selection
              }}
            />
          ))}
        </g>

        {layout.nodes.map((n) => {
          const a = value(n.slot);
          const fill = nodeFill(a);
          const isSelected = selectedNode !== null && selectedNode.id === n.id;
          const isFocus = focus !== null && focus.kind === "node" && focus.id === n.id;
          return (
            <g
              key={n.id}
              className={`net-node${isSelected ? " net-node-selected" : ""}${isFocus ? " net-node-focus" : ""}`}
              data-testid={`dag-node-${n.id}`}
              data-column={n.column}
              data-row={n.row}
              data-value={a}
              data-selected={isSelected}
              data-new={newNodes.has(n.id) || undefined}
              role="button"
              aria-pressed={isSelected}
              aria-label={label(n.id)}
              onMouseEnter={(event) => onHover({ kind: "node", id: n.id }, event)}
              onMouseMove={(event) => onHover({ kind: "node", id: n.id }, event)}
              onMouseLeave={() => onHover(null)}
              onClick={() => {
                setWire(null);
                toggleNeuron({ layer: n.column, index: n.row }, columns);
              }}
            >
              {isSelected && <circle cx={n.x} cy={n.y} r={n.r + 6} className="net-node-halo" />}
              <circle cx={n.x} cy={n.y} r={n.r} className="net-node-base" />
              <circle cx={n.x} cy={n.y} r={n.r} className={fill.sign === "pos" ? "net-fill-pos" : "net-fill-neg"} fillOpacity={fill.opacity} />
              <circle cx={n.x} cy={n.y} r={n.r} className="net-node-ring" />
              {newNodes.has(n.id) && <circle cx={n.x} cy={n.y} r={n.r + 3.5} className="net-node-mutated" />}
              {n.kind === "hidden" && (
                <text x={n.x} y={n.y - n.r - 5} textAnchor="middle" className="net-colsub dag-node-id">
                  {n.id}
                </text>
              )}
            </g>
          );
        })}

        {/* Inputs: name, value and a small bar, as in the layered diagram. */}
        {layout.columns[0]?.map((id) => {
          const n = layout.byId.get(id);
          if (n === undefined) return null;
          const v = value(n.slot);
          const signed = id === 6; // the heading error, in (−1, 1]; the rays and the speed are in [0, 1]
          const x0 = n.x - 58;
          const w = 40;
          return (
            <g key={`in-${id}`} className="net-io">
              <text x={n.x - 110} y={n.y + 4.5} textAnchor="end" className="net-label">
                {label(id)}
              </text>
              <text x={n.x - 65} y={n.y + 4.5} textAnchor="end" className={own(n.slot) === v ? "net-value" : "net-value net-value-tried"} data-testid={`dag-input-${id}`} data-value={v}>
                {num(v)}
              </text>
              <rect x={x0} y={n.y - 3} width={w} height={6} rx={1.5} className="net-bar-track" />
              {signed ? (
                <>
                  <rect
                    x={v >= 0 ? x0 + w / 2 : x0 + w / 2 - Math.min(1, -v) * (w / 2)}
                    y={n.y - 3}
                    width={Math.min(1, Math.abs(v)) * (w / 2)}
                    height={6}
                    rx={1.5}
                    className={v < 0 ? "net-fill-neg" : "net-fill-pos"}
                  />
                  <line x1={x0 + w / 2} x2={x0 + w / 2} y1={n.y - 5} y2={n.y + 5} className="net-bar-zero" />
                </>
              ) : (
                <rect x={x0} y={n.y - 3} width={Math.max(0, Math.min(1, v)) * w} height={6} rx={1.5} className="net-fill-pos" />
              )}
              <RealMark own={own(n.slot)} shown={v} x0={x0} width={w} y={n.y} signed={signed} testId={`dag-real-in-${id}`} />
            </g>
          );
        })}

        {/* Outputs: name, value, a signed bar and the meaning in words. */}
        {layout.columns[columns - 1]?.map((id) => {
          const n = layout.byId.get(id);
          if (n === undefined) return null;
          const k = id - msg.n_inputs;
          const v = value(n.slot);
          const x0 = n.x + 24;
          const w = 118;
          return (
            <g key={`out-${id}`} className="net-io">
              <text x={x0} y={n.y - 9} className="net-outname">
                {label(id)}
              </text>
              <text x={x0 + w} y={n.y - 9} textAnchor="end" className="net-outvalue" data-testid={`dag-output-${k}`} data-value={v}>
                {num(v)}
              </text>
              <rect x={x0} y={n.y - 2} width={w} height={7} rx={1.5} className="net-bar-track" />
              <rect
                x={v >= 0 ? x0 + w / 2 : x0 + w / 2 - Math.min(1, -v) * (w / 2)}
                y={n.y - 2}
                width={Math.min(1, Math.abs(v)) * (w / 2)}
                height={7}
                rx={1.5}
                className={v < 0 ? "net-fill-neg" : "net-fill-pos"}
              />
              <line x1={x0 + w / 2} x2={x0 + w / 2} y1={n.y - 5} y2={n.y + 8} className="net-bar-zero" />
              <RealMark own={own(n.slot)} shown={v} x0={x0} width={w} y={n.y + 1.5} signed testId={`dag-real-out-${k}`} />
              <text x={x0} y={n.y + 23} className="net-colsub">
                {k === 0 ? describeSteer(v) : k === 1 ? describeThrottle(v) : ""}
              </text>
            </g>
          );
        })}
      </svg>

      {shown !== null && tip !== null && (
        <div
          className="net-tip"
          style={{ left: Math.min(tip.x + 14, window.innerWidth - 260), top: Math.min(tip.y + 16, window.innerHeight - 150) }}
          data-testid="dag-tip"
        >
          <h5>{shown.title}</h5>
          {shown.rows.map(([name, text]) => (
            <div className="net-tip-row" key={name}>
              <span>{name}</span>
              <span className="net-tip-num">{text}</span>
            </div>
          ))}
        </div>
      )}

      <p className="net-readout" data-testid="dag-readout">
        {readout}
      </p>
      <Legend mode={mode} change={change} lit={paths !== null && output !== null ? (output === "steer" ? "Steer" : "Throttle") : null} when={whenShown(atStep, real !== null)} />
    </div>
  );
}
