import { useMemo, useState } from "react";

import type { ToyCheckpointResponse } from "../../api/generated";
import { edgePath, layoutNodes, num } from "../network/networkLayout";
import { formatNumber, glowStroke, stepDirection, toyNodeRadius } from "./charts";
import { Figure, Plot, useBox } from "./Plot";

const HEIGHT = 280;
/** The columns spread over at most this width, centred in a wider panel (step X1). */
const MAX_WIDTH = 560;
const MARGIN = { marginX: 44, marginY: 44 };
/** The column headings' baselines: the name in capitals, then the neuron count (step X4). */
const HEAD_Y = 13;
const SUB_Y = 28;

interface Edge {
  layer: number;
  from: number;
  to: number;
}

function edgeName(e: Edge): string {
  return `W${e.layer + 1}[${e.to},${e.from}]`;
}

/** Column heading; short forms ("in", "h2", "out") when many columns share the width. */
function columnName(layer: number, layers: number): string {
  const short = layers > 4;
  if (layer === 0) return short ? "in" : "inputs";
  if (layer === layers - 1) return short ? "out" : "output";
  return short ? `h${layer}` : `hidden ${layer}`;
}

/** The neuron count under a heading: "16 neurons", "1 input". */
function columnCount(layer: number, layers: number, size: number): string {
  const noun = layer === 0 ? "input" : layer === layers - 1 ? "output" : "neuron";
  return `${size} ${noun}${size === 1 ? "" : "s"}`;
}

/**
 * The network of one toy checkpoint, with every connection glowing by the size of its loss
 * gradient (task 3.8): brightness and thickness from the server's glow |dL/dw| / max|dL/dW|,
 * colour from the direction the next gradient-descent step moves the weight (blue: larger,
 * orange: smaller). Hover a connection to read its weight and gradient. The browser computes
 * nothing about the network; all numbers come from the server. Drawn at its real size (step X1),
 * in the Network view's look since step X4: connections are the diagram's level-ended Bézier
 * curves (`edgePath`) and a node's radius follows the row spacing g, r = min(7, max(2.5, 0.4·g)).
 */
export function ToyNetwork({ toy }: { toy: ToyCheckpointResponse }) {
  const [hover, setHover] = useState<Edge | null>(null);
  const [ref, box] = useBox(HEIGHT, { top: 0, right: 0, bottom: 0, left: 0 });
  const sizes = toy.network.layer_sizes;
  const frameWidth = Math.min(Math.max(box.width, 2 * MARGIN.marginX + 1), MAX_WIDTH);
  const offset = Math.max(0, (box.width - frameWidth) / 2);
  const nodes = useMemo(() => layoutNodes(sizes, { width: frameWidth, height: HEIGHT, ...MARGIN }), [sizes, frameWidth]);
  const widest = Math.max(...sizes);
  const radius = toyNodeRadius(widest > 1 ? (HEIGHT - 2 * MARGIN.marginY) / (widest - 1) : HEIGHT);
  const edges = useMemo(() => {
    const list: Edge[] = [];
    toy.glow.forEach((matrix, layer) =>
      matrix.forEach((row, to) => row.forEach((_, from) => list.push({ layer, from, to }))),
    );
    // Faint edges first, so the bright ones are drawn on top.
    return list.sort((a, b) => toy.glow[a.layer][a.to][a.from] - toy.glow[b.layer][b.to][b.from]);
  }, [toy]);

  const readout = hover
    ? (() => {
        const w = toy.network.weights[hover.layer][hover.to][hover.from];
        const g = toy.weight_gradients[hover.layer][hover.to][hover.from];
        const glow = toy.glow[hover.layer][hover.to][hover.from];
        const way = stepDirection(g) === "pos" ? "grow" : stepDirection(g) === "neg" ? "shrink" : "stay";
        return `${edgeName(hover)}: weight ${num(w, 3)}, gradient ${formatNumber(g)} (glow ${glow.toFixed(2)}): the next step makes it ${way}.`;
      })()
    : "Hover a connection to read its weight and gradient.";

  return (
    <Figure testId="toy-network" title={`Where learning pushes (epoch ${toy.unit})`}>
      <Plot
        plotRef={ref}
        box={box}
        label={`Network ${sizes.join("-")} at epoch ${toy.unit}; connections glow by gradient size`}
        onMouseLeave={() => setHover(null)}
      >
        <g transform={`translate(${offset} 0)`}>
        {sizes.map((size, layer) => (
          <g key={layer}>
            <text className="toy-colhead" x={nodes[layer][0].x} y={HEAD_Y} textAnchor="middle">
              {columnName(layer, sizes.length)}
            </text>
            <text className="toy-colsub" x={nodes[layer][0].x} y={SUB_Y} textAnchor="middle">
              {columnCount(layer, sizes.length, size)}
            </text>
          </g>
        ))}
        <g>
          {edges.map((e) => {
            const a = nodes[e.layer][e.from];
            const b = nodes[e.layer + 1][e.to];
            const glow = toy.glow[e.layer][e.to][e.from];
            const { opacity, width } = glowStroke(glow);
            const dir = stepDirection(toy.weight_gradients[e.layer][e.to][e.from]);
            const isHover = hover !== null && edgeName(hover) === edgeName(e);
            const d = edgePath(a, b, radius, radius);
            return (
              <g key={edgeName(e)}>
                <path
                  className={`toy-edge toy-edge-${dir}${isHover ? " toy-edge-hover" : ""}`}
                  data-testid="toy-edge"
                  data-name={edgeName(e)}
                  data-glow={glow}
                  d={d}
                  strokeWidth={width}
                  strokeOpacity={opacity}
                />
                <path className="toy-edge-hit" d={d} onMouseEnter={() => setHover(e)} />
              </g>
            );
          })}
        </g>
        {nodes.map((column, layer) =>
          column.map((p, i) => (
            <circle key={`${layer}-${i}`} className="toy-node" cx={p.x} cy={p.y} r={radius} />
          )),
        )}
        </g>
      </Plot>
      <p className="toy-readout" data-testid="toy-network-readout">
        {readout}
      </p>
      <div className="toy-legend">
        <span className="toy-legend-item">
          <span className="toy-swatch toy-swatch-pos" /> next step makes the weight larger
        </span>
        <span className="toy-legend-item">
          <span className="toy-swatch toy-swatch-neg" /> smaller
        </span>
        <span className="toy-legend-item" data-testid="toy-max-gradient">
          brightest = largest |dL/dw| = {formatNumber(toy.max_gradient)}
        </span>
      </div>
    </Figure>
  );
}
