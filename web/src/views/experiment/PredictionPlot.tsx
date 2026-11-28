import { useMemo, useState, type MouseEvent } from "react";

import type { ToyCheckpointResponse } from "../../api/generated";
import { ChartHover } from "./ChartHover";
import { divergingMix, extent, formatNumber, linePath, linearScale, nearestIndex, niceTicks, tickCount, yAxisMargin } from "./charts";
import { Figure, Plot, pointerIn, useBox, XAxis, YAxis } from "./Plot";

const HEIGHT = 260;
const M = { left: 48, right: 16, top: 14, bottom: 40 };

/**
 * What the network believes at one checkpoint, next to the data it learns from. One input (line,
 * sine): the data as ringed dots and the network's output over x as a 2 px line in the first
 * series colour (step X4). Two inputs (XOR, spirals):
 * a colour map of the output over the plane (orange towards the lower label, blue towards the
 * higher, grey halfway) with the data points on top. Every value comes from the server. It shows
 * a prediction, not an objective, so it carries no objective badge (step X1).
 */
export function PredictionPlot({ toy }: { toy: ToyCheckpointResponse }) {
  return (
    <Figure
      testId="prediction-plot"
      data={{ "data-loss": toy.loss }}
      title={`What the network predicts (epoch ${toy.unit}, loss ${formatNumber(toy.loss)})`}
    >
      {toy.prediction_curve ? <Curve toy={toy} curve={toy.prediction_curve} /> : <PlaneMap toy={toy} />}
    </Figure>
  );
}

function Curve({ toy, curve }: { toy: ToyCheckpointResponse; curve: number[] }) {
  const [hover, setHover] = useState<number | null>(null);
  // The y range and ticks depend on the data only; the left margin fits the longest tick label.
  const { y0, y1, yTicks } = useMemo(() => {
    const [lo, hi] = extent([...toy.data_y, ...curve]);
    const pad = (hi - lo) * 0.06 || 1;
    return { y0: lo - pad, y1: hi + pad, yTicks: niceTicks(lo - pad, hi + pad) };
  }, [toy, curve]);
  const [ref, box] = useBox(HEIGHT, { ...M, left: yAxisMargin(yTicks.map(formatNumber), M.left) });
  const { x, y, xTicks } = useMemo(() => {
    const [x0, x1] = extent(toy.grid_x);
    return {
      x: linearScale(x0, x1, box.left, box.right),
      y: linearScale(y0, y1, box.bottom, box.top),
      xTicks: niceTicks(x0, x1, tickCount(box.right - box.left)),
    };
  }, [toy, y0, y1, box.left, box.right, box.top, box.bottom]);

  function onMove(event: MouseEvent<SVGRectElement>) {
    const gx = linearScale(box.left, box.right, toy.grid_x[0], toy.grid_x[toy.grid_x.length - 1])(pointerIn(event).x);
    setHover(nearestIndex(toy.grid_x, gx));
  }

  return (
    <>
      <Plot
        plotRef={ref}
        box={box}
        label={`Network output over x at epoch ${toy.unit}, drawn over ${toy.data_y.length} data points`}
        overlay={
          hover !== null && (
            <ChartHover x={x(toy.grid_x[hover])} y={box.top} width={box.width} testId="prediction-hover">
              x {formatNumber(toy.grid_x[hover])} → network {formatNumber(curve[hover])}
            </ChartHover>
          )
        }
      >
        <YAxis box={box} scale={y} ticks={yTicks} format={formatNumber} />
        <XAxis box={box} scale={x} ticks={xTicks} format={formatNumber} label="input x" />
        {toy.data_x.map(([dx], i) => (
          <circle key={i} className="toy-dot" cx={x(dx)} cy={y(toy.data_y[i])} r={3.5}>
            <title>{`data: x ${formatNumber(dx)}, target ${formatNumber(toy.data_y[i])}`}</title>
          </circle>
        ))}
        <path className="toy-line" data-testid="prediction-curve" d={linePath(toy.grid_x.map(x), curve.map(y))} />
        <rect
          className="toy-hit"
          x={box.left}
          y={box.top}
          width={box.right - box.left}
          height={box.bottom - box.top}
          onMouseMove={onMove}
          onMouseLeave={() => setHover(null)}
        />
        {hover !== null && (
          <g pointerEvents="none">
            <line className="toy-crosshair" x1={x(toy.grid_x[hover])} x2={x(toy.grid_x[hover])} y1={box.top} y2={box.bottom} />
            <circle className="toy-hover-dot" cx={x(toy.grid_x[hover])} cy={y(curve[hover])} r={4.5} />
          </g>
        )}
      </Plot>
      <div className="toy-legend">
        <span className="toy-legend-item">
          <span className="toy-swatch-dot" /> data (targets)
        </span>
        <span className="toy-legend-item">
          <span className="toy-swatch-line" /> network's prediction
        </span>
      </div>
    </>
  );
}

/** The colour of one value on the diverging map, as a CSS fill. */
function mapFill(value: number, lo: number, hi: number): string {
  const { pole, percent } = divergingMix(value, lo, hi);
  if (pole === "mid") return "var(--mid)";
  const hue = pole === "pos" ? "var(--pos)" : "var(--neg)";
  return `color-mix(in oklab, ${hue} ${percent}%, var(--mid))`;
}

/** The plane map: a square of side = the plot's height, centred in the measured width. */
function PlaneMap({ toy }: { toy: ToyCheckpointResponse }) {
  const [hover, setHover] = useState<[number, number] | null>(null);
  const [ref, box] = useBox(HEIGHT, M);
  const grid = toy.prediction_map ?? [];
  const gy = toy.grid_y ?? [];
  const side = box.bottom - box.top;
  const left = Math.round((box.width - side) / 2);
  const n = toy.grid_x.length;
  const cell = side / n;
  const [lo, hi] = extent(toy.data_y);
  const x = linearScale(toy.grid_x[0], toy.grid_x[n - 1], left + cell / 2, left + side - cell / 2);
  const y = linearScale(gy[0], gy[gy.length - 1], box.top + side - cell / 2, box.top + cell / 2);
  const mid = (lo + hi) / 2;

  return (
    <>
      <Plot
        plotRef={ref}
        box={box}
        label={`Network output over the plane at epoch ${toy.unit}, with ${toy.data_y.length} data points`}
        onMouseLeave={() => setHover(null)}
        overlay={
          hover && (
            <ChartHover x={left + hover[1] * cell + cell / 2} y={box.top} width={box.width} testId="prediction-map-hover">
              <div>x1 {formatNumber(toy.grid_x[hover[1]])}</div>
              <div>x2 {formatNumber(gy[hover[0]])}</div>
              <div>→ network {formatNumber(grid[hover[0]][hover[1]])}</div>
            </ChartHover>
          )
        }
      >
        <g data-testid="prediction-map">
          {grid.map((row, i) =>
            row.map((v, k) => (
              <rect
                key={`${i}-${k}`}
                x={left + k * cell}
                y={box.top + side - (i + 1) * cell}
                width={cell + 0.3}
                height={cell + 0.3}
                style={{ fill: mapFill(v, lo, hi) }}
                onMouseEnter={() => setHover([i, k])}
              />
            )),
          )}
        </g>
        {toy.data_x.map(([a, b], i) => (
          <circle
            key={i}
            className={toy.data_y[i] > mid ? "toy-point toy-point-pos" : "toy-point toy-point-neg"}
            cx={x(a)}
            cy={y(b)}
            r={toy.data_y.length <= 10 ? 5.5 : 3.5}
          >
            <title>{`data: (${formatNumber(a)}, ${formatNumber(b)}) → target ${formatNumber(toy.data_y[i])}`}</title>
          </circle>
        ))}
        <text className="axis-label" x={left + side / 2} y={box.bottom + 31} textAnchor="middle">
          input x1 →
        </text>
        <text className="axis-label" transform={`translate(${left - 10} ${box.top + side / 2}) rotate(-90)`} textAnchor="middle">
          input x2 →
        </text>
      </Plot>
      <div className="toy-legend">
        <span className="toy-legend-item">
          network output: <span className="toy-ramp" aria-hidden="true" /> {formatNumber(lo)} ·{" "}
          {formatNumber(mid)} · {formatNumber(hi)}
        </span>
        <span className="toy-legend-item">dots: data, coloured by their target</span>
      </div>
    </>
  );
}
