import { useMemo, useState, type CSSProperties, type MouseEvent, type ReactNode } from "react";

import { ChartHover } from "./ChartHover";
import {
  bandPath,
  extent,
  formatNumber,
  formatPowerOfTen,
  linePath,
  linearScale,
  logScale,
  logTicks,
  niceTicks,
  yAxisMargin,
} from "./charts";
import { budgetAt, budgetPosition, budgetTicks, formatBudget, heldIndex, stepBandPath, stepPath } from "./compareMethods";
import { Figure, Plot, pointerIn, useBox, XAxis, YAxis, type ObjectiveKind } from "./Plot";

const HEIGHT = 300;
const M = { left: 52, right: 18, top: 14, bottom: 40 };

/** One group's curve: x in budget units, median and IQR (null = +infinity, drawn at the top). */
export interface ChartSeries {
  id: string;
  slot: number;
  label: string;
  x: number[];
  median: (number | null)[];
  q1: (number | null)[];
  q3: (number | null)[];
}

/** A baseline drawn as a dashed horizontal line across the plot. */
export interface ChartReference {
  id: string;
  label: string;
  value: number;
}

const seriesStyle = (slot: number) => ({ "--series": `var(--series-${slot + 1})` }) as CSSProperties;

/**
 * Median lines inside IQR bands for several groups (task 8.1). The x-axis is a budget on
 * t = log₁₀(1 + x), so 0 stays on the axis; `step` draws step-hold lines (an exam score holds
 * until the next examined checkpoint) instead of straight segments. The y-axis is linear from
 * `yFloor` (0 by default) or, with `yLog`, logarithmic (losses). A series with one point is drawn
 * as a marker. Hovering reads each group's median and IQR at the pointer: for step lines the last
 * point at or before it. Every number comes from the server.
 */
export function MethodChart({
  series,
  references = [],
  title,
  note,
  objective,
  xLabel,
  yLabel,
  step,
  yLog = false,
  yMax,
  formatY = formatNumber,
  testId,
  footer,
}: {
  series: ChartSeries[];
  references?: ChartReference[];
  title: ReactNode;
  note?: ReactNode;
  objective: ObjectiveKind;
  xLabel: string;
  yLabel: string;
  step: boolean;
  yLog?: boolean;
  /** A fixed top of the y-axis (1 for exam shares); otherwise from the data. */
  yMax?: number;
  formatY?: (v: number) => string;
  testId?: string;
  footer?: ReactNode;
}) {
  const [hover, setHover] = useState<number | null>(null); // the hovered budget x

  const range = useMemo(() => {
    const ys: number[] = references.map((r) => r.value);
    for (const s of series) for (const part of [s.median, s.q1, s.q3]) for (const v of part) if (v !== null) ys.push(v);
    const xs = series.flatMap((s) => s.x);
    const [, xHi] = xs.length ? extent(xs) : [0, 1];
    if (yLog) {
      const positive = ys.filter((v) => v > 0);
      const [lo, hi] = positive.length ? extent(positive) : [1e-3, 1];
      const ticks = logTicks(lo, hi);
      return { xHi, yDomain: [ticks[0], ticks[ticks.length - 1]] as [number, number], yTicks: ticks };
    }
    const [, hi] = ys.length ? extent(ys) : [0, 1];
    const top = yMax ?? (hi > 0 ? hi * 1.05 : 1);
    return { xHi, yDomain: [0, top] as [number, number], yTicks: niceTicks(0, top, 5) };
  }, [series, references, yLog, yMax]);

  const tickText = yLog ? formatPowerOfTen : formatY;
  const [ref, box] = useBox(HEIGHT, { ...M, left: yAxisMargin(range.yTicks.map(tickText), M.left) });

  const tHi = budgetPosition(Math.max(range.xHi, 1));
  const xOf = linearScale(0, tHi, box.left, box.right);
  const x = (v: number) => xOf(budgetPosition(v));
  const y = yLog
    ? logScale(range.yDomain[0], range.yDomain[1], box.bottom, box.top)
    : linearScale(range.yDomain[0], range.yDomain[1], box.bottom, box.top);
  const py = (v: number | null) => (v === null ? box.top : Math.max(box.top, Math.min(box.bottom, y(v))));
  const xTicks = budgetTicks(range.xHi);

  const drawn = series.map((s) => {
    const xs = s.x.map(x);
    const lo = s.q1.map(py);
    const hi = s.q3.map(py);
    const mid = s.median.map(py);
    return {
      s,
      xs,
      mid,
      band: step ? stepBandPath(xs, lo, hi) : bandPath(xs, lo, hi),
      line: step ? stepPath(xs, mid) : linePath(xs, mid),
    };
  });

  function onMove(event: MouseEvent<SVGRectElement>) {
    const t = linearScale(box.left, box.right, 0, tHi)(pointerIn(event).x);
    setHover(Math.max(0, budgetAt(t)));
  }

  const show = (v: number | null) => (v === null ? "∞" : formatY(v));
  const hoverRows =
    hover === null
      ? []
      : drawn
          .map((d) => {
            let i = heldIndex(d.s.x, hover);
            if (!step && d.s.x.length > 0) {
              // Lines: the nearest point, not the last one before.
              const next = Math.min(i + 1, d.s.x.length - 1);
              i = i < 0 || Math.abs(d.s.x[next] - hover) < Math.abs(d.s.x[i] - hover) ? next : i;
            }
            return { d, i };
          })
          // A step curve ends at its group's smallest final budget: nothing to read beyond it.
          .filter(({ d, i }) => i >= 0 && (!step || hover <= d.s.x[d.s.x.length - 1]))
          .map(({ d, i }) => ({
            id: d.s.id,
            slot: d.s.slot,
            name: d.s.label,
            value: `${show(d.s.median[i])} [${show(d.s.q1[i])}, ${show(d.s.q3[i])}]`,
          }));

  return (
    <Figure testId={testId} title={title} note={note} objective={objective} footer={footer}>
      <Plot
        plotRef={ref}
        box={box}
        label={`${yLabel} of ${series.length} groups against ${xLabel}`}
        overlay={
          hover !== null &&
          hoverRows.length > 0 && (
            <ChartHover x={x(hover)} y={box.top} width={box.width} testId={testId ? `${testId}-hover` : undefined}>
              <div className="cmp-hover-title">
                {xLabel} {formatBudget(hover)}: median [Q1, Q3]
              </div>
              {hoverRows.map((row) => (
                <div key={row.id} className="cmp-hover-row" style={seriesStyle(row.slot)}>
                  <span className="cmp-swatch" />
                  <span className="cmp-hover-name">{row.name}</span>
                  <span className="cmp-hover-value">{row.value}</span>
                </div>
              ))}
            </ChartHover>
          )
        }
      >
        <YAxis box={box} scale={y} ticks={range.yTicks} format={tickText} label={yLog ? `${yLabel} (log scale)` : yLabel} />
        <XAxis box={box} scale={x} ticks={xTicks} format={formatBudget} label={`${xLabel} (log scale, 0 at the left)`} />

        {references.map((r) => (
          <g key={`ref-${r.id}`} className="mc-ref" data-testid="method-reference" data-group-id={r.id}>
            <line x1={box.left} x2={box.right} y1={py(r.value)} y2={py(r.value)} />
            <text x={box.right - 4} y={py(r.value) - 4} textAnchor="end">
              {r.label}
            </text>
          </g>
        ))}
        {drawn.map((d) => (
          <path
            key={`band-${d.s.id}`}
            className="cmp-band"
            style={seriesStyle(d.s.slot)}
            d={d.band}
            data-testid="method-band"
            data-group-id={d.s.id}
          />
        ))}
        {drawn.map((d) => (
          <g key={`line-${d.s.id}`} style={seriesStyle(d.s.slot)}>
            <path className="cmp-median" d={d.line} data-testid="method-median" data-group-id={d.s.id} />
            {d.xs.length > 0 && (
              <circle
                className="mc-end"
                cx={d.xs[d.xs.length - 1]}
                cy={d.mid[d.mid.length - 1]}
                r={d.xs.length === 1 ? 5 : 3}
                data-testid="method-end"
                data-group-id={d.s.id}
              >
                <title>{`${d.s.label}: ${show(d.s.median[d.s.median.length - 1])} at ${formatBudget(d.s.x[d.s.x.length - 1])}`}</title>
              </circle>
            )}
          </g>
        ))}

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
          <line className="toy-crosshair" pointerEvents="none" x1={x(hover)} x2={x(hover)} y1={box.top} y2={box.bottom} />
        )}
      </Plot>
    </Figure>
  );
}
