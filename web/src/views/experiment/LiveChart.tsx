import { useMemo, useState, type MouseEvent } from "react";

import { ChartHover } from "./ChartHover";
import { extent, formatNumber, formatPowerOfTen, linePath, linearScale, logScale, logTicks, nearestIndex, niceTicks, tickCount, yAxisMargin } from "./charts";
import { Figure, objectiveOf, Plot, pointerIn, useBox, XAxis, YAxis } from "./Plot";

const HEIGHT = 260;
const M = { left: 56, right: 16, top: 14, bottom: 40 };
const MAX_DOTS = 120; // a dot per unit while there are few; beyond that, only the line

/**
 * One metric of a training run against its unit, drawn while the run trains (task 5.8). The unit
 * axis runs to the run's unit budget when it has one, so the line visibly grows towards the end.
 * Losses use a log axis (they fall by factors of ten); everything else, such as fitness, a linear
 * one. Rings mark the units whose checkpoint has an exam card. Hovering shows the value. Drawn at
 * its real size, with the badge of the metric's objective (step X1). For the Training tool (step
 * X3) the axis not yet reached, from the last unit to the budget, is shaded, and `latest` marks the
 * last point (pulsing while the run trains).
 */
export function LiveChart({
  unit,
  value,
  metric,
  budgetUnits,
  examUnits,
  cursor = null,
  onPick,
  latest,
}: {
  unit: number[];
  value: number[];
  metric: string;
  budgetUnits: number | null;
  examUnits: number[];
  /** A unit to mark with a vertical line (the run timeline's checkpoint, task 5.9), or null. */
  cursor?: number | null;
  /** Called with an examined unit when its ring is clicked (the timeline jumps there). */
  onPick?: (unit: number) => void;
  /** Mark the last point: "pulse" while the run trains, "still" once it has ended; none if unset. */
  latest?: "pulse" | "still";
}) {
  const [hover, setHover] = useState<number | null>(null);
  const log = metric.includes("loss") && value.length > 0 && value.every((v) => v > 0);
  const lastUnit = unit.length ? unit[unit.length - 1] : 0;
  const xEnd = Math.max(budgetUnits ?? 0, lastUnit, 1);
  // The y ticks depend on the data only; the left margin fits their longest label.
  const { domain, yTicks } = useMemo(() => {
    if (log) {
      const yTicks = logTicks(...extent(value)); // a loop, not a spread of every value
      return { domain: [yTicks[0], yTicks[yTicks.length - 1]], yTicks };
    }
    // From 0 (or the lowest value, if negative) up to the first round tick above the highest
    // value, so the line never runs along the top edge.
    const [low, high] = extent(value);
    let lo = value.length ? Math.min(low, 0) : 0;
    let hi = value.length ? high : 1;
    if (hi <= lo) hi = lo + 1;
    const rough = niceTicks(lo, hi, 5);
    const step = rough.length > 1 ? rough[1] - rough[0] : hi - lo;
    lo = Math.floor(lo / step) * step;
    hi = Math.ceil(hi / step + 1e-9) * step;
    return { domain: [lo, hi], yTicks: niceTicks(lo, hi, 5) };
  }, [log, value]);
  const format = log ? formatPowerOfTen : formatNumber;
  const [ref, box] = useBox(HEIGHT, { ...M, left: yAxisMargin(yTicks.map(format), M.left) });
  const { x, y, xTicks } = useMemo(() => {
    const x = linearScale(0, xEnd, box.left, box.right);
    const xTicks = niceTicks(0, xEnd, tickCount(box.right - box.left)).filter((t) => Number.isInteger(t));
    const y = (log ? logScale : linearScale)(domain[0], domain[1], box.bottom, box.top);
    return { x, xTicks, y };
  }, [log, domain, xEnd, box.left, box.right, box.top, box.bottom]);

  const px = unit.map(x);
  const py = value.map(y);
  const valueAt = new Map(unit.map((u, i) => [u, value[i]]));

  function onMove(event: MouseEvent<SVGRectElement>) {
    if (!unit.length) return;
    setHover(nearestIndex(unit, linearScale(box.left, box.right, 0, xEnd)(pointerIn(event).x)));
  }

  const h = hover !== null && hover < unit.length ? hover : null;
  const label = metric.replaceAll("_", " ");
  return (
    <Figure
      className="live-figure"
      testId="live-chart"
      data={{ "data-points": unit.length, "data-metric": metric }}
      objective={objectiveOf(metric)}
      title={
        <>
          {label} after each unit
          {unit.length > 0 && (
            <span className="live-latest" data-testid="live-latest">
              {" "}
              · unit {lastUnit}: {formatNumber(value[value.length - 1])}
            </span>
          )}
        </>
      }
    >
      <Plot
        plotRef={ref}
        box={box}
        label={`${label} over ${unit.length} units so far${budgetUnits ? ` of ${budgetUnits}` : ""}`}
        overlay={
          h !== null && (
            <ChartHover x={px[h]} y={box.top} width={box.width} testId="live-hover">
              <div className="cmp-hover-title">unit {unit[h]}</div>
              <div>
                {label} {formatNumber(value[h])}
              </div>
            </ChartHover>
          )
        }
      >
        <YAxis
          box={box}
          scale={y}
          ticks={yTicks}
          format={format}
          label={`${label}${log ? " (log scale)" : ""}`}
        />
        <XAxis box={box} scale={x} ticks={xTicks} label={`unit${budgetUnits ? ` (budget ${budgetUnits})` : ""}`} />
        {xEnd > lastUnit && unit.length > 0 && (
          <rect
            className="live-pending"
            data-testid="live-pending"
            x={x(lastUnit)}
            y={box.top}
            width={Math.max(0, box.right - x(lastUnit))}
            height={box.bottom - box.top}
          >
            <title>{`units ${lastUnit + 1} to ${xEnd}: not trained yet`}</title>
          </rect>
        )}
        {unit.length > 1 && <path className="toy-line" d={linePath(px, py)} data-testid="live-line" />}
        {unit.length <= MAX_DOTS &&
          px.map((cx, i) => <circle key={unit[i]} className="live-dot" cx={cx} cy={py[i]} r={2.5} data-testid="live-point" />)}
        {cursor !== null && (
          <line
            className="toy-cursor"
            data-testid="live-cursor"
            data-unit={cursor}
            x1={x(cursor)}
            x2={x(cursor)}
            y1={box.top}
            y2={box.bottom}
          />
        )}
        <rect
          className="toy-hit"
          x={box.left}
          y={box.top}
          width={box.right - box.left}
          height={box.bottom - box.top}
          onMouseMove={onMove}
          onMouseLeave={() => setHover(null)}
        />
        {examUnits.map((u) => {
          const v = valueAt.get(u);
          if (v === undefined) return null;
          return (
            <circle
              key={`e${u}`}
              className={u === cursor ? "toy-checkpoint toy-checkpoint-selected" : "toy-checkpoint"}
              cx={x(u)}
              cy={y(v)}
              r={u === cursor ? 5 : 3.5}
              data-testid="live-exam-point"
              onClick={onPick ? () => onPick(u) : undefined}
            >
              <title>{`unit ${u} was examined: ${label} ${formatNumber(v)}`}</title>
            </circle>
          );
        })}
        {latest !== undefined && unit.length > 0 && (
          <circle
            className="live-now"
            data-testid="live-now"
            data-live={latest === "pulse"}
            pointerEvents="none"
            cx={px[px.length - 1]}
            cy={py[py.length - 1]}
            r={4.5}
          />
        )}
        {h !== null && <circle className="toy-hover-dot" pointerEvents="none" cx={px[h]} cy={py[h]} r={4.5} />}
      </Plot>
    </Figure>
  );
}
