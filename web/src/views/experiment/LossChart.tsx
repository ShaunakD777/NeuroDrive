import { useMemo, useState, type MouseEvent } from "react";

import { ChartHover } from "./ChartHover";
import { formatNumber, formatPowerOfTen, linePath, linearScale, logScale, logTicks, nearestIndex, yAxisMargin } from "./charts";
import { Figure, Plot, pointerIn, useBox, XAxis, YAxis } from "./Plot";

const HEIGHT = 240;
const M = { left: 56, right: 16, top: 14, bottom: 40 };

/** Position of epoch u on a log axis: u + 1, so epoch 0 sits at the left edge. */
const shift = (u: number) => u + 1;

/**
 * The run's loss after every epoch, both axes on a log scale (the loss falls by factors of ten and
 * most of that happens in the first epochs). Rings mark the checkpoints; the selected one has a
 * cursor line. Hovering shows the epoch and loss under the pointer; clicking a ring selects it.
 * Drawn at its real size (step X1).
 */
export function LossChart({
  curve,
  checkpoints,
  selected,
  onSelect,
}: {
  curve: { unit: number[]; loss: number[] };
  checkpoints: number[];
  selected: number | null;
  onSelect: (unit: number) => void;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const last = curve.unit.length ? curve.unit[curve.unit.length - 1] : 1;
  // The y ticks depend on the data only; the left margin fits their longest label.
  const { domain, yTicks } = useMemo(() => {
    const positive = curve.loss.filter((l) => l > 0);
    const lo = positive.length ? Math.min(...positive) : 1e-3;
    const hi = positive.length ? Math.max(...positive) : 1;
    const all = logTicks(lo, hi);
    const shown = all.length > 7 ? all.filter((_, i) => i % Math.ceil(all.length / 6) === 0) : all;
    return { domain: [all[0], all[all.length - 1]], yTicks: shown };
  }, [curve]);
  const [ref, box] = useBox(HEIGHT, { ...M, left: yAxisMargin(yTicks.map(formatPowerOfTen), M.left) });
  const { x, y, xTicks } = useMemo(() => {
    const y = logScale(domain[0], domain[1], box.bottom, box.top);
    const x = logScale(1, shift(Math.max(last, 1)), box.left, box.right);
    const xTicks = [0, ...logTicks(1, Math.max(last, 1)).filter((t) => t <= last)];
    return { x, y, xTicks };
  }, [domain, last, box.left, box.right, box.top, box.bottom]);

  const px = curve.unit.map((u) => x(shift(u)));
  const py = curve.loss.map((l) => y(Math.max(l, Number.MIN_VALUE)));
  const lossAt = (u: number): number | null => {
    const i = curve.unit.indexOf(u);
    return i >= 0 ? curve.loss[i] : null;
  };

  function onMove(event: MouseEvent<SVGRectElement>) {
    const t = linearScale(box.left, box.right, 0, Math.log10(shift(Math.max(last, 1))))(pointerIn(event).x);
    setHover(nearestIndex(curve.unit, 10 ** t - 1));
  }

  const hoverPoint = hover !== null && curve.unit.length ? hover : null;
  return (
    <Figure title="Loss after each epoch" objective="loss" testId="loss-chart">
      <Plot
        plotRef={ref}
        box={box}
        label={`Loss curve over ${last} epochs, from ${formatNumber(curve.loss[0] ?? 0)} to ${formatNumber(curve.loss[curve.loss.length - 1] ?? 0)}`}
        overlay={
          hoverPoint !== null && (
            <ChartHover x={px[hoverPoint]} y={box.top} width={box.width} testId="loss-hover">
              <div className="cmp-hover-title">epoch {curve.unit[hoverPoint]}</div>
              <div>loss {formatNumber(curve.loss[hoverPoint])}</div>
            </ChartHover>
          )
        }
      >
        <YAxis box={box} scale={y} ticks={yTicks} format={formatPowerOfTen} label="loss (log scale)" />
        <XAxis box={box} scale={(t) => x(shift(t))} ticks={xTicks} label="epoch (log scale)" />
        <path className="toy-line" d={linePath(px, py)} data-testid="loss-line" />
        {selected !== null && (
          <line
            className="toy-cursor"
            data-testid="loss-cursor"
            data-unit={selected}
            x1={x(shift(selected))}
            x2={x(shift(selected))}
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
        {checkpoints.map((u) => {
          const l = lossAt(u);
          if (l === null) return null;
          const isSelected = u === selected;
          return (
            <circle
              key={u}
              className={isSelected ? "toy-checkpoint toy-checkpoint-selected" : "toy-checkpoint"}
              data-testid="loss-checkpoint"
              cx={x(shift(u))}
              cy={y(Math.max(l, Number.MIN_VALUE))}
              r={isSelected ? 5 : 3.5}
              onClick={() => onSelect(u)}
            >
              <title>{`checkpoint at epoch ${u}: loss ${formatNumber(l)}`}</title>
            </circle>
          );
        })}
        {hoverPoint !== null && (
          <circle className="toy-hover-dot" pointerEvents="none" cx={px[hoverPoint]} cy={py[hoverPoint]} r={4.5} />
        )}
      </Plot>
    </Figure>
  );
}
