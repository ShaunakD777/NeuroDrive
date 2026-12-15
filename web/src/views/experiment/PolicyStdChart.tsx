import { useState } from "react";

import { ChartHover } from "./ChartHover";
import { formatNumber, linePath, linearScale, nearestIndex, niceTicks, tickCount } from "./charts";
import { Figure, Plot, pointerIn, useBox, XAxis, YAxis } from "./Plot";
import type { StdSeries } from "./rlCharts";

const HEIGHT = 220;
const M = { left: 56, right: 16, top: 14, bottom: 40 };

/**
 * The policy's spread σ per update (task 10.8, ADR-086): how far the steering and the throttle
 * wander from the mean network's choice while the policy practises. The dashed lines are the floor
 * and the ceiling σ is kept between. A click goes to the nearest checkpoint. Not an objective: a
 * small σ means a confident policy, not a good one.
 */
export function PolicyStdChart({
  series,
  bounds,
  checkpoints,
  cursor,
  onPick,
}: {
  series: StdSeries;
  bounds: { min: number; max: number } | null;
  checkpoints: readonly number[];
  cursor: number | null;
  onPick: (unit: number) => void;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const [ref, box] = useBox(HEIGHT, M);
  const { unit, steer, throttle } = series;
  const last = unit.length ? unit[unit.length - 1] : 0;
  const xEnd = Math.max(1, last);
  const highest = [...steer, ...throttle, bounds?.max ?? 0].reduce((m, v) => Math.max(m, v), 0.1);
  const yTicks = niceTicks(0, highest, 5);
  const x = linearScale(0, xEnd, box.left, box.right);
  const y = linearScale(0, highest * 1.04, box.bottom, box.top);
  const xTicks = niceTicks(0, xEnd, tickCount(box.right - box.left)).filter((t) => Number.isInteger(t));
  const toUnit = linearScale(box.left, box.right, 0, xEnd);
  const px = unit.map(x);
  const h = hover !== null && hover < unit.length ? hover : null;
  const lines = [
    { id: "steer", label: "steer", values: steer },
    { id: "throttle", label: "throttle", values: throttle },
  ];
  return (
    <Figure
      testId="policy-std"
      data={{ "data-points": unit.length }}
      title="Policy spread σ per update"
      note="How far the practising policy's actions wander from the mean network's choice. The exam and the replay use no spread."
      footer={
        <p className="std-legend">
          {lines.map((l) => (
            <span key={l.id}>
              <i className={`std-key std-${l.id}`} aria-hidden="true" /> {l.label}
              {unit.length > 0 && <> {formatNumber(l.values[unit.length - 1])}</>}
            </span>
          ))}
          {bounds !== null && (
            <span data-testid="policy-std-bounds">
              <i className="std-key std-bound" aria-hidden="true" /> kept between {bounds.min} and {bounds.max}
            </span>
          )}
        </p>
      }
    >
      <Plot
        plotRef={ref}
        box={box}
        label={`The policy's spread for steer and throttle over ${unit.length} updates`}
        overlay={
          h !== null && (
            <ChartHover x={px[h]} y={box.top} width={box.width} testId="policy-std-hover">
              <div className="cmp-hover-title">update {unit[h]}</div>
              <div>σ steer {formatNumber(steer[h])}</div>
              <div>σ throttle {formatNumber(throttle[h])}</div>
            </ChartHover>
          )
        }
      >
        <YAxis box={box} scale={y} ticks={yTicks} format={formatNumber} label="σ" />
        <XAxis box={box} scale={x} ticks={xTicks} label="update" />
        {bounds !== null &&
          [bounds.min, bounds.max].map((b) => (
            <line key={b} className="std-bound-line" x1={box.left} x2={box.right} y1={y(b)} y2={y(b)} />
          ))}
        {lines.map((l) =>
          unit.length > 1 ? (
            <path key={l.id} className={`toy-line std-line-${l.id}`} d={linePath(px, l.values.map(y))} data-testid={`policy-std-${l.id}`} />
          ) : (
            unit.length === 1 && <circle key={l.id} className={`std-dot-${l.id}`} cx={px[0]} cy={y(l.values[0])} r={4} />
          ),
        )}
        {cursor !== null && cursor <= xEnd && (
          <line
            className="toy-cursor"
            data-testid="policy-std-cursor"
            data-unit={cursor}
            x1={x(cursor)}
            x2={x(cursor)}
            y1={box.top}
            y2={box.bottom}
          />
        )}
        <rect
          className="toy-hit"
          data-testid="policy-std-hit"
          x={box.left}
          y={box.top}
          width={box.right - box.left}
          height={box.bottom - box.top}
          onMouseMove={(e) => unit.length && setHover(nearestIndex(unit, toUnit(pointerIn(e).x)))}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => checkpoints.length && onPick(checkpoints[nearestIndex([...checkpoints], toUnit(pointerIn(e).x))])}
        />
      </Plot>
    </Figure>
  );
}
