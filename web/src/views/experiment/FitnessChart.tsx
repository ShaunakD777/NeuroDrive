import { useState } from "react";

import type { EvolutionView } from "../../api/generated";
import { ChartHover } from "./ChartHover";
import { bandPath, formatNumber, linePath, nearestIndex } from "./charts";
import { checkpointPoints, FITNESS_LINES, fitnessName, spreadLabels, topEdge, type StatKey } from "./evolutionCharts";
import { FITNESS_HEIGHT, GenerationFrame, generationAt, generationScale, M, seriesStyle, valueAxis } from "./GenerationFrame";
import { Figure, Plot, pointerIn, useBox } from "./Plot";

const LABEL_GAP = 14;

export type GenerationChartProps = { view: EvolutionView; cursor: number; onPick: (generation: number) => void };

/**
 * Best, median, mean and worst fitness per generation (task 7.7), with the middle half of each
 * generation (Q1 to Q3, from the server) as a band and a ring at every saved checkpoint (step X2).
 * Hover: every statistic of that generation; click: choose it.
 */
export function FitnessChart({ view, cursor, onPick, checkpoints }: GenerationChartProps & { checkpoints: readonly number[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const [ref, box] = useBox(FITNESS_HEIGHT, M);
  const units = view.unit;
  const x = generationScale(units, box);
  // the same fitness axis as the heat map under it (its top band is at or above the best)
  const { ticks, y } = valueAxis(topEdge(view), box);
  const toUnit = generationAt(units, box);
  const px = units.map(x);
  const lastX = px[px.length - 1];
  const labels = spreadLabels(
    FITNESS_LINES.map((line) => ({ ...line, y: y(view[line.key][units.length - 1]) })),
    LABEL_GAP,
    box.top + 4,
    box.bottom,
  );
  // A checkpoint is its generation's champion, the best on F; on one start its f is not the best there.
  const rings = view.start === null ? checkpointPoints(view, checkpoints) : [];
  const h = hover !== null && hover < units.length ? hover : null;
  const rows: [string, number | null, number | null][] =
    h === null
      ? []
      : [
          ["best so far", view.best_so_far[h], null],
          ["best", view.best[h], 0],
          ["upper quartile", view.q3[h], null],
          ["median", view.median[h], 1],
          ["mean", view.mean[h], 2],
          ["lower quartile", view.q1[h], null],
          ["worst", view.worst[h], 3],
        ];
  return (
    <Figure
      testId="evolution-fitness"
      data={{ "data-points": units.length, "data-rings": rings.length }}
      objective="fitness"
      title={view.start === null ? "Fitness F of each generation's networks" : `Fitness f on start ${view.start + 1} of each generation's networks`}
      note={
        view.start === null
          ? "Lines: best, median, mean, worst. Band: the middle half. Rings: saved checkpoints. Click to choose a generation."
          : "Lines: best, median, mean, worst on this start. Band: the middle half. Click to choose a generation."
      }
      footer={
        <div className="toy-legend" data-testid="evolution-fitness-legend">
          {FITNESS_LINES.map((line) => (
            <span key={line.key} className="toy-legend-item" style={seriesStyle(line.slot)}>
              <span className="cmp-swatch" /> {line.label}
            </span>
          ))}
          <span className="toy-legend-item" style={seriesStyle(1)}>
            <span className="cmp-swatch-band evolution-swatch-band" /> middle half
          </span>
          {rings.length > 0 && (
            <span className="toy-legend-item">
              <span className="evolution-swatch-ring" /> checkpoint
            </span>
          )}
        </div>
      }
    >
      <Plot
        plotRef={ref}
        box={box}
        label={`Best, median, mean and worst fitness over ${units.length} generations`}
        overlay={
          h !== null && (
            <ChartHover x={px[h]} y={box.top} width={box.width} testId="evolution-fitness-hover">
              <div className="cmp-hover-title">generation {units[h]}</div>
              {rows.map(([name, value, slot]) => (
                <div key={name} className="cmp-hover-row" style={slot === null ? undefined : seriesStyle(slot)}>
                  <span className={slot === null ? "cmp-swatch cmp-swatch-off" : "cmp-swatch"} />
                  <span>{name}</span>
                  <span className="cmp-hover-value">{value === null ? "–" : formatNumber(value)}</span>
                </div>
              ))}
              {view.finishers[h] !== null && (
                <div className="cmp-hover-row">
                  <span className="cmp-swatch cmp-swatch-off" />
                  <span>finish every start</span>
                  <span className="cmp-hover-value">
                    {view.finishers[h]} of {view.population}
                  </span>
                </div>
              )}
              {view.start !== null && view.start_finish_share !== null && (
                <div className="cmp-hover-row">
                  <span className="cmp-swatch cmp-swatch-off" />
                  <span>finish start {view.start + 1}</span>
                  <span className="cmp-hover-value">
                    {Math.round(view.start_finish_share[h][view.start] * view.population)} of {view.population}
                  </span>
                </div>
              )}
              {rings.some((r) => r.unit === units[h]) && <div>its champion was saved as a checkpoint</div>}
            </ChartHover>
          )
        }
      >
        <GenerationFrame box={box} x={x} units={units} yTicks={ticks} y={y} yTitle={fitnessName(view.start)} cursor={cursor}>
          {units.length > 1 && (
            <path
              className="cmp-band evolution-band"
              style={seriesStyle(1)}
              d={bandPath(px, view.q1.map(y), view.q3.map(y))}
              data-testid="evolution-band"
            />
          )}
          {FITNESS_LINES.map((line) => {
            const py = view[line.key as StatKey].map(y);
            return units.length > 1 ? (
              <path key={line.key} className="cmp-median" style={seriesStyle(line.slot)} d={linePath(px, py)} data-testid={`evolution-line-${line.key}`} />
            ) : (
              <circle key={line.key} className="evolution-dot" style={seriesStyle(line.slot)} cx={px[0]} cy={py[0]} r={4.5} />
            );
          })}
          {rings.map((r) => (
            <circle
              key={`c${r.unit}`}
              className="toy-checkpoint evolution-ring"
              data-testid="evolution-checkpoint"
              data-unit={r.unit}
              cx={x(r.unit)}
              cy={y(r.best)}
              r={3.5}
              pointerEvents="none"
            />
          ))}
          {labels.map((l) => (
            <g key={`l${l.key}`} style={seriesStyle(l.slot)}>
              <line className="cmp-label-mark" x1={lastX + 4} x2={lastX + 12} y1={l.y} y2={l.y} />
              <text className="cmp-label" x={lastX + 15} y={l.y + 4}>
                {l.label}
              </text>
            </g>
          ))}
        </GenerationFrame>
        {h !== null && <line className="toy-crosshair" x1={px[h]} x2={px[h]} y1={box.top} y2={box.bottom} pointerEvents="none" />}
        {h !== null &&
          FITNESS_LINES.map((line) => (
            <circle key={`h${line.key}`} className="evolution-dot" style={seriesStyle(line.slot)} cx={px[h]} cy={y(view[line.key][h])} r={4.5} pointerEvents="none" />
          ))}
        <rect
          className="toy-hit evolution-hit"
          data-testid="evolution-fitness-hit"
          x={box.left}
          y={box.top}
          width={box.right - box.left}
          height={box.bottom - box.top}
          onMouseMove={(e) => setHover(nearestIndex(units, toUnit(pointerIn(e).x)))}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => onPick(units[nearestIndex(units, toUnit(pointerIn(e).x))])}
        />
      </Plot>
    </Figure>
  );
}
