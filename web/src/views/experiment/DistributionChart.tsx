import { useState, type MouseEvent, type ReactNode } from "react";

import { ChartHover } from "./ChartHover";
import { linearScale, nearestIndex } from "./charts";
import { bandLabel, filledBands, fitnessName, shadeColour, shadeLegend, shadeOf, topEdge } from "./evolutionCharts";
import type { GenerationChartProps } from "./FitnessChart";
import { columnWidth, GenerationFrame, generationAt, generationScale, M, SMALL_HEIGHT, valueAxis } from "./GenerationFrame";
import { Figure, Plot, pointerIn, useBox } from "./Plot";

/**
 * The heat map (task 7.7): one column per generation, one row per fitness band, shaded by how many
 * networks it holds. Since step X2 it sits under the fitness chart with the same margins, so a
 * generation's column is the same pixels in both; the chosen generation is outlined.
 */
export function DistributionChart({ view, cursor, onPick }: GenerationChartProps) {
  const [hover, setHover] = useState<{ g: number; k: number } | null>(null);
  const [ref, box] = useBox(SMALL_HEIGHT, M);
  const units = view.unit;
  const x = generationScale(units, box);
  const top = topEdge(view);
  const { ticks, y } = valueAxis(top, box);
  const toUnit = generationAt(units, box);
  const colWidth = columnWidth(units, box);
  const gap = colWidth > 6 ? 1 : 0; // a thin surface gap between columns while they are wide enough
  const cells: ReactNode[] = [];
  let drawn = 0;
  units.forEach((u, g) => {
    for (const [k, count] of filledBands(view, g)) {
      if (view.edges[k] >= top) continue;
      drawn += count;
      const y0 = y(Math.min(view.edges[k + 1], top));
      const y1 = y(view.edges[k]);
      cells.push(
        <rect
          key={`${u}:${k}`}
          className="evolution-cell"
          data-testid="evolution-cell"
          data-count={count}
          x={x(u - 0.5) + gap}
          y={y0}
          width={Math.max(colWidth - 2 * gap, 0.5)}
          height={Math.max(y1 - y0 - 1, 0.5)}
          style={{ fill: shadeColour(shadeOf(count / view.population)) }}
        />,
      );
    }
  });
  const gi = units.indexOf(cursor);
  const hk = hover === null ? null : (view.counts[hover.g]?.[hover.k] ?? 0);
  function locate(e: MouseEvent<SVGRectElement>) {
    const p = pointerIn(e);
    const g = nearestIndex(units, toUnit(p.x));
    const f = linearScale(y(0), y(1), 0, 1)(p.y); // pixels back to fitness
    let k = view.edges.findIndex((edge, i) => i < view.edges.length - 1 && f >= edge && f < view.edges[i + 1]);
    if (k < 0) k = 0;
    return { g, k };
  }
  return (
    <Figure
      testId="evolution-distribution"
      data={{ "data-networks": drawn }}
      objective="fitness"
      title={`Where the whole generation sits${view.start === null ? "" : ` on start ${view.start + 1}`}`}
      note={`Each column is one generation, on the fitness chart's generation axis; each cell a band of ${view.band_width}, shaded by the share of the generation in it.`}
      footer={
        <div className="toy-legend" data-testid="evolution-shade-legend">
          <span className="toy-legend-item">share of the generation in a band:</span>
          {shadeLegend(view.population).map((s) => (
            <span key={s.shade} className="toy-legend-item">
              <span className="evolution-swatch" style={{ background: shadeColour(s.shade) }} /> {s.label}
            </span>
          ))}
        </div>
      }
    >
      <Plot
        plotRef={ref}
        box={box}
        label={`Heat map of the fitness of every network in ${units.length} generations`}
        overlay={
          hover !== null && (
            <ChartHover x={x(units[hover.g])} y={box.top} width={box.width} testId="evolution-distribution-hover">
              <div className="cmp-hover-title">generation {units[hover.g]}</div>
              <div>
                {view.start === null ? "F" : "f"} {bandLabel(view.edges, hover.k)}: {hk} network{hk === 1 ? "" : "s"} ({Math.round(((hk ?? 0) / view.population) * 100)} %)
              </div>
            </ChartHover>
          )
        }
      >
        <GenerationFrame box={box} x={x} units={units} yTicks={ticks} y={y} yTitle={fitnessName(view.start)} cursor={null}>
          {cells}
          {gi >= 0 && (
            <rect className="evolution-column" data-testid="evolution-column" x={x(cursor - 0.5)} y={box.top} width={colWidth} height={box.bottom - box.top} />
          )}
        </GenerationFrame>
        <rect
          className="toy-hit evolution-hit"
          data-testid="evolution-distribution-hit"
          x={box.left}
          y={box.top}
          width={box.right - box.left}
          height={box.bottom - box.top}
          onMouseMove={(e) => setHover(locate(e))}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => onPick(units[locate(e).g])}
        />
      </Plot>
    </Figure>
  );
}
