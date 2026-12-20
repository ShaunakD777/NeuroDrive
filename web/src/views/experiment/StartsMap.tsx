import { useState, type MouseEvent } from "react";

import type { EvolutionView, GenerationStarts } from "../../api/generated";
import { ChartHover } from "./ChartHover";
import { formatNumber, nearestIndex } from "./charts";
import { finishLegend, finishShade, shadeColour, startLabel } from "./evolutionCharts";
import { columnWidth, generationAt, generationScale, generationTicks, GRID_MARGIN_SMALL, gridHeight, ROW, StartRows } from "./GenerationFrame";
import { Figure, Plot, pointerIn, useBox, XAxis } from "./Plot";

/**
 * The starts map (task 7.7 follow-up, ADR-059): one row per start, one column per generation,
 * shaded by the share of the generation that finished that start. Click a cell to choose that
 * generation and that start. The chosen generation is outlined in the accent colour (step X2).
 */
export function StartsMap({
  view,
  cursor,
  names,
  selected,
  marked,
  onPick,
}: {
  view: EvolutionView;
  cursor: number;
  /** The chosen generation's grid, for where each start is (null while loading). */
  names: GenerationStarts | null;
  /** The start the fitness charts show, or null for all starts. */
  selected: number | null;
  /** The start racing in the Environment view, or null. */
  marked: number | null;
  onPick: (generation: number, start: number) => void;
}) {
  const [hover, setHover] = useState<{ g: number; s: number } | null>(null);
  const units = view.unit;
  const shares = view.start_finish_share!;
  const means = view.start_mean!;
  const starts = view.n_starts!;
  const [ref, box] = useBox(gridHeight(starts), GRID_MARGIN_SMALL);
  const x = generationScale(units, box);
  const toUnit = generationAt(units, box);
  const colWidth = columnWidth(units, box);
  const gap = colWidth > 6 ? 1 : 0;
  function locate(e: MouseEvent<SVGRectElement>) {
    const p = pointerIn(e);
    const s = Math.min(Math.max(Math.floor((p.y - box.top) / ROW), 0), starts - 1);
    return { g: nearestIndex(units, toUnit(p.x)), s };
  }
  const hs = hover === null ? null : shares[hover.g][hover.s];
  return (
    <Figure
      testId="evolution-starts"
      data={{ "data-starts": starts }}
      title="Which starts each generation finishes"
      note={`Rows: the ${starts} evaluation starts (▸ = the one racing). Shade: the share of the generation that finished.`}
      footer={
        <div className="toy-legend" data-testid="evolution-starts-legend">
          <span className="toy-legend-item">share that finishes:</span>
          {finishLegend().map((l) => (
            <span key={l.shade} className="toy-legend-item">
              <span
                className={l.shade === 0 ? "evolution-swatch evolution-swatch-empty" : "evolution-swatch"}
                style={l.shade === 0 ? undefined : { background: shadeColour(l.shade) }}
              />{" "}
              {l.label}
            </span>
          ))}
        </div>
      }
    >
      <Plot
        plotRef={ref}
        box={box}
        label={`Finish share of ${starts} starts over ${units.length} generations`}
        overlay={
          hover !== null &&
          hs !== null && (
            <ChartHover x={x(units[hover.g])} y={box.top} width={box.width} testId="evolution-starts-hover">
              <div className="cmp-hover-title">
                generation {units[hover.g]}, {startLabel(hover.s, names?.start_fraction[hover.s], names?.start_lateral_m[hover.s], names?.start_roads?.[hover.s] ?? null)}
              </div>
              <div>
                {Math.round(hs * view.population)} of {view.population} finish ({Math.round(hs * 100)} %)
              </div>
              <div>mean f {formatNumber(means[hover.g][hover.s])}</div>
            </ChartHover>
          )
        }
      >
        <rect className="evolution-map-bg" x={box.left} y={box.top} width={box.right - box.left} height={starts * ROW} />
        {units.map((u, g) =>
          shares[g].map((share, s) => {
            const shade = finishShade(share);
            return shade === 0 ? null : (
              <rect
                key={`${u}:${s}`}
                className="evolution-cell"
                data-testid="evolution-start-cell"
                data-share={share}
                x={x(u - 0.5) + gap}
                y={box.top + s * ROW + 1}
                width={Math.max(colWidth - 2 * gap, 0.5)}
                height={ROW - 2}
                style={{ fill: shadeColour(shade) }}
              />
            );
          }),
        )}
        <StartRows box={box} starts={starts} selected={selected} marked={marked} />
        <XAxis box={box} scale={x} ticks={generationTicks(units, box)} label="generation" baseline={false} />
        <rect
          className="evolution-column"
          data-testid="evolution-starts-column"
          x={x(cursor - 0.5)}
          y={box.top}
          width={colWidth}
          height={starts * ROW}
        />
        <rect
          className="toy-hit evolution-hit"
          data-testid="evolution-starts-hit"
          x={box.left}
          y={box.top}
          width={box.right - box.left}
          height={starts * ROW}
          onMouseMove={(e) => setHover(locate(e))}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => {
            const at = locate(e);
            onPick(units[at.g], at.s);
          }}
        />
      </Plot>
    </Figure>
  );
}
