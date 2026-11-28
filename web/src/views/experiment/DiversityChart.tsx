import { useState } from "react";

import { ChartHover } from "./ChartHover";
import { formatNumber, linePath, nearestIndex } from "./charts";
import type { GenerationChartProps } from "./FitnessChart";
import { GenerationFrame, generationAt, generationScale, M_SMALL, SMALL_HEIGHT, valueAxis } from "./GenerationFrame";
import { Figure, Plot, pointerIn, useBox } from "./Plot";

/** D, the mean distance between every pair of genomes, per generation (task 7.7); not an objective. */
export function DiversityChart({ view, cursor, onPick }: GenerationChartProps) {
  const [hover, setHover] = useState<number | null>(null);
  const [ref, box] = useBox(SMALL_HEIGHT, M_SMALL);
  const units = view.unit;
  const x = generationScale(units, box);
  const values = view.diversity.map((d) => d ?? 0);
  const { ticks, y } = valueAxis(Math.max(...values), box);
  const toUnit = generationAt(units, box);
  const px = units.map(x);
  const py = values.map(y);
  const h = hover !== null && hover < units.length ? hover : null;
  const g = units.indexOf(cursor);
  return (
    <Figure
      testId="evolution-diversity"
      data={{ "data-points": units.length }}
      objective="diversity"
      title="Diversity: how different the networks are"
      note="D, the mean distance between two networks' weights."
    >
      <Plot
        plotRef={ref}
        box={box}
        label={`Diversity over ${units.length} generations`}
        overlay={
          h !== null && (
            <ChartHover x={px[h]} y={box.top} width={box.width} testId="evolution-diversity-hover">
              <div className="cmp-hover-title">generation {units[h]}</div>
              <div>D {view.diversity[h] === null ? "–" : formatNumber(view.diversity[h]!)}</div>
            </ChartHover>
          )
        }
      >
        <GenerationFrame box={box} x={x} units={units} yTicks={ticks} y={y} yTitle="diversity D" cursor={cursor}>
          {units.length > 1 ? (
            <path className="toy-line evolution-diversity-line" d={linePath(px, py)} data-testid="evolution-line-diversity" />
          ) : (
            <circle className="evolution-dot" cx={px[0]} cy={py[0]} r={4.5} />
          )}
          {g >= 0 && view.diversity[g] !== null && <circle className="evolution-marker" cx={px[g]} cy={py[g]} r={4.5} pointerEvents="none" />}
        </GenerationFrame>
        {h !== null && <circle className="toy-hover-dot evolution-diversity-hover" pointerEvents="none" cx={px[h]} cy={py[h]} r={4.5} />}
        <rect
          className="toy-hit evolution-hit"
          data-testid="evolution-diversity-hit"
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
