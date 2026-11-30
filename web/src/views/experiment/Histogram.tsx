import type { EvolutionView } from "../../api/generated";
import { barRect, formatNumber, linearScale, niceTicks, tickCount } from "./charts";
import { bandLabel, filledBands, fitnessName, topEdge } from "./evolutionCharts";
import { M_SMALL, SMALL_HEIGHT, valueAxis } from "./GenerationFrame";
import { Figure, Plot, useBox, XAxis, YAxis } from "./Plot";

/** The chosen generation's networks per fitness band, as capped bars with the count on each (task 7.7). */
export function Histogram({ view, g }: { view: EvolutionView; g: number }) {
  const [ref, box] = useBox(SMALL_HEIGHT, M_SMALL);
  const top = topEdge(view);
  const x = linearScale(0, top, box.left, box.right);
  const bands = filledBands(view, g);
  const most = Math.max(1, ...bands.map(([, c]) => c));
  const { ticks, y } = valueAxis(most, box);
  const xTicks = niceTicks(0, top, tickCount(box.right - box.left));
  const u = view.unit[g];
  return (
    <Figure
      testId="evolution-histogram"
      data={{ "data-generation": u }}
      objective="fitness"
      title={`Generation ${u}${view.start === null ? "" : ` on start ${view.start + 1}`}: networks per fitness band`}
      note={`${view.zero[g]} of ${view.population} at exactly 0.`}
    >
      <Plot plotRef={ref} box={box} label={`Histogram of generation ${u}'s fitness`}>
        <YAxis box={box} scale={y} ticks={ticks} format={formatNumber} label="networks" />
        <XAxis box={box} scale={x} ticks={xTicks} format={formatNumber} label={fitnessName(view.start)} />
        {bands.map(([k, count]) => {
          const x0 = x(view.edges[k]);
          const x1 = x(view.edges[k + 1]);
          const bar = barRect(x0, x1, y(count), y(0));
          // A count over every bar while the bands are wide enough to keep them apart; else the tallest only.
          const labelled = x1 - x0 >= 16 || count === most;
          return (
            <g key={k} data-testid="evolution-bar" data-band={k} data-count={count}>
              <rect className="evolution-bar" clipPath={`url(#${box.clip})`} {...bar}>
                <title>{`${view.start === null ? "F" : "f"} ${bandLabel(view.edges, k)}: ${count} network${count === 1 ? "" : "s"}`}</title>
              </rect>
              {labelled && (
                <text className="evolution-bar-label" x={bar.x + bar.width / 2} y={y(count) - 4} textAnchor="middle">
                  {count}
                </text>
              )}
            </g>
          );
        })}
      </Plot>
    </Figure>
  );
}
