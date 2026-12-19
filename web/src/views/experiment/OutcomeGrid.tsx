import { useState } from "react";

import type { GenerationStarts } from "../../api/generated";
import { ChartHover } from "./ChartHover";
import { formatNumber, niceTicks, tickCount } from "./charts";
import { OUTCOMES, outcomeOf, startLabel } from "./evolutionCharts";
import { GRID_MARGIN, gridHeight, type Racing, ROW, StartRows } from "./GenerationFrame";
import { Plot, useBox, XAxis } from "./Plot";

type RaceFn = (generation: number, start?: number, car?: number) => void;

function driveWords(grid: GenerationStarts, i: number, s: number): string {
  const outcome = outcomeOf(grid.status[i][s]).label;
  const t = grid.finish_time[i][s];
  const time = t === null ? "" : `, ${formatNumber(t)} s`;
  return `${outcome}, f ${formatNumber(grid.start_fitness[i][s])}, ${Math.round(grid.progress[i][s] * 100)} % of the way${time}`;
}

/** The outcome grid's legend: the four status fills, each named. */
export function OutcomeLegend() {
  return (
    <div className="toy-legend" data-testid="evolution-outcomes-legend">
      <span className="toy-legend-item">the drive ended:</span>
      {OUTCOMES.map((o) => (
        <span key={o.key} className="toy-legend-item">
          <span className="evolution-swatch" style={{ background: o.colour }} /> {o.label}
        </span>
      ))}
      <span className="toy-legend-item">
        <span className="evolution-swatch evolution-swatch-raced" /> start racing
      </span>
      <span className="toy-legend-item">
        <span className="evolution-swatch evolution-swatch-car" /> selected car
      </span>
    </div>
  );
}

/**
 * The chosen generation's outcome grid (task 7.7 follow-up, ADR-059): one row per start, one column
 * per network (best F on the left), each cell filled by how that drive ended. Click a cell to race
 * the generation from that start with that network selected. Since step X2 the cells use the
 * status fills, the start racing is outlined dashed and the selected car's column solid.
 */
export function OutcomeGrid({
  grid,
  start,
  racing,
  selectedCar,
  onRace,
}: {
  grid: GenerationStarts;
  /** The start the fitness charts show, or null for all starts. */
  start: number | null;
  racing: Racing;
  /** The car selected in the Environment view (only outlined while this generation races). */
  selectedCar: number | null;
  onRace: RaceFn;
}) {
  const [hover, setHover] = useState<{ rank: number; s: number } | null>(null);
  const n = grid.population;
  const starts = grid.n_starts;
  const [ref, box] = useBox(gridHeight(starts), GRID_MARGIN);
  const colWidth = (box.right - box.left) / n;
  const gap = colWidth > 5 ? 1 : 0;
  const x = (rank: number) => box.left + rank * colWidth;
  const ticks = [
    ...new Set([1, ...niceTicks(1, n, tickCount(box.right - box.left)).filter((t) => Number.isInteger(t) && t > 1 && t < n), n]),
  ];
  const raced = racing !== null && racing.unit === grid.unit ? racing.start : null;
  const carRank = raced !== null && selectedCar !== null ? grid.order.indexOf(selectedCar) : -1;
  const elite = new Set(grid.elite);
  const hi = hover === null ? null : grid.order[hover.rank];
  return (
    <Plot
      plotRef={ref}
      box={box}
      label={`Outcome of ${n} networks on ${starts} starts in generation ${grid.unit}`}
      overlay={
        hover !== null &&
        hi !== null && (
          <ChartHover x={x(hover.rank + 0.5)} y={box.top} width={box.width} testId="evolution-outcomes-hover">
            <div className="cmp-hover-title">
              rank {hover.rank + 1} (car {hi + 1}){elite.has(hi) ? ", kept as an elite" : ""}, F {formatNumber(grid.fitness[hi])}
            </div>
            <div>{startLabel(hover.s, grid.start_fraction[hover.s], grid.start_lateral_m[hover.s], grid.start_roads?.[hover.s] ?? null)}</div>
            <div>{driveWords(grid, hi, hover.s)}</div>
            <div>Click to race generation {grid.unit} from start {hover.s + 1} with this car selected.</div>
          </ChartHover>
        )
      }
    >
      {grid.order.map((i, rank) =>
        grid.status[i].map((status, s) => (
          <rect
            key={`${i}:${s}`}
            className="evolution-outcome"
            data-testid="evolution-outcome-cell"
            data-status={status}
            data-row={i}
            data-start={s}
            data-rank={rank + 1}
            x={x(rank) + gap / 2}
            y={box.top + s * ROW + 1}
            width={Math.max(colWidth - gap, 0.5)}
            height={ROW - 2}
            rx={colWidth > 4 ? 1.5 : 0}
            style={{ fill: outcomeOf(status).colour }}
            onMouseEnter={() => setHover({ rank, s })}
            onMouseLeave={() => setHover(null)}
            onClick={() => onRace(grid.unit, s, i)}
          />
        )),
      )}
      <StartRows box={box} starts={starts} selected={start} marked={raced} />
      {raced !== null && (
        <rect
          className="evolution-raced"
          data-testid="evolution-raced-row"
          x={box.left - 2}
          y={box.top + raced * ROW - 1}
          width={box.right - box.left + 4}
          height={ROW + 2}
          pointerEvents="none"
        />
      )}
      {carRank >= 0 && (
        <rect
          className="evolution-car"
          data-testid="evolution-selected-car"
          data-row={selectedCar ?? undefined}
          x={x(carRank) - 1}
          y={box.top - 3}
          width={colWidth + 2}
          height={starts * ROW + 6}
          pointerEvents="none"
        />
      )}
      {grid.finish_share.map((share, s) => (
        <text key={`f${s}`} className="tick" x={box.right + 6} y={box.top + s * ROW + ROW / 2 + 3.5}>
          {Math.round(share * n)} finish
        </text>
      ))}
      <XAxis box={box} scale={(t) => x(t - 0.5)} ticks={ticks} label="network, by rank of F (1 = best)" baseline={false} />
    </Plot>
  );
}

/** The outcome grid as a table: every network's drive from every start, in words. */
export function OutcomeTable({ grid }: { grid: GenerationStarts }) {
  return (
    <details className="evolution-table">
      <summary>Table of generation {grid.unit}'s drives from every start</summary>
      <table className="compare-table" data-testid="evolution-outcomes-table">
        <thead>
          <tr>
            <th scope="col">Rank</th>
            <th scope="col">Car</th>
            <th scope="col">F</th>
            {Array.from({ length: grid.n_starts }, (_, s) => (
              <th key={s} scope="col">
                Start {s + 1}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {grid.order.map((i, rank) => (
            <tr key={i}>
              <td>{rank + 1}</td>
              <td>{i + 1}</td>
              <td>{formatNumber(grid.fitness[i])}</td>
              {grid.status[i].map((_, s) => (
                <td key={s}>{driveWords(grid, i, s)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}
