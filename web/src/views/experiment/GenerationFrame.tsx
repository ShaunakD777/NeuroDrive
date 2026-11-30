import type { CSSProperties, ReactNode } from "react";

import { formatNumber, linearScale, niceTicks, tickCount, type Scale } from "./charts";
import { withFirstTick } from "./evolutionCharts";
import { type Box, XAxis, YAxis } from "./Plot";

// The frame every chart over a GA run's generations shares (task 7.7, step X2): one generation
// axis, so stacked charts line up column for column, and one cursor, the chosen generation drawn
// as an accent column on every chart. The charts are drawn at their real size (step X1), so these
// are pixels and only the width follows the panel.

/** The generation and start racing in the Environment view, if they are this run's. */
export type Racing = { unit: number; start: number } | null;

/** Margins shared by the fitness chart, the heat map under it and the ancestry, so they line up. */
export const M = { left: 58, right: 70, top: 14, bottom: 40 };
/** The narrow charts (histogram, diversity): no end labels on the right. */
export const M_SMALL = { ...M, right: 16 };
export const FITNESS_HEIGHT = 250;
export const SMALL_HEIGHT = 190; // the heat map, the histogram and the diversity chart

export const seriesStyle = (slot: number) => ({ "--series": `var(--series-${slot + 1})` }) as CSSProperties;

/** 0 up to the first round tick above `hi`, so a line never runs along the top edge. */
export function valueAxis(hi: number, box: Box): { ticks: number[]; y: Scale } {
  const top = hi > 0 ? hi : 1;
  const rough = niceTicks(0, top, 4);
  const step = rough.length > 1 ? rough[1] - rough[0] : top;
  const end = Math.ceil(top / step + 1e-9) * step;
  return { ticks: niceTicks(0, end, 4), y: linearScale(0, end, box.bottom, box.top) };
}

/**
 * The generation axis in px: generation u owns a column of width (right − left) / n centred at
 * x(u), from u₁ − ½ at the plot's left edge to u_n + ½ at its right edge.
 */
export function generationScale(units: number[], box: Box): Scale {
  return linearScale(units[0] - 0.5, units[units.length - 1] + 0.5, box.left, box.right);
}

/** The inverse of `generationScale`: a pixel along the plot back to a (fractional) generation. */
export function generationAt(units: number[], box: Box): Scale {
  return linearScale(box.left, box.right, units[0] - 0.5, units[units.length - 1] + 0.5);
}

/** The width of one generation's column in px. */
export function columnWidth(units: number[], box: Box): number {
  return (box.right - box.left) / Math.max(1, units[units.length - 1] - units[0] + 1);
}

/** Generation ticks: about one per 80 px of plot, whole generations only, and the first one when it fits. */
export function generationTicks(units: number[], box: Box): number[] {
  const first = units[0];
  const ticks = niceTicks(first, units[units.length - 1], tickCount(box.right - box.left)).filter((t) => Number.isInteger(t));
  return withFirstTick(ticks, first, generationScale(units, box));
}

/** The chosen generation as an accent column across the plot (under the data, so lines stay crisp). */
export function CursorColumn({ box, x, units, cursor, testId }: { box: Box; x: Scale; units: number[]; cursor: number; testId?: string }) {
  const c = columnWidth(units, box);
  return (
    <rect
      className="evolution-cursor"
      data-testid={testId}
      data-generation={cursor}
      x={x(cursor) - c / 2}
      y={box.top}
      width={c}
      height={box.bottom - box.top}
    />
  );
}

/** Axes, grid and the generation cursor shared by the charts over generations. */
export function GenerationFrame({
  box,
  x,
  units,
  yTicks,
  y,
  yTitle,
  cursor,
  children,
}: {
  box: Box;
  x: Scale;
  units: number[];
  yTicks: number[];
  y: Scale;
  yTitle: string;
  cursor: number | null;
  children: ReactNode;
}) {
  return (
    <>
      <YAxis box={box} scale={y} ticks={yTicks} format={formatNumber} label={yTitle} />
      {cursor !== null && <CursorColumn box={box} x={x} units={units} cursor={cursor} testId="evolution-cursor" />}
      <XAxis box={box} scale={x} ticks={generationTicks(units, box)} label="generation" />
      {children}
    </>
  );
}

// ── one start at a time (task 7.7 follow-up, ADR-059) ───────────────────────────────────────

export const ROW = 18; // the height of one start's row in the starts map and the outcome grid, in px

/** The margins of the starts map and the outcome grid: their plot is `starts` rows of ROW px. */
export const GRID_MARGIN = { ...M, right: 62 };
export const GRID_MARGIN_SMALL = { ...M, right: 16 };

export function gridHeight(starts: number): number {
  return M.top + starts * ROW + M.bottom;
}

/** Start labels down the left side of the starts map and the outcome grid; the raced one marked ▸. */
export function StartRows({
  box,
  starts,
  selected,
  marked,
}: {
  box: Box;
  starts: number;
  /** The start shown in the fitness charts ("Fitness on"), outlined; null for all starts. */
  selected: number | null;
  /** The start racing in the Environment view, marked ▸ in bold; null when none. */
  marked: number | null;
}) {
  const middle = box.top + (starts * ROW) / 2;
  return (
    <>
      {Array.from({ length: starts }, (_, s) => (
        <text
          key={s}
          className={s === marked || s === selected ? "tick tick-strong" : "tick"}
          x={box.left - 7}
          y={box.top + s * ROW + ROW / 2 + 3.5}
          textAnchor="end"
        >
          {s === marked ? "▸ " : ""}
          {s + 1}
        </text>
      ))}
      <text className="axis-label" x={12} y={middle} textAnchor="middle" transform={`rotate(-90 12 ${middle})`}>
        start
      </text>
      {selected !== null && (
        <rect
          className="evolution-start-row"
          data-testid="evolution-start-row"
          x={box.left - 2}
          y={box.top + selected * ROW}
          width={box.right - box.left + 4}
          height={ROW}
        />
      )}
    </>
  );
}
