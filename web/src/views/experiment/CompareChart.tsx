import { useMemo, useState, type CSSProperties, type MouseEvent } from "react";

import type { CompareResponse } from "../../api/generated";
import {
  extent,
  formatNumber,
  formatPowerOfTen,
  linearScale,
  logScale,
  logTicks,
  nearestIndex,
  shortName,
  spreadLabels,
  thinBandPath,
  thinLinePath,
  yAxisMargin,
} from "./charts";
import { Figure, Plot, pointerIn, useBox, XAxis, YAxis } from "./Plot";

const HEIGHT = 340;
const M = { left: 58, right: 130, top: 14, bottom: 40 };
const LABEL_GAP = 14; // minimum vertical distance between two end-of-line labels, in px
const LABELS_FROM = 420; // chart width (px) from which the end labels are drawn (step X3)
const NARROW_RIGHT = 16; // right margin of a chart too narrow for end labels, in px

/** An end-of-line label: long names keep their end, where sweeps of one task differ. */
const endLabel = (name: string) => (name.length > 16 ? `…${name.slice(-15)}` : name);

/** Position of epoch u on a log axis: u + 1, so epoch 0 sits at the left edge. */
const shift = (u: number) => u + 1;

/** The CSS custom property that carries a group's series colour (slots 0..7 → --series-1..8). */
const seriesStyle = (slot: number) =>
  ({ "--series": `var(--series-${slot + 1})` }) as CSSProperties;

/**
 * Overlaid learning curves of several groups of runs (task 4.7b, ADR-033): for each group the IQR
 * band (Q1 to Q3 across its runs at every epoch), the median line and each run's own faint line.
 * Both axes are logarithmic. Everything comes from the server; a null median or quartile means
 * +infinity (diverged runs) and is drawn at the top edge. Hovering shows each group's median and
 * IQR at that epoch. Drawn at its real size (step X1); its end labels stay inside the plot (X3).
 * Since limitation L4.7 long curves are thinned for drawing (`thinIndices`: at most a few points
 * per pixel column), the paths are built once per answer and size, not on every hover, and the
 * legend names each group's optimiser and rate (`settings`, from the runs' configs).
 */
export function CompareChart({
  data,
  slots,
  metricLabel,
  settings = {},
}: {
  data: CompareResponse;
  slots: Record<string, number>;
  metricLabel: string;
  settings?: Record<string, string | null>;
}) {
  const [hover, setHover] = useState<number | null>(null);

  // The data's range and the y ticks depend only on the data; the scales also on the chart's
  // measured size, and the left margin on the longest tick label.
  const range = useMemo(() => {
    const finite: number[] = [];
    for (const g of data.groups)
      for (const series of [g.median, g.q1, g.q3])
        for (const v of series) if (v !== null && v > 0) finite.push(v);
    for (const r of data.runs)
      for (const v of r.values) if (v !== null && v > 0) finite.push(v);
    // A loop, not Math.min(...finite): spreading ~100 000 values (20 runs of 5000 epochs, Study
    // S3) into one call overflows the call stack.
    const [lo, hi] = finite.length ? extent(finite) : [1e-3, 1];
    const units = data.groups.flatMap((g) => g.unit);
    const [first, last] = units.length ? extent(units) : [0, 1];
    const allUnits = [...new Set(units)].sort((a, b) => a - b);
    const all = logTicks(lo, hi);
    const yTicks =
      all.length > 7 ? all.filter((_, i) => i % Math.ceil(all.length / 6) === 0) : all;
    return { domain: [all[0], all[all.length - 1]], yTicks, first, last, allUnits };
  }, [data]);
  const [ref, measured] = useBox(HEIGHT, {
    ...M,
    left: yAxisMargin(range.yTicks.map(formatPowerOfTen), M.left),
  });
  // A chart narrower than LABELS_FROM px has no room for end labels beside the plot: it leaves
  // them out (the legend under the chart still names every group) and keeps a narrow margin.
  const labelled = measured.width === 0 || measured.width >= LABELS_FROM;
  const box = labelled
    ? measured
    : { ...measured, right: Math.max(measured.left + 1, measured.width - NARROW_RIGHT) };

  const geometry = useMemo(() => {
    const { domain, yTicks, first, last, allUnits } = range;
    const y = logScale(domain[0], domain[1], box.bottom, box.top);
    const x = logScale(shift(first), shift(Math.max(last, first + 1)), box.left, box.right);
    const xTicks = [
      first,
      ...logTicks(1, Math.max(last, 1)).filter((t) => t > first && t <= last),
    ];
    // +infinity (null) and anything off the top is drawn at the top edge.
    const py = (v: number | null) =>
      v === null ? box.top : Math.max(box.top, y(Math.max(v, Number.MIN_VALUE)));
    return { x, py, yTicks, xTicks, first, last, allUnits, y };
  }, [range, box.left, box.right, box.top, box.bottom]);

  const { x, py, yTicks, xTicks, first, last, allUnits, y } = geometry;

  // Every path, thinned, built only when the data, the size or the colours change: a hover
  // re-renders the chart, and rebuilding 20 paths of 5,000 points each time took most of it.
  const groups = useMemo(
    () =>
      data.groups.map((g) => {
        const xs = g.unit.map((u) => x(shift(u)));
        return {
          group: g,
          slot: slots[g.group_id] ?? 0,
          xs,
          band: thinBandPath(xs, g.q1.map(py), g.q3.map(py)),
          median: thinLinePath(xs, g.median.map(py)),
          end: { x: xs[xs.length - 1], y: py(g.median[g.median.length - 1]) },
        };
      }),
    [data, slots, x, py],
  );
  const runLines = useMemo(
    () =>
      data.runs.map((r) => {
        const n = r.values.findIndex((v) => v === null);
        const end = n === -1 ? r.values.length : n; // a diverged run's line stops at its last finite value
        const xs = r.unit.slice(0, end).map((u) => x(shift(u)));
        const ys = r.values.slice(0, end).map((v) => py(v));
        return { run: r, slot: slots[r.group_id] ?? 0, d: thinLinePath(xs, ys) };
      }),
    [data, slots, x, py],
  );

  // End-of-line labels (identity is never colour alone): at least LABEL_GAP apart, and pushed
  // back up from the bottom so none leaves the plot (step X3, `spreadLabels`).
  const spread = spreadLabels(
    groups.map((g) => g.end.y),
    LABEL_GAP,
    box.top,
    box.bottom,
  );
  const labelY = Object.fromEntries(groups.map((g, i) => [g.group.group_id, spread[i]]));

  function onMove(event: MouseEvent<SVGRectElement>) {
    const t = linearScale(
      box.left,
      box.right,
      Math.log10(shift(first)),
      Math.log10(shift(Math.max(last, first + 1))),
    )(pointerIn(event).x);
    setHover(
      allUnits.length ? allUnits[nearestIndex(allUnits, 10 ** t - 1)] : null,
    );
  }

  const show = (v: number | null) => (v === null ? "∞" : formatNumber(v));
  const hoverRows =
    hover === null
      ? []
      : groups
          .map((g) => ({ g, i: g.group.unit.indexOf(hover) }))
          .filter(({ i }) => i >= 0)
          .map(({ g, i }) => ({
            id: g.group.group_id,
            slot: g.slot,
            name: shortName(g.group.group_id),
            value: `${show(g.group.median[i])} [${show(g.group.q1[i])}, ${show(g.group.q3[i])}]`,
          }));
  // The read-out is an HTML box over the chart (not SVG text); it sits right of the crosshair,
  // or left of it in the plot's right half.
  const hoverX = hover === null ? 0 : x(shift(hover));
  const hoverLeft = hoverX > (box.left + box.right) / 2;

  return (
    <Figure
      testId="compare-chart"
      objective="loss"
      title={`${metricLabel} after each epoch: median line, IQR band, one thin line per run`}
      footer={
        <div className="toy-legend" data-testid="compare-legend">
          {groups.map((g) => (
            <span key={g.group.group_id} className="toy-legend-item" style={seriesStyle(g.slot)}>
              <span className="cmp-swatch" />
              {shortName(g.group.group_id)} ({g.group.run_ids.length} run
              {g.group.run_ids.length === 1 ? "" : "s"}
              {settings[g.group.group_id] ? (
                <>
                  , <span data-testid="compare-legend-settings">{settings[g.group.group_id]}</span>
                </>
              ) : null}
              )
            </span>
          ))}
          <span className="toy-legend-item">
            <span className="cmp-swatch-band" /> IQR band (Q1 to Q3)
          </span>
        </div>
      }
    >
      <Plot
        plotRef={ref}
        box={box}
        label={`${metricLabel} of ${data.runs.length} runs in ${data.groups.length} groups, epochs ${first} to ${last}`}
        overlay={
          hover !== null && (
            <div
              className={hoverLeft ? "cmp-hover cmp-hover-left" : "cmp-hover"}
              data-testid="compare-hover"
              style={{ left: hoverX, top: box.top }}
            >
              <div className="cmp-hover-title">epoch {hover}: median [Q1, Q3]</div>
              {hoverRows.map((row) => (
                <div key={row.id} className="cmp-hover-row" style={seriesStyle(row.slot)}>
                  <span className="cmp-swatch" />
                  <span className="cmp-hover-name">{row.name}</span>
                  <span className="cmp-hover-value">{row.value}</span>
                </div>
              ))}
            </div>
          )
        }
      >
        <YAxis box={box} scale={y} ticks={yTicks} format={formatPowerOfTen} label={`${metricLabel} (log scale)`} />
        <XAxis box={box} scale={(t) => x(shift(t))} ticks={xTicks} label="epoch (log scale)" />

        {groups.map((g) => (
          <path
            key={`band-${g.group.group_id}`}
            className="cmp-band"
            style={seriesStyle(g.slot)}
            d={g.band}
            data-testid="compare-band"
            data-group-id={g.group.group_id}
          />
        ))}
        {runLines.map(({ run: r, slot, d }) => (
          <path
            key={`run-${r.run_id}`}
            className="cmp-run"
            style={seriesStyle(slot)}
            d={d}
            data-testid="compare-run-line"
            data-run-id={r.run_id}
          >
            <title>{`${shortName(r.run_id)}: final ${show(r.final)}${r.diverged ? " (diverged)" : ""}`}</title>
          </path>
        ))}
        {groups.map((g) => (
          <path
            key={`median-${g.group.group_id}`}
            className="cmp-median"
            style={seriesStyle(g.slot)}
            d={g.median}
            data-testid="compare-median"
            data-group-id={g.group.group_id}
          />
        ))}
        {labelled && groups.map((g) => (
          <g key={`label-${g.group.group_id}`} style={seriesStyle(g.slot)}>
            <line
              className="cmp-label-mark"
              x1={g.end.x + 4}
              x2={g.end.x + 14}
              y1={labelY[g.group.group_id]}
              y2={labelY[g.group.group_id]}
            />
            <text className="cmp-label" x={g.end.x + 18} y={labelY[g.group.group_id] + 4}>
              {endLabel(shortName(g.group.group_id))}
            </text>
          </g>
        ))}

        <rect
          className="toy-hit"
          x={box.left}
          y={box.top}
          width={box.right - box.left}
          height={box.bottom - box.top}
          onMouseMove={onMove}
          onMouseLeave={() => setHover(null)}
        />
        {hover !== null && (
          <line
            className="toy-crosshair"
            pointerEvents="none"
            data-testid="compare-crosshair"
            x1={hoverX}
            x2={hoverX}
            y1={box.top}
            y2={box.bottom}
          />
        )}
      </Plot>
    </Figure>
  );
}
