import { useState, type CSSProperties } from "react";

import type { MethodCompareGroup } from "../../api/generated";
import { ChartHover } from "./ChartHover";
import { linearScale, niceTicks } from "./charts";
import { formatShare } from "./compareMethods";
import { Figure, Plot, useBox, XAxis } from "./Plot";
import { methodLabel } from "./runSummary";

const ROW = 30;
const M = { top: 22, right: 150, bottom: 40, left: 170 };
const NARROW = 560; // under this chart width the right-hand column is left out

/**
 * The exam strip (task 8.1; DESIGN_SPEC §8.5, the redesign's X14): every group on one axis, one
 * row each, sorted by median. A dot per seed, a thick tick at the median, a bar from Q1 to Q3; the
 * row label is the method and the sweep (a baseline: the method), so no legend is needed. Beside
 * each row, the median share of the training starts finished ("training laps"). The only chart
 * that puts different methods on one axis, because the Driving Exam is the one measure they share.
 * Every number comes from the server: the dots are `seed_values`, the tick and bar the table's
 * median and quartiles.
 */
export function ExamStrip({
  groups,
  metric,
  metricLabel,
  selectionLabel,
  slots,
  nameOf,
}: {
  groups: MethodCompareGroup[];
  metric: keyof MethodCompareGroup["table"];
  metricLabel: string;
  selectionLabel: string;
  slots: Record<string, number>;
  nameOf: (g: MethodCompareGroup) => string;
}) {
  const [hover, setHover] = useState<{ id: string; x: number; y: number } | null>(null);
  const rows = [...groups].sort((a, b) => b.table[metric].median - a.table[metric].median);
  const height = M.top + rows.length * ROW + M.bottom;
  const [ref, measured] = useBox(height, M);
  const wide = measured.width === 0 || measured.width >= NARROW;
  const box = wide ? measured : { ...measured, left: 120, right: Math.max(121, measured.width - 16) };
  const x = linearScale(0, 1, box.left, box.right);
  const ticks = niceTicks(0, 1, 5);
  const shown = rows.find((r) => r.group_id === hover?.id);

  return (
    <Figure
      testId="exam-strip"
      objective="exam"
      title={`Every method on the Driving Exam: ${metricLabel}`}
      note={`At ${selectionLabel}. Dot = one seed, tick = median over the seeds, bar = their middle half (Q1 to Q3).`}
    >
      <Plot
        plotRef={ref}
        box={box}
        label={`${metricLabel} of ${rows.length} groups, one row each`}
        overlay={
          shown &&
          hover && (
            <ChartHover x={hover.x} y={hover.y} width={box.width} testId="exam-strip-hover">
              <div className="cmp-hover-title">
                {methodLabel(shown.method)} · {nameOf(shown)}
              </div>
              <div className="cmp-hover-row">
                <span className="cmp-hover-name">median [Q1, Q3]</span>
                <span className="cmp-hover-value">
                  {formatShare(shown.table[metric].median)} [{formatShare(shown.table[metric].q1)},{" "}
                  {formatShare(shown.table[metric].q3)}]
                </span>
              </div>
              <div className="cmp-hover-row">
                <span className="cmp-hover-name">seeds</span>
                <span className="cmp-hover-value">{shown.seed_values.map(formatShare).join(", ")}</span>
              </div>
            </ChartHover>
          )
        }
      >
        {ticks.map((t) => (
          <line key={t} className="grid" x1={x(t)} x2={x(t)} y1={box.top} y2={box.bottom} />
        ))}
        <XAxis box={box} scale={x} ticks={ticks} format={formatShare} label={`${metricLabel} (one dot per seed)`} />
        {wide && (
          <text className="tick tick-strong" x={box.right + 14} y={box.top - 8}>
            training laps
          </text>
        )}
        {rows.map((g, k) => {
          const cy = box.top + k * ROW + ROW / 2;
          const s = g.table[metric];
          const style = (g.baseline ? {} : { "--series": `var(--series-${(slots[g.group_id] ?? 0) + 1})` }) as CSSProperties;
          return (
            <g
              key={g.group_id}
              className="strip-row"
              data-testid="exam-strip-row"
              data-group-id={g.group_id}
              data-baseline={g.baseline || undefined}
              style={style}
              onMouseMove={() => setHover({ id: g.group_id, x: x(s.median), y: cy + 10 })}
              onMouseLeave={() => setHover(null)}
            >
              <rect className="strip-hit" x={0} y={cy - ROW / 2} width={box.width} height={ROW} />
              <text className="strip-label" x={box.left - 12} y={cy + 4} textAnchor="end">
                {shorten(g.baseline ? methodLabel(g.method) : `${methodLabel(g.method)} · ${nameOf(g)}`, wide ? 26 : 17)}
              </text>
              {g.run_ids.length > 1 && <line className="strip-iqr" x1={x(s.q1)} x2={x(s.q3)} y1={cy} y2={cy} />}
              {g.seed_values.map((v, i) => (
                <circle key={i} className="strip-dot" cx={x(v)} cy={cy} r={3.5} data-testid="exam-strip-dot" />
              ))}
              <line className="strip-median" x1={x(s.median)} x2={x(s.median)} y1={cy - 9} y2={cy + 9} />
              {wide && (
                <text className="tick" x={box.right + 14} y={cy + 4}>
                  {Math.round(g.table.training_completion.median * 100)} %
                  {g.run_ids.length > 1 ? ` · ${g.run_ids.length} seeds` : " · 1 run"}
                </text>
              )}
            </g>
          );
        })}
      </Plot>
    </Figure>
  );
}

/** A label cut to `n` characters, keeping its end (where sweeps differ) after an ellipsis. */
function shorten(label: string, n: number): string {
  return label.length > n ? `${label.slice(0, 8)}…${label.slice(-(n - 9))}` : label;
}
