import { useId, useLayoutEffect, useState, type MouseEvent, type ReactNode } from "react";

import type { Scale } from "./charts";

// The chart kit (step X1, DESIGN_SPEC.md §8): the pieces every chart of the Experiment view is
// built from. A chart measures the width of its panel and draws at exactly that many pixels, so a
// tick label is 10.5 px and a line 2 px at any window size, and the pointer's position needs no
// conversion. The pure helpers (scales, ticks, paths, bars) stay in `charts.ts`; this file only
// lays SVG out. Every number drawn comes from the server (ADR-012).

export interface Margin {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

/** A chart's size and its plot area, all in pixels; `clip` is the id of its clip at the baseline. */
export interface Box {
  width: number;
  height: number;
  left: number;
  right: number;
  top: number;
  bottom: number;
  clip: string;
}

/**
 * The plot box of a chart `height` px tall with `margin`, at the width of the element the returned
 * ref is put on, kept up to date while the window or the panel changes size. The width is 0 until
 * measured. The ref is a callback, so a plot that appears later (after a loading message) is
 * measured when it appears.
 */
export function useBox(height: number, margin: Margin): [(el: HTMLDivElement | null) => void, Box] {
  const [el, setEl] = useState<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(0);
  const clip = `plot-clip-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  useLayoutEffect(() => {
    if (el === null) return;
    setWidth(Math.floor(el.clientWidth));
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    observer.observe(el);
    return () => observer.disconnect();
  }, [el]);
  return [
    setEl,
    {
      width,
      height,
      left: margin.left,
      right: Math.max(margin.left + 1, width - margin.right),
      top: margin.top,
      bottom: height - margin.bottom,
      clip,
    },
  ];
}

/** Where the pointer is, in px from the top left of the chart's SVG (the chart's own units). */
export function pointerIn(event: MouseEvent<Element>): { x: number; y: number } {
  const target = event.currentTarget as Element;
  const svg = target instanceof SVGSVGElement ? target : ((target as SVGElement).ownerSVGElement ?? target);
  const rect = svg.getBoundingClientRect();
  return { x: event.clientX - rect.left, y: event.clientY - rect.top };
}

/**
 * The measured plot: an SVG exactly as wide as its panel and `box.height` tall (nothing is drawn
 * until the width is known), with a clip at the baseline for capped bars, and `overlay` (the HTML
 * read-out) laid over it.
 */
export function Plot({
  plotRef,
  box,
  label,
  testId,
  overlay,
  onMouseLeave,
  children,
}: {
  plotRef: (el: HTMLDivElement | null) => void;
  box: Box;
  label: string;
  testId?: string;
  overlay?: ReactNode;
  onMouseLeave?: () => void;
  children: ReactNode;
}) {
  return (
    <div ref={plotRef} className="plot cmp-plot" style={{ height: box.height }}>
      {box.width > 0 && (
        <svg width={box.width} height={box.height} role="img" aria-label={label} data-testid={testId} onMouseLeave={onMouseLeave}>
          <defs>
            <clipPath id={box.clip}>
              <rect x={0} y={0} width={box.width} height={box.bottom} />
            </clipPath>
          </defs>
          {children}
        </svg>
      )}
      {box.width > 0 && overlay}
    </div>
  );
}

/** Horizontal gridlines with their values at the left, and the axis title turned up the left edge. */
export function YAxis({
  box,
  scale,
  ticks,
  format = String,
  label,
}: {
  box: Box;
  scale: Scale;
  ticks: readonly number[];
  format?: (value: number) => string;
  label?: ReactNode;
}) {
  const middle = (box.top + box.bottom) / 2;
  return (
    <g className="axis axis-y">
      {ticks.map((t) => (
        <g key={t}>
          <line className="grid" x1={box.left} x2={box.right} y1={scale(t)} y2={scale(t)} />
          <text className="tick" x={box.left - 7} y={scale(t) + 3.5} textAnchor="end">
            {format(t)}
          </text>
        </g>
      ))}
      {label !== undefined && (
        <text className="axis-label" x={12} y={middle} textAnchor="middle" transform={`rotate(-90 12 ${middle})`}>
          {label}
        </text>
      )}
    </g>
  );
}

/** The baseline, the values under it and the axis title. */
export function XAxis({
  box,
  scale,
  ticks,
  format = String,
  label,
  baseline = true,
}: {
  box: Box;
  scale: Scale;
  ticks: readonly number[];
  format?: (value: number) => string;
  label?: ReactNode;
  baseline?: boolean;
}) {
  return (
    <g className="axis axis-x">
      {baseline && <line className="baseline" x1={box.left} x2={box.right} y1={box.bottom} y2={box.bottom} />}
      {ticks.map((t) => (
        <text key={t} className="tick" x={scale(t)} y={box.bottom + 15} textAnchor="middle">
          {format(t)}
        </text>
      ))}
      {label !== undefined && (
        <text className="axis-label" x={(box.left + box.right) / 2} y={box.bottom + 31} textAnchor="middle">
          {label}
        </text>
      )}
    </g>
  );
}

/** The kinds of number a chart can show (DESIGN_SPEC.md §8.3). */
export const OBJECTIVES = {
  loss: {
    name: "Loss",
    arrow: "↓",
    note: "lower is better",
    tip: "A training objective of gradient methods: comparable only between runs of the same task and loss",
  },
  fitness: {
    name: "Fitness",
    arrow: "↑",
    note: "higher is better",
    tip: "One score for a whole drive: comparable only between runs with the same fitness function",
  },
  return: {
    name: "Return",
    arrow: "↑",
    note: "higher is better",
    tip: "The sum of an RL method's step rewards over a training drive: comparable only between runs with the same reward",
  },
  exam: {
    name: "Driving Exam",
    arrow: "↑",
    note: "the common yardstick",
    tip: "The same tracks, starts and limits for every network: the one measure that compares methods",
  },
  diversity: {
    name: "Diversity",
    arrow: "",
    note: "· not an objective",
    tip: "Describes the population; nothing is trained to raise or lower it",
  },
} as const;

export type ObjectiveKind = keyof typeof OBJECTIVES;

/** The objective of a run metric by its name: a loss, a fitness, a return, or neither (no badge). */
export function objectiveOf(metric: string): ObjectiveKind | undefined {
  if (metric.includes("loss")) return "loss";
  if (metric.includes("fitness")) return "fitness";
  if (metric.includes("return")) return "return";
  return undefined;
}

/**
 * The badge saying which kind of number a chart shows. Loss, fitness and the Driving Exam are
 * different objectives (PROJECT_CONCEPT §3), so every chart of one says which, and two of them are
 * never read as one scale. Its hint says what the number can be compared with.
 */
export function Objective({ kind }: { kind: ObjectiveKind }) {
  const o = OBJECTIVES[kind];
  return (
    <span className="objective" data-kind={kind} data-testid="objective" data-tip={o.tip}>
      <b>{o.name}</b>
      {o.arrow && <i>{o.arrow}</i>}
      {o.note}
    </span>
  );
}

type DataAttributes = Record<`data-${string}`, string | number | boolean | null | undefined>;

/**
 * A chart with its heading: the title (and an optional one-line note on how to read it), the
 * objective badge and any controls on the right, the chart, a legend or footer under it. `data`
 * holds the `data-*` attributes the browser tests read from the figure.
 */
export function Figure({
  title,
  note,
  objective,
  actions,
  footer,
  testId,
  className,
  data,
  children,
}: {
  title: ReactNode;
  note?: ReactNode;
  objective?: ObjectiveKind;
  actions?: ReactNode;
  footer?: ReactNode;
  testId?: string;
  className?: string;
  data?: DataAttributes;
  children: ReactNode;
}) {
  return (
    <figure className={className ? `figure ${className}` : "figure"} data-testid={testId} {...data}>
      <figcaption className="figure-head">
        <div className="figure-titles">
          <span className="figure-title">{title}</span>
          {note !== undefined && <span className="figure-note">{note}</span>}
        </div>
        {objective !== undefined && <Objective kind={objective} />}
        {actions}
      </figcaption>
      {children}
      {footer}
    </figure>
  );
}
