import type { ReactNode } from "react";

/**
 * A chart's hover read-out: a dark HTML card laid over the SVG (the redesign's read-out, dark in
 * both themes, like the Network diagram's card). It is HTML, not SVG text, so it stays sharp; and
 * since step X1 the charts are drawn at their real size, so `x` and `y` are plain pixels in the
 * chart. The card sits right of `x`, or left of it in the chart's right half (`width` is the
 * chart's width), so it never leaves the chart. Its parent is the chart's `Plot` (positioned).
 */
export function ChartHover({
  x,
  y,
  width,
  testId,
  children,
}: {
  x: number;
  y: number;
  width: number;
  testId?: string;
  children: ReactNode;
}) {
  return (
    <div className={x > width / 2 ? "cmp-hover cmp-hover-left" : "cmp-hover"} data-testid={testId} style={{ left: x, top: y }}>
      {children}
    </div>
  );
}
