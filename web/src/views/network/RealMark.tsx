import { barEnd } from "./networkLayout";

/**
 * The small upright mark on a bar that shows where the real car's value ends, while the diagram
 * draws a what-if (limitation LV.3, ADR-153). Nothing when the value is the same in both.
 */
export function RealMark({
  own,
  shown,
  x0,
  width,
  y,
  signed,
  testId,
}: {
  /** The real car's value and the one the bar shows. */
  own: number;
  shown: number;
  /** The bar: its left end, its width and the height of its middle. */
  x0: number;
  width: number;
  y: number;
  signed: boolean;
  testId: string;
}) {
  if (own === shown) return null;
  const x = barEnd(own, x0, width, signed);
  return <line x1={x} x2={x} y1={y - 7} y2={y + 7} className="net-real-mark" data-testid={testId} data-value={own} />;
}
