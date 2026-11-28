import { useLive } from "../../state/live";
import { type Box, curveBounds, curvePoints } from "./curve";
import { plotPoint } from "./inspect";
import { num } from "./networkLayout";

const BOX: Box = { left: 8, top: 8, width: 134, height: 70 };

/**
 * The activation function f with one neuron's own point on it (redesign step N2): where its
 * weighted sum z lands on the curve shows whether a change in z still moves the value
 * (the steep middle) or barely does (the flat ends: saturation). The curve is Python's
 * (`GET activations`, sampled from z = −5 to 5) and the point is Python's (z, f(z)); nothing is
 * evaluated here. Left out until the curves have arrived. The neuron driver's page (step N3)
 * draws it larger and names its dot `curve-dot` with `dotTestId`.
 */
export function ActivationPlot({
  z,
  a,
  name,
  dotTestId,
}: {
  z: number;
  a: number;
  name: string;
  dotTestId?: string;
}) {
  const curves = useLive((s) => s.activations);
  const values = curves?.curves[name];
  if (curves === null || values === undefined) return null;
  const bounds = curveBounds(values);
  const p = plotPoint(z, a, values, BOX);
  const right = BOX.left + BOX.width;
  const bottom = BOX.top + BOX.height;
  return (
    <svg
      viewBox="0 0 150 86"
      className="actplot"
      role="img"
      aria-label={`${name}: z = ${num(z, 3)} gives ${num(a, 3)}`}
      data-testid="activation-plot"
      data-z={z}
      data-a={a}
      data-x={p.x}
      data-y={p.y}
      data-off={p.off}
    >
      <line x1={BOX.left} x2={right} y1={p.y0} y2={p.y0} className="actplot-axis" />
      <line x1={p.x0} x2={p.x0} y1={BOX.top} y2={bottom} className="actplot-axis" />
      <polyline points={curvePoints(curves.z, values, bounds, BOX)} className="actplot-curve" />
      <line x1={p.x} x2={p.x} y1={p.y0} y2={p.y} className="actplot-guide" />
      <line x1={p.x0} x2={p.x} y1={p.y} y2={p.y} className="actplot-guide" />
      <circle
        cx={p.x}
        cy={p.y}
        r={4.5}
        className={p.off ? "actplot-dot actplot-dot-off" : "actplot-dot"}
        data-testid={dotTestId}
      />
      <text x={right} y={p.y0 + 11} textAnchor="end" className="actplot-text">
        z
      </text>
      <text x={BOX.left + 2} y={BOX.top + 8} className="actplot-text">
        {name}(z)
      </text>
    </svg>
  );
}
