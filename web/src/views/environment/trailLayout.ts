// Pure helpers for the decision trail (task 2.11). They only pick and place numbers the server
// sent (where the car was, what it decided, what that earned and what the critic expected);
// nothing here simulates or computes the network, a return or an advantage.

import type { Trail } from "../../state/live";
import type { TrailColour } from "../../state/selection";

/**
 * The colour choice that applies to this trail: "value" needs a critic, so without one it falls
 * back to the decision (the choice itself is kept for the next checkpoint that has one).
 */
export function activeColour(trail: Pick<Trail, "value"> | null, colour: TrailColour): TrailColour {
  return colour === "value" && (trail === null || trail.value === null) ? "decision" : colour;
}

/** The reward row's scale: the largest step reward in the window (at least 0.001). The crash
 * penalty is many times larger than any step's reward, so it is marked, not drawn to scale. */
export function rewardTop(reward: readonly number[]): number {
  return reward.reduce((m, r) => Math.max(m, r), 0.001);
}

/**
 * What colours each trail point, from -1 to 1, or null to draw the trail plain. "decision": output
 * `m` (0 steer, 1 throttle) there, null when no output is selected. "reward": the step reward as a
 * share of the window's largest. "value": the critic's V as a share of the window's largest |V|.
 */
export function trailValues(trail: Trail | null, m: number | null, colour: TrailColour = "decision"): number[] | null {
  if (trail === null) return null;
  const active = activeColour(trail, colour);
  if (active === "reward") {
    const top = rewardTop(trail.reward);
    return trail.reward.map((r) => Math.max(-1, Math.min(1, r / top)));
  }
  if (active === "value" && trail.value !== null) {
    const top = trail.value.reduce((t, v) => Math.max(t, Math.abs(v)), 0.001);
    return trail.value.map((v) => v / top);
  }
  return m === null ? null : trail.action.map((a) => a[m] ?? 0);
}

/** A polyline through the points (xs[i], ys[i]) for i from `from` up to, not including, `to`. */
export function polyline(xs: readonly number[], ys: readonly number[], from = 0, to = ys.length): string {
  let d = "";
  for (let i = from; i < to; i++) d += `${i === from ? "M" : "L"}${xs[i].toFixed(1)} ${ys[i].toFixed(1)}`;
  return d;
}

/**
 * The gap between two lines as two filled bands: `above` where line a lies higher on screen than
 * line b (a smaller y), `below` where it lies lower. Where the order is the other way round the
 * band has no height, so only the right colour shows.
 */
export function gapPaths(xs: readonly number[], a: readonly number[], b: readonly number[]): { above: string; below: string } {
  const n = Math.min(a.length, b.length);
  if (n === 0) return { above: "", below: "" };
  const closed = (edge: (i: number) => number) => {
    let d = "";
    for (let i = 0; i < n; i++) d += `${i === 0 ? "M" : "L"}${xs[i].toFixed(1)} ${edge(i).toFixed(1)}`;
    for (let i = n - 1; i >= 0; i--) d += `L${xs[i].toFixed(1)} ${b[i].toFixed(1)}`;
    return `${d}Z`;
  };
  return { above: closed((i) => Math.min(a[i], b[i])), below: closed((i) => Math.max(a[i], b[i])) };
}

/**
 * Colour and width for one trail segment of value `v` (−1..1): the sign picks the colour (the same
 * as the ray colours: positive = accent, negative = warn), the size picks the strength.
 */
export function trailStyle(v: number): { positive: boolean; width: number; alpha: number } {
  const size = Math.min(1, Math.abs(v));
  return { positive: v >= 0, width: 1.5 + 4 * size, alpha: 0.35 + 0.65 * size };
}

/**
 * The trail point nearest to (px, py) on screen, if one is within `radius` pixels: returns its step,
 * or null. `screen[i]` is where trail point i is drawn.
 */
export function nearestTrailStep(
  screen: [number, number][],
  steps: number[],
  px: number,
  py: number,
  radius: number,
): number | null {
  let best: number | null = null;
  let bestDistance = radius;
  screen.forEach(([sx, sy], i) => {
    const d = Math.hypot(sx - px, sy - py);
    if (d <= bestDistance) {
      bestDistance = d;
      best = steps[i];
    }
  });
  return best;
}

/** "4.0 s ago" for a step `back` steps before now, with physics step `dt`. */
export function agoText(back: number, dt: number): string {
  return `${(back * dt).toFixed(1)} s ago`;
}
