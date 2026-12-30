// The selected car's data on the track, in CSS pixels (task E2, DESIGN_SPEC §7.3–7.4): its decision
// trail, its sensor fan and five rays, and the what-if paths. Every line has a dark casing under
// it, so it reads on asphalt, kerb and grass alike.

import { placeRayLabels, PILL_HEIGHT, placeTag } from "./cars";
import { rayEnd, worldToScreen } from "./geometry";
import { ghostLooks, type LineLook, trailCasing, trailJoined, trailLook } from "./pathLooks";
import { rayLooks } from "./rayLooks";
import type { Scene, Theme } from "./scene";
import { raySource } from "./sceneData";

const NUMBER_FONT = "500 11px 'IBM Plex Mono', ui-monospace, monospace";
/** What a tag belongs to: a point on the canvas, the canvas size, and a y to take instead at the top. */
interface PillAnchor {
  point: [number, number];
  size: { w: number; h: number };
  below?: number;
}

/** Pixels over which a ray fades in from the car, so the car itself stays readable. */
const RAY_FADE = 26;

/**
 * A rounded label pill at (x, y): x is its left edge (or its middle with `align: "center"`), y its
 * vertical centre. Used for the ray labels and the cars' tags. With `on` (the canvas point the tag
 * belongs to, and the canvas size) it is kept on the canvas, or left out when that point is off it
 * (`placeTag`); `below` is the y it takes when it does not fit at the top.
 */
export function pill(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  options: { bg: string; fg: string; align?: "left" | "center"; font?: string; border?: string; height?: number; on?: PillAnchor },
): void {
  ctx.font = options.font ?? NUMBER_FONT;
  const h = options.height ?? PILL_HEIGHT;
  const w = Math.max(h, Math.ceil(ctx.measureText(text).width) + (h < PILL_HEIGHT ? 8 : 10));
  let left = options.align === "center" ? x - w / 2 : x;
  if (options.on !== undefined) {
    const { point, size, below } = options.on;
    const spot = placeTag(point, { x: left, y, below }, { w, h }, size);
    if (spot === null) return;
    left = spot.x;
    y = spot.y;
  }
  ctx.beginPath();
  ctx.roundRect(left, y - h / 2, w, h, 4);
  ctx.fillStyle = options.bg;
  ctx.fill();
  if (options.border) {
    ctx.lineWidth = 1;
    ctx.strokeStyle = options.border;
    ctx.stroke();
  }
  ctx.fillStyle = options.fg;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText(text, left + 5, y + 0.5);
}

/**
 * The selected car's five rays: a faint fan through their ends (the field of view), then each ray
 * cased in dark and fading in from the car, a ringed dot where it hits, and a label pill placed so
 * neighbours do not stack (`placeRayLabels`). Colours, widths and texts come from `rayLooks`.
 */
export function drawRays(ctx: CanvasRenderingContext2D, theme: Theme, scene: Scene): void {
  const { scenario } = scene;
  const source = raySource(scene);
  if (scenario === null || source === null) return;
  const { x, y, psi, distances } = source;
  const [sx, sy] = worldToScreen(scene.camera, scene.size, x, y);
  const ends = distances.map((distance, k) => {
    const [ex, ey] = rayEnd(x, y, psi, scenario.ray_angles[k], distance);
    return worldToScreen(scene.camera, scene.size, ex, ey);
  });
  const looks = rayLooks(theme, scene, distances, scenario.ray_range);

  // The field of view.
  ctx.beginPath();
  ctx.moveTo(sx, sy);
  ends.forEach(([ex, ey]) => ctx.lineTo(ex, ey));
  ctx.closePath();
  ctx.fillStyle = "rgba(255, 255, 255, 0.055)";
  ctx.fill();

  ctx.lineCap = "round";
  looks.forEach(({ colour, width, alpha, hit, dashed }, k) => {
    const [ex, ey] = ends[k];
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.strokeStyle = "rgba(8, 10, 14, 0.35)";
    ctx.lineWidth = width + 2.5;
    ctx.stroke();
    // Transparent at the car, full colour after RAY_FADE px (or 35 % of a short ray).
    const length = Math.hypot(ex - sx, ey - sy);
    const gradient = ctx.createLinearGradient(sx, sy, ex, ey);
    gradient.addColorStop(0, "rgba(255, 255, 255, 0)");
    gradient.addColorStop(Math.min(0.35, RAY_FADE / Math.max(RAY_FADE, length)), colour);
    gradient.addColorStop(1, colour);
    ctx.strokeStyle = gradient;
    ctx.lineWidth = width;
    if (dashed) ctx.setLineDash([5, 6]);
    ctx.stroke();
    ctx.setLineDash([]);
    if (hit) {
      ctx.beginPath();
      ctx.arc(ex, ey, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(8, 10, 14, 0.75)";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(ex, ey, 3, 0, Math.PI * 2);
      ctx.fillStyle = colour;
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  });

  // The labels: the distance, or the slope "s +0.57" while an output is selected.
  ctx.font = NUMBER_FONT;
  const widths = looks.map(({ label }) => Math.ceil(ctx.measureText(label).width) + 10);
  const spots = placeRayLabels([sx, sy], ends, widths, scene.highlight, scene.compact, scene.size);
  spots.forEach((spot, k) => {
    if (spot === null) return;
    ctx.globalAlpha = looks[k].alpha;
    pill(ctx, looks[k].label, spot.x, spot.y, { bg: theme.hudBg, fg: looks[k].ink });
  });
  ctx.globalAlpha = 1;
}

/** A world polyline as a screen path (not stroked). */
function polyline(ctx: CanvasRenderingContext2D, scene: Scene, points: number[][]): void {
  ctx.beginPath();
  points.forEach(([x, y], k) => {
    const [px, py] = worldToScreen(scene.camera, scene.size, x, y);
    if (k === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
}

/** Stroke the current path as `look` says. */
function strokeAs(ctx: CanvasRenderingContext2D, look: LineLook): void {
  ctx.strokeStyle = look.colour;
  ctx.lineWidth = look.width;
  ctx.stroke();
}

/**
 * The two held-action paths (under the cars): the real action dashed white, the what-if action
 * solid in the selection colour, both cased in dark; a dot where the real one ends (`ghostLooks`).
 */
export function drawGhostPaths(ctx: CanvasRenderingContext2D, theme: Theme, scene: Scene): void {
  const ghost = scene.ghost;
  if (ghost === null) return;
  const { real, whatIf, end } = ghostLooks(theme);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  polyline(ctx, scene, ghost.real);
  strokeAs(ctx, real.casing);
  ctx.setLineDash(real.dash);
  strokeAs(ctx, real.line);
  ctx.setLineDash([]);
  polyline(ctx, scene, ghost.what_if);
  strokeAs(ctx, whatIf.casing);
  strokeAs(ctx, whatIf.line);
  const [rx, ry] = worldToScreen(scene.camera, scene.size, ghost.real_end[0], ghost.real_end[1]);
  for (const { colour, radius } of [end.dark, end.bright]) {
    ctx.beginPath();
    ctx.arc(rx, ry, radius, 0, Math.PI * 2);
    ctx.fillStyle = colour;
    ctx.fill();
  }
}

/**
 * The decision trail: a dark casing along the remembered path, then either one line in the
 * selection colour (no output selected) or one segment per step coloured by the output's sign
 * and sized by its value (`trailLook`). A gap in the remembered steps leaves a gap in the line.
 */
export function drawTrail(ctx: CanvasRenderingContext2D, theme: Theme, scene: Scene): void {
  const trail = scene.trail;
  if (trail === null || trail.points.length < 2) return;
  const screen = trail.points.map(([x, y]) => worldToScreen(scene.camera, scene.size, x, y));
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  // One path for the whole trail, broken at gaps.
  ctx.beginPath();
  screen.forEach(([px, py], k) => {
    if (k === 0 || !trailJoined(trail.steps, k - 1)) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  strokeAs(ctx, trailCasing(trail.values));
  if (trail.values === null) {
    strokeAs(ctx, trailLook(theme, null, 0));
    return;
  }
  for (let k = 0; k + 1 < screen.length; k++) {
    if (!trailJoined(trail.steps, k)) continue;
    const look = trailLook(theme, trail.values, k);
    ctx.globalAlpha = look.alpha;
    ctx.beginPath();
    ctx.moveTo(screen[k][0], screen[k][1]);
    ctx.lineTo(screen[k + 1][0], screen[k + 1][1]);
    strokeAs(ctx, look);
  }
  ctx.globalAlpha = 1;
}
