// How each of the selected car's five rays looks, whatever draws it (moved out of `drawOverlays.ts` in
// task 13.4, so the top-down view and the 3D cameras cannot disagree). Widths are in CSS pixels.

import { maxAbs, rayWidth } from "../network/inspect";
import type { Theme } from "./scene";
import type { SceneData } from "./sceneData";

export interface RayLook {
  colour: string;
  width: number;
  /** Below 1 for the rays that are not emphasised while others are. */
  alpha: number;
  /** Whether the ray met a road edge within its range. */
  hit: boolean;
  dashed: boolean;
  /** The distance, "≥50 m" without a hit, or the slope "s +0.57" while an output is selected. */
  label: string;
  /** The label's text colour. */
  ink: string;
}

/**
 * The looks of rays of `distances` metres and range R = `range`. Colour by d/R: below 0.2 danger, below
 * 0.5 near, otherwise clear; no hit is dashed. With an output selected the colour is the sign of its
 * sensitivity and the width its size. Example with R = 50: 8 m is danger (0.16), 20 m near (0.4).
 */
export function rayLooks(
  theme: Pick<Theme, "pos" | "neg" | "rayNone" | "rayDanger" | "rayNear" | "rayClear" | "hudText" | "hudMuted">,
  { raySensitivity, highlight }: Pick<SceneData, "raySensitivity" | "highlight">,
  distances: number[],
  range: number,
): RayLook[] {
  const strongest = raySensitivity === null ? 1 : maxAbs(raySensitivity);
  return distances.map((distance, k) => {
    const hit = distance < range - 1e-6;
    const emphasised = highlight.includes(k);
    const s = raySensitivity?.[k];
    const shared = {
      alpha: highlight.length > 0 && !emphasised ? 0.28 : 1,
      hit,
      dashed: !hit && s === undefined,
      ink: hit || raySensitivity !== null ? theme.hudText : theme.hudMuted,
    };
    if (s !== undefined) {
      return {
        ...shared,
        colour: s < 0 ? theme.neg : theme.pos,
        width: rayWidth(s, strongest),
        label: `s ${s >= 0 ? "+" : "−"}${Math.abs(s).toFixed(2)}`,
      };
    }
    const fraction = distance / range;
    return {
      ...shared,
      colour: !hit ? theme.rayNone : fraction < 0.2 ? theme.rayDanger : fraction < 0.5 ? theme.rayNear : theme.rayClear,
      width: emphasised ? 4.5 : hit ? 2 : 1.2,
      label: hit ? `${distance.toFixed(1)} m` : `≥${range.toFixed(0)} m`,
    };
  });
}
