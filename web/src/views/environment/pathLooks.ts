// How the decision trail and the what-if paths look, whatever draws them (task 13.6, ADR-156), so the
// top-down view and the 3D cameras cannot disagree. Widths and dashes are in CSS pixels of the
// top-down view; the 3D cameras lay them on the road in metres (`three/paths.ts`).

import type { Theme } from "./scene";
import { trailStyle } from "./trailLayout";

/** One line: its colour (its own opacity included), its width and an extra opacity. */
export interface LineLook {
  colour: string;
  width: number;
  alpha: number;
}

const line = (colour: string, width: number): LineLook => ({ colour, width, alpha: 1 });

/** The dark edge under the whole trail: wider when the trail is coloured by values. */
export function trailCasing(values: number[] | null): LineLook {
  return line("rgba(8, 10, 14, 0.42)", values === null ? 4.5 : 7.5);
}

/**
 * The piece of trail from point `k` to the next: the selection colour without values, otherwise by the
 * value at `k`. Example: 0.5 → the positive colour, 3.5 px wide, opacity 0.675.
 */
export function trailLook(theme: Pick<Theme, "pos" | "neg" | "select">, values: number[] | null, k: number): LineLook {
  if (values === null) return line(theme.select, 2.25);
  const { positive, width, alpha } = trailStyle(values[k] ?? 0);
  return { colour: positive ? theme.pos : theme.neg, width, alpha };
}

/** Whether the trail runs on from point `k` to the next: no remembered step is missing between them. */
export function trailJoined(steps: readonly number[], k: number): boolean {
  return steps[k + 1] === steps[k] + 1;
}

/** The two held-action paths: the real action dashed white, the what-if action solid in the selection colour. */
export function ghostLooks(theme: Pick<Theme, "select">) {
  const dark = "rgba(8, 10, 14, 0.4)";
  const white = "rgba(255, 255, 255, 0.85)";
  return {
    real: { casing: line(dark, 5), line: line(white, 2), dash: [6, 6] as [number, number] },
    whatIf: { casing: line(dark, 6), line: line(theme.select, 3) },
    /** Where the real path ends: a dark dot under a bright one, radii in pixels. */
    end: { dark: { colour: "rgba(8, 10, 14, 0.6)", radius: 4.5 }, bright: { colour: white, radius: 3 } },
  };
}
