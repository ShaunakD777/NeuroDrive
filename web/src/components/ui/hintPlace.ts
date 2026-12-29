// Where a control's hint goes (limitation LV.5, ADR-151). A pure function, so it can be unit-tested;
// `Hint.tsx` measures and draws.

/** Free space between a hint and every edge of the window, CSS pixels. */
export const HINT_BORDER = 8;
/** Free space between a hint and its control, CSS pixels. */
export const HINT_GAP = 7;

/**
 * The left and top edge of a hint, `w` × `h` px, for a control at `control` in a window `W` × `H`.
 *
 * Sideways the hint is centred on the control's middle c, then moved inside the window:
 * left = max(8, min(c − w/2, W − w − 8)). Example: c = 100, w = 268, W = 390: c − w/2 = −34, so
 * left = 8 and the hint ends at 276. It hangs 7 px under the control; if it would then end less than
 * 8 px above the window's bottom edge and there is room above the control, it stands 7 px above.
 */
export function placeHint(
  control: { left: number; right: number; top: number; bottom: number },
  hint: { w: number; h: number },
  window: { w: number; h: number },
): { left: number; top: number } {
  const middle = (control.left + control.right) / 2;
  const left = Math.max(HINT_BORDER, Math.min(middle - hint.w / 2, window.w - hint.w - HINT_BORDER));
  const under = control.bottom + HINT_GAP;
  const above = control.top - HINT_GAP - hint.h;
  const fitsUnder = under + hint.h <= window.h - HINT_BORDER;
  return { left, top: fitsUnder || above < HINT_BORDER ? under : above };
}
