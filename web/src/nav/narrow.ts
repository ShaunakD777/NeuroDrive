import { useLayoutEffect, useState, useSyncExternalStore } from "react";

// Small windows and narrow views (redesign step R1, ADR-066). A view adapts to its own width
// wherever CSS can do it (container queries in the stylesheets); the few rules that change *what is
// rendered*, not only how it is laid out, are here, so they are tested in one place:
//   - the window: under 860 px Split and All stack their views and the drawer goes under the view;
//   - the Network view: under 560 px it shows the compact summary instead of the diagram;
//   - the Environment view: under 600 px its scenario fields fold behind a "Scenario" button.

/** Below this window width (px) three columns of at least 280 px no longer fit (3 · 280 + 12). */
export const NARROW_WINDOW_PX = 860;

/**
 * Below this Network view width (px) the diagram's input labels, 12.5 of its 860 units, would be
 * drawn under about 7.5 px: t = 12.5 · (v − 34) / 860, which is 7.6 px at v = 560.
 */
export const DIAGRAM_MIN_VIEW_PX = 560;

/** Below this Environment view width (px) the scenario fields fold away, so the track comes first. */
export const SCENARIO_FOLD_PX = 600;

/** Minimum panel sizes (px) in the side-by-side layouts. */
export const ALL_PANEL_MIN_PX = 280;
export const SPLIT_PANEL_MIN_PX = 320;

/** Whether a window `width` px wide is narrow: Split and All stack, the drawer goes under the view. */
export function isNarrowWindow(width: number): boolean {
  return width < NARROW_WINDOW_PX;
}

/** Whether a Network view `width` px wide shows the full diagram (0 = not measured yet: yes). */
export function showsDiagram(width: number): boolean {
  return width === 0 || width >= DIAGRAM_MIN_VIEW_PX;
}

/** Whether an Environment view `width` px wide folds its scenario fields (0 = not measured: no). */
export function foldsScenario(width: number): boolean {
  return width > 0 && width < SCENARIO_FOLD_PX;
}

function subscribeResize(onChange: () => void): () => void {
  window.addEventListener("resize", onChange);
  return () => window.removeEventListener("resize", onChange);
}

/** Whether the window is narrow (`isNarrowWindow`), kept in step while it is resized. */
export function useNarrowWindow(): boolean {
  return useSyncExternalStore(
    subscribeResize,
    () => isNarrowWindow(window.innerWidth),
    () => false,
  );
}

/**
 * The width (CSS px, whole) of the element the returned callback ref is put on, kept up to date
 * while it changes size; 0 until measured. A callback ref, so an element that appears later is
 * measured when it appears.
 */
export function useWidth<T extends HTMLElement>(): [(el: T | null) => void, number] {
  const [el, setEl] = useState<T | null>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    if (el === null) return;
    setWidth(Math.floor(el.getBoundingClientRect().width));
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.borderBoxSize?.[0]?.inlineSize ?? entry.contentRect.width)));
    observer.observe(el);
    return () => observer.disconnect();
  }, [el]);
  return [setEl, width];
}
