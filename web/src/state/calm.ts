import type { StoreApi } from "zustand";
import { useStore } from "zustand";
import { createStore } from "zustand/vanilla";

import { type LiveState, useLive } from "./live";

// A calmer copy of the live store (task 12.3). Frames arrive 30 times a second, which the cars on
// the canvas need and a person reading a table or a long chart does not: rebuilding the look-back
// strip (10,800 points after a minute of driving) and 51 rows of standings for every frame kept the
// browser's one drawing thread busy. Panels like these read `useCalmLive` instead of `useLive`.

/** What changes with every frame while driving (`neuronSettings` is read again from each one). */
const PER_FRAME = new Set<string>(["frame", "trail", "neuronSettings"]);

/** While driving, the calm copy moves on at most once per this many milliseconds (5 per second). */
export const CALM_MS = 200;

/**
 * Must the calm copy catch up right now, whatever the clock says? Yes unless the only news is that
 * the same car drove on: while paused, at a play or pause, for another car, a fresh start, or a
 * change of anything but the frame and its trail (a new scenario, an ending, a lost connection).
 */
export function catchUpNow<S extends Pick<LiveState, "frame" | "trail">>(calm: S, live: S): boolean {
  const before = calm.frame;
  const now = live.frame;
  if (before === null || now === null || !before.playing || !now.playing) return true;
  if (before.selected?.index !== now.selected?.index || now.step < before.step) return true;
  if (calm.trail?.car !== live.trail?.car) return true;
  return (Object.keys(live) as (keyof S & string)[]).some((key) => !PER_FRAME.has(key) && live[key] !== calm[key]);
}

/**
 * A store that follows `source`: at once when `catchUpNow` says so, otherwise at most every `ms`
 * milliseconds of `clock`. One message may change the source several times (a frame, then its
 * trail), so it looks once per message, after the last change. It needs no timer: while driving
 * the next frame is never far away, and a pause always sends a frame of its own.
 */
export function followCalmly<S extends Pick<LiveState, "frame" | "trail">>(
  source: Pick<StoreApi<S>, "getState" | "subscribe">,
  ms = CALM_MS,
  clock: () => number = () => performance.now(),
): StoreApi<S> {
  const calm = createStore<S>()(() => source.getState());
  let last = -Infinity;
  let waiting = false;
  source.subscribe(() => {
    if (waiting) return;
    waiting = true;
    queueMicrotask(() => {
      waiting = false;
      const now = clock();
      if (now - last < ms && !catchUpNow(calm.getState(), source.getState())) return;
      last = now;
      calm.setState(source.getState(), true);
    });
  });
  return calm;
}

const calmLive = followCalmly(useLive);

/** Like `useLive`, but while driving it changes at most 5 times a second; exact whenever paused. */
export function useCalmLive<T>(selector: (state: LiveState) => T): T {
  return useStore(calmLive, selector);
}
