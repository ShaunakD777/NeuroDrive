import { describe, expect, it } from "vitest";
import { createStore } from "zustand/vanilla";

import type { FrameMessage } from "../api/generated";
import { DRAWER_MS, catchUpNow, followCalmly } from "./calm";
import type { LiveState, Trail } from "./live";

type Slice = Pick<LiveState, "frame" | "trail" | "status" | "episodeEnd" | "neuronSettings">;

const frame = (step: number, playing = true, index = 0) =>
  ({ type: "frame", step, playing, selected: { index } }) as unknown as FrameMessage;
const trail = (car: number, steps: number) => ({ car, steps: Array.from({ length: steps }, (_, i) => i) }) as Trail;
const START: Slice = { frame: null, trail: null, status: "connected", episodeEnd: null, neuronSettings: null };
const settled = () => Promise.resolve(); // lets the store's microtask run, as after a message

/** A source store, its calm copy, a clock the test moves, and how often the copy changed. */
function setUp(first: Partial<Slice>, ms = 200) {
  const source = createStore<Slice>()(() => ({ ...START, ...first }));
  const time = { now: 1000 };
  const calm = followCalmly(source, ms, () => time.now);
  const changes = { count: 0 };
  calm.subscribe(() => (changes.count += 1));
  return { source, calm, time, changes };
}

describe("the calm copy of the live store", () => {
  it("follows 30 frames a second of driving only 5 times a second", async () => {
    const { source, calm, time, changes } = setUp({ frame: frame(0) });
    for (let step = 1; step <= 90; step++) {
      time.now += 1000 / 30;
      source.setState({ frame: frame(step), trail: trail(0, step) });
      await settled();
      expect(source.getState().frame!.step - calm.getState().frame!.step).toBeLessThanOrEqual(6); // 200 ms behind at most
    }
    expect(changes.count).toBeGreaterThanOrEqual(14); // 3 seconds x 5
    expect(changes.count).toBeLessThanOrEqual(16);
  });

  it("follows the drawer's network on every second frame, however the frames jitter (L12.13)", async () => {
    for (const jitter of [0, 1, -1]) {
      const { source, calm, time, changes } = setUp({ frame: frame(0) }, DRAWER_MS);
      for (let step = 1; step <= 90; step++) {
        time.now += 1000 / 30 + (step % 2 === 0 ? jitter : -jitter); // 33.3 ms, give or take 1
        source.setState({ frame: frame(step) });
        await settled();
        expect(source.getState().frame!.step - calm.getState().frame!.step).toBeLessThanOrEqual(1);
      }
      expect(changes.count).toBe(45); // 3 seconds x 15
    }
  });

  it("is exact at once when the drive pauses, and while it is paused", async () => {
    const { source, calm } = setUp({ frame: frame(0) });
    source.setState({ frame: frame(1) });
    await settled();
    source.setState({ frame: frame(2) }); // too soon: the clock has not moved
    await settled();
    expect(calm.getState().frame!.step).toBe(1);
    source.setState({ frame: frame(3, false) }); // the pause
    await settled();
    expect(calm.getState().frame!.step).toBe(3);
    source.setState({ frame: frame(4, false) }); // Step, while paused
    await settled();
    expect(calm.getState()).toBe(source.getState());
  });

  it("looks once per message, after the frame and its trail have both arrived", async () => {
    const { source, calm, changes } = setUp({ frame: frame(5, false) });
    source.setState({ frame: frame(6, false) });
    source.setState({ trail: trail(0, 6) });
    expect(changes.count).toBe(0);
    await settled();
    expect(changes.count).toBe(1);
    expect(calm.getState().trail!.steps).toHaveLength(6);
  });

  it("waits for nothing but the same car driving on", () => {
    const calm: Slice = { ...START, frame: frame(10), trail: trail(0, 10) };
    expect(catchUpNow(calm, { ...calm, frame: frame(11), trail: trail(0, 11) })).toBe(false);
    expect(catchUpNow(calm, { ...calm, neuronSettings: {} as LiveState["neuronSettings"] })).toBe(false); // every frame brings it
    expect(catchUpNow(calm, { ...calm, frame: frame(11, true, 3) })).toBe(true); // another car
    expect(catchUpNow(calm, { ...calm, trail: trail(3, 1) })).toBe(true); // another car's trail
    expect(catchUpNow(calm, { ...calm, frame: frame(0) })).toBe(true); // a fresh start
    expect(catchUpNow(calm, { ...calm, frame: null })).toBe(true); // a new scenario
    expect(catchUpNow(calm, { ...calm, episodeEnd: {} as LiveState["episodeEnd"] })).toBe(true);
    expect(catchUpNow(calm, { ...calm, status: "disconnected" as LiveState["status"] })).toBe(true);
  });
});
