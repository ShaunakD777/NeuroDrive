import { describe, expect, it } from "vitest";

import type { FrameMessage } from "../../../api/generated";
import { blendAngle, blendNumbers, blendPoses, createMotion, shortTurn, swing } from "./motion";

const DT = 1 / 30;
const STEP = 1000 / 30; // milliseconds of one step at speed 1

/** A frame with one car per [x, y, ψ]. */
function frame(step: number, cars: [number, number, number][], { playing = true, speed = 1 } = {}): FrameMessage {
  const column = (k: number) => cars.map((car) => car[k]);
  return { step, playing, speed, cars: { x: column(0), y: column(1), psi: column(2) } } as unknown as FrameMessage;
}

describe("blending", () => {
  it("goes halfway from 10 m to 11 m at 10.5 m, and ends exactly on the new pose", () => {
    const from = { x: [10], y: [5], psi: [0] };
    const to = { x: [11], y: [5], psi: [0.2] };
    expect(blendPoses(from, to, 0.5)).toEqual({ x: [10.5], y: [5], psi: [0.1] });
    expect(blendPoses(from, to, 1)).toBe(to);
  });

  it("turns the short way round: halfway from 3.1 to −3.1 is π, not 0", () => {
    expect(shortTurn(3.1, -3.1)).toBeCloseTo(0.0832, 4);
    expect(blendAngle(3.1, -3.1, 0.5)).toBeCloseTo(Math.PI, 10);
    expect(blendAngle(-3.1, 3.1, 0.5)).toBeCloseTo(-Math.PI, 10);
    expect(blendAngle(3.1, -3.1, 1)).toBe(-3.1);
  });

  it("does not spin a car whose heading has wound up over several laps", () => {
    expect(shortTurn(0.1, 0.2 + 6 * Math.PI)).toBeCloseTo(0.1, 10);
  });
});

describe("the camera's swing", () => {
  it("halves a gap of 0.4 rad every 0.15 s", () => {
    expect(swing(0.4, 0, 0.15)).toBeCloseTo(0.2, 10);
    expect(swing(0.4, 0, 0.3)).toBeCloseTo(0.1, 10);
  });

  it("does not depend on how many pictures were drawn", () => {
    let heading = 0.4;
    for (let k = 0; k < 9; k++) heading = swing(heading, 0, 0.15 / 9);
    expect(heading).toBeCloseTo(0.2, 10);
  });

  it("takes the short way round and ends exactly behind the car", () => {
    expect(shortTurn(swing(3.1, -3.1, 0.15), Math.PI)).toBeCloseTo(0, 10);
    expect(swing(0.0004, 0, 0)).toBe(0);
  });

  it("trails a steady 1 rad/s bend by about 0.22 rad", () => {
    let heading = 0;
    const dt = 1 / 240;
    for (let k = 1; k <= 480; k++) heading = swing(heading, k * dt, dt);
    expect(2 - heading).toBeCloseTo(0.15 / Math.LN2, 2);
  });
});

describe("a drive", () => {
  it("says which step is drawn: halfway from 100 to 104 it is 102, and paused exactly the frame's", () => {
    const motion = createMotion();
    motion.receive(frame(100, [[0, 0, 0]], { speed: 4 }), DT, 0);
    expect(motion.at(0, 0, true)?.step).toBe(100);
    motion.receive(frame(104, [[4, 0, 0]], { speed: 4 }), DT, 100);
    expect(motion.at(100 + STEP / 2, 0, true)?.step).toBeCloseTo(102, 9);
    // an early next frame goes on from the step drawn at that moment, as the cars do
    motion.receive(frame(108, [[8, 0, 0]], { speed: 4 }), DT, 100 + STEP / 2);
    const early = motion.at(100 + STEP, 0, true)!;
    expect(early.step).toBeCloseTo(105, 9);
    expect(early.poses.x[0]).toBeCloseTo(5, 9);
    motion.receive(frame(109, [[9, 0, 0]], { playing: false }), DT, 200);
    expect(motion.at(200, 0, true)?.step).toBe(109);
  });

  const xAt = (motion: ReturnType<typeof createMotion>, time: number) => motion.at(time, 0, false)!.poses.x[0];

  it("shows the first frame as it is, then moves evenly to each next one", () => {
    const motion = createMotion();
    expect(motion.at(0, 0, false)).toBeNull();
    motion.receive(frame(1, [[10, 0, 0]]), DT, 0);
    expect(motion.at(0, 0, false)).toEqual({ poses: { x: [10], y: [0], psi: [0] }, rays: null, step: 1, heading: 0, moving: false });
    motion.receive(frame(2, [[11, 0, 0]]), DT, STEP);
    expect(xAt(motion, STEP)).toBe(10);
    expect(xAt(motion, 1.5 * STEP)).toBeCloseTo(10.5, 10);
    expect(motion.at(1.5 * STEP, 0, false)!.moving).toBe(true);
    expect(xAt(motion, 2 * STEP + 0.001)).toBe(11);
    expect(xAt(motion, 5 * STEP)).toBe(11); // a late frame: the car waits, it is never guessed further
    expect(motion.at(5 * STEP, 0, false)!.moving).toBe(false);
  });

  it("goes on from where the car is drawn when a frame comes early", () => {
    const motion = createMotion();
    motion.receive(frame(1, [[10, 0, 0]]), DT, 0);
    motion.receive(frame(2, [[11, 0, 0]]), DT, STEP);
    motion.receive(frame(3, [[12, 0, 0]]), DT, 1.6 * STEP);
    expect(xAt(motion, 1.6 * STEP)).toBeCloseTo(10.6, 10);
    expect(xAt(motion, 2.6 * STEP + 0.001)).toBe(12);
  });

  it("takes as long as the steps took to drive: slow motion, fast forward and merged steps", () => {
    for (const [steps, speed, milliseconds] of [
      [1, 0.25, 4 * STEP],
      [8, 8, STEP],
      [2, 1, 2 * STEP],
    ]) {
      const motion = createMotion();
      motion.receive(frame(1, [[0, 0, 0]], { speed }), DT, 0);
      motion.receive(frame(1 + steps, [[1, 0, 0]], { speed }), DT, 100);
      expect(xAt(motion, 100 + milliseconds / 2)).toBeCloseTo(0.5, 10);
    }
  });

  it("shows a paused frame exactly and at once", () => {
    const motion = createMotion();
    motion.receive(frame(1, [[10, 0, 0]]), DT, 0);
    motion.receive(frame(2, [[11, 0, 0]]), DT, STEP);
    const paused = frame(2, [[11, 0, 0]], { playing: false });
    motion.receive(paused, DT, 1.2 * STEP);
    expect(motion.at(1.2 * STEP, 0, false)!.poses).toBe(paused.cars);
    const stepped = frame(3, [[12, 0, 0]], { playing: false }); // the Step button
    motion.receive(stepped, DT, 2 * STEP);
    expect(motion.at(2 * STEP, 0, false)!.poses).toBe(stepped.cars);
  });

  it("does not restart a blend when it is told of the same frame twice", () => {
    const motion = createMotion();
    motion.receive(frame(1, [[10, 0, 0]]), DT, 0);
    const second = frame(2, [[11, 0, 0]]);
    motion.receive(second, DT, STEP);
    motion.receive(second, DT, 1.5 * STEP);
    expect(xAt(motion, 1.75 * STEP)).toBeCloseTo(10.75, 10);
  });

  it("jumps on a reset and when the number of cars changes", () => {
    const motion = createMotion();
    motion.receive(frame(50, [[90, 0, 1]]), DT, 0);
    motion.at(0, 0, false);
    motion.receive(frame(0, [[10, 0, 0]]), DT, STEP);
    expect(motion.at(STEP, 0, false)).toMatchObject({ poses: { x: [10] }, heading: 0, moving: false });
    motion.receive(frame(1, [[11, 0, 0], [20, 0, 0]]), DT, 2 * STEP);
    expect(motion.at(2 * STEP, 0, false)!.poses.x).toEqual([11, 20]);
  });

  it("swings the camera, finishes the swing while paused, and jumps to another car", () => {
    const motion = createMotion();
    motion.receive(frame(1, [[0, 0, 0], [0, 9, 2]]), DT, 0);
    motion.at(0, 0, false);
    motion.receive(frame(2, [[1, 0, 0.4], [1, 9, 2]], { playing: false }), DT, 0);
    expect(motion.at(150, 0, false)!.heading).toBeCloseTo(0.2, 10);
    expect(motion.at(300, 0, false)!.heading).toBeCloseTo(0.3, 10);
    expect(motion.at(5000, 0, false)).toMatchObject({ heading: 0.4, moving: false });
    expect(motion.at(5001, 1, false)!.heading).toBe(2);
  });

  it("swings in driven seconds, and not at all with reduced motion", () => {
    const motion = createMotion();
    motion.receive(frame(1, [[0, 0, 0]], { speed: 2 }), DT, 0);
    motion.at(0, 0, false);
    motion.receive(frame(100, [[0, 0, 0.4]], { speed: 2 }), 0, 0);
    expect(motion.at(75, 0, false)!.heading).toBeCloseTo(0.2, 10);
    expect(motion.at(76, 0, true)!.heading).toBe(0.4);
  });

  it("has nothing to show for a car that is not there", () => {
    const motion = createMotion();
    motion.receive(frame(1, [[0, 0, 0]]), DT, 0);
    expect(motion.at(0, 3, false)).toBeNull();
  });
});

describe("the drawn length of the rays (task 13.4)", () => {
  /** `frame` with car `index` selected and its rays. */
  const seen = (step: number, rays: number[], index = 0, options = {}) =>
    ({ ...frame(step, [[step, 0, 0], [step, 9, 0]], options), selected: { index, rays } }) as unknown as FrameMessage;
  const raysAt = (motion: ReturnType<typeof createMotion>, time: number, car = 0) => motion.at(time, car, true)?.rays;

  it("is 19.5 m halfway from 20 m to 19 m, and exactly the server's at the end", () => {
    expect(blendNumbers([20], [19], 0.5)).toEqual([19.5]);
    const motion = createMotion();
    motion.receive(seen(1, [20, 50]), DT, 0);
    expect(raysAt(motion, 0)).toEqual([20, 50]);
    motion.receive(seen(2, [19, 50]), DT, STEP);
    expect(raysAt(motion, STEP)).toEqual([20, 50]);
    expect(raysAt(motion, 1.5 * STEP)![0]).toBeCloseTo(19.5, 10);
    expect(raysAt(motion, 2 * STEP)).toEqual([19, 50]);
  });

  it("starts the next blend from the length drawn when a frame comes early", () => {
    const motion = createMotion();
    motion.receive(seen(1, [20]), DT, 0);
    motion.receive(seen(2, [18]), DT, STEP);
    motion.receive(seen(3, [16]), DT, 1.5 * STEP); // drawn at 19 m then
    expect(raysAt(motion, 1.5 * STEP)![0]).toBeCloseTo(19, 10);
    expect(raysAt(motion, 2 * STEP)![0]).toBeCloseTo(17.5, 10);
  });

  it("is the server's at once when paused or when another car is chosen", () => {
    const motion = createMotion();
    motion.receive(seen(1, [20]), DT, 0);
    motion.receive(seen(2, [18], 1), DT, STEP);
    expect(raysAt(motion, STEP, 1)).toEqual([18]); // not on the way from the other car's 20 m
    motion.receive(seen(3, [10], 1, { playing: false }), DT, 2 * STEP);
    expect(raysAt(motion, 2 * STEP, 1)).toEqual([10]);
  });

  it("is null for a car whose rays the server did not send", () => {
    const motion = createMotion();
    motion.receive(seen(1, [20], 1), DT, 0);
    expect(raysAt(motion, 0, 0)).toBeNull();
  });
});
