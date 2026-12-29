import type { FrameMessage } from "../../api/generated";

// Which part of a drive the Environment page is in (limitation LV.6, ADR-149). What the page shows
// around the track depends on it: the look-back strip only once the cars have stopped, and the
// scenario fields only before the start and at the end (limitation LV.7).

export type DrivePhase =
  /** Loaded or reset: nothing has been driven yet. */
  | "start"
  | "driving"
  | "paused"
  /** Every car has stopped for good; only Reset goes on. */
  | "ended";

/**
 * The phase the server's last messages describe. `ended`: an `episode_end` has arrived since the
 * last start. Examples: step 0, not playing → start; step 57, playing → driving; step 57, not
 * playing → paused; step 1,968 with an ending → ended. No frame yet counts as the start.
 */
export function drivePhase(frame: Pick<FrameMessage, "step" | "playing"> | null, ended: boolean): DrivePhase {
  if (frame === null) return "start";
  if (ended) return "ended";
  if (frame.playing) return "driving";
  return frame.step === 0 ? "start" : "paused";
}

/** Whether there is a drive to look back on and nothing moves: when the look-back strip shows. */
export function canLookBack(phase: DrivePhase): boolean {
  return phase === "paused" || phase === "ended";
}

/**
 * How the scenario fields (track, driver, cars, start) show: all of them, folded behind one line
 * that a click opens, or not at all. A narrow view (under 600 px, ADR-066) folds them at the start
 * and at the end too. Changing a field loads a new drive, so while driving there is nothing to set.
 */
export type FieldsMode = "shown" | "folded" | "hidden";

export function scenarioFields(phase: DrivePhase, narrow: boolean): FieldsMode {
  if (phase === "driving") return "hidden";
  return phase === "paused" || narrow ? "folded" : "shown";
}
