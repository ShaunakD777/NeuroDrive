// What the Environment view shows, before anyone decides how it is drawn (task 13.1, ADR-156). The
// facts come from the stores and stay in the server's units (metres, radians): no pixels, no zoom,
// no canvas. Every renderer reads the same `SceneData`, so two pictures of one drive cannot
// disagree about which rays, which trail or which moment they show.

import type { FrameMessage, GhostPaths, ScenarioMessage, TrackGeometry } from "../../api/generated";
import type { LiveState } from "../../state/live";
import { activeMoment, type PlaybackState } from "../../state/playback";
import { type OutputName, raysFor, type SelectionState } from "../../state/selection";
import { activeGhost, raySensitivity } from "../network/inspect";
import { TRACK_TRAIL_SECONDS, trackWindow, trailValues } from "./trailLayout";

export interface SceneData {
  geometry: TrackGeometry | null;
  scenario: ScenarioMessage | null;
  frame: FrameMessage | null;
  /** Index of the selected car. */
  selected: number;
  /** The small drawer version: no distance labels or boards. */
  compact: boolean;
  /** Indices of rays to emphasise (the ones the selected neuron reads); empty for none. */
  highlight: number[];
  /**
   * The selected output's sensitivity to each of the five rays (task 2.10), or null. When set,
   * each ray is coloured by its sign (`--track-pos` = the output rises as the ray gets longer,
   * `--track-neg` = it falls) and drawn thicker the stronger it is, instead of the distance colours.
   */
  raySensitivity: number[] | null;
  /** Whether the selected car's rays and their labels are drawn (the camera bar's switch, step R2). */
  showRays: boolean;
  /**
   * The what-if ghost (ADR-026), or null: the selected car's next second if it held its real
   * action (dashed path) or the what-if action (solid path, ending in a see-through ghost car).
   */
  ghost: GhostPaths | null;
  /**
   * The selected car's decision trail (task 2.11), or null: where it was at each remembered step
   * (`steps[i]` at `points[i]`), and, when an output is selected, that output's value there
   * (`values`), which colours the trail; null values draw it plain.
   */
  trail: { steps: number[]; points: number[][]; values: number[] | null } | null;
  /**
   * The earlier moment being looked at (task 2.11), or null: the car's pose and rays then. Its rays
   * replace the live ones and an outlined car marks where it was.
   */
  moment: { step: number; x: number; y: number; psi: number; rays: number[] } | null;
}

/** The view's own switches: the drawer's small version, and the camera bar's rays and trail. */
export interface SceneOptions {
  compact: boolean;
  showRays: boolean;
  showTrail: boolean;
}

/** Index of a named output in the action (steer 0, throttle 1), or null. */
export function outputIndex(output: OutputName | null): number | null {
  return output === null ? null : output === "steer" ? 0 : 1;
}

/** Collect what to show from the live connection, the selection and the playback clock. */
export function sceneData(
  live: Pick<LiveState, "geometry" | "scenario" | "frame" | "trail" | "moment" | "whatIfResult">,
  selection: Pick<SelectionState, "neuron" | "connection" | "output" | "trailColour" | "whatIf">,
  playback: PlaybackState,
  { compact, showRays, showTrail }: SceneOptions,
): SceneData {
  const { frame, scenario, geometry } = live;
  const selected = frame?.selected?.index ?? 0;
  const output = outputIndex(selection.output);
  const moment = activeMoment(live, playback.viewStep, playback.shownStep);
  // While an earlier step is looked at, its explanation replaces the present one.
  const explained = moment ?? frame?.selected;

  // On the track only 60 s of the trail (the strip has the whole drive): the last ones, or those
  // around the step being looked at. The colours keep the whole drive's scale, so they don't change with it.
  const trail = (compact || showTrail) && live.trail !== null && live.trail.car === selected ? live.trail : null;
  const span = Math.round(TRACK_TRAIL_SECONDS / (scenario?.dt ?? 1 / 30));
  const [from, to] = trackWindow(trail?.steps ?? [], playback.viewStep, span);

  return {
    geometry,
    scenario,
    frame,
    selected,
    compact,
    highlight: raysFor(selection, frame?.selected), // the rays behind the Network view's selection (§8.2)
    raySensitivity: raySensitivity(explained?.explain ?? explained?.dag_explain, output),
    showRays: compact || showRays,
    ghost: activeGhost(live, selection.whatIf),
    trail:
      trail === null
        ? null
        : {
            steps: trail.steps.slice(from, to),
            points: trail.x.slice(from, to).map((x, k) => [x, trail.y[from + k]]),
            values: trailValues(trail, output, selection.trailColour)?.slice(from, to) ?? null,
          },
    moment:
      moment === null ? null : { step: moment.step, x: moment.x, y: moment.y, psi: moment.psi, rays: moment.rays },
  };
}

/**
 * The trail up to step `step`, the one being drawn. While driving, the 3D cameras draw the car on its way to
 * the newest frame (`three/motion.ts`), and the trail must not run ahead of it. Example: on the way from
 * step 100 to 104, halfway: 102, so the points of steps 103 and 104 wait.
 */
export function trailUntil(trail: SceneData["trail"], step: number): SceneData["trail"] {
  if (trail === null) return null;
  let to = trail.steps.length;
  while (to > 0 && trail.steps[to - 1] > step) to--;
  if (to === trail.steps.length) return trail;
  return { steps: trail.steps.slice(0, to), points: trail.points.slice(0, to), values: trail.values?.slice(0, to) ?? null };
}

/** Where the selected car's five rays start (metres, heading ψ in radians) and how long each is (metres). */
export interface RaySource {
  x: number;
  y: number;
  psi: number;
  distances: number[];
}

/**
 * The rays to draw: the selected car's present ones, or while an earlier step is looked at the rays
 * the car had then, from where it was then. Null when there is no such car.
 */
export function raySource({ frame, moment }: Pick<SceneData, "frame" | "moment">): RaySource | null {
  if (frame === null || frame.selected === null) return null;
  if (moment !== null) return { x: moment.x, y: moment.y, psi: moment.psi, distances: moment.rays };
  const { index, rays } = frame.selected;
  const { x, y, psi } = frame.cars;
  if (x.length <= index) return null;
  return { x: x[index], y: y[index], psi: psi[index], distances: rays };
}

/** Where the camera's subject is: position (m), heading ψ (rad) and speed v (m/s). */
export interface Subject {
  x: number;
  y: number;
  psi: number;
  v: number;
}

/**
 * Whom a following camera looks at: the selected car, or the place it was at while an earlier step
 * is looked at (a still picture, so with speed 0). Null when there is no such car.
 */
export function cameraSubject({ frame, selected, moment }: Pick<SceneData, "frame" | "selected" | "moment">): Subject | null {
  if (moment !== null) return { x: moment.x, y: moment.y, psi: moment.psi, v: 0 };
  if (frame === null || frame.cars.x.length <= selected) return null;
  const { x, y, psi, v } = frame.cars;
  return { x: x[selected], y: y[selected], psi: psi[selected], v: v[selected] ?? 0 };
}
