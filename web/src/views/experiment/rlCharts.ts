// Pure helpers for the reinforcement-learning charts (task 10.8): they pick numbers out of a run's
// metrics lines and config; the numbers themselves come from the learner (ADR-012).

import { configValue } from "./runSummary";

export interface StdSeries {
  unit: number[];
  /** σ of the steering and of the throttle that drove each update. */
  steer: number[];
  throttle: number[];
}

/** The policy's spread per update, from each metrics line's `std` = [σ steer, σ throttle]. Lines
 * without one are left out. */
export function stdSeries(records: readonly Record<string, unknown>[]): StdSeries {
  const out: StdSeries = { unit: [], steer: [], throttle: [] };
  for (const { unit, std } of records) {
    if (typeof unit !== "number" || !Array.isArray(std)) continue;
    const [steer, throttle] = std as unknown[];
    if (typeof steer !== "number" || typeof throttle !== "number") continue;
    out.unit.push(unit);
    out.steer.push(steer);
    out.throttle.push(throttle);
  }
  return out;
}

/** The range σ is kept in, [floor, ceiling], or null when the config does not say. The check
 * scripts of tasks 10.5-10.7 wrote it under the method's own name. */
export function stdBounds(method: string, config: Record<string, unknown>): { min: number; max: number } | null {
  for (const section of ["policy", method]) {
    const min = configValue(config, `${section}.min_std`);
    const max = configValue(config, `${section}.max_std`);
    if (typeof min === "number" && typeof max === "number") return { min, max };
  }
  return null;
}
