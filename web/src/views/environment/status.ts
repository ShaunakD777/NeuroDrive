// Words for the status codes the server sends in every frame (docs/ARCHITECTURE.md §7).

/** The server's status code for one car: 0 running, 1 crashed, 2 finished, 3 stalled, 4 timeout. */
export type StatusCode = number;

export interface StatusText {
  /** A short word for the HUD chip. */
  label: string;
  /** A sentence saying why the episode ended, or null while the car is still running. */
  reason: string | null;
  /** Which colour the chip uses. */
  kind: "running" | "bad" | "good" | "warn";
}

export function describeStatus(code: StatusCode): StatusText {
  switch (code) {
    case 0:
      return { label: "Running", reason: null, kind: "running" };
    case 1:
      return {
        label: "Crashed",
        reason: "Crashed: the car left the road.",
        kind: "bad",
      };
    case 2:
      return {
        label: "Finished",
        reason: "Finished: the car completed the target laps.",
        kind: "good",
      };
    case 3:
      return {
        label: "Stalled",
        reason: "Stalled: the car stopped making progress.",
        kind: "warn",
      };
    case 4:
      return { label: "Time limit", reason: "Time limit reached.", kind: "warn" };
    default:
      return { label: `Status ${code}`, reason: `Episode ended (status ${code}).`, kind: "warn" };
  }
}

/** Metres in a mile (the international mile, exactly). */
const METRES_PER_MILE = 1609.344;

/**
 * A speed v in metres per second (Python's unit) in the units the screen shows (step R2): km/h =
 * v × 3,600 ÷ 1,000 = v × 3.6 and mph = v × 3,600 ÷ 1,609.344 ≈ v × 2.2369, each rounded to a whole
 * number. For v = 17.5: 63 km/h and 39 mph.
 */
export function speedUnits(metresPerSecond: number): { kmh: number; mph: number } {
  return {
    kmh: Math.round(metresPerSecond * 3.6),
    mph: Math.round((metresPerSecond * 3600) / METRES_PER_MILE),
  };
}

/** Speed in metres per second written as "63 km/h (39 mph)". */
export function formatSpeed(metresPerSecond: number): string {
  const { kmh, mph } = speedUnits(metresPerSecond);
  return `${kmh} km/h (${mph} mph)`;
}

/** A ray's angle (radians, relative to the heading, left positive) as "+60°", "0°", "−30°". */
export function formatRayAngle(radians: number): string {
  const degrees = Math.round((radians * 180) / Math.PI);
  if (degrees === 0) return "0°";
  return `${degrees > 0 ? "+" : "−"}${Math.abs(degrees)}°`;
}

/**
 * Where a replay's cars start (task 6.5, ADR-048): "the exam's starts", or with a shift
 * "the exam's starts, moved −3 m and turned −30°" (metres and degrees, left positive).
 */
export function describeStarts(shift: { lateral_m: number; heading_rad: number } | null): string {
  if (shift === null) return "the exam's starts";
  const metres = `${shift.lateral_m > 0 ? "+" : shift.lateral_m < 0 ? "−" : ""}${Math.abs(shift.lateral_m)} m`;
  return `the exam's starts, moved ${metres} and turned ${formatRayAngle(shift.heading_rad)}`;
}
