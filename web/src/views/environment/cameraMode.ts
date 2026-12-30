/**
 * What the Environment view's camera does. "free": the user moved or zoomed the view with the mouse; it
 * stays put until Follow car / Whole track or a double-click (task 4.10). "chase" and "driver": the 3D
 * cameras behind the car (task 13.2) and over the driver's helmet (task 13.4).
 */
export type CameraMode = "follow" | "fit" | "free" | "chase" | "driver";

/** Whether this camera's picture is drawn in 3D (`three/chaseRenderer.ts`). */
export function is3D(mode: CameraMode): boolean {
  return mode === "chase" || mode === "driver";
}
