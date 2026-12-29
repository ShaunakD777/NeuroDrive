import { Button, Segmented } from "../../components/ui/controls";
import { type CameraMode, is3D } from "./cameraMode";

// Follow the car, the whole track, the free-view note and zoom, floating at the top right of the
// stage (task E3, recommendation E12). The mode lives in EnvironmentView, which owns the camera.
// Step R2: before them, two switches for the selected car's rays and its trail on the track
// (the prototype's `toggle-rays` and `toggle-trail`); the layout store remembers
// both (limitation LV.2).
// Tasks 13.2 and 13.4: Chase and Driver, the 3D cameras. They draw no trail yet and have no zoom, so
// those buttons are off there.

export function CameraBar({
  mode,
  onModeChange,
  onZoomIn,
  onZoomOut,
  showRays,
  showTrail,
  onToggleRays,
  onToggleTrail,
  trailHint,
}: {
  mode: CameraMode;
  onModeChange: (mode: "follow" | "fit" | "chase" | "driver") => void;
  onZoomIn: () => void;
  onZoomOut: () => void;
  showRays: boolean;
  showTrail: boolean;
  onToggleRays: () => void;
  onToggleTrail: () => void;
  /** What the trail is, for its switch's tooltip. */
  trailHint: string;
}) {
  const in3D = is3D(mode);
  return (
    <div className="hudbar" role="toolbar" aria-label="Camera">
      <Button
        variant="hud"
        icon="rays"
        pressed={showRays}
        title={`${showRays ? "Hide" : "Show"} the selected car's sensor rays`}
        onClick={onToggleRays}
        testId="toggle-rays"
      />
      <Button
        variant="hud"
        icon="trail"
        pressed={showTrail}
        disabled={in3D}
        title={in3D ? "The 3D cameras do not draw the trail yet" : `${showTrail ? "Hide" : "Show"} the trail. ${trailHint}`}
        onClick={onToggleTrail}
        testId="toggle-trail"
      />
      <span className="hudbar-sep" aria-hidden="true" />
      <Segmented
        variant="hud"
        label="Camera"
        value={mode === "free" ? ("free" as const) : mode}
        onChange={(id) => id !== "free" && onModeChange(id)}
        options={[
          { id: "follow", label: "Follow car", icon: "follow", hint: "Follow the selected car (or double-click the track)", testId: "camera-follow" },
          { id: "fit", label: "Whole track", icon: "fit", hint: "Show the whole track", testId: "camera-fit" },
          { id: "chase", label: "Chase", icon: "chase", hint: "3D: from behind the selected car", testId: "camera-chase" },
          { id: "driver", label: "Driver", icon: "driver", hint: "3D: from the driver's eyes in the selected car", testId: "camera-driver" },
        ]}
      />
      {mode === "free" && (
        <span className="hudbar-note" data-testid="camera-free" title="You moved the view: it stays put until you choose a camera or double-click">
          Free view
        </span>
      )}
      <Button variant="hud" icon="minus" disabled={in3D} title="Zoom out (or scroll over the track)" onClick={onZoomOut} testId="zoom-out" />
      <Button variant="hud" icon="plus" disabled={in3D} title="Zoom in (or scroll over the track)" onClick={onZoomIn} testId="zoom-in" />
    </div>
  );
}
