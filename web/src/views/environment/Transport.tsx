import { Button, Segmented } from "../../components/ui/controls";
import { useLive } from "../../state/live";

// Play, step, reset and the speed factor, floating at the top left of the stage (task E3,
// recommendation E12). Moved from the pre-redesign Controls.tsx with the same rules and test ids.
// Step R2 (the user's look): Step and Reset are icons (their names stay in the tooltip and for
// screen readers), and the speed is a row of buttons, as in the prototype, instead of a menu
// (`select-speed` names the group, `speed-<factor>` each button).

const SPEEDS = ["0.5", "1", "2", "4", "8"] as const;
type Speed = (typeof SPEEDS)[number];

export function Transport() {
  const send = useLive((s) => s.send);
  const ended = useLive((s) => s.episodeEnd !== null);
  const ready = useLive((s) => s.status === "connected" && s.scenario !== null && s.frame !== null);
  const playing = useLive((s) => s.frame?.playing ?? false);
  const speed = useLive((s) => s.frame?.speed ?? 1);

  return (
    <div className="hudbar" role="toolbar" aria-label="Simulation">
      <Button
        variant="hud"
        icon={playing ? "pause" : "play"}
        disabled={!ready || ended}
        title={ended ? "The episode has ended: Reset to drive again" : playing ? "Pause, and look back at any step of the drive" : "Run the simulation (the car only moves while it runs)"}
        onClick={() => send({ type: playing ? "pause" : "play" })}
        testId="btn-play"
      >
        {playing ? "Pause" : "Play"}
      </Button>
      <Button
        variant="hud"
        icon="step"
        disabled={!ready || ended || playing}
        title="Step: one step forward"
        onClick={() => send({ type: "step" })}
        testId="btn-step"
      />
      <Button variant="hud" icon="reset" disabled={!ready} title="Reset: back to the start" onClick={() => send({ type: "reset" })} testId="btn-reset" />
      <span className="hudbar-sep" aria-hidden="true" />
      <span className="speed-picker" data-testid="select-speed" data-value={speed}>
        <Segmented<Speed>
          variant="hud"
          label="Simulation speed"
          value={String(speed) as Speed}
          onChange={(s) => send({ type: "set_speed", speed: Number(s) })}
          options={SPEEDS.map((s) => ({
            id: s,
            label: `${s}×`,
            hint: `${s} times real time`,
            disabled: !ready,
            testId: `speed-${s}`,
          }))}
        />
      </span>
    </div>
  );
}
