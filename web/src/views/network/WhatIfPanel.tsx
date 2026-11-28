import { Button } from "../../components/ui/controls";
import { useLive } from "../../state/live";
import { useMoment, usePlayback } from "../../state/playback";
import { useSelection } from "../../state/selection";
import { describeOutput, sliderRange } from "./inspect";
import { INPUT_LABELS, num, OUTPUT_LABELS } from "./networkLayout";

/**
 * The what-if panel (task 2.10): while paused, change the selected car's inputs and ask the
 * server what its network *would* output. Each slider move sends `what_if` with the current
 * observation and the changed inputs; the answer shows the real output now, the what-if output,
 * and what the sensitivity predicted (a straight-line guess). The simulation never changes.
 * When it cannot be used (running, or looking at an earlier step) it says why and offers the
 * fix: pause, or go back to now (redesign step N2).
 */
export function WhatIfPanel() {
  const frame = useLive((s) => s.frame);
  const result = useLive((s) => s.whatIfResult);
  const send = useLive((s) => s.send);
  const overrides = useSelection((s) => s.whatIf);
  const setWhatIf = useSelection((s) => s.setWhatIf);
  const clearWhatIf = useSelection((s) => s.clearWhatIf);
  const backToLive = usePlayback((s) => s.backToLive);
  const moment = useMoment();

  const selected = frame?.selected ?? null;
  if (frame === null || selected === null) return null;
  if (moment !== null || frame.playing) {
    const past = moment !== null;
    return (
      <section className="insp-section whatif" data-testid="whatif-panel">
        <h4 className="insp-h">
          <span>What if</span> change an input
        </h4>
        <div className="insp-locked">
          <span data-testid={past ? "whatif-past-hint" : "whatif-paused-hint"}>
            {past
              ? "What-if asks about the car now, not an earlier step."
              : "What-if asks about one frozen moment: pause the simulation to change this car's inputs."}
          </span>
          {past ? (
            <Button icon="right" onClick={() => backToLive()} testId="whatif-now">
              Back to now
            </Button>
          ) : (
            <Button icon="pause" onClick={() => send({ type: "pause" })} testId="whatif-pause">
              Pause to try it
            </Button>
          )}
        </div>
      </section>
    );
  }

  const real = selected.observation;
  // Only the changed inputs travel; the server keeps the car's exact values for the rest.
  const ask = (next: Record<number, number>) => send({ type: "what_if", overrides: next });
  const changed = Object.keys(overrides).length > 0;
  const showResult = changed && result !== null && result.car === selected.index && result.step === frame.step;

  return (
    <section className="insp-section whatif" data-testid="whatif-panel">
      <h4 className="insp-h">
        <span>What if</span> car {selected.index + 1}, step {frame.step}
        <Button
          variant="ghost"
          icon="reset"
          disabled={!changed}
          title="Back to the real inputs"
          onClick={() => clearWhatIf()}
          testId="whatif-reset"
        >
          Real inputs
        </Button>
      </h4>
      <div className="insp-rows">
        {real.map((value, k) => {
          const { min, max } = sliderRange(k);
          const current = k in overrides ? overrides[k] : value;
          return (
            <label key={k} className="insp-row whatif-row" data-changed={k in overrides}>
              <span>{INPUT_LABELS[k] ?? `Input ${k + 1}`}</span>
              <input
                type="range"
                min={min}
                max={max}
                step={0.01}
                value={current}
                data-testid={`whatif-${k}`}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setWhatIf(k, v);
                  ask({ ...overrides, [k]: v });
                }}
              />
              <span
                className={k in overrides ? "num whatif-changed" : "num"}
                data-testid={`whatif-value-${k}`}
              >
                {num(current)}
              </span>
            </label>
          );
        })}
      </div>

      {showResult ? (
        <table className="whatif-table" data-testid="whatif-result">
          <thead>
            <tr>
              <th />
              <th>now</th>
              <th>what-if</th>
              <th data-tip="now + sensitivity × change: a straight-line guess">predicted</th>
            </tr>
          </thead>
          <tbody>
            {OUTPUT_LABELS.map((label, m) => {
              const now = result.base_outputs[m] ?? 0;
              const tried = result.trace.activations[result.trace.activations.length - 1]?.[m] ?? 0;
              const guess = result.predicted_outputs[m] ?? 0;
              return (
                <tr key={label} data-testid={`whatif-out-${m}`} data-now={now} data-tried={tried} data-predicted={guess}>
                  <th>{label}</th>
                  <td className="num">{num(now, 3)}</td>
                  <td>
                    <strong className="num">{num(tried, 3)}</strong>{" "}
                    <span className="whatif-word">{describeOutput(m, tried)}</span>
                  </td>
                  <td className="num">{num(guess, 3)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      ) : (
        <p className="insp-note">
          {changed
            ? "Asking Python…"
            : 'Move a slider: the server runs this car\'s network on the changed inputs, and a ghost car on the track shows where the new action would take it. "Predicted" is what the sensitivity says; "what-if" is the network\'s real answer.'}
        </p>
      )}
    </section>
  );
}
