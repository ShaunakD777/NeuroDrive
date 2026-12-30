import { useEffect, useState } from "react";

import type { Conditions } from "../api/generated";
import { NORMAL, factorWords, isNormal, type Factor } from "../state/conditions";
import { Button } from "./ui/controls";

// The changed-conditions controls (limitation L12.8, ADR-144): the car's grip, drag, brakes, top
// speed and engine factors (the last two since limitation LV.10, ADR-155) and the sensor noise, with its seed and repeat when noise is on. Shared by the Timeline
// (beside the start shift) and the Environment view's scenario bar. Every box applies its value
// when the user finishes (Enter, leaving it, the little arrows) and only inside its range.

/** A number box like the scenario bar's IntField, for decimals: commits a finished number only. */
function NumberBox({
  label,
  value,
  min,
  max,
  step,
  whole = false,
  disabled,
  testId,
  title,
  onCommit,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  whole?: boolean;
  disabled: boolean;
  testId: string;
  title: string;
  onCommit: (value: number) => void;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const commit = () => {
    const n = Number(text);
    if (text.trim() !== "" && Number.isFinite(n) && n >= min && n <= max && (!whole || Number.isInteger(n))) {
      if (n !== value) onCommit(n);
    } else {
      setText(String(value)); // not a usable number: show the real one again
    }
  };
  return (
    <label className="control" title={title}>
      <span className="control-label">{label}</span>
      <input
        type="number"
        className="control-number"
        data-testid={testId}
        min={min}
        max={max}
        step={step}
        value={text}
        disabled={disabled}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          // Leaving the box applies the number and hands the arrow keys back to driving. Applying it here too
          // would load the scenario twice (task 13.8).
          if (e.key === "Enter") e.currentTarget.blur();
        }}
      />
    </label>
  );
}

/**
 * The conditions row. `value` null means normal conditions. `noise` false hides the sensor noise
 * (the driver does not read the sensors). `onChange` gets the new conditions, null for normal.
 */
export function ConditionsControls({
  value,
  noise,
  disabled,
  testId,
  onChange,
}: {
  value: Conditions | null;
  noise: boolean;
  disabled: boolean;
  testId: string;
  onChange: (value: Conditions | null) => void;
}) {
  const c = value ?? NORMAL;
  const set = (change: Partial<Conditions>) => {
    const next = { ...c, ...change };
    onChange(isNormal(next) ? null : next);
  };
  const factor = (name: Factor, what: string, note: string) => (
    <NumberBox
      label={`${name[0].toUpperCase()}${factorWords(name).slice(1)} ×`}
      testId={`${testId}-${name.replace("_", "-")}`}
      value={c[name]}
      min={0.1}
      max={3}
      step={0.05}
      disabled={disabled}
      title={`${what} times this factor (1 = the normal car, 0.1 to 3)${note}`}
      onCommit={(n) => set({ [name]: n })}
    />
  );
  return (
    <span className="scenario-group" data-testid={testId}>
      {factor("grip", "The grip limit, the largest sideways acceleration (9 m/s²),", ", as Study S12 changed it")}
      {factor("drag", "The drag, the speed lost per second as a share of speed (0.1),", ", as Study S12 changed it")}
      {factor("brakes", "The full-brake deceleration (16 m/s²)", ", as Study S12 changed it")}
      {factor("top_speed", "The top speed (30 m/s, 108 km/h)", ". A ceiling: bends stay limited by grip, and the rays still see only 50 m")}
      {factor("engine", "The full-throttle acceleration (8 m/s²)", ". It decides how soon the car reaches its top speed")}
      {noise && (
        <NumberBox
          label="Sensor noise σ (m)"
          testId={`${testId}-noise`}
          value={c.noise_m}
          min={0}
          max={20}
          step={0.5}
          disabled={disabled}
          title="Every distance ray reading gets a fresh error of about this many metres at every step (0 = exact sensors); speed and heading error stay exact"
          onCommit={(n) => set({ noise_m: n })}
        />
      )}
      {noise && c.noise_m > 0 && (
        <>
          <NumberBox
            label="Noise seed"
            testId={`${testId}-noise-seed`}
            value={c.noise_seed}
            min={0}
            max={999_999}
            step={1}
            whole
            disabled={disabled}
            title="The seed of the errors (122 is Study S12's); the same seed and repeat give the same errors"
            onCommit={(n) => set({ noise_seed: n })}
          />
          <NumberBox
            label="Repeat"
            testId={`${testId}-noise-repeat`}
            value={c.noise_repeat}
            min={0}
            max={999}
            step={1}
            whole
            disabled={disabled}
            title="Which draw of errors for this seed and size: S12 drove repeats 0 to 4"
            onCommit={(n) => set({ noise_repeat: n })}
          />
        </>
      )}
      {value !== null && (
        <Button testId={`${testId}-normal`} variant="ghost" icon="reset" disabled={disabled} onClick={() => onChange(null)}>
          Normal conditions
        </Button>
      )}
    </span>
  );
}
