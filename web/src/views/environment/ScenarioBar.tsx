import { useEffect, useState } from "react";

import type { PopulationInfo, TrackInfo } from "../../api/generated";
import { ConditionsControls } from "../../components/ConditionsControls";
import { readsSensors } from "../../state/conditions";
import { movedRoad, type ScenarioRequest, useLive } from "../../state/live";
import { useSelection } from "../../state/selection";
import { defaultGhost } from "./population";
import { trackGroups } from "./trackMenu";

// The scenario, under the stage since limitation LV.7 (in the view header before; task E3, E12): track, driver, number of cars,
// random start and seed, which car is selected, and a raced GA generation's generation, start,
// ghost and road (limitation L7.7: any road the server lists, the trained one marked), and changed
// conditions, the car's grip, drag and brakes and sensor noise (limitation L12.8). Moved from the pre-redesign Controls.tsx with every rule and test id unchanged. Changing a
// setting asks the server to load a new scenario, which starts paused.

const MAX_CARS = 100; // the server's limit for one scenario
const DEFAULT_SEED = 1;

/** A run id without its leading `YYYYMMDD-HHMMSS-` time stamp. */
const shortRun = (id: string) => id.replace(/^\d{8}-\d{6}-/, "");

/**
 * The ghost's generation after moving the race to generation `unit`: one behind if it was one
 * behind (the default), kept if it is still earlier, none if there was none.
 */
export function ghostAfterMove(info: PopulationInfo, unit: number): number | null {
  const ghost = info.ghost_unit;
  if (ghost === null) return null;
  if (ghost === info.unit - 1 || ghost >= unit) return defaultGhost(unit);
  return ghost;
}

/**
 * A whole-number box that applies its value when the user finishes (Enter, leaving the box, or
 * the little arrows) and only if it is a whole number inside the allowed range. Typing a half
 * finished number never reaches the server. It shows `value` again whenever that changes.
 */
export function IntField({
  label,
  value,
  min,
  max,
  disabled,
  testId,
  title,
  onCommit,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  disabled: boolean;
  testId: string;
  title?: string;
  onCommit: (value: number) => void;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);

  const commit = () => {
    const n = Number(text);
    if (text.trim() !== "" && Number.isInteger(n) && n >= min && n <= max) {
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
        step={1}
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

/** The scenario settings and the car picker, as one wrapping row. */
export function ScenarioBar() {
  const loadScenario = useLive((s) => s.loadScenario);
  const tracks = useLive((s) => s.tracks);
  const scenario = useLive((s) => s.scenario);
  const hasFrame = useLive((s) => s.frame !== null); // not the frame: the bar changes only with these two
  const selected = useLive((s) => s.frame?.selected?.index ?? 0);
  const connected = useLive((s) => s.status === "connected");
  const isRecording = useLive((s) => s.recording !== null);

  const ready = connected && scenario !== null && hasFrame;
  const nCars = scenario?.n_cars ?? 1;
  const seed = scenario?.seed ?? null;
  // A replayed checkpoint (task 5.9) always drives the exam's 10 starts: cars and start are fixed.
  const replay = scenario?.checkpoint ?? null;
  // A raced GA generation (task 7.6): one car per network, on the run's own road or, since
  // limitation L7.7, on any road the server lists (`away`: that road, null on its own road).
  const race = scenario?.population ?? null;
  const away = race !== null && scenario !== null ? movedRoad(scenario.track, race) : null;
  const fixedCars = replay !== null || race !== null;
  const startShift = scenario?.start_shift ?? null;
  // Changed conditions (limitation L12.8, ADR-144): shown while set, or once the box is ticked.
  const conditions = scenario?.conditions ?? null;
  const [conditionsOpen, setConditionsOpen] = useState(false);
  const showConditions = race === null && (conditions !== null || conditionsOpen);
  const groups = trackGroups(tracks);
  const trackOption = (t: TrackInfo) => (
    <option key={t.name} value={t.name}>
      {t.title}
      {race !== null && t.name === race.trained_road ? " (trained here)" : ""}
    </option>
  );

  return (
    <div className="scenario-bar" role="toolbar" aria-label="Scenario" data-testid="scenario-bar">
      <label className="control">
        <span className="control-label">Track</span>
        <select
          data-testid="select-track"
          value={scenario?.track ?? ""}
          disabled={!connected || tracks.length === 0 || isRecording || (race !== null && !ready)}
          title={
            race !== null
              ? `The road this generation races on; it was trained on ${race.trained_road}, and keeps its training colours everywhere`
              : undefined
          }
          onChange={(e) => {
            const road = e.target.value;
            if (race !== null) {
              // Move the race (same generation, start and ghost); its own road sends no road.
              const track = road === race.trained_road ? null : road;
              loadScenario({ population: { run: race.run, unit: race.unit, start: race.start, ghost_unit: race.ghost_unit, track } });
            } else {
              loadScenario({ track: road });
            }
            e.target.blur(); // so the arrow keys drive the car instead of changing this menu
          }}
        >
          {scenario === null && <option value="">…</option>}
          {/* A raced generation's training road, which the server's list does not offer (L5.1d). */}
          {scenario !== null && !tracks.some((t) => t.name === scenario.track) && (
            <option value={scenario.track}>
              {scenario.track}
              {race !== null && scenario.track === race.trained_road ? " (trained here)" : ""}
            </option>
          )}
          {/* Raced elsewhere, a run's own road the list does not offer stays one choice away. */}
          {race !== null && away !== null && !tracks.some((t) => t.name === race.trained_road) && (
            <option value={race.trained_road}>{race.trained_road} (trained here)</option>
          )}
          {/* Headings only when there is more than one group (LV.9): the real circuits have their own. */}
          {groups.length > 1
            ? groups.map((g) => (
                <optgroup key={g.id} label={g.label}>
                  {g.tracks.map(trackOption)}
                </optgroup>
              ))
            : tracks.map(trackOption)}
        </select>
      </label>

      <label className="control">
        <span className="control-label">Driver</span>
        <select
          data-testid="select-policy"
          value={scenario?.policy ?? "keyboard"}
          disabled={!ready || isRecording}
          title="Who drives: you, a fixed rule, one neuron you wire, random networks, a scripted expert"
          onChange={(e) => {
            loadScenario({ policy: e.target.value as ScenarioRequest["policy"] });
            e.target.blur();
          }}
        >
          <option value="keyboard">Keyboard (you drive)</option>
          <option value="constant">Constant (steer 0, throttle 0.3)</option>
          <option value="neuron">Neuron (you set its weights)</option>
          <option value="random_networks">Random networks (one per car)</option>
          <option value="expert">Expert (scripted, reads the track)</option>
          <option value="racing_expert">Racing expert (racing line, the expert's grip)</option>
          <option value="racing_expert_full">Racing expert, full power (racing line, at the limit)</option>
          {race !== null && (
            <option value="population">
              GA generation: {shortRun(race.run)} · generation {race.unit}
            </option>
          )}
          {replay !== null && (
            <option value="checkpoint">
              Checkpoint: {shortRun(replay.run)} · unit {replay.unit} ({startShift === null ? "exam starts" : "shifted starts"})
            </option>
          )}
        </select>
      </label>

      {(scenario?.policy ?? "keyboard") === "keyboard" && (
        <label
          className="control control-check"
          title="Smooth steering: a held key turns the wheel by 0.1 a step (3 a second) instead of to full lock at once, and the wheel returns to centre when you let go"
        >
          <input
            type="checkbox"
            data-testid="check-smooth-steering"
            checked={scenario?.steering === "smooth"}
            disabled={!ready || isRecording}
            onChange={(e) => {
              loadScenario({ steering: e.target.checked ? "smooth" : "plain" });
              e.target.blur(); // so the arrow keys drive the car instead of toggling this box
            }}
          />
          <span className="control-label">Smooth steering</span>
        </label>
      )}

      <IntField
        label="Cars"
        testId="input-cars"
        value={nCars}
        min={1}
        max={MAX_CARS}
        disabled={!ready || fixedCars || isRecording}
        title={fixedCars ? "Fixed: one car per network, or the exam's 10 starts" : "How many cars drive at once (1 to 100)"}
        onCommit={(n) => loadScenario({ n_cars: n })}
      />

      <label className="control control-check" title="Start each car at a seeded random place instead of the start line">
        <input
          type="checkbox"
          data-testid="check-random-start"
          checked={seed !== null}
          disabled={!ready || fixedCars || isRecording}
          onChange={(e) => {
            loadScenario({ seed: e.target.checked ? DEFAULT_SEED : null });
            e.target.blur();
          }}
        />
        <span className="control-label">Random start</span>
      </label>
      {seed !== null && (
        <IntField
          label="Seed"
          testId="input-seed"
          value={seed}
          min={0}
          max={999_999}
          disabled={!ready || isRecording}
          onCommit={(n) => loadScenario({ seed: n })}
        />
      )}

      {nCars > 1 && (
        <label className="control" title="The car the rays, the trail, the telemetry and the Network view follow">
          <span className="control-label">Selected car</span>
          <select
            data-testid="select-car"
            value={selected}
            disabled={!ready}
            onChange={(e) => {
              useSelection.getState().selectCar(Number(e.target.value));
              e.target.blur();
            }}
          >
            {Array.from({ length: nCars }, (_, i) => (
              <option key={i} value={i}>
                {race !== null && i === race.ghost_car
                  ? `Ghost (generation ${race.ghost_unit}'s best)`
                  : race !== null
                    ? `Car ${i + 1} (rank ${race.ranks[i] + 1})`
                    : `Car ${i + 1}`}
              </option>
            ))}
          </select>
        </label>
      )}

      {race === null && (
        <label
          className="control control-check"
          title="Drive with a changed car (grip, drag, brakes, top speed, engine) or noisy distance sensors"
        >
          <input
            type="checkbox"
            data-testid="check-conditions"
            checked={showConditions}
            disabled={!ready || isRecording}
            onChange={(e) => {
              setConditionsOpen(e.target.checked);
              if (!e.target.checked && conditions !== null) loadScenario({ conditions: null });
              e.target.blur();
            }}
          />
          <span className="control-label">Change car or sensors</span>
        </label>
      )}
      {showConditions && (
        <ConditionsControls
          value={conditions}
          noise={readsSensors(scenario?.policy ?? "keyboard")}
          disabled={!ready || isRecording}
          testId="conditions"
          onChange={(c) => loadScenario({ conditions: c })}
        />
      )}

      {race !== null && (
        <span className="scenario-group" data-testid="race-controls">
          <IntField
            label="Generation"
            testId="race-generation"
            value={race.unit}
            min={1}
            max={race.last_unit}
            disabled={!ready}
            onCommit={(n) =>
              loadScenario({ population: { run: race.run, unit: n, start: race.start, ghost_unit: ghostAfterMove(race, n), track: away } })
            }
          />
          <span className="camera-note">of {race.last_unit}</span>
          <IntField
            label="Start"
            testId="race-start"
            value={race.start + 1}
            min={1}
            max={race.n_starts}
            disabled={!ready}
            onCommit={(n) =>
              loadScenario({ population: { run: race.run, unit: race.unit, start: n - 1, ghost_unit: race.ghost_unit, track: away } })
            }
          />
          <span className="camera-note" data-testid="race-start-place">
            {/* A run on several roads races start k on road k mod K (limitation L5.1d); a race
                moved to another road (L7.7) starts at the same share of that road. */}
            {away !== null
              ? `on ${away} (trained on ${race.trained_road}), `
              : race.start_roads !== null && `on ${race.start_roads[race.start]}, `}
            {race.start_s0_m.toFixed(0)} m along, {race.start_lateral_m.toFixed(1)} m left
          </span>
          <IntField
            label="Ghost: generation (0 = none)"
            testId="race-ghost"
            value={race.ghost_unit ?? 0}
            min={0}
            max={race.unit - 1}
            disabled={!ready || race.unit === 1}
            title="An earlier generation's champion, see-through, racing alongside"
            onCommit={(n) =>
              loadScenario({ population: { run: race.run, unit: race.unit, start: race.start, ghost_unit: n === 0 ? null : n, track: away } })
            }
          />
        </span>
      )}
    </div>
  );
}
