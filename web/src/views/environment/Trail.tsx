import { useCalmLive } from "../../state/calm";
import { useMoment, usePlayback } from "../../state/playback";
import { type TrailColour, useSelection } from "../../state/selection";
import { describeOutput } from "../network/inspect";
import { num } from "../network/networkLayout";
import { stripPaths, stripPeak, stripSteps, stripX } from "./stageLayout";
import { activeColour, agoText, gapPaths, polyline, rewardTop } from "./trailLayout";

const W = 1000; // the strip's drawing width (SVG units; stretched to the box)
const H = 112; // four rows: steer, throttle, the step reward, and the return beside the value
const REWARD = { mid: 72, half: 14 };
const RETURN = { top: 84, bottom: 109 };

/** Where a row's label starts: `y` in drawing units, at whatever height the strip has. */
function rowTop(y: number): React.CSSProperties {
  return { top: `calc(var(--strip-h) * ${y / H})` };
}

/** A number with its sign, to 2 decimals (3 below 0.1, where step rewards live): +0.067, −1.80. */
function signed(v: number): string {
  return `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(Math.abs(v) < 0.1 ? 3 : 2)}`;
}

/**
 * The look-back strip (task 2.11, restyled in task E3 as recommendation E15): the selected car's
 * steer and throttle over the steps the server remembers, drawn as filled areas, so a hard brake
 * or a steering reversal can be seen before it is looked at. A native range input lies over the
 * chart (`trail-slider`, paused only): dragging it asks the server for that moment
 * (`inspect_step`); the Network view and the inspector then show the network as it was. Beside it,
 * the readout of the step being looked at and "Back to now" (step R2: the readout moved here from a
 * line under the strip, and the trail's colour key onto the track, so the track keeps the space).
 *
 * Task 10.8 (ADR-086) adds two rows and a choice. The reward row is each step's reward r; the crash
 * penalty, many times larger, is a full-height mark. The return row holds what the critic expected
 * from each step on, V (actor-critic and PPO checkpoints), and, while paused, what the car really
 * collected, G, dashed where it still rests on a guess; the gap between them is the advantage,
 * filled in the colour of its sign. "Trail colour" picks what colours the trail on the track.
 *
 * Task 12.3: while driving the strip redraws 5 times a second (`useCalmLive`), not with every frame:
 * after a minute it is six shapes of 1,800 points. Paused, it is always exact.
 *
 * Limitation L5.6 (ADR-114): the server remembers the whole drive (up to 100 MB of it), and the strip
 * covers all of it. Beyond 60 s each row draws only the largest and smallest steps of every column
 * (`stripSteps`), so its size stays at those 1,800 points. When the beginning no longer fits, the
 * strip says so.
 */
export function TrailPanel() {
  const frame = useCalmLive((s) => s.frame);
  const trail = useCalmLive((s) => s.trail);
  const dt = useCalmLive((s) => s.scenario?.dt ?? 1 / 30);
  const output = useSelection((s) => s.output);
  const colour = useSelection((s) => s.trailColour);
  const select = useSelection((s) => s.select);
  const viewStep = usePlayback((s) => s.viewStep);
  const view = usePlayback((s) => s.view);
  const backToLive = usePlayback((s) => s.backToLive);
  const moment = useMoment();

  const car = frame?.selected?.index ?? null;
  if (frame === null || car === null || trail === null || trail.car !== car || trail.steps.length === 0) {
    return null;
  }
  const first = trail.steps[0];
  const last = Math.min(frame.step, trail.steps[trail.steps.length - 1] + 1); // the end means "now"
  const value = viewStep ?? last;
  const xs = trail.steps.map((s) => stripX(s, first, last, W));
  const steer = trail.action.map((a) => a[0] ?? 0);
  const throttle = trail.action.map((a) => a[1] ?? 0);
  const steerTop = stripPeak(steer);
  const throttleTop = stripPeak(throttle);
  /** One row's two areas, drawn through the steps that matter at the strip's width. */
  const area = (values: number[], mid: number, half: number, full: number) => {
    const at = stripSteps([values]);
    return stripPaths(at.map((i) => values[i]), at.map((i) => xs[i]), mid, half, full);
  };
  const steerArea = area(steer, 14, 12, steerTop);
  const throttleArea = area(throttle, 42, 12, throttleTop);
  const cursor = stripX(value, first, last, W);

  const top = rewardTop(trail.reward);
  const rewardArea = area(trail.reward.map((r) => Math.max(-top / 3, r)), REWARD.mid, REWARD.half, top);
  const penalties = xs.filter((_, k) => trail.reward[k] < -top); // a crash
  const given = frame.selected?.returns ?? null; // only while paused
  const returns = given !== null && given.steps.length === trail.steps.length ? given : null;
  const shown = [...(returns?.returns ?? []), ...(trail.value ?? []), 0];
  const hi = shown.reduce((m, v) => Math.max(m, v));
  const lo = shown.reduce((m, v) => Math.min(m, v));
  const yOf = (v: number) => RETURN.bottom - ((v - lo) / Math.max(1e-9, hi - lo)) * (RETURN.bottom - RETURN.top);
  // Both lines and the gap between them go through the same steps.
  const lines = [returns?.returns, trail.value].filter((v): v is number[] => v !== null && v !== undefined);
  const drawn = stripSteps(lines);
  const lx = drawn.map((i) => xs[i]);
  const gy = returns === null ? [] : drawn.map((i) => yOf(returns.returns[i]));
  const vy = trail.value === null ? [] : drawn.map((i) => yOf(trail.value![i]));
  const gap = returns !== null && trail.value !== null ? gapPaths(lx, gy, vy) : null;
  const from = returns?.provisional_from ?? null;
  const firstOpen = from === null ? -1 : drawn.findIndex((i) => trail.steps[i] >= from);
  const sure = firstOpen === -1 ? gy.length : firstOpen; // solid before, dashed after
  const critic = <b className="strip-key-value">critic</b>;
  const returnLabel =
    returns === null ? (
      <>{trail.value !== null && <>{critic} · </>}return: pause to see</>
    ) : (
      <>
        <b className="strip-key-return">return</b>
        {trail.value !== null && <> · {critic}</>} {lo.toFixed(1)} to {hi.toFixed(1)}
      </>
    );

  // What the looked-at step earned, expected and got: the server's numbers for that step.
  const at = viewStep === null ? -1 : trail.steps.indexOf(viewStep);
  let score: React.ReactNode = null;
  if (at >= 0 && !frame.playing) {
    const got = returns?.returns[at];
    const open = returns !== null && from !== null && trail.steps[at] >= from;
    const advantage = returns?.advantage?.[at];
    score = (
      <span data-testid="trail-score">
        {" "}
        Reward {signed(trail.reward[at])}
        {trail.value !== null && <>; the critic expected {num(trail.value[at])} from here on</>}
        {got !== undefined && (
          <>
            ; the car got {num(got)}
            {returns?.tail === "cut" && " so far"}
          </>
        )}
        {advantage !== undefined && (
          <>
            {" "}
            (advantage {signed(advantage)}
            {open && ", partly the critic's own guess"})
          </>
        )}
        .
      </span>
    );
  }

  let readout: React.ReactNode;
  if (frame.playing) {
    readout = <>Pause to look back along the trail.</>;
  } else if (viewStep === null) {
    readout = (
      <>
        Showing now, step {frame.step}. Drag here, or click a point of the trail on the track, to look
        back.
      </>
    );
  } else if (moment === null) {
    readout = <>Loading step {viewStep}…</>;
  } else {
    readout = (
      <>
        <strong>
          Step {moment.step} ({agoText(frame.step - moment.step, dt)}):
        </strong>{" "}
        steer {num(moment.action[0])} ({describeOutput(0, moment.action[0])}), throttle{" "}
        {num(moment.action[1])} ({describeOutput(1, moment.action[1])}).{score}
      </>
    );
  }

  return (
    <div className="trail-panel trailstrip" data-testid="trail-panel" data-disabled={frame.playing}>
      <div className="trailstrip-side">
        <span className="eyebrow">Look back</span>
        <span className="trailstrip-now num">
          {viewStep === null ? "now" : `−${((frame.step - value) * dt).toFixed(1)} s`}
          <small>step {value}</small>
        </span>
        <label className="trailstrip-colour">
          <span>Trail colour</span>
          <select
            data-testid="trail-colour"
            value={activeColour(trail, colour)}
            onChange={(e) => select({ trailColour: e.target.value as TrailColour })}
          >
            <option value="decision">decision</option>
            <option value="reward">reward</option>
            <option value="value" disabled={trail.value === null}>
              value{trail.value === null ? " (no critic)" : ""}
            </option>
          </select>
        </label>
      </div>
      <div className="trailstrip-chart">
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true">
          <line x1={0} x2={W} y1={14} y2={14} className="trailstrip-zero" />
          <line x1={0} x2={W} y1={42} y2={42} className="trailstrip-zero" />
          <g className={output === "throttle" ? "trailstrip-area dim" : "trailstrip-area"}>
            <path d={steerArea.pos} className="ts-pos" />
            <path d={steerArea.neg} className="ts-neg" />
          </g>
          <g className={output === "steer" ? "trailstrip-area dim" : "trailstrip-area"}>
            <path d={throttleArea.pos} className="ts-pos" />
            <path d={throttleArea.neg} className="ts-neg" />
          </g>
          <line x1={0} x2={W} y1={REWARD.mid} y2={REWARD.mid} className="trailstrip-zero" />
          <g className="trailstrip-area" data-testid="strip-reward">
            <path d={rewardArea.pos} className="ts-pos" />
            <path d={rewardArea.neg} className="ts-neg" />
            {penalties.map((x) => (
              <line key={x} x1={x} x2={x} y1={58} y2={80} className="trailstrip-crash" data-testid="strip-crash" />
            ))}
          </g>
          <line x1={0} x2={W} y1={yOf(0)} y2={yOf(0)} className="trailstrip-zero" />
          {gap !== null && (
            <g className="trailstrip-gap" data-testid="strip-advantage">
              <path d={gap.above} className="ts-pos" />
              <path d={gap.below} className="ts-neg" />
            </g>
          )}
          {trail.value !== null && <path d={polyline(lx, vy)} className="trailstrip-value" data-testid="strip-value" />}
          {returns !== null && (
            <g data-testid="strip-return" data-tail={returns.tail}>
              <path d={polyline(lx, gy, 0, Math.min(gy.length, sure + 1))} className="trailstrip-return" />
              <path d={polyline(lx, gy, sure)} className="trailstrip-return provisional" />
            </g>
          )}
          <line x1={cursor} x2={cursor} y1={0} y2={H} className="trailstrip-cursor" vectorEffect="non-scaling-stroke" />
        </svg>
        <span className="trailstrip-label" style={rowTop(2)}>
          steer ±{steerTop.toFixed(2)}
        </span>
        <span className="trailstrip-label" style={rowTop(30)}>
          throttle ±{throttleTop.toFixed(2)}
        </span>
        <span className="trailstrip-label" style={rowTop(58)}>
          reward, top {top.toFixed(3)}
        </span>
        <span className="trailstrip-label" style={rowTop(84)} data-testid="strip-return-label">
          {returnLabel}
        </span>
        <span className="trailstrip-scale num" aria-hidden="true">
          <span>
            −{((last - first) * dt).toFixed(0)} s
            {first > 0 && <span data-testid="trail-forgotten"> (earlier steps no longer kept)</span>}
          </span>
          <span>now</span>
        </span>
        <input
          type="range"
          className="trailstrip-input"
          min={first}
          max={last}
          step={1}
          value={value}
          disabled={frame.playing || last <= first}
          data-testid="trail-slider"
          aria-label="Step to look at"
          title="Drag to look back at any step of the drive; the arrow keys go one step at a time"
          onChange={(e) => view(Number(e.target.value))}
        />
      </div>
      <div className="trailstrip-side trailstrip-end">
        <p className="trail-readout" data-testid="trail-readout">
          {readout}
        </p>
        {viewStep !== null && (
          <button type="button" className="btn" data-testid="trail-live" onClick={() => backToLive()}>
            Back to now
          </button>
        )}
      </div>
    </div>
  );
}
