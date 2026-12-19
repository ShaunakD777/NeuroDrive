import type { ReactNode } from "react";

import type { NeuronReadout } from "../../api/generated";
import { Button, ValueBar } from "../../components/ui/controls";
import { isExpert, useLive } from "../../state/live";
import { useSelection } from "../../state/selection";
import { formatRayAngle } from "../environment/status";
import { ActivationPlot } from "./ActivationPlot";
import { describeSteer, dialAngle, RANGE_TEXT } from "./curve";
import { receiptScale } from "./inspect";
import { INPUT_LABELS } from "./networkLayout";
import { ParamSlider } from "./ParamSlider";
import { ViewQuestion } from "../../components/ViewQuestion";

const ACTIVATIONS = ["tanh", "sigmoid", "relu", "linear"] as const;
const SIGN = (x: number) => (x < 0 ? "−" : "+");
const signed = (x: number, digits = 2) => `${SIGN(x)}${Math.abs(x).toFixed(digits)}`;
const plain = (x: number, digits = 2) => (x < 0 ? "−" : "") + Math.abs(x).toFixed(digits);

/** The steering dial: an arrow that turns right (clockwise) or left with the neuron's output. */
function SteerDial({ output, x, y }: { output: number; x: number; y: number }) {
  return (
    <g data-testid="steer-dial" transform={`translate(${x} ${y})`}>
      <circle r={36} className="dial-ring" />
      <g transform={`rotate(${dialAngle(output)})`} className="dial-arrow">
        <line x1={0} y1={22} x2={0} y2={-20} strokeWidth={4} />
        <polygon points="0,-30 -9,-14 9,-14" />
      </g>
    </g>
  );
}

/** The wiring diagram: two inputs, weighted connections, the neuron, and the steering dial. */
function Diagram({ n, selected, onSelect }: { n: NeuronReadout; selected: boolean; onSelect: () => void }) {
  const inputs = [
    { y: 55, x: n.inputs[0], w: n.weights[0], label: `Left ray ${formatRayAngle(Math.PI / 3)}` },
    { y: 165, x: n.inputs[1], w: n.weights[1], label: `Right ray ${formatRayAngle(-Math.PI / 3)}` },
  ];
  return (
    <svg viewBox="0 0 540 220" className="neuron-diagram" role="img" aria-label="The neuron and its inputs">
      {inputs.map((input, i) => (
        <g key={i}>
          <line
            x1={92}
            y1={input.y}
            x2={290}
            y2={110}
            className={input.w < 0 ? "wire wire-neg" : "wire wire-pos"}
            strokeWidth={1 + Math.min(10, Math.abs(input.w) * 0.5)}
          />
          <text x={190} y={(input.y + 110) / 2 + (i === 0 ? -8 : 16)} className="wire-label">
            w = {plain(input.w, 1)}
          </text>
          <circle cx={70} cy={input.y} r={22} className="node" />
          <circle
            cx={70}
            cy={input.y}
            r={22}
            className="node-fill"
            fillOpacity={Math.min(1, Math.max(0.05, input.x))}
          />
          <text x={70} y={input.y + 4} textAnchor="middle" className="node-text">
            {input.x.toFixed(2)}
          </text>
          <text x={70} y={input.y - 30} textAnchor="middle" className="node-caption">
            {input.label}
          </text>
        </g>
      ))}

      <g
        data-testid="neuron-node"
        data-selected={selected}
        className={selected ? "neuron-node neuron-node-selected" : "neuron-node"}
        onClick={onSelect}
        role="button"
        tabIndex={0}
        aria-pressed={selected}
        aria-label="The neuron (click to highlight the rays it reads)"
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onSelect();
          }
        }}
      >
        <circle cx={330} cy={110} r={44} className="node neuron-body" />
        <text x={330} y={106} textAnchor="middle" className="node-text neuron-sigma">
          {"Σ"}
        </text>
        <text x={330} y={128} textAnchor="middle" className="node-caption">
          {n.activation}
        </text>
      </g>
      <text x={330} y={176} textAnchor="middle" className="node-caption">
        z = {plain(n.z)}
      </text>

      <line x1={374} y1={110} x2={425} y2={110} className="wire wire-out" strokeWidth={3} />
      <SteerDial output={n.output} x={470} y={110} />
      <text x={470} y={166} textAnchor="middle" className="node-caption">
        steer {plain(n.output)}
      </text>
    </svg>
  );
}

/**
 * "The neuron now" (redesign step N3): the neuron's sum laid out as a receipt, like the
 * multilayer inspector's. One row per term of z = w_L·x_L + w_R·x_R + b, each with a bar scaled
 * by the largest |term|, then z, the steer f(z) and where z lands on the activation curve. Every
 * number is Python's readout; nothing is added up here.
 */
function NeuronReceipt({ n }: { n: NeuronReadout }) {
  const scale = receiptScale(n.contributions, n.bias, 0);
  return (
    <section className="insp-section neuron-receipt" data-testid="neuron-receipt">
      <h4 className="insp-h">
        <span>The neuron now</span> each row is one term of the sum
      </h4>
      <div className="insp-rows">
        <div className="insp-row insp-head" aria-hidden="true">
          <span>input · w × x</span>
          <span>pushes steer</span>
          <span>w·x</span>
        </div>
        {n.contributions.map((c, k) => (
          <div key={k} className="insp-row" data-testid={`neuron-line-${k === 0 ? "left" : "right"}`}>
            <span>
              {INPUT_LABELS[n.input_rays[k]] ?? `Ray ${n.input_rays[k] + 1}`} ({k === 0 ? "left" : "right"}) ·{" "}
              <span className="num">
                {plain(n.weights[k], 1)} × <span data-testid={`neuron-input-${k}`}>{n.inputs[k].toFixed(2)}</span>
              </span>
            </span>
            <ValueBar value={c / scale} />
            <span className="num" data-testid={`neuron-contribution-${k}`}>
              {signed(c)}
            </span>
          </div>
        ))}
        <div className="insp-row insp-muted">
          <span>bias</span>
          <ValueBar value={n.bias / scale} />
          <span className="num">{signed(n.bias)}</span>
        </div>
      </div>
      <div className="insp-sum">
        <div className="insp-eq">
          <span className="eyebrow">Weighted sum</span>
          <span className="num insp-eq-line" data-testid="neuron-sum">
            z = {plain(n.contributions[0])} {signed(n.contributions[1])} {signed(n.bias)} ={" "}
            <strong data-testid="neuron-z">{plain(n.z)}</strong>
          </span>
          <span className="eyebrow">Steer</span>
          <span className="num insp-eq-line">
            {n.activation}(z) = <strong data-testid="neuron-output">{plain(n.output)}</strong>
            {" → "}
            <span data-testid="neuron-steer-label">{describeSteer(n.output)}</span>
          </span>
        </div>
        <ActivationPlot z={n.z} a={n.output} name={n.activation} dotTestId="curve-dot" />
      </div>
      <p className="insp-note" data-testid="neuron-range">
        {n.activation} can output: {RANGE_TEXT[n.activation]}. Positive steers right.
      </p>
    </section>
  );
}

/** The rail: what you can change (weights, activation, throttle). Each change sends `set_param`. */
function NeuronParams({ n }: { n: NeuronReadout }) {
  const send = useLive((s) => s.send);
  return (
    <aside className="inspector" data-testid="neuron-params">
      <section className="insp-section">
        <h4 className="insp-h">
          <span>Weights</span> what the neuron listens to
        </h4>
        <ParamSlider label="w left" name="w_left" value={n.weights[0]} min={-20} max={20} step={0.1} />
        <ParamSlider label="w right" name="w_right" value={n.weights[1]} min={-20} max={20} step={0.1} />
        <ParamSlider label="bias" name="bias" value={n.bias} min={-2} max={2} step={0.01} />
        <p className="insp-note">
          Drag a slider or type a number and press Enter; the car follows from its next step.
        </p>
      </section>
      <section className="insp-section">
        <h4 className="insp-h">
          <span>Activation</span> how z becomes the steer
        </h4>
        <label className="param-row param-row-select">
          <span className="param-label">activation</span>
          <select
            data-testid="select-activation"
            value={n.activation}
            onChange={(e) => {
              send({ type: "set_param", name: "activation", value: e.target.value });
              e.target.blur(); // so the arrow keys drive the car instead of changing this menu
            }}
          >
            {ACTIVATIONS.map((a) => (
              <option key={a} value={a}>
                {a}
              </option>
            ))}
          </select>
        </label>
      </section>
      <section className="insp-section">
        <h4 className="insp-h">
          <span>Throttle</span> fixed, not decided by the neuron
        </h4>
        <ParamSlider label="throttle" name="throttle" value={n.throttle} min={0} max={1} step={0.01} />
      </section>
    </aside>
  );
}

/**
 * The Neuron view: one neuron driving the car. It shows the two ray readings it reads, the weights
 * on their connections (sliders), the weighted sum, the activation curve with a dot at the current
 * value, and an arrow for the steering command. Every number comes from the Python server (the
 * neuron readout in each frame); dragging a slider sends `set_param`. Clicking the neuron selects
 * it, which highlights the two rays it reads in the Environment view.
 *
 * Since redesign step N3 the full page has the multilayer page's two columns: the diagram and the
 * neuron's receipt on the left, the parameters in a rail on the right (under them when narrow).
 */
export function NeuronView({
  compact = false,
  headerExtra,
}: {
  compact?: boolean;
  headerExtra?: ReactNode;
}) {
  const scenario = useLive((s) => s.scenario);
  const frame = useLive((s) => s.frame);
  const loadScenario = useLive((s) => s.loadScenario);
  const connected = useLive((s) => s.status === "connected");
  const neuronSelected = useSelection((s) => s.neuron !== null);

  const n = frame?.selected?.neuron ?? null;
  const car = frame?.selected?.index ?? 0;
  const toggleNeuron = () =>
    useSelection.getState().select(
      neuronSelected ? { neuron: null, output: null } : { neuron: { layer: 0, index: 0 }, output: "steer" },
    );

  const title = compact ? "Network (compact)" : "Network";
  let body: ReactNode;

  if (scenario === null || frame === null) {
    body = <p className="hint">{connected ? "Loading the scenario…" : "Waiting for the server…"}</p>;
  } else if (n === null) {
    body = (
      <div className="insp-empty neuron-empty" data-testid="neuron-empty">
        <span className="insp-empty-title">No neuron to show</span>
        {isExpert(scenario.policy) ? (
          <p data-testid="expert-note">
            The expert has no network: it reads its exact place on the track, aims at a point
            ahead on {scenario.policy === "expert" ? "the centreline" : "a racing line planned from the whole map"}{" "}
            and slows down in time for each bend. A network sees only the 5 rays, its speed and its
            heading error. Choose the neuron driver to see one.
          </p>
        ) : (
          <p>
            This scenario is driven by the {scenario.policy} driver, which has no neuron to show.
            Choose the neuron driver to see and change it.
          </p>
        )}
        <span>
          <Button onClick={() => loadScenario({ policy: "neuron" })} testId="use-neuron">
            Use the neuron driver
          </Button>
        </span>
      </div>
    );
  } else if (compact) {
    body = (
      <div className="cnet">
        <div className="cnet-group">
          <span className="eyebrow">One neuron · what it decides</span>
          <div className="neuron-compact" data-testid="neuron-compact">
            <svg viewBox="0 0 100 90" className="neuron-compact-dial">
              <SteerDial output={n.output} x={50} y={45} />
            </svg>
            <div className="neuron-compact-lines num">
              <div>
                z = <span data-testid="neuron-z">{plain(n.z)}</span>
              </div>
              <div>
                {n.activation}(z) = <strong data-testid="neuron-output">{plain(n.output)}</strong>
              </div>
              <div className="neuron-compact-word">{describeSteer(n.output)}</div>
            </div>
          </div>
        </div>
        <a className="cnet-open" href="#/network" data-testid="neuron-open-full">
          Open the neuron and its weights →
        </a>
      </div>
    );
  } else {
    body = (
      <div className="net-body">
        <div className="net-main">
          <p className="net-intro neuron-intro">
            Neuron of car {car + 1}. It reads the far-left and far-right rays; steer = f(w
            <sub>L</sub>·x<sub>L</sub> + w<sub>R</sub>·x<sub>R</sub> + bias). Throttle is fixed.
          </p>
          <Diagram n={n} selected={neuronSelected} onSelect={toggleNeuron} />
          <NeuronReceipt n={n} />
        </div>
        <NeuronParams n={n} />
      </div>
    );
  }

  return (
    <section
      className={compact ? "view view-compact neuron-view" : "view network-view neuron-view"}
      data-testid={compact ? "neuron-view-compact" : "neuron-view"}
    >
      <div className="view-header">
        <h2>{title}</h2>
        {!compact && <ViewQuestion view="network" />}
        {headerExtra}
      </div>
      {body}
    </section>
  );
}
