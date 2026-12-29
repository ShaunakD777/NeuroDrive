import { useEffect } from "react";

import type { Explanation, NetworkMessage, NetworkTrace } from "../../api/generated";
import { ValueBar } from "../../components/ui/controls";
import { useSelection } from "../../state/selection";
import { ActivationPlot } from "./ActivationPlot";
import { OutputCards } from "./OutputCards";
import { WhatIfPanel } from "./WhatIfPanel";
import { INPUT_LABELS, num, whenShown } from "./networkLayout";
import { maxAbs, nudgeSentence, outputHeadline, rankedReceipt, receiptScale, topAndRest } from "./inspect";

const TOP_ROWS = 6;

/**
 * The inspector rail beside the diagram (task 2.10; a rail since redesign step N2). Top: the two
 * outputs as cards. With one chosen, everything Python computed about it (`selected.explain`):
 * 1. the value and what it means for the car;
 * 2. why: the receipt, each hidden neuron's contribution (weight times its value) largest first,
 *    the rest together, the bias, adding up to z, and z's point on the activation curve;
 * 3. how it reacts: the sensitivity to each input;
 * 4. what if: the what-if panel.
 * It always explains the real car, also while the diagram draws a what-if (limitation LV.3, D6 A),
 * and says so in a line that never comes or goes, so nothing below it moves.
 * Pointing at a row of 2 or 3 lights its neuron in the diagram (the selection store's `peek`).
 */
export function OutputInspector({
  explain,
  network,
  trace,
  atStep,
}: {
  explain: Explanation | null;
  network: NetworkMessage;
  trace: NetworkTrace;
  /** The earlier step being looked at, or null for the present. */
  atStep: number | null;
}) {
  const output = useSelection((s) => s.output);
  const layers = network.layer_sizes.length;
  const m = output === null ? null : output === "steer" ? 0 : 1;
  // The cards show Python's outputs: the receipts' values, or the trace's last layer (the same numbers).
  const last = trace.activations[trace.activations.length - 1] ?? [];
  const values = [0, 1].map((k) => explain?.receipts[k]?.value ?? last[k] ?? 0);

  return (
    <aside className="inspector" data-testid="output-inspector">
      <span className="eyebrow" data-testid="inspector-whose">
        The real car, {whenShown(atStep, false)}
      </span>
      <OutputCards values={values} layers={layers} />
      {m === null || explain === null ? (
        <div className="insp-empty" data-testid="inspection-hint">
          <span className="insp-empty-title">Pick an output to explain it</span>
          <span>
            Click <b>Steer</b> or <b>Throttle</b> above, or its circle on the right of the diagram, to see why it has its
            value and what it reacts to.
          </span>
        </div>
      ) : (
        <Explained explain={explain} network={network} m={m} />
      )}
    </aside>
  );
}

function Explained({ explain, network, m }: { explain: Explanation; network: NetworkMessage; m: number }) {
  const setPeek = useSelection((s) => s.setPeek);
  // The rows go away with this part (another output, nothing selected): stop pointing at their neuron.
  useEffect(() => () => setPeek(null), [setPeek]);
  const receipt = explain.receipts[m];
  if (receipt === undefined) return null;
  return (
    <>
      <p className="insp-headline num" data-testid="inspector-headline">
        {outputHeadline(m, receipt.value)}
      </p>
      <Why explain={explain} network={network} m={m} />
      <Sensitivity explain={explain} m={m} />
      <WhatIfPanel />
    </>
  );
}

/** Why the output has its value: the receipt, the sum and z on the activation curve. */
function Why({ explain, network, m }: { explain: Explanation; network: NetworkMessage; m: number }) {
  const setPeek = useSelection((s) => s.setPeek);
  const receipt = explain.receipts[m];
  if (receipt === undefined) return null;
  const layers = network.layer_sizes.length;
  const hidden = layers - 2; // the layer feeding the outputs (0 = the inputs)
  const fn = network.activations[layers - 2] ?? "f";
  const { shown, rest, restCount } = topAndRest(rankedReceipt(receipt, hidden), TOP_ROWS);
  const scale = receiptScale(receipt.contributions, receipt.bias, rest);
  return (
    <section className="insp-section" data-testid="inspector-why">
      <h4 className="insp-h">
        <span>Why</span> what pushed it
      </h4>
      <div className="insp-rows" data-testid="inspector-receipt">
        <div className="insp-row insp-head" aria-hidden="true">
          <span>from</span>
          <span>weight × value</span>
          <span />
        </div>
        {shown.map((row) => (
          <div
            key={row.index}
            className="insp-row insp-hover"
            data-testid={`receipt-row-${row.index}`}
            data-value={row.contribution}
            onMouseEnter={() => setPeek({ layer: hidden, index: row.index })}
            onMouseLeave={() => setPeek(null)}
          >
            <span>
              Hidden {hidden} · {row.index + 1}
            </span>
            <ValueBar value={row.contribution / scale} />
            <span className="num">{num(row.contribution, 3)}</span>
          </div>
        ))}
        {restCount > 0 && (
          <div className="insp-row insp-muted">
            <span>{restCount} smaller, together</span>
            <ValueBar value={rest / scale} />
            <span className="num">{num(rest, 3)}</span>
          </div>
        )}
        <div className="insp-row insp-muted">
          <span>bias</span>
          <ValueBar value={receipt.bias / scale} />
          <span className="num">{num(receipt.bias, 3)}</span>
        </div>
      </div>
      <div className="insp-sum">
        <div className="insp-eq" data-testid="inspector-sum">
          <span className="eyebrow">Weighted sum</span>
          <span className="num insp-eq-line">z = Σ c + b = {num(receipt.z, 3)}</span>
          <span className="eyebrow">Activation</span>
          <span className="num insp-eq-line">
            {fn}(z) = <strong>{num(receipt.value, 3)}</strong>
          </span>
        </div>
        <ActivationPlot z={receipt.z} a={receipt.value} name={fn} />
      </div>
    </section>
  );
}

/** How the output would move if one input changed a little: Python's sensitivities. */
function Sensitivity({ explain, m }: { explain: Explanation; m: number }) {
  const setPeek = useSelection((s) => s.setPeek);
  const slopes = explain.sensitivity[m] ?? [];
  const scale = maxAbs(slopes);
  const strongest = slopes.reduce((best, s, k) => (Math.abs(s) > Math.abs(slopes[best] ?? 0) ? k : best), 0);
  return (
    <section className="insp-section">
      <h4 className="insp-h">
        <span>Sensitivity</span> how it reacts to each input
      </h4>
      <div className="insp-rows" data-testid="inspector-sensitivity">
        {slopes.map((s, k) => (
          <div
            key={k}
            className="insp-row insp-hover"
            data-strongest={k === strongest}
            data-testid={`sensitivity-${k}`}
            data-value={s}
            onMouseEnter={() => setPeek({ layer: 0, index: k })}
            onMouseLeave={() => setPeek(null)}
          >
            <span>{INPUT_LABELS[k] ?? `Input ${k + 1}`}</span>
            <ValueBar value={s / scale} />
            <span className="num">{num(s, 3)}</span>
          </div>
        ))}
      </div>
      {slopes.length > 0 && (
        <p className="insp-note" data-testid="inspector-nudge">
          {nudgeSentence(m, strongest, slopes[strongest] ?? 0)} The rays on the track are coloured by these numbers.
        </p>
      )}
    </section>
  );
}
