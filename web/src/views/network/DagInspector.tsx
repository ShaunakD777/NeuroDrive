import { useEffect } from "react";

import type { DagExplanation, DagNetworkMessage, DagNetworkTrace } from "../../api/generated";
import { ValueBar } from "../../components/ui/controls";
import { useSelection } from "../../state/selection";
import { ActivationPlot } from "./ActivationPlot";
import { dagNodeLabel, type DagLayout } from "./dagLayout";
import { maxAbs, nudgeSentence, outputHeadline, receiptScale, topAndRest } from "./inspect";
import { INPUT_LABELS, num, whenShown } from "./networkLayout";
import { OutputCards } from "./OutputCards";
import { WhatIfPanel } from "./WhatIfPanel";

const TOP_ROWS = 6;

/**
 * The inspector rail for a DAG network (a NEAT checkpoint, task 9B.5): the two outputs as cards,
 * and for the chosen one what Python computed (`selected.dag_explain`): the value in words; why,
 * every wire into it (from an input or a hidden neuron) with its w × a, largest first, the bias,
 * adding up to z, and z on the activation curve; how it reacts to each input (the exact slopes of
 * a backward pass through the DAG, every path counted); and the what-if panel (limitation L9.6). It
 * always explains the real car, as `OutputInspector` does. Pointing at a row lights its node in
 * the diagram (the selection store's `peek`, as {column, row}).
 */
export function DagInspector({
  msg,
  layout,
  trace,
  explain,
  atStep,
}: {
  msg: DagNetworkMessage;
  layout: DagLayout;
  trace: DagNetworkTrace;
  explain: DagExplanation | null;
  /** The earlier step being looked at, or null for the present. */
  atStep: number | null;
}) {
  const output = useSelection((s) => s.output);
  const columns = layout.columns.length;
  const m = output === null ? null : output === "steer" ? 0 : 1;
  const values = [0, 1].map((k) => {
    const slot = layout.byId.get(msg.n_inputs + k)?.slot ?? -1;
    return explain?.receipts[k]?.value ?? trace.values[slot] ?? 0;
  });
  return (
    <aside className="inspector" data-testid="output-inspector">
      <span className="eyebrow" data-testid="inspector-whose">
        The real car, {whenShown(atStep, false)}
      </span>
      <OutputCards values={values} layers={columns} />
      {m === null || explain === null ? (
        <div className="insp-empty" data-testid="inspection-hint">
          <span className="insp-empty-title">Pick an output to explain it</span>
          <span>
            Click <b>Steer</b> or <b>Throttle</b> above, or its circle on the right of the diagram, to see which wires
            pushed it and how it reacts to each input.
          </span>
        </div>
      ) : (
        <Explained msg={msg} layout={layout} explain={explain} m={m} />
      )}
    </aside>
  );
}

function Explained({ msg, layout, explain, m }: { msg: DagNetworkMessage; layout: DagLayout; explain: DagExplanation; m: number }) {
  const setPeek = useSelection((s) => s.setPeek);
  useEffect(() => () => setPeek(null), [setPeek]);
  const receipt = explain.receipts[m];
  if (receipt === undefined) return null;
  const node = layout.byId.get(receipt.node);
  const fn = node === undefined ? "f" : (msg.activations[node.slot - msg.n_inputs] ?? "f");
  // one row per wire into the output; a node has at most one wire from each source, so the source id names the row
  const rows = receipt.contributions
    .map((c, i) => ({ index: receipt.sources[i] ?? 0, order: i, label: "", contribution: c }))
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution) || a.order - b.order);
  const { shown, rest, restCount } = topAndRest(rows, TOP_ROWS);
  const scale = receiptScale(receipt.contributions, receipt.bias, rest);
  const peekAt = (id: number) => {
    const n = layout.byId.get(id);
    setPeek(n === undefined ? null : { layer: n.column, index: n.row });
  };
  const slopes = explain.sensitivity[m] ?? [];
  const sScale = maxAbs(slopes);
  const strongest = slopes.reduce((best, s, k) => (Math.abs(s) > Math.abs(slopes[best] ?? 0) ? k : best), 0);
  return (
    <>
      <p className="insp-headline num" data-testid="inspector-headline">
        {outputHeadline(m, receipt.value)}
      </p>
      <section className="insp-section" data-testid="inspector-why">
        <h4 className="insp-h">
          <span>Why</span> the wires into it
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
              data-testid={`dag-receipt-row-${row.index}`}
              data-value={row.contribution}
              onMouseEnter={() => peekAt(row.index)}
              onMouseLeave={() => setPeek(null)}
            >
              <span>{dagNodeLabel(row.index, msg.n_inputs, msg.n_outputs)}</span>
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
      <section className="insp-section">
        <h4 className="insp-h">
          <span>Sensitivity</span> how it reacts to each input, along every path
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
              <ValueBar value={s / sScale} />
              <span className="num">{num(s, 3)}</span>
            </div>
          ))}
        </div>
        {slopes.length > 0 && (
          <p className="insp-note" data-testid="inspector-nudge">
            {nudgeSentence(m, strongest, slopes[strongest] ?? 0)} An input can reach an output straight along a skip wire
            and through hidden neurons; Python adds up every path. The rays on the track are coloured by these numbers.
          </p>
        )}
      </section>
      <WhatIfPanel />
    </>
  );
}
