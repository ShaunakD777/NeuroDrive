import type { DagNetworkMessage, DagNetworkTrace } from "../../api/generated";
import { ValueBar } from "../../components/ui/controls";
import { useSelection } from "../../state/selection";
import { describeSteer } from "./curve";
import { dagNodeAt, dagNodeDescription, dagNodeLabel, type DagLayout, type DagNode } from "./dagLayout";
import { describeThrottle, nodeFill, num } from "./networkLayout";

/**
 * The compact summary of a DAG network (task 9B.5, D6A) for the drawer and for a Network view
 * narrower than 560 px (ADR-066), built like the layered one (`NetworkCompact`): the inputs as
 * bars, the hidden neurons as a strip of cells per depth, the outputs as bars with words. Every
 * row and cell is a button that selects the same node everywhere (the selection store's
 * {column, row}).
 */
export function DagCompact({
  msg,
  layout,
  trace,
  openLink = true,
}: {
  msg: DagNetworkMessage;
  layout: DagLayout;
  trace: DagNetworkTrace;
  openLink?: boolean;
}) {
  const selected = useSelection((s) => s.neuron);
  const toggleNeuron = useSelection((s) => s.toggleNeuron);
  const columns = layout.columns.length;
  const chosen = dagNodeAt(layout, selected);
  const label = (id: number) => dagNodeLabel(id, msg.n_inputs, msg.n_outputs);
  const describe = (n: DagNode) => {
    const a = trace.values[n.slot] ?? 0;
    if (n.kind === "input") return dagNodeDescription(label(n.id), a, null, null, null);
    const k = n.slot - msg.n_inputs;
    return dagNodeDescription(label(n.id), a, trace.weighted_sums[k] ?? 0, msg.biases[k] ?? 0, msg.activations[k] ?? null);
  };
  const nodesOf = (c: number): DagNode[] =>
    (layout.columns[c] ?? []).map((id) => layout.byId.get(id)).filter((n): n is DagNode => n !== undefined);
  const pick = (n: DagNode) => toggleNeuron({ layer: n.column, index: n.row }, columns);
  const pressed = (n: DagNode) => chosen !== null && chosen.id === n.id;
  const hidden = msg.node_ids.length - msg.n_inputs - msg.n_outputs;

  return (
    <div className="cnet" data-testid="dag-compact">
      <div className="cnet-group">
        <span className="eyebrow">Inputs · what the car senses</span>
        {nodesOf(0).map((n) => {
          const value = trace.values[n.slot] ?? 0;
          return (
            <button
              key={n.id}
              type="button"
              className="cnet-row"
              data-testid={`dag-cnet-input-${n.id}`}
              data-value={value}
              aria-pressed={pressed(n)}
              title={describe(n)}
              onClick={() => pick(n)}
            >
              <span className="cnet-label">{label(n.id)}</span>
              <ValueBar value={value} signed={n.id === 6} tone={n.id === 6 ? undefined : "pos"} />
              <span className="num">{num(value)}</span>
            </button>
          );
        })}
      </div>

      {hidden === 0 ? (
        <div className="cnet-group">
          <span className="eyebrow">No hidden neurons yet · every input is wired straight to the outputs</span>
        </div>
      ) : (
        layout.columns.slice(1, -1).map((ids, i) => {
          const c = i + 1;
          return (
            <div key={`depth-${c}`} className="cnet-group">
              <span className="eyebrow">
                Depth {c} · {ids.length} neuron{ids.length === 1 ? "" : "s"}
              </span>
              {/* at least 8 cells' room, so one or two neurons are not drawn as huge tiles */}
              <div className="cnet-cells" style={{ gridTemplateColumns: `repeat(${Math.min(Math.max(ids.length, 8), 16)}, 1fr)` }}>
                {nodesOf(c).map((n) => {
                  const a = trace.values[n.slot] ?? 0;
                  const fill = nodeFill(a);
                  return (
                    <button
                      key={n.id}
                      type="button"
                      className="cnet-cell"
                      data-testid={`dag-cnet-cell-${n.id}`}
                      data-activation={a}
                      aria-pressed={pressed(n)}
                      aria-label={label(n.id)}
                      title={describe(n)}
                      onClick={() => pick(n)}
                    >
                      <span className={`cnet-cell-fill cnet-fill-${fill.sign}`} style={{ opacity: fill.opacity }} />
                    </button>
                  );
                })}
              </div>
            </div>
          );
        })
      )}

      <div className="cnet-group">
        <span className="eyebrow">Outputs · what the car does</span>
        {nodesOf(columns - 1).map((n) => {
          const value = trace.values[n.slot] ?? 0;
          const k = n.id - msg.n_inputs;
          return (
            <button
              key={n.id}
              type="button"
              className="cnet-row cnet-out"
              data-testid={`dag-cnet-output-${k}`}
              data-value={value}
              aria-pressed={pressed(n)}
              title={describe(n)}
              onClick={() => pick(n)}
            >
              <span className="cnet-label">
                <b>{label(n.id)}</b>
                <small>{k === 0 ? describeSteer(value) : describeThrottle(value)}</small>
              </span>
              <ValueBar value={value} />
              <span className="num">{num(value)}</span>
            </button>
          );
        })}
      </div>

      <p className="cnet-readout" data-testid="dag-compact-readout">
        {chosen !== null ? describe(chosen) : `An evolved NEAT network: ${hidden} hidden neuron${hidden === 1 ? "" : "s"}, ${msg.weights.length} wires. Click a row or a cell to select that node everywhere.`}
      </p>
      {openLink && (
        <a className="cnet-open" href="#/network" data-testid="cnet-open-full">
          Open the full diagram and the inspector →
        </a>
      )}
    </div>
  );
}
