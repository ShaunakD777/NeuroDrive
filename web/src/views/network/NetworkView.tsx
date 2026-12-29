import { memo, useMemo, useState, type ReactNode } from "react";
import { useStore } from "zustand";

import { Button, Segmented } from "../../components/ui/controls";
import { Icon } from "../../components/ui/Icon";
import { showsDiagram, useWidth } from "../../nav/narrow";
import { drawerLive } from "../../state/calm";
import { useLive } from "../../state/live";
import { useMoment, usePlayback } from "../../state/playback";
import { useSelection } from "../../state/selection";
import { describeStarts } from "../environment/status";
import { DagCompact } from "./DagCompact";
import { DagDiagram } from "./DagDiagram";
import { DagInspector } from "./DagInspector";
import { layoutDag } from "./dagLayout";
import { NetworkCompact } from "./NetworkCompact";
import { NetworkDiagram } from "./NetworkDiagram";
import { OutputInspector } from "./OutputInspector";
import { NeuronView } from "./NeuronView";
import { originText, randomOriginText } from "./diff";
import { useCheckpointChange, useDagCheckpointChange, useMutation } from "./hooks";
import { activeWhatIf, decisionShown, isNetworkOf } from "./inspect";
import { WhatIfNote } from "./WhatIfNote";
import { lineModeShown, type LineMode } from "./networkLayout";
import { ViewQuestion } from "../../components/ViewQuestion";

/**
 * The Network page: which picture to show depends on the driver. The random-networks driver, a
 * replayed checkpoint (task 5.9) and a raced GA generation (task 7.6) get the selected car's
 * multilayer network (the full diagram, or
 * the compact summary in a drawer); a replayed NEAT checkpoint (task 9B.5) gets its evolved DAG
 * network drawn by depth; every other driver keeps the Neuron view (which also explains how to
 * switch to it).
 */
export function NetworkView({
  compact = false,
  headerExtra,
}: {
  compact?: boolean;
  headerExtra?: ReactNode;
}) {
  const policy = useLive((s) => s.scenario?.policy ?? null);
  // A raced GA generation (task 7.6) is one network per car, like the random networks.
  if (policy !== "random_networks" && policy !== "checkpoint" && policy !== "population")
    return <NeuronView compact={compact} headerExtra={headerExtra} />;
  return <MultilayerView compact={compact} headerExtra={headerExtra} />;
}

/**
 * Choose the car from the Network page: previous / next (wrapping round) or straight to any car
 * from the drop-down. It changes the shared selection, so the Environment view follows (the
 * selected car's rays, the HUD and its own car picker). `memo`: its 51 options are not rebuilt
 * with every frame (task 12.3).
 */
const CarStepper = memo(function CarStepper({ index: shown, count, compact }: { index: number; count: number; compact: boolean }) {
  const selectCar = useSelection((s) => s.selectCar);
  // Count from the car last asked for, not the one the server last confirmed, so two quick
  // clicks on › move two cars even before the first answer arrives.
  const index = useSelection((s) => s.carId) ?? shown;
  if (count < 2) return <span className="car-stepper-label">Car {index + 1}</span>;
  return (
    <span className={compact ? "car-stepper car-stepper-compact" : "car-stepper"}>
      <button
        type="button"
        data-testid="car-prev"
        aria-label="Previous car"
        onClick={() => selectCar((index - 1 + count) % count)}
      >
        ‹
      </button>
      <select
        data-testid="car-pick"
        aria-label="Car"
        value={index}
        onChange={(e) => {
          selectCar(Number(e.target.value));
          e.target.blur(); // so the arrow keys drive instead of changing this menu
        }}
      >
        {Array.from({ length: count }, (_, i) => (
          <option key={i} value={i}>
            Car {i + 1}
          </option>
        ))}
      </select>
      <span className="car-stepper-label" data-testid="car-label">
        of {count}
      </span>
      <button
        type="button"
        data-testid="car-next"
        aria-label="Next car"
        onClick={() => selectCar((index + 1) % count)}
      >
        ›
      </button>
    </span>
  );
});

/**
 * What the lines show (N11), kept while scrubbing from checkpoint to checkpoint and from car to
 * car. It starts on Change, so a replay opens showing what learning changed (as since task 5.9),
 * and a GA child's mutation shows only once chosen (as since task 7.8); an unavailable choice
 * draws the weights.
 */
let lineModeChoice: LineMode = "change";

function MultilayerView({ compact, headerExtra }: { compact: boolean; headerExtra?: ReactNode }) {
  // In the drawer the network follows every second frame (limitation L12.13); `compact` never
  // changes for a mounted view, so the same store is read for its whole life.
  const source = compact ? drawerLive : useLive;
  const frame = useStore(source, (s) => s.frame);
  const overrides = useSelection((s) => s.whatIf);
  const whatIf = useStore(source, (s) => activeWhatIf(s, overrides));
  const checkpoint = useLive((s) => s.scenario?.checkpoint ?? null);
  const startShift = useLive((s) => s.scenario?.start_shift ?? null);
  // A NEAT checkpoint (task 9B.4a, api v1.30) is a network without layers: a `dag_network`
  // message, DAG traces and DAG explanations come instead of the layered ones (task 9B.5, v1.31).
  const isDag = useLive((s) => s.scenario?.network_kind === "dag");
  const change = useCheckpointChange(compact || isDag ? null : checkpoint);
  const dagChange = useDagCheckpointChange(compact || !isDag ? null : checkpoint);
  const [choice, setChoice] = useState<LineMode>(lineModeChoice);
  const network = useLive((s) => s.network);
  const dagNetwork = useLive((s) => s.dagNetwork);
  const connected = useLive((s) => s.status === "connected");
  const population = useLive((s) => s.scenario?.population ?? null);
  const random = useLive((s) => s.scenario?.policy === "random_networks");
  const seed = useLive((s) => s.scenario?.seed ?? null);
  const layout = useMemo(() => (dagNetwork === null ? null : layoutDag(dagNetwork)), [dagNetwork]);

  // Looking at an earlier step (task 2.11): the network as it was then.
  const moment = useMoment();
  const backToLive = usePlayback((s) => s.backToLive);
  const selected = frame?.selected ?? null;
  // While a what-if applies the picture shows its answer; the rail keeps explaining the real car
  // (limitation LV.3, ADR-153).
  const { shown, real, isWhatIf } = decisionShown(selected, moment, whatIf);
  const { trace, explain, dagTrace, dagExplain } = shown;
  const count = frame?.cars.x.length ?? 0;
  // The weights arrive once, right after a car is selected; wait until they are the right car's.
  const ready = selected !== null && trace !== null && isNetworkOf(network, selected.index);
  const dagReady =
    isDag && selected !== null && dagTrace !== null && layout !== null && isNetworkOf(dagNetwork, selected.index);
  const origin = useMutation(compact ? null : population, selected?.index ?? null);
  const canMutate = origin.mutation !== null && origin.mutation.origin === "child";
  const changeFrom = isDag ? dagChange.from : change.from;
  const canChange = checkpoint !== null && changeFrom !== null;
  // Flow needs every layer's contributions (F1): every network driver's frame carries them; a DAG's
  // explanation carries every wire's (task 9B.5).
  const canFlow = isDag ? (dagExplain?.contributions.length ?? 0) > 0 : (explain?.contributions.length ?? 0) > 0;
  const mode = lineModeShown(choice, { weights: true, flow: canFlow, mutation: canMutate, change: canChange });
  const choose = (m: LineMode) => {
    lineModeChoice = m;
    setChoice(m);
  };
  // A view narrower than 560 px (ADR-066) shows the compact summary instead of the diagram, whose
  // labels would be drawn under about 7.5 px there; the drawer always does.
  const [viewRef, viewWidth] = useWidth<HTMLElement>();
  const summary = compact || !showsDiagram(viewWidth);

  // Above the summary: where the full diagram is, or, in its place, that this is a what-if.
  const summaryNote = selected !== null && (
    <WhatIfNote on={isWhatIf} car={selected.index}>
      {compact ? undefined : (
        <p className="hint net-narrow-note" data-testid="network-narrow-note">
          Widen this panel, or open the Network page on a wider window, for the full diagram.
        </p>
      )}
    </WhatIfNote>
  );

  let body: ReactNode;
  if (frame === null) {
    body = <p className="hint">{connected ? "Loading the scenario…" : "Waiting for the server…"}</p>;
  } else if (isDag) {
    if (!dagReady) body = <p className="hint">Loading the network…</p>;
    else if (summary)
      body = (
        <>
          {summaryNote}
          <DagCompact msg={dagNetwork} layout={layout} trace={dagTrace} openLink={compact} />
        </>
      );
    else
      body = (
        <DagDiagram
          msg={dagNetwork}
          layout={layout}
          trace={dagTrace}
          explain={dagExplain}
          car={selected.index}
          atStep={moment?.step ?? null}
          mode={mode === "mutation" ? "weights" : mode}
          change={mode === "change" ? dagChange.diff : null}
          real={isWhatIf ? real.dagTrace : null}
        />
      );
  } else if (!ready) {
    body = <p className="hint">Loading the network…</p>;
  } else if (summary) {
    body = (
      <>
        {summaryNote}
        <NetworkCompact network={network} trace={trace} openLink={compact} />
      </>
    );
  } else {
    body = (
      <NetworkDiagram
        network={network}
        trace={trace}
        car={selected.index}
        atStep={moment?.step ?? null}
        mode={mode}
        change={mode === "change" ? change.diff : null}
        mutation={mode === "mutation" ? origin.mutation : null}
        explain={explain}
        real={isWhatIf ? real.trace : null}
      />
    );
  }

  const banners = (
    <>
      {checkpoint !== null && !compact && (
        <div
          className="net-banner"
          data-testid="replay-banner"
          data-run={checkpoint.run}
          data-unit={checkpoint.unit}
        >
          <Icon name="clock" />
          <span>
            Replaying checkpoint <strong>unit {checkpoint.unit}</strong> of {checkpoint.run}: the same network
            drives every car, from {describeStarts(startShift)}.
          </span>
        </div>
      )}
      {random && !compact && selected !== null && (
        <div className="net-banner" data-testid="random-banner">
          <Icon name="network" />
          <span>
            <strong>Car {selected.index + 1}</strong> = {randomOriginText(seed)}.
          </span>
        </div>
      )}
      {population !== null && !compact && selected !== null && (
        <div
          className="net-banner"
          data-testid="lineage-banner"
          data-unit={population.unit}
          data-row={selected.index}
          data-origin={origin.mutation?.origin ?? "none"}
        >
          <Icon name="dna" />
          <span>
            <strong>Car {selected.index + 1}</strong>
            {selected.index < population.size ? ` = row ${selected.index} of generation ${population.unit}` : ""}:{" "}
            {origin.mutation !== null ? originText(origin.mutation) : (origin.note ?? `no lineage: ${origin.error}`)}.
          </span>
        </div>
      )}
      {moment !== null && frame !== null && (
        <div className="net-banner net-banner-past" data-testid="past-banner">
          <Icon name="clock" />
          <span>
            Showing step <strong>{moment.step}</strong> of car {moment.car + 1}, earlier in the drive
            (now: step {frame.step}).
          </span>
          <Button icon="right" onClick={() => backToLive()} testId="past-live">
            Back to now
          </Button>
        </div>
      )}
    </>
  );

  return (
    <section
      ref={viewRef}
      className={compact ? "view view-compact network-view" : "view network-view"}
      data-testid={compact ? "network-view-compact" : "network-view"}
      data-summary={!compact && summary ? "true" : undefined}
    >
      <div className="view-header">
        <h2>{compact ? "Network (compact)" : "Network"}</h2>
        {!compact && <ViewQuestion view="network" />}
        {selected !== null && <CarStepper index={selected.index} count={count} compact={compact} />}
        {!summary && (ready || dagReady) && (
          <div className="net-modes">
            <span className="net-modes-label">Lines show</span>
            <Segmented<LineMode>
              label="Lines show"
              value={mode}
              onChange={choose}
              options={[
                {
                  id: "weights",
                  label: "Weights",
                  hint: "What the network has learned: each weight's sign and size",
                  testId: "show-weights",
                },
                {
                  id: "flow",
                  label: "Flow",
                  disabled: !canFlow,
                  hint: canFlow
                    ? "What each connection carries at this moment: weight × value, computed by Python"
                    : "Needs a network's explanation, which this driver does not have",
                  testId: "show-flow",
                },
                {
                  id: "mutation",
                  label: "Mutation",
                  disabled: !canMutate,
                  hint: canMutate
                    ? "What mutation changed since the parent"
                    : "Only a child of a raced GA generation has a mutation to show",
                  testId: "show-mutation",
                },
                {
                  id: "change",
                  label: "Change",
                  disabled: !canChange,
                  hint: canChange
                    ? isDag
                      ? `What evolution grew and changed since unit ${changeFrom}`
                      : `What learning changed since unit ${changeFrom}`
                    : checkpoint !== null
                      ? "This is the first checkpoint: nothing to compare with"
                      : "In a checkpoint replay: what changed since the previous checkpoint",
                  testId: "show-change",
                },
              ]}
            />
          </div>
        )}
        {headerExtra}
      </div>
      {compact ? (
        <>
          {banners}
          {body}
        </>
      ) : (
        // Two columns (redesign step N2): the diagram, and beside it the inspector rail, each
        // scrolling on its own; on a narrow view the rail goes under the diagram.
        <div className="net-body">
          <div className="net-main">
            {banners}
            {body}
          </div>
          {ready && real.trace !== null && (
            <OutputInspector explain={real.explain} network={network} trace={real.trace} atStep={moment?.step ?? null} />
          )}
          {dagReady && real.dagTrace !== null && (
            <DagInspector
              msg={dagNetwork}
              layout={layout}
              trace={real.dagTrace}
              explain={real.dagExplain}
              atStep={moment?.step ?? null}
            />
          )}
        </div>
      )}
    </section>
  );
}
