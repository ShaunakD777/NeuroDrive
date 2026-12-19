import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import type { RunDetail, RunMetrics, RunSummary, ToyCheckpointResponse } from "../../api/generated";
import {
  fetchCheckpoints,
  fetchRunDetail,
  fetchRunMetrics,
  fetchRuns,
  fetchToyCheckpoint,
} from "../../api/rest";
import { Button, Chip, Stat } from "../../components/ui/controls";
import { formatNumber, lossCurve, runsByTask, toyRunSummary } from "./charts";
import { Loading, Missing } from "./Evolution";
import { LossChart } from "./LossChart";
import { PredictionPlot } from "./PredictionPlot";
import { methodLabel, statusKind } from "./runSummary";
import { ToyNetwork } from "./ToyNetwork";
import { ViewQuestion } from "../../components/ViewQuestion";
import { useSelection } from "../../state/selection";

interface RunData {
  runId: string;
  detail: RunDetail;
  metrics: RunMetrics;
  units: number[];
}

/**
 * The toy lab (task 3.8): pick a toy run, see its loss curve, and step through its checkpoints to
 * watch the predictions and the gradient glow change. Runs are made with
 * `uv run python -m neurodrive train --config configs/toy_<line|sine|xor|two_spirals>.yaml`
 * (task 4.6b). Everything shown is
 * computed by the Python server; this page only fetches and draws. Since step X4 it is a dashboard
 * like the other tools: the run summary across the top (runs grouped by task), the sticky
 * checkpoint bar, the loss curve beside the prediction, and the gradient glow under them.
 */
export function ToyLab({ headerExtra }: { headerExtra?: ReactNode }) {
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  // The run is the shared selection's (§8.1, task 12.4), so the guided tour can open a toy run;
  // the selection may hold a driving run (the timeline's), which this page does not show.
  const selectedRun = useSelection((s) => s.runId);
  const runId = selectedRun !== null && runs?.some((r) => r.run_id === selectedRun) ? selectedRun : null;
  const setRunId = (id: string | null) => useSelection.getState().select({ runId: id });
  const [run, setRun] = useState<RunData | null>(null);
  const [index, setIndex] = useState(0);
  const [toy, setToy] = useState<ToyCheckpointResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const cache = useRef(new Map<string, ToyCheckpointResponse>());

  function loadRuns() {
    fetchRuns()
      .then((r) => {
        const toys = r.runs.filter((s) => s.method.startsWith("toy_"));
        if (!mounted.current) return; // the tour may have moved on to another tool meanwhile
        setRuns(toys);
        setError(null); // an earlier request that failed no longer matters
        const current = useSelection.getState().runId;
        if (!(current && toys.some((s) => s.run_id === current))) setRunId(toys[0]?.run_id ?? null);
      })
      .catch((e: Error) => mounted.current && setError(e.message));
  }
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  useEffect(loadRuns, []);

  // A new run: drop the old one at once (so its slider cannot be moved while the new one loads),
  // fetch the new config, metrics and checkpoints, and start at the last checkpoint.
  useEffect(() => {
    setRun(null);
    if (runId === null) return;
    let live = true;
    Promise.all([fetchRunDetail(runId), fetchRunMetrics(runId), fetchCheckpoints(runId)])
      .then(([detail, metrics, list]) => {
        if (!live) return;
        setRun({ runId, detail, metrics, units: list.units });
        setIndex(Math.max(0, list.units.length - 1));
        setError(null);
      })
      .catch((e: Error) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [runId]);

  // The selected checkpoint's toy view (kept while the next one loads, so nothing flickers).
  const unit = run && run.units.length ? run.units[Math.min(index, run.units.length - 1)] : null;
  useEffect(() => {
    if (run === null || unit === null) return;
    const key = `${run.runId}/${unit}`;
    const hit = cache.current.get(key);
    if (hit) {
      setToy(hit);
      return;
    }
    let live = true;
    fetchToyCheckpoint(run.runId, unit)
      .then((t) => {
        cache.current.set(key, t);
        if (live) setToy(t);
      })
      .catch((e: Error) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [run, unit]);

  const curve = useMemo(() => (run ? lossCurve(run.metrics) : { unit: [], loss: [] }), [run]);
  const config = run ? toyRunSummary(run.detail.config as Record<string, unknown>) : undefined;
  const status = run?.detail.meta.status as string | undefined;
  const shown = toy !== null && run !== null && toy.run_id === run.runId ? toy : null;

  const method = runs?.find((r) => r.run_id === runId)?.method;
  const finalLoss = curve.loss.length ? curve.loss[curve.loss.length - 1] : null;
  const at = run && unit !== null ? Math.min(index, run.units.length - 1) : null;

  return (
    <section className="view toylab dash-view" data-testid="toylab">
      <div className="view-header">
        <h2>Toy lab</h2>
        <ViewQuestion view="experiment" />
        {headerExtra}
      </div>

      <div className="dash">
        <section className="dash-head span-12">
          <div className="dash-run">
            <label className="picker">
              <span>Run </span>
              <select
                data-testid="run-pick"
                value={runId ?? ""}
                onChange={(e) => setRunId(e.target.value)}
                disabled={!runs?.length}
              >
                {runsByTask(runs ?? []).map((g) => (
                  <optgroup key={g.task} label={methodLabel(g.task).replaceAll("_", " ")}>
                    {g.runs.map((r) => (
                      <option key={r.run_id} value={r.run_id}>
                        {r.run_id} ({r.status})
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>
            </label>
            {method && <Chip kind="plain">{methodLabel(method).replaceAll("_", " ")}</Chip>}
            {status && <Chip kind={statusKind(status)}>{status}</Chip>}
            {run && config && (
              <span className="dash-settings toy-settings" data-testid="toylab-summary" data-run-id={run.runId}>
                network {config.layerSizes.join("-")} · {config.hiddenActivation} hidden · {config.outputActivation} output ·{" "}
                {config.optimizer}, learning rate {config.learningRate}
                {status === "diverged" && " · diverged: the curve stops at the last finite loss"}
              </span>
            )}
            <Button testId="runs-refresh" icon="reset" variant="ghost" onClick={loadRuns}>
              Refresh list
            </Button>
          </div>
          {run && config && (
            <div className="dash-stats">
              <Stat label="Epochs" value={run.metrics.unit.length} note={status ?? ""} />
              <Stat
                label="Final loss"
                value={finalLoss === null ? "–" : formatNumber(finalLoss)}
                note={finalLoss === null ? "no finite loss" : `after epoch ${curve.unit[curve.unit.length - 1]}`}
              />
              <Stat label="Checkpoints" value={run.units.length} note="saved networks to step through" />
              <Stat label="Network" value={config.layerSizes.join("-")} note="neurons per layer" />
            </div>
          )}
        </section>

        {error && <p className="toylab-error span-12">Could not load: {error}</p>}
        {runs !== null && runs.length === 0 && (
          <div className="panel span-12">
            <Missing testId="toylab-empty">
              No toy runs yet. Train one with <code>uv run python -m neurodrive train --config configs/toy_xor.yaml</code> and
              press Refresh list.
            </Missing>
          </div>
        )}

        {run && unit !== null && at !== null && (
          <section className="dash-bar span-12" data-testid="toylab-bar">
            <div className="dash-gen">
              <span className="eyebrow">Checkpoint</span>
              <span className="dash-gen-value num">{unit}</span>
              <input
                id="checkpoint-slider"
                data-testid="checkpoint-slider"
                type="range"
                aria-label="Checkpoint"
                min={0}
                max={run.units.length - 1}
                step={1}
                value={at}
                onChange={(e) => setIndex(Number(e.target.value))}
              />
              <span className="dash-gen-of" data-testid="checkpoint-label">
                epoch {unit}
                {shown && shown.unit === unit ? ` · loss ${formatNumber(shown.loss)}` : " · loading…"}
              </span>
            </div>
            <p className="dash-hint">
              Checkpoint {at + 1} of {run.units.length}. Move the slider, or click a ring on the loss curve.
            </p>
          </section>
        )}

        {run && (
          <>
            <div className="panel span-7">
              <LossChart
                curve={curve}
                checkpoints={run.units}
                selected={unit}
                onSelect={(u) => setIndex(run.units.indexOf(u))}
              />
            </div>
            <div className="panel span-5">{shown ? <PredictionPlot toy={shown} /> : <Loading what="the prediction" height={300} />}</div>
            <div className="panel span-12">{shown ? <ToyNetwork toy={shown} /> : <Loading what="the gradient glow" height={300} />}</div>
          </>
        )}
      </div>
    </section>
  );
}
