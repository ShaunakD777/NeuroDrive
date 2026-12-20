import { useEffect, useState, type FormEvent, type ReactNode } from "react";

import type { ConfigInfo, LaunchRequest, RunStatusMessage } from "../../api/generated";
import { fetchConfigs, launchRun, stopRun } from "../../api/rest";
import { Button, Chip, Field, Select, Stat, type ChipKind } from "../../components/ui/controls";
import { useRunsSocket } from "../../state/runsSocket";
import {
  defaultMetric,
  plottableKeys,
  runsNewestFirst,
  seedFields,
  series,
  statusLabel,
  wasKilled,
} from "../../state/runsWatch";
import { formatNumber, progressShare, shortName } from "./charts";
import { LiveChart } from "./LiveChart";
import { Figure } from "./Plot";
import { isRlMethod, methodLabel, percent } from "./runSummary";
import { ViewQuestion } from "../../components/ViewQuestion";

/** A whole number typed into a field, or null when the field is empty (keep the file's value). */
function wholeOrNull(text: string): number | null {
  return text.trim() === "" ? null : Number(text);
}

/** Whether a run is training right now (a killed process still reads "running" in its folder). */
const isLive = (r: RunStatusMessage) => r.status === "running" && !wasKilled(r);

/** The status chip of a run card: live while it trains, then by how it ended. */
function chipKind(r: RunStatusMessage): ChipKind {
  if (r.status === "running") return wasKilled(r) ? "bad" : r.stop_requested ? "warn" : "run";
  if (r.stop_reason === "stopped") return "idle";
  if (r.status === "completed") return "ok";
  return "bad";
}

/**
 * The Training tab (task 5.8, ADR-041; a dashboard since step X3): start a run from a config in
 * `configs/` with the overrides `nd train` knows, watch its chart grow while it trains, read each
 * exam card's headline as it appears, and stop it. Each run is a card with a progress bar
 * p = min(1, units done / budget); the watched run's chart shades the units still to come and
 * pulses its last point. The server starts the training as a separate process and reports what
 * it writes over `/ws/runs`; this page sends commands and draws what it is told.
 */
export function TrainingRuns({ headerExtra }: { headerExtra?: ReactNode }) {
  const [configs, setConfigs] = useState<ConfigInfo[] | null>(null);
  const [configName, setConfigName] = useState("");
  const [seed, setSeed] = useState("");
  const [tag, setTag] = useState("");
  const [length, setLength] = useState("");
  const [launching, setLaunching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [metric, setMetric] = useState<string | null>(null);
  // The run whose chart and exams are shown; every run's status and its history arrive over
  // /ws/runs (task S0: one hook, shared with the Timeline).
  const [watched, setWatched] = useState<string | null>(null);
  const { watch, status: connection } = useRunsSocket(watched);

  useEffect(() => {
    fetchConfigs()
      .then((list) => {
        setConfigs(list.configs);
        const first = list.configs.find((c) => c.name === "random_search.yaml") ?? list.configs[0];
        if (first) setConfigName(first.name);
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  function show(runId: string) {
    setWatched(runId);
    setMetric(null);
  }

  const runs = runsNewestFirst(watch);
  // Until a run is picked, watch the newest one that is training (if any).
  useEffect(() => {
    if (watched !== null) return;
    const training = runs.find(isLive);
    if (training) setWatched(training.run_id);
  }, [watched, runs]);

  const config = configs?.find((c) => c.name === configName) ?? null;
  const lengthLabel =
    config?.length_field === "epochs"
      ? "Epochs"
      : config?.method === "ga" || config?.method === "es" || config?.method === "neat"
        ? "Generations"
        : config !== null && isRlMethod(config.method)
          ? "Updates"
          : "Units";

  function onLaunch(event: FormEvent) {
    event.preventDefault();
    if (config === null) return;
    const n = wholeOrNull(length);
    const request: LaunchRequest = {
      config: config.name,
      ...seedFields(seed),
      tag: tag.trim() === "" ? null : tag.trim(),
      epochs: config.length_field === "epochs" ? n : null,
      units: config.length_field === "units" ? n : null,
    };
    setLaunching(true);
    setError(null);
    launchRun(request)
      .then((answer) => show(answer.run_id))
      .catch((e: Error) => setError(e.message))
      .finally(() => setLaunching(false));
  }

  function onStop(runId: string) {
    setError(null);
    stopRun(runId).catch((e: Error) => setError(e.message));
  }

  const current = watch.watched !== null ? (watch.runs[watch.watched] ?? null) : null;
  const keys = plottableKeys(watch.records);
  const shown = metric !== null && keys.includes(metric) ? metric : defaultMetric(keys);
  const drawn = shown !== null ? series(watch.records, shown) : { unit: [], value: [] };
  const lastValue = drawn.value.length ? drawn.value[drawn.value.length - 1] : null;
  const newestExam = watch.exams.length ? watch.exams[watch.exams.length - 1] : null;

  return (
    <section className="view toylab dash-view" data-testid="training">
      <div className="view-header">
        <h2>Training</h2>
        <ViewQuestion view="experiment" />
        {headerExtra}
      </div>

      <div className="dash">
        <section className="panel span-4 training-side">
          <header className="panel-head">
            <div className="panel-titles">
              <h3 className="panel-title">Start a training run</h3>
              <span className="figure-note">
                Runs as its own process: it keeps going if the server stops. At most 4 at once.
              </span>
            </div>
          </header>
          <form className="launch" onSubmit={onLaunch} data-testid="launch-form">
            <Field label="Config">
              <Select
                value={configName}
                options={(configs ?? []).map((c) => ({ value: c.name, label: c.name }))}
                onChange={setConfigName}
                disabled={!configs?.length}
                label="Config"
                testId="launch-config"
              />
            </Field>
            <Field label="Seeds">
              <input
                className="input"
                type="text"
                value={seed}
                pattern=" *\d+( *- *\d+)?( *, *\d+( *- *\d+)?)* *"
                title="One seed (3), or a sweep of several, trained one after another (0-4 or 0,2,7)"
                placeholder={config ? String(config.seed) : ""}
                onChange={(e) => setSeed(e.target.value)}
                data-testid="launch-seed"
              />
            </Field>
            <Field label="Tag">
              <input
                className="input input-wide"
                type="text"
                value={tag}
                placeholder={config?.tag ?? ""}
                pattern="[A-Za-z0-9_\-]+"
                onChange={(e) => setTag(e.target.value)}
                data-testid="launch-tag"
              />
            </Field>
            <Field label={lengthLabel}>
              <input
                className="input"
                type="number"
                min={1}
                step={1}
                value={length}
                placeholder={config?.length != null ? String(config.length) : ""}
                onChange={(e) => setLength(e.target.value)}
                data-testid="launch-length"
              />
            </Field>
            <button
              type="submit"
              className="btn btn-primary launch-start"
              disabled={config === null || launching || connection !== "connected"}
              data-testid="launch-start"
            >
              {launching ? "Starting…" : "Start training"}
            </button>
          </form>
          <p className="figure-note launch-command">
            The server runs{" "}
            <code>
              nd {seedFields(seed).seeds === null ? "train" : "sweep"} --config configs/{configName || "<config>"}
            </code>{" "}
            with these overrides (empty fields keep the file&apos;s values). Several seeds, such as 0-4, train one
            after another and take one of the 4 places. Runs started in a terminal appear here as well.
          </p>
          {connection !== "connected" && (
            <p className="camera-note" data-testid="runs-connection">
              {connection === "connecting" ? "Connecting to the server…" : "Server not reachable; retrying…"}
            </p>
          )}
          {error && (
            <p className="toylab-error" role="alert" data-testid="launch-error">
              {error}
            </p>
          )}

          <h4 className="eyebrow runcards-head">Runs</h4>
          <ul className="runcards" data-testid="training-runs">
            {runs.length === 0 && (
              <li className="runcards-none">
                No run is training. Choose a config and press Start training; runs that train now, and the latest runs
                started here, are listed. Every finished run is in the Timeline.
              </li>
            )}
            {runs.map((r) => {
              const canStop = isLive(r) && !r.stop_requested;
              const share = progressShare(r.units_done, r.budget_units);
              return (
                <li
                  key={r.run_id}
                  className="runcard"
                  data-testid="training-run"
                  data-run-id={r.run_id}
                  data-status={r.status}
                  data-selected={r.run_id === watch.watched}
                >
                  <div className="runcard-main">
                    <button type="button" className="runcard-name" onClick={() => show(r.run_id)} title={r.run_id}>
                      {shortName(r.run_id)}
                    </button>
                    <span className="runcard-status" data-testid="training-run-status">
                      <Chip kind={chipKind(r)}>{wasKilled(r) ? "killed" : statusLabel(r)}</Chip>
                    </span>
                  </div>
                  {share !== null && (
                    <div
                      className="progress"
                      role="progressbar"
                      aria-label={`${shortName(r.run_id)} progress`}
                      aria-valuenow={r.units_done}
                      aria-valuemin={0}
                      aria-valuemax={r.budget_units ?? undefined}
                    >
                      <span style={{ width: `${share * 100}%` }} data-live={isLive(r)} />
                    </div>
                  )}
                  <div className="runcard-main">
                    <span className="runcard-meta">
                      {methodLabel(r.method)} ·{" "}
                      <span className="num" data-testid="training-run-units">
                        {r.units_done}
                        {r.budget_units !== null ? ` / ${r.budget_units}` : ""} units
                      </span>
                      {wasKilled(r) && " · nd resume can continue it"}
                    </span>
                    {canStop && (
                      <Button
                        variant="ghost"
                        icon="pause"
                        onClick={() => onStop(r.run_id)}
                        title={
                          r.sweep === null
                            ? "Finish the current unit, examine it, then stop"
                            : "Finish the current unit, examine it, then stop; the sweep's later seeds are not trained"
                        }
                        testId="training-stop"
                      >
                        Stop
                      </Button>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
        </section>

        <section className="panel span-8 training-main">
          {watch.watched === null ? (
            <div className="empty training-empty">
              <b>No run chosen</b>
              <span>Start a run, or pick one on the left, to watch it train.</span>
            </div>
          ) : (
            <>
              <header className="panel-head">
                <div className="panel-titles">
                  <span className="eyebrow">Watching</span>
                  <h3 className="panel-title training-watched" data-testid="watched-run">
                    <strong>{watch.watched}</strong>
                    {current && <span className="training-watched-status"> · {statusLabel(current)}</span>}
                  </h3>
                </div>
                {keys.length > 1 && shown !== null && (
                  <div className="panel-actions">
                    <Field label="Metric">
                      <Select
                        value={shown}
                        options={keys.map((k) => ({ value: k, label: k.replaceAll("_", " ") }))}
                        onChange={setMetric}
                        label="Metric"
                        testId="live-metric"
                      />
                    </Field>
                  </div>
                )}
              </header>
              <div className="dash-stats training-stats">
                <Stat
                  label="Unit"
                  value={current?.units_done ?? drawn.unit.length}
                  unit={current?.budget_units ? `of ${current.budget_units}` : undefined}
                  note={
                    current?.budget_units
                      ? `${percent(progressShare(current.units_done, current.budget_units) ?? 0)} of the budget`
                      : "no budget known"
                  }
                />
                <Stat
                  label={shown === null ? "Metric" : shown.replaceAll("_", " ")}
                  value={lastValue === null ? "–" : formatNumber(lastValue)}
                  note={lastValue === null ? "no metrics line yet" : `after unit ${drawn.unit[drawn.unit.length - 1]}`}
                />
                <Stat label="Checkpoints" value={watch.checkpoints.length} note="saved so far" />
                <Stat
                  label="Exams"
                  value={watch.exams.length}
                  note={newestExam === null ? "none yet" : `held-out finish ${percent(newestExam.heldout.completion_rate)}`}
                />
              </div>
              {shown === null ? (
                <div className="empty" data-testid="live-waiting">
                  <span className="skeleton-block training-waiting">Waiting for the first unit…</span>
                  <span>The chart starts when the run writes its first line of metrics.</span>
                </div>
              ) : (
                <LiveChart
                  unit={drawn.unit}
                  value={drawn.value}
                  metric={shown}
                  budgetUnits={current?.budget_units ?? null}
                  examUnits={watch.exams.map((e) => e.unit)}
                  latest={current !== null && isLive(current) ? "pulse" : "still"}
                />
              )}
              <Figure
                title="Driving Exam at each examined checkpoint"
                note="Training track, and the held-out tracks pooled. The Timeline shows each card in full."
                objective="exam"
              >
                {watch.exams.length === 0 ? (
                  <p className="figure-note">No checkpoint of this run has been examined yet.</p>
                ) : (
                  <div className="training-exams">
                    <table className="table" data-testid="exam-table">
                      <thead>
                        <tr>
                          <th scope="col" className="r">
                            Unit
                          </th>
                          <th scope="col" className="r">
                            Training: finished
                          </th>
                          <th scope="col" className="r">
                            crashed
                          </th>
                          <th scope="col" className="r">
                            median progress
                          </th>
                          <th scope="col" className="r">
                            Held-out: finished
                          </th>
                          <th scope="col" className="r">
                            crashed
                          </th>
                          <th scope="col" className="r">
                            median progress
                          </th>
                        </tr>
                      </thead>
                      <tbody>
                        {watch.exams.map((e) => (
                          <tr key={e.unit} data-testid="exam-row" data-unit={e.unit}>
                            <td className="r num">{e.unit}</td>
                            <td className="r num">{percent(e.training.completion_rate)}</td>
                            <td className="r num">{percent(e.training.crash_rate)}</td>
                            <td className="r num">{formatNumber(e.training.progress_frac_median)}</td>
                            <td className="r num">{percent(e.heldout.completion_rate)}</td>
                            <td className="r num">{percent(e.heldout.crash_rate)}</td>
                            <td className="r num">{formatNumber(e.heldout.progress_frac_median)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </Figure>
            </>
          )}
        </section>
      </div>
    </section>
  );
}
