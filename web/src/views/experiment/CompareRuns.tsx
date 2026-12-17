import { useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from "react";

import type { CompareResponse, RunSummary } from "../../api/generated";
import { fetchCompare, fetchRunDetail, fetchRuns } from "../../api/rest";
import { Button, Segmented } from "../../components/ui/controls";
import { Icon } from "../../components/ui/Icon";
import { CompareChart } from "./CompareChart";
import {
  MAX_GROUPS,
  colorSlots,
  formatNumber,
  groupRuns,
  groupsByMethod,
  hasLoss,
  matchesQuery,
  optimizerLabel,
  shortName,
  taskOf,
} from "./charts";
import { RunList } from "./RunList";
import { methodLabel } from "./runSummary";
import { ViewQuestion } from "../../components/ViewQuestion";

type Metric = "loss" | "val_loss";
const METRICS: { id: Metric; label: string }[] = [
  { id: "loss", label: "training loss" },
  { id: "val_loss", label: "validation loss" },
];

// The run list, kept for the session (step X3): switching tools shows the last list at once while
// a fresh one is fetched. About 360 run folders take one request of about 0.05 s.
let cachedRuns: RunSummary[] | null = null;

// Each group's optimiser and rate for the legend (limitation L4.7), by the run it was read from:
// a run's config never changes, so it is fetched once per session.
const settingsOf = new Map<string, Promise<string | null>>();
function runSettings(runId: string): Promise<string | null> {
  let answer = settingsOf.get(runId);
  if (answer === undefined) {
    answer = fetchRunDetail(runId)
      .then((detail) => optimizerLabel(detail.config))
      .catch(() => null); // no label is better than no chart
    settingsOf.set(runId, answer);
  }
  return answer;
}

/**
 * "Compare runs" (task 4.7b, ADR-033; a dashboard since step X3): tick runs or whole sweeps of one
 * task, and see their learning curves overlaid as median lines inside IQR bands, with a table of
 * final values. The list holds only runs with a loss, under their method, with a search box. The
 * server groups the runs and computes every statistic (`GET /api/runs/compare`); this page
 * fetches and draws.
 */
export function CompareRuns({ headerExtra }: { headerExtra?: ReactNode }) {
  const [runs, setRuns] = useState<RunSummary[] | null>(cachedRuns);
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set());
  const [metric, setMetric] = useState<Metric>("loss");
  const [query, setQuery] = useState("");
  const [data, setData] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [settings, setSettings] = useState<Record<string, string | null>>({});
  const slotMemory = useRef<Record<string, number>>({});

  const lossRuns = useMemo(() => (runs ?? []).filter((r) => hasLoss(r.method)), [runs]);
  const others = (runs ?? []).length - lossRuns.length;
  const groups = useMemo(() => groupRuns(lossRuns), [lossRuns]);
  const shown = useMemo(() => groupsByMethod(groups.filter((g) => matchesQuery(g, query))), [groups, query]);
  const groupOf = useMemo(() => {
    const map = new Map<string, string>();
    for (const g of groups) for (const r of g.runs) map.set(r.run_id, g.groupId);
    return map;
  }, [groups]);
  const methodOf = useMemo(() => new Map(lossRuns.map((r) => [r.run_id, r.method])), [lossRuns]);

  function loadRuns() {
    setError(null);
    fetchRuns()
      .then((list) => {
        cachedRuns = list.runs;
        setRuns(list.runs);
      })
      .catch((e: Error) => setError(e.message));
  }
  useEffect(loadRuns, []);

  // The task of the ticked runs: one task per chart.
  const firstTicked = [...selected].find((id) => methodOf.has(id));
  const task = firstTicked !== undefined ? taskOf(methodOf.get(firstTicked)!) : null;

  // The groups with at least one ticked run, in list order, and their colour slots.
  const activeGroups = groups.filter((g) => g.runs.some((r) => selected.has(r.run_id))).map((g) => g.groupId);
  const slots = colorSlots(activeGroups, slotMemory.current) ?? {};
  useEffect(() => {
    slotMemory.current = { ...slotMemory.current, ...slots };
  });

  function toggle(runIds: string[], on: boolean) {
    setNotice(null);
    const method = methodOf.get(runIds[0]);
    // A group of another task starts a new comparison: a loss chart holds one task's losses.
    const fresh = on && task !== null && method !== undefined && taskOf(method) !== task;
    const next = new Set(fresh ? [] : selected);
    for (const id of runIds) {
      if (on) next.add(id);
      else next.delete(id);
    }
    const groupCount = new Set([...next].map((id) => groupOf.get(id) ?? id)).size;
    if (groupCount > MAX_GROUPS) {
      setNotice(`At most ${MAX_GROUPS} groups can be compared at once (one colour each). Untick one first.`);
      return;
    }
    if (fresh)
      setNotice(
        `${methodLabel(method!)} is another task than ${methodLabel(task!)}: a new comparison started, because one chart holds one task's loss.`,
      );
    setSelected(next);
  }

  // Ask the server whenever the ticked runs or the metric change; ignore answers that arrive late.
  useEffect(() => {
    const ids = [...selected];
    if (ids.length === 0) {
      setData(null);
      setLoading(false);
      return;
    }
    let live = true;
    setLoading(true);
    fetchCompare(ids, metric)
      .then((answer) => {
        if (!live) return;
        setData(answer);
        setError(null);
        setLoading(false);
      })
      .catch((e: Error) => {
        if (!live) return;
        setError(e.message);
        setLoading(false);
      });
    return () => {
      live = false;
    };
  }, [selected, metric]);

  // The legend's optimiser and rate of each group drawn, read from its first run's config.
  useEffect(() => {
    if (data === null) return;
    let live = true;
    for (const g of data.groups) {
      if (g.run_ids.length === 0) continue;
      runSettings(g.run_ids[0]).then((label) => {
        if (live) setSettings((now) => (now[g.group_id] === label ? now : { ...now, [g.group_id]: label }));
      });
    }
    return () => {
      live = false;
    };
  }, [data]);

  // Label what is drawn, which is the metric of the last answer: right after a switch the old
  // answer is still on screen until the new one arrives (Study S3 found it mislabelled).
  const metricLabel = METRICS.find((m) => m.id === (data?.metric ?? metric))!.label;
  const show = (v: number | null) => (v === null ? "∞ (diverged)" : formatNumber(v));

  return (
    <section className="view toylab dash-view" data-testid="compare">
      <div className="view-header">
        <h2>Compare runs</h2>
        <ViewQuestion view="experiment" />
        {headerExtra}
      </div>

      <div className="dash">
        <section className="panel span-12 compare-note" data-testid="compare-exam-note">
          <Icon name="flag" />
          <span>
            <b>Every method on the Driving Exam</b> is in the Compare methods tool (task 8.1): there the server gathers every
            seed&apos;s exam and summarises it. This tool compares the runs of one task on their own loss.
          </span>
        </section>

        <section className="panel span-3 compare-list">
          <header className="panel-head">
            <div className="panel-titles">
              <h3 className="panel-title">Runs to compare</h3>
              <span className="figure-note">One task and one objective at a time.</span>
            </div>
          </header>
          <input
            className="input search"
            type="search"
            placeholder="Search runs, tags, sweeps"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label="Search runs"
            data-testid="run-search"
          />
          <Segmented label="Metric" value={metric} onChange={setMetric} options={METRICS} />
          <div className="compare-list-actions">
            <Button testId="compare-refresh" icon="reset" variant="ghost" onClick={loadRuns}>
              Refresh list
            </Button>
            {selected.size > 0 && (
              <Button variant="ghost" icon="cross" onClick={() => setSelected(new Set())}>
                Clear
              </Button>
            )}
          </div>
          {runs === null ? (
            <div className="skeleton-block">Loading the run folders…</div>
          ) : (
            <RunList
              methods={shown}
              selected={selected}
              slots={slots}
              task={task}
              onToggle={toggle}
              empty={
                lossRuns.length === 0
                  ? "No run with a loss yet."
                  : `No run, tag or sweep matches “${query.trim()}”.`
              }
            />
          )}
          {others > 0 && (
            <p className="figure-note" data-testid="compare-others">
              {others} run{others === 1 ? "" : "s"} of methods without a loss (random search, GA, baselines) {others === 1 ? "is" : "are"} not
              listed: they meet the others on the Driving Exam.
            </p>
          )}
        </section>

        <section className="panel span-9 compare-main">
          {(loading || error || notice) && (
            <div className="compare-status">
              {loading && (
                <span className="camera-note" data-testid="compare-loading">
                  Loading…
                </span>
              )}
              {error && <p className="toylab-error">Could not load: {error}</p>}
              {notice && (
                <p className="hint" data-testid="compare-notice">
                  {notice}
                </p>
              )}
            </div>
          )}
          {runs !== null && runs.length === 0 && (
            <div className="empty">
              <span>
                No runs yet. Make a sweep with{" "}
                <code>uv run python -m neurodrive sweep --config configs/toy_sine.yaml --seeds 0-4</code> and press Refresh
                list.
              </span>
            </div>
          )}
          {data === null ? (
            runs !== null &&
            runs.length > 0 && (
              <div className="empty compare-empty">
                <b>Nothing ticked</b>
                <span>Tick a sweep or a run in the list to overlay their curves.</span>
              </div>
            )
          ) : (
            <>
              {data.groups.length > 0 && <CompareChart data={data} slots={slots} metricLabel={metricLabel} settings={settings} />}
              {data.skipped.length > 0 && (
                <p className="hint" data-testid="compare-skipped">
                  {data.skipped.length} ticked run
                  {data.skipped.length === 1 ? " has" : "s have"} no {metricLabel} (no validation set):{" "}
                  {data.skipped.map(shortName).join(", ")}. Validation loss exists only for runs that hold examples back
                  (<code>training.val_fraction</code> above 0 in the config). Try{" "}
                  <code>uv run python -m neurodrive sweep --config configs/toy_sine_val.yaml --seeds 0-4</code> and press
                  Refresh list.
                </p>
              )}
              {data.groups.length > 0 && (
                <table className="table compare-final" data-testid="compare-table">
                  <caption>Final {metricLabel} per group (a diverged run counts as ∞)</caption>
                  <thead>
                    <tr>
                      <th scope="col">Group</th>
                      <th scope="col" className="r">
                        Runs
                      </th>
                      <th scope="col" className="r">
                        Median
                      </th>
                      <th scope="col" className="r">
                        IQR (Q1 to Q3)
                      </th>
                      <th scope="col" className="r">
                        Diverged
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.groups.map((g) => (
                      <tr
                        key={g.group_id}
                        data-testid="compare-row"
                        data-group-id={g.group_id}
                        style={{ "--series": `var(--series-${(slots[g.group_id] ?? 0) + 1})` } as CSSProperties}
                      >
                        <td>
                          <span className="compare-final-name" title={g.group_id}>
                            <span className="cmp-swatch" />
                            {shortName(g.group_id)}
                          </span>
                        </td>
                        <td className="r num">{g.run_ids.length}</td>
                        <td className="r num" data-testid="compare-final-median">
                          {show(g.final_median)}
                        </td>
                        <td className="r num">
                          {show(g.final_q1)} to {show(g.final_q3)}
                        </td>
                        <td className="r num">{g.n_diverged}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </>
          )}
        </section>
      </div>
    </section>
  );
}
