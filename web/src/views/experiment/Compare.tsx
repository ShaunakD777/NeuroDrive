import { Fragment, useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from "react";

import type { MethodCompareGroup, MethodCompareResponse, RunSummary } from "../../api/generated";
import { fetchMethodCompare, fetchRuns } from "../../api/rest";
import { ViewQuestion } from "../../components/ViewQuestion";
import { Button, Field, Segmented, Select } from "../../components/ui/controls";
import { Icon } from "../../components/ui/Icon";
import { MAX_GROUPS, colorSlots, groupRuns, groupsByMethod, listName, matchesQuery, shortName } from "./charts";
import {
  BUDGETS,
  BUDGET_COLUMNS,
  EXAM_METRICS,
  GROUPINGS,
  MAX_COMPARE_RUNS,
  SCHEDULES,
  SELECTIONS,
  STAGES,
  armKey,
  armName,
  budgetCell,
  chancesNote,
  differenceOf,
  formatDifference,
  formatInterval,
  isArmGroup,
  noisyNote,
  runsOfStudy,
  studiesOf,
  curveNote,
  defaultBaselines,
  firstStageCells,
  firstStageLabel,
  formatBudget,
  formatShare,
  isBaseline,
  nativeTitle,
  selectionCell,
  selectionPhrase,
  selectionStepsNote,
  takesExam,
  unitName,
  type Budget,
  type BudgetCell,
  type ExamMetric,
  type Grouping,
  type Schedule,
  type Selection,
  type Stages,
} from "./compareMethods";
import { ExamStrip } from "./ExamStrip";
import { MethodChart, type ChartSeries } from "./MethodChart";
import { RunList } from "./RunList";
import { methodLabel } from "./runSummary";

// The run list, kept for the session like Compare runs' (step X3).
let cachedRuns: RunSummary[] | null = null;

const seriesStyle = (slot: number | undefined) =>
  (slot === undefined ? {} : { "--series": `var(--series-${slot + 1})` }) as CSSProperties;

/** A group's name under its method: a study arm's `S7b · s7b-ga`, else the sweep or run id
 * without its time stamp and method. */
function groupName(g: MethodCompareGroup): string {
  return isArmGroup(g.group_id) ? armName(g.group_id) : listName(g.group_id, g.method);
}

/**
 * "Compare methods" (task 8.1, ADR-069): runs of any driving method, and the baselines, side by
 * side on the Driving Exam, the one yardstick they share. Tick sweeps in the list; the server
 * (`POST /api/compare`) gathers every seed's exam cards and budgets and returns the table (each
 * run's last checkpoint, the one chosen on the training track or on the validation roads), the step-hold curves of one
 * exam number against one budget currency, and each method's own metric for its own panels. Loss
 * and fitness never share an axis with each other or with the exam.
 */
export function Compare({ headerExtra }: { headerExtra?: ReactNode }) {
  const [runs, setRuns] = useState<RunSummary[] | null>(cachedRuns);
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set());
  const [metric, setMetric] = useState<ExamMetric>("heldout_progress");
  const [budget, setBudget] = useState<Budget>("env_steps");
  const [selection, setSelection] = useState<Selection>("last");
  const [schedule, setSchedule] = useState<Schedule>("all");
  const [groupBy, setGroupBy] = useState<Grouping>("sweep");
  const [stages, setStages] = useState<Stages>("both");
  const [reference, setReference] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [data, setData] = useState<MethodCompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const slotMemory = useRef<Record<string, number>>({});
  const baselinesTicked = useRef(false);

  const examRuns = useMemo(() => (runs ?? []).filter((r) => takesExam(r.method)), [runs]);
  const studies = useMemo(() => studiesOf(examRuns), [examRuns]);
  const others = (runs ?? []).length - examRuns.length;
  const groups = useMemo(() => groupRuns(examRuns), [examRuns]);
  const shown = useMemo(() => groupsByMethod(groups.filter((g) => matchesQuery(g, query))), [groups, query]);
  const groupOf = useMemo(() => {
    const map = new Map<string, { id: string; method: string }>();
    for (const g of groups) for (const r of g.runs) map.set(r.run_id, { id: g.groupId, method: r.method });
    return map;
  }, [groups]);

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

  // The protocol shows the baselines always: tick the newest of each kind once, when the list
  // first arrives (they can be unticked).
  useEffect(() => {
    if (baselinesTicked.current || groups.length === 0) return;
    baselinesTicked.current = true;
    const ids = defaultBaselines(groups);
    if (ids.length > 0) setSelected((now) => new Set([...now, ...ids]));
  }, [groups]);

  // Colour slots for the learning groups (baselines are dashed reference lines, not series).
  const activeGroups = groups
    .filter((g) => !isBaseline(g.runs[0]?.method ?? "") && g.runs.some((r) => selected.has(r.run_id)))
    .map((g) => g.groupId);
  const slots = colorSlots(activeGroups, slotMemory.current) ?? {};
  useEffect(() => {
    slotMemory.current = { ...slotMemory.current, ...slots };
  });

  // Tick every run of a study, grouped by arm (limitation L8.3); the ticked runs are replaced.
  function tickStudy(study: string) {
    setNotice(null);
    if (!study) return;
    const ids = runsOfStudy(examRuns, study);
    const arms = new Set(examRuns.filter((r) => ids.includes(r.run_id) && !isBaseline(r.method)).map((r) => armKey(r)));
    if (ids.length > MAX_COMPARE_RUNS) {
      setNotice(`Study ${study} has ${ids.length} runs; at most ${MAX_COMPARE_RUNS} can be compared at once. Tick its sweeps instead.`);
      return;
    }
    if (arms.size > MAX_GROUPS) {
      setNotice(`Study ${study} has ${arms.size} arms; at most ${MAX_GROUPS} groups of learners can be compared at once. Tick its sweeps instead.`);
      return;
    }
    setGroupBy("arm");
    setSelected(new Set(ids));
  }

  function toggle(runIds: string[], on: boolean) {
    setNotice(null);
    const next = new Set(selected);
    for (const id of runIds) {
      if (on) next.add(id);
      else next.delete(id);
    }
    const learning = new Set(
      [...next].map((id) => groupOf.get(id)).filter((g) => g && !isBaseline(g.method)).map((g) => g!.id),
    );
    if (learning.size > MAX_GROUPS) {
      setNotice(`At most ${MAX_GROUPS} groups of learners can be compared at once (one colour each). Untick one first.`);
      return;
    }
    setSelected(next);
  }

  useEffect(() => {
    const ids = [...selected];
    if (ids.length === 0) {
      setData(null);
      setLoading(false);
      return;
    }
    let live = true;
    setLoading(true);
    fetchMethodCompare({ run_ids: ids, metric, budget, selection, schedule, group_by: groupBy, reference, stages })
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
  }, [selected, metric, budget, selection, schedule, groupBy, reference, stages]);

  // A reference belongs to one set of groups: forget it when the groups change.
  useEffect(() => setReference(null), [selected, groupBy]);

  // Label what is drawn: the choices of the last answer, not of the controls (Study S3's lesson).
  const shownMetric = EXAM_METRICS.find((m) => m.id === (data?.metric ?? metric))!;
  const shownBudget = BUDGETS.find((b) => b.id === (data?.budget ?? budget))!;
  const learners = data?.groups.filter((g) => !g.baseline) ?? [];
  const baselines = data?.groups.filter((g) => g.baseline) ?? [];
  // Study arms are the server's groups, not the list's: give them their own colour slots.
  const groupSlots =
    data?.group_by === "arm" ? (colorSlots(learners.map((g) => g.group_id), slotMemory.current) ?? {}) : slots;
  const examSeries: ChartSeries[] = learners
    .filter((g) => g.curve_x.length > 0)
    .map((g) => ({
      id: g.group_id,
      slot: groupSlots[g.group_id] ?? 0,
      label: `${methodLabel(g.method)} · ${groupName(g)}`,
      x: g.curve_x,
      median: g.curve_median,
      q1: g.curve_q1,
      q3: g.curve_q3,
    }));
  const references = baselines.map((g) => ({
    id: g.group_id,
    label: `${methodLabel(g.method)}${g.run_ids.length > 1 ? ` (median of ${g.run_ids.length})` : ""}`,
    value: g.table[data!.metric].median,
  }));
  const notes = learners.map((g) => ({ g, note: curveNote(g, data!.budget) })).filter((n) => n.note !== null);

  return (
    <section className="view toylab dash-view" data-testid="compare-methods">
      <div className="view-header">
        <h2>Compare methods</h2>
        <ViewQuestion view="experiment" />
        {headerExtra}
      </div>

      <div className="dash">
        <section className="panel span-12 compare-note" data-testid="compare-methods-note">
          <Icon name="flag" />
          <span>
            <b>The Driving Exam is the only yardstick across methods.</b> Every network drives the same 10 starts on the
            training loop and 40 on held-out tracks. Loss, fitness and return are each method&apos;s own objective, so they stay in
            their own panels below. Budgets differ too: switch the currency to see what each method spent.
          </span>
        </section>

        <section className="panel span-3 compare-list">
          <header className="panel-head">
            <div className="panel-titles">
              <h3 className="panel-title">Runs to compare</h3>
              <span className="figure-note">Any driving method; the newest baselines are ticked.</span>
            </div>
          </header>
          <input
            className="input search"
            type="search"
            placeholder="Search runs, tags, sweeps"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label="Search runs"
            data-testid="method-run-search"
          />
          {studies.length > 0 && (
            <Select
              label="Tick a study"
              testId="method-study"
              value=""
              onChange={tickStudy}
              options={[
                { value: "", label: "Tick a study…" },
                ...studies.map((st) => ({
                  value: st.study,
                  label: `${st.study} (${st.runs} run${st.runs === 1 ? "" : "s"}, ${st.arms} arm${st.arms === 1 ? "" : "s"})`,
                })),
              ]}
            />
          )}
          <div className="compare-list-actions">
            <Button testId="method-refresh" icon="reset" variant="ghost" onClick={loadRuns}>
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
              task={null}
              onToggle={toggle}
              empty={examRuns.length === 0 ? "No driving run yet." : `No run, tag or sweep matches “${query.trim()}”.`}
            />
          )}
          {others > 0 && (
            <p className="figure-note" data-testid="method-others">
              {others} toy run{others === 1 ? "" : "s"} not listed: toy tasks take no Driving Exam (see Compare runs).
            </p>
          )}
        </section>

        <section className="panel span-9 compare-main mc-main">
          <div className="mc-controls">
            <Field label="Table: checkpoint of each run">
              <Segmented
                label="Checkpoint of each run"
                value={selection}
                onChange={setSelection}
                options={SELECTIONS.map((s) => ({ id: s.id, label: s.label, hint: s.hint, testId: `method-selection-${s.id}` }))}
              />
            </Field>
            <Field label="Table: chances of each run">
              <Segmented
                label="Chances of each run"
                value={schedule}
                onChange={setSchedule}
                options={SCHEDULES.map((s) => ({ id: s.id, label: s.label, hint: s.hint, testId: `method-schedule-${s.id}` }))}
              />
            </Field>
            <Field label="Groups">
              <Segmented
                label="Groups"
                value={groupBy}
                onChange={setGroupBy}
                options={GROUPINGS.map((g) => ({ id: g.id, label: g.label, hint: g.hint, testId: `method-group-${g.id}` }))}
              />
            </Field>
            {data !== null && data.groups.length > 1 && (
              <Field label="Differences from">
                <Select
                  label="Differences from"
                  testId="method-difference-reference"
                  value={data.reference ?? ""}
                  onChange={(v) => setReference(v || null)}
                  options={data.groups.map((g) => ({ value: g.group_id, label: `${methodLabel(g.method)} · ${groupName(g)}` }))}
                />
              </Field>
            )}
            <Field label="Budgets: a hybrid's cost">
              <Segmented
                label="A hybrid's cost"
                value={stages}
                onChange={setStages}
                options={STAGES.map((s) => ({ id: s.id, label: s.label, hint: s.hint, testId: `method-stages-${s.id}` }))}
              />
            </Field>
            <Field label="Chart: exam number">
              <Select
                label="Exam number"
                testId="method-metric"
                value={metric}
                onChange={setMetric}
                options={EXAM_METRICS.map((m) => ({ value: m.id, label: m.label }))}
              />
            </Field>
            <Field label="Chart: budget on the x-axis">
              <Select
                label="Budget currency"
                testId="method-budget"
                value={budget}
                onChange={setBudget}
                options={BUDGETS.map((b) => ({ value: b.id, label: b.label }))}
              />
            </Field>
          </div>

          {(loading || error || notice) && (
            <div className="compare-status">
              {loading && (
                <span className="camera-note" data-testid="method-loading">
                  Loading…
                </span>
              )}
              {error && <p className="toylab-error">Could not compare: {error}</p>}
              {notice && (
                <p className="hint" data-testid="method-notice">
                  {notice}
                </p>
              )}
            </div>
          )}

          {data === null ? (
            runs !== null && (
              <div className="empty compare-empty">
                <b>Nothing ticked</b>
                <span>Tick sweeps of two or more methods in the list to set them side by side on the exam.</span>
              </div>
            )
          ) : (
            <>
              <ExamStrip
                groups={data.groups}
                metric={data.metric}
                metricLabel={shownMetric.label}
                selectionLabel={selectionPhrase(data.selection)}
                slots={groupSlots}
                nameOf={groupName}
              />
              <div className="mc-table-wrap">
                <table className="table compare-final mc-table" data-testid="method-table">
                  <caption>
                    Driving Exam v{data.exam_version} at{" "}
                    {selectionPhrase(data.selection)}
                    {data.schedule === "equal" && data.selection !== "last" ? ", the same 10 chances for every method" : ""}
                    : median [Q1 to Q3] across the seeds, and for the chart&apos;s number its 95 % bootstrap interval and its
                    difference from the reference group, the seeds of each group drawn on their own (unpaired; shares of 1)
                  </caption>
                  <thead>
                    <tr>
                      <th scope="col">Group</th>
                      <th scope="col" className="r">
                        Seeds
                      </th>
                      <th scope="col" className="r">
                        Checkpoint
                      </th>
                      {EXAM_METRICS.map((m) => (
                        <th key={m.id} scope="col" className="r" data-chosen={m.id === data.metric || undefined}>
                          {m.head}
                          {m.lowerIsBetter ? " ↓" : ""}
                        </th>
                      ))}
                      <th scope="col" className="r" data-testid="method-difference-head">
                        Difference
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...learners, ...baselines].map((g) => (
                      <Fragment key={g.group_id}>
                      <tr
                        data-testid="method-row"
                        data-group-id={g.group_id}
                        data-baseline={g.baseline || undefined}
                        style={seriesStyle(g.baseline ? undefined : groupSlots[g.group_id])}
                      >
                        <td>
                          <span className="compare-final-name" title={g.group_id}>
                            <span className={g.baseline ? "mc-swatch-ref" : "cmp-swatch"} />
                            <span>
                              <span className="mc-method">{methodLabel(g.method)}</span>
                              <span className="mc-name">{groupName(g)}</span>
                            </span>
                          </span>
                        </td>
                        <td className="r num">{g.run_ids.length}</td>
                        <td className="r num" title={`units ${g.units.join(", ")}`}>
                          <span data-testid="method-units">{unitRange(g.units)}</span>
                          {!g.baseline && data.selection !== "last" && (
                            <span className="mc-iqr" data-testid="method-chances">
                              {chancesNote(g.chances)}
                            </span>
                          )}
                        </td>
                        {EXAM_METRICS.map((m) => {
                          const s = g.table[m.id];
                          return (
                            <td key={m.id} className="r num" data-metric={m.id} data-chosen={m.id === data.metric || undefined}>
                              {formatShare(s.median)}
                              {g.run_ids.length > 1 && (
                                <span className="mc-iqr">
                                  [{formatShare(s.q1)}, {formatShare(s.q3)}]
                                </span>
                              )}
                              {m.id === data.metric && g.run_ids.length > 1 && (
                                <span className="mc-iqr mc-ci" data-testid="method-ci">
                                  {formatInterval(g.ci[m.id].low, g.ci[m.id].high)}
                                </span>
                              )}
                            </td>
                          );
                        })}
                        <DifferenceCell data={data} groupId={g.group_id} />
                      </tr>
                      <NoisyRow group={g} slot={groupSlots[g.group_id]} metric={data.metric} />
                      </Fragment>
                    ))}
                  </tbody>
                </table>
              </div>
              {data.skipped.length > 0 && (
                <p className="hint" data-testid="method-skipped">
                  {data.skipped.length} ticked run{data.skipped.length === 1 ? " has" : "s have"} no exam card:{" "}
                  {data.skipped.map(shortName).join(", ")}.
                </p>
              )}

              <BudgetTableView data={data} groups={[...learners, ...baselines]} slots={groupSlots} />

              <MethodChart
                testId="method-chart"
                objective="exam"
                title={`${shownMetric.label} against ${shownBudget.label}: median step line, IQR band`}
                note="A run's score holds from one examined checkpoint to the next; each curve ends at its group's smallest final budget, so every seed counts at every point."
                xLabel={shownBudget.axis}
                yLabel={shownMetric.label}
                step
                yMax={1}
                formatY={formatShare}
                series={examSeries}
                references={references}
                footer={
                  <div className="toy-legend" data-testid="method-legend">
                    {learners.map((g) => (
                      <span key={g.group_id} className="toy-legend-item" style={seriesStyle(groupSlots[g.group_id])}>
                        <span className="cmp-swatch" />
                        {methodLabel(g.method)} · {groupName(g)} ({g.run_ids.length} seed{g.run_ids.length === 1 ? "" : "s"}, final{" "}
                        {formatBudget(Math.min(...g.final_budget))}
                        {g.final_budget.length > 1 ? ` to ${formatBudget(Math.max(...g.final_budget))}` : ""})
                      </span>
                    ))}
                    {baselines.length > 0 && (
                      <span className="toy-legend-item">
                        <span className="mc-swatch-ref" /> baseline (no training)
                      </span>
                    )}
                  </div>
                }
              />
              {notes.length > 0 && (
                <ul className="mc-notes" data-testid="method-curve-notes">
                  {notes.map(({ g, note }) => (
                    <li key={g.group_id} style={seriesStyle(groupSlots[g.group_id])} data-group-id={g.group_id}>
                      <span className="cmp-swatch" /> {note}
                    </li>
                  ))}
                </ul>
              )}

              {data.panels.length > 0 && (
                <div className="mc-native" data-testid="method-native">
                  <h3 className="mc-native-head">Each method&apos;s own objective (never compared across panels)</h3>
                  <div className="mc-native-grid">
                    {data.panels.map((p) => (
                      <MethodChart
                        key={`${p.method}-${p.metric}-${p.formula ?? ""}`}
                        testId="method-native-panel"
                        objective={p.objective}
                        title={nativeTitle(p)}
                        note={`Median line and IQR band per ${unitName(p.method)} across each group's seeds; past a seed's last ${unitName(p.method)} only the seeds still training count.`}
                        xLabel={`${unitName(p.method)}s`}
                        yLabel={
                          p.objective === "loss" ? p.metric.replaceAll("_", " ") : p.objective === "return" ? "mean return" : "fitness"
                        }
                        step={false}
                        yLog={p.objective === "loss"}
                        series={p.groups.map((b) => ({
                          id: b.group_id,
                          slot: groupSlots[b.group_id] ?? 0,
                          label: shortName(b.group_id),
                          x: b.unit,
                          median: b.median,
                          q1: b.q1,
                          q3: b.q3,
                        }))}
                      />
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </section>
      </div>
    </section>
  );
}

/**
 * A group's difference from the reference group in the asked exam number, median minus median
 * with its 95 % bootstrap interval (limitation L8.3); "clear" when the interval excludes 0.
 */
function DifferenceCell({ data, groupId }: { data: MethodCompareResponse; groupId: string }) {
  if (data.reference === groupId) {
    return (
      <td className="r mc-none" data-testid="method-difference" data-reference="true">
        reference
      </td>
    );
  }
  const d = differenceOf(data, groupId);
  if (!d) return <td className="r mc-none" data-testid="method-difference" />;
  return (
    <td className="r num" data-testid="method-difference" data-clear={d.clear || undefined}>
      {formatDifference(d)}
      <span className="mc-iqr">{d.clear ? "clear" : "not clear"}</span>
    </td>
  );
}

/**
 * An RL group's second row (limitation L10.1b, ADR-134): the same checkpoints driven by the
 * policy with its own noise, from their noisy cards. No rule reads it; it says how many seeds have
 * a card, and when none has, which command makes them.
 */
function NoisyRow({ group, slot, metric }: { group: MethodCompareGroup; slot: number | undefined; metric: string }) {
  const note = noisyNote(group);
  if (note === null) return null;
  const table = group.noisy_table;
  return (
    <tr data-testid="method-noisy-row" data-group-id={group.group_id} className="mc-noisy-row" style={seriesStyle(slot)}>
      <td>
        <span className="mc-name" data-tip="The policy as it trained: the network's output plus its own noise, seeded (noisy_exams/ in the run folder). The rule chose the checkpoints by the exam's mean driver.">
          ↳ with its noise
        </span>
      </td>
      <td className="r num" data-testid="method-noisy-seeds">
        {note}
      </td>
      <td className="r num">same</td>
      {table === null ? (
        <td colSpan={EXAM_METRICS.length + 1} className="mc-iqr" data-testid="method-noisy-missing">
          no noisy card at these checkpoints: <code>nd exam --noisy --run runs/&lt;id&gt; --unit &lt;n&gt;</code>
        </td>
      ) : (
        <>
          {EXAM_METRICS.map((m) => {
            const s = table[m.id];
            return (
              <td key={m.id} className="r num" data-metric={m.id} data-chosen={m.id === metric || undefined}>
                {formatShare(s.median)}
                {group.run_ids.length > 1 && (
                  <span className="mc-iqr">
                    [{formatShare(s.q1)}, {formatShare(s.q3)}]
                  </span>
                )}
              </td>
            );
          })}
          <td />
        </>
      )}
    </tr>
  );
}

/**
 * The budget table (task 8.2, ADR-070): every currency each group spent, median [Q1, Q3] across
 * its seeds for the whole run, with the median at the reported checkpoint under it where that
 * differs. With the training rule, the selection steps: the car-steps of the training-track exam
 * drives the rule read to choose (every examined checkpoint). All numbers come from the server.
 */
function BudgetTableView({
  data,
  groups,
  slots,
}: {
  data: MethodCompareResponse;
  groups: MethodCompareGroup[];
  slots: Record<string, number>;
}) {
  const choosing = data.selection !== "last";
  return (
    <div className="mc-table-wrap">
      <table className="table compare-final mc-table mc-budget" data-testid="budget-table">
        <caption>
          Budget: what each method spent, median [Q1 to Q3] across the seeds for the whole run
          {selectionStepsNote(data.selection)}
          {data.stages === "both"
            ? "; a hybrid counts both stages: its first stage's steps, frames, queries and selection steps are added (its training time is not recorded)"
            : "; a hybrid shows its second stage only"}
        </caption>
        <thead>
          <tr>
            <th scope="col">Group</th>
            {BUDGET_COLUMNS.map((c) => (
              <th key={c.id} scope="col" className="r" title={c.hint}>
                {c.head}
              </th>
            ))}
            {choosing && (
              <th scope="col" className="r" title="Car-steps of the training-track exam drives of every examined checkpoint">
                Selection steps
              </th>
            )}
          </tr>
        </thead>
        <tbody>
          {groups.map((g) => {
            const seeds = g.run_ids.length;
            const selection = selectionCell(g.budget, seeds);
            const first = firstStageCells(g.budget, seeds);
            return (
              <Fragment key={g.group_id}>
              <tr
                data-testid="budget-row"
                data-group-id={g.group_id}
                data-baseline={g.baseline || undefined}
                style={seriesStyle(g.baseline ? undefined : slots[g.group_id])}
              >
                <td>
                  <span className="compare-final-name" title={g.group_id}>
                    <span className={g.baseline ? "mc-swatch-ref" : "cmp-swatch"} />
                    <span>
                      <span className="mc-method">{methodLabel(g.method)}</span>
                      <span className="mc-name">{groupName(g)}</span>
                    </span>
                  </span>
                </td>
                {BUDGET_COLUMNS.map((c) => (
                  <BudgetTd key={c.id} cell={budgetCell(g.budget, c.id, seeds)} currency={c.id} />
                ))}
                {choosing &&
                  (selection ? (
                    <BudgetTd cell={selection} currency="selection_steps" />
                  ) : (
                    <td className="r num mc-none" data-currency="selection_steps">
                      —
                    </td>
                  ))}
              </tr>
              {first && (
                <tr
                  className="mc-first-stage"
                  data-testid="budget-first-stage-row"
                  data-group-id={g.group_id}
                  data-included={data.stages === "both" || undefined}
                >
                  <td className="mc-first-stage-name">{firstStageLabel(g.budget, seeds, data.stages)}</td>
                  {BUDGET_COLUMNS.map((c) =>
                    first[c.id] ? (
                      <BudgetTd key={c.id} cell={first[c.id]} currency={c.id} />
                    ) : (
                      <td key={c.id} className="r num mc-none" data-currency={c.id}>
                        {c.id === "wall_clock" ? "not recorded" : "—"}
                      </td>
                    ),
                  )}
                  {choosing && <BudgetTd cell={first.selection_steps} currency="selection_steps" />}
                </tr>
              )}
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function BudgetTd({ cell, currency }: { cell: BudgetCell; currency: string }) {
  return (
    <td className={`r num${cell.main === "none" ? " mc-none" : ""}`} data-currency={currency}>
      {cell.main}
      {cell.iqr && <span className="mc-iqr">{cell.iqr}</span>}
      {cell.at && <span className="mc-at">{cell.at}</span>}
    </td>
  );
}

/** The checkpoints a group contributes, in few characters: "300", "9 to 18". */
function unitRange(units: readonly number[]): string {
  const lo = Math.min(...units);
  const hi = Math.max(...units);
  return lo === hi ? String(lo) : `${lo} to ${hi}`;
}
