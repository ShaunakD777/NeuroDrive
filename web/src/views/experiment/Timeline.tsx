import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import type { Conditions, RunSummary, StartShift } from "../../api/generated";
import { fetchRunDetail, fetchRuns } from "../../api/rest";
import { ConditionsControls } from "../../components/ConditionsControls";
import { Button, Chip, Segmented, Stat } from "../../components/ui/controls";
import { conditionsFor, describeConditions, sameConditions } from "../../state/conditions";
import { useLive } from "../../state/live";
import { useRunsSocket } from "../../state/runsSocket";
import { defaultMetric, plottableKeys, series } from "../../state/runsWatch";
import { useSelection } from "../../state/selection";
import { defaultGhost } from "../environment/population";
import { formatNumber, shortName } from "./charts";
import { CarRows, ExamCard, useExamCard } from "./ExamCard";
import { Evolution, Loading, Missing } from "./Evolution";
import { LiveChart } from "./LiveChart";
import { Figure } from "./Plot";
import { PopulationCharts } from "./PopulationCharts";
import { PolicyStdChart } from "./PolicyStdChart";
import { stdBounds, stdSeries } from "./rlCharts";
import { atOrBefore, configText, configValue, isRlMethod, methodLabel, percent, replayTracks, statusKind } from "./runSummary";
import { ViewQuestion } from "../../components/ViewQuestion";

/** Runs whose checkpoints drive: everything but toy runs, with at least one checkpoint. */
function drivingRuns(runs: readonly RunSummary[]): RunSummary[] {
  return runs.filter((r) => !r.method.startsWith("toy_") && r.checkpoints > 0);
}

/** The shift for the server (radians), or null when both numbers are 0 (the exam's own starts). */
export function startShift(lateralM: number, headingDeg: number): StartShift | null {
  if (lateralM === 0 && headingDeg === 0) return null;
  return { lateral_m: lateralM, heading_rad: (headingDeg * Math.PI) / 180 };
}

function sameShift(a: StartShift | null, b: StartShift | null): boolean {
  return a === b || (a !== null && b !== null && a.lateral_m === b.lateral_m && a.heading_rad === b.heading_rad);
}

/**
 * The run timeline (task 5.9, ADR-042; a dashboard since step X2): pick a driving run and a track,
 * then move along the run. For a GA run the page's cursor is a generation (the bar's slider, or a
 * click on any chart), and "Replay champion" or "Race generation g" load it into the live session;
 * for every other method the cursor is a checkpoint, and every move replays its exam drive (the
 * Environment view shows the 10 cars, the Network view the checkpoint's network and what changed;
 * for a NEAT run the evolved network by depth and what grew, task 9B.5).
 * A reinforcement-learning run also shows its policy's spread σ under its chart (task 10.8).
 * Beside the run's chart sits the Driving Exam card of that checkpoint (for a GA run the newest
 * one examined at or before the generation), with what each car did on the chosen track. The page
 * only sends commands and draws: the drives, the cards and the change come from the server. The
 * run's history arrives over /ws/runs, so a run still training grows here too. The chosen run is
 * the selection store's `runId` (task 12.4), so the guided tour can open the timeline on a run.
 */
export function Timeline({ headerExtra }: { headerExtra?: ReactNode }) {
  // The run is the shared selection's (§8.1, task 12.4): kept while the timeline is closed, and
  // set from outside by the guided tour. Only a driving run counts; anything else is replaced.
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const selectedRun = useSelection((s) => s.runId);
  const runId = selectedRun !== null && runs?.some((r) => r.run_id === selectedRun) ? selectedRun : null;
  const setRunId = (id: string | null) => useSelection.getState().select({ runId: id });
  const [wantedTrack, setTrack] = useState("train_loop_01");
  const [index, setIndex] = useState<number | null>(null); // the checkpoint (other methods), null = newest
  const [picked, setPicked] = useState<number | null>(null); // the generation (GA), null = newest
  const [error, setError] = useState<string | null>(null);
  const [detail, setDetail] = useState<{ runId: string; config: Record<string, unknown> } | null>(null);
  // Perturbed starts (task 6.5, ADR-048): every exam start moved sideways and turned.
  const [shiftM, setShiftM] = useState(0);
  const [shiftDeg, setShiftDeg] = useState(0);
  const shift = startShift(shiftM, shiftDeg);
  // An RL run's two drivers (limitation L10.1b, ADR-134): the exam's mean driver, or the policy
  // with its own noise, for the card shown and the replay.
  const [noisy, setNoisy] = useState(false);
  // Changed conditions (limitation L12.8, ADR-144): the car and sensors every replay drives under,
  // as Study S12 changed them (brakes x 0.5 shows S12's weak-brake failure of PPO seed 26).
  const [wanted, setConditions] = useState<Conditions | null>(null);
  const conditions = conditionsFor("checkpoint", wanted);

  const loadScenario = useLive((s) => s.loadScenario);
  const served = useLive((s) => s.tracks);
  const send = useLive((s) => s.send);
  const replaying = useLive((s) => s.scenario?.checkpoint ?? null);
  const replayedShift = useLive((s) => s.scenario?.start_shift ?? null);
  const replayedConditions = useLive((s) => s.scenario?.conditions ?? null);
  const policy = useLive((s) => s.scenario?.policy ?? null);
  const raced = useLive((s) => s.scenario?.population ?? null);
  const selectedCar = useLive((s) => s.frame?.selected?.index ?? null);
  const selectCar = useSelection((s) => s.selectCar);

  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  function loadRuns() {
    fetchRuns()
      .then((list) => {
        if (!mounted.current) return; // the tour may have moved on to another tool meanwhile
        const driving = drivingRuns(list.runs);
        setRuns(driving);
        setError(null); // an earlier request that failed no longer matters
        const current = useSelection.getState().runId;
        if (current && driving.some((r) => r.run_id === current)) return;
        setRunId((driving.find((r) => r.method === "random_search") ?? driving[0])?.run_id ?? null);
      })
      .catch((e: Error) => mounted.current && setError(e.message));
  }
  useEffect(loadRuns, []);
  // A run chosen from outside (the tour) that this list does not hold yet: fetch the list again.
  const listed = runs === null || selectedRun === null || runs.some((r) => r.run_id === selectedRun);
  useEffect(() => {
    if (!listed) loadRuns();
  }, [listed]);

  // The run's metrics, checkpoints and exam headlines over /ws/runs (task 5.8); never the previous
  // run's in the render after a switch (task S0). A new run starts at its newest moment.
  const { watch } = useRunsSocket(runId);
  useEffect(() => {
    setIndex(null);
    setPicked(null);
  }, [runId]);
  useEffect(() => {
    if (runId === null) return;
    let live = true;
    fetchRunDetail(runId)
      .then((d) => live && setDetail({ runId, config: d.config }))
      .catch(() => live && setDetail(null));
    return () => {
      live = false;
    };
  }, [runId]);

  const run = runs?.find((r) => r.run_id === runId) ?? null;
  const isGa = run?.method === "ga";
  const isNeat = run?.method === "neat";
  const units = watch.checkpoints;
  const examUnits = watch.exams.map((e) => e.unit);

  // Other methods: the cursor is a checkpoint.
  const at = isGa || units.length === 0 ? null : Math.min(index ?? units.length - 1, units.length - 1);
  const unit = at === null ? null : units[at];
  // A GA run: the cursor is a generation (its metrics lines are generations 1 … n).
  const generations = useMemo(
    () => watch.records.map((r) => r.unit).filter((u): u is number => typeof u === "number"),
    [watch.records],
  );
  const lastGeneration = generations.length ? generations[generations.length - 1] : null;
  const generation =
    !isGa || lastGeneration === null
      ? null
      : Math.min(Math.max(picked ?? lastGeneration, Math.max(1, generations[0])), lastGeneration);

  // The checkpoint the bar replays: the chosen one, or for a GA run the newest champion at or
  // before the generation; the exam card shown: that checkpoint's, or the newest examined one.
  const replayUnit = isGa ? (generation === null ? null : atOrBefore(units, generation)) : unit;
  const examUnit = isGa
    ? generation === null
      ? null
      : atOrBefore(examUnits, generation)
    : unit !== null && examUnits.includes(unit)
      ? unit
      : null;
  const isRl = run !== null && isRlMethod(run.method);
  const withNoise = isRl && noisy;
  const { card, error: cardError } = useExamCard(runId, examUnit, withNoise);
  const examTracks = replayTracks(card?.tracks.map((t) => t.track) ?? [wantedTrack], served.map((t) => t.name));
  const track = examTracks.includes(wantedTrack) ? wantedTrack : examTracks[0];
  const part = card?.tracks.find((t) => t.track === track) ?? null;

  /** Replay checkpoint `u` on `onTrack`; keeps playing if the live drive was playing. */
  function replay(u: number, onTrack = track, noise = withNoise) {
    if (runId === null) return;
    const wasPlaying = useLive.getState().frame?.playing ?? false;
    loadScenario({ track: onTrack, policy: "checkpoint", checkpoint: { run: runId, unit: u, noisy: noise }, start_shift: shift, conditions });
    if (wasPlaying) send({ type: "play" }); // after the load (the server answers in order)
  }

  function moveTo(i: number) {
    setIndex(i);
    replay(units[i]);
  }

  const keys = plottableKeys(watch.records);
  const metric = defaultMetric(keys);
  const drawn = useMemo(() => (metric ? series(watch.records, metric) : { unit: [], value: [] }), [watch.records, metric]);
  const spread = useMemo(() => (isRl ? stdSeries(watch.records) : null), [isRl, watch.records]);
  const isReplayed =
    replaying !== null &&
    replaying.run === runId &&
    replaying.unit === replayUnit &&
    replaying.noisy === withNoise &&
    sameShift(replayedShift, shift) &&
    sameConditions(replayedConditions, conditions);
  const expertConditions = conditionsFor("expert", wanted);
  const expertShown =
    policy === "expert" && replayedShift !== null && sameShift(replayedShift, shift) && sameConditions(replayedConditions, expertConditions);
  // A GA run (task 7.6): race the chosen generation (not only its champion).
  const isRaced = raced !== null && raced.run === runId && raced.unit === generation;
  const racing = raced !== null && raced.run === runId ? { unit: raced.unit, start: raced.start } : null;
  /** Race generation `g` from evaluation start `start` (0-based); with `car`, select that car too. */
  function raceGeneration(g: number | null = generation, start = 0, car?: number) {
    if (runId === null || g === null) return;
    loadScenario({
      policy: "population",
      population: { run: runId, unit: g, start, ghost_unit: defaultGhost(g), track: null },
    });
    // after the load (the server answers in order and starts every race at car 0)
    if (car !== undefined) send({ type: "select_car", index: car });
  }

  const status = (runId !== null ? watch.runs[runId]?.status : undefined) ?? run?.status ?? "";
  const settings = run !== null && detail !== null && detail.runId === run.run_id ? configText(run.method, detail.config) : "";
  const head = (
    <>
      <div className="dash-run">
        <label className="picker">
          <span>Run </span>
          <select
            data-testid="timeline-run"
            value={runId ?? ""}
            onChange={(e) => setRunId(e.target.value)}
            disabled={!runs?.length}
          >
            {(runs ?? []).map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.run_id} ({r.checkpoints} checkpoints)
              </option>
            ))}
          </select>
        </label>
        {run && (
          <Chip kind="plain" icon={isGa ? "dna" : null}>
            {methodLabel(run.method)}
          </Chip>
        )}
        {status && <Chip kind={statusKind(status)}>{status}</Chip>}
        {settings && <span className="dash-settings">{settings}</span>}
        <Button testId="timeline-refresh" icon="reset" variant="ghost" onClick={loadRuns}>
          Refresh list
        </Button>
      </div>
      <div className="dash-run dash-run-controls" data-testid="timeline-shift">
        <label className="picker">
          <span>Track </span>
          <select
            data-testid="timeline-track"
            value={track}
            onChange={(e) => {
              setTrack(e.target.value);
              if (replayUnit !== null) replay(replayUnit, e.target.value);
            }}
          >
            {examTracks.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </label>
        <label className="picker">
          <span>Start shift sideways (m, left +) </span>
          <input
            type="number"
            data-testid="timeline-shift-lateral"
            min={-5}
            max={5}
            step={0.5}
            value={shiftM}
            onChange={(e) => setShiftM(Number.isFinite(e.target.valueAsNumber) ? e.target.valueAsNumber : 0)}
          />
        </label>
        <label className="picker">
          <span>heading (°, left +) </span>
          <input
            type="number"
            data-testid="timeline-shift-heading"
            min={-90}
            max={90}
            step={5}
            value={shiftDeg}
            onChange={(e) => setShiftDeg(Number.isFinite(e.target.valueAsNumber) ? e.target.valueAsNumber : 0)}
          />
        </label>
        <Button
          testId="timeline-shift-expert"
          disabled={shift === null || expertShown}
          onClick={() => loadScenario({ track, policy: "expert", start_shift: shift, conditions: expertConditions })}
        >
          {expertShown ? "The expert drives these starts" : "Watch the expert from these starts"}
        </Button>
      </div>
      <div className="dash-run dash-run-controls" data-testid="timeline-conditions-row">
        <span className="picker">
          <span>Conditions </span>
        </span>
        <ConditionsControls value={wanted} noise disabled={runId === null} testId="timeline-conditions" onChange={setConditions} />
        <span className="hint" data-testid="timeline-conditions-note">
          {conditions === null
            ? "Normal car and exact sensors, as the exam drives."
            : `Replays drive with ${describeConditions(conditions)}; the exam card stays the normal one.`}
        </span>
      </div>
      {error && runs !== null && (
        <p className="toylab-error" data-testid="timeline-error">
          Could not refresh the list, so it shows the last one: {error}
        </p>
      )}
    </>
  );

  // ── The Driving Exam panel ─────────────────────────────────────────────────────────────────
  const firstExam = examUnits.length ? Math.min(...examUnits) : null;
  let examBody: ReactNode;
  if (isGa && generation === null) {
    examBody = <Loading what="the run's history" height={260} />;
  } else if (examUnit === null) {
    if (isGa)
      examBody =
        firstExam !== null ? (
          <Missing
            testId="timeline-no-exam"
            action={
              <Button testId="timeline-go-exam" onClick={() => setPicked(firstExam)}>
                Go to generation {firstExam}
              </Button>
            }
          >
            No champion was examined up to generation {generation}. The first exam is at generation {firstExam}.
          </Missing>
        ) : (
          <Missing testId="timeline-no-exam">No champion of this run has been examined yet.</Missing>
        );
    else
      examBody =
        unit === null ? (
          <Missing>This run has no checkpoint yet.</Missing>
        ) : (
          <Missing testId="timeline-no-exam">Unit {unit} has no exam card, so there are no per-car results to show.</Missing>
        );
  } else if (cardError !== null && withNoise && cardError.includes("404")) {
    examBody = (
      <Missing testId="timeline-no-noisy">
        Checkpoint {examUnit} has no noisy card yet (runs trained before limitation L10.1b have none). Make it with{" "}
        <code>
          uv run python -m neurodrive exam --noisy --run runs/{runId} --unit {examUnit}
        </code>
        ; the replay with noise works without it.
      </Missing>
    );
  } else if (cardError !== null) {
    examBody = <p className="toylab-error">Could not load the exam card: {cardError}</p>;
  } else if (card === null) {
    examBody = <Loading what={`the exam card of unit ${examUnit}`} height={260} />;
  } else {
    examBody = (
      <>
        <ExamCard card={card} subject={isGa ? `Champion of generation ${examUnit}` : `Checkpoint ${examUnit}`} track={track} />
        {part !== null && shift !== null && (
          <p className="hint" data-testid="timeline-card-shifted">
            The exam card describes the exam&apos;s own starts, not shifted ones, so its per-car rows are not shown. Set
            the shift to 0 m and 0° to see them; the Environment view&apos;s HUD shows how each shifted car ends.
          </p>
        )}
        {part !== null && shift === null && conditions !== null && (
          <p className="hint" data-testid="timeline-card-changed">
            The exam card describes the normal car with exact sensors, not {describeConditions(conditions)}, so its
            per-car rows are not shown. Choose Normal conditions to see them; the Environment view&apos;s HUD shows how
            each car ends under the changed ones.
          </p>
        )}
        {part !== null && shift === null && conditions === null && (
          <CarRows
            part={part}
            unit={examUnit}
            selectable={isReplayed && replayUnit === examUnit}
            selectedCar={selectedCar}
            onSelect={selectCar}
          />
        )}
      </>
    );
  }
  const exam = (
    <Figure
      testId="exam-figure"
      objective="exam"
      title={
        examUnit === null
          ? "Driving Exam"
          : `Driving Exam · ${isGa ? `champion of generation ${examUnit}` : `checkpoint ${examUnit}`}${withNoise ? " · with its noise" : ""}`
      }
      note={
        isGa && examUnit !== null && examUnit !== generation
          ? `The newest champion examined up to generation ${generation}.`
          : withNoise
            ? "The same exam, driven by the policy as it trained (its noisy card); the exam itself drives the mean."
            : "The same tracks, starts and limits for every method."
      }
    >
      {examBody}
    </Figure>
  );

  const replayHint = isReplayed
    ? `The Environment view (page or drawer) drives ${isGa ? `generation ${replayUnit}'s champion` : withNoise ? "this checkpoint's policy with its own noise (each car ends as its noisy card says)" : "this checkpoint's network"} from the exam's 10 starts${shift === null ? "" : `, each moved ${shiftM} m sideways and turned ${shiftDeg}°`}; press Play there. ${isNeat ? "The Network view shows the evolved network, its neurons in columns by depth, and what grew and changed since the previous checkpoint." : "The Network view shows the network and what changed since the previous checkpoint."}`
    : null;

  let body: ReactNode;
  if (error && runs === null) body = <p className="toylab-error span-12">Could not load: {error}</p>;
  else if (runs === null)
    body = (
      <div className="panel span-12">
        <Loading what="the run folders" height={300} />
      </div>
    );
  else if (runs.length === 0)
    body = (
      <div className="panel span-12">
        <Missing testId="timeline-empty">
          No driving runs yet. Start one in the Training tab, or run{" "}
          <code>uv run python -m neurodrive train --config configs/random_search.yaml</code> and press Refresh list.
        </Missing>
      </div>
    );

  if (body === undefined && isGa && runId !== null) {
    return (
      <section className="view toylab dash-view" data-testid="timeline">
        <div className="view-header">
          <h2>Timeline</h2>
          <ViewQuestion view="experiment" />
          {headerExtra}
        </div>
        <Evolution
          runId={runId}
          head={head}
          generations={watch.records.length}
          generation={generation}
          onGeneration={setPicked}
          checkpoints={units}
          actions={
            <>
              <Button
                testId="timeline-replay"
                disabled={replayUnit === null || isReplayed}
                onClick={() => replayUnit !== null && replay(replayUnit)}
                title="Drive the newest champion up to this generation from the Driving Exam's 10 starts"
              >
                {isReplayed
                  ? "Replaying in the Environment view"
                  : `Replay champion${replayUnit !== null && replayUnit !== generation ? ` (generation ${replayUnit})` : ""}`}
              </Button>
              <Button testId="timeline-race" variant="primary" icon="play" disabled={isRaced} onClick={() => raceGeneration()}>
                {isRaced ? `Generation ${generation} races in the Environment view` : `Race generation ${generation}`}
              </Button>
            </>
          }
          hint={
            <p className="dash-hint" data-testid="timeline-race-hint">
              {isRaced
                ? `All ${raced?.size} networks of generation ${generation} race from start ${(raced?.start ?? 0) + 1} in the Environment view, coloured by their fitness rank, with ${raced?.ghost_unit === null ? "no ghost" : `generation ${raced?.ghost_unit}'s champion as a ghost`}; press Play there and click any car to see its network. Change the generation, start, ghost and road there.`
                : (replayHint ??
                  `Choose a generation here or on any chart. "Race generation ${generation}" puts the whole generation (not only its champion) on the track in the Environment view; "Replay champion" drives its best network from the exam's 10 starts.`)}
            </p>
          }
          exam={exam}
          onRace={raceGeneration}
          racing={racing}
          selectedCar={selectedCar}
        />
      </section>
    );
  }

  // ── Every other method: the cursor is a checkpoint ─────────────────────────────────────────
  const lastValue = drawn.value.length ? drawn.value[drawn.value.length - 1] : null;
  const newestExam = watch.exams.length ? watch.exams[watch.exams.length - 1] : null;
  const budget = detail !== null && detail.runId === runId ? configValue(detail.config, "budget.units") : undefined;
  const stats = run !== null && (
    <div className="dash-stats">
      <Stat
        label="Units"
        value={watch.records.length}
        note={typeof budget === "number" ? `of a budget of ${budget}` : "metrics lines so far"}
      />
      <Stat label="Checkpoints" value={units.length} note={`${examUnits.length} examined`} />
      <Stat
        label={metric === null ? "Metric" : metric.replaceAll("_", " ")}
        value={lastValue === null ? "–" : formatNumber(lastValue)}
        note={lastValue === null ? "no metric over units" : `after unit ${drawn.unit[drawn.unit.length - 1]}`}
      />
      <Stat
        label="Held-out finish"
        value={newestExam === null ? "–" : percent(newestExam.heldout.completion_rate)}
        note={newestExam === null ? "not examined yet" : `exam of unit ${newestExam.unit}`}
      />
    </div>
  );

  return (
    <section className="view toylab dash-view" data-testid="timeline">
      <div className="view-header">
        <h2>Timeline</h2>
        <ViewQuestion view="experiment" />
        {headerExtra}
      </div>
      <div className="dash">
        <section className="dash-head span-12">
          {head}
          {stats}
        </section>
        {body}
        {body === undefined && unit !== null && at !== null && (
          <section className="dash-bar span-12" data-testid="checkpoint-bar">
            <div className="dash-gen">
              <span className="eyebrow">Checkpoint</span>
              <span className="dash-gen-value num">{unit}</span>
              <input
                id="timeline-slider"
                data-testid="timeline-slider"
                type="range"
                aria-label="Checkpoint"
                min={0}
                max={units.length - 1}
                step={1}
                value={at}
                onChange={(e) => moveTo(Number(e.target.value))}
              />
              <span className="dash-gen-of" data-testid="timeline-label" data-unit={unit}>
                unit {unit} ({at + 1} of {units.length})
              </span>
            </div>
            <div className="dash-actions">
              {isRl && (
                <Segmented
                  label="Driver"
                  value={withNoise ? "noisy" : "mean"}
                  onChange={(id) => {
                    setNoisy(id === "noisy");
                    replay(unit, track, id === "noisy");
                  }}
                  options={[
                    {
                      id: "mean",
                      label: "Mean (the exam)",
                      hint: "The network's own output, no noise: the driver the Driving Exam tests",
                      testId: "timeline-driver-mean",
                    },
                    {
                      id: "noisy",
                      label: "With its noise",
                      hint: "The policy as it trained: the output plus its own seeded noise (limitation L10.1b)",
                      testId: "timeline-driver-noisy",
                    },
                  ]}
                />
              )}
              <Button
                testId="timeline-replay"
                variant="primary"
                icon="play"
                disabled={isReplayed}
                onClick={() => replay(unit)}
                title="Drive this checkpoint from the Driving Exam's 10 starts"
              >
                {isReplayed ? "Replaying in the Environment view" : "Replay this checkpoint"}
              </Button>
            </div>
            <p className="dash-hint">
              {replayHint ?? "Move the slider (or press Replay) to load this checkpoint into the Environment and Network views."}
            </p>
          </section>
        )}
        {body === undefined && runId !== null && (
          <>
            <div className="span-7 dash-stack">
              <div className="panel">
                {metric !== null && unit !== null ? (
                  <LiveChart
                    unit={drawn.unit}
                    value={drawn.value}
                    metric={metric}
                    budgetUnits={null}
                    examUnits={units}
                    cursor={unit}
                    onPick={(u) => {
                      const i = units.indexOf(u);
                      if (i >= 0) moveTo(i);
                    }}
                  />
                ) : (
                  <Figure title="The run's own score">
                    <Missing>
                      {unit === null
                        ? "This run has no checkpoint yet."
                        : "This run has no metric over units to draw (a baseline is one fixed network, examined once)."}
                    </Missing>
                  </Figure>
                )}
              </div>
              {run !== null && (run.method === "es" || run.method === "neat") && unit !== null && (
                <div className="panel">
                  <PopulationCharts
                    runId={runId}
                    method={run.method as "es" | "neat"}
                    generations={watch.records.length}
                    cursor={unit}
                    checkpoints={units}
                    onPick={(g) => {
                      const at = atOrBefore(units, g);
                      if (at !== null) moveTo(units.indexOf(at));
                    }}
                  />
                </div>
              )}
              {spread !== null && run !== null && (
                <div className="panel">
                  <PolicyStdChart
                    series={spread}
                    bounds={detail !== null && detail.runId === runId ? stdBounds(run.method, detail.config) : null}
                    checkpoints={units}
                    cursor={unit}
                    onPick={(u) => moveTo(units.indexOf(u))}
                  />
                </div>
              )}
            </div>
            <div className="panel span-5">{exam}</div>
          </>
        )}
        {run && (
          <p className="hint span-12 dash-foot">
            Run {shortName(run.run_id)} · {status}
          </p>
        )}
      </div>
    </section>
  );
}
