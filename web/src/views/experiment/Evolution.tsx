import { useEffect, useState, type ReactNode } from "react";

import type { EvolutionView, GenerationStarts } from "../../api/generated";
import { fetchEvolution, fetchGenerationStarts } from "../../api/rest";
import { Button, Stat } from "../../components/ui/controls";
import { Ancestry } from "./Ancestry";
import { formatNumber } from "./charts";
import { DistributionChart } from "./DistributionChart";
import { DiversityChart } from "./DiversityChart";
import { panelGeneration } from "./evolutionCharts";
import { FitnessChart } from "./FitnessChart";
import type { Racing } from "./GenerationFrame";
import { Histogram } from "./Histogram";
import { OutcomeGrid, OutcomeLegend, OutcomeTable } from "./OutcomeGrid";
import { Figure } from "./Plot";
import { StartsMap } from "./StartsMap";

export type { Racing } from "./GenerationFrame";

type RaceFn = (generation: number, start?: number, car?: number) => void;

/** A panel whose content is missing, with the reason in words (and what to do, if anything). */
export function Missing({ children, testId, action }: { children: ReactNode; testId?: string; action?: ReactNode }) {
  return (
    <div className="empty" data-testid={testId}>
      <span>{children}</span>
      {action}
    </div>
  );
}

/** A panel whose content is on its way: a shimmering block with one line saying what. */
export function Loading({ what, height = 190 }: { what: string; height?: number }) {
  return (
    <div className="skeleton-block" style={{ minHeight: height }} aria-busy="true">
      <span>Loading {what}…</span>
    </div>
  );
}

/** The fetched view, if it is this run's (and this start's), else null: never another run's numbers. */
function mine(view: EvolutionView | null, runId: string, start: number | null): EvolutionView | null {
  return view !== null && view.run_id === runId && view.start === start ? view : null;
}

/**
 * The Timeline of a GA run as a dashboard (task 7.7, ADR-058, ADR-059, step X2,
 * DESIGN_SPEC.md §5.4). Reading order: the run and its headline numbers; the generation bar,
 * which stays in reach while the page scrolls; fitness over the generations with the heat map
 * under it, beside the Driving Exam; then the chosen generation in detail (histogram, diversity,
 * starts, outcomes, ancestry); the tables last.
 *
 * One generation is chosen for the whole page (linked selection): the Timeline owns it, the bar's
 * slider and a click on any chart change it, and every chart draws it as one accent column. Every
 * number comes from `GET /api/runs/{id}/evolution` (all starts, and `?start=k` for one start),
 * fetched again whenever the run's metrics gain a line, so a run still training grows here.
 */
export function Evolution({
  runId,
  head,
  generations,
  generation,
  onGeneration,
  checkpoints,
  actions,
  hint,
  exam,
  onRace,
  racing,
  selectedCar,
}: {
  runId: string;
  /** The run row of the summary (picker, chips, settings, track and shift). */
  head: ReactNode;
  /** How many metrics lines the run has so far (a change fetches the charts again). */
  generations: number;
  /** The page's generation (null: the newest). */
  generation: number | null;
  onGeneration: (generation: number) => void;
  /** The run's checkpoint units, ringed on the fitness chart. */
  checkpoints: readonly number[];
  /** The bar's buttons (Replay champion, Race generation g). */
  actions: ReactNode;
  /** One line under the bar on what those buttons do. */
  hint: ReactNode;
  /** The Driving Exam panel's content for the chosen generation. */
  exam: ReactNode;
  onRace: RaceFn;
  racing: Racing;
  /** The car selected in the Environment view, outlined in the outcome grid while it races. */
  selectedCar: number | null;
}) {
  const [all, setAll] = useState<EvolutionView | null>(null);
  const [one, setOne] = useState<EvolutionView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [start, setStart] = useState<number | null>(null);
  const [grid, setGrid] = useState<GenerationStarts | null>(null);
  const [gridError, setGridError] = useState<string | null>(null);

  useEffect(() => setStart(null), [runId]);
  useEffect(() => {
    let live = true;
    fetchEvolution(runId)
      .then((answer) => {
        if (!live) return;
        setAll(answer);
        setError(null);
      })
      .catch((e: Error) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [runId, generations]);
  useEffect(() => {
    if (start === null) return;
    let live = true;
    fetchEvolution(runId, start)
      .then((answer) => live && setOne(answer))
      .catch((e: Error) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [runId, generations, start]);

  const allView = mine(all, runId, null);
  // The fitness charts show one start once its view is here; until then all starts.
  const view = (start !== null ? mine(one, runId, start) : null) ?? allView;
  const units = allView?.unit ?? [];
  const shown = panelGeneration(generation, units);
  const hasStarts = allView !== null && allView.n_starts !== null;
  useEffect(() => {
    if (!hasStarts || shown === null) return;
    let live = true;
    fetchGenerationStarts(runId, shown)
      .then((answer) => {
        if (!live) return;
        setGrid(answer);
        setGridError(null);
      })
      .catch((e: Error) => live && setGridError(e.message));
    return () => {
      live = false;
    };
  }, [runId, shown, generations, hasStarts]);

  const headSection = (stats?: ReactNode) => (
    <section className="dash-head span-12">
      {head}
      {stats}
    </section>
  );
  if (error)
    return (
      <div className="dash" data-testid="evolution">
        {headSection()}
        <div className="panel span-12">
          <p className="toylab-error">Could not load the evolution charts: {error}</p>
        </div>
      </div>
    );
  if (allView === null || view === null)
    return (
      <div className="dash" data-testid="evolution">
        {headSection()}
        <div className="panel span-12">
          <Loading what="the evolution charts" height={420} />
        </div>
      </div>
    );
  if (units.length === 0 || shown === null)
    return (
      <div className="dash" data-testid="evolution" data-generations={0}>
        {headSection()}
        <div className="panel span-12">
          <Missing testId="evolution-empty">No generation has been scored yet.</Missing>
        </div>
      </div>
    );

  const g = units.indexOf(shown);
  const last = units.length - 1;
  const k = view.start;
  const startShare = k !== null && view.start_finish_share !== null ? view.start_finish_share[g]?.[k] : undefined;
  const raceStart = start ?? 0;
  const isRacing = racing !== null && racing.unit === shown && racing.start === raceStart;
  const shownGrid = grid !== null && grid.run_id === runId && grid.unit === shown ? grid : null;
  const finishers = allView.finishers[last];
  const diversity = allView.diversity[last];
  const hasDiversity = allView.diversity.some((d) => d !== null);

  const stats = (
    <div className="dash-stats">
      <Stat label="Generations" value={units.length} note={`${allView.population} networks, ${allView.elite} elite${allView.elite === 1 ? "" : "s"} kept each time`} />
      <Stat
        label="Best fitness so far"
        value={formatNumber(allView.best_so_far[last])}
        note={`from ${formatNumber(allView.best[0])} in generation ${units[0]}`}
      />
      <Stat
        label="Finish every start"
        value={finishers === null ? "–" : `${finishers} of ${allView.population}`}
        note={finishers === null ? "not recorded by this run" : "in the last generation"}
      />
      <Stat
        label="Diversity D"
        value={diversity === null ? "–" : formatNumber(diversity)}
        note={allView.diversity[0] === null ? "not recorded by this run" : `from ${formatNumber(allView.diversity[0])}`}
      />
    </div>
  );

  const raceButton = (
    <Button testId="evolution-race" disabled={isRacing} onClick={() => onRace(shown, raceStart)}>
      {isRacing
        ? `Generation ${shown} races from start ${raceStart + 1} in the Environment view`
        : `Race generation ${shown} from start ${raceStart + 1}`}
    </Button>
  );

  return (
    <div
      className="dash"
      data-testid="evolution"
      data-generations={units.length}
      data-generation={shown}
      data-start={k ?? "all"}
    >
      {headSection(stats)}

      <section className="dash-bar span-12" data-testid="generation-bar">
        <div className="dash-gen">
          <span className="eyebrow">Generation</span>
          <span className="dash-gen-value num">{shown}</span>
          <input
            id="timeline-slider"
            data-testid="timeline-slider"
            type="range"
            aria-label="Generation"
            min={units[0]}
            max={units[last]}
            step={1}
            value={shown}
            onChange={(e) => onGeneration(Number(e.target.value))}
          />
          <span className="dash-gen-of" data-testid="timeline-label" data-unit={shown}>
            of {units[last]}
          </span>
          <span className="dash-gen-numbers" data-testid="evolution-generation">
            Generation {shown}
            {k === null ? "" : ` on start ${k + 1}`}: best <b className="num">{formatNumber(view.best[g])}</b>, median{" "}
            <b className="num">{formatNumber(view.median[g])}</b>, worst <b className="num">{formatNumber(view.worst[g])}</b>
            {k === null && view.finishers[g] !== null ? `, ${view.finishers[g]} of ${view.population} finish every start` : ""}
            {startShare !== undefined ? `, ${Math.round(startShare * view.population)} of ${view.population} finish it` : ""}
          </span>
        </div>
        <div className="dash-actions">
          {allView.n_starts !== null && (
            <label className="picker">
              <span>Fitness on </span>
              <select
                data-testid="evolution-start"
                value={start === null ? "all" : String(start)}
                onChange={(e) => setStart(e.target.value === "all" ? null : Number(e.target.value))}
              >
                <option value="all">all starts (mean F)</option>
                {Array.from({ length: allView.n_starts }, (_, i) => (
                  <option key={i} value={i}>
                    start {i + 1} alone (f){shownGrid?.start_roads ? ` · ${shownGrid.start_roads[i]}` : ""}
                  </option>
                ))}
              </select>
            </label>
          )}
          {actions}
        </div>
        {hint}
      </section>

      <div className="panel span-7">
        <FitnessChart view={view} cursor={shown} onPick={onGeneration} checkpoints={checkpoints} />
        <DistributionChart view={view} cursor={shown} onPick={onGeneration} />
      </div>
      <div className="panel span-5">{exam}</div>

      <div className="panel span-4">
        <Histogram view={view} g={g} />
      </div>
      <div className="panel span-4">
        {hasDiversity ? (
          <DiversityChart view={allView} cursor={shown} onPick={onGeneration} />
        ) : (
          <Figure title="Diversity: how different the networks are" objective="diversity">
            <Missing>This run did not record the diversity.</Missing>
          </Figure>
        )}
      </div>
      <div className="panel span-4">
        {allView.n_starts !== null ? (
          <StartsMap
            view={allView}
            cursor={shown}
            names={shownGrid}
            selected={start}
            marked={racing?.start ?? null}
            onPick={(u, s) => {
              onGeneration(u);
              setStart(s);
            }}
          />
        ) : (
          <Figure title="Which starts each generation finishes">
            <Missing testId="evolution-no-starts">
              This run was trained before every network&apos;s drive from every start was saved, so only the mean over the
              starts can be shown. Train it again to see each start.
            </Missing>
          </Figure>
        )}
      </div>

      <div className="panel span-7">
        <Figure
          testId="evolution-outcomes"
          data={shownGrid === null ? undefined : { "data-generation": shownGrid.unit, "data-networks": shownGrid.population, "data-starts": shownGrid.n_starts }}
          title={`Generation ${shown}: how each network drove from each start`}
          note="Columns: the networks by rank of F (best on the left). Click a cell to race that start with that car selected."
          actions={raceButton}
          footer={allView.n_starts !== null ? <OutcomeLegend /> : undefined}
        >
          {allView.n_starts === null ? (
            <Missing>This run did not keep every network&apos;s drive from every start. Train it again to see them.</Missing>
          ) : shownGrid !== null ? (
            <OutcomeGrid grid={shownGrid} start={start} racing={racing} selectedCar={selectedCar} onRace={onRace} />
          ) : gridError ? (
            <p className="toylab-error">
              Could not load generation {shown}&apos;s drives: {gridError}
            </p>
          ) : (
            <Loading what={`generation ${shown}'s drives`} height={220} />
          )}
        </Figure>
      </div>
      <div className="panel span-5">
        <Ancestry runId={runId} view={allView} unit={shown} raceStart={raceStart} onRace={onRace} />
      </div>

      <div className="panel span-12 dash-tables">
        <EvolutionTable view={view} />
        {shownGrid !== null && <OutcomeTable grid={shownGrid} />}
      </div>
    </div>
  );
}

/** The same numbers as a table (for reading exact values, and without colour). */
function EvolutionTable({ view }: { view: EvolutionView }) {
  return (
    <details className="evolution-table">
      <summary>Table of every generation</summary>
      <table className="compare-table" data-testid="evolution-table">
        <thead>
          <tr>
            <th scope="col">Generation</th>
            <th scope="col">Best</th>
            <th scope="col">Upper quartile</th>
            <th scope="col">Median</th>
            <th scope="col">Mean</th>
            <th scope="col">Lower quartile</th>
            <th scope="col">Worst</th>
            <th scope="col">At 0</th>
            <th scope="col">Finish every start</th>
            <th scope="col">Diversity D</th>
          </tr>
        </thead>
        <tbody>
          {view.unit.map((u, g) => (
            <tr key={u}>
              <td>{u}</td>
              <td>{formatNumber(view.best[g])}</td>
              <td>{formatNumber(view.q3[g])}</td>
              <td>{formatNumber(view.median[g])}</td>
              <td>{formatNumber(view.mean[g])}</td>
              <td>{formatNumber(view.q1[g])}</td>
              <td>{formatNumber(view.worst[g])}</td>
              <td>{view.zero[g]}</td>
              <td>{view.finishers[g] ?? "–"}</td>
              <td>{view.diversity[g] === null ? "–" : formatNumber(view.diversity[g]!)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}
