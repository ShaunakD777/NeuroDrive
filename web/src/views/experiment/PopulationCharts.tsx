import { useEffect, useState } from "react";

import type { EvolutionView } from "../../api/generated";
import { fetchEvolution } from "../../api/rest";
import { DistributionChart } from "./DistributionChart";
import { Loading, Missing } from "./Evolution";
import { FitnessChart } from "./FitnessChart";
import { Figure } from "./Plot";

/**
 * The population of an ES or NEAT run, generation by generation (limitation L9.6, ADR-132): the
 * GA's fitness chart (best, quartiles, mean and worst of the generation's N networks) and its
 * heat map of the fitness distribution, from `GET /api/runs/{id}/evolution`. For ES the N are
 * the nudged copies θ + σε, not the centre, whose score is the run's own chart above; for NEAT
 * the N genomes. The Timeline's checkpoint is the accent column; a click picks the newest
 * checkpoint at or before that generation. Fetched again whenever the run gains a metrics line.
 */
export function PopulationCharts({
  runId,
  method,
  generations,
  cursor,
  checkpoints,
  onPick,
}: {
  runId: string;
  method: "es" | "neat";
  /** How many metrics lines the run has (a change fetches again). */
  generations: number;
  /** The Timeline's checkpoint unit, drawn as the accent column. */
  cursor: number;
  checkpoints: readonly number[];
  onPick: (generation: number) => void;
}) {
  const [view, setView] = useState<EvolutionView | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    fetchEvolution(runId)
      .then((answer) => {
        if (!live) return;
        setView(answer);
        setError(null);
      })
      .catch((e: Error) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [runId, generations]);

  const who = method === "es" ? "nudged copies of the centre" : "genomes";
  const shown = view !== null && view.run_id === runId ? view : null;
  const title = `The population: all ${shown?.population ?? "N"} ${who}, generation by generation`;
  if (error !== null || shown === null || shown.unit.length === 0)
    return (
      <Figure testId="population-charts" title={title}>
        {error !== null ? (
          <p className="toylab-error">Could not load the population: {error}</p>
        ) : shown === null ? (
          <Loading what="the population" height={300} />
        ) : (
          <Missing>No generation has been scored yet.</Missing>
        )}
      </Figure>
    );
  return (
    <div data-testid="population-charts" data-generations={shown.unit.length} data-population={shown.population}>
      <p className="dash-hint">
        {title}.{" "}
        {method === "es"
          ? "ES scores these N nudged copies θ + σε each generation and steps the centre towards the better ones; the centre itself is the run's own chart above."
          : "Every genome of each generation; the champion always passes unchanged."}
      </p>
      <FitnessChart view={shown} cursor={cursor} onPick={onPick} checkpoints={checkpoints} />
      <DistributionChart view={shown} cursor={cursor} onPick={onPick} />
    </div>
  );
}
