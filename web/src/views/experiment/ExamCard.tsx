import { useEffect, useState } from "react";

import { fetchExamCard, fetchNoisyExamCard } from "../../api/rest";
import { Chip, Stat } from "../../components/ui/controls";
import { formatNumber } from "./charts";
import { countOf, percent } from "./runSummary";

// The Driving Exam card of one checkpoint (step X2, DESIGN_SPEC.md §5.4): the one set of numbers
// that compares every method, so it sits beside the run's first chart. Every number is the exam
// card's own, as `GET /api/runs/{id}/exams/{unit}` returns it (`experiment/exam.py`); nothing is
// computed here but percentages for display.

/** One part's summary (the training track, the held-out tracks pooled, or one track). */
export interface ExamAggregate {
  episodes: number;
  completion_rate: number;
  crash_rate: number;
  progress_frac_median: number;
  progress_frac_q1: number;
  progress_frac_q3: number;
  median_best_lap_s?: number | null;
}

/** One car's result on one exam track, as the card stores it (only the fields shown here). */
export interface ExamEpisode {
  start_index: number;
  start_s0_m: number;
  start_lateral_m: number;
  status: string;
  progress_frac: number;
  time_s: number;
  laps: number;
}

export interface ExamTrack {
  track: string;
  split: string;
  episodes: ExamEpisode[];
  aggregate: ExamAggregate;
}

export interface ExamCardData {
  tracks: ExamTrack[];
  training: ExamAggregate;
  heldout: ExamAggregate;
  env_steps: number;
  /** What was examined; a noisy card (limitation L10.1b) has kind "noisy_checkpoint" and its sigma. */
  policy?: { kind?: string; std?: number[] };
}

/**
 * The card of `unit` of `runId` (null while loading, or when `unit` is null), never another run's;
 * with `noisy` the checkpoint's noisy card (limitation L10.1b, ADR-134), whose absence is an error.
 */
export function useExamCard(
  runId: string | null,
  unit: number | null,
  noisy = false,
): { card: ExamCardData | null; error: string | null } {
  const [answer, setAnswer] = useState<{ key: string; card: ExamCardData } | null>(null);
  const [error, setError] = useState<{ key: string; message: string } | null>(null);
  const key = `${runId}/${unit}/${noisy}`;
  useEffect(() => {
    if (runId === null || unit === null) return;
    let live = true;
    const k = `${runId}/${unit}/${noisy}`;
    (noisy ? fetchNoisyExamCard : fetchExamCard)(runId, unit)
      .then((a) => live && setAnswer({ key: k, card: a.card as unknown as ExamCardData }))
      .catch((e: Error) => live && setError({ key: k, message: e.message }));
    return () => {
      live = false;
    };
  }, [runId, unit, noisy]);
  return {
    card: answer !== null && answer.key === key && unit !== null ? answer.card : null,
    error: error !== null && error.key === key ? error.message : null,
  };
}

/** A share of episodes as a small bar and "k/n". */
function Meter({ rate, episodes }: { rate: number; episodes: number }) {
  return (
    <span className="exam-meter">
      <span className="exam-meter-track" aria-hidden="true">
        <span style={{ width: `${Math.max(0, Math.min(1, rate)) * 100}%` }} />
      </span>
      <span className="num">
        {countOf(rate, episodes)}/{episodes}
      </span>
    </span>
  );
}

/**
 * The card: the training track and the held-out tracks (never trained on) as two blocks, then a
 * row per track. The chosen track's row (the one the replay drives) is marked.
 */
export function ExamCard({ card, subject, track }: { card: ExamCardData; subject: string; track: string }) {
  const h = card.heldout;
  const std = card.policy?.kind === "noisy_checkpoint" ? card.policy.std : undefined;
  return (
    <div className="exam" data-testid="exam-card" data-noisy={std !== undefined || undefined}>
      {std !== undefined && (
        <p className="hint" data-testid="exam-noisy-label">
          <Chip kind="accent">with its noise</Chip> The policy as it trained: every action is the network&apos;s output
          plus its own noise, σ steer {formatNumber(std[0])}, throttle {formatNumber(std[1])}, seeded, so the card
          repeats exactly. Every selection rule reads the mean driver&apos;s card, the Driving Exam itself.
        </p>
      )}
      <div className="exam-split">
        <div className="exam-block">
          <span className="eyebrow">Training track</span>
          <Stat label="finished" value={percent(card.training.completion_rate)} note={`of ${card.training.episodes} starts`} />
        </div>
        <div className="exam-block" data-heldout="true">
          <span className="eyebrow">Held-out tracks · never trained on</span>
          <div className="exam-stats">
            <Stat label="finished" value={percent(h.completion_rate)} note={`of ${h.episodes} starts`} />
            <Stat label="crashed" value={percent(h.crash_rate)} />
            <Stat
              label="progress, median"
              value={percent(h.progress_frac_median)}
              note={`middle half ${percent(h.progress_frac_q1)} to ${percent(h.progress_frac_q3)}`}
            />
          </div>
        </div>
      </div>
      <table className="exam-table" data-testid="exam-tracks">
        <thead>
          <tr>
            <th scope="col">Track</th>
            <th scope="col">Finished</th>
            <th scope="col" className="r">
              Crashed
            </th>
            <th scope="col" className="r" data-tip="Median over the track's starts, as a share of the target laps">
              Progress
            </th>
            <th scope="col" className="r exam-wide">
              Best lap
            </th>
          </tr>
        </thead>
        <tbody>
          {card.tracks.map((t) => (
            <tr key={t.track} data-track={t.track} className={t.track === track ? "exam-row-chosen" : undefined}>
              <td>
                <span className="exam-track">
                  {t.track}
                  <Chip kind={t.split === "train" ? "plain" : "accent"} icon={null}>
                    {t.split === "train" ? "train" : "held-out"}
                  </Chip>
                </span>
              </td>
              <td>
                <Meter rate={t.aggregate.completion_rate} episodes={t.aggregate.episodes} />
              </td>
              <td className="r num">{percent(t.aggregate.crash_rate)}</td>
              <td className="r num">{percent(t.aggregate.progress_frac_median)}</td>
              <td className="r num exam-wide">
                {t.aggregate.median_best_lap_s ? `${formatNumber(t.aggregate.median_best_lap_s)} s` : "–"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="figure-foot">
        {subject}, {card.env_steps.toLocaleString("en")} exam steps. A method&apos;s own score says how well it does
        what it was trained on; the exam says how well it drives.
      </p>
    </div>
  );
}

/**
 * What each car of the replay does on the chosen track, from the card (task 5.9): one row per exam
 * start. While this checkpoint is the one replayed, clicking a row selects that car.
 */
export function CarRows({
  part,
  unit,
  selectable,
  selectedCar,
  onSelect,
}: {
  part: ExamTrack;
  unit: number;
  selectable: boolean;
  selectedCar: number | null;
  onSelect: (car: number) => void;
}) {
  return (
    <details className="evolution-table exam-cars" open>
      <summary>
        Every car on {part.track} ({part.split})
      </summary>
      <table className="compare-table" data-testid="timeline-card">
        <caption>
          Exam card of unit {unit} on {part.track} ({part.split}): what each car of the replay does.
          {selectable ? " Click a row to select that car." : " Replay this checkpoint to select a car by its row."}
        </caption>
        <thead>
          <tr>
            <th scope="col">Car</th>
            <th scope="col">Start (m along, m left)</th>
            <th scope="col">Ends</th>
            <th scope="col">Progress</th>
            <th scope="col">After</th>
          </tr>
        </thead>
        <tbody>
          {part.episodes.map((e) => (
            <tr
              key={e.start_index}
              data-testid="timeline-card-row"
              data-status={e.status}
              className={selectable && selectedCar === e.start_index ? "timeline-row-selected" : undefined}
              onClick={() => selectable && onSelect(e.start_index)}
            >
              <td>{e.start_index + 1}</td>
              <td>
                {formatNumber(e.start_s0_m)}, {formatNumber(e.start_lateral_m)}
              </td>
              <td>{e.status}</td>
              <td>{Math.round(e.progress_frac * 100)}% of 2 laps</td>
              <td>{formatNumber(e.time_s)} s</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}
