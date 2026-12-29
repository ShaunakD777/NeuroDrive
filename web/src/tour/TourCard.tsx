import { useEffect, useRef } from "react";

import { Button } from "../components/ui/controls";
import { joinAnd, replaces, STOPS, type TourStop } from "./stops";
import { type TourPick, useTour } from "./tour";
import { TourSpotlight } from "./TourSpotlight";

/**
 * The guided tour's card (task 12.4, ADR-095 D3): floats over the workspace and never blocks it, so
 * the app stays usable while you read. It shows the stop's text, what to look at and one thing to
 * try, the run the stop shows, and Back / Next. A click, or a changed control, anywhere outside
 * the card hides the highlight ring; "Show me where" brings it back. Since limitation L12.12 the
 * card says what setting this stop up replaced, and what Next will replace, both read from the
 * stops' setups.
 */
export function TourCard() {
  const open = useTour((s) => s.open);
  const index = useTour((s) => s.index);
  const folded = useTour((s) => s.folded);
  const spot = useTour((s) => s.spot);
  const pick = useTour((s) => s.pick);
  const busy = useTour((s) => s.busy);
  const error = useTour((s) => s.error);
  const card = useRef<HTMLElement>(null);

  // A click, or a control changed (also with the keyboard), outside the card means the user is
  // doing something: the ring steps aside.
  useEffect(() => {
    if (!open) return;
    function onUse(e: Event) {
      if (card.current && e.target instanceof Node && card.current.contains(e.target)) return;
      if (useTour.getState().spot) useTour.getState().setSpot(false);
    }
    window.addEventListener("pointerdown", onUse, true);
    window.addEventListener("change", onUse, true);
    return () => {
      window.removeEventListener("pointerdown", onUse, true);
      window.removeEventListener("change", onUse, true);
    };
  }, [open]);

  if (!open) return null;
  const stop = STOPS[index];
  const tour = useTour.getState();
  const last = index === STOPS.length - 1;
  const counter = `Stop ${index + 1} of ${STOPS.length}`;
  const nextReplaces = last ? null : joinAnd(replaces(STOPS[index + 1].setup));

  return (
    <>
      {spot && !folded && stop.spot && (
        <TourSpotlight key={stop.id} targets={stop.spotElse ? [stop.spot, stop.spotElse] : [stop.spot]} />
      )}
      <aside
        ref={card}
        className={folded ? "tour-card tour-folded" : "tour-card"}
        role="dialog"
        aria-modal="false"
        aria-label="Guided tour"
        data-testid="tour-card"
        data-stop={stop.id}
        data-busy={busy}
      >
        <header className="tour-head">
          <div className="tour-heading">
            <span className="eyebrow" data-testid="tour-step">
              Guided tour · {counter} · {stop.chapter}
            </span>
            <h2 className="tour-title" data-testid="tour-title">
              {stop.title}
            </h2>
          </div>
          <Button
            icon={folded ? "plus" : "minus"}
            variant="ghost"
            title={folded ? "Unfold the tour" : "Fold the tour to one line"}
            onClick={() => tour.setFolded(!folded)}
            testId="tour-fold"
          />
          <Button icon="cross" variant="ghost" title="Close the tour (it reopens at this stop)" onClick={tour.close} testId="tour-close" />
        </header>

        {!folded && (
          <div className="tour-body">
            {stop.setup.run && <RunLine stop={stop} pick={pick} busy={busy} />}
            <p className="tour-replaces" data-testid="tour-replaces">
              <span className="eyebrow">Replaces</span> {joinAnd(replaces(stop.setup))}.
            </p>
            {stop.text.map((p, i) => (
              <p key={i}>{p}</p>
            ))}
            <div className="tour-box">
              <span className="eyebrow">Look at</span>
              <p data-testid="tour-watch">{stop.watch}</p>
            </div>
            <div className="tour-box tour-try">
              <span className="eyebrow">Try</span>
              <p data-testid="tour-try">{stop.tryIt}</p>
            </div>
            {error && (
              <p className="tour-error" role="alert" data-testid="tour-error">
                {error}
              </p>
            )}
            {nextReplaces !== null && (
              <p className="tour-replaces tour-next-replaces" data-testid="tour-next-replaces">
                Next replaces {nextReplaces}.
              </p>
            )}
          </div>
        )}

        <footer className="tour-foot">
          {!folded && (
            <label className="picker tour-jump">
              <span className="visually-hidden">Go to stop</span>
              <select data-testid="tour-jump" value={index} onChange={(e) => tour.go(Number(e.target.value))}>
                {STOPS.map((s, i) => (
                  <option key={s.id} value={i}>
                    {i + 1}. {s.chapter}: {s.title}
                  </option>
                ))}
              </select>
            </label>
          )}
          <span className="tour-actions">
            {!folded && stop.spot && !spot && (
              <Button icon="eye" variant="ghost" onClick={() => tour.setSpot(true)} testId="tour-show">
                Show me where
              </Button>
            )}
            {!folded && (
              <Button icon="reset" variant="ghost" onClick={tour.setUpAgain} testId="tour-setup" title="Set this stop up again">
                Set up again
              </Button>
            )}
            <Button icon="left" onClick={tour.back} disabled={index === 0} testId="tour-back" title="Previous stop" />
            {last ? (
              <Button icon="check" variant="primary" onClick={tour.close} testId="tour-finish">
                Finish
              </Button>
            ) : (
              <Button
                icon="right"
                variant="primary"
                onClick={tour.next}
                testId="tour-next"
                title={nextReplaces === null ? undefined : `Next stop: replaces ${nextReplaces}`}
              >
                Next
              </Button>
            )}
          </span>
        </footer>
      </aside>
    </>
  );
}

/** Which run the stop shows, and why that one; or the command that trains one. */
function RunLine({ stop, pick, busy }: { stop: TourStop; pick: TourPick | null; busy: boolean }) {
  const wish = stop.setup.run!;
  const mine = pick !== null && pick.stop === stop.id ? pick : null;
  if (mine === null) {
    return <p className="tour-run">{busy ? "Looking for a run…" : ""}</p>;
  }
  if (mine.run === null) {
    return (
      <p className="tour-run tour-run-none" data-testid="tour-run" data-how="none">
        No {wish.method} run in this machine's runs/ folder, so this stop has nothing to show yet. Train one:{" "}
        <code data-testid="tour-train">{wish.train}</code>
      </p>
    );
  }
  const why =
    mine.how === "preferred"
      ? "the study's own run"
      : mine.how === "newest"
        ? "the study's run is not here, so the newest finished one"
        : "the only kind found here: a small test run";
  return (
    <p className="tour-run" data-testid="tour-run" data-run-id={mine.run.run_id} data-how={mine.how}>
      <span className="eyebrow">Run</span> <span className="num">{mine.run.run_id}</span> <span className="tour-why">({why})</span>
    </p>
  );
}
