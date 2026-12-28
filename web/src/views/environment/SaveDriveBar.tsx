import { useState } from "react";

import { Button } from "../../components/ui/controls";
import { useLive } from "../../state/live";

// Saving a drive after it was driven (limitation L1.8, ADR-115), in the place the keyboard driver
// has its Record bar. The server remembers the whole drive (ADR-114) and writes what has been
// driven so far as a dataset with teacher "live"; nothing here computes or stores driving.

const TAG = /^[A-Za-z0-9_-]{1,40}$/;

export function SaveDriveBar({ driver }: { driver: string }) {
  const send = useLive((s) => s.send);
  const ready = useLive((s) => s.status === "connected" && s.scenario !== null && s.frame !== null);
  const driven = useLive((s) => (s.frame?.step ?? 0) > 0);
  // A raced generation's road may be missing from the server's list; its outline names the split.
  const training = useLive((s) => {
    const listed = s.tracks.find((t) => t.name === s.scenario?.track);
    return (listed ?? s.geometry)?.split === "train";
  });
  const ownNetworks = useLive((s) => s.scenario?.policy === "random_networks" || s.scenario?.policy === "population");
  const car = useLive((s) => s.frame?.selected?.index ?? 0);
  // A dataset has no place for changed conditions (limitation L12.8): no saving under them.
  const changed = useLive((s) => (s.scenario?.conditions ?? null) !== null);
  const saved = useLive((s) => s.savedDataset);
  const [open, setOpen] = useState(false);
  const [tag, setTag] = useState(driver); // the driver's name, until the user types another
  const tagOk = TAG.test(tag);

  const what = ownNetworks ? `car ${car}'s drive` : "this drive, every car";
  const hint = !training
    ? "Only drives on training tracks can be saved: the others are kept for testing"
    : changed
      ? "Drives under changed conditions cannot be saved: a dataset has no place to say so"
      : !driven
      ? "Nothing driven yet: press Play first"
      : `Save ${what} so far as a demonstration dataset`;

  return (
    <div className="hudbar recbar" role="toolbar" aria-label="Save this drive">
      {!open ? (
        <>
          <Button
            variant="hud"
            icon="data"
            disabled={!ready || !driven || !training || changed}
            title={hint}
            onClick={() => setOpen(true)}
            testId="btn-save-drive"
          >
            Save drive
          </Button>
          {saved !== null && (
            <span className="hudbar-note" data-testid="drive-saved" data-dataset={saved.dataset_id}>
              Saved {saved.dataset_id}: {saved.episodes} {saved.episodes === 1 ? "drive" : "drives"}, {saved.frames} frames
            </span>
          )}
        </>
      ) : (
        <>
          <label className="hud-select" title="The dataset's tag: letters, digits, _ and -, up to 40">
            <span className="hud-select-label">Tag</span>
            <input
              type="text"
              className="hud-input"
              data-testid="save-drive-tag"
              value={tag}
              maxLength={40}
              aria-invalid={!tagOk}
              onChange={(e) => setTag(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") e.currentTarget.blur();
              }}
            />
          </label>
          <Button
            variant="hud"
            icon="check"
            disabled={!ready || !tagOk || !driven}
            title={driven ? `Save ${what} so far as …-live-${tag}` : hint}
            onClick={() => {
              if (send({ type: "save_drive", tag })) setOpen(false);
            }}
            testId="btn-save-drive-confirm"
          >
            Save
          </Button>
          <Button variant="hud" icon="cross" title="Do not save" onClick={() => setOpen(false)} testId="btn-save-drive-cancel">
            Cancel
          </Button>
        </>
      )}
    </div>
  );
}
