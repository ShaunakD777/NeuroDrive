import type { TrackInfo } from "../../api/generated";

// The Track menu's groups (limitation LV.9, ADR-148): the server says which group each track is in
// and what to call it; this only sorts its list under headings.

export interface TrackGroup {
  id: TrackInfo["group"];
  label: string;
  tracks: TrackInfo[];
}

const LABELS: readonly [TrackInfo["group"], string][] = [
  ["usual", "Usual tracks"],
  ["circuits", "Real circuits"],
];

/** The tracks under their headings, in the server's order; a group without tracks is left out. */
export function trackGroups(tracks: readonly TrackInfo[]): TrackGroup[] {
  return LABELS.map(([id, label]) => ({ id, label, tracks: tracks.filter((t) => t.group === id) })).filter(
    (g) => g.tracks.length > 0,
  );
}
