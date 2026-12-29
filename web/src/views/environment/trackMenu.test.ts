import { describe, expect, it } from "vitest";

import type { TrackInfo } from "../../api/generated";
import { trackGroups } from "./trackMenu";

const usual: TrackInfo = { name: "monza_cw", split: "train", group: "usual", title: "monza_cw" };
const monaco: TrackInfo = { name: "circuit_monaco", split: "heldout", group: "circuits", title: "Monaco" };
const spa: TrackInfo = { name: "circuit_spa", split: "heldout", group: "circuits", title: "Spa" };

describe("the Track menu's groups (LV.9)", () => {
  it("puts the usual tracks first and keeps the server's order inside a group", () => {
    const groups = trackGroups([monaco, usual, spa]);
    expect(groups.map((g) => g.label)).toEqual(["Usual tracks", "Real circuits"]);
    expect(groups[1].tracks.map((t) => t.title)).toEqual(["Monaco", "Spa"]);
  });

  it("leaves out a group without tracks, so a server with one folder has one group", () => {
    expect(trackGroups([usual]).map((g) => g.id)).toEqual(["usual"]);
    expect(trackGroups([])).toEqual([]);
  });
});
