import { describe, expect, it } from "vitest";

import {
  changeRing,
  changeStroke,
  firstGenerationNote,
  mutatedCounts,
  mutationRing,
  mutationStroke,
  originText,
  randomOriginText,
  OTHER_PARENT_STROKE,
  previousCheckpoint,
} from "./diff";

describe("changeStroke (task 5.9)", () => {
  it("draws the Brief's worked example: change [0.25, 0, -1]", () => {
    const [a, b, c] = [0.25, 0, -1].map(changeStroke);
    expect(a.sign).toBe("pos");
    expect(a.width).toBeCloseTo(1.525, 12);
    expect(a.opacity).toBeCloseTo(0.3625, 12);
    expect(b).toEqual({ sign: null, width: 0, opacity: 0 }); // unchanged: not drawn
    expect(c).toEqual({ sign: "neg", width: 4.3, opacity: 1 }); // the largest change
  });

  it("never draws beyond full strength", () => {
    expect(changeStroke(1.5)).toEqual(changeStroke(1));
  });
});

describe("previousCheckpoint", () => {
  it("finds the checkpoint just before, in any order, and none before the first", () => {
    const units = [0, 1, 2, 3, 5, 10, 20];
    expect(previousCheckpoint(units, 10)).toBe(5);
    expect(previousCheckpoint([20, 0, 5], 20)).toBe(5);
    expect(previousCheckpoint(units, 0)).toBeNull();
  });
});

describe("mutationStroke (task 7.8)", () => {
  it("draws a mutated weight like a change, a gene from the other parent grey, the rest not at all", () => {
    expect(mutationStroke(-1, true, false)).toEqual({ kind: "neg", width: 4.3, opacity: 1 });
    expect(mutationStroke(0.5, true, true).kind).toBe("pos"); // mutation wins
    expect(mutationStroke(0, false, true)).toEqual(OTHER_PARENT_STROKE);
    expect(mutationStroke(0, false, false)).toEqual({ kind: null, width: 0, opacity: 0 });
    expect(mutationStroke(0, true, false).kind).toBe("pos"); // a zero nudge is still drawn
  });
});

describe("randomOriginText (limitation LV.2)", () => {
  it("names the seed, which is 0 when none was chosen", () => {
    expect(randomOriginText(null)).toBe("a random network: its weights were drawn from seed 0 and never trained");
    expect(randomOriginText(0)).toBe(randomOriginText(null));
    expect(randomOriginText(7)).toContain("drawn from seed 7 ");
  });
});

describe("originText and mutatedCounts (task 7.8)", () => {
  const base = { unit: 12, n_genes: 434, n_from_other: 0, other_parent: null, crossed: null, n_mutated: 0 };
  it("names elites, copies and crossed children, with the parents' ranks (step N1)", () => {
    expect(originText({ ...base, origin: "elite", parents: [4], parents_rank: [0], main_parent: 4 })).toBe(
      "an exact copy (elite) of row 4 (rank 1) of generation 11: nothing changed",
    );
    const crossed = { ...base, origin: "child" as const, parents: [3, 15], parents_rank: [0, 3], main_parent: 3, other_parent: 15 };
    expect(originText({ ...crossed, crossed: true, n_from_other: 204, n_mutated: 9 })).toBe(
      "child of rows 3 and 15 of generation 11 (ranks 1 and 4; crossed: 230 genes from row 3, 204 from row 15), 9 of its 434 genes mutated",
    );
    expect(originText({ ...crossed, crossed: false, n_mutated: 1 })).toBe(
      "child of rows 3 and 15 of generation 11 (ranks 1 and 4; not crossed: a copy of row 3), 1 of its 434 genes mutated",
    );
    expect(originText({ ...base, origin: "child", parents: [5, 5], parents_rank: [1, 1], main_parent: 5, crossed: false, n_mutated: 2 })).toBe(
      "child of row 5 (rank 2) of generation 11 with itself, 2 of its 434 genes mutated",
    );
  });
  it("leaves the ranks out when they are not known", () => {
    expect(originText({ ...base, origin: "elite", parents: [4], main_parent: 4 })).toBe(
      "an exact copy (elite) of row 4 of generation 11: nothing changed",
    );
    expect(originText({ ...base, origin: "child", parents: [3, 15], main_parent: 3, other_parent: 15, crossed: false, n_mutated: 1 })).toBe(
      "child of rows 3 and 15 of generation 11 (not crossed: a copy of row 3), 1 of its 434 genes mutated",
    );
  });
  it("says where a generation 1 network came from (task 11.2)", () => {
    expect(firstGenerationNote({ origin: "random", mutated: null })).toBe("a random genome of generation 1: it has no parent");
    expect(firstGenerationNote(null)).toBe("a random genome of generation 1: it has no parent");
    expect(firstGenerationNote({ origin: "pretrained", mutated: 0 })).toBe("the pretrained network itself, in generation 1");
    expect(firstGenerationNote({ origin: "pretrained", mutated: 9 })).toBe(
      "a copy of the pretrained network with 9 genes nudged, in generation 1",
    );
  });
  it("counts mutated weights and biases", () => {
    const m = { weight_mutated: [[[true, false], [false, true]], [[true]]], bias_mutated: [[false, true], [false]] };
    expect(mutatedCounts(m)).toEqual({ weights: 3, biases: 1 });
  });
});

describe("bias rings (limitation L7.8)", () => {
  // The L7.8 Brief: a weight nudged +0.2, bias b1 +0.05, bias b2 -0.1, so D = 0.2 and c = +1, +0.25, -0.5.
  it("draws the Brief's worked example like the lines of the same nudges", () => {
    const r = 10;
    const b1 = mutationRing(0.05 / 0.2, true, false, r);
    expect(b1?.kind).toBe("pos");
    expect(b1?.width).toBeCloseTo(1.525, 12);
    expect(b1?.opacity).toBeCloseTo(0.3625, 12);
    expect(b1?.radius).toBeCloseTo(r + 2 + 1.525 / 2, 12);
    const b2 = mutationRing(-0.1 / 0.2, true, false, r);
    expect(b2?.kind).toBe("neg");
    expect(b2?.width).toBeCloseTo(2.45, 12);
    expect(b2?.opacity).toBeCloseTo(0.575, 12);
    const weight = mutationStroke(1, true, false);
    expect(mutationRing(1, true, false, r)).toMatchObject({ kind: weight.kind, width: weight.width, opacity: weight.opacity });
  });
  it("greys a bias from the second parent, draws a zero nudge at the thinnest, and nothing otherwise", () => {
    expect(mutationRing(0, false, true, 10)).toMatchObject({ kind: "other", width: 0.8, opacity: 0.5 });
    expect(mutationRing(0, true, false, 10)).toMatchObject({ kind: "pos", width: 0.6, opacity: 0.15 });
    expect(mutationRing(0.3, true, true, 10)?.kind).toBe("pos"); // mutation wins, as for a weight
    expect(mutationRing(0, false, false, 10)).toBeNull();
  });
  it("rings a bias's change between two checkpoints like changeStroke", () => {
    expect(changeRing(-1, 8)).toMatchObject({ kind: "neg", width: 4.3, opacity: 1, radius: 8 + 2 + 2.15 });
    expect(changeRing(0.25, 8)).toMatchObject({ kind: "pos", width: 1.525, opacity: 0.3625 });
    expect(changeRing(0, 8)).toBeNull();
  });
});
