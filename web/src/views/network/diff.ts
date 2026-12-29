import { signOf, type Sign } from "./networkLayout";

// How the Network view draws what changed between two checkpoints (task 5.9, ADR-042). The
// server sends each weight's change as c = delta / M, between -1 and 1, where delta is the new
// weight minus the old and M the largest |delta| in the network; this only turns c into a line.

export interface ChangeStroke {
  /** "pos": the weight increased (blue), "neg": it decreased (orange), null: unchanged. */
  sign: Sign | null;
  width: number;
  opacity: number;
}

/**
 * The line for a weight whose change is `c`: colour by direction, thickness and strength by |c|
 * (the most-changed weight, |c| = 1, at full strength). An unchanged weight is not drawn, so a
 * checkpoint where learning kept the old network shows an empty diagram.
 * Example: c = 0.25 gives a blue line 1.525 px wide at opacity 0.3625; c = -1 an orange line
 * 4.3 px wide at opacity 1; c = 0 nothing.
 */
export function changeStroke(c: number): ChangeStroke {
  const a = Math.min(1, Math.abs(c));
  if (a === 0) return { sign: null, width: 0, opacity: 0 };
  return { sign: signOf(c), width: 0.6 + 3.7 * a, opacity: 0.15 + 0.85 * a };
}

/** The checkpoint before `unit` among `units` (in any order), or null for the first one. */
export function previousCheckpoint(units: readonly number[], unit: number): number | null {
  let best: number | null = null;
  for (const u of units) if (u < unit && (best === null || u > best)) best = u;
  return best;
}

// ── a GA network's mutation since its parent (task 7.8, ADR-060) ─────────────────────────────

/** A line of the mutation diff: "pos" / "neg" a mutated weight, "other" a gene from the second parent. */
export interface MutationStroke {
  kind: Sign | "other" | null;
  width: number;
  opacity: number;
}

/** A gene from the other parent that mutation left alone: thin, grey and dashed (see styles/network.css). */
export const OTHER_PARENT_STROKE: MutationStroke = { kind: "other", width: 0.8, opacity: 0.5 };

/**
 * The line for one weight of the mutation diff: a mutated weight like a checkpoint change
 * (`c` = nudge / largest nudge), a gene taken from the other parent grey, a gene inherited unchanged
 * from the main parent not at all. Mutation wins when a gene is both. Example: c = -1, mutated:
 * an orange line 4.3 px wide; c = 0, from the other parent: the grey line; c = 0 otherwise: nothing.
 */
export function mutationStroke(c: number, mutated: boolean, fromOther: boolean): MutationStroke {
  if (mutated) {
    const s = changeStroke(c);
    // a nudge of exactly 0 (strength 0) still counts as mutated: draw it at the thinnest
    return { kind: s.sign ?? "pos", width: s.sign === null ? 0.6 : s.width, opacity: s.sign === null ? 0.15 : s.opacity };
  }
  return fromOther ? OTHER_PARENT_STROKE : { kind: null, width: 0, opacity: 0 };
}

/** The ring around a neuron that shows how its bias changed (limitation L7.8, ADR-128). */
export interface BiasRing {
  /** "pos": raised (blue), "neg": lowered (orange), "other": from the second parent (grey, dashed). */
  kind: Sign | "other";
  width: number;
  opacity: number;
  /** The ring's radius: its inside edge stays 2 px outside the neuron's circle of radius r. */
  radius: number;
}

const RING_GAP = 2;

function ring(kind: Sign | "other", width: number, opacity: number, r: number): BiasRing {
  return { kind, width, opacity, radius: r + RING_GAP + width / 2 };
}

/**
 * The ring of a neuron's bias in the mutation diff, drawn exactly like a weight's line with the
 * same gene: `c` = nudge / largest nudge of the whole genome. Mutated: blue up, orange down, width
 * 0.6 + 3.7·|c| and strength 0.15 + 0.85·|c|; from the second parent: the grey dashed ring; else none.
 * Example (the L7.8 Brief): c = 0.25 gives a blue ring 1.525 px wide at 0.3625, c = -0.5 an
 * orange one 2.45 px at 0.575.
 */
export function mutationRing(c: number, mutated: boolean, fromOther: boolean, r: number): BiasRing | null {
  const m = mutationStroke(c, mutated, fromOther);
  return m.kind === null ? null : ring(m.kind, m.width, m.opacity, r);
}

/** The ring of a neuron's bias between two checkpoints: `c` = change / largest change, as `changeStroke`; none when unchanged. */
export function changeRing(c: number, r: number): BiasRing | null {
  const s = changeStroke(c);
  return s.sign === null ? null : ring(s.sign, s.width, s.opacity, r);
}

/** How many weights and biases a mutation diff marks as mutated (only weights are lines). */
export function mutatedCounts(m: {
  weight_mutated: boolean[][][];
  bias_mutated: boolean[][];
}): { weights: number; biases: number } {
  const weights = m.weight_mutated.flat(2).filter(Boolean).length;
  const biases = m.bias_mutated.flat().filter(Boolean).length;
  return { weights, biases };
}

/**
 * One sentence on a network of generation 1, which has no parent in its run (task 11.2): `step` is
 * its ancestry step, or null when the run records none (then it was random: starting from a
 * pretrained network came after the lineage). Example: 9 nudged genes give "a copy of the
 * pretrained network with 9 genes nudged, in generation 1".
 */
export function firstGenerationNote(step: { origin: string; mutated: number | null } | null): string {
  if (step?.origin !== "pretrained") return "a random genome of generation 1: it has no parent";
  if (!step.mutated) return "the pretrained network itself, in generation 1";
  return `a copy of the pretrained network with ${step.mutated} gene${step.mutated === 1 ? "" : "s"} nudged, in generation 1`;
}

/**
 * One sentence on where a GA network came from, with the parents' ranks in their generation
 * (`parents_rank` is 0-based, shown from 1) and how many of its N genes came from where (step N1).
 * Example: a crossed child of rows 3 and 15 (ranks 0 and 3) that took 204 of 434 genes from row 15
 * and had 9 mutated: "child of rows 3 and 15 of generation 11 (ranks 1 and 4; crossed: 230 genes
 * from row 3, 204 from row 15), 9 of its 434 genes mutated".
 */
export function originText(m: {
  origin: "elite" | "child";
  unit: number;
  parents: number[];
  parents_rank?: number[];
  crossed: boolean | null;
  main_parent: number;
  other_parent: number | null;
  n_genes: number;
  n_mutated: number;
  n_from_other: number;
}): string {
  const before = m.unit - 1;
  const rank = (i: number): number | null => {
    const r = m.parents_rank?.[i];
    return r === undefined ? null : r + 1;
  };
  const one = (i: number) => (rank(i) === null ? "" : ` (rank ${rank(i)})`);
  if (m.origin === "elite") return `an exact copy (elite) of row ${m.parents[0]}${one(0)} of generation ${before}: nothing changed`;
  const genes = `${m.n_mutated} of its ${m.n_genes} genes mutated`;
  const [a, b] = m.parents;
  if (a === b) return `child of row ${a}${one(0)} of generation ${before} with itself, ${genes}`;
  const parents = `child of rows ${a} and ${b} of generation ${before}`;
  const ranks = rank(0) === null || rank(1) === null ? "" : `ranks ${rank(0)} and ${rank(1)}; `;
  if (!m.crossed) return `${parents} (${ranks}not crossed: a copy of row ${a}), ${genes}`;
  const fromMain = m.n_genes - m.n_from_other;
  return `${parents} (${ranks}crossed: ${fromMain} genes from row ${m.main_parent}, ${m.n_from_other} from row ${m.other_parent}), ${genes}`;
}

/**
 * Where a network of the random-networks driver came from (limitation LV.2). Without a seed Python
 * draws the networks from seed 0 (`server/live.py`), so the sentence says 0.
 * Example, no seed: "a random network: its weights were drawn from seed 0 and never trained".
 */
export function randomOriginText(seed: number | null): string {
  return `a random network: its weights were drawn from seed ${seed ?? 0} and never trained`;
}
