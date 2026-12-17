import type { RunSummary } from "../api/generated";

// Which trained run a tour stop shows (task 12.4, ADR-095 D2). Run folders are never committed, so
// every machine holds different runs, or none: a stop names the study run it prefers and falls back
// step by step. A pure function of the server's run list (GET /api/runs), so it is tested alone.

/** What a stop asks for: a method, the run tags it prefers (best first) and how to train one. */
export interface RunWish {
  /** The run's method as the run list names it, for example "ppo" or "toy_xor". */
  method: string;
  /** Exact run tags, best first, for example "s9-default-s16" (Study S9's default PPO, seed 16). */
  prefer: readonly string[];
  /** The command that trains such a run (CLAUDE.md §6), shown when there is none. */
  train: string;
}

/**
 * How the run was found: the stop's own study run, the newest good run of the method, any run of
 * the method (for example the browser tests' small ones), or none.
 */
export type PickHow = "preferred" | "newest" | "any" | "none";

export interface RunPick {
  run: RunSummary | null;
  how: PickHow;
}

/** Newest first: a run id starts with its start time, YYYYMMDD-HHMMSS, so text order is time order. */
function newestFirst(runs: readonly RunSummary[]): RunSummary[] {
  return [...runs].sort((a, b) => (a.run_id < b.run_id ? 1 : a.run_id > b.run_id ? -1 : 0));
}

/** A run the tour can replay: it has a checkpoint. */
function usable(run: RunSummary): boolean {
  return run.checkpoints > 0 && run.last_unit !== null;
}

/** A finished run that no browser test made (their tags start with "e2e"). */
function good(run: RunSummary): boolean {
  return usable(run) && run.status === "completed" && !run.tag.startsWith("e2e");
}

/**
 * Pick the run for `wish`:
 * 1. the first preferred tag that has a usable run (the newest such run if a tag was run twice);
 * 2. else the newest completed run of the method with a checkpoint, not made by a browser test;
 * 3. else the newest run of the method with a checkpoint, whatever its state or tag;
 * 4. else none (the stop then shows `wish.train`).
 */
export function pickRun(runs: readonly RunSummary[], wish: RunWish): RunPick {
  const mine = newestFirst(runs.filter((r) => r.method === wish.method));
  for (const tag of wish.prefer) {
    const hit = mine.find((r) => r.tag === tag && usable(r));
    if (hit) return { run: hit, how: "preferred" };
  }
  const newest = mine.find(good);
  if (newest) return { run: newest, how: "newest" };
  const any = mine.find(usable);
  if (any) return { run: any, how: "any" };
  return { run: null, how: "none" };
}
