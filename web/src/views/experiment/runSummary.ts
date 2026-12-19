// Pure helpers for the Timeline's run summary (step X2): a run's method in words, its settings in
// one line, and which of a run's units belongs to a chosen moment. Nothing here computes a
// network output or a statistic; the numbers come from the server (ADR-012).

import type { ChipKind } from "../../components/ui/controls";

const METHOD_LABEL: Record<string, string> = {
  ga: "genetic algorithm",
  es: "evolution strategies",
  neat: "NEAT",
  reinforce: "REINFORCE",
  actor_critic: "actor-critic",
  ppo: "PPO",
  random_search: "random search",
  imitation: "imitation (cloning)",
  dagger: "DAgger",
  random_network: "random network",
  hand_neuron: "hand-wired neuron",
  two_neurons: "two hand-wired neurons",
  scripted_expert: "scripted expert",
  racing_expert: "racing expert",
  racing_expert_full: "full-power racing expert",
};

/** The reinforcement learners (task 10.7b): one unit is one policy update. */
export const RL_METHODS: readonly string[] = ["reinforce", "actor_critic", "ppo"];

/** Whether `method` is a reinforcement learner. */
export function isRlMethod(method: string): boolean {
  return RL_METHODS.includes(method);
}

/** A run's method in words: "genetic algorithm", "toy · xor", or the name with spaces. */
export function methodLabel(method: string): string {
  if (method.startsWith("toy_")) return `toy · ${method.slice(4)}`;
  return METHOD_LABEL[method] ?? method.replaceAll("_", " ");
}

/** A value deep inside a run's config by a dotted path ("population.size"), or undefined. */
export function configValue(config: Record<string, unknown>, path: string): unknown {
  let at: unknown = config;
  for (const part of path.split(".")) {
    if (typeof at !== "object" || at === null) return undefined;
    at = (at as Record<string, unknown>)[part];
  }
  return at;
}

/**
 * The settings that tell runs of one method apart, in one line, e.g. "seed 3 · 7 → 8 → 2 · 50
 * networks, 2 elites · tournament of 3". Only the settings the config has are named.
 */
export function configText(method: string, config: Record<string, unknown>): string {
  const v = (path: string) => configValue(config, path);
  const parts: string[] = [];
  if (typeof v("seed") === "number") parts.push(`seed ${v("seed")}`);
  const sizes = v("network.layer_sizes");
  if (Array.isArray(sizes)) parts.push(sizes.join(" → "));
  if (method === "ga") {
    if (v("population.size") !== undefined) parts.push(`${v("population.size")} networks, ${v("population.elite")} elites`);
    if (v("selection.tournament_size") !== undefined) parts.push(`tournament of ${v("selection.tournament_size")}`);
    if (v("variation.crossover_rate") !== undefined) parts.push(`crossover ${v("variation.crossover_rate")}`);
    if (v("variation.mutation_rate") !== undefined)
      parts.push(`mutation ${v("variation.mutation_rate")} × σ ${v("variation.mutation_strength")}`);
    if (typeof v("fitness.formula") === "string") parts.push(`fitness ${v("fitness.formula")}`);
  } else if (method === "es") {
    if (v("es.population") !== undefined) parts.push(`${v("es.population")} nudges of σ ${v("es.sigma")}`);
    if (typeof v("es.shaping") === "string") parts.push(String(v("es.shaping")).replaceAll("_", " "));
    if (v("optimizer.name") !== undefined) parts.push(`${v("optimizer.name")} lr ${v("optimizer.learning_rate")}`);
    if (typeof v("fitness.formula") === "string") parts.push(`fitness ${v("fitness.formula")}`);
  } else if (method === "neat") {
    if (v("population.size") !== undefined) parts.push(`${v("population.size")} genomes, growing from 7 → 2`);
    if (v("speciation.target_species") !== undefined && v("speciation.target_species") !== null)
      parts.push(`about ${v("speciation.target_species")} species`);
    if (v("mutation.add_node_rate") !== undefined)
      parts.push(`add node ${v("mutation.add_node_rate")}, add wire ${v("mutation.add_connection_rate")}`);
    if (typeof v("fitness.formula") === "string") parts.push(`fitness ${v("fitness.formula")}`);
  } else if (isRlMethod(method)) {
    if (v("environment.cars") !== undefined) parts.push(`${v("environment.cars")} cars per update`);
    if (v("returns.gamma") !== undefined) parts.push(`γ ${v("returns.gamma")}`);
    if (v("policy.initial_std") !== undefined) parts.push(`σ₀ ${v("policy.initial_std")}`);
    if (v("optimizer.name") !== undefined) parts.push(`${v("optimizer.name")} lr ${v("optimizer.learning_rate")}`);
    if (v("ppo.gae_lambda") !== undefined)
      parts.push(`λ ${v("ppo.gae_lambda")}, ε ${v("ppo.clip_epsilon")}, ${v("ppo.epochs")} × ${v("ppo.minibatches")}`);
  } else if (method === "imitation" || method === "dagger") {
    if (v("data.dataset") !== undefined) parts.push(`data ${v("data.dataset")}`);
    if (v("optim.name") !== undefined) parts.push(`${v("optim.name")} lr ${v("optim.lr")}`);
  } else if (method === "random_search") {
    if (v("budget.units") !== undefined) parts.push(`${v("budget.units")} units`);
  }
  return parts.join(" · ");
}

/**
 * The newest of `units` at or before `at`: e(g) = max{u ∈ units : u ≤ g}, or null when there is
 * none. It picks the exam card and the champion to replay for a chosen generation.
 */
export function atOrBefore(units: readonly number[], at: number): number | null {
  let best: number | null = null;
  for (const u of units) if (u <= at && (best === null || u > best)) best = u;
  return best;
}

/** The status chip's kind: running live, completed fine, diverged or failed bad, anything else idle. */
export function statusKind(status: string): ChipKind {
  if (status === "running") return "run";
  if (status === "completed") return "ok";
  if (status === "diverged" || status === "failed") return "bad";
  return "idle";
}

/** A share 0..1 as a whole percentage, "28 %". */
export function percent(share: number): string {
  return `${Math.round(share * 100)} %`;
}

/** How many of `n` episodes a rate stands for: ⌊rate · n + ½⌋. */
export function countOf(rate: number, n: number): number {
  return Math.round(rate * n);
}

/**
 * The tracks the Timeline offers: the exam card's, or, when the server offers none of them
 * (`nd serve --tracks-dir tracks/generated`, Study S11's roads), the server's own.
 */
export function replayTracks(onCard: readonly string[], served: readonly string[]): readonly string[] {
  return served.length === 0 || onCard.some((t) => served.includes(t)) ? onCard : served;
}
