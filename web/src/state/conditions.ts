import type { Conditions } from "../api/generated";

// Changed conditions for a live drive (limitation L12.8, ADR-144, api v1.50): the car's grip, drag
// and brakes times a factor, and sensor noise sigma in metres drawn from Study S12's stream (seed,
// repeat). The server builds the world and the noise; these helpers only decide what to ask for
// and how to say it. Since api v1.52 (limitation LV.10, ADR-155) also the top speed and the engine.

/** The car's factors, in the order the boxes and the sentences name them. */
export const FACTORS = ["grip", "drag", "brakes", "top_speed", "engine"] as const;
export type Factor = (typeof FACTORS)[number];

/** A factor's name in words: "top speed" for `top_speed`. */
export function factorWords(name: Factor): string {
  return name.replace("_", " ");
}

/** Normal conditions: every factor 1, exact sensors, S12's noise seed ready for when noise is set. */
export const NORMAL: Conditions = {
  grip: 1,
  drag: 1,
  brakes: 1,
  top_speed: 1,
  engine: 1,
  noise_m: 0,
  noise_seed: 122,
  noise_repeat: 0,
};

/** Drivers that read the sensors, so sensor noise changes what they do. */
export function readsSensors(policy: string): boolean {
  return policy === "neuron" || policy === "random_networks" || policy === "checkpoint";
}

/** True when `c` changes nothing: every factor 1 and no noise. */
export function isNormal(c: Conditions): boolean {
  return FACTORS.every((name) => c[name] === 1) && c.noise_m === 0;
}

/**
 * The changed conditions `policy` can drive under: none for a raced generation (it shows the GA's
 * own scores), no sensor noise for drivers that do not read the sensors, and null when nothing is
 * changed. So conditions carry over from one driver to the next without a refusal.
 */
export function conditionsFor(policy: string, conditions: Conditions | null | undefined): Conditions | null {
  if (!conditions || policy === "population") return null;
  const kept = readsSensors(policy) ? conditions : { ...conditions, noise_m: 0 };
  return isNormal(kept) ? null : kept;
}

/** Whether two requests ask for the same conditions (null and normal are the same). */
export function sameConditions(a: Conditions | null, b: Conditions | null): boolean {
  const x = a ?? NORMAL;
  const y = b ?? NORMAL;
  if (isNormal(x) && isNormal(y)) return true;
  const noise = x.noise_m === 0 || (x.noise_seed === y.noise_seed && x.noise_repeat === y.noise_repeat);
  return FACTORS.every((name) => x[name] === y[name]) && x.noise_m === y.noise_m && noise;
}

/** In words, only what is changed: "brakes × 0.5, sensor noise 4 m (seed 122, repeat 2)"; "" for none. */
export function describeConditions(c: Conditions | null): string {
  if (c === null) return "";
  const parts: string[] = [];
  for (const name of FACTORS) if (c[name] !== 1) parts.push(`${factorWords(name)} × ${c[name]}`);
  if (c.noise_m > 0) parts.push(`sensor noise ${c.noise_m} m (seed ${c.noise_seed}, repeat ${c.noise_repeat})`);
  return parts.join(", ");
}
