import { describe, expect, it } from "vitest";

import { atOrBefore, configText, configValue, countOf, methodLabel, percent, statusKind } from "./runSummary";

describe("the Timeline's run summary (step X2)", () => {
  it("picks the newest unit at or before a generation (the Brief's examples)", () => {
    const examined = [1, 5, 12, 30];
    expect(atOrBefore(examined, 20)).toBe(12);
    expect(atOrBefore(examined, 3)).toBe(1);
    expect(atOrBefore(examined, 30)).toBe(30);
    expect(atOrBefore(examined, 0)).toBeNull();
    // an S6 run examined only its last generation
    expect(atOrBefore([117], 50)).toBeNull();
    // the order of the list does not matter
    expect(atOrBefore([30, 1, 12, 5], 29)).toBe(12);
  });

  it("names the method in words", () => {
    expect(methodLabel("ga")).toBe("genetic algorithm");
    expect(methodLabel("es")).toBe("evolution strategies");
    expect(methodLabel("neat")).toBe("NEAT");
    expect(methodLabel("random_search")).toBe("random search");
    expect(methodLabel("toy_xor")).toBe("toy · xor");
    expect(methodLabel("something_new")).toBe("something new");
  });

  it("says a run's settings in one line, only those it has", () => {
    const ga = {
      seed: 3,
      network: { layer_sizes: [7, 8, 2] },
      population: { size: 50, elite: 2 },
      selection: { tournament_size: 3 },
      variation: { crossover_rate: 0.5, mutation_rate: 0.1, mutation_strength: 0.2 },
    };
    expect(configText("ga", ga)).toBe(
      "seed 3 · 7 → 8 → 2 · 50 networks, 2 elites · tournament of 3 · crossover 0.5 · mutation 0.1 × σ 0.2",
    );
    expect(configText("imitation", { seed: 0, data: { dataset: "expert-default" }, optim: { name: "adam", lr: 0.001 } })).toBe(
      "seed 0 · data expert-default · adam lr 0.001",
    );
    const es = {
      seed: 90,
      network: { layer_sizes: [7, 16, 16, 2] },
      es: { population: 50, sigma: 0.1, antithetic: true, shaping: "centered_ranks" },
      optimizer: { name: "adam", learning_rate: 0.02 },
      fitness: { formula: "time_bonus" },
    };
    expect(configText("es", es)).toBe(
      "seed 90 · 7 → 16 → 16 → 2 · 50 nudges of σ 0.1 · centered ranks · adam lr 0.02 · fitness time_bonus",
    );
    // a NEAT run (task 9B.4a): no layer sizes, its population, species target and growth rates
    const neat = {
      seed: 1,
      population: { size: 50 },
      speciation: { target_species: 10 },
      mutation: { add_node_rate: 0.03, add_connection_rate: 0.05 },
      fitness: { formula: "time_bonus" },
    };
    expect(configText("neat", neat)).toBe(
      "seed 1 · 50 genomes, growing from 7 → 2 · about 10 species · add node 0.03, add wire 0.05 · fitness time_bonus",
    );
    expect(configText("random_search", { budget: { units: 200 } })).toBe("200 units");
    expect(configText("scripted_expert", {})).toBe("");
    expect(configValue({ a: { b: 1 } }, "a.b")).toBe(1);
    expect(configValue({ a: 1 }, "a.b")).toBeUndefined();
  });

  it("shows a status as a chip kind and a rate as a share of the episodes", () => {
    expect(["running", "completed", "diverged", "failed", "killed"].map(statusKind)).toEqual(["run", "ok", "bad", "bad", "idle"]);
    // held-out completion 0.275 over 40 episodes: 28 %, 11 of 40
    expect(percent(0.275)).toBe("28 %");
    expect(countOf(0.275, 40)).toBe(11);
  });
});
