import { describe, expect, it } from "vitest";

import { atOrBefore, configText, configValue, countOf, methodLabel, percent, replayTracks, statusKind } from "./runSummary";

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
    expect([methodLabel("reinforce"), methodLabel("actor_critic"), methodLabel("ppo")]).toEqual([
      "REINFORCE",
      "actor-critic",
      "PPO",
    ]);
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
    // the RL methods (task 10.7b): cars, gamma, sigma_0, the actor's optimizer; PPO's own settings
    const rl = {
      seed: 2,
      network: { layer_sizes: [7, 16, 16, 2] },
      environment: { cars: 20 },
      returns: { gamma: 0.99 },
      policy: { initial_std: 0.5 },
      optimizer: { name: "adam", learning_rate: 0.001 },
    };
    expect(configText("reinforce", rl)).toBe("seed 2 · 7 → 16 → 16 → 2 · 20 cars per update · γ 0.99 · σ₀ 0.5 · adam lr 0.001");
    expect(
      configText("ppo", {
        ...rl,
        optimizer: { name: "adam", learning_rate: 0.0003 },
        ppo: { gae_lambda: 0.95, clip_epsilon: 0.2, epochs: 10, minibatches: 32 },
      }),
    ).toBe("seed 2 · 7 → 16 → 16 → 2 · 20 cars per update · γ 0.99 · σ₀ 0.5 · adam lr 0.0003 · λ 0.95, ε 0.2, 10 × 32");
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

  it("offers the exam's tracks, and the server's own only when it has none of them (task 12.1)", () => {
    const exam = ["train_loop_01", "hairpins_01"];
    expect(replayTracks(exam, ["hairpins_01", "monza_cw", "train_loop_01"])).toEqual(exam);
    expect(replayTracks(exam, [])).toEqual(exam); // the server's list has not arrived yet
    expect(replayTracks(exam, ["gentle_01", "gentle_01_mirror"])).toEqual(["gentle_01", "gentle_01_mirror"]);
  });
});
