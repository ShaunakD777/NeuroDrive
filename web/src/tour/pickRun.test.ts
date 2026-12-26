import { describe, expect, it } from "vitest";

import type { RunSummary } from "../api/generated";
import { pickRun, type RunWish } from "./pickRun";

function run(id: string, method: string, tag: string, more: Partial<RunSummary> = {}): RunSummary {
  return {
    run_id: `${id}-${method}-${tag}`,
    method,
    tag,
    status: "completed",
    checkpoints: 5,
    last_unit: 300,
    started_at: "",
    ended_at: null,
    sweep: null,
    study: null,
    ...more,
  };
}

const PPO: RunWish = { method: "ppo", prefer: ["s9-default-s16", "s9-default-s18"], train: "nd train ppo" };

describe("pickRun (task 12.4, ADR-095 D2)", () => {
  it("takes the first preferred study run that is there, ahead of newer runs", () => {
    const runs = [
      run("20261216-100000", "ppo", "e2e"),
      run("20261215-090000", "ppo", "s9-default-s18"),
      run("20261215-080000", "ppo", "s9-default-s16"),
      run("20261216-090000", "ppo", "s10-ppo-s20"),
    ];
    const pick = pickRun(runs, PPO);
    expect(pick.how).toBe("preferred");
    expect(pick.run?.tag).toBe("s9-default-s16");
  });

  it("goes down the preferred list when the first one is missing or has no checkpoint", () => {
    const runs = [
      run("20261215-080000", "ppo", "s9-default-s16", { checkpoints: 0, last_unit: null }),
      run("20261215-090000", "ppo", "s9-default-s18"),
    ];
    expect(pickRun(runs, PPO).run?.tag).toBe("s9-default-s18");
  });

  it("takes the newest of a tag that was run twice", () => {
    const runs = [run("20261215-080000", "ppo", "s9-default-s16"), run("20261217-080000", "ppo", "s9-default-s16")];
    expect(pickRun(runs, PPO).run?.run_id).toBe("20261217-080000-ppo-s9-default-s16");
  });

  it("falls back to the newest completed run with checkpoints, never a browser test's", () => {
    const runs = [
      run("20261217-120000", "ppo", "e2e"), // newest of all, but a test run
      run("20261217-110000", "ppo", "default", { status: "running" }),
      run("20261217-100000", "ppo", "default", { checkpoints: 0, last_unit: null }),
      run("20261216-100000", "ppo", "default"),
      run("20261215-100000", "ppo", "older"),
      run("20261218-100000", "ga", "default"), // another method
    ];
    const pick = pickRun(runs, PPO);
    expect(pick.how).toBe("newest");
    expect(pick.run?.run_id).toBe("20261216-100000-ppo-default");
  });

  it("then takes any run of the method that has a checkpoint (the tests' own small runs)", () => {
    const runs = [
      run("20261217-120000", "ppo", "e2e"),
      run("20261217-130000", "ppo", "e2e2", { checkpoints: 0, last_unit: null }),
      run("20261218-100000", "ga", "default"),
    ];
    const pick = pickRun(runs, PPO);
    expect(pick.how).toBe("any");
    expect(pick.run?.run_id).toBe("20261217-120000-ppo-e2e");
  });

  it("finds none when the method has no run with a checkpoint", () => {
    expect(pickRun([], PPO)).toEqual({ run: null, how: "none" });
    expect(pickRun([run("20261218-100000", "ga", "s9-default-s16")], PPO)).toEqual({ run: null, how: "none" });
  });
});
