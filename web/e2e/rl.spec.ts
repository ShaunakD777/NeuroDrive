import { expect, test, type Page } from "@playwright/test";

import { drivePast, pause } from "./helpers";

// The reinforcement-learning views (task 10.8, ADR-086). global-setup.ts trains a 3-update PPO run
// of the shipped config (tag "e2e"): its Timeline shows the policy's spread σ, and a replayed
// checkpoint brings its critic, so the look-back strip has rewards, values and returns.
test.use({ viewport: { width: 1600, height: 1000 } });

async function ppoRun(page: Page): Promise<string> {
  const { runs } = (await (await page.request.get("/api/runs")).json()) as { runs: { run_id: string; status: string }[] };
  const found = runs.filter((r) => r.run_id.endsWith("-ppo-e2e") && r.status === "completed");
  expect(found.length, "an e2e PPO run").toBeGreaterThan(0);
  return found[0]!.run_id;
}

async function openRun(page: Page) {
  const runId = await ppoRun(page);
  await page.goto("/#/experiment");
  await page.getByTestId("experiment-tab-timeline").click();
  await expect(page.getByTestId("timeline-run")).toBeEnabled({ timeout: 15_000 });
  await page.getByTestId("timeline-run").selectOption(runId);
  await expect(page.getByTestId("timeline-slider")).toBeVisible();
}

const trailValues = async (page: Page) =>
  ((await page.getByTestId("environment-canvas").first().getAttribute("data-trail-values")) ?? "")
    .split(",")
    .filter((v) => v !== "")
    .map(Number);

test("a PPO run's Timeline shows σ per update, and a click there moves the checkpoint", async ({ page }) => {
  await openRun(page);
  const chart = page.getByTestId("policy-std");
  await expect(chart).toHaveAttribute("data-points", "3");
  await expect(page.getByTestId("policy-std-steer")).toBeVisible();
  await expect(page.getByTestId("policy-std-throttle")).toBeVisible();
  await expect(page.getByTestId("policy-std-bounds")).toContainText("kept between 0.05 and 1");
  const hit = (await page.getByTestId("policy-std-hit").boundingBox())!;
  await page.getByTestId("policy-std-hit").click({ position: { x: (hit.width * 2) / 3, y: 40 } }); // update 2 of 0-3
  await expect(page.getByTestId("timeline-label")).toHaveAttribute("data-unit", "2");
  await expect(page.getByTestId("policy-std-cursor")).toHaveAttribute("data-unit", "2");
});

test("a replayed checkpoint shows the reward, the critic's value and the real return of every step", async ({ page }) => {
  await openRun(page);
  await page.getByTestId("timeline-slider").fill("2");
  await expect(page.getByTestId("timeline-label")).toHaveAttribute("data-unit", "2");
  await expect(page.getByTestId("timeline-replay")).toHaveText(/Replaying/);
  await page.goto("/#/environment"); // only the hash changes: the live session keeps the replay
  await page.getByTestId("speed-4").click();
  await page.getByTestId("btn-play").click();
  await expect(page.getByTestId("strip-value")).toBeVisible();
  await expect(page.getByTestId("strip-return")).toHaveCount(0); // while playing it would change every step
  await expect(page.getByTestId("strip-return-label")).toContainText("pause to see");
  await drivePast(page, 20);
  await pause(page);
  const returns = page.getByTestId("strip-return");
  await expect(returns).toBeVisible();
  await expect(page.getByTestId("strip-advantage")).toBeVisible();

  // the looked-at step, in words: reward, what the critic expected, what the car got, the gap
  await page.getByTestId("trail-slider").fill("2");
  const score = page.getByTestId("trail-score");
  await expect(score).toContainText(/Reward [+−]\d.*the critic expected .* from here on; the car got .*\(advantage [+−]/);
  const numbers = ((await score.textContent()) ?? "").replaceAll("−", "-");
  const read = (pattern: RegExp) => Number(pattern.exec(numbers)![1]);
  const gap = read(/the car got (-?[\d.]+)/) - read(/expected (-?[\d.]+)/);
  expect(read(/advantage \+?(-?[\d.]+)/)).toBeCloseTo(gap, 1);

  // the trail's colour: each choice colours every point; the key on the track says which
  expect(await trailValues(page)).toEqual([]);
  await page.getByTestId("trail-colour").selectOption("reward");
  await expect(page.getByTestId("trail-legend")).toContainText("coloured by the step reward");
  await expect.poll(async () => (await trailValues(page)).length).toBeGreaterThan(5);
  const byReward = await trailValues(page);
  await page.getByTestId("trail-colour").selectOption("value");
  await expect(page.getByTestId("trail-legend")).toContainText("coloured by the critic's value");
  await expect.poll(() => trailValues(page)).not.toEqual(byReward);
  expect(Math.max(...(await trailValues(page)).map(Math.abs))).toBeCloseTo(1, 6);
});

test("a driver without a critic still shows its reward and return, and offers no value", async ({ page }) => {
  await page.goto("/#/environment");
  await page.getByTestId("select-policy").selectOption("expert");
  await expect(page.getByTestId("select-policy")).toHaveValue("expert");
  for (let t = 1; t <= 5; t++) {
    await page.getByTestId("btn-step").click();
    await expect(page.getByTestId("hud-step")).toHaveText(String(t));
  }
  await expect(page.getByTestId("strip-return")).toHaveAttribute("data-tail", "cut");
  await expect(page.getByTestId("strip-value")).toHaveCount(0);
  await expect(page.getByTestId("trail-colour").locator("option[value=value]")).toHaveAttribute("disabled", "");
  await page.getByTestId("trail-slider").fill("3");
  await expect(page.getByTestId("trail-score")).toContainText("so far");
  await expect(page.getByTestId("trail-score")).not.toContainText("critic");
});
