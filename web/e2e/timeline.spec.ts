import { expect, test, type Page } from "@playwright/test";

import { driveLoaded, expectBiasRings } from "./helpers";

// Step R1 (ADR-066): these tests use the All layout, whose views are about 620 px wide in a 1920 px
// window. In Playwright's default 1280 px window they would be about 412 px, where the Network view
// shows its compact summary instead of the diagram and the Environment folds its scenario fields.
test.use({ viewport: { width: 1920, height: 1080 } });

// The run timeline (task 5.9, ADR-042): scrubbing a driving run's checkpoints changes all three
// views together, and the replayed drive is the exam drive. global-setup.ts trains a small
// random-search run (3 units, tag "e2e"), and since limitation L6.9 a clone of 3 epochs; the
// newest completed one is used.

interface RunSummary {
  run_id: string;
  status: string;
}

const LABEL: Record<string, string> = {
  crashed: "Crashed",
  finished: "Finished",
  stalled: "Stalled",
  timeout: "Time limit",
};

async function searchRun(page: Page, method = "random_search"): Promise<{ runId: string; units: number[] }> {
  const { runs } = (await (await page.request.get("/api/runs")).json()) as { runs: RunSummary[] };
  const run = runs.find((r) => r.run_id.endsWith(`-${method}-e2e`) && r.status === "completed");
  expect(run, `an e2e run of ${method}`).toBeTruthy();
  const { units } = await (await page.request.get(`/api/runs/${run!.run_id}/checkpoints`)).json();
  expect(units.length).toBeGreaterThanOrEqual(4);
  return { runId: run!.run_id, units };
}

/** The first weight of the checkpoint's network, as the server sends it (4 decimals). */
async function firstWeight(page: Page, runId: string, unit: number): Promise<number> {
  const network = await (await page.request.get(`/api/runs/${runId}/checkpoints/${unit}`)).json();
  return network.weights[0][0][0];
}

async function openTimeline(page: Page, runId: string) {
  await page.goto("/#/experiment");
  await page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "All" }).click();
  await driveLoaded(page);
  await page.getByTestId("experiment-tab-timeline").click();
  await expect(page.getByTestId("timeline-run")).toBeEnabled({ timeout: 15_000 });
  await page.getByTestId("timeline-run").selectOption(runId);
  await expect(page.getByTestId("timeline-slider")).toBeVisible();
}

async function expectAllViewsAt(page: Page, runId: string, unit: number) {
  // Experiment view: the cursor and the label.
  await expect(page.getByTestId("timeline-label")).toHaveAttribute("data-unit", String(unit));
  await expect(page.getByTestId("live-cursor")).toHaveAttribute("data-unit", String(unit));
  // Environment view: the checkpoint drives the exam's 10 starts.
  await expect(page.getByTestId("select-policy").first()).toHaveValue("checkpoint");
  await expect(page.getByTestId("select-policy").first().locator("option:checked")).toContainText(`unit ${unit}`);
  await expect(page.getByTestId("select-car").first().locator("option")).toHaveCount(10);
  // Network view: the checkpoint's own weights.
  await expect(page.getByTestId("replay-banner")).toHaveAttribute("data-unit", String(unit));
  await expect(page.getByTestId("net-edge-0-0-0")).toHaveAttribute("data-weight", String(await firstWeight(page, runId, unit)));
}

test("scrubbing the timeline changes all three views consistently", async ({ page }) => {
  const { runId, units } = await searchRun(page);
  await openTimeline(page, runId);

  await page.getByTestId("timeline-slider").fill("0");
  await expectAllViewsAt(page, runId, units[0]);
  // The first checkpoint has nothing to compare with: lines show the weights.
  await expect(page.getByTestId("show-change")).toBeDisabled();
  await expect(page.getByTestId("network-legend")).toBeVisible();

  // Checkpoint 1 holds a new network (random search draws afresh): every line shows a change.
  await page.getByTestId("timeline-slider").fill("1");
  await expectAllViewsAt(page, runId, units[1]);
  const first = await (await page.request.get(`/api/runs/${runId}/checkpoints/${units[1]}/diff?from=${units[0]}`)).json();
  expect(first.max_abs_delta).toBeGreaterThan(0);
  await expect(page.getByTestId("net-edge-0-0-0")).toHaveAttribute("data-change", String(first.weight_change[0][0][0]));
  await expect(page.getByTestId("network-change-legend")).toContainText(`since unit ${units[0]}`);

  const last = units.length - 1;
  await page.getByTestId("timeline-slider").fill(String(last));
  await expectAllViewsAt(page, runId, units[last]);
  // Later checkpoints: the lines show what changed since the previous checkpoint.
  await expect(page.getByTestId("show-change")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("network-change-legend")).toContainText(`since unit ${units[last - 1]}`);
  const diff = await (
    await page.request.get(`/api/runs/${runId}/checkpoints/${units[last]}/diff?from=${units[last - 1]}`)
  ).json();
  await expect(page.getByTestId("net-edge-0-0-0")).toHaveAttribute("data-change", String(diff.weight_change[0][0][0]));
  await expectBiasRings(page, diff.bias_change as number[][]); // limitation L7.8
  await page.getByTestId("show-weights").click(); // "Lines show: Weights" (step N1)
  await expect(page.getByTestId("network-legend")).toBeVisible();
  await page.getByTestId("show-change").click();
  await expect(page.getByTestId("network-change-legend")).toBeVisible();

  // Another track: the same checkpoint is replayed there.
  await page.getByTestId("timeline-track").selectOption("hairpins_01");
  await expect(page.getByTestId("select-track").first()).toHaveValue("hairpins_01");
  await expect(page.getByTestId("replay-banner")).toHaveAttribute("data-unit", String(units[last]));
});

test("a replayed checkpoint drives exactly as its exam card says", async ({ page }) => {
  test.setTimeout(120_000);
  const { runId, units } = await searchRun(page);
  await openTimeline(page, runId);
  const unit = units[units.length - 1];
  await page.getByTestId("timeline-replay").click();
  await expect(page.getByTestId("replay-banner")).toHaveAttribute("data-unit", String(unit));
  await drivesAsItsCard(page);
});

test("an imitation run's epochs replay in all three views, and its clone drives as its exam card says", async ({ page }) => {
  // Limitation L6.9: until then no browser test opened a run that learned from a teacher.
  test.setTimeout(120_000);
  const { runId, units } = await searchRun(page, "imitation");
  expect(units).toEqual([0, 1, 2, 3]); // the untrained network, then one checkpoint per epoch
  await openTimeline(page, runId);
  await expect(page.getByTestId("live-chart")).toHaveAttribute("data-metric", "loss");
  await expect(page.getByTestId("live-point")).toHaveCount(3);

  await page.getByTestId("timeline-slider").fill("0");
  await expectAllViewsAt(page, runId, 0);
  await page.getByTestId("timeline-slider").fill("3");
  await expectAllViewsAt(page, runId, 3);
  await expect(page.getByTestId("network-change-legend")).toContainText("since unit 2");
  // Limitation L7.8: training moves every bias, so every neuron gets a ring coloured by its change.
  const diff = await (await page.request.get(`/api/runs/${runId}/checkpoints/3/diff?from=2`)).json();
  expect((diff.bias_change as number[][]).flat().some((c) => c !== 0)).toBe(true);
  await expectBiasRings(page, diff.bias_change as number[][]);
  await drivesAsItsCard(page);
});

/** Play the loaded replay to its end: each of the 10 cars must end as its row on the card says. */
async function drivesAsItsCard(page: Page) {
  const rows = page.getByTestId("timeline-card-row");
  await expect(rows).toHaveCount(10);

  await page.getByTestId("speed-8").first().click();
  await page.getByTestId("btn-play").first().click();
  await expect(page.getByTestId("btn-play").first()).toBeDisabled({ timeout: 90_000 }); // every car stopped

  // Each car's ending in the HUD is the one on the card.
  for (let car = 0; car < 10; car++) {
    const status = (await rows.nth(car).getAttribute("data-status"))!;
    await rows.nth(car).click();
    await expect(page.getByTestId("select-car").first()).toHaveValue(String(car));
    await expect(page.getByTestId("hud-status").first()).toHaveText(LABEL[status]);
  }
}

test("a start shift moves and turns every replayed car, and the expert can drive the same starts", async ({ page }) => {
  // Task 6.5, ADR-048: the shift is sent with the replay; the network then sees the turned start.
  const { runId, units } = await searchRun(page);
  await openTimeline(page, runId);
  const unit = units[units.length - 1];
  await page.getByTestId("timeline-replay").click();
  await expect(page.getByTestId("timeline-card-row")).toHaveCount(10);
  await expect(page.getByTestId("timeline-shift-expert")).toBeDisabled(); // no shift yet

  await page.getByTestId("timeline-shift-lateral").fill("-3");
  await page.getByTestId("timeline-shift-heading").fill("15");
  await page.getByTestId("timeline-replay").click();
  await expect(page.getByTestId("timeline-replay")).toBeDisabled(); // this checkpoint and shift are loaded
  await expect(page.getByTestId("timeline-card-shifted")).toBeVisible();
  await expect(page.getByTestId("timeline-card-row")).toHaveCount(0);
  await expect(page.getByTestId("replay-banner")).toHaveAttribute("data-unit", String(unit));
  // Heading error input = 15° / 180° = 0.0833 at the start (the car barely turns in one step).
  await page.getByTestId("btn-step").first().click();
  await expect
    .poll(async () => Number(await page.getByTestId("net-input-6").getAttribute("data-value")))
    .toBeCloseTo(15 / 180, 2);

  await page.getByTestId("timeline-shift-expert").click();
  await expect(page.getByTestId("select-policy").first()).toHaveValue("expert");
  await expect(page.getByTestId("select-car").first().locator("option")).toHaveCount(10);
  await expect(page.getByTestId("timeline-shift-expert")).toBeDisabled();
});

test("a run list that could not be loaded is forgotten once a list arrives", async ({ page }) => {
  // Limitation L5.5: one broken request left "Could not load" in place of the whole dashboard.
  const { runId } = await searchRun(page);
  let broken = 0; // how many of the next requests for the list break
  await page.route("**/api/runs", (route) => (broken-- > 0 ? route.abort() : route.continue()));
  await page.goto("/#/experiment");
  await expect(page.getByTestId("toylab-summary")).toBeVisible({ timeout: 15_000 }); // the first tab has its list
  broken = 1; // the Timeline's own first request
  await page.getByTestId("experiment-tab-timeline").click();
  const picker = page.getByTestId("timeline-run");
  const refresh = page.getByRole("button", { name: "Refresh list" });
  // The development page asks twice at the start, so the second request may already bring the list.
  await expect(async () => {
    if (await picker.isDisabled()) await refresh.click();
    await expect(picker).toBeEnabled({ timeout: 2_000 });
  }).toPass({ timeout: 15_000 });
  await picker.selectOption(runId);
  await expect(page.getByTestId("timeline-slider")).toBeVisible();
  await expect(page.getByText("Could not load")).toHaveCount(0);
  await expect(page.getByTestId("timeline-error")).toHaveCount(0);

  // Refreshing fails: the page says so and keeps the list and the dashboard it has.
  broken = 1;
  await refresh.click();
  await expect(page.getByTestId("timeline-error")).toContainText("Could not refresh the list");
  await expect(page.getByTestId("timeline-slider")).toBeVisible();
  await expect(picker).toHaveValue(runId);
  await refresh.click();
  await expect(page.getByTestId("timeline-error")).toHaveCount(0);
});
