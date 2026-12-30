import { expect, test, type Page } from "@playwright/test";

import { chooseDriver, driveLoaded, scenarioReady } from "./helpers";

// Changed conditions (limitation L12.8, ADR-144, api v1.50): the Timeline replays a checkpoint
// with a changed car or noisy sensors, as Study S12 drove them, and the Environment view's scenario
// bar shows and changes them. The server builds the changed world; the boxes in the scenario bar
// show what the server's scenario says, so they prove the server took the change. global-setup.ts
// trains the small random-search run (tag "e2e") used here.

test.use({ viewport: { width: 1920, height: 1080 } }); // the All layout, as timeline.spec.ts

interface RunSummary {
  run_id: string;
  status: string;
}

async function searchRun(page: Page): Promise<string> {
  const { runs } = (await (await page.request.get("/api/runs")).json()) as { runs: RunSummary[] };
  const run = runs.find((r) => r.run_id.endsWith("-random_search-e2e") && r.status === "completed");
  expect(run, "an e2e run of random search").toBeTruthy();
  return run!.run_id;
}

/** Type a number into a box and apply it, as the user does with Enter. */
async function enter(page: Page, testId: string, value: string) {
  const box = page.getByTestId(testId);
  await box.fill(value);
  await box.press("Enter");
}

test("the Timeline replays a checkpoint with weak brakes and noisy sensors, and the scenario bar shows them", async ({ page }) => {
  const runId = await searchRun(page);
  await page.goto("/#/experiment");
  await page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "All" }).click();
  await driveLoaded(page);
  await page.getByTestId("experiment-tab-timeline").click();
  await expect(page.getByTestId("timeline-run")).toBeEnabled({ timeout: 15_000 });
  await page.getByTestId("timeline-run").selectOption(runId);
  await expect(page.getByTestId("timeline-slider")).toBeVisible();
  await page.getByTestId("timeline-replay").click();
  await expect(page.getByTestId("timeline-card-row")).toHaveCount(10); // normal: the card's own rows
  await expect(page.getByTestId("timeline-conditions-note")).toContainText("Normal car");

  // Brakes at half strength: a new replay is needed, and the card's rows no longer describe it.
  await enter(page, "timeline-conditions-brakes", "0.5");
  await expect(page.getByTestId("timeline-conditions-note")).toContainText("brakes × 0.5");
  await expect(page.getByTestId("timeline-replay")).toBeEnabled();
  await page.getByTestId("timeline-replay").click();
  await expect(page.getByTestId("timeline-replay")).toBeDisabled(); // this checkpoint and these conditions are loaded
  await expect(page.getByTestId("timeline-card-changed")).toBeVisible();
  await expect(page.getByTestId("timeline-card-row")).toHaveCount(0);
  // The Environment view's scenario bar shows the server's scenario: brakes 0.5.
  await expect(page.getByTestId("check-conditions").first()).toBeChecked();
  await expect(page.getByTestId("conditions-brakes").first()).toHaveValue("0.5");

  // Sensor noise 4 m, S12's seed 122, repeat 2: the seed and repeat boxes appear with it.
  await expect(page.getByTestId("timeline-conditions-noise-seed")).toHaveCount(0);
  await enter(page, "timeline-conditions-noise", "4");
  await expect(page.getByTestId("timeline-conditions-noise-seed")).toHaveValue("122");
  await enter(page, "timeline-conditions-noise-repeat", "2");
  await page.getByTestId("timeline-replay").click();
  await expect(page.getByTestId("conditions-noise").first()).toHaveValue("4");
  await expect(page.getByTestId("conditions-noise-repeat").first()).toHaveValue("2");
  await expect(page.getByTestId("select-car").first().locator("option")).toHaveCount(10);

  // Normal conditions again: the card's rows come back with the next replay.
  await page.getByTestId("timeline-conditions-normal").click();
  await page.getByTestId("timeline-replay").click();
  await expect(page.getByTestId("timeline-card-row")).toHaveCount(10);
  await expect(page.getByTestId("check-conditions").first()).not.toBeChecked();
});

test("the scenario bar changes the car for any driver, sensor noise only for drivers that sense", async ({ page }) => {
  // The conditions of the newest scenario the server sent: a typed number stands in its box before that.
  let loaded: Record<string, number> | null = null;
  page.on("websocket", (socket) =>
    socket.on("framereceived", ({ payload }) => {
      const message = JSON.parse(payload.toString());
      if (message.type === "scenario") loaded = message.conditions;
    }),
  );
  await page.goto("/#/environment");
  await driveLoaded(page);
  // The keyboard: a changed car can be driven, but not recorded.
  await expect(page.getByTestId("btn-record")).toBeEnabled();
  await page.getByTestId("check-conditions").click();
  await expect(page.getByTestId("conditions-grip")).toBeVisible();
  await expect(page.getByTestId("conditions-noise")).toHaveCount(0); // the keyboard does not read the sensors
  await enter(page, "conditions-grip", "0.6");
  await expect(page.getByTestId("conditions-normal")).toBeVisible(); // the server's scenario has the change
  await scenarioReady(page);
  await expect(page.getByTestId("conditions-grip")).toHaveValue("0.6");
  await expect(page.getByTestId("btn-record")).toBeDisabled();

  // The neuron reads the sensors: the noise box appears, and the grip carried over.
  await chooseDriver(page, "neuron");
  await expect(page.getByTestId("conditions-grip")).toHaveValue("0.6");
  await enter(page, "conditions-noise", "2");
  await expect(page.getByTestId("conditions-noise-seed")).toBeVisible(); // the server's scenario has noise
  await scenarioReady(page);

  // The expert does not: its car keeps the grip, the noise is left out.
  await chooseDriver(page, "expert");
  await expect(page.getByTestId("conditions-grip")).toHaveValue("0.6");
  await expect(page.getByTestId("conditions-noise")).toHaveCount(0);

  // A faster car (limitation LV.10): both boxes reach the server's scenario, beside the grip.
  await enter(page, "conditions-top-speed", "1.5");
  await expect.poll(() => loaded?.top_speed).toBe(1.5);
  await scenarioReady(page);
  await enter(page, "conditions-engine", "2");
  await expect.poll(() => loaded?.engine).toBe(2);
  await scenarioReady(page);
  await expect(page.getByTestId("conditions-top-speed")).toHaveValue("1.5");
  await expect(page.getByTestId("conditions-engine")).toHaveValue("2");
  await expect(page.getByTestId("conditions-grip")).toHaveValue("0.6");

  // Unticking the box goes back to normal conditions.
  await page.getByTestId("check-conditions").click();
  await expect(page.getByTestId("conditions-grip")).toHaveCount(0);
  await scenarioReady(page);
  await expect(page.getByTestId("check-conditions")).not.toBeChecked();
});
