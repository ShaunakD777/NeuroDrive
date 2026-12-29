import { expect, test, type Locator, type Page } from "@playwright/test";

import { driveLoaded, openFields, pause, settled } from "./helpers";

// Step R1 (ADR-066): these tests use the All layout, whose views are about 620 px wide in a 1920 px
// window. In Playwright's default 1280 px window they would be about 412 px, where the Network view
// shows its compact summary instead of the diagram and the Environment folds its scenario fields.
test.use({ viewport: { width: 1920, height: 1080 } });

// Population mode (task 7.6, ADR-057): a whole GA generation races in the Environment view,
// coloured by its fitness rank, with an earlier generation's champion as a ghost; clicking a car
// shows its own network. global-setup.ts trains a 2-generation GA run (tag "e2e").

interface RunSummary {
  run_id: string;
  status: string;
}

async function gaRun(page: Page): Promise<string> {
  const { runs } = (await (await page.request.get("/api/runs")).json()) as { runs: RunSummary[] };
  const run = runs.find((r) => r.run_id.endsWith("-ga-e2e") && r.status === "completed");
  expect(run, "an e2e GA run").toBeTruthy();
  return run!.run_id;
}

async function carPositions(canvas: Locator): Promise<[number, number][]> {
  const text = (await canvas.getAttribute("data-cars")) ?? "";
  return text === "" ? [] : text.split(",").map((p) => p.split(":").map(Number) as [number, number]);
}

test("a GA generation races from the timeline, and any car can be inspected", async ({ page }) => {
  test.setTimeout(150_000); // the race lasts 92 s of driving, about 12 s at full speed; then Monza (L7.7)
  const runId = await gaRun(page);
  await page.goto("/#/experiment");
  await page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "All" }).click();
  await driveLoaded(page);
  await page.getByTestId("experiment-tab-timeline").click();
  await expect(page.getByTestId("timeline-run")).toBeEnabled({ timeout: 15_000 });
  await page.getByTestId("timeline-run").selectOption(runId);
  const slider = page.getByTestId("timeline-slider");
  await expect(slider).toBeVisible();
  await slider.fill(await slider.getAttribute("max") ?? "0"); // the last checkpoint: generation 2
  await expect(page.getByTestId("timeline-label")).toHaveAttribute("data-unit", "2");

  await page.getByTestId("timeline-race").click();
  await expect(page.getByTestId("timeline-race")).toHaveText("Generation 2 races in the Environment view");
  const canvas = page.getByTestId("environment-canvas").first();
  await expect(canvas).toHaveAttribute("data-race", "2:0:1"); // generation 2, start 1, ghost = generation 1
  await expect(page.getByTestId("select-policy").first()).toHaveValue("population");
  await expect(page.getByTestId("select-car").first().locator("option")).toHaveCount(51); // 50 + the ghost
  await expect(page.getByTestId("select-car").first().locator("option").last()).toHaveText("Ghost (generation 1's best)");
  await expect(page.getByTestId("race-legend")).toContainText("Generation 2");
  await expect(page.getByTestId("race-legend")).toContainText("generation 1's champion");
  await expect(page.getByTestId("hud-race")).toHaveAttribute("data-kind", "network");

  // Race to the end at full speed. The networks are fixed, so every car stops at the same place in
  // every run, and three of them stand 30 m or more from any other. Pausing on the way instead would
  // catch the cars wherever the clock had brought them, often too close together to click just one.
  await page.getByTestId("camera-fit").click();
  await page.getByTestId("speed-8").click();
  await page.getByTestId("btn-play").click();
  await expect.poll(async () => Number(await page.getByTestId("hud-step").textContent()), { timeout: 20_000 }).toBeGreaterThan(300);
  await expect(page.getByTestId("btn-play")).toBeDisabled({ timeout: 60_000 }); // every car has stopped
  await settled(canvas);

  // Click a car that sits alone on screen: it becomes the selected car, everywhere.
  const cars = await carPositions(canvas);
  expect(cars).toHaveLength(51);
  const alone = cars.findIndex(
    ([x, y], i) => i > 0 && i < 50 && cars.every(([u, v], j) => j === i || Math.hypot(u - x, v - y) > 12) && x > 5 && y > 5,
  );
  expect(alone, "a car alone on screen").toBeGreaterThan(0);
  const before = await page.getByTestId("net-edge-0-0-0").first().getAttribute("data-weight");
  await canvas.click({ position: { x: cars[alone][0], y: cars[alone][1] } });
  await expect(page.getByTestId("select-car").first()).toHaveValue(String(alone));
  await expect(page.getByTestId("hud-race-role")).toContainText(`car ${alone + 1} · rank `);
  await expect(page.getByText(`The network of car ${alone + 1}`).first()).toBeVisible();
  await expect.poll(() => page.getByTestId("net-edge-0-0-0").first().getAttribute("data-weight")).not.toBe(before);

  // The ghost can be selected too, and shows its generation.
  await page.getByTestId("select-car").first().selectOption("50");
  await expect(page.getByTestId("hud-race")).toHaveAttribute("data-kind", "ghost");
  await expect(page.getByTestId("hud-race-role")).toHaveText("ghost: generation 1's champion");

  // Another start, then no ghost: each reloads the race.
  const start = page.getByTestId("race-start");
  await start.fill("3");
  await start.press("Enter");
  await expect(canvas).toHaveAttribute("data-race", "2:2:1");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  const ghost = page.getByTestId("race-ghost");
  await ghost.fill("0");
  await ghost.press("Enter");
  await expect(canvas).toHaveAttribute("data-race", "2:2:");
  await expect(page.getByTestId("select-car").first().locator("option")).toHaveCount(50);
  await expect(page.getByTestId("race-legend")).not.toContainText("ghost");

  // Generation 1 has no earlier generation, so no ghost can be chosen.
  const generation = page.getByTestId("race-generation");
  await generation.fill("1");
  await generation.press("Enter");
  await expect(canvas).toHaveAttribute("data-race", "1:2:");
  await expect(page.getByTestId("race-ghost")).toBeDisabled();

  // Limitation L7.7 (ADR-127, api v1.44): the same race on a road it never saw, then home again.
  const track = page.getByTestId("select-track").first();
  await expect(track).toBeEnabled();
  await expect(track.locator("option", { hasText: "(trained here)" })).toHaveText("train_loop_01 (trained here)");
  await track.selectOption("monza_cw");
  await expect(track).toHaveValue("monza_cw");
  await expect(canvas).toHaveAttribute("data-road", "monza_cw"); // Monza's outline is drawn
  await expect(canvas).toHaveAttribute("data-race", "1:2:"); // the same generation and start
  const place = page.getByTestId("race-start-place").first();
  await expect(place).toContainText("on monza_cw (trained on train_loop_01), 1160 m along"); // 0.4 of 2,900 m
  await expect(page.getByTestId("select-car").first().locator("option")).toHaveCount(50);
  // Another start stays on Monza, and the cars drive there.
  await start.fill("1");
  await start.press("Enter");
  await expect(canvas).toHaveAttribute("data-race", "1:0:");
  await expect(track).toHaveValue("monza_cw");
  await page.getByTestId("btn-play").click();
  await expect.poll(async () => Number(await page.getByTestId("hud-step").textContent()), { timeout: 20_000 }).toBeGreaterThan(100);
  await pause(page); // the fields are away while driving (LV.7)
  await openFields(page);
  await track.selectOption("train_loop_01");
  await expect(track).toHaveValue("train_loop_01");
  await expect(canvas).toHaveAttribute("data-road", "train_loop_01");
  await expect(place).not.toContainText("trained on");
});

// Limitation L5.1d (ADR-110, api v1.38): a GA run trained on the 10 training roads races start k on
// road k mod 10. Those roads are not in the server's track list, so the scenario message brings the
// road's outline: the browser never asks GET /api/tracks for it. global-setup.ts trains
// configs/ga_roads.yaml for one generation (tag "e2eroads").
test("a GA generation trained on several roads races each start on its own road", async ({ page }) => {
  test.setTimeout(90_000);
  const { runs } = (await (await page.request.get("/api/runs")).json()) as { runs: RunSummary[] };
  const run = runs.find((r) => r.run_id.endsWith("-ga-e2eroads") && r.status === "completed");
  expect(run, "an e2eroads GA run").toBeTruthy();
  const trackRequests: string[] = [];
  page.on("request", (request) => {
    if (/\/api\/tracks\/train_(gentle|tight)_/.test(request.url())) trackRequests.push(request.url());
  });

  await page.goto("/#/experiment");
  await page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "All" }).click();
  await driveLoaded(page);
  await page.getByTestId("experiment-tab-timeline").click();
  await expect(page.getByTestId("timeline-run")).toBeEnabled({ timeout: 15_000 });
  await page.getByTestId("timeline-run").selectOption(run!.run_id);
  await expect(page.getByTestId("timeline-slider")).toBeVisible();
  // the Timeline's start picker names each start's road
  await expect(page.getByTestId("evolution-start").locator("option").nth(2)).toHaveText("start 2 alone (f) · train_gentle_01_mirror");

  await page.getByTestId("timeline-race").click();
  const canvas = page.getByTestId("environment-canvas").first();
  await expect(canvas).toHaveAttribute("data-race", "1:0:");
  await expect(page.getByTestId("select-track").first()).toHaveValue("train_gentle_01");
  await expect(canvas).toHaveAttribute("data-road", "train_gentle_01"); // the outline is drawn
  await expect(page.getByTestId("race-start-place").first()).toContainText("on train_gentle_01, 0 m along");
  await expect(page.getByTestId("select-car").first().locator("option")).toHaveCount(50);

  // Start 8 drives road 8 mod 10 = 7: the mirrored tight road, 1.5 m left of the centre line.
  const start = page.getByTestId("race-start").first();
  await start.fill("8");
  await start.press("Enter");
  await expect(canvas).toHaveAttribute("data-race", "1:7:");
  await expect(page.getByTestId("select-track").first()).toHaveValue("train_tight_01_mirror");
  await expect(canvas).toHaveAttribute("data-road", "train_tight_01_mirror");
  await expect(page.getByTestId("race-start-place").first()).toContainText("on train_tight_01_mirror,");
  await expect(page.getByTestId("race-start-place").first()).toContainText("1.5 m left");

  // The race runs on that road: play at full speed, the cars move.
  await page.getByTestId("speed-8").click();
  await page.getByTestId("btn-play").click();
  await expect.poll(async () => Number(await page.getByTestId("hud-step").textContent()), { timeout: 20_000 }).toBeGreaterThan(100);
  expect(trackRequests, "no outline fetched by name for a training road").toEqual([]);
});
