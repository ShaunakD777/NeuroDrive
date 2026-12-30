import { expect, test, type Page } from "@playwright/test";

import { chooseDriver, driveLoaded, drivePast, openFields, pause, scenarioReady, setCars } from "./helpers";

// Limitation LV.7 (ADR-149): the scenario fields (track, driver, cars, start) show before the start
// and at the end, are gone while driving, and are one line that opens with a click while paused.
// They lie under the track, so the picture changes only at its bottom edge.

const parts = (page: Page) => ({
  bar: page.getByTestId("scenario-bar"),
  line: page.getByTestId("scenario-toggle"),
  play: page.getByTestId("btn-play"),
});

test("the scenario fields show at the start and the end, hide while driving, and fold into one line when paused", async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await chooseDriver(page, "expert");
  const { bar, line, play } = parts(page);
  const canvas = page.getByTestId("environment-canvas");
  const height = async () => (await canvas.boundingBox())!.height;

  // Before the start: every field, no line.
  await expect(bar).toBeVisible();
  await expect(line).toHaveCount(0);
  const start = await height();
  const place = await play.boundingBox();
  /** The Play button is where it was at the start (its width changes with its word). */
  const playStays = async () => {
    const now = (await play.boundingBox())!;
    expect([now.x, now.y]).toEqual([place!.x, place!.y]);
  };

  // Driving: neither, and the track has their place. The top bar still names driver and track.
  await page.getByTestId("speed-8").click();
  await play.click();
  await drivePast(page, 60);
  await expect(play).toHaveText("Pause"); // still driving
  await expect(bar).toHaveCount(0);
  await expect(line).toHaveCount(0);
  await expect.poll(height).toBeGreaterThan(start + 25);
  const driving = await height();
  await playStays();
  await expect(page.getByTestId("crumb-driver")).toContainText("Expert");
  await expect(page.getByTestId("crumb-track")).toContainText("train_loop_01");

  // Paused: one line; a click opens the fields, another folds them.
  await pause(page);
  await expect(line).toContainText("train_loop_01 · Expert");
  await playStays();
  await expect(bar).toHaveCount(0);
  await line.click();
  await expect(bar).toBeVisible();
  await expect(page.getByTestId("select-policy")).toHaveValue("expert");
  await line.click();
  await expect(bar).toHaveCount(0);
  await line.click(); // left open: the next pause starts folded all the same
  await expect(bar).toBeVisible();

  const paused = Number(await page.getByTestId("hud-step").textContent());
  await play.click();
  await drivePast(page, paused + 30);
  await expect(bar).toHaveCount(0);
  await expect(line).toHaveCount(0);
  await expect.poll(height).toBe(driving);
  await pause(page);
  await expect(line).toBeVisible();
  await expect(bar).toHaveCount(0);

  // Ended: every field again, and they work.
  await play.click();
  await expect(play).toBeDisabled({ timeout: 90_000 });
  await expect(bar).toBeVisible();
  await expect(line).toHaveCount(0);
  await playStays();
  await chooseDriver(page, "constant");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
});

test("a second click on the same spot pauses: the button stays under the mouse", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await chooseDriver(page, "expert");
  const { bar, line, play } = parts(page);
  const b = (await play.boundingBox())!;
  await page.mouse.click(b.x + b.width / 2, b.y + b.height / 2);
  await drivePast(page, 20);
  await expect(bar).toHaveCount(0);
  await page.mouse.click(b.x + b.width / 2, b.y + b.height / 2);
  await expect(play).toHaveText("Play");
  await expect(line).toBeVisible();
});

test("a change made from the paused line loads a new drive, with every field back", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await chooseDriver(page, "expert");
  const { bar, line } = parts(page);
  await page.getByTestId("btn-step").click(); // one step driven and standing still: paused
  await expect(line).toBeVisible();
  await line.click();
  await chooseDriver(page, "constant");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await expect(line).toHaveCount(0);
  await expect(bar).toBeVisible();
});

test("a phone keeps the line at the start, and hides it too while driving", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step").first()).toHaveText("0");
  const { bar, line, play } = parts(page);
  await expect(line).toBeVisible();
  await line.click();
  await chooseDriver(page, "expert");
  await play.click();
  await drivePast(page, 30);
  await expect(line).toHaveCount(0);
  await expect(bar).toHaveCount(0);
  await pause(page);
  await expect(line).toBeVisible();
  await expect(bar).toHaveCount(0);
});

test("Enter in a number box loads the scenario once, not again when the box loses focus", async ({ page }) => {
  // Twice was a fault (task 13.8): the second load, a moment later, switched the bar off and swallowed the next click.
  const sent: string[] = [];
  page.on("websocket", (socket) =>
    socket.on("framesent", ({ payload }) => {
      if (JSON.parse(payload.toString()).type === "load_scenario") sent.push(payload.toString());
    }),
  );
  await page.goto("/#/environment");
  await driveLoaded(page);
  await openFields(page);
  sent.length = 0;
  await setCars(page, 3);
  expect(sent).toHaveLength(1);
  await page.getByTestId("check-conditions").click();
  await page.getByTestId("conditions-grip").fill("0.6");
  await page.getByTestId("conditions-grip").press("Enter");
  await expect(page.getByTestId("conditions-normal")).toBeVisible();
  expect(sent).toHaveLength(2);
  // Leaving the box still applies it, without Enter.
  await scenarioReady(page);
  await page.getByTestId("conditions-drag").fill("1.5");
  await page.getByTestId("conditions-drag").blur();
  await expect.poll(() => sent.length).toBe(3);
});
