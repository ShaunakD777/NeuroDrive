import { expect, test, type Page } from "@playwright/test";

import { chooseDriver, drivePast, pause, progressNow, roadDrawn, setCars, stepNow } from "./helpers";

// Limitation LV.8 (ADR-150): while driving, only one slim line and the buttons float on the track.
// The ray distances, the step count and Save drive come back at a pause and at the end.

// The free height when the phase began (2026-12-29, 1440 × 900, drawer open), measured in two ways.
// The picture was 571 px high; the camera keeps TOP clear for the buttons above.
const TOP = 70;
/** Down to the strip the camera keeps clear at the bottom, 164 px: 571 − 70 − 164. */
const FREE_FOR_CAMERA = 337;
/** Down to the panel's own upper edge, 108 px high with 12 px under it: 571 − 70 − 120. */
const FREE_ABOVE_PANEL = 381;
/** How much more there must be now (the limitation's success criterion). */
const TIMES = 1.6;

/** The stage, the highest edge of the panels at its bottom, and the free height between. */
async function stage(page: Page) {
  return page.locator(".env-stage").evaluate((box) => {
    const outer = box.getBoundingClientRect();
    const panels = [...box.querySelectorAll(".stage-bottom > *")]
      .map((e) => e.getBoundingClientRect())
      .filter((r) => r.height > 0);
    return { height: outer.height, width: outer.width, panels: outer.bottom - Math.min(...panels.map((r) => r.top)) };
  });
}

test("while driving one slim line is left on the track; the rest is back at a pause and at the end", async ({ page }) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await chooseDriver(page, "expert");
  await expect(page.getByTestId("companion-drawer")).toHaveAttribute("data-open", "true");
  const hud = page.getByTestId("hud");
  const save = page.getByTestId("btn-save-drive");
  /** The full panel with everything on it. */
  const full = async () => {
    await expect(hud).not.toHaveAttribute("data-slim");
    for (const part of ["hud-rays", "hud-step", "hud-progress"]) await expect(page.getByTestId(part)).toBeVisible();
    await expect(save).toBeVisible();
  };
  await full();

  await page.getByTestId("speed-2").click();
  await page.getByTestId("btn-play").click();
  await drivePast(page, 60);
  await expect(hud).toHaveAttribute("data-slim", "true");
  for (const part of ["hud-rays", "hud-step", "hud-progress"]) await expect(page.getByTestId(part)).toHaveCount(0);
  await expect(save).toHaveCount(0);
  for (const part of ["hud-status", "hud-speed", "hud-steer", "hud-throttle", "hud-lap"]) {
    await expect(page.getByTestId(part)).toBeVisible();
  }
  await expect(page.getByTestId("hud-lap")).toHaveText("Lap 1 of 2");
  for (const part of ["btn-play", "speed-8", "camera-fit", "toggle-rays", "minimap"]) {
    await expect(page.getByTestId(part)).toBeVisible(); // the buttons and the small map stay
  }
  await expect(page.getByTestId("companion-drawer")).toHaveAttribute("data-open", "true"); // left as it was

  await expect.poll(async () => (await stage(page)).height).toBeGreaterThan(700);
  const now = await stage(page);
  expect(now.height - TOP - now.panels).toBeGreaterThanOrEqual(TIMES * FREE_ABOVE_PANEL);

  await pause(page);
  await full();
  await expect(page.getByTestId("hud-step")).toHaveText(String(await stepNow(page)));
  expect(await progressNow(page)).toBeGreaterThan(5);

  await page.getByTestId("speed-8").click();
  await page.getByTestId("btn-play").click();
  await expect(save).toHaveCount(0);
  await expect(page.getByTestId("btn-play")).toBeDisabled({ timeout: 90_000 }); // the end
  await full();
});

test("the camera uses the room: the track moves to the middle of the larger free part", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await chooseDriver(page, "expert");
  const canvas = page.getByTestId("environment-canvas");
  await page.getByTestId("camera-fit").click();
  await roadDrawn(canvas);
  const camera = async () => {
    const [, cy, scale] = (await canvas.getAttribute("data-camera"))!.split(":").map(Number);
    return { cy, scale };
  };
  // Whole track puts the track's middle m in the middle of the free part, so the camera's centre is
  // at m + (t − b) / (2s): t and b px kept clear above and below, s px per metre. Before the start
  // b = 164, which gives m; while driving m gives b. Following a car uses the same t and b.
  const start = await camera();
  const middle = start.cy - (TOP - 164) / (2 * start.scale);
  const keptBelow = async () => {
    const { cy, scale } = await camera();
    return TOP - 2 * scale * (cy - middle);
  };
  await page.getByTestId("btn-play").click();
  await expect(page.getByTestId("hud")).toHaveAttribute("data-slim", "true");
  await expect.poll(async () => (await stage(page)).height).toBeGreaterThan(700);
  await expect.poll(keptBelow).toBeLessThan(60); // the line's 34 px and a gap of 24
  const { height, panels } = await stage(page);
  const kept = await keptBelow();
  expect(kept).toBeGreaterThanOrEqual(panels); // nothing of the track lies under the line
  expect(height - TOP - kept).toBeGreaterThanOrEqual(TIMES * FREE_FOR_CAMERA);
});

test("a legend folds behind its button while driving, and one click shows it", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await chooseDriver(page, "random_networks");
  await setCars(page, 5);
  await page.getByRole("link", { name: "Network" }).click();
  await page.getByTestId("net-node-3-0").first().click(); // Steer: the rays take its colours
  await page.getByRole("link", { name: "Environment" }).click();
  const legend = page.getByTestId("ray-legend");
  const button = page.getByTestId("legend-toggle");
  await expect(legend).toBeVisible();
  await expect(button).toBeHidden();

  await page.getByTestId("btn-play").click();
  await expect(page.getByTestId("hud")).toHaveAttribute("data-slim", "true");
  await expect(legend).toBeHidden();
  const place = (await button.boundingBox())!;
  await button.click();
  await expect(legend).toBeVisible();
  const after = (await button.boundingBox())!;
  expect([after.x, after.y]).toEqual([place.x, place.y]); // a second click on the spot closes it
  await button.click();
  await expect(legend).toBeHidden();
  await pause(page);
  await expect(legend).toBeVisible();
});

test("the keyboard's Record button hides while driving, but a running recording keeps its bar", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  const record = page.getByTestId("btn-record");
  const play = page.getByTestId("btn-play");
  await play.click();
  await expect(play).toHaveText("Pause");
  await expect(record).toHaveCount(0);
  await pause(page);
  await page.getByTestId("btn-reset").click();
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await record.click();
  await expect(page.getByTestId("rec-badge")).toBeVisible();
  await play.click();
  await drivePast(page, 5);
  await expect(play).toHaveText("Pause");
  await expect(page.getByTestId("rec-badge")).toBeVisible();
  await pause(page);
  await page.getByTestId("btn-record-discard").click();
  await expect(page.getByTestId("rec-badge")).toHaveCount(0);
});

test("on a phone the slim line stays on the stage, in at most two rows", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step").first()).toHaveText("0");
  await page.getByTestId("scenario-toggle").click();
  await chooseDriver(page, "expert");
  await page.getByTestId("btn-play").click();
  await drivePast(page, 30);
  const hud = page.getByTestId("hud").first();
  await expect(hud).toHaveAttribute("data-slim", "true");
  const line = (await hud.boundingBox())!;
  const box = await stage(page);
  expect(line.height).toBeLessThanOrEqual(64);
  expect(line.width).toBeLessThanOrEqual(box.width - 24);
});
