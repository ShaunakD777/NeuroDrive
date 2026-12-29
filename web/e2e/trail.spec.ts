import { expect, type Locator, type Page, test } from "@playwright/test";

import { chooseDriver, drivePast, pause, settled, stepNow } from "./helpers";

// Step R1 (ADR-066): these tests use the All layout, whose views are about 620 px wide in a 1920 px
// window. In Playwright's default 1280 px window they would be about 412 px, where the Network view
// shows its compact summary instead of the diagram and the Environment folds its scenario fields.
test.use({ viewport: { width: 1920, height: 1080 } });

// Task 2.11: the decision trail behind the selected car, coloured by the selected output, and
// looking back at an earlier step (click a trail point or drag "Look back"): the Network view then
// shows the trace at that step, recomputed by the Python server from what it remembered.

async function randomNetworksCar5(page: Page) {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByTestId("select-policy").selectOption("random_networks");
  await expect(page.getByTestId("select-policy")).toHaveValue("random_networks");
  const box = page.getByTestId("input-cars");
  await box.fill("20");
  await box.press("Enter");
  await expect(page.getByTestId("select-car").locator("option")).toHaveCount(20);
  await page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "All" }).click();
  await page.getByTestId("select-car").selectOption("4");
  await expect(page.getByText("The network of car 5")).toBeVisible();
}

const value = async (page: Page, testId: string) =>
  Number(await page.getByTestId(testId).first().getAttribute("data-value"));

/** Every input and output value the diagram shows, and Steer's sensitivities (when open). */
async function snapshot(page: Page, withSensitivity: boolean): Promise<number[]> {
  const ids = [
    ...Array.from({ length: 7 }, (_, k) => `net-input-${k}`),
    "net-output-0",
    "net-output-1",
    ...(withSensitivity ? Array.from({ length: 7 }, (_, k) => `sensitivity-${k}`) : []),
  ];
  return Promise.all(ids.map((id) => value(page, id)));
}

/** Step once and remember what the diagram shows at the new step. */
async function stepAndRecord(page: Page, step: number, withSensitivity = false) {
  await page.getByTestId("btn-step").click();
  await expect(page.getByTestId("hud-step")).toHaveText(String(step));
  await expect(page.getByTestId("trail-readout")).toContainText(`step ${step}`);
  return snapshot(page, withSensitivity);
}

async function trailPoints(canvas: Locator): Promise<{ step: number; x: number; y: number }[]> {
  const text = (await canvas.getAttribute("data-trail")) ?? "";
  if (text === "") return [];
  return text.split(",").map((p) => {
    const [step, x, y] = p.split(":").map(Number);
    return { step, x, y };
  });
}

test("the trail grows one point per step and is coloured by the selected output", async ({ page }) => {
  await randomNetworksCar5(page);
  const canvas = page.getByTestId("environment-canvas").first();
  const steer: number[] = [];
  const throttle: number[] = [];
  for (let t = 1; t <= 10; t++) {
    // the network's outputs at step t - 1 are the action it took there: trail point t - 1
    steer.push(await value(page, "net-output-0"));
    throttle.push(await value(page, "net-output-1"));
    await page.getByTestId("btn-step").click();
    await expect(page.getByTestId("hud-step")).toHaveText(String(t));
  }
  await expect.poll(async () => (await trailPoints(canvas)).map((p) => p.step)).toEqual([...Array(10).keys()]);
  // plain trail: no colour key on the track; what the trail is, is its switch's tooltip (step R2)
  await expect(page.getByTestId("trail-legend")).toHaveCount(0);
  await expect(page.getByTestId("toggle-trail").first()).toHaveAttribute("data-tip", /Click Steer or Throttle/);
  await expect(canvas).toHaveAttribute("data-trail-values", "");

  await page.getByTestId("net-node-3-0").click(); // Steer
  await expect(page.getByTestId("trail-legend")).toContainText("Trail coloured by steer");
  await expect.poll(async () => ((await canvas.getAttribute("data-trail-values")) ?? "").split(",").length).toBe(10);
  const coloured = ((await canvas.getAttribute("data-trail-values")) ?? "").split(",").map(Number);
  coloured.forEach((v, t) => expect(v).toBeCloseTo(steer[t], 2));

  await page.getByTestId("inspect-throttle").click();
  await expect(page.getByTestId("trail-legend")).toContainText("Trail coloured by throttle");
  await expect
    .poll(async () => ((await canvas.getAttribute("data-trail-values")) ?? "").split(",").map(Number)[3])
    .toBeCloseTo(throttle[3], 2);
});

test("looking back at a step shows exactly the trace the network had then; Back to now restores it", async ({
  page,
}) => {
  await randomNetworksCar5(page);
  await page.getByTestId("net-node-3-0").click(); // Steer, so the sensitivities show too
  await expect(page.getByTestId("output-inspector")).toBeVisible();
  const seen: number[][] = [await snapshot(page, true)];
  for (let t = 1; t <= 8; t++) seen.push(await stepAndRecord(page, t, true));

  const canvas = page.getByTestId("environment-canvas").first();
  await page.getByTestId("trail-slider").fill("3");
  await expect(page.getByTestId("past-banner")).toContainText("Showing step 3 of car 5");
  await expect(canvas).toHaveAttribute("data-moment", "3");
  await expect(page.getByTestId("trail-readout")).toContainText("Step 3 (0.2 s ago)");
  await expect.poll(() => snapshot(page, true)).toEqual(seen[3]);
  await expect(page.getByTestId("hud-step")).toHaveText("3"); // the HUD shows step 3 too
  await expect(page.getByTestId("hud-past")).toHaveText("Looking back: now is step 8"); // not moved

  await page.getByTestId("trail-slider").fill("0");
  await expect.poll(() => snapshot(page, true)).toEqual(seen[0]);

  await page.getByTestId("trail-live").click();
  await expect(page.getByTestId("past-banner")).toHaveCount(0);
  await expect(canvas).toHaveAttribute("data-moment", "");
  await expect.poll(() => snapshot(page, true)).toEqual(seen[8]);
});

test("clicking a point on the trail jumps the views to that step", async ({ page }) => {
  await randomNetworksCar5(page);
  // the whole width for the stage: in a column of All, its floating bars cover the trail behind a
  // followed car (task E3)
  await page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "Page" }).click();
  await page.getByTestId("speed-4").click();
  await page.getByTestId("btn-play").click();
  await drivePast(page, 100);
  await pause(page);
  await expect(page.getByTestId("trail-readout")).toContainText("Showing now"); // layout settled
  // Random brains are slow (car 5 goes about 9 m): zoom in so its trail spreads out on screen.
  for (let i = 0; i < 5; i++) await page.getByTestId("zoom-in").click();
  const canvas = page.getByTestId("environment-canvas").first();
  await settled(canvas); // the last zoom is drawn
  const box = await canvas.boundingBox();
  expect(box).not.toBeNull();
  const cars = ((await canvas.getAttribute("data-cars")) ?? "").split(",").map((p) => p.split(":").map(Number));
  const points = await trailPoints(canvas);
  // the canvas where nothing floats over it (the stage's bars and panels, task E3)
  await canvas.scrollIntoViewIfNeeded();
  const shown = (await canvas.boundingBox())!;
  const open = await page.evaluate(
    ([pts, x0, y0]) => pts.map((p) => document.elementFromPoint(x0 + p.x, y0 + p.y)?.tagName === "CANVAS"),
    [points, shown.x, shown.y] as const,
  );
  // a trail point well inside the picture, not under a panel, and well away from every car (a click
  // on a car picks it)
  const target = points.find(
    (p, i) =>
      open[i] &&
      p.x > 20 &&
      p.y > 20 &&
      p.x < box!.width - 20 &&
      p.y < box!.height - 20 &&
      cars.every(([cx, cy]) => Math.hypot(p.x - cx, p.y - cy) > 30),
  );
  expect(target).toBeDefined();
  await canvas.click({ position: { x: target!.x, y: target!.y } });
  // the click picks the nearest point, which may be a neighbour of the one aimed at
  await expect(canvas).not.toHaveAttribute("data-moment", "");
  const step = Number(await canvas.getAttribute("data-moment"));
  expect(Math.abs(step - target!.step)).toBeLessThanOrEqual(3);
  await expect(page.getByTestId("past-banner")).toContainText(`Showing step ${step} of car 5`);
  await expect(page.getByTestId("trail-slider")).toHaveValue(String(step));
});

test("looking back needs a pause and ends with the next step; what-if waits for now", async ({ page }) => {
  await randomNetworksCar5(page);
  for (let t = 1; t <= 4; t++) await stepAndRecord(page, t);
  await page.getByTestId("net-node-3-0").click();
  await page.getByTestId("trail-slider").fill("1");
  await expect(page.getByTestId("past-banner")).toBeVisible();
  await expect(page.getByTestId("whatif-past-hint")).toBeVisible();

  await page.getByTestId("btn-step").click(); // the simulation moves on: back to now
  await expect(page.getByTestId("hud-step")).toHaveText("5");
  await expect(page.getByTestId("past-banner")).toHaveCount(0);
  await expect(page.getByTestId("whatif-6")).toBeVisible();

  await page.getByTestId("btn-play").click();
  await expect(page.getByTestId("trail-panel")).toHaveCount(0); // the strip is back with the pause (LV.6)
  await page.getByTestId("btn-play").click(); // Pause
  await expect(page.getByTestId("btn-play")).toHaveText("Play");
  await expect(page.getByTestId("trail-slider")).toBeEnabled();
});

test("the look-back strip hides while driving and is back, with the whole drive, when paused or ended", async ({ page }) => {
  // Limitation LV.6 (ADR-149): the track gets the strip's place while nobody can look back.
  test.setTimeout(120_000);
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await chooseDriver(page, "expert");
  const strip = page.getByTestId("trail-panel");
  const slider = page.getByTestId("trail-slider");
  const canvas = page.getByTestId("environment-canvas");
  const height = async () => (await canvas.boundingBox())!.height;
  const step = () => stepNow(page);
  /** The strip covers the drive from its first step to now. */
  const coversAll = async () => {
    await expect(strip).toBeVisible();
    await expect(slider).toBeEnabled();
    await expect(slider).toHaveAttribute("min", "0");
    await expect(slider).toHaveAttribute("max", String(await step()));
    await expect(page.getByTestId("trail-forgotten")).toHaveCount(0);
  };
  await expect(strip).toHaveCount(0); // before the start: nothing to look back at

  await page.getByTestId("speed-8").click();
  await page.getByTestId("btn-play").click();
  await drivePast(page, 60);
  await expect(page.getByTestId("btn-play")).toHaveText("Pause"); // still driving
  await expect(strip).toHaveCount(0);
  const driving = await height();

  await pause(page);
  await coversAll();
  await expect.poll(height).toBeLessThan(driving - 80); // the picture gives the place back
  const paused = await step();

  await page.getByTestId("btn-play").click();
  await drivePast(page, paused + 30);
  await expect(strip).toHaveCount(0);
  await expect.poll(height).toBe(driving);

  await expect(page.getByTestId("btn-play")).toBeDisabled({ timeout: 90_000 }); // the drive has ended
  expect(await step()).toBeGreaterThan(paused + 30);
  await coversAll();
  await slider.fill("0"); // and it works there: the first step
  await expect(canvas).toHaveAttribute("data-moment", "0");

  await page.getByTestId("btn-reset").click();
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await expect(strip).toHaveCount(0);
});

test("while looking back the HUD shows that step: speed, status, action, progress and rays", async ({ page }) => {
  await randomNetworksCar5(page);
  const hud = async () => ({
    step: await page.getByTestId("hud-step").textContent(),
    speed: await page.getByTestId("hud-speed").getAttribute("data-value"),
    status: await page.getByTestId("hud-status").textContent(),
    progress: await page.getByTestId("hud-progress").textContent(),
    rays: await Promise.all([0, 1, 2, 3, 4].map((k) => page.getByTestId(`ray-${k}`).getAttribute("data-value"))),
    steer: await page.getByTestId("hud-steer").textContent(),
    throttle: await page.getByTestId("hud-throttle").textContent(),
  });
  const seen = [await hud()];
  for (let t = 1; t <= 6; t++) {
    await page.getByTestId("btn-step").click();
    await expect(page.getByTestId("hud-step")).toHaveText(String(t));
    seen.push(await hud());
  }
  await page.getByTestId("trail-slider").fill("2");
  await expect(page.getByTestId("hud-past")).toHaveText("Looking back: now is step 6");
  const past = await hud();
  // everything describes step 2; the action is the one chosen there, which the live HUD showed
  // one step later (live, the HUD shows the last action applied)
  expect({ ...past, steer: null, throttle: null }).toEqual({ ...seen[2], steer: null, throttle: null });
  expect([past.steer, past.throttle]).toEqual([seen[3].steer, seen[3].throttle]);

  await page.getByTestId("trail-live").click();
  await expect(page.getByTestId("hud-past")).toHaveCount(0);
  expect(await hud()).toEqual(seen[6]);
});

test("a drive longer than a minute can be looked back on to its first step", async ({ page }) => {
  // Limitation L5.6 (ADR-114): the server remembered the last 60 s only. Monza's limit is 363 s.
  test.setTimeout(120_000);
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByTestId("select-track").selectOption("monza_cw");
  await page.getByTestId("select-policy").selectOption("expert");
  const cars = page.getByTestId("input-cars");
  await cars.fill("10");
  await cars.press("Enter");
  await expect(page.getByTestId("select-car").locator("option")).toHaveCount(10);
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  const rays = () => Promise.all([0, 1, 2, 3, 4].map((k) => page.getByTestId(`ray-${k}`).getAttribute("data-value")));
  const start = await rays();

  await page.getByTestId("speed-4").click();
  await page.getByTestId("btn-play").click();
  await expect
    .poll(() => stepNow(page), { timeout: 90_000 })
    .toBeGreaterThan(2000); // 67 s of driving
  await page.getByTestId("btn-play").click(); // Pause
  await expect(page.getByTestId("btn-play")).toHaveText("Play");
  const now = Number(await page.getByTestId("hud-step").textContent());
  const slider = page.getByTestId("trail-slider");
  await expect(slider).toHaveAttribute("min", "0");
  await expect(slider).toHaveAttribute("max", String(now));
  await expect(page.getByTestId("trail-forgotten")).toHaveCount(0);
  // on the track: the last 60 s
  const canvas = page.getByTestId("environment-canvas").first();
  const drawn = async () => (await trailPoints(canvas)).map((p) => p.step);
  await expect.poll(drawn).toEqual(Array.from({ length: 1800 }, (_, k) => now - 1800 + k));

  await slider.fill("0");
  await expect(canvas).toHaveAttribute("data-moment", "0");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  expect(await rays()).toEqual(start); // the sensors at the start line, as they were
  await expect.poll(drawn).toEqual([...Array(1800).keys()]); // and the 60 s around it
  await page.getByTestId("trail-live").click();
  await expect(page.getByTestId("hud-step")).toHaveText(String(now));
});

test("the camera bar's switches hide the selected car's rays and its trail, and bring them back", async ({ page }) => {
  // Step R2: the prototype's `toggle-rays` and `toggle-trail`, on at start.
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  const canvas = page.getByTestId("environment-canvas");
  for (let t = 1; t <= 5; t++) {
    await page.getByTestId("btn-step").click();
    await expect(page.getByTestId("hud-step")).toHaveText(String(t));
  }
  const rays = page.getByTestId("toggle-rays");
  const trail = page.getByTestId("toggle-trail");
  await expect(rays).toHaveAttribute("aria-pressed", "true");
  await expect(trail).toHaveAttribute("aria-pressed", "true");
  await expect(canvas).toHaveAttribute("data-rays", "shown");
  await expect.poll(async () => ((await canvas.getAttribute("data-trail")) ?? "").split(",").length).toBe(5);

  await rays.click();
  await trail.click();
  await expect(rays).toHaveAttribute("aria-pressed", "false");
  await expect(trail).toHaveAttribute("aria-pressed", "false");
  await expect(canvas).toHaveAttribute("data-rays", "hidden");
  await expect(canvas).toHaveAttribute("data-trail", "");
  // only the drawing: the telemetry still reads the rays, the strip still shows the steps
  await expect(page.getByTestId("ray-0")).toBeVisible();
  await expect(page.getByTestId("trail-slider")).toBeVisible();

  await rays.click();
  await trail.click();
  await expect(canvas).toHaveAttribute("data-rays", "shown");
  await expect.poll(async () => ((await canvas.getAttribute("data-trail")) ?? "").split(",").length).toBe(5);
});

test("the ray and trail switches are remembered, and damaged saved values mean on", async ({ page }) => {
  // limitation LV.2: until then both were on again after every reload
  const rays = page.getByTestId("toggle-rays");
  const trail = page.getByTestId("toggle-trail");
  const are = async (raysOn: boolean, trailOn: boolean) => {
    await expect(rays).toHaveAttribute("aria-pressed", String(raysOn));
    await expect(trail).toHaveAttribute("aria-pressed", String(trailOn));
    await expect(page.getByTestId("environment-canvas")).toHaveAttribute("data-rays", raysOn ? "shown" : "hidden");
  };
  await page.goto("/#/environment");
  await are(true, true);
  await rays.click();
  await are(false, true);
  await page.reload();
  await are(false, true); // each on its own
  await trail.click();
  await page.reload();
  await are(false, false);

  await page.evaluate(() => {
    const key = "neurodrive.layout.v1";
    const saved = JSON.parse(localStorage.getItem(key)!);
    localStorage.setItem(key, JSON.stringify({ ...saved, showRays: "false", showTrail: 0 }));
  });
  await page.reload();
  await are(true, true);
});
