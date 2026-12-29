import { expect, type Page, test } from "@playwright/test";

import { chooseDriver, openFields, setCars, startAtRandom } from "./helpers";

// Every test starts from a clean browser: no saved layout, so the defaults apply.

async function chooseLayout(page: Page, name: "Page" | "Split" | "All") {
  await page.getByRole("group", { name: "Layout" }).getByRole("button", { name }).click();
}

test("opens on the Environment page and the live socket connects", async ({ page }) => {
  await page.goto("/");

  await expect(page).toHaveURL(/#\/environment$/);
  await expect(page.getByTestId("page-environment")).toBeVisible();
  await expect(page.getByRole("link", { name: "Environment" })).toHaveAttribute(
    "aria-current",
    "page",
  );
  // The badge shows "connected" only after the server's hello message arrives.
  await expect(page.getByTestId("connection-badge")).toHaveAttribute("data-status", "connected");
});

test("tabs and the back button switch pages without reloading or reconnecting", async ({
  page,
}) => {
  const sockets: string[] = [];
  page.on("websocket", (ws) => {
    if (ws.url().endsWith("/ws/live")) sockets.push(ws.url());
  });

  await page.goto("/");
  await expect(page.getByTestId("connection-badge")).toHaveAttribute("data-status", "connected");
  const socketsAfterLoad = sockets.length;
  // A marker on the window object disappears if the document ever reloads.
  await page.evaluate(() => ((window as unknown as { __ndMarker: number }).__ndMarker = 42));

  await page.getByRole("link", { name: "Network" }).click();
  await expect(page).toHaveURL(/#\/network$/);
  await expect(page.getByTestId("page-network")).toBeVisible();

  await page.getByRole("link", { name: "Experiment" }).click();
  await expect(page.getByTestId("page-experiment")).toBeVisible();

  await page.goBack();
  await expect(page).toHaveURL(/#\/network$/);
  await expect(page.getByTestId("page-network")).toBeVisible();

  const marker = await page.evaluate(() => (window as unknown as { __ndMarker?: number }).__ndMarker);
  expect(marker).toBe(42);
  expect(sockets.length).toBe(socketsAfterLoad);
  await expect(page.getByTestId("connection-badge")).toHaveAttribute("data-status", "connected");
});

test("an unknown address falls back to the Environment page", async ({ page }) => {
  await page.goto("/#/garage");
  await expect(page).toHaveURL(/#\/environment$/);
  await expect(page.getByTestId("page-environment")).toBeVisible();
});

test("the companion drawer opens and closes", async ({ page }) => {
  await page.goto("/#/environment");
  // the open/close toggle (the drawer's Network / Standings tabs are buttons too, task E3)
  const toggle = page.getByTestId("companion-drawer").locator("button[aria-controls]");

  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByText("Network (compact)")).toBeVisible();

  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByText("Network (compact)")).toBeHidden();

  await toggle.click();
  await expect(page.getByText("Network (compact)")).toBeVisible();
});

test("Split shows two views and All shows three; the choice survives a reload", async ({
  page,
}) => {
  await page.goto("/#/environment");

  await chooseLayout(page, "Split");
  await expect(page.getByTestId("split-environment")).toBeVisible();
  await expect(page.getByTestId("split-network")).toBeVisible();
  await page.getByLabel("Second view").selectOption("experiment");
  await expect(page.getByTestId("split-experiment")).toBeVisible();
  await expect(page.getByTestId("split-network")).toHaveCount(0);

  await chooseLayout(page, "All");
  for (const id of ["environment", "network", "experiment"]) {
    await expect(page.getByTestId(`panel-${id}`)).toBeVisible();
  }

  await page.reload();
  await expect(page.getByTestId("panel-network")).toBeVisible();
  await expect(
    page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "All" }),
  ).toHaveAttribute("aria-pressed", "true");
});

test("the dividers resize the panels", async ({ page }) => {
  await page.goto("/#/environment");
  await chooseLayout(page, "All");

  const environment = page.getByTestId("panel-environment");
  const before = (await environment.boundingBox())!.width;

  const divider = page.getByRole("separator").first();
  await divider.focus();
  await page.keyboard.press("ArrowRight");

  await expect.poll(async () => (await environment.boundingBox())!.width).toBeGreaterThan(before);
});

// ── Environment view (task 1.8) ─────────────────────────────────────────────────────────────

async function numberOf(page: Page, testId: string, attribute = "data-value"): Promise<number> {
  return Number(await page.getByTestId(testId).getAttribute(attribute));
}

async function stepOf(page: Page): Promise<number> {
  return Number(await page.getByTestId("hud-step").innerText());
}

test("the Environment page loads the track and draws the car and the HUD", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await expect(page.getByTestId("select-track")).toHaveValue("train_loop_01");
  await expect(page.getByTestId("hud-status")).toHaveText("Running");
  expect(await numberOf(page, "hud-speed")).toBe(0);
  for (let k = 0; k < 5; k++) await expect(page.getByTestId(`ray-${k}`)).toBeVisible();

  // The canvas is not blank: it holds road, edges and a car, so several different colours.
  await expect
    .poll(async () =>
      page.getByTestId("environment-canvas").evaluate((canvas: HTMLCanvasElement) => {
        const data = canvas.getContext("2d")!.getImageData(0, 0, canvas.width, canvas.height).data;
        const colours = new Set<number>();
        for (let i = 0; i < data.length; i += 4 * 13) {
          colours.add((data[i] << 16) | (data[i + 1] << 8) | data[i + 2]);
        }
        return colours.size;
      }),
    )
    .toBeGreaterThan(4);
});

test("Play, Pause and Step control the simulation", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  const play = page.getByTestId("btn-play");

  await play.click();
  await expect(play).toHaveText("Pause");
  await expect.poll(() => stepOf(page)).toBeGreaterThan(5);

  await play.click();
  await expect(play).toHaveText("Play");
  await expect(page.getByTestId("btn-step")).toBeEnabled();
  const paused = await stepOf(page);
  await page.waitForTimeout(400);
  expect(await stepOf(page)).toBe(paused);

  await page.getByTestId("btn-step").click();
  await expect.poll(() => stepOf(page)).toBe(paused + 1);
});

test("holding the up arrow accelerates; the steering keys move the steer bar", async ({
  page,
}) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");

  // Steering, one step at a time: while the simulation plays, a steered car soon leaves the road and
  // a standing one ends as stalled, and then the bar no longer moves.
  const steer = async (step: number, value: number) => {
    await page.getByTestId("btn-step").click();
    await expect(page.getByTestId("hud-step")).toHaveText(String(step));
    expect(Number(await page.getByTestId("hud-steer").innerText())).toBe(value);
  };
  await page.keyboard.down("ArrowRight");
  await steer(1, 1);
  await page.keyboard.up("ArrowRight");
  await page.keyboard.down("ArrowLeft");
  await steer(2, -1);
  await page.keyboard.up("ArrowLeft");
  await steer(3, 0);

  await page.getByTestId("btn-play").click();
  await page.keyboard.down("ArrowUp");
  await expect.poll(() => numberOf(page, "hud-speed")).toBeGreaterThan(4);
  await expect.poll(async () => Number(await page.getByTestId("hud-throttle").innerText())).toBe(1);
  await page.keyboard.up("ArrowUp");
  await expect.poll(async () => Number(await page.getByTestId("hud-throttle").innerText())).toBe(0);
});

test("driving straight off the road ends the episode with a reason; Reset starts over", async ({
  page,
}) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByTestId("speed-8").click();
  // the pressed button is the speed the server reports back (step R2: buttons, not a menu)
  await expect(page.getByTestId("speed-8")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("speed-1")).toHaveAttribute("aria-pressed", "false");
  await page.getByTestId("btn-play").click();
  await page.keyboard.down("ArrowUp");

  // Rays shorten as the walls get close: the nearest ray ends up well under a car's width of road.
  const banner = page.getByTestId("status-banner");
  await expect(banner).toContainText("Crashed", { timeout: 30_000 });
  await page.keyboard.up("ArrowUp");
  await expect(page.getByTestId("hud-status")).toHaveText("Crashed");
  const rays = await Promise.all([0, 1, 2, 3, 4].map((k) => numberOf(page, `ray-${k}`)));
  expect(Math.min(...rays)).toBeLessThan(6);
  await expect(page.getByTestId("btn-play")).toBeDisabled();

  await page.getByTestId("btn-reset").click();
  await expect(banner).toHaveCount(0);
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await expect(page.getByTestId("hud-status")).toHaveText("Running");
  await expect(page.getByTestId("btn-play")).toBeEnabled();
});

test("the compact Environment view shows in the Network page's drawer", async ({ page }) => {
  await page.goto("/#/network");
  const compact = page.getByTestId("environment-compact");
  await expect(compact).toBeVisible();
  await expect(compact.getByTestId("hud-status")).toHaveText("Running");
  await expect(compact.getByTestId("environment-canvas")).toBeVisible();
});

test("moving between pages keeps the same live session", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByTestId("btn-step").click();
  await page.getByTestId("btn-step").click();
  await expect.poll(() => stepOf(page)).toBe(2);

  await page.getByRole("link", { name: "Experiment" }).click();
  await page.getByRole("link", { name: "Environment" }).click();
  await expect(page.getByTestId("hud-step")).toHaveText("2");
});

// ── Scenario controls: driver, number of cars, random start, selected car ───────────────────

test("the constant driver moves the car without any keys", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByTestId("select-policy").selectOption("constant");
  await expect(page.getByTestId("select-policy")).toHaveValue("constant");
  await expect(page.getByTestId("hud-step")).toHaveText("0");

  await page.getByTestId("btn-play").click();
  await expect.poll(() => numberOf(page, "hud-speed")).toBeGreaterThan(3);
  await expect(page.getByTestId("hud-throttle")).toHaveText("0.30");
});

test("several cars with a seeded random start: the same seed gives the same start", async ({
  page,
}) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await expect(page.getByTestId("select-car")).toHaveCount(0); // one car: nothing to choose

  await setCars(page, 4);
  await startAtRandom(page);
  await expect(page.getByTestId("input-seed")).toHaveValue("1");
  await page.getByTestId("camera-fit").click();

  const rays = async () =>
    (await Promise.all([0, 1, 2, 3, 4].map((k) => numberOf(page, `ray-${k}`)))).join(",");
  await page.getByTestId("select-car").selectOption("2");
  await expect(page.getByTestId("select-car")).toHaveValue("2");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  const seed1 = await rays();

  const seed = page.getByTestId("input-seed");
  await seed.fill("2");
  await seed.press("Enter");
  await expect(page.getByTestId("input-seed")).toHaveValue("2");
  await expect.poll(rays).not.toBe(seed1);
  await expect(page.getByTestId("select-car")).toHaveValue("0"); // a new scenario shows car 1
  const seed2 = await rays();

  await seed.fill("1");
  await seed.press("Enter");
  await expect(page.getByTestId("input-seed")).toHaveValue("1");
  await expect.poll(rays).not.toBe(seed2); // seed 1 is loaded: only now can car 3 be chosen in it
  await page.getByTestId("select-car").selectOption("2");
  await expect.poll(rays).toBe(seed1);

  // Back to a fixed start: the seed box goes away and the cars share the start line.
  await page.getByTestId("check-random-start").click();
  await expect(page.getByTestId("check-random-start")).not.toBeChecked();
  await expect(page.getByTestId("input-seed")).toHaveCount(0);
});

test("random networks: 20 cars, each driven by its own brain", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByTestId("select-policy").selectOption("random_networks");
  await expect(page.getByTestId("select-policy")).toHaveValue("random_networks");
  const cars = page.getByTestId("input-cars");
  await cars.fill("20");
  await cars.press("Enter");
  await expect(page.getByTestId("select-car").locator("option")).toHaveCount(20);
  await expect(page.getByTestId("hud-step")).toHaveText("0");

  await page.getByTestId("btn-step").click();
  await expect(page.getByTestId("hud-step")).toHaveText("1");
  // All cars start on the same spot and see the same things, so any difference in what they do
  // comes from their own networks.
  const actions = new Set<string>();
  await openFields(page); // paused after the step: folded (LV.7)
  for (const car of ["0", "5", "11", "19"]) {
    await page.getByTestId("select-car").selectOption(car);
    await expect(page.getByTestId("select-car")).toHaveValue(car);
    const steer = await page.getByTestId("hud-steer").innerText();
    const throttle = await page.getByTestId("hud-throttle").innerText();
    actions.add(`${steer}/${throttle}`);
  }
  expect(actions.size).toBeGreaterThanOrEqual(3);
});

test("bad numbers are not sent: the box shows the real value again", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  const cars = page.getByTestId("input-cars");
  await cars.fill("500");
  await cars.press("Enter");
  await expect(cars).toHaveValue("1");
  await cars.fill("");
  await cars.press("Enter");
  await expect(cars).toHaveValue("1");
});

test("the theme switch has three positions and the choice survives a reload", async ({ page }) => {
  // "Follow the system" is the default: the page takes the operating system's choice.
  await page.emulateMedia({ colorScheme: "dark" });
  await page.goto("/#/environment");
  const html = page.locator("html");
  await expect(page.getByTestId("theme-auto")).toHaveAttribute("aria-pressed", "true");
  await expect(html).toHaveAttribute("data-theme", "dark");
  await page.emulateMedia({ colorScheme: "light" });
  await expect(html).toHaveAttribute("data-theme", "light");

  // An explicit choice wins over the system, and is remembered.
  await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: "Dark" }).click();
  await expect(html).toHaveAttribute("data-theme", "dark");
  // --bg in the dark theme (polled: the background fades over 200 ms)
  await expect
    .poll(() => page.evaluate(() => getComputedStyle(document.body).backgroundColor))
    .toBe("rgb(11, 13, 17)");
  await page.reload();
  await expect(page.getByTestId("theme-dark")).toHaveAttribute("aria-pressed", "true");
  await expect(html).toHaveAttribute("data-theme", "dark");

  await page.getByTestId("theme-light").click();
  await page.emulateMedia({ colorScheme: "dark" });
  await expect(html).toHaveAttribute("data-theme", "light");
  await page.reload();
  await expect(html).toHaveAttribute("data-theme", "light");

  await page.getByTestId("theme-auto").click();
  await expect(html).toHaveAttribute("data-theme", "dark");
});

test("the breadcrumb follows the driver and the selection, and opens the view of each part", async ({
  page,
}) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  const crumbs = page.getByTestId("breadcrumb");
  await expect(crumbs.getByTestId("crumb-driver")).toContainText("Keyboard");
  await expect(crumbs.getByTestId("crumb-car")).toContainText("Car 1");
  await expect(crumbs.getByTestId("crumb-neuron")).toContainText("none");
  await expect(crumbs.getByTestId("crumb-moment")).toContainText("now");

  await chooseDriver(page, "random_networks");
  await setCars(page, 5);
  await expect(crumbs.getByTestId("crumb-driver")).toContainText("Random networks");
  await page.getByTestId("select-car").selectOption("3");
  await expect(crumbs.getByTestId("crumb-car")).toContainText("Car 4");

  // The Neuron part is chosen in the Network view: clicking it goes there.
  await crumbs.getByTestId("crumb-neuron").click();
  await expect(page).toHaveURL(/#\/network$/);
  await page.getByTestId("net-node-1-5").click();
  await expect(crumbs.getByTestId("crumb-neuron")).toContainText("Hidden 1 · 6");
});
