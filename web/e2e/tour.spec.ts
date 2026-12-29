import { expect, test, type Page } from "@playwright/test";

import { openFields, pause } from "./helpers";

// The guided tour (task 12.4, ADR-095). It walks every stop with Next and checks that each one
// really set the app up: the address, the layout, the driver the server loaded, the Experiment
// tool, the run, and the ring around the control the stop talks about. On the development machine
// the stops find the studies' runs; on a fresh copy of the project only the browser tests' small
// runs exist (global-setup.ts), and every method's stop falls back to one of those.
test.use({ viewport: { width: 1600, height: 1000 } });

async function openTour(page: Page) {
  await page.goto("/#/environment");
  await expect(page.getByTestId("connection-badge")).toHaveAttribute("data-status", "connected", { timeout: 15_000 });
  await page.getByTestId("tour-open").click();
  await expect(page.getByTestId("tour-card")).toBeVisible();
}

async function next(page: Page, stop: string, n: number) {
  await page.getByTestId("tour-next").click();
  const card = page.getByTestId("tour-card");
  await expect(card).toHaveAttribute("data-stop", stop);
  await expect(page.getByTestId("tour-step")).toContainText(`Stop ${n} of 12`);
  await expect(card).toHaveAttribute("data-busy", "false", { timeout: 20_000 });
  await expect(page.getByTestId("tour-error")).toHaveCount(0);
}

/** The ring is drawn around the first visible element with that test id. */
async function ringAround(page: Page, target: string) {
  const ring = page.getByTestId("tour-spot");
  await expect(ring).toHaveAttribute("data-target", target);
  const el = page.locator(`[data-testid="${target}"]:visible`).first();
  await expect(el).toBeVisible();
  await expect
    .poll(async () => {
      const r = await ring.boundingBox();
      const b = await el.boundingBox();
      if (r === null || b === null) return false; // being replaced at this moment: look again
      return r.x <= b.x && r.y <= b.y && r.x + r.width >= b.x + b.width - 1 && r.y + r.height >= b.y + b.height - 1;
    })
    .toBe(true);
}

async function layoutIs(page: Page, mode: "page" | "split" | "all") {
  await expect(page.getByTestId(`layout-${mode}`)).toHaveAttribute("aria-pressed", "true");
}

/**
 * The driver the server loaded, read from the Driver menu: away while driving, so this pauses and
 * opens the fields (limitation LV.7). The click hides the tour's ring: check the ring before it.
 */
async function driverIs(page: Page, policy: string) {
  await pause(page);
  await openFields(page);
  await expect(page.getByTestId("select-policy")).toHaveValue(policy);
}

/** The stop's run, as the card names it: its id, or null when this machine has none of its method. */
async function tourRun(page: Page, method: string): Promise<string | null> {
  const line = page.getByTestId("tour-run");
  await expect(line).toBeVisible();
  if ((await line.getAttribute("data-how")) === "none") {
    await expect(page.getByTestId("tour-train")).toContainText("uv run python -m neurodrive");
    return null;
  }
  const id = (await line.getAttribute("data-run-id"))!;
  expect(id).toContain(`-${method}-`);
  return id;
}

test("the tour walks from one neuron to PPO and sets every stop up", async ({ page }) => {
  test.setTimeout(240_000);
  await openTour(page);
  // stop 1: the three views
  await page.getByTestId("tour-jump").selectOption("0");
  await expect(page.getByTestId("tour-card")).toHaveAttribute("data-busy", "false");
  await expect(page.getByTestId("tour-step")).toContainText("Stop 1 of 12");
  await expect(page.getByTestId("tour-back")).toBeDisabled();
  await layoutIs(page, "page");
  await ringAround(page, "viewtabs");
  // every card says what it replaced, and what Next will replace (limitation L12.12)
  await expect(page.getByTestId("tour-replaces")).toHaveText("Replaces the screen's views and layout.");
  await expect(page.getByTestId("tour-next-replaces")).toContainText("Next replaces the loaded driver with its track");
  await expect(page.getByTestId("tour-next-replaces")).toContainText("the neuron's settings");
  await expect(page.getByTestId("tour-next")).toHaveAttribute("data-tip", /^Next stop: replaces the loaded driver/);

  // 2: one neuron, Study S1's settings, beside the Network view
  await next(page, "neuron", 2);
  await expect(page).toHaveURL(/#\/environment$/);
  await layoutIs(page, "split");
  await expect(page.getByTestId("select-activation")).toHaveValue("tanh");
  await ringAround(page, "select-activation");
  await expect(page.getByTestId("tour-replaces")).toContainText("(now Study S1's neuron on train_loop_01), the neuron's settings");
  await driverIs(page, "neuron");

  // 3 and 4: random networks, then the steer output's inspector
  await next(page, "random", 3);
  await ringAround(page, "network-diagram");
  await driverIs(page, "random_networks");
  await next(page, "why", 4);
  await ringAround(page, "output-inspector");
  await driverIs(page, "random_networks");

  // 5: the toy lab on an XOR run
  await next(page, "backprop", 5);
  await expect(page).toHaveURL(/#\/experiment$/);
  await layoutIs(page, "page");
  await expect(page.getByTestId("experiment-tab-toylab")).toHaveAttribute("aria-pressed", "true");
  const xor = await tourRun(page, "toy_xor");
  if (xor !== null) await expect(page.getByTestId("toylab-summary")).toHaveAttribute("data-run-id", xor);
  await ringAround(page, "loss-chart");

  // 6: the expert
  await next(page, "expert", 6);
  await expect(page).toHaveURL(/#\/environment$/);
  await ringAround(page, "btn-play"); // the way to the Driver menu, which is away while driving (LV.7)
  await driverIs(page, "expert");

  // 7 and 8: imitation and DAgger replayed from the Timeline
  for (const [stop, n, method, spot] of [
    ["imitation", 7, "imitation", "timeline-shift"],
    ["dagger", 8, "dagger", "timeline-slider"],
  ] as const) {
    await next(page, stop, n);
    await expect(page).toHaveURL(/#\/experiment$/);
    await layoutIs(page, "split");
    await expect(page.getByTestId("experiment-tab-timeline")).toHaveAttribute("aria-pressed", "true");
    const id = await tourRun(page, method);
    expect(id, `global-setup trains a run of ${method}`).not.toBeNull();
    await expect(page.getByTestId("timeline-run")).toHaveValue(id!);
    await expect(page.getByTestId("timeline-replay")).toHaveText(/Replaying/);
    await ringAround(page, spot);
    await driverIs(page, "checkpoint");
  }

  // 9: a GA generation races
  await next(page, "ga", 9);
  const ga = await tourRun(page, "ga");
  expect(ga, "global-setup trains a GA run").not.toBeNull();
  await expect(page.getByTestId("timeline-run")).toHaveValue(ga!);
  await expect(page.getByTestId("timeline-race")).toHaveText(/races in the Environment view/);
  await ringAround(page, "timeline-race");
  await driverIs(page, "population");

  // 10: a NEAT champion, drawn by depth in the Network view
  await next(page, "neat", 10);
  await expect(page).toHaveURL(/#\/network$/);
  const neat = await tourRun(page, "neat");
  expect(neat, "global-setup trains a NEAT run").not.toBeNull();
  await expect(page.getByTestId("timeline-run")).toHaveValue(neat!);
  await ringAround(page, "dag-diagram");

  // 11: PPO, its trail coloured by the critic's value; paused, so the look-back strip shows (LV.6).
  // It switches the trail on, whatever was remembered, and says so (LV.2)
  await page.evaluate(() => (window.location.hash = "#/environment"));
  await page.getByTestId("toggle-trail").click();
  await expect(page.getByTestId("toggle-trail")).toHaveAttribute("aria-pressed", "false");
  await next(page, "ppo", 11);
  await expect(page).toHaveURL(/#\/environment$/);
  const ppo = await tourRun(page, "ppo");
  expect(ppo, "global-setup trains a PPO run").not.toBeNull();
  await expect(page.getByTestId("trail-colour")).toHaveValue("value");
  await expect(page.getByTestId("toggle-trail")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("tour-replaces")).toContainText("the trail colour (and switches the trail on)");
  await expect(page.getByTestId("btn-play")).toHaveText("Play");
  expect(Number(await page.getByTestId("hud-step").textContent())).toBeGreaterThanOrEqual(20);
  await ringAround(page, "trail-panel");
  await driverIs(page, "checkpoint");

  // 12: Compare methods, the end
  await next(page, "compare", 12);
  await expect(page).toHaveURL(/#\/experiment$/);
  await layoutIs(page, "page");
  await expect(page.getByTestId("experiment-tab-methods")).toHaveAttribute("aria-pressed", "true");
  await ringAround(page, "method-run-search");
  await expect(page.getByTestId("tour-next")).toHaveCount(0);
  await expect(page.getByTestId("tour-next-replaces")).toHaveCount(0);
  await page.getByTestId("tour-finish").click();
  await expect(page.getByTestId("tour-card")).toHaveCount(0);
});

test("the ring steps aside, Set up again undoes a change, and the tour reopens where it was", async ({ page }) => {
  await openTour(page);
  await page.getByTestId("tour-jump").selectOption("1"); // the neuron
  await expect(page.getByTestId("tour-card")).toHaveAttribute("data-busy", "false", { timeout: 20_000 });
  await ringAround(page, "select-activation");

  // trying something: the ring steps aside, "Show me where" brings it back
  await page.getByTestId("select-activation").selectOption("sigmoid");
  await expect(page.getByTestId("tour-spot")).toHaveCount(0);
  await expect(page.getByTestId("select-activation")).toHaveValue("sigmoid");
  await page.getByTestId("tour-show").click();
  await ringAround(page, "select-activation");

  // wandering off, then setting the stop up again
  await page.getByTestId("layout-page").click();
  await page.getByTestId("tour-setup").click();
  await expect(page.getByTestId("tour-card")).toHaveAttribute("data-busy", "false", { timeout: 20_000 });
  await layoutIs(page, "split");
  await expect(page.getByTestId("select-activation")).toHaveValue("tanh");

  // fold and unfold
  await page.getByTestId("tour-fold").click();
  await expect(page.getByTestId("tour-watch")).toHaveCount(0);
  await expect(page.getByTestId("tour-spot")).toHaveCount(0);
  await page.getByTestId("tour-fold").click();
  await expect(page.getByTestId("tour-watch")).toBeVisible();

  // closed and opened again, even after a reload: the same stop
  await page.getByTestId("tour-close").click();
  await expect(page.getByTestId("tour-card")).toHaveCount(0);
  await page.reload();
  // the Tour button says what opening it at the remembered stop replaces, before it does
  await expect(page.getByTestId("tour-open")).toHaveAttribute("data-tip", /^A guided tour .* at stop 2 replaces .*the neuron's settings/);
  await page.getByTestId("tour-open").click();
  await expect(page.getByTestId("tour-step")).toContainText("Stop 2 of 12");
  await page.getByTestId("tour-back").click();
  await expect(page.getByTestId("tour-step")).toContainText("Stop 1 of 12");
  await expect(page.getByTestId("tour-back")).toBeDisabled();
});

test("in a narrow window the card docks along the bottom and nothing scrolls sideways", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await openTour(page);
  await page.getByTestId("tour-jump").selectOption("2"); // random networks, Split stacked
  await expect(page.getByTestId("tour-card")).toHaveAttribute("data-busy", "false", { timeout: 20_000 });
  // the Network view is too narrow for its diagram here: the ring goes round the compact network
  await ringAround(page, "network-compact");
  const box = (await page.getByTestId("tour-card").boundingBox())!;
  expect(box.x).toBe(0);
  expect(Math.round(box.width)).toBe(390);
  expect(Math.round(box.y + box.height)).toBe(844);
  const sideways = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(sideways).toBeLessThanOrEqual(0);
});
